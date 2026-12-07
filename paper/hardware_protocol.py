"""Executable hardware protocol for the six-site witness (single-excitation encoding on six qubits). Builds Qiskit circuits,
transpiles them to a heavy-hex coupling map (IBM-style) and to a linear chain, reports two-qubit gate counts and depth, and runs an
ideal and a generic-noise density-matrix simulation. Version 6.1: preparation and evolution are compiled as separate blocks, and one

compiled evolution block is shared by both preparations; post-selection rates are reported for each state. NO hardware was used; noise parameters are generic, not device calibrations."""
import json, numpy as np
from scipy.linalg import expm
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import UnitaryGate
from qiskit.transpiler import CouplingMap
from qiskit.quantum_info import DensityMatrix, Kraus, Operator
H6 = np.array([[0,1,1,0,0,0],[1,0,0,0,1,-1],[1,0,0,0,-1,1],[0,0,0,0,1,1],[0,1,-1,1,0,0],[0,-1,1,1,0,0]], float); N = 6
def single_excitation_unitary(U):
    """64x64 unitary acting as U on the one-hot subspace and as identity elsewhere (qubit q <-> site q, little-endian)."""
    M = np.eye(2 ** N, dtype=complex); idx = [1 << q for q in range(N)]
    for a in range(N):
        for b in range(N): M[idx[a], idx[b]] = U[a, b]
    return M
def reck(Wm):
    """Adjacent Givens decomposition: returns diagonal phases d and a list of (r, 2x2 matrix g) with W = g_1^dag ... g_m^dag diag(d) acting on modes."""
    A = Wm.copy().astype(complex); ops = []
    for c in range(N - 1):
        for r in range(N - 1, c, -1):
            a, b = A[r - 1, c], A[r, c]
            if abs(b) < 1e-15: continue
            nrm = np.sqrt(abs(a) ** 2 + abs(b) ** 2); g = np.array([[np.conj(a), np.conj(b)], [-b, a]]) / nrm
            A[[r - 1, r], :] = g @ A[[r - 1, r], :]; ops.append((r, g))
    return np.diag(A), ops
def mode_gate(g):
    """two-qubit gate acting as g on the one-excitation pair (|10>,|01>) of qubits (k, k+1), det(g) on |11>, 1 on |00>"""
    M = np.eye(4, dtype=complex)   # little-endian index: bit0 = first qubit (mode k), bit1 = second qubit (mode k+1)
    M[np.ix_([1, 2], [1, 2])] = g; M[3, 3] = np.linalg.det(g); return UnitaryGate(M)
T_EVO = 1.7
def mode_circuit(Wm, label):
    """Single-excitation circuit acting as the 6 x 6 mode unitary Wm (adjacent Givens network plus diagonal phases)."""
    d, ops = reck(Wm); qc = QuantumCircuit(N, name=label)
    for k in range(N): qc.p(float(np.angle(d[k])), k)
    for r, g in reversed(ops): qc.append(mode_gate(g.conj().T), [r - 1, r])
    return qc
def prep_circuit(sign):
    """Prepares (|0> + sign |3>)/sqrt(2) in the one-hot encoding from |000000>: X on qubit 0, then a mode unitary whose first column is the target."""
    v = np.zeros(N, complex); v[0] = 1 / np.sqrt(2); v[3] = sign / np.sqrt(2)
    Q, _ = np.linalg.qr(np.column_stack([v, np.eye(N, dtype=complex)])); Q = Q[:, :N]; Q[:, 0] *= v[0] / Q[0, 0] * abs(Q[0, 0]) / abs(v[0])
    qc = QuantumCircuit(N, name=f'prep{sign:+d}'); qc.x(0); qc.compose(mode_circuit(Q, 'V'), inplace=True); return qc
def evolution_circuit(delta, t=T_EVO):
    Hc = H6.copy(); Hc[1, 1] = delta; return mode_circuit(expm(-1j * t * Hc), f'U(delta={delta})')
BASIS = ['cx', 'rz', 'sx', 'x']
def compiled_blocks(delta, cm=None):
    """Compiles the evolution block ONCE and each preparation separately; the same compiled evolution block is appended to both
    preparations after a barrier, so the two witness circuits differ only in their preparation."""
    kw = dict(basis_gates=BASIS, coupling_map=cm, optimization_level=3, seed_transpiler=11)
    if cm is not None: kw.update(initial_layout=list(range(N)), layout_method='trivial')
    evo = transpile(evolution_circuit(delta), **kw)
    circs = {}
    for sgn in (+1, -1):
        prep = transpile(prep_circuit(sgn), **kw)
        full = prep.copy(); full.barrier(); full.compose(evo, inplace=True); circs[sgn] = (full, prep)
    return evo, circs
def cx_stats(qc):
    ops = qc.count_ops(); return dict(cx=int(ops.get('cx', 0)), depth=qc.depth(lambda g: g.operation.name != 'barrier'),
                                     two_qubit_depth=qc.depth(lambda g: g.operation.num_qubits == 2 and g.operation.name != 'barrier'),
                                     total_ops=int(sum(v for k, v in ops.items() if k != 'barrier')))
def site_populations(rho):
    p = np.real(np.diag(rho.data)); return np.array([p[1 << q] for q in range(N)]), float(sum(p[1 << q] for q in range(N)))
if __name__ == '__main__':
    out = {'version': '6.1.0', 'design': 'preparation compiled separately for each sign; one compiled evolution block shared by both witness circuits (barrier between blocks)'}
    line = CouplingMap.from_line(N); hh = CouplingMap.from_heavy_hex(3)
    # ideal witness from the compiled circuits (linear-chain compilation)
    ideal = {}
    for delta in (0.0, 1.0):
        evo, circs = compiled_blocks(delta, line); pops = {}
        for sgn in (+1, -1):
            rho = DensityMatrix.from_label('0' * N).evolve(circs[sgn][0]); pops[sgn], kept = site_populations(rho)
        same = all(circs[+1][0].data[len(circs[+1][1].data) + 1 + k] == circs[-1][0].data[len(circs[-1][1].data) + 1 + k] for k in range(len(evo.data)))
        ideal[f'delta={delta}'] = dict(pop_plus=pops[1].tolist(), pop_minus=pops[-1].tolist(), TVD=float(0.5 * np.abs(pops[1] - pops[-1]).sum()), shared_evolution_block_identical=bool(same))
    out['ideal'] = ideal; print('ideal', {k: (v['TVD'], v['shared_evolution_block_identical']) for k, v in ideal.items()})
    # compilation cost per block
    comp = {}
    for name, cm in (('linear chain', line), ('heavy-hex (27 qubits)', hh), ('all-to-all', None)):
        evo, circs = compiled_blocks(1.0, cm)
        if cm is hh:   # route the linear-chain compilation onto heavy-hex without re-optimizing across the barrier
            evo_l, circs_l = compiled_blocks(1.0, line)
            adj = {}
            for u_, v_ in hh.get_edges(): adj.setdefault(u_, set()).add(v_); adj.setdefault(v_, set()).add(u_)
            def _path(p):
                if len(p) == N: return p
                for w_ in sorted(adj[p[-1]]):
                    if w_ not in p:
                        r_ = _path(p + [w_])
                        if r_: return r_
                return None
            path = next(pp for pp in (_path([s0]) for s0 in sorted(adj)) if pp)
            routed = transpile(circs_l[+1][0], basis_gates=BASIS, coupling_map=hh, initial_layout=path, optimization_level=0, seed_transpiler=11)
            comp[name] = dict(full_plus_on_path=cx_stats(routed), physical_path=path, note='linear-chain circuits placed on a six-qubit path of the heavy-hex map; no SWAP gates are needed')
            continue
        comp[name] = dict(evolution_block=cx_stats(evo), prep_plus=cx_stats(circs[+1][1]), prep_minus=cx_stats(circs[-1][1]),
                          full_plus=cx_stats(circs[+1][0]), full_minus=cx_stats(circs[-1][0]))
    out['compilation'] = comp; print('compilation', comp)
    def depol(p, k):
        I = np.eye(2); X = np.array([[0, 1], [1, 0]]); Y = np.array([[0, -1j], [1j, 0]]); Z = np.diag([1, -1]); P = [I, X, Y, Z]
        ops = [np.array([[1]])]
        for _ in range(k): ops = [np.kron(a, b) for a in ops for b in P]
        n = len(ops); return Kraus([np.sqrt(1 - p * (n - 1) / n) * ops[0]] + [np.sqrt(p / n) * o for o in ops[1:]])
    def noisy_pops(tq, p1, p2, pr):
        rho = DensityMatrix.from_label('0' * N)
        for ins in tq.data:
            if ins.operation.name == 'barrier': continue
            qs = [tq.find_bit(q).index for q in ins.qubits]; rho = rho.evolve(Operator(ins.operation), qs)
            if ins.operation.num_qubits == 2 and p2 > 0: rho = rho.evolve(depol(p2, 2), qs)
            elif ins.operation.num_qubits == 1 and p1 > 0 and ins.operation.name != 'rz': rho = rho.evolve(depol(p1, 1), qs)
        probs = np.real(np.diag(rho.data))
        for q in range(N):
            pf = probs.copy(); flip = 1 << q
            for s in range(2 ** N): pf[s] = (1 - pr) * probs[s] + pr * probs[s ^ flip]
            probs = pf
        one_hot = np.array([probs[1 << q] for q in range(N)]); kept = one_hot.sum()
        return one_hot / kept, float(kept)
    noise = {}
    for label, (p1, p2, pr) in {'generic moderate (p1=1e-3, p2=1e-2, readout 2e-2)': (1e-3, 1e-2, 2e-2), 'generic low (p1=2e-4, p2=3e-3, readout 1e-2)': (2e-4, 3e-3, 1e-2)}.items():
        rec = {}
        for delta in (0.0, 1.0):
            evo, circs = compiled_blocks(delta, line)
            a, ka = noisy_pops(circs[+1][0], p1, p2, pr); b_, kb = noisy_pops(circs[-1][0], p1, p2, pr)
            tvd = float(0.5 * np.abs(a - b_).sum())
            rec[f'delta={delta}'] = dict(TVD_postselected=tvd, postselection_rate_plus=ka, postselection_rate_minus=kb, pop_plus=a.tolist(), pop_minus=b_.tolist(),
                                         shots_for_3sigma=int(np.ceil(9 / max(tvd, 1e-12) ** 2)) if tvd > 1e-9 else None)
        noise[label] = rec; print(label, rec)
    out['generic_noise_simulation'] = noise
    out['note'] = 'No quantum hardware was accessed. Compilation counts are for Qiskit transpilation; noise parameters are generic and not taken from any device calibration. Version 6.1 shares one compiled evolution block between the two preparations and reports post-selection rates for each state.'
    json.dump(out, open('hardware_protocol.json', 'w'), indent=1)
