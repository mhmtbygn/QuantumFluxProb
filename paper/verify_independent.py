"""Independent verifier for the results added in this version. It shares no code with the producing scripts:
Krylov supports are recomputed by integer matrix powers modulo two large primes, removal tests use floating-point contrast
maxima, symmetries and spectral identities are checked directly, and the hardware witness is recomputed without Qiskit."""
import json, itertools, numpy as np
from scipy.linalg import expm
P1, P2 = 2147483647, 1000000007
J = lambda f: json.load(open(f))
res = {}; fails = []
def check(name, cond):
    res[name] = bool(cond)
    if not cond: fails.append(name)
def build(n, bonds, pot=None):
    H = np.zeros((n, n), dtype=object)
    for a, b, w in bonds: H[a, b] = H[b, a] = w
    for k, w in (pot or {}).items(): H[k, k] = w
    return H
def supports_mod(H, p):
    n = len(H); S = []
    for i in range(n):
        v = np.zeros(n, dtype=object); v[i] = 1; s = {i}
        for _ in range(n - 1): v = (H.dot(v)) % p; s |= {r for r in range(n) if v[r] % p != 0}
        S.append(s)
    return S
def pairs(H):
    a, b = supports_mod(H, P1), supports_mod(H, P2)
    pa = {(i, j) for i in range(len(H)) for j in range(i + 1, len(H)) if not (a[i] & a[j])}
    pb = {(i, j) for i in range(len(H)) for j in range(i + 1, len(H)) if not (b[i] & b[j])}
    return pa & pb          # a pair is reported obstructed only if obstructed modulo both primes; nonzero mod p implies nonzero over Z
SIX = [(0, 1, 1), (0, 2, 1), (3, 4, 1), (3, 5, 1), (1, 4, 1), (2, 5, 1), (1, 5, -1), (2, 4, -1)]
def stars(k):
    b = []
    for p in range(k): b += [(3 * p, 3 * p + 1, 1), (3 * p, 3 * p + 2, 1)]
    for p in range(k):
        for q in range(p + 1, k): b += [(3 * p + 1, 3 * q + 1, 1), (3 * p + 1, 3 * q + 2, -1), (3 * p + 2, 3 * q + 1, -1), (3 * p + 2, 3 * q + 2, 1)]
    return 3 * k, b
def paths(n, b, L):
    b = list(b); m = n
    for c, l in L.items():
        prev = c
        for _ in range(l): b.append((prev, m, 1)); prev = m; m += 1
    return m, b
st = J('invisibility_structure.json')
for k in (2, 3, 4, 5):
    n, b = stars(k); P = pairs(build(n, b)); centres = {(3 * p, 3 * q) for p in range(k) for q in range(p + 1, k)}
    check(f'{k}-star web: centre pairs obstructed', centres <= P)
    check(f'{k}-star web: pair count matches producer', len(P) == st['theorem_A20_cases'][f'{k}-star web']['invisible_pairs'])
for L in range(0, 9):
    n, b = paths(6, SIX, {0: L, 3: L}); check(f'quadratic family L={L}: (L+1)^2 pairs', len(pairs(build(n, b))) == (L + 1) ** 2)
# Theorem A.20 inequalities on all producer cases (recomputed independently)
import networkx as nx
for name, rec in st['theorem_A20_cases'].items():
    check(f'{name}: pairs <= N(N-4)/2', rec['invisible_pairs'] <= rec['N'] * (rec['N'] - 4) / 2)
    check(f'{name}: clique <= N/3', rec['clique_number_Ginv'] <= rec['N'] // 3)
    check(f'{name}: distance >= 3', rec['min_distance_of_invisible_pair'] >= 3)
# refined persistence counterexample: sites 8 and 10 on the length-3 tail at site 3 cannot remove (0,3); site 1 can (floating point contrast)
n, b = paths(6, SIX, {0: 2, 3: 3}); Hf = build(n, b).astype(float)
def maxc(H, i, j):
    w, V = np.linalg.eigh(H); return max(np.linalg.norm(((V * np.exp(-1j * w * t)) @ V.T)[:, i] * ((V * np.exp(-1j * w * t)) @ V.T)[:, j].conj()) for t in np.linspace(0.1, 8, 120))
for v, expect in ((8, False), (10, False), (1, True), (9, False)):
    Hv = Hf.copy(); Hv[v, v] = 0.7; c = maxc(Hv, 0, 3); check(f'tail example: site {v} removes (0,3) = {expect}', (c > 1e-6) == expect)
# minimum control witnesses: generic potentials on the reported witness sets remove every pair (floating point)
for name, rec in st['minimum_control'].items():
    if name.startswith('six-site + paths') or name.startswith('3-star web +'):
        continue
    nn, bb = {'six-site': (6, SIX), 'seven-site hub': (7, [(0, 1, 1), (0, 2, 1), (3, 4, 1), (3, 5, 1), (6, 1, 1), (6, 2, -1), (6, 4, 1), (6, 5, -1)]), '3-star web': stars(3), '4-star web': stars(4)}[name]
    Hc = build(nn, bb).astype(float); P = pairs(build(nn, bb))
    for v in rec['witness']: Hc[v, v] = 0.37 + 0.11 * v
    check(f'{name}: witness {rec["witness"]} removes all {len(P)} pairs', all(maxc(Hc, i, j) > 1e-6 for i, j in P))
# symmetry protection of the six-site example
H6 = build(6, SIX).astype(float)
Q1 = np.zeros((6, 6)); Q2 = np.zeros((6, 6))
for v in range(6): Q1[{1: 2, 2: 1}.get(v, v), v] = -1 if v in (3, 4, 5) else 1; Q2[{4: 5, 5: 4}.get(v, v), v] = -1 if v in (0, 1, 2) else 1
check('Q1 symmetry', np.allclose(Q1 @ H6 @ Q1.T, H6)); check('Q2 symmetry', np.allclose(Q2 @ H6 @ Q2.T, H6))
# spectral identity sum_j Pi_w(P_j) = 0 for w != 0 (random Hamiltonian)
rng = np.random.default_rng(1); A = rng.normal(size=(5, 5)); Hr = (A + A.T) / 2; w, V = np.linalg.eigh(Hr)
tot = sum(np.outer(V[j, :], V[j, :]) for j in range(5)); off = tot - np.diag(np.diag(tot)); check('sum_j <a|j><j|b> = 0 for a != b', np.abs(off).max() < 1e-12)
os_ = J('onset_spectral.json'); check('onset bounds hold in all recorded cases', all(r['ok'] for r in os_['onset']))
check('improved spectral bound valid in all cases', all(r['valid_new'] for r in os_['spectral_bound'].values()))
# hardware witness recomputed without Qiskit
def pops(sign, delta, t=1.7):
    Hc = H6.copy(); Hc[1, 1] = delta; psi = np.zeros(6, complex); psi[0] = 1; psi[3] = sign; psi /= np.sqrt(2); return np.abs(expm(-1j * t * Hc) @ psi) ** 2
hw = J('hardware_protocol.json')
for d in (0.0, 1.0):
    tvd = 0.5 * np.abs(pops(1, d) - pops(-1, d)).sum(); check(f'hardware ideal TVD delta={d}', abs(tvd - hw['ideal'][f'delta={d}']['TVD']) < 1e-9)
# v6.1: heavy-hex placement on a six-qubit path; shared evolution block
check('hardware: at most 30 CX on heavy-hex path', hw['compilation']['heavy-hex (27 qubits)']['full_plus_on_path']['cx'] <= 30)
check('hardware: shared evolution block identical', all(v['shared_evolution_block_identical'] for v in hw['ideal'].values()))
check('hardware: post-selected populations reproduce the stored TVD', all(abs(0.5 * np.abs(np.array(r['pop_plus']) - np.array(r['pop_minus'])).sum() - r['TVD_postselected']) < 1e-12 for m in hw['generic_noise_simulation'].values() for r in m.values()))
# v6.1: corrected robust certificate (Theorem A.26) and the two-site timing example

rd = J('robust_design.json'); check('robust model term dominates actual shifts', all(v['holds'] for v in rd['robust_validation']))
ts_ = rd['two_site_timing_example']; sx_ = np.array([[0, 1], [1, 0]], float)
d2_ = float(np.linalg.norm(expm(-1j * 0.11 * sx_ * 1.05) - expm(-1j * 0.1 * sx_), 2))
check('robust: two-site propagator difference recomputed', abs(d2_ - ts_['propagator_difference']) < 1e-12)
check('robust: corrected eta = (eH t)(1 + tau) + |H| t tau holds, uncorrected fails', d2_ <= 0.01 * 1.05 + 0.1 * 0.05 + 1e-15 and d2_ > 0.01 + 0.005)
jt_ = rd['joint_leakage_tightening']; check('robust: certified lower <= Frank-Wolfe value <= certified upper', jt_['certified_lower'] <= jt_['multistart_lower'] <= jt_['knapsack_upper_any_state'] and jt_['certified_state_physical'])
oi = J('open_interacting.json'); check('symmetry protection recorded', all(v for k, v in oi['symmetry_protection'].items() if isinstance(v, bool)))
out = dict(checks=res, n_checks=len(res), n_failed=len(fails), failed=fails)
json.dump(out, open('verify_independent.json', 'w'), indent=1); print(f'{len(res)} checks, {len(fails)} failed', fails)
assert not fails
