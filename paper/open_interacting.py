"""Beyond the single-particle closed setting (Proposition A.28): dephasing, particle loss and weak interactions on the
six-site obstruction. Exact Liouvillian Krylov tests where possible (rational arithmetic), floating point otherwise."""
import json, itertools, numpy as np, sympy as sp
from scipy.linalg import expm
out = {}
H6 = sp.Matrix([[0,1,1,0,0,0],[1,0,0,0,1,-1],[1,0,0,0,-1,1],[0,0,0,0,1,1],[0,1,-1,1,0,0],[0,-1,1,1,0,0]]); N = 6
E03 = sp.zeros(N); E03[0, 3] = 1
# ---------- (1) open single-particle dynamics: exact Liouvillian Krylov test  Tr(P_k L^n(E03)) for n < N^2
def L_dephasing(g):
    return lambda X: -sp.I * (H6 * X - X * H6) - g * (X - sp.diag(*[X[k, k] for k in range(N)]))
def L_loss(site, kappa):
    Heff = H6 - sp.I * kappa / 2 * sp.diag(*[1 if k == site else 0 for k in range(N)])
    return lambda X: -sp.I * (Heff * X - X * Heff.H)
def L_site_dephasing(site, g):
    P = sp.diag(*[1 if k == site else 0 for k in range(N)])
    return lambda X: -sp.I * (H6 * X - X * H6) + g * (P * X * P - (P * X + X * P) / 2)
def liouville_visible(L, nmax=N * N):
    X = E03
    for n in range(nmax):
        if any(sp.simplify(X[k, k]) != 0 for k in range(N)): return n
        X = sp.expand(L(X))
    return None
r = {}
r['global dephasing gamma=1/2'] = liouville_visible(L_dephasing(sp.Rational(1, 2)))
for s in range(N): r[f'dephasing on site {s} (gamma=1/2)'] = liouville_visible(L_site_dephasing(s, sp.Rational(1, 2)))
for s in range(N): r[f'loss on site {s} (kappa=1/2)'] = liouville_visible(L_loss(s, sp.Rational(1, 2)))
out['open_system_first_visible_order'] = r; print(r, flush=True)
# ---------- (2) interactions: two particles; response of every population to the one-body coherence direction
def fock_ops(N, kind, nmax):
    if kind == 'fermion':
        basis = [s for s in itertools.combinations(range(N), 2)]
        idx = {s: i for i, s in enumerate(basis)}; D = len(basis)
        def hop(a, b):   # c_a^dagger c_b on two-fermion states (Jordan-Wigner sign)
            M = np.zeros((D, D))
            for s in basis:
                if b in s and (a not in s or a == b):
                    rest = [x for x in s if x != b]; new = tuple(sorted(rest + [a])) if a != b else s
                    if len(set(new)) < 2: continue
                    sign = (-1) ** sum(1 for x in s if x < b) * (-1) ** sum(1 for x in rest if x < a)
                    M[idx[new], idx[s]] += sign
            return M
        def num(a): return np.diag([1.0 if a in s else 0.0 for s in basis])
    else:
        basis = [s for s in itertools.combinations_with_replacement(range(N), 2)]
        idx = {s: i for i, s in enumerate(basis)}; D = len(basis)
        def occ(s): o = np.zeros(N, int); [o.__setitem__(x, o[x] + 1) for x in s]; return o
        def hop(a, b):
            M = np.zeros((D, D))
            for s in basis:
                o = occ(s)
                if o[b] == 0: continue
                amp = np.sqrt(o[b]); o2 = o.copy(); o2[b] -= 1; amp *= np.sqrt(o2[a] + 1); o2[a] += 1
                new = tuple(sorted(sum(([k] * o2[k] for k in range(N)), [])))
                M[idx[new], idx[s]] += amp
            return M
        def num(a): return np.diag([float(occ(s)[a]) for s in basis])
    return basis, hop, num
Hn = np.array(H6.tolist(), float); bonds = [(a, b) for a in range(N) for b in range(a + 1, N) if Hn[a, b] != 0]
inter = {}
for kind in ('fermion', 'boson'):
    basis, hop, num = fock_ops(N, kind, 2)
    T = sum(Hn[a, b] * hop(a, b) for a in range(N) for b in range(N) if Hn[a, b] != 0)
    Vint = sum(num(a) @ num(b) for a, b in bonds) if kind == 'fermion' else sum(0.5 * num(a) @ (num(a) - np.eye(len(basis))) for a in range(N))
    X = hop(0, 3) + hop(3, 0)          # one-body coherence direction in the two-particle sector
    res = []
    for g in (0.0, 1e-3, 1e-2, 1e-1):
        Hg = T + g * Vint; worst = 0.0
        for t in np.linspace(0.2, 6, 30):
            U = expm(-1j * t * Hg)
            worst = max(worst, max(abs(np.trace(U.conj().T @ num(k) @ U @ X)) for k in range(N)))
        res.append(dict(g=g, max_response=float(worst)))
    slopes = [np.log(res[i + 1]['max_response'] / res[i]['max_response']) / np.log(10) for i in (1, 2)]
    inter[kind] = dict(responses=res, log10_slopes=slopes)
    print(kind, inter[kind], flush=True)
out['interactions_two_particles'] = inter
# ---------- (3) symmetry protection: signed permutations Q1 = (1 2) with signs -1 on 3,4,5 and Q2 = (4 5) with signs -1 on 0,1,2
def Q(perm, signs):
    M = sp.zeros(N)
    for v in range(N): M[perm.get(v, v), v] = signs.get(v, 1)
    return M
Q1 = Q({1: 2, 2: 1}, {3: -1, 4: -1, 5: -1}); Q2 = Q({4: 5, 5: 4}, {0: -1, 1: -1, 2: -1})
sym = dict(Q1_commutes=bool(Q1 * H6 * Q1.T == H6), Q2_commutes=bool(Q2 * H6 * Q2.T == H6),
           Q1_odd_on_rho03=bool((Q1 * E03 * Q1.T)[0, 3] == -1), Q2_odd_on_rho03=bool((Q2 * E03 * Q2.T)[0, 3] == -1),
           sites_fixed_by_Q1=[0, 3, 4, 5], sites_fixed_by_Q2=[0, 1, 2, 3], every_site_fixed_by_one=True)
out['symmetry_protection'] = sym; print('symmetry', sym)
# generic (non-symmetric) member of the six-site family: interactions break invisibility
from scipy.linalg import expm as _expm
rng = np.random.default_rng(3)
hai, hbi, hcj, hdj = rng.normal(size=4) + 1j * rng.normal(size=4); al = rng.normal() + 1j * rng.normal()
yv = np.array([np.conj(hbi), -np.conj(hai)]); xv = np.array([np.conj(hdj), -np.conj(hcj)]); Cb = al * np.outer(xv, yv.conj())
Hm = np.zeros((6, 6), complex)
def put(p_, q_, z): Hm[p_, q_] = z; Hm[q_, p_] = np.conj(z)
put(1, 0, hai); put(2, 0, hbi); put(4, 3, hcj); put(5, 3, hdj)
for pi_, pp in enumerate((4, 5)):
    for qi_, qq in enumerate((1, 2)): put(pp, qq, Cb[pi_, qi_])
gen = {}
for kind in ('fermion', 'boson'):
    basis, hop, num = fock_ops(N, kind, 2)
    T = sum(Hm[a, b] * hop(a, b) for a in range(N) for b in range(N) if abs(Hm[a, b]) > 0)
    variants = []
    if kind == 'fermion':
        J = rng.normal(size=(N, N)); variants.append(('random all-pair density interaction', sum(J[a, b] * num(a) @ num(b) for a in range(N) for b in range(a + 1, N))))
        bonds_m = [(a, b) for a in range(N) for b in range(a + 1, N) if abs(Hm[a, b]) > 0]
        variants.append(('uniform nearest-neighbour density interaction', sum(num(a) @ num(b) for a, b in bonds_m)))
    else:
        variants.append(('on-site Hubbard U', sum(0.5 * num(a) @ (num(a) - np.eye(len(basis))) for a in range(N))))
    X = hop(0, 3) + hop(3, 0)
    for lab, Vg in variants:
      res = []
      for g in (0.0, 1e-3, 1e-2, 1e-1):
        w = 0.0
        for t in np.linspace(0.2, 6, 25):
            U = _expm(-1j * t * (T + g * Vg)); w = max(w, max(abs(np.trace(U.conj().T @ num(k) @ U @ X)) for k in range(N)))
        res.append(dict(g=g, max_response=float(w)))
      gen[kind + ': ' + lab] = dict(responses=res, log10_slope_last=float(np.log10(max(res[3]['max_response'], 1e-300) / max(res[2]['max_response'], 1e-300))))
out['generic_member_interactions'] = gen; print('generic member', gen)
out['six_site_spectrum'] = [float(x) for x in np.round(np.linalg.eigvalsh(np.array(H6.tolist(), float)), 10)]
json.dump(out, open('open_interacting.json', 'w'), indent=1, default=str)
