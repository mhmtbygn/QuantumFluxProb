"""(1) Improved spectral bound r_w <= N-1 for nonzero gaps (Theorem A.2(vi)), checked against exact Krylov dimensions.
(2) Exact onset bounds d(i,k)+d(i,l) <= nu_{i;kl} <= dim K_k * dim K_l - 1 (Proposition A.25), checked in exact arithmetic."""
import json, itertools, numpy as np, networkx as nx, sympy as sp
from fractions import Fraction as Fr
out = {}
# ---------------- (1) spectral bound
def dims(Hn, tol=1e-8):
    N = len(Hn); w, V = np.linalg.eigh(Hn)
    # exact Krylov dimension of the observable space (vectorized commutator iteration with orthogonalization)
    vecs = []
    for j in range(N):
        X = np.zeros((N, N), complex); X[j, j] = 1
        for _ in range(2 * N * N + 2):
            vecs.append(np.concatenate([X.real.ravel(), X.imag.ravel()])); X = 1j * (Hn @ X - X @ Hn); nrm = np.linalg.norm(X)
            if nrm < 1e-14: break
            X /= nrm
    s = np.linalg.svd(np.array(vecs), compute_uv=False); dimO = int((s > tol * s[0]).sum())
    # gap structure
    Er = np.round(w, 7); levels, mult = np.unique(Er, return_counts=True)
    gaps = {}
    for a in range(N):
        for b in range(N):
            g = round(Er[a] - Er[b], 6)
            if g > 0: gaps.setdefault(g, []).append((a, b))
    n0 = int((mult ** 2).sum()); old = (n0 - N) + 2 * sum(max(len(p) - N, 0) for p in gaps.values())
    new = (n0 - N) + 2 * sum(max(len(p) - N + 1, 0) for p in gaps.values())
    return dict(N=N, invisible_dim=N * N - dimO, old_lower_bound=old, new_lower_bound=new)
cases = {}
for n in (4, 5, 6, 8, 10, 12): cases[f'uniform ring C{n}'] = -nx.to_numpy_array(nx.cycle_graph(n))
for n in (4, 6, 9): cases[f'uniform path P{n}'] = -nx.to_numpy_array(nx.path_graph(n))
cases['complete K5'] = -nx.to_numpy_array(nx.complete_graph(5)); cases['complete K7'] = -nx.to_numpy_array(nx.complete_graph(7))
cases['hypercube Q3'] = -nx.to_numpy_array(nx.hypercube_graph(3)); cases['star K1,5'] = -nx.to_numpy_array(nx.star_graph(5))
cases['2x4 grid'] = -nx.to_numpy_array(nx.grid_2d_graph(2, 4)); cases['Petersen'] = -nx.to_numpy_array(nx.petersen_graph())
H6 = np.zeros((6, 6))
for a, b, w in [(0, 1, 1), (0, 2, 1), (3, 4, 1), (3, 5, 1), (1, 4, 1), (2, 5, 1), (1, 5, -1), (2, 4, -1)]: H6[a, b] = H6[b, a] = w
cases['six-site obstruction'] = H6
rows = {}
for k, Hn in cases.items():
    r = dims(Hn); r['valid_new'] = r['new_lower_bound'] <= r['invisible_dim']; r['strict_improvement'] = r['new_lower_bound'] > r['old_lower_bound']
    rows[k] = r; print(k, r, flush=True)
out['spectral_bound'] = rows
# ---------------- (2) onset bounds in exact arithmetic
def kdim(H, k):
    n = H.shape[0]; v = sp.Matrix([1 if r == k else 0 for r in range(n)]); M = [v]
    for _ in range(n - 1): v = H * v; M.append(v)
    return sp.Matrix.hstack(*M).rank()
def onset(H, i, k, l, nmax):
    n = H.shape[0]; P = [sp.eye(n)]
    for _ in range(nmax): P.append(H * P[-1])
    for m in range(nmax + 1):
        c = sp.expand(sum(((-sp.I) ** a * (sp.I) ** (m - a) / (sp.factorial(a) * sp.factorial(m - a))) * P[a][i, k] * sp.conjugate(P[m - a][i, l]) for a in range(m + 1)))
        if c != 0: return m
    return None
rng = np.random.default_rng(7); recs = []
graphs = [nx.cycle_graph(6), nx.path_graph(6), nx.complete_bipartite_graph(2, 3), nx.petersen_graph(), nx.grid_2d_graph(2, 3), nx.wheel_graph(6)]
for gi, g in enumerate(graphs):
    g = nx.convert_node_labels_to_integers(g); n = g.number_of_nodes(); A = nx.to_numpy_array(g)
    for variant in ('uniform', 'random'):
        H = sp.zeros(n, n)
        for a, b in g.edges():
            w = -1 if variant == 'uniform' else sp.Rational(int(rng.integers(1, 6)), int(rng.integers(1, 4))) * int(rng.choice([-1, 1]))
            H[a, b] = H[b, a] = w
        if variant == 'random':
            for a in range(n): H[a, a] = sp.Rational(int(rng.integers(-3, 4)), 2)
        dist = dict(nx.all_pairs_shortest_path_length(g)); kd = [kdim(H, k) for k in range(n)]
        for (i, k, l) in [tuple(int(x) for x in rng.choice(n, 3, replace=True)) for _ in range(6)]:
            if k == l: continue
            ub = kd[k] * kd[l] - 1; lb = dist[i][k] + dist[i][l]; nu = onset(H, i, k, l, ub + 1)
            recs.append(dict(graph=gi, variant=variant, i=i, k=k, l=l, lower=lb, nu=nu, upper=ub, ok=(nu is None) or (lb <= nu <= ub)))
# six-site obstruction with and without control: nu for (i;0,3)
H6s = sp.Matrix(H6.astype(int))
for delta in (0, 1):
    Hc = H6s.copy(); Hc[1, 1] = delta
    for i in range(6):
        kd0, kd3 = kdim(Hc, 0), kdim(Hc, 3); ub = kd0 * kd3 - 1; nu = onset(Hc, i, 0, 3, ub + 1)
        recs.append(dict(graph='six-site', variant=f'delta={delta}', i=i, k=0, l=3, lower=None, nu=nu, upper=ub, ok=(nu is None) or (nu <= ub)))
out['onset'] = recs
out['onset_summary'] = dict(cases=len(recs), all_within_bounds=all(r['ok'] for r in recs), lower_attained=sum(1 for r in recs if r['nu'] is not None and r['lower'] is not None and r['nu'] == r['lower']),
                            above_geometric=sum(1 for r in recs if r['nu'] is not None and r['lower'] is not None and r['nu'] > r['lower']), never=sum(1 for r in recs if r['nu'] is None))
print(out['onset_summary']); print([r for r in recs if r['graph'] == 'six-site'])
json.dump(out, open('onset_spectral.json', 'w'), indent=1, default=str)
