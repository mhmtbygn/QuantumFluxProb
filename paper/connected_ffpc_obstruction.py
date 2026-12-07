"""Exact witness for the connected six-site permanent FFPC obstruction (Supplementary Example A.12).
All checks are symbolic (sympy) or exact rational; no floating-point step decides any claim."""
import json, sympy as sp, networkx as nx
H = sp.Matrix([[0, 1, 1, 0, 0, 0], [1, 0, 0, 0, 1, -1], [1, 0, 0, 0, -1, 1], [0, 0, 0, 0, 1, 1], [0, 1, -1, 1, 0, 0], [0, -1, 1, 1, 0, 0]])
e = lambda k: sp.Matrix([1 if r == k else 0 for r in range(6)])
G = nx.Graph([(i, j) for i in range(6) for j in range(i + 1, 6) if H[i, j] != 0])
out = dict(hermitian=bool(H == H.H), connected=nx.is_connected(G) and G.number_of_nodes() == 6, bonds=G.number_of_edges())
out['invariant_subspace_0'] = bool(H * e(0) == e(1) + e(2) and H * (e(1) + e(2)) == 2 * e(0))
out['invariant_subspace_3'] = bool(H * e(3) == e(4) + e(5) and H * (e(4) + e(5)) == 2 * e(3))
# walk-sum supports S_i = union_{n<N} supp(H^n e_i)
def supp(i):
    S, v = set(), e(i)
    for _ in range(6): S |= {r for r in range(6) if v[r] != 0}; v = H * v
    return sorted(S)
out['supports'] = {i: supp(i) for i in range(6)}
out['obstructed_pairs'] = [(i, j) for i in range(6) for j in range(i + 1, 6) if not set(supp(i)) & set(supp(j))]
t = sp.symbols('t', real=True); U = sp.simplify((-sp.I * t * H).exp())
out['c03_identically_zero'] = all(sp.simplify(U[k, 0] * sp.conjugate(U[k, 3])) == 0 for k in range(6))
ok = out['hermitian'] and out['connected'] and out['invariant_subspace_0'] and out['invariant_subspace_3'] and out['obstructed_pairs'] == [(0, 3)] and out['c03_identically_zero']
out['passed'] = bool(ok); print(out)
json.dump(out, open('connected_ffpc_obstruction.json', 'w'), indent=1, default=str)
assert ok
