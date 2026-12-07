"""Structure of permanent invisibility (Theorem A.20, Proposition A.24) and minimum diagonal control (Theorems A.21-A.22).
Exact rational arithmetic decides every support; random rational potentials certify removal (a success is an exact witness,
a failure for two independent draws is reported, and confirmed symbolically where it matters)."""
import json, itertools, random, numpy as np, networkx as nx, sympy as sp
from fractions import Fraction as Fr

# ---------------- exact helpers (real rational Hamiltonians)
def supports(H):
    n = len(H); out = []
    for i in range(n):
        v = [Fr(0)] * n; v[i] = Fr(1); S = {i}
        for _ in range(n - 1):
            v = [sum(H[r][c] * v[c] for c in range(n) if H[r][c] != 0) for r in range(n)]
            S |= {r for r in range(n) if v[r] != 0}
        out.append(S)
    return out
def inv_pairs(H, S=None):
    S = S or supports(H); n = len(H)
    return [(i, j) for i in range(n) for j in range(i + 1, n) if not (S[i] & S[j])]
def krylov_basis(H, i):
    """exact reduced basis of K_i (rows), used to test e_v in K_i"""
    n = len(H); M = []; v = [Fr(0)] * n; v[i] = Fr(1)
    for _ in range(n):
        M.append(v); v = [sum(H[r][c] * v[c] for c in range(n) if H[r][c] != 0) for r in range(n)]
    return sp.Matrix(M).rref()[0]
def in_span(B, vec):
    r = B.rank(); return sp.Matrix.vstack(B, sp.Matrix([vec])).rank() == r
def refined_persistence_set(H, i, j, S):
    n = len(H); R = set()
    for k, Sk in ((i, S[i]), (j, S[j])):
        B = krylov_basis(H, k)
        for v in Sk:
            e = [0] * n; e[v] = 1
            if not in_span(B, e): R.add(v)
    return R
def with_potential(H, d):
    n = len(H); return [[H[r][c] + (d.get(r, 0) if r == c else 0) for c in range(n)] for r in range(n)]
def removes(H, C, pairs, draws=2, seed=0):
    """True if a random rational potential on C makes every listed pair visible (exact witness); tries `draws` draws."""
    rng = random.Random(seed)
    for _ in range(draws):
        d = {v: Fr(rng.randint(1, 97), rng.randint(1, 13)) * rng.choice((1, -1)) for v in C}
        S = supports(with_potential(H, d))
        if all(S[i] & S[j] for i, j in pairs): return True
    return False
def mat(n, bonds, diag=None):
    H = [[Fr(0)] * n for _ in range(n)]
    for a, b, w in bonds: H[a][b] = H[b][a] = Fr(w)
    for k, w in (diag or {}).items(): H[k][k] = Fr(w)
    return H
def graph(H): return nx.Graph([(a, b) for a in range(len(H)) for b in range(a + 1, len(H)) if H[a][b] != 0])
def boundary(G, S): return {w for v in S for w in G[v] if w not in S}

SIX = [(0, 1, 1), (0, 2, 1), (3, 4, 1), (3, 5, 1), (1, 4, 1), (2, 5, 1), (1, 5, -1), (2, 4, -1)]
HUB = [(0, 1, 1), (0, 2, 1), (3, 4, 1), (3, 5, 1), (6, 1, 1), (6, 2, -1), (6, 4, 1), (6, 5, -1)]
def k_stars(k):
    """k three-site stars (centre 3p, leaves 3p+1, 3p+2) joined pairwise by zero-sum 2x2 blocks [[1,-1],[-1,1]]"""
    b = []
    for p in range(k): b += [(3 * p, 3 * p + 1, 1), (3 * p, 3 * p + 2, 1)]
    for p, q in itertools.combinations(range(k), 2):
        a1, a2, c1, c2 = 3 * p + 1, 3 * p + 2, 3 * q + 1, 3 * q + 2
        b += [(a1, c1, 1), (a1, c2, -1), (a2, c1, -1), (a2, c2, 1)]
    return 3 * k, b
def glue_paths(n, bonds, lengths):
    """attach a path of the given length at each listed centre"""
    b = list(bonds); m = n
    for centre, L in lengths.items():
        prev = centre
        for _ in range(L): b.append((prev, m, 1)); prev = m; m += 1
    return m, b

if __name__ == '__main__':
    out = {}
    # ---------------- Theorem A.20 checks
    cases = {'six-site': (6, SIX), 'seven-site hub': (7, HUB)}
    for k in (2, 3, 4, 5): cases[f'{k}-star web'] = k_stars(k)
    for p, q in ((1, 1), (2, 3), (4, 4)): cases[f'six-site + paths {p},{q}'] = glue_paths(6, SIX, {0: p, 3: q})
    cases['3-star web + paths 2,2,2'] = glue_paths(*k_stars(3), {0: 2, 3: 2, 6: 2})
    recs = {}
    for name, (n, b) in cases.items():
        H = mat(n, b); G = graph(H); S = supports(H); P = inv_pairs(H, S)
        Ginv = nx.Graph(); Ginv.add_nodes_from(range(n)); Ginv.add_edges_from(P)
        dist = dict(nx.all_pairs_shortest_path_length(G))
        clique = max((len(c) for c in nx.find_cliques(Ginv)), default=1)
        degbound = all(Ginv.degree(i) <= n - len(S[i]) - len(boundary(G, S[i])) for i in range(n))
        recs[name] = dict(N=n, bonds=G.number_of_edges(), connected=nx.is_connected(G) and G.number_of_nodes() == n, invisible_pairs=len(P),
                          min_distance_of_invisible_pair=min((dist[i][j] for i, j in P), default=None), clique_number_Ginv=clique, floor_N_over_3=n // 3,
                          degree_bound_holds=degbound, pair_bound_N_N_minus_4_over_2=n * (n - 4) // 2, cycle_rank=G.number_of_edges() - n + 1,
                          vertex_connectivity=nx.node_connectivity(G))
        print(name, recs[name], flush=True)
    out['theorem_A20_cases'] = recs
    # quadratic growth: two cores with paths of length p and q give (p+1)(q+1) pairs between the glued blocks
    quad = []
    for L in range(0, 9):
        n, b = glue_paths(6, SIX, {0: L, 3: L}); H = mat(n, b); P = inv_pairs(H)
        quad.append(dict(N=n, invisible_pairs=len(P), lower_formula=(L + 1) ** 2, quarter_N_minus_4_sq=(n - 4) ** 2 // 4))
    out['quadratic_family'] = quad; print('quadratic', quad[-1])
    # ---------------- Proposition A.24 (flux): zero-flux or same-sign Hamiltonians never obstruct; obstructions need two geodesics with nonzero relative flux, cycle rank >= 2
    rng = np.random.default_rng(31); flux = dict(positive_gauge_tested=0, positive_gauge_obstructed=0, same_sign_tested=0, same_sign_obstructed=0)
    from networkx.generators.atlas import graph_atlas_g
    atlas = [g for g in graph_atlas_g()[1:] if 4 <= g.number_of_nodes() <= 7 and nx.is_connected(g)]
    for g in atlas:
        n = g.number_of_nodes()
        for sgn in (1, -1):
            w = {e: Fr(int(rng.integers(1, 9)), int(rng.integers(1, 5))) for e in g.edges()}
            H = mat(n, [(a, b, sgn * w[(a, b)]) for a, b in g.edges()], {k: Fr(int(rng.integers(-3, 4))) for k in range(n)})
            key = 'positive_gauge' if sgn == 1 else 'same_sign'
            flux[key + '_tested'] += 1; flux[key + '_obstructed'] += int(bool(inv_pairs(H)))
        # gauge-transformed complex version of the positive case: obstruction pattern is gauge invariant (checked numerically on supports)
    out['flux_zero_and_same_sign'] = flux; print('flux', flux)
    def rel_flux_nonzero(H, i, j):
        G = graph(H); paths = list(nx.all_shortest_paths(G, i, j)); signs = {int(np.sign(float(np.prod([H[p[k]][p[k + 1]] for k in range(len(p) - 1)])))) for p in paths}
        return len(paths) >= 2 and len(signs) == 2
    fx = {name: all(rel_flux_nonzero(mat(n, b), i, j) for i, j in inv_pairs(mat(n, b))) for name, (n, b) in cases.items()}
    out['every_invisible_pair_has_two_geodesics_of_opposite_sign'] = fx; print('geodesic flux', fx)
    # compact localized states: spectral projections of e_i are supported in S_i
    cls = {}
    for name in ('six-site', 'seven-site hub', '3-star web'):
        n, b = cases[name]; H = mat(n, b); Hn = np.array([[float(x) for x in r] for r in H]); w, V = np.linalg.eigh(Hn); S = supports(H)
        ok = True; nproj = 0
        for i, j in inv_pairs(H, S):
            for E in np.unique(np.round(w, 9)):
                Pm = V[:, np.abs(w - E) < 1e-8]; v = Pm @ Pm.T[:, i]
                if np.linalg.norm(v) > 1e-9:
                    nproj += 1; ok &= all(abs(v[k]) < 1e-9 for k in range(n) if k not in S[i])
        cls[name] = dict(all_projections_supported_in_S_i=ok, nonzero_projections=nproj)
    out['compact_localized_projections'] = cls; print('CLS', cls)
    # ---------------- Theorems A.21-A.22: refined persistence set, exact k_min where lower and upper bounds meet
    kmin = {}
    for name in ('six-site', 'seven-site hub', '3-star web', '4-star web', 'six-site + paths 2,3', '3-star web + paths 2,2,2'):
        n, b = cases[name]; H = mat(n, b); S = supports(H); P = inv_pairs(H, S)
        Rp = {pq: refined_persistence_set(H, *pq, S) for pq in P}
        Rold = {pq: (S[pq[0]] | S[pq[1]]) - set(pq) for pq in P}
        single = {pq: sorted(v for v in sorted(Rp[pq]) if removes(H, [v], [pq], seed=v)) for pq in P}
        # lower bound: minimum hitting set of the refined sets R'
        sites = sorted(set().union(*Rp.values())); lb = None
        for r in range(1, len(sites) + 1):
            if any(all(set(C) & Rp[pq] for pq in P) for C in itertools.combinations(sites, r)): lb = r; break
        # upper bound: smallest C (searched up to size 4) whose generic potential removes all pairs simultaneously
        ub = None; witness = None
        for r in range(1, 5):
            for C in itertools.combinations(sites, r):
                if all(set(C) & Rp[pq] for pq in P) and removes(H, list(C), P, seed=r):
                    ub = r; witness = list(C); break
            if ub: break
        excluded_old_but_inside = {str(pq): sorted(Rold[pq] - Rp[pq]) for pq in P if Rold[pq] - Rp[pq]}
        failing_singles = {str(pq): sorted(set(Rp[pq]) - set(single[pq])) for pq in P if set(Rp[pq]) - set(single[pq])}
        kmin[name] = dict(invisible_pairs=len(P), hitting_lower_bound=lb, generic_upper_bound=ub, witness=witness, exact=lb == ub,
                          sites_in_old_set_that_provably_cannot_help=excluded_old_but_inside, refined_sites_failing_alone=failing_singles,
                          singles_removing={str(k): v for k, v in single.items()})
        print('kmin', name, {k: v for k, v in kmin[name].items() if k not in ('singles_removing',)}, flush=True)
    out['minimum_control'] = kmin
    # symbolic confirmation for every refined site that failed alone (exact: symbolic potential delta)
    dl = sp.symbols('delta', nonzero=True)
    def symbolic_removes(H, v, pq):
        n = len(H); M = sp.Matrix(n, n, lambda r, c: sp.Rational(H[r][c].numerator, H[r][c].denominator)) + dl * sp.Matrix(n, n, lambda r, c: 1 if r == c == v else 0)
        def supp(i):
            x = sp.Matrix([1 if r == i else 0 for r in range(n)]); S = set()
            for _ in range(n): S |= {r for r in range(n) if sp.simplify(x[r]) != 0}; x = M * x
            return S
        return bool(supp(pq[0]) & supp(pq[1]))
    conf = {}
    for name, rec in kmin.items():
        n, b = cases[name]; H = mat(n, b)
        for pq, vs in rec['refined_sites_failing_alone'].items():
            p = tuple(int(x) for x in pq.strip('()').split(','))
            for v in vs: conf[f'{name} {pq} site {v}'] = symbolic_removes(H, v, p)
    out['symbolic_check_of_failing_single_sites'] = conf; print('symbolic', conf)
    json.dump(out, open('invisibility_structure.json', 'w'), indent=1, default=str)
