"""Symbolic and exact checks of the identities, lemmas and new theorems.

Each block states what it verifies. Exact arithmetic (SymPy, Gaussian integers,
algebraic numbers) is used wherever the statement is an identity; floating-point
checks are marked as illustrations.

  S1  Proposition 1 (quench identities A(D), C(D))            symbolic
  S2  Proposition 2 (kick identities S(D), T(D))              symbolic
  S3  Theorem 1 and Lemma 1 (diagram semantics, mirror)       symbolic
  S4  Theorem 2 (distance theorem)                            exact Gaussian integers
  S5  Corollary 1 / Section 5.3: caging and quench lifting    exact
  S6  Lemma 4 (vertex addition): local minors                 symbolic
  S7  Lemma 5 (join step) for K and for J                     exact algebraic numbers
  S8  Pure-state results (Theorem 8, Propositions 10-11)      symbolic / exact / illustration
  S9  Proposition 4 (light-cone bound)                        floating illustration
"""
import itertools
import json
import os

OUTDIR = os.environ.get("QFP_OUT", "results")
os.makedirs(OUTDIR, exist_ok=True)
import math

import networkx as nx
import numpy as np
import sympy as sp
from scipy.linalg import expm

I = sp.I
RESULTS = {}


def sym_hermitian(G, prefix, diag=True):
    N = G.number_of_nodes()
    M = sp.zeros(N, N)
    for i in range(N):
        if diag:
            M[i, i] = sp.Symbol(f"{prefix}d{i}", real=True)
    for i, j in G.edges():
        x, y = sp.symbols(f"{prefix}x{i}_{j} {prefix}y{i}_{j}", real=True)
        M[i, j] = x + I * y
        M[j, i] = x - I * y
    return M


def ad_pow(H, X, n):
    for _ in range(n):
        X = H * X - X * H
    return X


def deriv(H, rho, i, n):
    """p_i^(n)(0) with hbar = 1."""
    N = H.shape[0]
    P = sp.zeros(N, N)
    P[i, i] = 1
    return sp.expand(I ** n * (rho * ad_pow(H, P, n)).trace())


def incidence(N, E):
    B = sp.zeros(N, len(E))
    for q, (i, j) in enumerate(E):
        B[i, q] = 1
        B[j, q] = -1
    return B


# ---------------------------------------------------------------- S1, S2
def s1_s2():
    G = nx.Graph([(0, 1), (1, 2), (2, 0), (2, 3)])
    N = 4
    E = sorted(tuple(sorted(e)) for e in G.edges())
    H = sym_hermitian(G, "h")
    rho = sym_hermitian(nx.complete_graph(N), "r")
    d = sp.symbols("d0:4", real=True)
    D = sp.diag(*d)
    B = incidence(N, E)
    g = [d[i] - d[j] for i, j in E]
    z = [H[i, j] * rho[j, i] for i, j in E]
    K = [2 * sp.re(sp.expand(x)) for x in z]
    J = [2 * sp.im(sp.expand(x)) for x in z]
    for i in range(N):
        A = sp.Rational(1, 2) * (deriv(H + D, rho, i, 2) - deriv(H, rho, i, 2))
        predA = sp.Rational(1, 2) * sum(B[i, q] * g[q] * K[q] for q in range(len(E)))
        assert sp.expand(sp.expand_complex(A - predA)) == 0
        C = -sp.Rational(1, 2) * (deriv(H + D, rho, i, 3) + deriv(H - D, rho, i, 3) - 2 * deriv(H, rho, i, 3))
        predC = sum(B[i, q] * g[q] ** 2 * J[q] for q in range(len(E)))
        assert sp.expand(sp.expand_complex(C - predC)) == 0
    RESULTS["S1_quench_identities"] = "A(D) = (hbar/2) B diag(g) K and C(D) = B diag(g o g) J hold symbolically (triangle with pendant, general Hermitian H and rho)"
    tau = sp.Symbol("tau", real=True)
    U = sp.diag(*[sp.exp(-I * tau * x) for x in d])
    vp, vm = [], []
    for sgn, store in ((1, vp), (-1, vm)):
        Us = U if sgn == 1 else U.conjugate()
        rk = Us * rho * Us.H
        store.extend(sp.expand(deriv(H, rk, i, 1)) for i in range(N))
    gam = [tau * x for x in g]
    for i in range(N):
        S = (vp[i] + vm[i]) / 2
        T = (vp[i] - vm[i]) / 2
        predS = sum(B[i, q] * sp.cos(gam[q]) * J[q] for q in range(len(E)))
        predT = sum(B[i, q] * sp.sin(gam[q]) * K[q] for q in range(len(E)))
        assert sp.expand(sp.expand_complex(S - predS).rewrite(sp.exp)) == 0
        assert sp.expand(sp.expand_complex(T - predT).rewrite(sp.exp)) == 0
    RESULTS["S2_kick_identities"] = "S(D) = B diag(cos gamma) J and T(D) = B diag(sin gamma) K hold symbolically"
    print("S1, S2: quench and kick identities verified symbolically")


# ---------------------------------------------------------------- S3
def walks(G, a, b, m):
    if m == 0:
        return [[a]] if a == b else []
    return [[a] + w for v in [a] + list(G.neighbors(a)) for w in walks(G, v, b, m - 1)]


def s3():
    G = nx.Graph([(0, 1), (1, 2), (2, 0), (2, 3)])
    H = sym_hermitian(G, "h")
    rho = sym_hermitian(nx.complete_graph(4), "r")
    for n in range(1, 4):
        for i in range(4):
            terms = {}
            total = 0
            for s in range(n + 1):
                pref = I ** n * sp.binomial(n, s) * (-1) ** s
                for k in range(4):
                    for l in range(4):
                        for W in walks(G, k, i, n - s):
                            for W2 in walks(G, i, l, s):
                                w = pref * rho[l, k]
                                for u, v in zip(W, W[1:]):
                                    w *= H[u, v]
                                for u, v in zip(W2, W2[1:]):
                                    w *= H[u, v]
                                terms[(k, l, s, tuple(W), tuple(W2))] = w
                                total += w
            assert sp.expand(total - deriv(H, rho, i, n)) == 0
            for (k, l, s, W, W2), w in terms.items():
                mk = (l, k, n - s, tuple(reversed(W2)), tuple(reversed(W)))
                assert sp.expand(terms[mk] - sp.conjugate(w)) == 0
    RESULTS["S3_semantics_mirror"] = "diagram sum equals nested commutator for n=1,2,3 at every site; mirror pairs are conjugate"
    print("S3: Theorem 1 and Lemma 1 verified symbolically")


# ---------------------------------------------------------------- S3b
def s3b():
    """Lemma 2 (floating illustration): first-order response to H + eps D equals the layer sum."""
    rng = np.random.default_rng(11)
    N = 5
    H = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N)); H = H + H.conj().T
    rho = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N)); rho = rho @ rho.conj().T; rho /= np.trace(rho)
    d = rng.normal(size=N); D = np.diag(d)
    def adp(A, X, n):
        for _ in range(n):
            X = A @ X - X @ A
        return X
    worst = 0
    for n in range(1, 6):
        for i in range(N):
            P = np.zeros((N, N)); P[i, i] = 1
            eps = 1e-6
            num = (1j ** n * np.trace(rho @ adp(H + eps * D, P, n)) - 1j ** n * np.trace(rho @ adp(H - eps * D, P, n))) / (2 * eps)
            lay = sum(1j ** n * np.trace(rho @ adp(H, adp(H, P, q) * (d[:, None] - d[None, :]), n - 1 - q)) for q in range(n))
            worst = max(worst, abs(num - lay) / max(1, abs(lay)))
    assert worst < 1e-5
    RESULTS["S3b_insertion"] = f"Lemma 2 layer sum matches central differences for n=1..5, all sites (relative error {worst:.1e}; floating illustration)"
    print("S3b: Lemma 2 verified numerically")


# ---------------------------------------------------------------- S4
def s4():
    rng = np.random.default_rng(7)
    G = nx.Graph([(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 5)])
    N = 6
    dist = dict(nx.all_pairs_shortest_path_length(G))
    H = sp.zeros(N, N)
    for i, j in G.edges():
        z = int(rng.integers(1, 6)) * (1 if rng.random() < 0.5 else -1) + I * int(rng.integers(-5, 6))
        H[i, j] = z
        H[j, i] = sp.conjugate(z)
    for v in range(N):
        H[v, v] = int(rng.integers(-5, 6))
    Hp = [sp.eye(N)]
    for _ in range(10):
        Hp.append((Hp[-1] * H).applyfunc(sp.expand))
    checked = 0
    for i in range(N):
        P = sp.zeros(N, N)
        P[i, i] = 1
        X = P
        for n in range(0, 9):
            if n > 0:
                X = (H * X - X * H).applyfunc(sp.expand)
            coef = (I ** n * X).applyfunc(sp.expand)
            for k in range(N):
                for l in range(N):
                    r = dist[k][i] + dist[i][l]
                    if n < r:
                        assert coef[k, l] == 0
                    elif n == r:
                        s = dist[i][l]
                        pred = I ** r * sp.binomial(r, s) * (-1) ** s * Hp[r - s][k, i] * Hp[s][i, l]
                        assert sp.expand(coef[k, l] - pred) == 0
                        checked += 1
    RESULTS["S4_distance_theorem"] = f"{checked} triples (i,k,l): zero below r and geodesic formula at r (exact Gaussian integers)"
    print(f"S4: distance theorem verified exactly on {checked} triples")


# ---------------------------------------------------------------- S5
def s5():
    kap, dl = sp.symbols("kappa delta", positive=True)
    H = sp.Matrix([[0, kap, 0, -kap], [kap, 0, kap, 0], [0, kap, 0, kap], [-kap, 0, kap, 0]])  # flux pi
    assert H * H == 2 * kap ** 2 * sp.eye(4)
    rho = sym_hermitian(nx.complete_graph(4), "r")
    rx, ry = sp.Symbol("rx0_2", real=True), sp.Symbol("ry0_2", real=True)
    # unquenched: neither Re rho_02 nor Im rho_02 enters p_0 at any order tested
    for n in range(0, 9):
        dn = deriv(H, rho, 0, n)
        assert sp.expand(sp.diff(dn, rx)) == 0 and sp.expand(sp.diff(dn, ry)) == 0
    D = sp.diag(0, dl, 0, 0)
    Hq = H + D
    assert sp.expand((Hq ** 2)[0, 2]) == 0
    assert sp.expand((Hq ** 3)[0, 2] - kap ** 2 * dl) == 0
    for n in (0, 1, 2):
        dn = deriv(Hq, rho, 0, n)
        assert sp.expand(sp.diff(dn, rx)) == 0 and sp.expand(sp.diff(dn, ry)) == 0
    d3 = deriv(Hq, rho, 0, 3)
    c3 = sp.expand(sp.diff(d3, ry))
    assert c3 != 0 and sp.expand(sp.diff(d3, rx)) == 0
    RESULTS["S5_caging_quench"] = ("flux-pi square: rho_02 never enters p_0 for n<=8; with D=diag(0,delta,0,0) "
                                   "Im rho_02 enters p_0 first at n=3 with coefficient " + str(sp.factor(c3)) + " (geometric threshold r=2 unchanged)")
    print("S5: caging and quench lifting verified exactly")


# ---------------------------------------------------------------- S6
def s6():
    for k in range(1, 7):
        # K: profile r puts phase pi/2 on the r-th neighbour, 0 elsewhere; row at v = -sin(pi/2)=-1 on edge r
        M = sp.Matrix(k, k, lambda r, e: sp.sin(0 - (sp.pi / 2 if e == r else 0)))
        assert abs(M.det()) == 1
        # J: baseline row plus k-1 cosine rows, phase pi on one neighbour
        rows = [[1] * k] + [[sp.cos(0 - (sp.pi if e == r else 0)) for e in range(k)] for r in range(k - 1)]
        assert sp.Matrix(rows).det() != 0
        # quench current: baseline plus k-1 rows with weights (d_v - d_u)^2, d = 1 on one neighbour
        rows = [[1] * k] + [[(0 - (1 if e == r else 0)) ** 2 for e in range(k)] for r in range(k - 1)]
        assert sp.Matrix(rows).det() != 0
    RESULTS["S6_vertex_addition"] = "local k x k witness minors nonzero for K (sine), J (baseline+cosine) and C (baseline+g^2), k=1..6"
    print("S6: vertex-addition witnesses verified")


# ---------------------------------------------------------------- S7
def blockK(n, E, ph):
    M = sp.zeros(n, len(E))
    for q, (i, j) in enumerate(E):
        w = sp.sin(ph[i] - ph[j])
        M[i, q] += w
        M[j, q] -= w
    return M


def blockW(n, E, w):
    M = sp.zeros(n, len(E))
    for q, (i, j) in enumerate(E):
        M[i, q] += w[q]
        M[j, q] -= w[q]
    return M


def joinK(N, m):
    x, y = N, N + 1
    E = [(x, v) for v in range(N)] + [(y, v) for v in range(N)] + [(x, y)]
    rows = []
    for r in range(m):
        ph = [None] * (N + 2)
        ph[x], ph[y] = 0, sp.pi / 2
        for v in range(N):
            th = (sp.pi / 2 if v % 2 == 0 else 0) if v // 2 == r else -sp.pi / 4
            ph[v] = -th
        M = blockK(N + 2, E, ph)
        rows += [M.row(x), M.row(y)]
    P = blockK(N + 2, E, [0] * N + [sp.pi / 4, -sp.pi / 4])
    return sp.Matrix.vstack(*rows, P), len(E)


def joinJ(N):
    m = (N - 1) // 2
    x, y = N, N + 1
    E = [(x, v) for v in range(N)] + [(y, v) for v in range(N)] + [(x, y)]
    Bb = blockW(N + 2, E, [1] * len(E))
    rows = [Bb.row(x), Bb.row(y)]
    for r in range(m):
        ph = [0] * (N + 2)
        ph[y] = sp.pi / 3
        for v in range(N):
            th = sp.pi if v == 2 * r + 1 else (sp.pi / 3 if v == 2 * r + 2 else 0)
            ph[v] = -th
        M = blockW(N + 2, E, [sp.cos(ph[i] - ph[j]) for i, j in E])
        rows += [M.row(x), M.row(y)]
    ph = [0] * N + [sp.pi, sp.pi / 2]
    P = blockW(N + 2, E, [1 - sp.cos(ph[i] - ph[j]) for i, j in E])
    return sp.Matrix.vstack(*rows, P), len(E)


def s7():
    okK = []
    for N in range(1, 11):
        m = (N + 1) // 2
        A, c = joinK(N, m)
        assert A.rank(simplify=True) == c
        okK.append(N)
    okJ = []
    for N in range(1, 16, 2):
        A, c = joinJ(N)
        assert A.rank() == c
        okJ.append(N)
    RESULTS["S7_join_step"] = {"K_witness_full_rank_for_N": okK, "J_witness_full_rank_for_odd_N": okJ,
                               "note": "the witness matrices are those of the proofs of Lemma 5; the proofs give the result for all N"}
    print(f"S7: join-step witnesses full rank (K: N={okK[0]}..{okK[-1]}, J: odd N={okJ[0]}..{okJ[-1]})")


# ---------------------------------------------------------------- S8
def s8():
    out = {}
    # (a) Jacobian identities for pure states, symbolic, on a 4-cycle with a chord
    G = nx.Graph([(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)])
    E = sorted(tuple(sorted(e)) for e in G.edges())
    N = 4
    th = sp.symbols("theta0:4", real=True)
    a = sp.symbols("a0:4", positive=True)
    h = {e: sp.Symbol(f"h{e[0]}{e[1]}", positive=True) * sp.exp(I * sp.Symbol(f"al{e[0]}{e[1]}", real=True)) for e in E}
    psi = [a[k] * sp.exp(I * th[k]) for k in range(N)]
    z = [h[(i, j)] * psi[j] * sp.conjugate(psi[i]) for i, j in E]
    K = sp.Matrix([2 * sp.re(sp.expand_complex(x)) for x in z])
    J = sp.Matrix([2 * sp.im(sp.expand_complex(x)) for x in z])
    B = incidence(N, E)
    gam = sp.symbols("g0:5", real=True)
    Lap = lambda w: B * sp.diag(*w) * B.T
    jac = lambda v: v.jacobian(sp.Matrix(th))
    assert sp.simplify(jac(B * J) + Lap(list(K))) == sp.zeros(N, N)
    S = B * sp.diag(*[sp.cos(g) for g in gam]) * J
    T = B * sp.diag(*[sp.sin(g) for g in gam]) * K
    assert sp.simplify(jac(S) + Lap([sp.cos(gam[q]) * K[q] for q in range(5)])) == sp.zeros(N, N)
    assert sp.simplify(jac(T) - Lap([sp.sin(gam[q]) * J[q] for q in range(5)])) == sp.zeros(N, N)
    out["jacobian"] = "d(BJ)/dtheta = -L(K), dS/dtheta = -L(cos(gamma) o K), dT/dtheta = L(sin(gamma) o J) (symbolic, hbar=1)"

    # (b) zero-population counterexample on a path 0-1-2
    phi, kap = sp.symbols("phi kappa", real=True)
    H = sp.Matrix([[0, kap, 0], [kap, 0, kap], [0, kap, 0]])
    ps = sp.Matrix([1, 0, sp.exp(I * phi)]) / sp.sqrt(2)
    rho = ps * ps.H
    dvec = sp.symbols("d0:3", real=True)
    tau = sp.Symbol("tau", real=True)
    U = sp.diag(*[sp.exp(-I * tau * x) for x in dvec])
    for i in range(3):
        assert sp.diff(sp.simplify(deriv(H, U * rho * U.H, i, 1)), phi) == 0
    p2 = sp.simplify(deriv(H, rho, 1, 2))
    assert sp.diff(p2, phi) != 0
    out["zero_population"] = f"path with empty middle site: first derivatives after any kick are independent of phi; p_1''(0) = {p2}"

    # (c) tree reconstruction from baseline and one kick pair (floating illustration)
    rng = np.random.default_rng(3)
    T6 = nx.random_labeled_tree(7, seed=4) if hasattr(nx, "random_labeled_tree") else nx.random_tree(7, seed=4)
    Et = sorted(tuple(sorted(e)) for e in T6.edges())
    Hn = np.zeros((7, 7), complex)
    for i, j in Et:
        Hn[i, j] = rng.normal() + 1j * rng.normal()
        Hn[j, i] = np.conj(Hn[i, j])
    psi = rng.normal(size=7) + 1j * rng.normal(size=7)
    psi /= np.linalg.norm(psi)
    Bt = np.zeros((7, 6))
    for q, (i, j) in enumerate(Et):
        Bt[i, q], Bt[j, q] = 1, -1
    zt = np.array([Hn[i, j] * psi[j] * np.conj(psi[i]) for i, j in Et])
    Jt, Kt = 2 * zt.imag, 2 * zt.real
    ph = rng.uniform(0, 2 * np.pi, 7)
    gt = np.array([ph[i] - ph[j] for i, j in Et])
    base, Tt = Bt @ Jt, Bt @ (np.sin(gt) * Kt)
    Jr = np.linalg.lstsq(Bt, base, rcond=None)[0]
    Kr = np.linalg.lstsq(Bt * np.sin(gt), Tt, rcond=None)[0]
    zr = (Kr + 1j * Jr) / 2
    p = np.abs(psi) ** 2
    rec = np.zeros(7, complex)
    rec[0] = np.sqrt(p[0])
    for u, v in nx.bfs_edges(T6, 0):
        q = Et.index(tuple(sorted((u, v))))
        i, j = Et[q]
        rji = zr[q] / Hn[i, j]          # rho_ji = psi_j conj(psi_i)
        if (u, v) == (i, j):
            rec[v] = rji / np.conj(rec[u])
        else:
            rec[v] = np.conj(rji) / np.conj(rec[u])
    fid = abs(np.vdot(rec, psi))
    assert abs(fid - 1) < 1e-10
    out["tree_reconstruction"] = f"random 7-site tree: |<psi_rec|psi>| = {fid:.12f} (floating illustration)"

    # (d) exceptional pair on a 4-cycle (Theorem 8(3)): two pure states, identical data
    gam4 = np.array([np.pi / 2, np.pi / 2, np.pi / 6, -7 * np.pi / 6])   # sums to zero: a gradient
    lam = 0.2
    aa, bb = np.arccos(lam * 2 * 1), np.arccos(lam * 2 * 2)               # R_e = 1/2 for p_i = 1/4, |H|=1
    chi = np.array([aa, -aa, bb, -bb])
    Ec = [(0, 1), (1, 2), (2, 3), (3, 0)]
    Bc = np.zeros((4, 4))
    for q, (i, j) in enumerate(Ec):
        Bc[i, q], Bc[j, q] = 1, -1

    def data(ch):
        Kc, Jc = 0.5 * np.cos(ch), 0.5 * np.sin(ch)
        return np.concatenate([Bc @ Jc, Bc @ (np.cos(gam4) * Jc), Bc @ (np.sin(gam4) * Kc)])

    def state(ch):
        th = np.zeros(4)
        for q, (i, j) in enumerate(Ec[:3]):
            th[j] = th[i] + ch[q]      # chi_e = theta_j - theta_i for real H
        assert abs(((th[0] - th[3]) - ch[3] + np.pi) % (2 * np.pi) - np.pi) < 1e-12
        return 0.5 * np.exp(1j * th)

    s1, s2 = state(chi), state(np.pi - chi)
    assert np.allclose(data(chi), data(np.pi - chi))
    assert np.allclose(data(chi)[8:], 0)       # T(D) = 0, as required by the theorem
    overlap = abs(np.vdot(s1, s2))
    assert overlap < 0.99
    out["cycle_exceptional_pair"] = f"C4, real H, gamma=(pi/2,pi/2,pi/6,-7pi/6): two pure states with identical (BJ,S,T); |<psi1|psi2>| = {overlap:.4f}"
    RESULTS["S8_pure_states"] = out
    print("S8: pure-state identities, counterexample and exceptional pair verified")


# ---------------------------------------------------------------- S9
def s9():
    rng = np.random.default_rng(7)
    G = nx.Graph([(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 5)])
    N = 6
    dist = dict(nx.all_pairs_shortest_path_length(G))
    H = np.zeros((N, N), complex)
    for u, v in G.edges():
        z = rng.normal() + 1j * rng.normal()
        H[u, v], H[v, u] = z, np.conj(z)
    H += np.diag(rng.normal(size=N))
    ev = np.linalg.eigvalsh(H)
    nrm = (ev[-1] - ev[0]) / 2      # ||H - c|| at the midpoint c
    worst = 0
    tail = lambda r, x: math.exp(x) - sum(x ** m / math.factorial(m) for m in range(r))
    for t in (0.05, 0.2, 0.5, 1.0, 2.0):
        U = expm(-1j * H * t)
        x = nrm * t
        for i, k, l in itertools.product(range(N), repeat=3):
            lhs = abs(U[i, k] * np.conj(U[i, l]))
            rhs = tail(dist[k][i], x) * tail(dist[i][l], x)
            assert lhs <= rhs + 1e-12
            if rhs > 1e-14:
                worst = max(worst, lhs / rhs)
    RESULTS["S9_light_cone"] = f"bound holds at all (t,i,k,l); largest ratio {worst:.3f} (floating illustration)"
    print("S9: light-cone bound holds on all tested triples")


if __name__ == "__main__":
    s1_s2()
    s3()
    s3b()
    s4()
    s5()
    s6()
    s7()
    s8()
    s9()
    json.dump(RESULTS, open(os.path.join(OUTDIR, "results_symbolic.json"), "w"), indent=1)
