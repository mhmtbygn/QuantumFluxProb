"""Small illustrative experiments for the noise, finite-time and finite-pulse results.

Units: hbar = 1. All experiments are deterministic (fixed seeds) and small.
They illustrate analytic bounds proved in the manuscript; they are not proofs.

  N1  Small-kick conditioning (Proposition 7): sigma_min ~ tau^3 when m < m^D,
      ~ tau when m >= m^D (real coherences); ~ tau^2 for currents.
  N2  Least-squares error bound and mean-square formula (Proposition 6).
  N3  Phase-control error: perturbation bound (Proposition 6).
  N4  Finite differences with shot noise (Proposition 8): truncation bound and
      optimal sampling interval.
  N5  Finite-duration kicks with the natural Hamiltonian active (Proposition 9).
  N6  Bounded-phase design: sigma_min of random versus best-of-search profiles.
"""
import json
import os

OUTDIR = os.environ.get("QFP_OUT", "results")
os.makedirs(OUTDIR, exist_ok=True)

import networkx as nx
import numpy as np
from scipy.linalg import expm

import quantumfluxprob as q

RES = {}


def slope(x, y):
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])


def n1():
    rng = np.random.default_rng(0)
    taus = np.logspace(-3, -1.5, 7)
    out = {}
    for name, G, ms in (("K4", nx.complete_graph(4), (2, 3)), ("C6", nx.cycle_graph(6), (2,)),
                        ("K5", nx.complete_graph(5), (3, 4))):
        n, E = G.number_of_nodes(), q.edges_of(G)
        for m in ms:
            D = rng.normal(size=(m, n))
            s = [q.stacked_sigma_min(n, E, t * D, "K") for t in taus]
            out[f"{name} K m={m}"] = round(slope(taus, s), 3)
        mJ = q.arboricity(G) - 1 if name != "C6" else 1
        D = rng.normal(size=(mJ, n))
        s = [q.stacked_sigma_min(n, E, t * D, "J") for t in taus]
        out[f"{name} J m={mJ}"] = round(slope(taus, s), 3)
    RES["N1_small_kick_slopes"] = out
    print("N1 log-log slopes of sigma_min versus tau:", out)


def n2():
    rng = np.random.default_rng(1)
    G = nx.petersen_graph()
    n, E = 10, q.edges_of(G)
    A = q.real_matrix(n, E, rng.uniform(0, 2 * np.pi, (2, n)), "K")
    sv = np.linalg.svd(A, compute_uv=False)
    x = rng.normal(size=len(E))
    sig = 1e-3
    errs, viol = [], 0
    for _ in range(300):
        eps = sig * rng.normal(size=A.shape[0])
        xh = np.linalg.lstsq(A, A @ x + eps, rcond=None)[0]
        e = np.linalg.norm(xh - x)
        errs.append(e ** 2)
        viol += e > np.linalg.norm(eps) / sv[-1] + 1e-15
    pred = sig ** 2 * np.sum(sv ** -2.0)
    RES["N2_least_squares"] = {"sigma_min": float(sv[-1]), "kappa": float(sv[0] / sv[-1]),
                               "bound_violations": int(viol), "mse_empirical": float(np.mean(errs)),
                               "mse_formula": float(pred)}
    print("N2", RES["N2_least_squares"])


def n3():
    rng = np.random.default_rng(2)
    G = nx.complete_graph(6)
    n, E = 6, q.edges_of(G)
    m = 3
    ph = rng.uniform(0, 2 * np.pi, (m, n))
    A = q.real_matrix(n, E, ph, "K")
    smin = np.linalg.svd(A, compute_uv=False)[-1]
    dmax = 5
    out = []
    for dphi in (1e-4, 1e-3, 1e-2):
        worst_ratio = 0
        for _ in range(50):
            At = q.real_matrix(n, E, ph + rng.uniform(-dphi, dphi, ph.shape), "K")
            normE = np.linalg.norm(At - A, 2)
            bound = 2 * dphi * np.sqrt(2 * dmax * m)
            worst_ratio = max(worst_ratio, normE / bound)
        out.append({"delta_phi": dphi, "max ||E||/bound": round(float(worst_ratio), 3),
                    "bound/sigma_min": float(2 * dphi * np.sqrt(2 * dmax * m) / smin)})
    RES["N3_phase_errors"] = {"sigma_min": float(smin), "rows": out}
    print("N3", RES["N3_phase_errors"])


def ring_system(seed=4, N=5):
    rng = np.random.default_rng(seed)
    H = np.zeros((N, N), complex)
    for i in range(N):
        j = (i + 1) % N
        H[i, j] = rng.uniform(0.5, 1.5) * np.exp(1j * rng.uniform(0, 2 * np.pi))
        H[j, i] = np.conj(H[i, j])
    H += np.diag(rng.normal(scale=0.3, size=N))
    psi = rng.normal(size=N) + 1j * rng.normal(size=N)
    psi /= np.linalg.norm(psi)
    rho = np.outer(psi, psi.conj())
    ev = np.linalg.eigvalsh(H)
    return H, rho, ev[-1] - ev[0]


def pops(H, rho, t):
    U = expm(-1j * H * t)
    return np.real(np.diag(U @ rho @ U.conj().T))


def n4():
    rng = np.random.default_rng(5)
    H, rho, Lam = ring_system()
    pdot = np.real(np.diag(-1j * (H @ rho - rho @ H)))
    p0 = np.real(np.diag(rho))
    # truncation: forward difference versus bound (delta/2) Lam^2
    trunc = []
    for dl in np.logspace(-3, -0.5, 6):
        err = np.max(np.abs((pops(H, rho, dl) - p0) / dl - pdot))
        trunc.append({"delta": float(dl), "error": float(err), "bound": float(dl / 2 * Lam ** 2)})
        assert err <= dl / 2 * Lam ** 2 + 1e-12
    # shot noise: n shots at each time; p(0) known (pre-kick populations)
    nshots = 10000
    grid = np.logspace(-2.2, -0.2, 11)
    rmse1, rmse2 = [], []
    for dl in grid:
        p1, p2 = pops(H, rho, dl), pops(H, rho, 2 * dl)
        e1, e2 = [], []
        for _ in range(200):
            c1 = rng.multinomial(nshots, p1 / p1.sum()) / nshots
            c2 = rng.multinomial(nshots, p2 / p2.sum()) / nshots
            e1.append(np.sum(((c1 - p0) / dl - pdot) ** 2))
            e2.append(np.sum(((-3 * p0 + 4 * c1 - c2) / (2 * dl) - pdot) ** 2))
        rmse1.append(float(np.sqrt(np.mean(e1))))
        rmse2.append(float(np.sqrt(np.mean(e2))))
    pdd = np.real(np.diag(-(H @ (H @ rho - rho @ H) - (H @ rho - rho @ H) @ H)))
    var = np.sum(p0 * (1 - p0)) / nshots
    d_plug = (4 * var / np.sum(pdd ** 2)) ** 0.25
    d1 = 1 / (Lam * nshots ** 0.25)
    d2 = (17 / (32 * nshots)) ** (1 / 6) / Lam
    RES["N4_finite_differences"] = {
        "spectral_width": float(Lam), "truncation": trunc, "shots": nshots, "delta_grid": grid.tolist(),
        "rmse_first_order": rmse1, "rmse_second_order": rmse2,
        "empirical_best_delta_first": float(grid[int(np.argmin(rmse1))]), "analytic_delta_star_first": float(d1), "plugin_delta_first": float(d_plug),
        "empirical_best_delta_second": float(grid[int(np.argmin(rmse2))]), "analytic_delta_star_second": float(d2)}
    print("N4 best delta (first order): empirical %.4f, worst-case analytic %.4f, plug-in %.4f; (second order): empirical %.4f, worst-case analytic %.4f"
          % (grid[int(np.argmin(rmse1))], d1, d_plug, grid[int(np.argmin(rmse2))], d2))


def n5():
    rng = np.random.default_rng(6)
    H, rho, Lam = ring_system(seed=8)
    N = H.shape[0]
    phi = rng.uniform(0, 2 * np.pi, N)           # target kick phases tau d / hbar
    Uid = np.diag(np.exp(-1j * phi))
    pd = lambda r: np.real(np.diag(-1j * (H @ r - r @ H)))
    ideal = pd(Uid @ rho @ Uid.conj().T)
    rows = []
    for tk in (1e-3, 1e-2, 1e-1):
        Dk = np.diag(phi / tk)
        U = expm(-1j * tk * (H + Dk))
        err = np.max(np.abs(pd(U @ rho @ U.conj().T) - ideal))
        rows.append({"kick_duration": tk, "max_error": float(err), "bound": float(tk * Lam ** 2)})
        assert err <= tk * Lam ** 2 + 1e-12
    RES["N5_finite_pulse"] = rows
    print("N5", rows)


def n6():
    rng = np.random.default_rng(7)
    G = nx.complete_graph(6)
    n, E = 6, q.edges_of(G)
    out = {}
    for gmax in (np.pi / 8, np.pi / 4, np.pi / 2, np.pi):
        best, vals = 0, []
        for _ in range(400):
            ph = rng.uniform(-gmax / 2, gmax / 2, (3, n))   # vertex phases in a box: |gamma_e| <= gmax
            s = q.stacked_sigma_min(n, E, ph, "K")
            vals.append(s)
            best = max(best, s)
        out[f"box {gmax:.3f}"] = {"median_random": float(np.median(vals)), "best_of_400": float(best),
                                  "upper_bound sqrt(2m) sin(min(gmax,pi/2))": float(np.sqrt(6) * np.sin(min(gmax, np.pi / 2)))}
    for m in (3, 4, 5, 6):
        vals = [q.stacked_sigma_min(n, E, rng.uniform(0, 2 * np.pi, (m, n)), "K") for _ in range(200)]
        out[f"unrestricted m={m}"] = {"median_random": float(np.median(vals))}
    RES["N6_bounded_design"] = out
    print("N6", out)


if __name__ == "__main__":
    n1()
    n2()
    n3()
    n4()
    n5()
    n6()
    json.dump(RES, open(os.path.join(OUTDIR, "results_noise.json"), "w"), indent=1)
