"""End-to-end certified error bound for SparseFFPC (and for gradient-optimised comparators).

What is certified, and relative to what:
  * the EXACT Hamiltonian of the benchmark, H = -A(G) + diag(2/5 cos(2*pi*g*k + 1/5)), g = (sqrt5-1)/2,
    enclosed in ball arithmetic (python-flint / Arb, 128-bit) -- this also covers the binary64 rounding of H;
  * the EXACT propagator U = exp(-iHt) at the stored binary64 time t (Arb rigorous matrix exponential);
  * the EXACT phase masks exp(2*pi*i*r/p);
  * the STORED binary64 estimator matrix W (the matrix applied to data), treated as exact numbers.
Every floating-point product is bounded componentwise, |fl(AB)-AB| <= gamma_k |A||B|, gamma_k = k u/(1-k u),
u = 2^-53 (Higham, Accuracy and Stability of Numerical Algorithms, 2nd ed., Sec. 3.5); every norm is rounded up.
Symmetric eigenvalue bounds use a floating Cholesky factor and a rigorously bounded residual; the worst-case
leakage uses the SDP dual  max_{0<=C<=I} Tr(YC) = min{Tr P : P >= 0, P >= Y}  with an explicit dual certificate.
Output categories are kept apart: exact / certified / floating-point estimate / simulation."""
import sys, os, json, time, numpy as np, networkx as nx
from math import sqrt, log
import flint
from scipy.optimize import minimize
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import physical_benchmarks as pb
b = pb.b
flint.ctx.prec = 128
u = 2.0 ** -53
def gam(k): return k * u / (1 - k * u)
def up(x, k=1): return float(x) * (1 + gam(k + 2)) + 1e-300           # round a computed nonnegative quantity up
def fro_up(X): return up(np.linalg.norm(X), X.size)

# ---------------- rigorous symmetric eigenvalue bounds ----------------
def lmax_upper(G):
    """Rigorous upper bound on lambda_max of the exact symmetric float matrix G."""
    n = len(G); ev = np.linalg.eigvalsh(G); lt = ev[-1]; sc = max(abs(ev[0]), abs(ev[-1]), 1e-300); tau = lt + 1e-6 * sc
    for _ in range(40):
        T = tau * np.eye(n) - G
        try: L = np.linalg.cholesky(T); break
        except np.linalg.LinAlgError: tau += 1e-4 * sc
    LL = L @ L.T; R = T - LL
    err = fro_up(R) + fro_up(gam(n + 2) * (np.abs(L) @ np.abs(L.T)) * (1 + gam(n + 2))) + fro_up(u * np.abs(T) * np.eye(n) * 2)
    return up(tau) + err
def lmin_lower(G):
    n = len(G); ev = np.linalg.eigvalsh(G); lt = ev[0]; sc = max(abs(ev[0]), abs(ev[-1]), 1e-300); tau = lt - 1e-6 * sc
    for _ in range(40):
        T = G - tau * np.eye(n)
        try: L = np.linalg.cholesky(T); break
        except np.linalg.LinAlgError: tau -= 1e-4 * sc
    LL = L @ L.T; R = T - LL
    err = fro_up(R) + fro_up(gam(n + 2) * (np.abs(L) @ np.abs(L.T)) * (1 + gam(n + 2))) + fro_up(u * np.abs(T) * np.eye(n) * 2)
    return float(tau) - err
def gram_err(X):   # componentwise bound on |fl(X^T X) - X^T X|
    k = X.shape[0]; return gam(k) * (np.abs(X).T @ np.abs(X)) * (1 + gam(k))
def norm2_upper(X):
    """||X||_2 <= sqrt(lambda_max(fl(X X^T)) + ||err||_F)."""
    Xs = X if X.shape[0] <= X.shape[1] else X.T
    G = Xs @ Xs.T; return sqrt(up(lmax_upper(G) + fro_up(gram_err(Xs.T))))
def sigma_min_lower(X):
    G = X.T @ X; v = lmin_lower(G) - fro_up(gram_err(X)); return sqrt(v) if v > 0 else 0.0

# ---------------- worst-case linear functional over physical one-body matrices ----------------
def herm_from_row(row, nuis, n):
    Y = np.zeros((n, n), complex); i, j = np.array(nuis).T; a = row[0::2]; c = row[1::2]
    Y[i, j] = (a + 1j * c) / 2; Y[j, i] = (a - 1j * c) / 2; return Y
def splus_cert(Y, npart=None):
    """Rigorous upper bounds for max_{0<=C<=I} Tr(YC) (=sum lambda_+) and, if npart is given,
    for max_{0<=C<=I, Tr C=npart} Tr(YC) (= Ky Fan sum of the npart largest eigenvalues), via real embedding."""
    n = len(Y); Yh = np.block([[Y.real, -Y.imag], [Y.imag, Y.real]]); m = 2 * n
    lam, V = np.linalg.eigh(Yh); VL = V * lam; R = Yh - VL @ V.T
    eta = fro_up(R) + fro_up(gam(m + 3) * (np.abs(V) * np.abs(lam)) @ np.abs(V.T) * (1 + gam(m + 3)))
    vn = np.sum(V * V, axis=0)
    def dual(mu):           # P = sum_k (lam_k-mu)_+ v_k v_k^T + eta' I  satisfies P >= Yh - mu I
        Fdef = fro_up(V @ V.T - np.eye(m)) + fro_up(gam(m + 2) * np.abs(V) @ np.abs(V.T) * (1 + gam(m + 2)))
        etap = eta + abs(mu) * Fdef if mu != 0 else eta
        tr = up(np.sum(np.maximum(lam - mu, 0) * vn), m) + up(m * etap)
        return 0.5 * (2 * (npart or 0) * mu + tr) if mu != 0 else 0.5 * tr
    sp = dual(0.0); est = 0.5 * float(np.sum(lam[lam > 0]))
    if npart is None: return sp, est
    mu = lam[::-1][2 * npart - 1] if 2 * npart <= m else lam[0]
    kf = min(dual(mu), sp); kfe = 0.5 * float(np.sum(lam[::-1][:2 * npart]))
    return sp, est, kf, kfe

# ---------------- exact model in ball arithmetic ----------------
def exact_hamiltonian(G, n):
    g = (flint.arb(5).sqrt() - 1) / 2; pi = flint.arb.pi(); two5 = flint.arb(2) / 5; one5 = flint.arb(1) / 5
    H = [[flint.arb(0) for _ in range(n)] for _ in range(n)]
    for a, c in G.edges(): H[a][c] = flint.arb(-1); H[c][a] = flint.arb(-1)
    for k in range(n): H[k][k] = two5 * (2 * pi * g * k + one5).cos()
    return H
def exact_propagator(Hx, t, n):
    tt = flint.arb(float(t))
    M = flint.acb_mat([[flint.acb(0, -1) * tt * Hx[i][j] for j in range(n)] for i in range(n)])
    return M.exp()
def deltaU(Uf, Ux):
    n = len(Uf); D = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            D[i, j] = float((flint.acb(complex(Uf[i, j])) - Ux[i, j]).abs_upper())
    return D
def mask_errors(m, p):
    """|m_float - exp(2 pi i r/p)| for every stored mask entry; r is read off the stored phase."""
    r = np.mod(np.rint(np.angle(m) * p / (2 * np.pi)).astype(int), p); out = np.zeros(m.shape)
    assert np.allclose(m, np.exp(2j * np.pi * r / p), atol=1e-12)
    for k in range(p):
        z = (flint.acb(0, 1) * 2 * flint.arb.pi() * k / p).exp()
        for v in np.unique(m[r == k]): out[(r == k) & (m == v)] = float((flint.acb(complex(v)) - z).abs_upper())
    return out

# ---------------- design-matrix perturbation bound ----------------
def design_with_bound(Uf, dU, m, dm, pairs, nuis):
    """Returns float design matrices A_M, A_N (exactly as the pipeline forms them) and entrywise bounds on
    |A_float - A_exact| where A_exact uses the exact propagator and exact masks."""
    us = Uf[None] * m[:, None, :]; s, n = us.shape[:2]
    au = np.abs(us); amask = np.abs(m)[:, None, :]; aU = np.abs(Uf)[None]
    dus = (dU[None] * amask + (aU + dU[None]) * dm[:, None, :] + sqrt(2) * gam(2) * aU * amask) * (1 + gam(4))
    def block(P):
        i, j = np.array(P).T
        dz = (sqrt(2) * gam(2) * au[:, :, i] * au[:, :, j] + dus[:, :, i] * au[:, :, j] + (au[:, :, i] + dus[:, :, i]) * dus[:, :, j]) * (1 + gam(6))
        D = np.empty((s, n, 2 * len(P))); D[:, :, 0::2] = 2 * dz; D[:, :, 1::2] = 2 * dz; return D
    AM = b.design_rows(us, pairs).reshape(-1, 2 * len(pairs) + n)
    dpop = ((2 * au + dus) * dus + 5 * u * au ** 2) * (1 + gam(4))
    dAM = np.concatenate([block(pairs), dpop], axis=2).reshape(-1, 2 * len(pairs) + n)
    AN = b.design_rows(us, nuis)[:, :, :2 * len(nuis)].reshape(-1, 2 * len(nuis)) if nuis else np.zeros((s * n, 0))
    dAN = block(nuis).reshape(-1, 2 * len(nuis)) if nuis else np.zeros((s * n, 0))
    return us, AM, dAM, AN, dAN

def product_with_bound(W, A, dA):
    """fl(W A) and an entrywise bound on |fl(W A) - W A_exact|."""
    k = W.shape[1]; P = W @ A; aW = np.abs(W)
    return P, (gam(k) * (aW @ np.abs(A)) + aW @ dA) * (1 + gam(k + 2))

def certify(Wf, us, AM, dAM, AN, dAN, nuis, E, n, npart, R_list=(1000, 10000, 50000), delta=0.05, s=None):
    out = {}
    nE = len(E); twoE = 2 * nE
    # identifiability of the exact design: sigma_min(A_exact) >= sigma_min(A_float) - ||dA||_F
    smin_f = float(np.linalg.svd(AM, compute_uv=False)[-1]); smin_lo = sigma_min_lower(AM) - fro_up(dAM)
    out['sigma_min_float_estimate'] = smin_f; out['sigma_min_exact_design_certified_lower'] = smin_lo
    # ridge-bias operator P = W A_M - E
    WA, dWA = product_with_bound(Wf, AM, dAM); Pm = WA.copy(); Pm[:, :twoE] -= np.eye(twoE)
    dP = dWA + u * np.abs(Pm); p2 = norm2_upper(Pm) + fro_up(dP)
    out['ridge_operator_norm_certified_upper'] = p2; out['ridge_operator_norm_float_estimate'] = float(np.linalg.norm(Pm, 2))
    out['ridge_bias_bound_any_state'] = up(p2 * sqrt(n)); out['ridge_bias_bound_fixed_N'] = up(p2 * sqrt(npart))
    # leakage operator K = W A_N
    K, dK = product_with_bound(Wf, AN, dAN)
    out['leakage_gain_float_estimate'] = float(np.linalg.norm(K, 2)); out['leakage_gain_certified_upper'] = norm2_upper(K) + fro_up(dK)
    cw = []; cwN = []; est = []; estN = []
    for e in range(twoE):
        Y = herm_from_row(K[e], nuis, n); dY = herm_from_row(dK[e], nuis, n); dYa = np.abs(dY.real) + np.abs(dY.imag)
        pert = min(up(dYa.sum(), dYa.size), up(sqrt(n) * fro_up(dYa)))
        a1, e1, k1, ke1 = splus_cert(Y, npart); a2, e2, k2, ke2 = splus_cert(-Y, npart)
        cw.append(max(a1, a2) + pert); cwN.append(max(k1, k2) + pert); est.append(max(e1, e2)); estN.append(max(ke1, ke2))
    cw = np.array(cw); cwN = np.array(cwN)
    out['worst_case_leakage_coordinatewise_certified'] = dict(norm=up(np.linalg.norm(cw), len(cw)), max=float(cw.max()))
    out['worst_case_leakage_fixed_N_certified'] = dict(norm=up(np.linalg.norm(cwN), len(cwN)), max=float(cwN.max()))
    out['worst_case_leakage_float_estimate'] = dict(norm=float(np.linalg.norm(est)), fixed_N_norm=float(np.linalg.norm(estN)))
    thN = sqrt((npart - npart ** 2 / n) / 2)   # max ||theta_N(C)|| over 0<=C<=I, Tr C = npart
    out['joint_leakage_operator_bound_fixed_N'] = up(out['leakage_gain_certified_upper'] * thN)
    out['joint_leakage_certified_upper_fixed_N'] = min(out['joint_leakage_operator_bound_fixed_N'], out['worst_case_leakage_fixed_N_certified']['norm'])
    out['joint_leakage_operator_bound_any_state'] = up(out['leakage_gain_certified_upper'] * sqrt(n / 8))   # ||theta_N(C)||^2 <= sum_i (c_i-c_i^2)/2 <= N/8
    out['joint_leakage_certified_upper_any_state'] = min(out['joint_leakage_operator_bound_any_state'], out['worst_case_leakage_coordinatewise_certified']['norm'])
    # Frank-Wolfe lower bound for max_C ||K theta_N(C)|| with Tr C = npart  (floating-point estimate of the optimum)
    def theta_vec(C):
        i, j = np.array(nuis).T; z = C[i, j]; return np.column_stack((z.real, z.imag)).ravel()
    def fw(C, it=60, fixed=True):
        f = np.linalg.norm(K @ theta_vec(C))
        for _ in range(it):
            g = 2 * K.T @ (K @ theta_vec(C)); Gm = herm_from_row(g, nuis, n)
            w, V = np.linalg.eigh(Gm); Q = V[:, -npart:] if fixed else V[:, w > 0]; Cn = Q @ Q.conj().T; fn = np.linalg.norm(K @ theta_vec(Cn))
            if fn <= f * (1 + 1e-12): break
            C, f = Cn, fn
        return f
    starts = []
    order = np.argsort(-cw)[:6]
    for e in order:
        w, V = np.linalg.eigh(herm_from_row(K[e], nuis, n)); starts.append(V[:, -npart:] @ V[:, -npart:].conj().T)
    rng = np.random.default_rng(11)
    for _ in range(6):
        Z = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)); Q, _ = np.linalg.qr(Z); starts.append(Q[:, :npart] @ Q[:, :npart].conj().T)
    out['joint_leakage_lower_float_estimate_fixed_N'] = float(max(fw(C) for C in starts))
    out['joint_leakage_lower_float_estimate_any_state'] = float(max(max(fw(C, fixed=False) for C in starts), out['joint_leakage_lower_float_estimate_fixed_N']))
    out['joint_leakage_gap_ratio'] = out['joint_leakage_certified_upper_fixed_N'] / max(out['joint_leakage_lower_float_estimate_fixed_N'], 1e-300)
    # finite-sampling term (Hoeffding over settings, union bound over 2E coordinates), stored W
    S = us.shape[0]; Wr = Wf.reshape(twoE, S, n); l1 = np.abs(Wr).sum(axis=2) * (1 + gam(n))
    fl_apply = gam(S * n) * np.abs(Wf).sum(axis=1) * (1 + gam(S * n))  # rounding of the estimator evaluation, y in [0,1]
    out['estimator_rounding_norm'] = fro_up(fl_apply)
    rows = []
    for R in R_list:
        a = b.allocation(R, S); eps = np.sqrt(log(2 * twoE / delta) / 2 * (l1 ** 2 @ (1 / a))) * (1 + gam(S + 4))
        hn = fro_up(eps)
        tot_any = out['ridge_bias_bound_any_state'] + out['joint_leakage_certified_upper_any_state'] + hn + out['estimator_rounding_norm']
        tot_N = out['ridge_bias_bound_fixed_N'] + out['joint_leakage_certified_upper_fixed_N'] + hn + out['estimator_rounding_norm']
        rows.append(dict(copies=R, hoeffding_norm=hn, hoeffding_max_coordinate=float(eps.max()),
                         total_norm_any_state=up(tot_any), per_edge_rms_any_state=up(tot_any / sqrt(nE)),
                         total_norm_fixed_N=up(tot_N), per_edge_rms_fixed_N=up(tot_N / sqrt(nE))))
    out['budgets'] = rows; return out

# ---------------- gradient-optimised local phase designs (identical constraints) ----------------
def design_and_grad(phi, U, pairs, crit, lam_reg=0.0):
    S, n = phi.shape; m = np.exp(1j * phi); us = U[None] * m[:, None, :]
    A = b.design_rows(us, pairs).reshape(-1, 2 * len(pairs) + n); Gm = A.T @ A + lam_reg * np.eye(A.shape[1])
    Gi = np.linalg.inv(Gm)
    if crit == 'D':
        sgn, ld = np.linalg.slogdet(Gm); f = -ld; dA = -2 * A @ Gi
    else:
        f = np.trace(Gi); dA = -2 * A @ (Gi @ Gi)
    i, j = np.array(pairs).T; z = us[:, :, i] * us[:, :, j].conj()                      # (S,n,P)
    dA3 = dA.reshape(S, n, -1); Rr = dA3[:, :, 0:2 * len(pairs):2]; Ii = dA3[:, :, 1:2 * len(pairs):2]
    q = (Rr * (-2 * z.imag) + Ii * (-2 * z.real)).sum(axis=1)                            # d/dphi_i contributions (S,P)
    g = np.zeros((S, n))
    for s in range(S):
        g[s] += np.bincount(i, weights=q[s], minlength=n) - np.bincount(j, weights=q[s], minlength=n)
    return f, g
def optimise(U, pairs, S, crit, rng, starts, maxiter=300):
    n = U.shape[0]; best = None; runs = []
    for x0 in starts:
        res = minimize(lambda x: design_and_grad(x.reshape(S, n), U, pairs, crit), x0.ravel(), jac=True, method='L-BFGS-B', options=dict(maxiter=maxiter))
        runs.append(dict(final=float(res.fun), iterations=int(res.nit), message=str(res.message), _x=res.x.reshape(S, n)))
        if best is None or res.fun < best[0]: best = (res.fun, res.x.reshape(S, n), res.nit)
    return best + (runs,)

def gradient_check(U, pairs, S, rng):
    n = U.shape[0]; x = rng.uniform(0, 2 * np.pi, (S, n)); out = {}
    for crit in ('D', 'A'):
        f0, g = design_and_grad(x, U, pairs, crit); d = rng.normal(size=x.shape); h = 1e-6
        fp, _ = design_and_grad(x + h * d, U, pairs, crit); fm, _ = design_and_grad(x - h * d, U, pairs, crit)
        out[crit] = float(abs((fp - fm) / (2 * h) - np.sum(g * d)) / max(1e-12, abs(np.sum(g * d))))
    return out

def run_case(name, G, ck, coords, npart, comparators=True, Ls=(3,)):
    n = len(G); H, H0 = pb.ham(G, n); res = {'graph': name, 'N': n, 'particles_fixed_N': npart, 'designs': []}
    t0 = time.time(); Hx = exact_hamiltonian(G, n)
    # check: the binary64 Hamiltonian lies within the enclosure's rounding distance
    dH = max(float((flint.arb(float(H[i, j])) - Hx[i][j]).abs_upper()) for i in range(n) for j in range(n))
    res['max_|H_float - H_exact|'] = dH
    cache = {}
    for L in Ls:
        E, pairs, nuis = pb.model(G, n, L); c = pb.colouring(G, L, ck, coords)
        if ck == 'grid':
            from gf9 import masks_gf9; m = masks_gf9(c); p = 9
        else: m, p = pb.ffpc_masks(c)
        t = b.fixed_time(H, E)
        if t not in cache:
            Ux = exact_propagator(Hx, t, n); Uf = b.evolution(H, t); cache[t] = (Uf, deltaU(Uf, Ux))
        Uf, dU = cache[t]
        dm = mask_errors(m, 3 if ck == 'grid' else p)
        us, AM, dAM, AN, dAN = design_with_bound(Uf, dU, m, dm, pairs, nuis)
        W, rank, smin, cond = pb.fit(us, pairs, E); Wf = W.transpose(1, 0, 2).reshape(2 * len(E), -1)
        cert = certify(Wf, us, AM, dAM, AN, dAN, nuis, E, n, npart)
        rec = dict(design='SparseFFPC', L=L, settings=len(m), time=float(t), prime_or_field=p, max_dU=float(dU.max()), max_dm=float(dm.max()),
                   max_dA=float(max(dAM.max(), dAN.max() if dAN.size else 0)), rank_float=rank, columns=AM.shape[1], cond_float=cond, **cert)
        res['designs'].append(rec)
        print(name, 'L', L, 'S', len(m), 'smin>=%.4f' % cert['sigma_min_exact_design_certified_lower'], '|P|<=%.2e' % cert['ridge_operator_norm_certified_upper'],
              'leak<=%.5f (fixedN %.5f, FW lower %.5f / %.5f)' % (cert['joint_leakage_certified_upper_any_state'], cert['joint_leakage_certified_upper_fixed_N'], cert['joint_leakage_lower_float_estimate_fixed_N'], cert['joint_leakage_lower_float_estimate_any_state']), 'leakgain<=%.2e' % cert['leakage_gain_certified_upper'],
              'per-edge(1e4) %.5f' % cert['budgets'][1]['per_edge_rms_any_state'], '%.0fs' % (time.time() - t0), flush=True)
        if comparators and L == 3:
            rng = np.random.default_rng(20261203); S = len(m)
            res['gradient_check_rel_error'] = gradient_check(Uf, pairs, S, rng)
            phi_ffpc = np.angle(m)
            for crit in ('D', 'A'):
                starts = [phi_ffpc + 1e-3 * rng.normal(size=phi_ffpc.shape)] + [rng.uniform(0, 2 * np.pi, phi_ffpc.shape) for _ in range(4)]
                f0 = design_and_grad(phi_ffpc, Uf, pairs, crit)[0]
                fbest, phi, nit, runs = optimise(Uf, pairs, S, crit, rng, starts)
                gf = np.linalg.norm(design_and_grad(phi_ffpc, Uf, pairs, crit)[1]); gr = np.linalg.norm(design_and_grad(starts[1], Uf, pairs, crit)[1])
                best_random = min(runs[1:], key=lambda z: z['final'])
                for label, ph, fval in ((f'Gradient {crit}-optimal local phases (L-BFGS, best of 5 starts incl. SparseFFPC)', phi, fbest),
                                        (f'Gradient {crit}-optimal local phases (L-BFGS, best of 4 random starts)', best_random['_x'], best_random['final'])):
                    mm = np.exp(1j * ph); dm0 = np.zeros(mm.shape)  # optimised phases are themselves the control values
                    us2, AM2, dAM2, AN2, dAN2 = design_with_bound(Uf, dU, mm, dm0, pairs, nuis)
                    W2, rank2, smin2, cond2 = pb.fit(us2, pairs, E); Wf2 = W2.transpose(1, 0, 2).reshape(2 * len(E), -1)
                    cert2 = certify(Wf2, us2, AM2, dAM2, AN2, dAN2, nuis, E, n, npart)
                    res['designs'].append(dict(design=label, L=L, settings=S, time=float(t), objective_ffpc=float(f0),
                                               objective_optimised=float(fval), runs=[{k: v for k, v in r_.items() if k != '_x'} for r_ in runs],
                                               grad_norm_at_ffpc=float(gf), grad_norm_at_random_start=float(gr), rank_float=rank2, columns=AM2.shape[1], cond_float=cond2, **cert2))
                    print(name, label[:60], 'obj ffpc %.3f -> %.3f' % (f0, fval), 'smin>=%.4f' % cert2['sigma_min_exact_design_certified_lower'],
                          'leak<=%.4f' % cert2['joint_leakage_certified_upper_any_state'], 'per-edge(1e4) %.5f' % cert2['budgets'][1]['per_edge_rms_any_state'],
                          'runs', [round(r_['final'], 3) for r_ in runs], 'grad ffpc %.2e random %.2e' % (gf, gr), flush=True)
    return res

if __name__ == '__main__':
    t0 = time.time(); out = {'u': u, 'arb_precision_bits': 128, 'delta': 0.05, 'cases': []}
    G = nx.path_graph(70)
    out['cases'].append(run_case('Path-70', G, 'path', None, 35, comparators=True, Ls=(1, 2, 3, 4, 5)))
    # adaptive locality radius: choose L minimising the certified total bound at each budget
    ad = {}
    for R_i, R in enumerate((1000, 10000, 50000)):
        rows = [(d['L'], d['settings'], d['budgets'][R_i]['per_edge_rms_any_state']) for d in out['cases'][0]['designs'] if d['design'] == 'SparseFFPC']
        best = min(rows, key=lambda z: z[2]); ad[str(R)] = dict(per_L=rows, chosen_L=best[0], certified_per_edge=best[2])
    out['adaptive_L'] = ad
    g = nx.grid_2d_graph(8, 8); coords = list(g.nodes())
    out['cases'].append(run_case('Square-8x8', nx.convert_node_labels_to_integers(g, ordering='default'), 'grid', coords, 32, comparators=False, Ls=(3,)))
    out['elapsed_s'] = time.time() - t0
    json.dump(out, open('e2e_certified.json', 'w'), indent=1, default=float)
    print('adaptive', {k: (v['chosen_L'], round(v['certified_per_edge'], 5)) for k, v in ad.items()})
