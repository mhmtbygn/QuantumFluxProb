"""Robust end-to-end certificate under Hamiltonian, control, timing and readout uncertainty (Theorem A.26), checked against
perturbed dynamics; optimal shot allocation; evolution-time and ridge scans; a tighter certified joint-leakage bound;
classical versus quantum Fisher information of the designs (Proposition A.27). Chain of 70 sites, L = 3, 25 settings."""
import json, time, numpy as np, networkx as nx
from math import sqrt, log
import flint
import physical_benchmarks as pb
import e2e_certified as ec
b = pb.b; t0 = time.time(); out = {}
G = nx.path_graph(70); n = 70; npart = 35; H, H0 = pb.ham(G, n); E, pairs, nuis = pb.model(G, n, 3); c = pb.colouring(G, 3, 'path', None)
m, p = pb.ffpc_masks(c); S = len(m); Hx = ec.exact_hamiltonian(G, n)
def build(t, lam=None, masks=m, dm=None):
    if lam is not None: b.LAM = lam
    Uf = b.evolution(H, t); Ux = ec.exact_propagator(Hx, t, n); dU = ec.deltaU(Uf, Ux)
    dm = ec.mask_errors(masks, p) if dm is None else dm
    us, AM, dAM, AN, dAN = ec.design_with_bound(Uf, dU, masks, dm, pairs, nuis)
    W, rank, smin, cond = pb.fit(us, pairs, E); Wf = W.transpose(1, 0, 2).reshape(2 * len(E), -1)
    return Uf, us, AM, dAM, AN, dAN, Wf
t_star = b.fixed_time(H, E); b.LAM = 1e-5
Uf, us, AM, dAM, AN, dAN, Wf = build(t_star)
cert = ec.certify(Wf, us, AM, dAM, AN, dAN, nuis, E, n, npart)
Wn = ec.norm2_upper(Wf); nominal = cert['budgets'][1]['total_norm_any_state']
out['nominal'] = dict(time=t_star, W_norm2_certified=Wn, total_norm_1e4=nominal, per_edge_1e4=cert['budgets'][1]['per_edge_rms_any_state'])
# ---------------- Theorem A.26: robust certificate
HmC = H - np.median(np.linalg.eigvalsh(H)) * np.eye(n); normHc = ec.up(np.linalg.norm(HmC, 2))
def robust_term(eps_H, eps_D, eps_phi, jitter_rel, eps_r, nC):
    # v6.1: the perturbation acts over the actual duration t(1 + tau), so the Duhamel term uses t(1 + tau_max)
    eta = (eps_H + eps_D) * t_star * (1 + jitter_rel) + eps_phi + normHc * jitter_rel * t_star
    model = Wn * sqrt(S) * (2 * eta + eta ** 2) * sqrt(nC)
    readout = Wn * sqrt(S) * eps_r * sqrt(n)
    return eta, ec.up(model), ec.up(readout)
scen = [('ideal controls', 0, 0, 0, 0, 0), ('eps_H = 0.001', 1e-3, 0, 0, 0, 0), ('eps_H = 0.01', 1e-2, 0, 0, 0, 0),
        ('eps_H = 0.01, phase 0.02 rad, jitter 1%, readout 0.002', 1e-2, 0, 0.02, 0.01, 0.002),
        ('eps_H = 0.03, phase 0.05 rad, jitter 3%, readout 0.005', 3e-2, 0, 0.05, 0.03, 0.005)]
rob = []
for name, eH, eD, ephi, jit, er in scen:
    eta, mt, rt = robust_term(eH, eD, ephi, jit, er, npart)
    tot = nominal + mt + rt
    eta_v60 = eH * t_star + eD * t_star + ephi + normHc * jit * t_star
    rob.append(dict(scenario=name, eta=eta, eta_v600_superseded=eta_v60, model_term_norm=mt, readout_term_norm=rt, robust_total_norm=ec.up(tot), robust_per_edge=ec.up(tot / sqrt(len(E)))))
    print(rob[-1], flush=True)
out['robust_certificate'] = rob
# validation against perturbed dynamics: actual deterministic shift ||W (y' - y)|| must not exceed the model term
rng = np.random.default_rng(20261206); fam = pb.families(G, n, H0, np.arange(n, dtype=float), np.random.default_rng(20261203))
states = fam['B Slater ground state, phase-imprinted'] + fam['F weak coherence (thermal beta=0.1, boosted)'] + fam['C Haar-random Slater (dense long range)'][:1]
val = []
for eH in (1e-3, 1e-2, 3e-2):
    for trial in range(3):
        R = np.diag(rng.normal(size=n)); A = nx.to_numpy_array(G) * rng.normal(size=(n, n)); A = (A + A.T) / 2; R = R + A; R *= eH / np.linalg.norm(R, 2)
        Up = b.evolution(H + R, t_star); usp = Up[None] * m[:, None, :]
        worst = 0.0; nC_max = 0
        for C in states:
            y = np.real(np.einsum('ska,ab,skb->sk', us, C, us.conj())); yp = np.real(np.einsum('ska,ab,skb->sk', usp, C, usp.conj()))
            worst = max(worst, float(np.linalg.norm(Wf @ (yp - y).reshape(-1)))); nC_max = max(nC_max, float(np.real(np.trace(C))))
        eta, mt, _ = robust_term(eH, 0, 0, 0, 0, nC_max)
        val.append(dict(eps_H=eH, trial=trial, actual_shift_norm=worst, certified_model_term=mt, ratio=worst / mt, holds=worst <= mt))
# v6.1: combined deviations (Hamiltonian error, timing deviation of either sign, mask-phase errors) acting simultaneously
from scipy.linalg import expm as _expm
for eH, jit, ephi in ((1e-2, 0.01, 0.0), (1e-2, 0.01, 0.02), (1e-2, 0.03, 0.02), (3e-2, 0.03, 0.05)):
    for tau in (jit, -jit):
        for trial in range(3):
            R = np.diag(rng.normal(size=n)); A = nx.to_numpy_array(G) * rng.normal(size=(n, n)); A = (A + A.T) / 2; R = R + A; R *= eH / np.linalg.norm(R, 2)
            Up = b.evolution(H + R, t_star * (1 + tau)); mp = m * np.exp(1j * rng.uniform(-ephi, ephi, size=m.shape)); usp = Up[None] * mp[:, None, :]
            # direct check of the propagator bound, up to the global phase exp(-i c t tau) that drops out of populations
            cph = np.exp(-1j * np.median(np.linalg.eigvalsh(H)) * t_star * tau)
            prop_err = max(float(np.linalg.norm(usp[s_] - cph * us[s_], 2)) for s_ in range(S))
            worst = 0.0; nC_max = 0
            for C in states:
                y = np.real(np.einsum('ska,ab,skb->sk', us, C, us.conj())); yp = np.real(np.einsum('ska,ab,skb->sk', usp, C, usp.conj()))
                worst = max(worst, float(np.linalg.norm(Wf @ (yp - y).reshape(-1)))); nC_max = max(nC_max, float(np.real(np.trace(C))))
            eta, mt, _ = robust_term(eH, 0, ephi, jit, 0, nC_max)
            val.append(dict(eps_H=eH, tau=tau, eps_phi=ephi, trial=trial, propagator_error=prop_err, eta=eta, propagator_ratio=prop_err / eta,
                            actual_shift_norm=worst, certified_model_term=mt, ratio=worst / mt, holds=(worst <= mt) and (prop_err <= eta)))
out['robust_validation'] = val; print('validation max ratio', max(v['ratio'] for v in val), all(v['holds'] for v in val),
                                      'max propagator ratio', max(v.get('propagator_ratio', 0) for v in val), flush=True)
# v6.1: reviewer two-site example, H = 0.1 sigma_x, dH = 0.01 sigma_x, t = 1, tau = 0.05
sx = np.array([[0, 1], [1, 0]], float)
d2 = float(np.linalg.norm(_expm(-1j * 0.11 * sx * 1.05) - _expm(-1j * 0.1 * sx), 2))
out['two_site_timing_example'] = dict(propagator_difference=d2, eta_v600=0.01 * 1 + 0.1 * 1 * 0.05, eta_v610=0.01 * 1 * 1.05 + 0.1 * 1 * 0.05,
                                      v600_bound_holds=d2 <= 0.01 + 0.005, v610_bound_holds=d2 <= 0.0105 + 0.005 + 1e-15)
print('two-site example', out['two_site_timing_example'], flush=True)
# ---------------- optimal shot allocation (Hoeffding term), with and without a fixed calibration share
Wr = Wf.reshape(2 * len(E), S, n); a = (np.abs(Wr).sum(axis=2) ** 2).sum(axis=0)  # a_s = sum_e ||w_es||_1^2
def hoeff(Rs): return sqrt(log(2 * 2 * len(E) / 0.05) / 2 * float((a / Rs).sum()))
alloc = []
for R in (1000, 10000, 50000):
    uni = hoeff(np.full(S, R / S)); opt_R = R * np.sqrt(a) / np.sqrt(a).sum(); opt = hoeff(opt_R)
    alloc.append(dict(copies=R, uniform_hoeffding=uni, optimal_hoeffding=opt, reduction_pct=100 * (1 - opt / uni), max_over_min_share=float(opt_R.max() / opt_R.min())))
out['shot_allocation'] = alloc; print('allocation', alloc[1], flush=True)
# ---------------- evolution time and ridge scans (certified totals, 10^4 copies)
scan = []
for t in (0.3, 0.45, t_star, 0.7, 0.85, 1.0):
    for lam in (1e-6, 1e-5, 1e-4):
        Uf2, us2, AM2, dAM2, AN2, dAN2, Wf2 = build(float(t), lam)
        c2 = ec.certify(Wf2, us2, AM2, dAM2, AN2, dAN2, nuis, E, n, npart)
        scan.append(dict(time=float(t), lam=lam, sigma_min_cert=c2['sigma_min_exact_design_certified_lower'], joint_leak=c2['joint_leakage_certified_upper_any_state'],
                         ridge=c2['ridge_bias_bound_any_state'], per_edge_1e4=c2['budgets'][1]['per_edge_rms_any_state']))
        print('scan', scan[-1], flush=True)
b.LAM = 1e-5
out['time_ridge_scan'] = scan; best = min(scan, key=lambda z: z['per_edge_1e4']); out['time_ridge_best'] = best
# ---------------- tighter certified joint leakage: singular-direction knapsack bound
K, dK = ec.product_with_bound(Wf, AN, dAN)
U_, sig, Vt = np.linalg.svd(K, full_matrices=False)
bks = []
for k in range(len(sig)):
    # v6.1: |fl(u K) - u K_exact| <= gam_m |u||K| + |u| dK (rounding of this product included)
    mK = K.shape[0]; row = U_[:, k] @ K; drow = (ec.gam(mK) * (np.abs(U_[:, k]) @ np.abs(K)) + np.abs(U_[:, k]) @ dK) * (1 + ec.gam(mK + 2))
    Y = ec.herm_from_row(row, nuis, n); dY = ec.herm_from_row(drow, nuis, n); dYa = np.abs(dY.real) + np.abs(dY.imag)
    a1, _, k1, _ = ec.splus_cert(Y, npart); a2, _, k2, _ = ec.splus_cert(-Y, npart)
    pert = min(ec.up(dYa.sum(), dYa.size), ec.up(sqrt(n) * ec.fro_up(dYa)))
    bks.append((max(a1, a2) + pert, max(k1, k2) + pert))
bks = np.array(bks)
# certified constants: rho >= lambda_max(Sig^-1 U^T K K^T U Sig^-1) and sigma_min(U)
# v6.1: Mx_exact = diag(1/sig) U^T K_exact; bound |fl((U/sig)^T K) - Mx_exact| <= u|U/sig|^T|K| (division) + gam_m |U/sig|^T|K| + |U/sig|^T dK
Ds = U_ / sig; Mx = Ds.T @ K; aDs = np.abs(Ds)
dMx = ((ec.u + ec.gam(mK)) * (aDs.T @ np.abs(K)) + aDs.T @ dK) * (1 + ec.gam(mK + 3))
rho_v60 = ec.lmax_upper(Mx @ Mx.T) + ec.fro_up(ec.gram_err(Mx.T))
rho = (sqrt(ec.up(rho_v60)) + ec.fro_up(dMx)) ** 2; rho = ec.up(rho); sU = ec.sigma_min_lower(U_)
def knap(bcol, s2):
    cap = rho * s2; tot = 0.0
    for k in np.argsort(-sig):
        take = min(bcol[k] ** 2, cap * sig[k] ** 2); tot += take; cap -= take / sig[k] ** 2
        if cap <= 0: break
    return sqrt(tot) / sU
s2_any = n / 8; s2_fix = (npart - npart ** 2 / n) / 2
tight_any = ec.up(knap(bks[:, 0], s2_any)); tight_fix = ec.up(knap(bks[:, 1], s2_fix))
lower = cert['joint_leakage_lower_float_estimate_fixed_N']
out['joint_leakage_tightening'] = dict(previous_upper=cert['joint_leakage_certified_upper_any_state'], knapsack_upper_any_state=tight_any, knapsack_upper_fixed_N=tight_fix,
                                       rho=rho, rho_without_product_rounding_v600=rho_v60, sigma_min_U=sU, explicit_state_lower=lower, new_gap_pct=100 * (min(tight_fix, cert['joint_leakage_certified_upper_fixed_N']) / lower - 1))
# multistart Frank-Wolfe lower bound (560 runs): floating-point estimate of the attained joint leakage
i_, j_ = np.array(nuis).T
def th(Cm): z = Cm[i_, j_]; return np.column_stack((z.real, z.imag)).ravel()
def fw(Cm, fixed, it=200):
    f = np.linalg.norm(K @ th(Cm))
    for _ in range(it):
        g = 2 * K.T @ (K @ th(Cm)); w_, V_ = np.linalg.eigh(ec.herm_from_row(g, nuis, n)); Qm = V_[:, -npart:] if fixed else V_[:, w_ > 0]; Cn = Qm @ Qm.conj().T; fn = np.linalg.norm(K @ th(Cn))
        if fn <= f * (1 + 1e-13): break
        Cm, f = Cn, fn
    return f, Cm
starts = []
for k in range(20):
    for sg in (1, -1):
        w_, V_ = np.linalg.eigh(ec.herm_from_row(sg * Vt[k] * sig[k], nuis, n)); starts += [V_[:, -npart:] @ V_[:, -npart:].conj().T, V_[:, w_ > 0] @ V_[:, w_ > 0].conj().T]
rs = np.random.default_rng(5)
for _ in range(200):
    Z = rs.normal(size=(n, n)) + 1j * rs.normal(size=(n, n)); Qz, _ = np.linalg.qr(Z); starts.append(Qz[:, :npart] @ Qz[:, :npart].conj().T)
ms, Cbest = max((fw(Cm, fx) for Cm in starts for fx in (True, False)), key=lambda z: z[0])
out['joint_leakage_tightening'].update(multistart_runs=2 * len(starts), multistart_lower=ms, final_gap_pct=100 * (min(tight_any, cert['joint_leakage_certified_upper_any_state']) / ms - 1))
# v6.1: rigorous lower bound. The stored matrix Cs = (1 - eps) Cbest + (eps/2) 1 (made exactly Hermitian) is certified to satisfy
# 0 < Cs < 1 by Cholesky-based eigenvalue bounds of its real embedding, and its exact leakage ||K_exact theta_N(Cs)|| is bounded
# from below with the enclosure dK of K and the rounding of the product.
eps_s = 1e-4; Cs = (1 - eps_s) * Cbest; Cs = np.triu(Cs, 1); Cs = Cs + Cs.conj().T + np.diag(np.full(n, 0.0)); Cs[np.diag_indices(n)] = (1 - eps_s) * np.real(np.diag(Cbest)) + eps_s / 2
Ce = np.block([[Cs.real, -Cs.imag], [Cs.imag, Cs.real]])
lmin_c = ec.lmin_lower(Ce); lmax_c = ec.lmax_upper(Ce)
thv = th(Cs); vK = K @ thv; mK2 = K.shape[1]
low = float(np.linalg.norm(vK)) * (1 - ec.gam(len(vK) + 2)) - ec.fro_up((ec.gam(mK2) * np.abs(K) + dK) @ np.abs(thv) * (1 + ec.gam(mK2 + 2)))
upper_any = min(tight_any, cert['joint_leakage_certified_upper_any_state'])
out['joint_leakage_tightening'].update(certified_state_lambda_min_lower=lmin_c, certified_state_lambda_max_upper=lmax_c,
    certified_state_physical=bool(lmin_c > 0 and lmax_c < 1), certified_lower=low, certified_gap_pct_upper=100 * (upper_any / low - 1),
    note='multistart_lower is a floating-point estimate; certified_lower is a rigorous lower bound attained by an explicitly certified physical one-body matrix')
print('leak tightening', out['joint_leakage_tightening'], flush=True)
# ---------------- Fisher information at the maximally mixed one-particle state (restricted model, nuisance set to zero)
def edge_crb(AMx, S_):
    F = (n / S_) * AMx.T @ AMx            # per copy; rho = 1/N, multinomial populations
    Q, _ = np.linalg.qr(np.ones((n, 1)))  # remove the trace direction from the population block
    k = AMx.shape[1]; P_ = np.eye(k); P_[k - n:, k - n:] -= Q @ Q.T
    Fi = np.linalg.pinv(P_ @ F @ P_, rcond=1e-12); return np.diag(Fi)[:2 * len(E)]
qcrb = 1 / (2 * n)
designs = {'SparseFFPC': us}
rng2 = np.random.default_rng(20261203); best = None
for _ in range(10):
    rm = np.exp(1j * rng2.uniform(0, 2 * np.pi, (S, n))); usr = Uf[None] * rm[:, None, :]; Wr_ = pb.fit(usr, pairs, E)[0]; sc = float((Wr_ ** 2).sum())
    if best is None or sc < best[0]: best = (sc, usr)
designs['Random local phases (A-optimal of 10)'] = best[1]
fis = {}
for k, usd in designs.items():
    AMx = b.design_rows(usd, pairs).reshape(-1, 2 * len(pairs) + n); crb = edge_crb(AMx, S)
    # variance of the actual (ridge) estimator per copy at the same state: tr(W_s Sigma_s W_s^T) summed / S
    Wd = pb.fit(usd, pairs, E)[0]; p0 = np.full(n, 1 / n); Sig = np.diag(p0) - np.outer(p0, p0)
    var = np.array([sum(Wd[s_, e] @ Sig @ Wd[s_, e] for s_ in range(S)) * S for e in range(2 * len(E))])
    fis[k] = dict(mean_edge_crb_per_copy=float(crb.mean()), qcrb_per_copy=qcrb, mean_efficiency_qcrb_over_crb=float((qcrb / crb).mean()),
                  mean_ridge_variance_per_copy=float(var.mean()), ridge_variance_over_crb=float((var / crb).mean()))
    print('fisher', k, fis[k], flush=True)
out['fisher'] = fis
out['elapsed_s'] = time.time() - t0
json.dump(out, open('robust_design.json', 'w'), indent=1, default=float)
