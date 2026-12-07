"""Calibration of the pre-specified decision rule for the six-qubit witness protocol (QuantumFluxProb v6.1.0).

Reads the post-selected population vectors of the two preparations from hardware_protocol.json (generic noise models,
delta = 0 and delta = 1) and simulates repeated experiments with a fixed number of shots per circuit.
Rule (fixed before any hardware run):
  H0 test at delta = 0: two-sample permutation test of equal post-selected distributions, statistic TVD,
      B_PERM label permutations of the pooled post-selected shots, level ALPHA.
  Control effect: percentile bootstrap confidence interval (level 1 - ALPHA, B_BOOT resamples of the post-selected
      counts of each circuit) for Delta = TVD(delta = 1) - TVD(delta = 0); removal supported if the lower limit is > 0.
Reports the empirical type-I error of the permutation test, the mean raw TVD under the null, the coverage of the
bootstrap interval for the model value of Delta and the power, and (v6.1.0) the rate of declared removal and the coverage
when the control effect is zero or small (delta = 1 effect scaled by eps). The planned experiment uses 10,000 permutations and
10,000 bootstrap resamples; this calibration uses 1,000 and 2,000 per simulated experiment. No hardware is accessed.
"""
import json, numpy as np
ALPHA, SHOTS, B_PERM, B_BOOT, N_EXP, SEED = 0.05, 10000, 1000, 2000, 1000, 20261206
def tvd(a, b, na, nb): return 0.5 * np.abs(a / na - b / nb).sum(axis=-1)
def perm_pvalue(ca, cb, rng):
    na, nb = ca.sum(), cb.sum(); pooled = ca + cb; obs = tvd(ca, cb, na, nb)
    A = rng.multivariate_hypergeometric(pooled, na, size=B_PERM); B = pooled - A
    return (1 + np.sum(tvd(A, B, na, nb) >= obs - 1e-12)) / (B_PERM + 1), obs
def boot_tvd(ca, cb, rng):
    na, nb = ca.sum(), cb.sum()
    A = rng.multinomial(na, ca / na, size=B_BOOT); B = rng.multinomial(nb, cb / nb, size=B_BOOT); return tvd(A, B, na, nb)
def experiment(pp0, pm0, pp1, pm1, r0, r1, rng):
    counts = []
    for p, r in ((pp0, r0[0]), (pm0, r0[1]), (pp1, r1[0]), (pm1, r1[1])):
        kept = rng.binomial(SHOTS, r); counts.append(rng.multinomial(kept, p))
    c0p, c0m, c1p, c1m = counts
    pval, t0 = perm_pvalue(c0p, c0m, rng)
    d = boot_tvd(c1p, c1m, rng) - boot_tvd(c0p, c0m, rng)
    lo, hi = np.quantile(d, [ALPHA / 2, 1 - ALPHA / 2]); t1 = tvd(c1p, c1m, c1p.sum(), c1m.sum())
    return pval, t0, t1, lo, hi
def scaled_effect(rec, eps):
    """delta = 1 distributions shrunk towards their mean by the factor eps (eps = 0: no control effect, eps = 1: model effect)."""
    r1 = rec['delta=1.0']; pp1, pm1 = np.array(r1['pop_plus']), np.array(r1['pop_minus']); c1 = (pp1 + pm1) / 2
    qp, qm = c1 + eps * (pp1 - c1), c1 + eps * (pm1 - c1); return qp / qp.sum(), qm / qm.sum()
EPS_GRID = (0.0, 0.02, 0.05, 0.1, 0.2, 0.5)
if __name__ == '__main__':
    hw = json.load(open('hardware_protocol.json')); rng = np.random.default_rng(SEED); out = dict(version='6.1.0', alpha=ALPHA, shots_per_circuit=SHOTS,
        permutations=B_PERM, bootstrap_resamples=B_BOOT, simulated_experiments=N_EXP, seed=SEED, models={})
    for label, rec in hw['generic_noise_simulation'].items():
        r0, r1 = rec['delta=0.0'], rec['delta=1.0']
        pp0, pm0 = np.array(r0['pop_plus']), np.array(r0['pop_minus']); pp1, pm1 = np.array(r1['pop_plus']), np.array(r1['pop_minus'])
        # the null of the permutation test is exact equality; use the common distribution (average) so that H0 holds exactly
        p0 = (pp0 + pm0) / 2; p0 /= p0.sum(); pp1 /= pp1.sum(); pm1 /= pm1.sum()
        delta_true = 0.5 * np.abs(pp1 - pm1).sum() - 0.0
        res = [experiment(p0, p0, pp1, pm1, (r0['postselection_rate_plus'], r0['postselection_rate_minus']),
                          (r1['postselection_rate_plus'], r1['postselection_rate_minus']), rng) for _ in range(N_EXP)]
        P = np.array(res)
        out['models'][label] = dict(model_TVD_delta0=float(0.5 * np.abs(pp0 - pm0).sum()), model_TVD_delta1=float(delta_true),
            type_I_error_permutation=float(np.mean(P[:, 0] <= ALPHA)), mean_raw_TVD_delta0_under_H0=float(P[:, 1].mean()),
            q95_raw_TVD_delta0_under_H0=float(np.quantile(P[:, 1], 0.95)), mean_TVD_delta1=float(P[:, 2].mean()),
            CI_coverage_of_model_Delta=float(np.mean((P[:, 3] <= delta_true) & (delta_true <= P[:, 4]))),
            power_lower_limit_above_zero=float(np.mean(P[:, 3] > 0)), mean_CI=[float(P[:, 3].mean()), float(P[:, 4].mean())])
        print(label, out['models'][label], flush=True)
        # near-zero control effects: the decision variable Delta at zero and small values (TVD is not differentiable at equality,
        # so the nominal coverage of the percentile interval is checked rather than assumed)
        p0n = (pp0 + pm0) / 2; p0n /= p0n.sum(); scen = []
        for eps in EPS_GRID:
            qp, qm = scaled_effect(rec, eps); dtrue = float(0.5 * np.abs(qp - qm).sum())
            R = np.array([experiment(p0n, p0n, qp, qm, (r0['postselection_rate_plus'], r0['postselection_rate_minus']),
                                     (r1['postselection_rate_plus'], r1['postselection_rate_minus']), rng) for _ in range(N_EXP)])
            scen.append(dict(eps=eps, Delta_true=dtrue, removal_declared=float(np.mean(R[:, 3] > 0)),
                             CI_coverage=float(np.mean((R[:, 3] <= dtrue) & (dtrue <= R[:, 4]))), mean_CI=[float(R[:, 3].mean()), float(R[:, 4].mean())]))
            print(label, scen[-1], flush=True)
        out['models'][label]['near_zero_effect_scenarios'] = scen
    json.dump(out, open('decision_rule_calibration.json', 'w'), indent=1)
