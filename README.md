# QuantumFluxProb — code and certificates

Code for the manuscript "Permanent quantum invisibility in site populations and its removal by diagonal control"
(T. Tuncer, S. Dogan, M. Baygin, M. Doğru). All results are exact computations or simulations; no hardware data.

Version 6.1.0 (2026-12-06), MIT License (see `LICENSE`). Repository: https://github.com/mhmtbygn/QuantumFluxProb (release tag `v6.1.0`). Corresponding author: Sengul Dogan (sdogan@firat.edu.tr).

## Changes in version 6.1.0

- `paper/robust_design.py`: Theorem A.26 corrected; the Hamiltonian and control errors act over the actual duration t(1 + τ_max),
  η = (ε_H + ε_D) t (1 + τ_max) + ε_φ + ‖H − c𝟙‖₂ t τ_max. New combined-deviation validation (Hamiltonian, timing of both signs and
  mask-phase errors together, with a direct propagator check), the two-site timing example, explicit rounding of the products
  u_kᵀ(WA_N) and diag(σ)⁻¹Uᵀ(WA_N) in the joint-leakage bound, and a rigorous lower bound attained by a certified physical
  one-body matrix (ε = 10⁻⁴). Supplementary Tables B21 and B24.
- `paper/hardware_protocol.py`: preparations compiled separately, one compiled evolution block shared by both witness circuits,
  placement on a six-qubit heavy-hex path, post-selection rates and post-selected populations for each preparation. Table B22.
- `paper/decision_rule_calibration.py` (new): calibration of the pre-specified decision rule (permutation test at δ = 0, bootstrap
  interval for TVD(δ = 1) − TVD(δ = 0)), including zero and near-zero control effects, where the percentile interval is
  conservative. The planned experiment uses 10,000 permutations and 10,000 resamples; the calibration uses 1,000 and 2,000. Table B22.
- `paper/v61_exact_checks.py` (new): exact checks of the minimal families (Theorem 3, Proposition 2), exact pair ranks
  (Proposition 1, A.29), the real-hopping population and the two-mask joint rank on the uniform K5. Table B23.
- `paper/make_figures_house.py`, `paper/make_figure6_house.py` (new): journal-style versions of Figures 1–6 in `paper/figures_house/`.
- `paper/verify_independent.py`: checks updated for the v6.1 output format, plus new checks of the corrected bound.
- Re-executed steps and their logs: `run_logs/v610_*.log`; the record is in `complete_verification.json` (`v6_1_0`).
  These runs used Python 3.12.16 on Windows with NumPy 2.5.5, SciPy 1.18.1, SymPy 1.14.0, NetworkX 3.7, python-flint 0.9.0,
  Qiskit 2.6.2 and Matplotlib 3.11.2. All other step artifacts are unchanged from v6.0.0 and are checked by SHA-256.


## Install and run

```
pip install -r requirements.txt          # pinned: numpy, scipy, sympy, mpmath, networkx, matplotlib, pillow, python-flint
python reproduce_complete.py --quick     # 55 steps; writes complete_verification.json and run_logs/
python reproduce_complete.py --full      # same plus the 70-site global replication (tens of minutes, several GB RAM)
python make_manifest.py                  # SHA-256 manifest of all distributed files; checks it against complete_verification.json
```

`complete_verification.json` records, for every step, the command, return code, freshness of the artifact,
run time and SHA-256 of the artifact, plus `n_steps`, `n_passed`, `n_failed`, `n_skipped`.

## Pipeline (55 steps in quick mode)

Steps 1–23 (archived pipeline, root folder and `scaling/`, `device/`): exact rank certificates, symbolic identities,
conjecture tests, conditioning, literature benchmark, extensions, dynamical-tomography replication, scaling benchmarks
(chain/ring 70), robustness, full-vs-sparse FFPC, subcubic certificates, audit, local and global replications,
device-noise and compact/calibrated circuits (simulation), device-count adapters.

Steps 24–51 (`paper/` and `tests/`, results of the present manuscript):

| Step | Script | Manuscript / SI item |
|---|---|---|
| 24 | counterexample.py | 3-site example (third-order reappearance) |
| 25 | observability.py | Theorem A.2, Table B10 |
| 26 | distance_td.py | Theorem A.4, Fig. 1d |
| 27 | degree_theorem_certs.py | Theorem 1 certificates with stored witnesses, Table B8 |
| 28 | open_class_checks.py | open classes and negative controls, Table B9 |
| 29 | settings_tradeoff.py | Fig. 3d, Table B4 |
| 30 | gf9_grid.py | F9 lattice design, Table B5 |
| 31 | physical_benchmarks.py | Table 2, Fig. 4, Tables B1–B3 |
| 32 | calibration_study.py | Fig. 5b, Tables B6–B7 |
| 33 | verify_certificates.py | independent verification of all stored modular certificates |
| 34 | bootstrap_coverage.py | Theorem 2 coverage (exact proofs), Table B13 |
| 35 | multi_constraint.py | 6-regular proofs, 5-regular failures, Table B13 |
| 36 | ffpc_identifiability.py | archived FFPC search (repeated phase draws; superseded by steps 41–42) |
| 37 | certified.py | archived floating-point bounds and best-of-200 random baselines, Table B11, Fig. 3c (superseded by step 43) |
| 38 | robustness_v4.py | model and control errors, flux, frustration, Table B12 |
| 39 | calibration_repeats.py | calibration uncertainty, drift, equal budget, Table B14 |
| 40 | make_figures_v4.py | Figures 1–5 (PNG 600 dpi and PDF) in `paper/figures/` |
| 41 | connected_ffpc_obstruction.py | exact six-site witness (Example A.12) |
| 42 | permanent_invisibility.py | Theorems 3–4, Theorem A.13 to Example A.18, Table B18 (exact supports, exhaustive searches, classification, gluing, removal, four notions) |
| 43 | e2e_certified.py | end-to-end certificate (Arb ball arithmetic, componentwise rounding, SDP dual leakage), gradient A/D designs, adaptive L; Tables B15–B17 |
| 44 | make_figure6.py | Figure 6 |
| 45 | invisibility_structure.py | Theorems A.20–A.22, Proposition A.24: invisibility graph bounds, minimum control, flux and compact localized states; Table B19 |
| 46 | onset_spectral.py | Theorem A.2(vi) (r_ω ≤ N − 1) and Proposition A.25 (onset bounds); Table B20 |
| 47 | robust_design.py | Theorem A.26 (robust certificate, corrected in v6.1) and its validation, shot allocation, time/ridge scan, joint-leakage tightening with certified lower bound, Fisher information (Proposition A.27); Tables B21 and B24 |
| 48 | open_interacting.py | Proposition A.28: symmetry protection, dephasing, loss and weak interactions; Table B22 |
| 49 | hardware_protocol.py | executable six-qubit witness circuits (not run on hardware), shared compiled evolution block, compilation counts, generic-noise simulation with post-selection rates; Table B22 |
| 50 | verify_independent.py | independent verifier for steps 45–49 (no shared code) |
| 51 | run_tests.py | unit and regression tests (pytest), `results/tests.json` |
| 52 | v61_exact_checks.py | minimal families, pair ranks, real-hopping population, two-mask joint rank on K5; Table B23 |
| 53 | decision_rule_calibration.py | type-I error, coverage and power of the six-qubit decision rule, including zero and near-zero control effects; Table B22 |
| 54 | make_figures_house.py | Figures 1, 2, 4, 5 and 6 of the revised manuscript in `paper/figures_house/` |
| 55 | make_figure6_house.py | Figure 3 of the revised manuscript (six-site witness) |

`paper/audit/` holds the scripts of the independent mathematical audit (not part of the pipeline).

## Certificates

Modular certificates use F_10091 with z = 2^10 of multiplicative order 1009 (1009 prime, so the order is exactly 1009).
Sine and cosine weights are z^g ∓ z^(-g). A nonzero maximal minor mod 10091 implies a nonzero minor in Z[ζ_1009] and
hence full column rank at the real phases 2πc/1009. Witness labels are stored in the JSON files; `verify_certificates.py`
rebuilds every matrix with independent integer code. Edge-bootstrap proofs (Theorem 2) use exact rational arithmetic.

## Seeds and tolerances

Seeds: 20261203 (physical benchmarks), 20261204 (calibration), 20261205 (certified bounds and optimized baselines),
20261206 (robustness), 3, 5, 7, 9, 11 (checks); permanent_invisibility.py uses seeds 1 and 5 (random members, perturbations, kicks), e2e_certified.py uses 20261203 (gradient starts) and 11 (Frank–Wolfe starts), make_figure6.py uses 20261203, v61_exact_checks.py uses 20261203 and decision_rule_calibration.py uses 20261206. Numerical ranks use a relative singular-value threshold of 1e-8;
certified bounds use rounding factors γ_k = k·2^-53/(1 − k·2^-53) and 128-bit Arb ball arithmetic (python-flint); every reported bound is rounded outward.

## Known limitations

Non-interacting dynamics; known Hamiltonian; simulations only; Conjecture 1 open in general.
