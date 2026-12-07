# QuantumFluxProb code package

Exact and symbolic verification for the manuscript
"Graph-dependent reconstruction of hidden quantum currents from population dynamics under diagonal phase interventions".

## Run everything

```
pip install -r requirements.txt
python reproduce_all.py
```

The run takes about one minute. Per-script outputs go to `results/` (or to the folder named in the environment variable `QFP_OUT`), and the summary `verification_results.json` is written next to the scripts. Each script can also be run alone.

## Files

| File | Purpose |
|---|---|
| `quantumfluxprob.py` | Observation maps, lattice weight tables, exact integer rank, arboricity, degeneracy, Table-1 graphs |
| `exact_rank_certificates.py` | Re-verifies all stored certificates exactly over the integers (39 Table-1 certificates, K4 matrices of eqs. (102)–(103), 1990 small-graph certificates, complete-graph current certificates for 9 ≤ N ≤ 16, quench-current certificates, orientation and global-phase invariance) |
| `symbolic_verification.py` | S1–S9: quench and kick identities, diagram semantics and mirror lemma, insertion lemma, distance theorem (exact Gaussian integers), caging and quench lifting, vertex-addition and join witnesses, pure-state Jacobian, exceptional pair and zero-population example, light-cone bound |
| `conjecture_tests.py` | Bounded regeneration of certificates for all 995 connected graphs with N ≤ 7 and classification by the analytic result that covers each graph |
| `noise_stability.py` | Small illustrative experiments N1–N6 (conditioning, error bounds, phase errors, finite differences, finite pulses, bounded-phase design) |
| `reproduce_all.py` | Runs all five verification scripts |
| `certificates.json`, `atlas_certificates.json`, `extra_certificates.json` | Stored certificates |
| `results/results_*.json`, `verification_results.json` | Outputs of the last run |

## Conventions

Edges (i, j) with i < j; incidence B[i,e] = +1, B[j,e] = -1. Kick phases tau d_i / hbar = 2 pi c_i / L with lattice labels c_i in Z_L (L = 4 or 6). Integer weight tables are listed in `quantumfluxprob.LUT`. A full-column-rank certificate at one configuration proves generic injectivity for that graph (real analyticity). Random rank tests are never used as proofs; the noise experiments are illustrations of proved bounds. No experimental hardware data are used.

## Extended revision

`advanced_verification.py` checks 32 local join witnesses (cosine and squared-difference), four additional full-rank complete-graph certificates over the prime field with modulus 1000003, projected cubic conditioning, and bounded local D-optimal phase design. Modular full rank of an integer matrix is an exact certificate of full rank over the rationals. The numerical design runs do not prove global optimality. The general arboricity conjecture remains open. The pinned environment was tested with Python 3.13.5.

## Recent-literature benchmark (2026)
Run `python literature_benchmark.py` to verify the 1,990 integer PSD embeddings and compare six graphs under identical finite-time setting counts. The random-time and greedy-time baselines are restricted adaptations of Kiser et al. and Peruzzo et al., not reproductions of their full protocols. Conditional RMSE assumes known diagonal and zero nonedge coherences; nuisance rank is separately reported. Results are in `results/results_literature.json`.

## Extended verification

`extension.py` adds 140 distinct labelled connected graphs (8–14 vertices), 420 exact modular full-rank certificates, and the finite-field phase-cycling population benchmark with unknown diagonals and nonedge coherences. The five-graph benchmark uses a shared ridge inverse and balanced shots; external-method implementations are explicitly graph adaptations, not author-code reproductions. The separate `peruzzo_replication.py` independently checks the literal four-spin example from arXiv:2509.24636v2 with exact rational and modular Krylov closure. The corrected implementation uses all onsite X, Y and Z terms and nearest-neighbour XX and ZZ terms in Eq. (25). Exact ranks are 247 (unitary) and 256 (dissipative), versus 246 and 256 as reported. The earlier XX+YY+ZZ-only model was incorrect and its ranks are withdrawn. The eight original scripts were run in the EXTENDED revision; the corrected Peruzzo script was rerun in the current revision. General arboricity equality, global phase optimality and laboratory validation remain open. See `verification_results.json` and the `results/` directory.

## SCALABLE extension (new)
Run from the package root:

``
OPENBLAS_NUM_THREADS=1 python scaling/scale_benchmark.py
OPENBLAS_NUM_THREADS=1 python scaling/robustness.py
OPENBLAS_NUM_THREADS=1 python scaling/full_comparison.py
OPENBLAS_NUM_THREADS=1 python scaling/subcubic_certificates.py
``

Each script writes results next to itself. The scale experiment uses the exact expected shot risk of linear estimators, not measured laboratory data or sampled trajectories. The three methods share total copy budgets and the same truncated ridge estimator. The Kiser-inspired random potential/time control and the fixed-H time grid are not reproductions of the full published methods. The Gaussian state distribution is synthetic; the 5% ideal result is not uniform in states or calibration. Full versus sparse phase cycling is evaluated on another independent ensemble. The subcubic theorem is analytical; modular certificates check specific examples. The arbitrary-graph conjecture remains open. Old verification_results.json refers to the earlier EXTENDED scripts; the four new scripts were run successfully separately.

## FINAL AUDIT extension

New scripts (run from this directory):

```bash
OPENBLAS_NUM_THREADS=1 python final_audit.py
OPENBLAS_NUM_THREADS=1 python local_replication.py
OPENBLAS_NUM_THREADS=4 python global_replication.py 10 20 70
OPENBLAS_NUM_THREADS=1 python peruzzo_replication.py
OPENBLAS_NUM_THREADS=1 python device_validation.py
```

All five were executed. The exact-rank stress test includes 52 hard graphs (156 witnesses) and an independent min-cut arboricity check against 995 atlas graphs. The local replication follows the published preprint parameters (400 controls, SVD truncation, output patch radius 2, input radius 8 selected here); the global replication uses an N by N+10 lattice, empty ancillas and a boundary initial row. The original source code and the final-version figure data were not obtained. The global comparator evaluates exact state-conditional absolute variances at C=I/2; it is not a relative-error benchmark.

The device folder contains 25 portable QASM2 circuits and simulated count files. No device was accessed. Supply authentic counts with the same mask order and bitstring schema using `python device_validation.py --counts your_device_counts.json`. See device/README.md.

The general arboricity conjecture is still open. These additions provide testable results and limits; no laboratory result or universal phase optimum is claimed.

## COMPLETE code release

Use `python reproduce_complete.py` to run the entire suite. The older `reproduce_all.py` retains its eight-test scope. The full run includes the large global tomography benchmark; `--quick` omits its 70-site case. Outputs are simulations or mathematical certificates, not hardware data. The release preserves the uploaded FINAL code lineage and extends the AUDITED version.

New modules:

- `arboricity_certificate.py`: exact modular witness search and independent verification for any supplied finite simple graph. A successful witness settles that graph; a failed search proves nothing about generic rank. `python arboricity_certificate.py search example_graph.json --output certificate.json`; `python arboricity_certificate.py verify certificate.json`.
- `vertex_cycle.py`: VPC, a finite-time method that uses a common zero-phase setting and two additional settings per selected vertex. A vertex cover suffices for edge recovery when each selected row map has full column rank. Rank and noise are reported separately. At 70 sites the path and cycle need 71 settings, but the noise amplification is severe; SparseFFPC remains the practical local estimator in the tested regimes.
- `device_noise_validation.py`: independent QASM parsing and density-matrix simulation with gate errors, damping and readout flips.
- `compact_device.py`: exact single-excitation Givens synthesis and comparison with the earlier Trotter circuits. The compact QASM files are in `device_compact/`.
- `calibrated_device.py`: simulated noise-aware calibration, with the extra calibration shots reported separately. Assumes perfect preparation of calibration states and a stationary noise channel after preparation.
- `validate_device_counts.py`: strict count-file validation for both circuit designs. `python validate_device_counts.py actual_counts.json --design compact --output evaluation.json`. Authentic measurement data must be collected on an external device. The compact and Trotter circuits must not share calibration matrices.
- `complete_verification.json`: current-run status and artifact hashes. `run_logs/` contains stdout and stderr from the executed modules.

### VPC identity

For selected vertex v, use phase 0, 2pi/3 and 4pi/3 at v only. The coefficient at positive phase frequency equals `diag(U[:,v]) @ conj(U[:,others]) @ C[v,others]`. If every entry of U[:,v] is nonzero, this matrix has full column rank because the selected columns of a unitary are independent. One shared baseline gives 1+2|S| settings for a vertex cover S; selecting all vertices gives 1+2N settings for all off-diagonal coherences. This is a sufficient condition, not a minimum count or an arboricity proof. Exact inversion may be poorly conditioned.

### Limits

The universal arboricity conjecture remains open. Kiser and Peruzzo comparisons are independent implementations; no original author repository was located in the public search. Real device data require external hardware access. The gate-noise parameters are synthetic, not backend calibrations. Calibration results do not include imperfect preparation of the calibration states.
