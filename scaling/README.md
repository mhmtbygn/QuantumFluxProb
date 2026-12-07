
## SCALABLE extension (new)
Run from the package root:

``
OPENBLAS_NUM_THREADS=1 python scaling/scale_benchmark.py
OPENBLAS_NUM_THREADS=1 python scaling/robustness.py
OPENBLAS_NUM_THREADS=1 python scaling/full_comparison.py
OPENBLAS_NUM_THREADS=1 python scaling/subcubic_certificates.py
``

Each script writes results next to itself. The scale experiment uses the exact expected shot risk of linear estimators, not measured laboratory data or sampled trajectories. The three methods share total copy budgets and the same truncated ridge estimator. The Kiser-inspired random potential/time control and the fixed-H time grid are not reproductions of the full published methods. The Gaussian state distribution is synthetic; the 5% ideal result is not uniform in states or calibration. Full versus sparse phase cycling is evaluated on another independent ensemble. The subcubic theorem is analytical; modular certificates check specific examples. The arbitrary-graph conjecture remains open. Old verification_results.json refers to the earlier EXTENDED scripts; the four new scripts were run successfully separately.
