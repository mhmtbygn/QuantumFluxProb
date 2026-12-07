"""Run every check of the QuantumFluxProb package and write verification_results.json.

Usage:  python reproduce_all.py          (about 1-2 minutes on a laptop)
Outputs go to ./results (or to the directory in the environment variable QFP_OUT);
verification_results.json is written next to this script.
"""
import json
import os
import platform
import subprocess
import sys
import time

STEPS = [
    ("exact_rank_certificates.py", "results_exact.json"),
    ("symbolic_verification.py", "results_symbolic.json"),
    ("conjecture_tests.py", "results_conjecture.json"),
    ("noise_stability.py", "results_noise.json"),
    ("advanced_verification.py", "results_advanced.json"),
    ("literature_benchmark.py", "results_literature.json"),
    ("extension.py", "results_extension.json"),
    ("peruzzo_replication.py", "results_peruzzo_replication.json"),
]

summary = {"python": sys.version.split()[0], "platform": platform.platform(), "steps": {}}
for script, out in STEPS:
    t0 = time.time()
    r = subprocess.run([sys.executable, script], capture_output=True, text=True)
    ok = r.returncode == 0
    print(f"{script}: {'OK' if ok else 'FAILED'} ({time.time() - t0:.1f} s)")
    if not ok:
        print(r.stdout[-2000:], r.stderr[-2000:])
    summary["steps"][script] = {"ok": ok, "seconds": round(time.time() - t0, 1),
                                "results": json.load(open(os.path.join(os.environ.get("QFP_OUT", "results"), out))) if ok else None}
summary["all_passed"] = all(s["ok"] for s in summary["steps"].values())
json.dump(summary, open("verification_results.json", "w"), indent=1)
print("all passed:", summary["all_passed"])

if not summary["all_passed"]:
    sys.exit(1)
