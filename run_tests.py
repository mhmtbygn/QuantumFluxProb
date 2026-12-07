"""Run unit and regression tests and record the result as JSON (pipeline step)."""
import subprocess, sys, json, os
ROOT = os.path.dirname(os.path.abspath(__file__))
r = subprocess.run([sys.executable, '-m', 'pytest', '-q', 'tests'], cwd=ROOT, capture_output=True, text=True)
last = [l for l in r.stdout.strip().splitlines() if 'passed' in l or 'failed' in l]
json.dump(dict(returncode=r.returncode, summary=last[-1] if last else r.stdout[-500:]), open(os.path.join(ROOT, 'results', 'tests.json'), 'w'), indent=1)
print(r.stdout[-800:]); sys.exit(r.returncode)
