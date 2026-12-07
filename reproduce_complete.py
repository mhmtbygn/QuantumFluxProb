"""Run all QFP verification and benchmark scripts, including the new modules
(permanent invisibility, end-to-end certification, Figure 6).
Default: full suite including 70-site global benchmark. --quick omits that benchmark
only (uses n=10,20). Full runs may require substantial RAM. No hardware submission.
"""
import argparse,hashlib,json,os,platform,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def steps(quick=False):
    return [
        ('exact_rank_certificates.py',[], 'results/results_exact.json'),
        ('symbolic_verification.py',[], 'results/results_symbolic.json'),
        ('conjecture_tests.py',[], 'results/results_conjecture.json'),
        ('noise_stability.py',[], 'results/results_noise.json'),
        ('advanced_verification.py',[], 'results/results_advanced.json'),
        ('literature_benchmark.py',[], 'results/results_literature.json'),
        ('extension.py',[], 'results/results_extension.json'),
        ('peruzzo_replication.py',[], 'results/results_peruzzo_replication.json'),
        ('scaling/scale_benchmark.py',[], 'scaling/scale_results.json'),
        ('scaling/robustness.py',[], 'scaling/robustness_results.json'),
        ('scaling/full_comparison.py',[], 'scaling/full_comparison_results.json'),
        ('scaling/subcubic_certificates.py',[], 'scaling/subcubic_results.json'),
        ('final_audit.py',[], 'results/final_audit.json'),
        ('local_replication.py',[], 'results/local_replication.json'),
        ('global_replication.py',['10','20'] if quick else ['10','20','70'], 'results/global_replication.json'),
        ('device_validation.py',[], 'device/results_SIMULATED.json'),
        ('vertex_cycle.py',[], 'results/vertex_cycle.json'),
        ('arboricity_certificate.py',['suite'], 'results/graph_certificates_new.json'),
        ('device_noise_validation.py',[], 'results/device_noise_validation.json'),
        ('compact_device.py',[], 'results/compact_device.json'),
        ('calibrated_device.py',[], 'results/calibrated_device.json'),
        ('validate_device_counts.py',['device/ideal_SIMULATED_counts.json','--design','trotter','--output','results/device_adapter_test.json'], 'results/device_adapter_test.json'),
        ('export_benchmarks.py',[], 'results/compact_adapter_test.json'),
        ('paper/counterexample.py',[], None),
        ('paper/observability.py',[], 'paper/observability_results.json'),
        ('paper/distance_td.py',[], 'paper/distance_td_results.json'),
        ('paper/degree_theorem_certs.py',[], 'paper/degree_theorem_certificates.json'),
        ('paper/open_class_checks.py',[], 'paper/open_class_checks.json'),
        ('paper/settings_tradeoff.py',[], 'paper/settings_tradeoff.json'),
        ('paper/gf9_grid.py',[], 'paper/gf9_grid.json'),
        ('paper/physical_benchmarks.py',[], 'paper/physical_benchmarks.json'),
        ('paper/calibration_study.py',[], 'paper/calibration_study.json'),
        ('paper/verify_certificates.py',[], 'paper/certificate_verification.json'),
        ('paper/bootstrap_coverage.py',[], 'paper/bootstrap_coverage.json'),
        ('paper/multi_constraint.py',[], 'paper/multi_constraint.json'),
        ('paper/ffpc_identifiability.py',[], 'paper/ffpc_identifiability.json'),
        ('paper/certified.py',[], 'paper/certified.json'),
        ('paper/robustness_v4.py',[], 'paper/robustness_v4.json'),
        ('paper/calibration_repeats.py',[], 'paper/calibration_repeats.json'),
        ('paper/make_figures_v4.py',[], None),
        ('paper/connected_ffpc_obstruction.py',[], 'paper/connected_ffpc_obstruction.json'),
        ('paper/permanent_invisibility.py',[], 'paper/permanent_invisibility.json'),
        ('paper/e2e_certified.py',[], 'paper/e2e_certified.json'),
        ('paper/make_figure6.py',[], None),
        ('paper/invisibility_structure.py',[], 'paper/invisibility_structure.json'),
        ('paper/onset_spectral.py',[], 'paper/onset_spectral.json'),
        ('paper/robust_design.py',[], 'paper/robust_design.json'),
        ('paper/open_interacting.py',[], 'paper/open_interacting.json'),
        ('paper/hardware_protocol.py',[], 'paper/hardware_protocol.json'),
        ('paper/verify_independent.py',[], 'paper/verify_independent.json'),
        ('run_tests.py',[], 'results/tests.json'),
        # v6.1.0 additions
        ('paper/v61_exact_checks.py',[], 'paper/v61_exact_checks.json'),
        ('paper/decision_rule_calibration.py',[], 'paper/decision_rule_calibration.json'),
        ('paper/make_figures_house.py',[], None),
        ('paper/make_figure6_house.py',[], None),
    ]

def run(quick=False):
    out={'python':sys.version.split()[0],'platform':platform.platform(),'quick':quick,'steps':{},'hardware_data':False}
    logs=ROOT/'run_logs';logs.mkdir(exist_ok=True);env=dict(os.environ,QFP_OUT=str(ROOT/'results'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    for script,args,artifact in steps(quick):
        start=time.time();p=ROOT/artifact if artifact else None;before=p.stat().st_mtime_ns if (p and p.exists()) else None;log=logs/(script.replace('/','_')+'.log')
        cwd=ROOT/Path(script).parent;scr=Path(script).name
        e=env.copy()
        if script=='global_replication.py':e['OPENBLAS_NUM_THREADS']='4'
        with log.open('w') as f:r=subprocess.run([sys.executable,scr,*args],cwd=cwd,env=e,stdout=f,stderr=subprocess.STDOUT)
        fresh=(p.exists() and p.stat().st_mtime_ns!=before) if p else True;ok=r.returncode==0 and fresh
        if ok and p:
            try:json.loads(p.read_text())
            except Exception:ok=False
        out['steps'][script]={'command':[script,*args],'passed':ok,'returncode':r.returncode,'artifact':artifact,'fresh_artifact':fresh,'seconds':round(time.time()-start,2),'sha256':hashlib.sha256(p.read_bytes()).hexdigest() if (ok and p) else None}
        print(f'{script}: {"PASS" if ok else "FAIL"}',flush=True)
        (ROOT/'complete_verification.json').write_text(json.dumps(out,indent=2))
    out['all_passed']=all(x['passed'] for x in out['steps'].values());out['n_steps']=len(out['steps']);out['n_passed']=sum(x['passed'] for x in out['steps'].values());out['n_failed']=out['n_steps']-out['n_passed'];out['n_skipped']=0;(ROOT/'complete_verification.json').write_text(json.dumps(out,indent=2));return 0 if out['all_passed'] else 1
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--quick',action='store_true');p.add_argument('--full',action='store_true');a=p.parse_args();sys.exit(run(a.quick and not a.full))
