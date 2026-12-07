"""Export current JSON results as CSV tables and verify both count adapters."""
import csv,json
from pathlib import Path
import numpy as np
from device_noise_validation import parse,simulate
from validate_device_counts import evaluate
from device_validation import P,SHOTS

def write(name,rows):
    rows=list(rows);keys=list(dict.fromkeys(k for r in rows for k in r))
    with Path(name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def run():
    rng=np.random.default_rng(20261202);ids=[[a,b] for a in range(P) for b in range(P)];counts=[]
    for a,b in ids:
        p=simulate(parse(Path(f'device_compact/mask_{a}_{b}.qasm').read_text()),0,0,0)
        counts.append(dict(zip([format(k,'04b') for k in range(16)],map(int,rng.multinomial(SHOTS,p)))))
    sample={'source':'SIMULATED only','masks':ids,'counts':counts};Path('device_compact/ideal_SIMULATED_counts.json').write_text(json.dumps(sample,indent=2))
    r=evaluate(sample,'compact');assert r['reference_relative_rmse_pct']<10
    Path('results/compact_adapter_test.json').write_text(json.dumps(r,indent=2))
    local=json.loads(Path('results/local_replication.json').read_text())['results'];write('results/local_replication.csv',local)
    globalrows=[]
    for r in json.loads(Path('results/global_replication.json').read_text())['results']:
        k=r['Kiser_global'];q=r['QFP_full'];globalrows.append({'n':r['n'],'kiser_ancillas':r['ancilla_sites'],'qfp_masks':q['settings'],'kiser_absolute_HS_rmse':np.sqrt(k['average_offdiag_variance']/10000),'qfp_absolute_HS_rmse_balanced':np.sqrt(q['average_offdiag_variance']/10000*q['allocation_factor_at_10000']),'qfp_time':q['time']})
    write('results/global_replication.csv',globalrows)
    for name in ('compact_device','device_noise_validation','vertex_cycle'):
        write(f'results/{name}.csv',json.loads(Path(f'results/{name}.json').read_text())['records'])
    cal=json.loads(Path('results/calibrated_device.json').read_text())['records'];write('results/calibrated_device.csv',[{**{k:v for k,v in r.items() if k not in ('mean_relative_edge_rmse_pct','std_pct')},**r['mean_relative_edge_rmse_pct']} for r in cal])
    print('CSV exports complete. Compact count adapter verified.')
if __name__=='__main__':run()
