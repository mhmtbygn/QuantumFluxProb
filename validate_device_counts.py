"""Validate externally obtained counts without confusing them with simulations.
Accepts both original Trotter and compact Givens circuits. No network access.
Schema: {"masks": [[0,0],...], "counts": [ {"0001": 123,...}, ...],
         "metadata": {"backend": "...", "job_ids": [...], "source": "..."}}
"""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.linalg import expm
from device_validation import N,P,T,program

def evaluate(data,design):
    ids=[[a,b] for a in range(P) for b in range(P)];assert data['masks']==ids,'mask order differs'
    records=data['counts'];assert len(records)==len(ids)
    labels=[format(k,'04b') for k in range(2**N)];idx=2**np.arange(N);E=[(0,1),(1,2),(2,3)]
    for d in records:
        if not isinstance(d,dict) or any(k not in labels or not isinstance(v,int) or v<0 for k,v in d.items()):raise ValueError('invalid count dictionary')
    counts=np.array([[d.get(k,0) for k in labels] for d in records],dtype=float);s=counts.sum(axis=1)
    if min(s)<=0:raise ValueError('empty setting')
    _,V,psi=program(0,0);U=V[np.ix_(idx,idx)] if design=='trotter' else expm(1j*T*(np.diag(np.ones(N-1),1)+np.diag(np.ones(N-1),-1)))
    occ=((np.arange(2**N)[:,None]>>np.arange(N))&1).astype(float);q=(counts/s[:,None])@occ
    c=np.array([U[:,i]*U[:,j].conj() for i,j in E]).T;mask=np.exp(2j*np.pi*np.array([[(a*(i-j)+b*(i*i-j*j))%P for i,j in E] for a,b in ids])/P);f=mask.conj().T@q/len(ids);est=np.sum(c.conj().T*f,axis=1)/np.sum(abs(c)**2,axis=0);truth=np.array([psi[idx[i]]*psi[idx[j]].conj() for i,j in E]);rel=100*np.linalg.norm(est-truth)/np.linalg.norm(truth)
    return {'design':design,'provenance':'externally supplied counts; provenance not independently verified','metadata':data.get('metadata',{}),'source_label':data.get('source','unspecified'),'total_shots':int(s.sum()),'shots_per_setting':s.astype(int).tolist(),'single_excitation_fraction':float(counts[:,idx].sum()/s.sum()),'reference_relative_rmse_pct':float(rel),'estimates':[[float(z.real),float(z.imag)] for z in est]}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('counts');p.add_argument('--design',choices=['trotter','compact'],required=True);p.add_argument('--output',default='external_device_evaluation.json');a=p.parse_args();r=evaluate(json.loads(Path(a.counts).read_text()),a.design);Path(a.output).write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
