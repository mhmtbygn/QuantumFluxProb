"""Calibration-aware resource accounting for the 4-qubit compact circuits (simulation only).
Variants: calibration shots per (state, mask); calibration-state preparation error; channel drift;
uncalibrated bias floor (exact probabilities). Reuses archived calibrated_device code."""
import sys, json, numpy as np
import os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
from calibrated_device import effects
from device_validation import N,P,SHOTS,one,program,T
from device_noise_validation import parse
from compact_device import decompose,qline
from scipy.linalg import expm
rng=np.random.default_rng(20261204)
pairs=list(zip(*np.triu_indices(N,1)));basis=[];states=[]
for i in range(N):
    v=np.eye(N)[:,i];states.append(np.outer(v,v));basis.append(np.outer(v,v))
for i,j in pairs:
    for z in (1,1j):
        v=np.zeros(N,complex);v[i]=1/np.sqrt(2);v[j]=np.conj(z)/np.sqrt(2);states.append(np.outer(v,v.conj()));a=np.zeros((N,N),complex);a[i,j]=z;a[j,i]=np.conj(z);basis.append(a)
states=np.array(states)
def coords(C):return np.array([*np.diag(C).real,*[x for i,j in pairs for x in (C[i,j].real,C[i,j].imag)]])
Xcal=np.array([coords(C) for C in states])
A=np.diag(np.ones(N-1),1)+np.diag(np.ones(N-1),-1);evo,_=decompose(expm(1j*T*A));gs=[]
for a in range(P):
    for b in range(P):gs.append(parse('\n'.join([qline('u1',v,2*np.pi*((a*v+b*v*v)%P)/P) for v in range(N)]+evo)))
def prob(F,C):a=np.einsum('skij,ji->sk',F,C).real;a=np.maximum(a,0);return a/a.sum(axis=1,keepdims=True)
def draw(p,R):return np.array([rng.multinomial(R,q) for q in p])/R
occ=((np.arange(2**N)[:,None]>>np.arange(N))&1).astype(float)
def pack(p):return (p@occ).reshape(-1)
def invert(Am,y):
    base=np.zeros(N*N);base[:N]=1/N;J=np.zeros((N*N,N*N-1));J[:N-1,:N-1]=np.eye(N-1);J[N-1,:N-1]=-1;J[N:,N-1:]=np.eye(N*N-N)
    return base+J@np.linalg.lstsq(Am@J,y-Am@base,rcond=1e-8)[0]
F0=np.array([effects(g,0,0,0,0) for g in gs]);raw=np.linalg.solve(Xcal,np.array([pack(prob(F0,C)) for C in states])).T
test=[]
for _ in range(30):
    v=rng.normal(size=N)+1j*rng.normal(size=N);v/=np.linalg.norm(v);test.append(.85*np.outer(v,v.conj())+.15*np.eye(N)/N)
edge=[N+2*p+k for p,(i,j) in enumerate(pairs) if j==i+1 for k in (0,1)]
def err(Am,F,shots):
    e=[]
    for C in test:
        y=pack(prob(F,C)) if shots is None else pack(draw(prob(F,C),shots)); tr=coords(C)[edge]; z=invert(Am,y)[edge]; e.append(100*np.linalg.norm(z-tr)/np.linalg.norm(tr))
    return float(np.mean(e)),float(np.std(e,ddof=1))
noise={'low':(.0001,.0005,.00005,.01),'moderate':(.0005,.002,.0002,.02),'high':(.001,.005,.0005,.03)}
out=[]
for name,par in noise.items():
    F=np.array([effects(g,*par) for g in gs])
    rec=dict(noise=name,uncal_50k=err(raw,F,SHOTS),uncal_exact_probabilities=err(raw,F,None))
    for cs in (250,1000,4000):
        Am=np.linalg.solve(Xcal,np.array([pack(draw(prob(F,C),cs)) for C in states])).T
        rec[f'cal_{cs}_per_state_mask']=dict(calibration_copies=cs*len(gs)*len(states),error=err(Am,F,SHOTS))
    for eps in (0.01,0.03):  # calibration states prepared with depolarising error but assumed ideal
        Am=np.linalg.solve(Xcal,np.array([pack(draw(prob(F,(1-eps)*C+eps*np.eye(N)/N),4000)) for C in states])).T
        rec[f'cal_4000_prep_error_{eps}']=err(Am,F,SHOTS)
    Fd=np.array([effects(g,*[1.25*x for x in par]) for g in gs]); Am=np.linalg.solve(Xcal,np.array([pack(draw(prob(F,C),4000)) for C in states])).T
    rec['cal_4000_then_drift_25pct']=err(Am,Fd,SHOTS); rec['uncal_after_drift']=err(raw,Fd,SHOTS)
    out.append(rec); print(json.dumps(rec),flush=True)
json.dump({'source':'simulation only; 4-qubit single-excitation compact circuits; 25 masks; inference 50,000 shots (2,000 per mask); 30 test states','records':out},open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'calibration_study.json'),'w'),indent=1)
