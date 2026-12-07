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
noise={'moderate':(.0005,.002,.0002,.02)}
par=noise['moderate']; F=np.array([effects(g,*par) for g in gs]); out={}
reps=[]
for r in range(10):
    Am=np.linalg.solve(Xcal,np.array([pack(draw(prob(F,C),4000)) for C in states])).T
    reps.append(err(Am,F,SHOTS)[0])
out['calibration_repeats_1.6M']=dict(errors=reps,mean=float(np.mean(reps)),sd=float(np.std(reps,ddof=1)))
print('repeats',np.round(reps,2),flush=True)
# drift during the measurement: noise parameters ramp linearly from 1.0 to 1.25 across the 25 masks
Fr=np.array([effects(g,*[x*(1+0.25*k/(len(gs)-1)) for x in par]) for k,g in enumerate(gs)])
Am=np.linalg.solve(Xcal,np.array([pack(draw(prob(F,C),4000)) for C in states])).T
out['ramp_drift_during_measurement']=dict(calibrated=err(Am,Fr,SHOTS),uncalibrated=err(raw,Fr,SHOTS))
# equal total budget: uncalibrated gets the calibration copies as extra measurement shots
tot=SHOTS*len(gs)+1600000
out['equal_total_budget']=dict(total_copies=tot,uncalibrated_all_copies=err(raw,F,tot//len(gs)),calibrated_50k_plus_1_6M=float(np.mean(reps)))
print(out,flush=True)
json.dump(out,open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'calibration_repeats.json'),'w'),indent=1)
