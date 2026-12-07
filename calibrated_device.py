"""Simulated noise-aware calibration for compact QFP circuits.
Assumes known, ideally prepared calibration states and a stationary noise channel
acting AFTER preparation. Finite calibration cost is counted separately. Not hardware data.
"""
from pathlib import Path
import json
import numpy as np
from device_validation import N,P,SHOTS,one,program
from device_noise_validation import parse,X,Y,Z
from compact_device import decompose,qline
from scipy.linalg import expm
from device_validation import T

def effects(gates,p1,p2,ad,ro):
    dim=2**N;M=np.array([[ro**((i^j).bit_count())*(1-ro)**(N-(i^j).bit_count()) for j in range(dim)] for i in range(dim)])
    F=np.array([np.diag(M[:,k]) for k in range(dim)],complex)
    pauli={i:[one(A,i) for A in (X,Y,Z)] for i in range(N)};K={i:[one(np.diag([1,np.sqrt(1-ad)]),i),one(np.array([[0,np.sqrt(ad)],[0,0]]),i)] for i in range(N)}
    for U,qs in reversed(gates):
        p=p1 if len(qs)==1 else p2
        for i in reversed(qs):
            if ad:F=sum(A.conj().T@F@A for A in K[i])
            if p:F=(1-p)*F+p/3*sum(A.conj().T@F@A for A in pauli[i])
        F=U.conj().T@F@U
    idx=2**np.arange(N);F=F[:,idx][:,:,idx];assert np.max(abs(F.sum(axis=0)-np.eye(N)))<1e-9
    return F

def run():
    rng=np.random.default_rng(20261202);pairs=list(zip(*np.triu_indices(N,1)));basis=[];states=[]
    for i in range(N):
        v=np.eye(N)[:,i];states.append(np.outer(v,v));basis.append(np.outer(v,v))
    for i,j in pairs:
        for z in (1,1j):
            v=np.zeros(N,complex);v[i]=1/np.sqrt(2);v[j]=np.conj(z)/np.sqrt(2);states.append(np.outer(v,v.conj()));a=np.zeros((N,N),complex);a[i,j]=z;a[j,i]=np.conj(z);basis.append(a)
    basis=np.array(basis);states=np.array(states)
    def coords(C):return np.array([*np.diag(C).real,*[x for i,j in pairs for x in (C[i,j].real,C[i,j].imag)]])
    Xcal=np.array([coords(C) for C in states]);assert np.linalg.matrix_rank(Xcal)==N*N
    A=np.diag(np.ones(N-1),1)+np.diag(np.ones(N-1),-1);evo,_=decompose(expm(1j*T*A));gs=[]
    for a in range(P):
        for b in range(P):gs.append(parse('\n'.join([qline('u1',v,2*np.pi*((a*v+b*v*v)%P)/P) for v in range(N)]+evo)))
    def forward(F):return np.einsum('skij,bji->skb',F,basis).real.reshape(-1,N*N)
    def prob(F,C):a=np.einsum('skij,ji->sk',F,C).real;a=np.maximum(a,0);return a/a.sum(axis=1,keepdims=True)
    def draw(p,R):return np.array([rng.multinomial(R,q) for q in p])/R
    occ=((np.arange(2**N)[:,None]>>np.arange(N))&1).astype(float)
    def pack(p):return (p@occ).reshape(-1)
    def train(F):return np.array([pack(prob(F,C)) for C in states])
    def invert(A,y):
        # Enforce trace one, not positivity; orthogonal parameterization of constraint.
        base=np.zeros(N*N);base[:N]=1/N;J=np.zeros((N*N,N*N-1));J[:N-1,:N-1]=np.eye(N-1);J[N-1,:N-1]=-1;J[N:,N-1:]=np.eye(N*N-N)
        return base+J@np.linalg.lstsq(A@J,y-A@base,rcond=1e-8)[0]
    F0=np.array([effects(g,0,0,0,0) for g in gs]);raw=np.linalg.solve(Xcal,train(F0)).T;test=[]
    for _ in range(30):
        v=rng.normal(size=N)+1j*rng.normal(size=N);v/=np.linalg.norm(v);test.append(.85*np.outer(v,v.conj())+.15*np.eye(N)/N)
    rows=[];calshots=4000;edgecoords=[N+2*p+k for p,(i,j) in enumerate(pairs) if j==i+1 for k in (0,1)]
    for name,p1,p2,ad,ro in [('low',.0001,.0005,.00005,.01),('moderate',.0005,.002,.0002,.02),('high',.001,.005,.0005,.03)]:
        F=np.array([effects(g,p1,p2,ad,ro) for g in gs]);oracle=np.linalg.solve(Xcal,train(F)).T
        sampled=np.linalg.solve(Xcal,np.array([pack(draw(prob(F,C),calshots)) for C in states])).T
        out={k:[] for k in ['uncalibrated','exact_channel','finite_calibration']}
        for C in test:
            y=pack(draw(prob(F,C),SHOTS));true=coords(C)[edgecoords]
            for k,A in [('uncalibrated',raw),('exact_channel',oracle),('finite_calibration',sampled)]:
                z=invert(A,y)[edgecoords];out[k].append(100*np.linalg.norm(z-true)/np.linalg.norm(true))
        d={'scenario':name,'inference_shots':SHOTS*len(gs),'finite_calibration_shots':calshots*len(gs)*len(states),'test_states':len(test),'mean_relative_edge_rmse_pct':{k:float(np.mean(v)) for k,v in out.items()},'std_pct':{k:float(np.std(v,ddof=1)) for k,v in out.items()}};rows.append(d);print(d,flush=True)
    Path('results/calibrated_device.json').write_text(json.dumps({'source':'simulation; perfect calibration-state preparation, stationary channel; different ensemble from compact_device benchmark','records':rows},indent=2))
if __name__=='__main__':run()
