"""Independent reconstruction of Peruzzo et al. Sec. VII.1-2 (arXiv:2509.24636v2).
Four spins, all coupling coefficients unity, middle two sites measured.
Integer Pauli-basis adjoint generators and exact modular Krylov lower bounds.
"""
import itertools,json,os
import numpy as np
from scipy.linalg import qr
from sympy import Matrix
P=1000003
pauli=np.array([[[1,0],[0,1]],[[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]]],complex)
labels=list(itertools.product(range(4),repeat=4))
def op(label):
    a=np.array([[1]],complex)
    for k in label:a=np.kron(a,pauli[k])
    return a
B=np.array([op(l) for l in labels]);H=np.zeros((16,16),complex)
for k in range(4):
    for j in (1,2,3):
        l=[0]*4;l[k]=j;H+=op(l)
for k in range(3):
    for j in (1,3):
        l=[0]*4;l[k]=l[k+1]=j;H+=op(l)
L=np.kron(np.eye(8),4*(pauli[1]-1j*pauli[2])/2);N=L.conj().T@L
obs=[i for i,l in enumerate(labels) if l[0]==l[3]==0]

def generator(diss):
    A=1j*(H@B-B@H)
    if diss:A+=L.conj().T@B@L-(N@B+B@N)/2
    x=np.einsum('aij,bji->ab',B,A).real/16
    assert np.max(abs(x-np.rint(x)))<1e-12
    return np.rint(x).astype(np.int64)

def closure(A):
    # Queue of exact independent vectors modulo a prime; span all Krylov powers.
    rows={};queue=[]
    def add(v):
        v=v.copy()%P
        for i,r in sorted(rows.items()):v=(v-v[i]*r)%P
        nz=np.flatnonzero(v)
        if len(nz):
            i=int(nz[0]);v=v*pow(int(v[i]),-1,P)%P;rows[i]=v;queue.append(v)
    for i in obs:add(np.eye(256,dtype=np.int64)[i])
    k=0
    while k<len(queue):add(A@queue[k]);k+=1
    return len(rows)

def exact_closure(A):
    from math import gcd
    from functools import reduce
    A=A.astype(object);rows={};queue=[]
    def primitive(v):
        g=reduce(gcd,v,0)
        return v//g if g>1 else v
    def add(v):
        v=v.copy().astype(object)
        for i,r in sorted(rows.items()):
            if v[i]:v=primitive(v*r[i]-r*v[i])
        nz=np.flatnonzero(v)
        if len(nz):
            v=primitive(v);i=int(nz[0]);rows[i]=v;queue.append(v)
    for i in obs:add(np.eye(256,dtype=np.int64)[i])
    k=0
    while k<len(queue):add(A@queue[k]);k+=1
    return len(rows)
res={}
for name,diss in [('unitary',False),('dissipative',True)]:
    A=generator(diss);r=closure(A);re=exact_closure(A);res[name]={'rank_mod_prime':r,'exact_rational_rank':re,'dimension':256,'nonobservable_exact':256-re,'reported_rank':246 if not diss else 256};print(name,res[name],flush=True)
path=os.environ.get('QFP_OUT','results');os.makedirs(path,exist_ok=True);json.dump({'source':'arXiv:2509.24636v2 Sec. VII.1-2','prime':P,'results':res},open(os.path.join(path,'results_peruzzo_replication.json'),'w'),indent=2)
