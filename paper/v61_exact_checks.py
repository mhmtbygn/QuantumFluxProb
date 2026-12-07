"""Exact checks added in QuantumFluxProb v6.1.0 (Theorem 3, Proposition 2, Proposition 1 / A.29).

1. Random Gaussian-rational members of both minimal families (seed 20261203): supports, bond counts, single-site removal
   by a potential on a, b, c or d for four strengths, no removal by i, j or the hub, and the effect of one leaf-energy change.
2. Exact pair ranks under free evolution (sympy, exact arithmetic).
3. Joint rank of the population data of two phase masks on the uniform K5 (floating-point SVD with the singular-value gap),
   showing that two masks need not determine all entries jointly even when every pair has nonzero contrast.
Writes v61_exact_checks.json.
"""
import collections, json, random
import numpy as np, scipy.linalg as sla, sympy as sp

import sympy as sp, random
I=sp.I
def supports(H):
    N=H.shape[0]; S=[]
    for i in range(N):
        v=sp.zeros(N,1); v[i]=1; sup=set([i])
        for _ in range(N):
            v=(H*v).applyfunc(sp.expand); sup|={k for k in range(N) if v[k]!=0}
        S.append(sup)
    return S
rnd=random.Random(20261203)
def gq():
    while True:
        z=sp.Rational(rnd.randint(-5,5),rnd.randint(1,3))+I*sp.Rational(rnd.randint(-5,5),rnd.randint(1,3))
        if z!=0: return z
def rq(): return sp.Rational(rnd.randint(-6,6),rnd.randint(1,3))
def herm(N,entries,diag):
    H=sp.zeros(N,N)
    for (p,q),z in entries.items(): H[p,q]=z; H[q,p]=sp.conjugate(z)
    for k,d in diag.items(): H[k,k]=d
    return H
def six_member():
    i,a,b,j,c,d=0,1,2,3,4,5
    al,be,ga,ka=gq(),gq(),gq(),gq(); vA=[sp.conjugate(al),sp.conjugate(be)]; vB=[sp.conjugate(ga),sp.conjugate(ka)]
    y=[sp.conjugate(vA[1]),-sp.conjugate(vA[0])]; x=[sp.conjugate(vB[1]),-sp.conjugate(vB[0])]; s=gq()
    C=[[sp.expand(s*x[r]*sp.conjugate(y[q])) for q in range(2)] for r in range(2)]
    e1,e2=rq(),rq()
    ent={(c,a):C[0][0],(c,b):C[0][1],(d,a):C[1][0],(d,b):C[1][1],(a,i):vA[0],(b,i):vA[1],(c,j):vB[0],(d,j):vB[1]}
    return herm(6,ent,{i:rq(),j:rq(),a:e1,b:e1,c:e2,d:e2}),(i,j),[a,b,c,d],[]
def seven_member():
    i,a,b,j,c,d,w=0,1,2,3,4,5,6
    Hai,Hbi,Hcj,Hdj=gq(),gq(),gq(),gq()
    Hwa=gq(); Hwb=sp.expand(-Hwa*Hai/Hbi); Hwc=gq(); Hwd=sp.expand(-Hwc*Hcj/Hdj)
    e1,e2=rq(),rq()
    ent={(a,i):Hai,(b,i):Hbi,(c,j):Hcj,(d,j):Hdj,(w,a):Hwa,(w,b):Hwb,(w,c):Hwc,(w,d):Hwd}
    return herm(7,ent,{i:rq(),j:rq(),a:e1,b:e1,c:e2,d:e2,w:rq()}),(i,j),[a,b,c,d],[w]
res={'six':collections.Counter(),'seven':collections.Counter()}
deltas=[sp.Rational(1),sp.Rational(-3,7),sp.Rational(1,1000),sp.Rational(5,2)]
for fam,gen in (('six',six_member),('seven',seven_member)):
    for trial in range(25):
        H,(i,j),R,hub=gen(); S=supports(H)
        nb=sum(1 for p in range(H.shape[0]) for q in range(p+1,H.shape[0]) if H[p,q]!=0)
        res[fam]['n']+=1; res[fam]['obstructed']+= (len(S[i]&S[j])==0); res[fam]['bonds8']+=(nb==8)
        for s_ in R:
            ok=True
            for dl in deltas:
                H2=H.copy(); H2[s_,s_]+=dl; S2=supports(H2); ok &= len(S2[i]&S2[j])>0
            res[fam]['R_site_removes_all_deltas']+=ok; res[fam]['R_site_tests']+=1
        for s_ in [i,j]+hub:
            H2=H.copy(); H2[s_,s_]+=sp.Rational(7,3); S2=supports(H2); res[fam]['ijhub_kept']+= (len(S2[i]&S2[j])==0); res[fam]['ijhub_tests']+=1
        H2=H.copy(); H2[R[0],R[0]]+=sp.Rational(1,2); S2=supports(H2); res[fam]['leaf_violation_still_obstructed']+=(len(S2[i]&S2[j])==0)
H6=sp.Matrix([[0,1,1,0,0,0],[1,0,0,0,1,-1],[1,0,0,0,-1,1],[0,0,0,0,1,1],[0,1,-1,1,0,0],[0,-1,1,1,0,0]])
S=supports(H6)
H2=H6.copy(); H2[1,1]=sp.Rational(1,3); S2=supports(H2)
fam_checks=dict(six=dict(res['six']),seven=dict(res['seven']))

def pair_rank_exact(H,i,j):
    N=H.shape[0]; rows=[]
    Xre=sp.zeros(N,N); Xre[i,j]=1; Xre[j,i]=1
    Xim=sp.zeros(N,N); Xim[i,j]=I; Xim[j,i]=-I
    for k in range(N):
        A=sp.zeros(N,N); A[k,k]=1
        for n in range(N*N):
            rows.append([sp.expand((I**n*(Xre*A)).trace()), sp.expand((I**n*(Xim*A)).trace())])
            A=(H*A-A*H).applyfunc(sp.expand)
    M=sp.Matrix(rows); return M.rank(simplify=True)

w=sp.exp(I*sp.pi/4)
ranks={}
ranks['two-site, H01=exp(i pi/4), equal on-site']=pair_rank_exact(sp.Matrix([[0,w],[sp.conjugate(w),0]]),0,1)
ranks['two-site, H01=exp(i pi/4), on-site 0 and 1/2']=pair_rank_exact(sp.Matrix([[0,w],[sp.conjugate(w),sp.Rational(1,2)]]),0,1)
ranks['two-site, real hopping, equal on-site']=pair_rank_exact(sp.Matrix([[0,1],[1,0]]),0,1)
ranks['six-site example (0,3)']=pair_rank_exact(H6,0,3)
H6d=H6.copy(); H6d[1,1]=1
ranks['six-site example (0,3), delta=1 on site 1']=pair_rank_exact(H6d,0,3)
ring=sp.zeros(6,6)
for k in range(6): ring[k,(k+1)%6]=1; ring[(k+1)%6,k]=1
ranks['uniform six-site ring (0,1)']=pair_rank_exact(ring,0,1); ranks['uniform six-site ring (0,3)']=pair_rank_exact(ring,0,3)
# which quadrature is invisible for real hopping with equal on-site energies: p_0(t) = -sin(2t) Im rho_01 (exact)
t=sp.symbols('t',real=True); U=sp.simplify((-I*t*sp.Matrix([[0,1],[1,0]])).exp())
x,y=sp.symbols('x y',real=True); rho=sp.Matrix([[sp.Rational(1,2),x+I*y],[x-I*y,sp.Rational(1,2)]])
p0=sp.simplify(sp.expand((U*rho*U.H)[0,0]))
real_hopping={'p0(t)':str(p0),'depends_on_Re':bool(sp.diff(p0,x)!=0),'depends_on_Im':bool(sp.diff(p0,y)!=0)}
# joint rank of two masks on the uniform K5
def _basis(N):
    B=[]
    for k in range(N): X=np.zeros((N,N),complex); X[k,k]=1; B.append(X)
    for i in range(N):
        for j in range(i+1,N):
            X=np.zeros((N,N),complex); X[i,j]=X[j,i]=1; B.append(X); X=np.zeros((N,N),complex); X[i,j]=1j; X[j,i]=-1j; B.append(X)
    return B
def _svals(H,masks,ts):
    N=H.shape[0]; B=_basis(N); rows=[]
    for ph in masks:
        D=np.diag(np.exp(1j*ph))
        for tt in ts:
            Ut=sla.expm(-1j*H*tt)@D
            for k in range(N): rows.append([np.real(Ut[k]@X@Ut[k].conj()) for X in B])
    return np.linalg.svd(np.array(rows),compute_uv=False)
N5=5; HK5=-(np.ones((N5,N5))-np.eye(N5)).astype(complex); ts=np.linspace(0.1,6,60)
k5=[]
for seed in range(3):
    m2=np.random.default_rng(seed).uniform(0,2*np.pi,N5)
    s=_svals(HK5,[np.zeros(N5),m2],ts); k5.append(dict(mask_seed=seed,columns=25,rank=int((s>1e-9*s[0]).sum()),s20_over_s1=float(s[19]/s[0]),s21_over_s1=float(s[20]/s[0])))
s4=_svals(HK5,[np.zeros(N5)]+[np.random.default_rng(k).uniform(0,2*np.pi,N5) for k in range(1,4)],ts)
cmin=min(max(np.linalg.norm(sla.expm(-1j*HK5*tt)[:,i]*sla.expm(-1j*HK5*tt)[:,j].conj()) for tt in ts) for i in range(N5) for j in range(i+1,N5))
checks=dict(version='6.1.0',seed=20261203,minimal_families=dict(six=dict(res['six']),seven=dict(res['seven'])),deltas=[str(d) for d in deltas],
    example_H11_changed=dict(S0=sorted(S2[0]),S3=sorted(S2[3]),cross_block_conditions_hold=bool(list(H2[4:6,1:3]*sp.Matrix([1,1]))==[0,0] and list(H2[4:6,1:3].T*sp.Matrix([1,1]))==[0,0])),
    pair_ranks=ranks, real_hopping_two_site=real_hopping,
    K5_two_mask_joint_rank=dict(hamiltonian='uniform K5, H=-A, 60 times in [0.1, 6]',runs=k5,four_masks_rank=int((s4>1e-9*s4[0]).sum()),min_pair_contrast_max_over_t=float(cmin),
        note='floating-point SVD; rank threshold 1e-9 relative, gap between s20 and s21 reported'))
json.dump(checks,open('v61_exact_checks.json','w'),indent=1)
print(json.dumps(checks)[:3000])
