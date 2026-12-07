"""QFP vertex phase cycling (VPC). Exact finite-time inversion with 1+2|cover| masks.
One selected vertex is phased by 0, 2pi/3, 4pi/3. Fourier projection isolates its
entire off-diagonal row, even when other coherences and diagonals are unknown.
Full row recovery requires full column rank of diag(U[:,v]) * conj(U[:,others]).
No arbitrary-graph arboricity equality or universal shot advantage is claimed.
"""
from pathlib import Path
import json,csv
import numpy as np
import networkx as nx
from scipy.linalg import eigh

OMEGA=np.exp(2j*np.pi/3)
def design(U,vertices):
    n=len(U); vs=list(vertices); masks=np.ones((1+2*len(vs),n),complex)
    for k,v in enumerate(vs):masks[1+2*k:3+2*k,v]=[OMEGA,OMEGA**2]
    return masks

def row_inverse(U,v,rtol=1e-12):
    others=np.delete(np.arange(len(U)),v)
    A=U[:,v,None]*U[:,others].conj()
    s=np.linalg.svd(A,compute_uv=False)
    if s[-1]<=s[0]*rtol:raise ValueError(f'row {v} not identifiable at this time (sigma_min={s[-1]:.3g})')
    return others,np.linalg.pinv(A,rcond=rtol),float(s[-1])

def recover(U,populations,vertices):
    n=len(U);vs=list(vertices);p=np.asarray(populations);assert p.shape==(1+2*len(vs),n)
    sums=np.zeros((n,n),complex);counts=np.zeros((n,n),int)
    for k,v in enumerate(vs):
        j,W,_=row_inverse(U,v);f=(p[0]+OMEGA.conjugate()*p[1+2*k]+OMEGA*p[2+2*k])/3
        z=W@f;sums[v,j]+=z;sums[j,v]+=z.conj();counts[v,j]+=1;counts[j,v]+=1
    out=np.full((n,n),np.nan+1j*np.nan);np.divide(sums,counts,out=out,where=counts>0)
    return out

def evolution(H,t):
    w,V=eigh(H);return (V*np.exp(-1j*t*w))@V.conj().T

def population(U,masks,C):
    V=U[None,:,:]*masks[:,None,:];return np.einsum('svi,ij,svj->sv',V,C,V.conj()).real

def reference_risk(U,vs,edges,R):
    # Exact variance at C=I/2, independent Bernoulli occupations, shot allocation
    # and shared baseline covariance included. Equal averaging when both endpoints phased.
    s=1+2*len(vs);alloc=np.full(s,R//s);alloc[:R%s]+=1
    if not np.all(alloc):raise ValueError('Each setting must have at least one shot')
    inverses={v:row_inverse(U,v) for v in vs};where={v:k for k,v in enumerate(vs)}
    vars=[];mins=[]
    for i,j in edges:
        weights=np.zeros((s,len(U)),complex);num=int(i in where)+int(j in where)
        if num==0:raise ValueError('not a vertex cover')
        for v,u,conj in [(i,j,False),(j,i,True)]:
            if v not in where:continue
            js,W,sm=inverses[v];r=W[np.flatnonzero(js==u)[0]]/3/num;k=where[v]
            terms=[r,r*OMEGA.conjugate(),r*OMEGA]
            for a,w in zip([0,1+2*k,2+2*k],terms):weights[a]+=w.conj() if conj else w
            mins.append(sm)
        # complex variance /2? HS real coordinate average equals complex variance for pair.
        vars.append(float(.25*np.sum(abs(weights)**2/alloc[:,None])))
    return float(np.sqrt(np.mean(vars))),float(np.sqrt(max(vars))),min(mins)

def run():
    rng=np.random.default_rng(20261202);out=[]
    for n in [10,20,50,70,100]:
        for name,G in [('path',nx.path_graph(n)),('cycle',nx.cycle_graph(n))]:
            E=list(G.edges());vs=list(range(0,n,2));assert all(i in vs or j in vs for i,j in E)
            H=-nx.to_numpy_array(G)+np.diag(.4*np.cos(2*np.pi*(np.sqrt(5)-1)/2*np.arange(n)+.2))
            w,V=eigh(H);best=None
            # state-independent optimization at reference C=I/2. A row inverse can be
            # ill-conditioned; reject it rather than silently applying regularization.
            for t in np.linspace(.2*n,2*n,41):
                U=(V*np.exp(-1j*t*w))@V.conj().T
                # rank and conditioning cheaply screened by min magnitude of U entries.
                score=float(np.min(abs(U[:,vs])))
                if best is None or score>best[0]:best=(score,t,U)
            _,t,U=best;masks=design(U,vs)
            err=[]
            for k in range(4):
                X=rng.normal(size=(n,3))+1j*rng.normal(size=(n,3));C=X@X.conj().T;C/=np.linalg.norm(C,2);C=.6*C+.2*np.eye(n)
                rec=recover(U,population(U,masks,C),vs);err.append(max(abs(rec[i,j]-C[i,j]) for i,j in E))
            assert max(err)<1e-8,(name,n,max(err))
            prime=int(__import__('sympy').nextprime(max(2,n-1)))
            for budget in [1000,4000,10000,50000]:
                rmse,maxrmse,sm=reference_risk(U,vs,E,budget)
                out.append(dict(graph=name,n=n,edges=len(E),settings=len(masks),full_ffpc_settings=prime**2,shots=budget,time=float(t),max_noiseless_error=float(max(err)),min_row_sigma=sm,reference_complex_rmse=rmse,worst_edge_reference_rmse=maxrmse))
            print(name,n,'settings',len(masks),'exact',max(err),'R=10000',out[-2]['reference_complex_rmse'],flush=True)
    # Independent full-matrix test at generic complex unitary: all rows are reconstructed.
    X=rng.normal(size=(9,9))+1j*rng.normal(size=(9,9));U=np.linalg.qr(X)[0];C=X@X.conj().T;C/=np.linalg.norm(C,2);vs=range(9);rec=recover(U,population(U,design(U,vs),C),vs);i,j=np.triu_indices(9,1);assert np.max(abs(rec[i,j]-C[i,j]))<1e-10
    # Controlled nonidentifiability: a diagonal unitary cannot expose coherences.
    try:row_inverse(np.eye(4),0)
    except ValueError:pass
    else:raise AssertionError('singular row not detected')
    Path('results/vertex_cycle.json').write_text(json.dumps({'method':'VPC','metric':'absolute complex RMSE at C=I/2; exact expected risk, not relative error','records':out,'full_matrix_test_max_error':float(np.max(abs(rec[i,j]-C[i,j])))},indent=2))
    with open('results/vertex_cycle.csv','w',newline='') as f:w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
if __name__=='__main__':run()
