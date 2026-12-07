"""Targeted physical-state benchmarks for SparseFFPC with exact expected errors (Gaussian/Wick),
error decomposition (ridge bias, leakage, shot noise), certified leakage and Hoeffding bounds,
and matched-control / matched-setting comparators. Reuses scale_benchmark (archived code)."""
import sys, json, time, numpy as np, networkx as nx
from math import factorial, log, sqrt
import os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','scaling')); import scale_benchmark as b
from scipy.linalg import solve, expm
from sympy import nextprime
RNG=np.random.default_rng(20261203); BUD=[1000,10000,50000]; LAM=b.LAM; DELTA=0.05
# ---------- graphs, Hamiltonian, colourings
def ham(G,n):
    H0=-nx.to_numpy_array(G,nodelist=range(n)); ang=2*np.pi*(np.sqrt(5)-1)/2*np.arange(n); return H0+np.diag(.4*np.cos(ang+.2)),H0
def valid_colouring(G,c,L):
    d=dict(nx.all_pairs_shortest_path_length(G,cutoff=L))
    return all(c[i]!=c[j] for i in d for j in d[i] if j!=i)
def colouring(G,L,kind,coords=None):
    n=len(G)
    if kind=='path': c=np.arange(n)%(L+1)
    elif kind=='cycle':
        k=L+1; blocks=[]; m=n
        # write n = k*x + (k+1)*y
        for y in range(0,k+1):
            if (m-(k+1)*y)>=0 and (m-(k+1)*y)%k==0: x=(m-(k+1)*y)//k; break
        seq=[];[seq.extend(range(k)) for _ in range(x)];[seq.extend(range(k+1)) for _ in range(y)];c=np.array(seq)
    elif kind=='grid': c=np.array([(x+3*y)%8 for (x,y) in coords])
    else:
        col=nx.coloring.greedy_color(nx.power(G,L),strategy='saturation_largest_first'); c=np.array([col[i] for i in range(n)])
    assert valid_colouring(G,c,L); return c
def ffpc_masks(c):
    k=int(c.max())+1; p=int(nextprime(k-1)) if k>2 else 3
    if p<k: p=int(nextprime(k))
    a,bb=np.meshgrid(np.arange(p),np.arange(p),indexing='ij'); ids=np.column_stack((a.ravel(),bb.ravel()))
    return np.exp(2j*np.pi*((ids[:,0,None]*c+ids[:,1,None]*c*c)%p)/p),p
# ---------- states (all checked 0 <= C <= 1)
def boost(C,kappa,xcoord): D=np.diag(np.exp(1j*kappa*xcoord)); return D@C@D.conj().T
def thermal(H,beta,mu=0.):
    w,v=np.linalg.eigh(H); return (v*(1/(1+np.exp(np.clip(beta*(w-mu),-700,700)))))@v.conj().T
def slater(H,nf):
    w,v=np.linalg.eigh(H); Q=v[:,:nf]; return Q@Q.conj().T
def haar_slater(n,nf,rng):
    Z=rng.normal(size=(n,nf))+1j*rng.normal(size=(n,nf)); Q,_=np.linalg.qr(Z); return Q@Q.conj().T
def long_range_dimer(n,rng):
    X=np.zeros((n,n),complex); h=n//2
    for j in range(h): z=np.exp(1j*rng.uniform(0,2*np.pi)); X[j,j+h]=z; X[j+h,j]=np.conj(z)
    return .5*np.eye(n)+.5*X
def check(C):
    C=(C+C.conj().T)/2; e=np.linalg.eigvalsh(C); assert e.min()>-1e-9 and e.max()<1+1e-9, (e.min(),e.max()); return C
def families(G,n,H0,xcoord,rng):
    H=H0.copy(); fam={}
    fam['A thermal beta=0.5, boosted']=[boost(thermal(H,.5),.3,xcoord)]
    fam['A thermal beta=2, boosted']=[boost(thermal(H,2),.3,xcoord)]
    fam['A thermal beta=10, boosted']=[boost(thermal(H,10),.3,xcoord)]
    fam['A thermal beta=2, equilibrium (J=0)']=[thermal(H,2)]
    fam['B Slater ground state, phase-imprinted']=[boost(slater(H,n//2),.5,xcoord)]
    fam['B Slater ground state (J=0)']=[slater(H,n//2)]
    fam['C Haar-random Slater (dense long range)']=[haar_slater(n,n//2,rng) for _ in range(3)]
    fam['C long-range dimers mixed with local thermal']=[.5*boost(thermal(H,2),.3,xcoord)+.5*long_range_dimer(n,rng) for _ in range(3)]
    for W in (1.,8.):
        Cs=[]
        for _ in range(3):
            Hd=H+np.diag(W*rng.uniform(-.5,.5,n)); Cs.append(boost(slater(Hd,n//2),.3,xcoord))
        fam[f'D disordered ground state W={W:g}']=Cs
    fam['F weak coherence (thermal beta=0.1, boosted)']=[boost(thermal(H,.1),.3,xcoord)]
    fam['R archived synthetic generator']=b.make_states(n,sorted(tuple(sorted(e)) for e in G.edges()),rng)['fermion'][:4]
    return {k:[check(C) for C in v] for k,v in fam.items()}
# ---------- design, fit, evaluation with decomposition
def model(G,n,L):
    E=sorted(tuple(sorted(e)) for e in G.edges()); d=dict(nx.all_pairs_shortest_path_length(G,cutoff=L)); es=set(E)
    pairs=E+[(i,j) for i in range(n) for j in range(i+1,n) if j in d[i] and (i,j) not in es]
    pm=set(pairs); nuis=[(i,j) for i in range(n) for j in range(i+1,n) if (i,j) not in pm]
    return E,pairs,nuis
def theta(C,pairs,n):
    i,j=np.array(pairs).T; z=C[i,j]; return np.concatenate([np.column_stack((z.real,z.imag)).ravel(),np.diag(C).real])
def evaluate(us,pairs,nuis,E,states,W):
    s,n=us.shape[:2]; AM=b.design_rows(us,pairs).reshape(-1,2*len(pairs)+n)
    AN=b.design_rows(us,nuis)[:,:,:2*len(nuis)].reshape(-1,2*len(nuis)) if nuis else np.zeros((s*n,0))
    Wf=W.transpose(1,0,2).reshape(2*len(E),-1)
    WAN=Wf@AN if AN.size else np.zeros((2*len(E),0)); nWAN=np.linalg.norm(WAN,2) if WAN.size else 0.
    res={'ridge':0.,'leak':0.,'bias':0.,'den':0.,'denJ':0.,'biasJ':0.,'leak_bound':0.,'var':np.zeros(len(BUD)),'varJ':np.zeros(len(BUD)),'edge_mse':np.zeros((len(BUD),len(E))),'hoeff':np.zeros(len(BUD)),'nstates':len(states)}
    i,j=np.array(E).T
    for C in states:
        th=theta(C,pairs,n); x=th[:2*len(E)]; pr,cov=b.rowcov(us,C,'fermion')
        mean=Wf@pr.reshape(-1); ridge=Wf@(AM@th)-x; leak=mean-x-ridge
        xN=theta(C,nuis,n)[:2*len(nuis)] if nuis else np.zeros(0)
        res['ridge']+=ridge@ridge; res['leak']+=leak@leak; d=mean-x; res['bias']+=d@d; res['den']+=x@x; res['denJ']+=x[1::2]@x[1::2]; res['biasJ']+=d[1::2]@d[1::2]
        res['leak_bound']+=(nWAN*np.linalg.norm(xN))**2
        vs=np.maximum(np.sum((W@cov)*W,axis=2),0).T   # (2E, s)
        l1=np.abs(W).sum(axis=2).T                      # range of w.y for y in [0,1]^n
        for bi,R in enumerate(BUD):
            a=b.allocation(R,s); v=vs@(1/a); res['var'][bi]+=v.sum(); res['varJ'][bi]+=v[1::2].sum()
            res['edge_mse'][bi]+=(d**2+v).reshape(-1,2).sum(axis=1)
            M=2*len(E); eps=np.sqrt(np.log(2*M/DELTA)/2*(l1**2@(1/a)))
            res['hoeff'][bi]+=(np.linalg.norm(d)+np.linalg.norm(eps))**2
    out=[]
    for bi,R in enumerate(BUD):
        ns=len(states); em=res['edge_mse'][bi]/ns
        out.append(dict(copies=R,rel_rmse_pct=100*sqrt((res['bias']+res['var'][bi])/res['den']),
            current_rel_rmse_pct=100*sqrt((res['biasJ']+res['varJ'][bi])/res['denJ']) if res['denJ']>1e-12 else None,
            abs_rmse_per_edge=sqrt((res['bias']+res['var'][bi])/(ns*len(E))),worst_edge_rmse=float(np.sqrt(em.max())),median_edge_rmse=float(np.sqrt(np.median(em))),
            bias_rel_pct=100*sqrt(res['bias']/res['den']),ridge_rel_pct=100*sqrt(res['ridge']/res['den']),leak_rel_pct=100*sqrt(res['leak']/res['den']),
            noise_rel_pct=100*sqrt(res['var'][bi]/res['den']),certified_leak_bound_rel_pct=100*sqrt(res['leak_bound']/res['den']),
            hoeffding95_rel_pct=100*sqrt(res['hoeff'][bi]/res['den']),mean_abs_coherence=sqrt(res['den']/(ns*len(E)))))
    return out,nWAN
def fit(us,pairs,E):
    W,rank,sig=b.fit(us,pairs,E); n=us.shape[1]
    A=b.design_rows(us,pairs).reshape(-1,2*len(pairs)+n); s=np.linalg.svd(A,compute_uv=False)
    return W,rank,float(s[-1]),float(s[0]/s[-1]) if s[-1]>0 else np.inf
def aopt(us,pairs,E):
    W,_,_=b.fit(us,pairs,E); return float(np.sum(W**2))
def designs(G,n,H,H0,L,ckind,coords,rng,ndraw=10):
    E,pairs,nuis=model(G,n,L); c=colouring(G,L,ckind,coords); m,p=ffpc_masks(c); S=len(m); t=b.fixed_time(H,E); u=b.evolution(H,t)
    D={'SparseFFPC':u[None]*m[:,None,:]}
    best=None
    for _ in range(ndraw):
        rm=np.exp(1j*rng.uniform(0,2*np.pi,(S,n))); us=u[None]*rm[:,None,:]; sc=aopt(us,pairs,E)
        if best is None or sc<best[0]: best=(sc,us)
    D['Random local phases (same control, A-optimal of 10)']=best[1]
    ang=2*np.pi*(np.sqrt(5)-1)/2*np.arange(n); best=None
    for _ in range(ndraw):
        us=np.array([b.evolution(H0+np.diag(rng.uniform(0,5)*np.cos(ang+rng.uniform(0,2*np.pi))),rng.uniform(.1,5)) for _ in range(S)]); sc=aopt(us,pairs,E)
        if best is None or sc<best[0]: best=(sc,us)
    D['Random global potentials and times (Kiser-inspired, A-optimal of 10)']=best[1]
    return D,E,pairs,nuis,dict(colours=int(c.max()+1),prime=p,settings=S,time=float(t),model_columns=2*len(pairs)+n,nuisance_pairs=len(nuis))
# ---------- propagator-tail (analytic) leakage certificate
def f(r,x): return sum(x**k/factorial(k) for k in range(r,r+60))
def tail_bound_AN(G,n,H,t,S,nuis):
    d=dict(nx.all_pairs_shortest_path_length(G)); c=np.median(np.linalg.eigvalsh(H)); x=np.linalg.norm(H-c*np.eye(n),2)*t
    F=np.array([[f(d[k][i],x) for i in range(n)] for k in range(n)])
    tot=0.
    for (i,j) in nuis: tot+=np.sum((F[:,i]*F[:,j])**2)
    return float(np.sqrt(8*S*tot)), float(x)   # ||A_N||_F <= sqrt(S * sum_k sum_(ij) (2|u_ki u_kj|)^2 * 2 coords)
if __name__=='__main__':
    t0=time.time(); out={'seed':20261203,'ridge_lambda':LAM,'delta':DELTA,'cases':[]}
    cases=[('Path-70',nx.path_graph(70),'path',None,3),('Cycle-70',nx.cycle_graph(70),'cycle',None,3)]
    g=nx.grid_2d_graph(8,8); coords=list(g.nodes()); gg=nx.convert_node_labels_to_integers(g,ordering='default'); cases.append(('Square-8x8',gg,'grid',coords,3))
    for name,G,ck,coords,L in cases:
        n=len(G); H,H0=ham(G,n); xcoord=np.array([cc[0] for cc in coords],float) if coords else np.arange(n,dtype=float)
        D,E,pairs,nuis,info=designs(G,n,H,H0,L,ck,coords,RNG); fams=families(G,n,H,xcoord,RNG)
        Wn={}
        for meth,us in D.items():
            W,rank,smin,cond=fit(us,pairs,E); Wn[meth]=(W,rank,smin,cond)
        tb,x=tail_bound_AN(G,n,H,info['time'],info['settings'],nuis); info['x']=x; info['tail_bound_AN_F']=tb
        rec={'graph':name,'design':info,'methods':{}}
        for meth,us in D.items():
            W,rank,smin,cond=Wn[meth]; WF=W.transpose(1,0,2).reshape(2*len(E),-1); rec['methods'][meth]={'rank':rank,'sigma_min':smin,'cond':cond,'W_norm2':float(np.linalg.norm(WF,2)),'families':{}}
            for fn,sts in fams.items():
                r,nWAN=evaluate(us,pairs,nuis,E,sts,W); rec['methods'][meth]['families'][fn]=r; rec['methods'][meth]['W_AN_norm2']=nWAN
            print(name,meth,'rank',rank,'/',info['model_columns'],'cond %.1f'%cond,flush=True)
            for fn,r in rec['methods'][meth]['families'].items(): print('   %-48s rel %.2f%%  abs %.4f  leak %.2f%%  bound %.2f%%' % (fn,r[1]['rel_rmse_pct'],r[1]['abs_rmse_per_edge'],r[1]['leak_rel_pct'],r[1]['certified_leak_bound_rel_pct']),flush=True)
        out['cases'].append(rec)
    out['elapsed_s']=time.time()-t0; json.dump(out,open('physical_benchmarks.json','w'),indent=1,default=float); print('elapsed',out['elapsed_s'])
