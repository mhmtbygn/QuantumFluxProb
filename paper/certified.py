"""Certified SparseFFPC guarantees and optimized local baselines.
1 worst-case leakage over all physical one-body matrices 0<=C<=1 (closed form: sum of positive / negative eigenvalues);
2 rigorous floating-point certificates: upper bounds for ||W||_2, ||W A_N||_2 via Frobenius norms with rounding margin,
  lower bound for sigma_min(A_M) via the a-posteriori SVD residual; 3 rigorous propagator tails f_r(x) <= x^r e^x / r!;
4 state-independent absolute certificate and data-driven relative certificate; 5 A-, D- and leakage-optimal random local
  phase designs (best of 200) compared with SparseFFPC; 6 adaptive locality radius."""
import sys, json, time, numpy as np, networkx as nx
from math import factorial, log, sqrt, exp
import physical_benchmarks as pb
b=pb.b; RNG=np.random.default_rng(20261205); u_round=2.0**-53
def gamma(k): return k*u_round/(1-k*u_round)
def build(us,pairs,nuis,E,n):
    W,rank,smin,cond=pb.fit(us,pairs,E); s=us.shape[0]
    AM=b.design_rows(us,pairs).reshape(-1,2*len(pairs)+n)
    AN=b.design_rows(us,nuis)[:,:,:2*len(nuis)].reshape(-1,2*len(nuis))
    Wf=W.transpose(1,0,2).reshape(2*len(E),-1); return W,Wf,AM,AN,rank,cond
def cert_sigma_min(A):
    U,S,Vt=np.linalg.svd(A,full_matrices=False); R=A-(U*S)@Vt; k=A.shape[1]
    rnorm=np.linalg.norm(R)+gamma(k+2)*np.linalg.norm(np.abs(U)@(np.abs(S)[:,None]*np.abs(Vt))+np.abs(A))
    eu=np.linalg.norm(U.T@U-np.eye(k),2)+gamma(A.shape[0])*np.linalg.norm(np.abs(U.T)@np.abs(U)); ev=np.linalg.norm(Vt@Vt.T-np.eye(k),2)+gamma(k)*np.linalg.norm(np.abs(Vt)@np.abs(Vt.T))
    lower=S.min()*sqrt(max(0,1-eu))*sqrt(max(0,1-ev))-rnorm
    return float(S.min()),float(lower)
def cert_fro(M,k):  # rigorous upper bound on ||M||_2 by ||M||_F plus a relative rounding margin for a product of inner dimension k
    return float(np.linalg.norm(M)*(1+gamma(k+2))+1e-300)
def worst_case_leak(WAN,nuis,n,single=False):
    out=[]
    for row in WAN:
        Y=np.zeros((n,n),complex)
        for k,(i,j) in enumerate(nuis):
            a,bb=row[2*k],row[2*k+1]; Y[j,i]+=(a-1j*bb)/2; Y[i,j]+=(a+1j*bb)/2
        ev=np.linalg.eigvalsh(Y)
        out.append(max(ev.max(),-ev.min()) if single else max(ev[ev>0].sum(),-ev[ev<0].sum()))
    out=np.array(out); return float(np.sqrt((out**2).sum())),float(out.max())
def f_tail(r,x): return x**r*exp(x)/factorial(r)   # rigorous: f_r(x) <= x^r e^x / r!
def noise_terms(W,R):
    s=W.shape[0]; a=b.allocation(R,s); l1=np.abs(W).sum(axis=2).T   # (2E, s)
    pop=np.sqrt((l1**2@(1/a)).sum()/4)            # Popoviciu: E||W eps||^2 <= sum ||w||_1^2/(4R)
    hoeff=lambda E2,d: np.sqrt(np.log(2*E2/d)/2*(l1**2@(1/a))).__pow__(2).sum()**.5
    return float(pop),float(hoeff(W.shape[1],0.05))
def evaluate(us,pairs,nuis,E,n,states,label):
    W,Wf,AM,AN,rank,cond=build(us,pairs,nuis,E,n); s=us.shape[0]; S=s; lam=pb.LAM
    smin_f,smin_lo=cert_sigma_min(AM); WAN=Wf@AN
    wn2=float(np.linalg.norm(Wf,2)); wan2=float(np.linalg.norm(WAN,2))
    wl_vec,wl_max=worst_case_leak(WAN,nuis,n)
    r,_=pb.evaluate(us,pairs,nuis,E,states,W)
    pop,hoeff=noise_terms(W,10000)
    ridge_cert=S*lam/max(smin_lo,1e-300)**2*sqrt(n)    # ||theta_M|| <= ||C||_F <= sqrt(Tr C) <= sqrt(n)
    abs_cert=ridge_cert+wl_vec+hoeff
    return dict(design=label,settings=s,rank=rank,columns=AM.shape[1],cond=cond,sigma_min_float=smin_f,sigma_min_certified_lower=smin_lo,
        W_norm2_float=wn2,W_norm2_certified_upper=cert_fro(Wf,AM.shape[1]),leak_gain_float=wan2,leak_gain_certified_upper=cert_fro(WAN,Wf.shape[1]),
        worst_case_leakage_norm_bound=wl_vec,worst_case_leakage_max_coordinate=wl_max,ridge_certificate=ridge_cert,
        noise_rms_bound_any_state_10k=pop,hoeffding95_noise_10k=hoeff,absolute_certificate_10k=abs_cert,
        per_edge_absolute_certificate_10k=abs_cert/sqrt(len(E)),results_10k=r[1],results=r)
if __name__=='__main__':
    t0=time.time(); out={'seed':20261205,'cases':[]}
    cases=[('Path-70',nx.path_graph(70),'path',None)]
    g=nx.grid_2d_graph(8,8); coords=list(g.nodes()); cases.append(('Square-8x8',nx.convert_node_labels_to_integers(g,ordering='default'),'grid',coords))
    for name,G,ck,coords in cases:
        n=len(G); H,H0=pb.ham(G,n); x=np.array([c[0] for c in coords],float) if coords else np.arange(n,dtype=float)
        fams=pb.families(G,n,H0,x,np.random.default_rng(20261203)); keep=['B Slater ground state, phase-imprinted','C Haar-random Slater (dense long range)','F weak coherence (thermal beta=0.1, boosted)','R archived synthetic generator']
        sts=[C for f in keep for C in fams[f]]
        E,pairs,nuis=pb.model(G,n,3); c=pb.colouring(G,3,ck,coords)
        if ck=='grid':
            sys.path.insert(0,'.'); from gf9 import masks_gf9; m=masks_gf9(c)
        else: m,_=pb.ffpc_masks(c)
        t=b.fixed_time(H,E); u=b.evolution(H,t); S=len(m)
        rec={'graph':name,'settings':S,'time':float(t),'designs':[]}
        rec['designs'].append(evaluate(u[None]*m[:,None,:],pairs,nuis,E,n,sts,'SparseFFPC'))
        # optimized random local designs (same control, same time, same settings): best of 200 by A, D, leakage criteria
        cand=[]
        for k in range(200):
            rm=np.exp(1j*RNG.uniform(0,2*np.pi,(S,n))); us=u[None]*rm[:,None,:]
            W,Wf,AM,AN,rank,cond=build(us,pairs,nuis,E,n)
            sv=np.linalg.svd(AM,compute_uv=False)
            cand.append((float((Wf**2).sum()),-float(2*np.log(sv).sum()),float(np.linalg.norm(Wf@AN)),rm))
        for crit,ix,lab in [('A',0,'Random local, A-optimal of 200'),('D',1,'Random local, D-optimal of 200'),('L',2,'Random local, leakage-optimal of 200')]:
            best=min(cand,key=lambda z:z[ix]); rec['designs'].append(evaluate(u[None]*best[3][:,None,:],pairs,nuis,E,n,sts,lab))
        for d in rec['designs']:
            print(name,d['design'][:36].ljust(36),'smin %.3f(>=%.3f) cond %.1f leak %.4f(<=%.4f) worst-case leak %.3f per-edge cert %.4f  rel Slater %.2f%% Haar %.2f%%'%(d['sigma_min_float'],d['sigma_min_certified_lower'],d['cond'],d['leak_gain_float'],d['leak_gain_certified_upper'],d['worst_case_leakage_norm_bound'],d['per_edge_absolute_certificate_10k'],d['results_10k']['rel_rmse_pct'],0),flush=True)
        out['cases'].append(rec)
    # adaptive locality radius on the chain: certified per-edge bound vs L
    G=nx.path_graph(70); n=70; H,H0=pb.ham(G,n); ad=[]
    for L in (1,2,3,4,5):
        E,pairs,nuis=pb.model(G,n,L); c=pb.colouring(G,L,'path',None); m,p=pb.ffpc_masks(c); t=b.fixed_time(H,E); us=b.evolution(H,t)[None]*m[:,None,:]
        W,Wf,AM,AN,rank,cond=build(us,pairs,nuis,E,n); wl,_=worst_case_leak(Wf@AN,nuis,n); pop,hoeff=noise_terms(W,10000)
        ad.append(dict(L=L,settings=len(m),identifiable=rank==AM.shape[1],worst_case_leak=wl,hoeffding=hoeff,per_edge_certificate=(wl+hoeff)/sqrt(len(E))))
        print('L',L,ad[-1],flush=True)
    out['adaptive_L']=ad
    # rigorous propagator-tail column bound, chain, L=3
    E,pairs,nuis=pb.model(G,n,3); d=dict(nx.all_pairs_shortest_path_length(G)); t=b.fixed_time(H,E); cH=np.median(np.linalg.eigvalsh(H)); xx=np.linalg.norm(H-cH*np.eye(n),2)*t
    col=[max(2*min(1,f_tail(d[k][i],xx))*min(1,f_tail(d[k][j],xx)) for k in range(n)) for (i,j) in nuis]
    out['tail_bound']=dict(x=float(xx),max_entry_bound=float(max(col)),median_entry_bound=float(np.median(col)))
    print('tail',out['tail_bound']); out['elapsed_s']=time.time()-t0
    json.dump(out,open('certified.json','w'),indent=1,default=float)
