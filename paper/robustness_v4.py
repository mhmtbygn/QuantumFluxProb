"""Targeted physical robustness of SparseFFPC (exact expected errors, 10,000 copies):
flux and complex hopping, frustrated triangular lattice, near-degenerate spectrum, imperfectly known Hamiltonian,
systematic phase-control errors. The estimator always uses the nominal model; data come from the perturbed one."""
import json, numpy as np, networkx as nx
import physical_benchmarks as pb
b=pb.b; rng=np.random.default_rng(20261206); KEEP=['B Slater ground state, phase-imprinted','R archived synthetic generator','F weak coherence (thermal beta=0.1, boosted)','C Haar-random Slater (dense long range)']
def run_case(name,G,H,L,ckind,coords=None,pert=None):
    n=len(G); E,pairs,nuis=pb.model(G,n,L); c=pb.colouring(G,L,ckind,coords); m,p=pb.ffpc_masks(c); t=b.fixed_time(H,E)
    us=b.evolution(H,t)[None]*m[:,None,:]; W,rank,smin,cond=pb.fit(us,pairs,E)
    x=np.array([cc[0] for cc in coords],float) if coords else np.arange(n,dtype=float)
    fams=pb.families(G,n,H,x,np.random.default_rng(20261203)); rec={'case':name,'settings':len(m),'rank':rank,'columns':2*len(pairs)+n,'cond':cond,'time':float(t),'variants':{}}
    variants={'nominal':us}
    if pert:
        for lab,ust in pert(H,t,m): variants[lab]=ust
    for lab,ust in variants.items():
        rec['variants'][lab]={}
        for f in KEEP:
            r,_=pb.evaluate(ust,pairs,nuis,E,fams[f],W); rec['variants'][lab][f]=dict(rel=r[1]['rel_rmse_pct'],abs=r[1]['abs_rmse_per_edge'],bias=r[1]['bias_rel_pct'],current=r[1]['current_rel_rmse_pct'])
    print(name,'settings',len(m),'cond %.1f'%cond,{k:round(v[KEEP[0]]['rel'],2) for k,v in rec['variants'].items()},flush=True)
    return rec
out=[]
n=70; G=nx.path_graph(n); H,H0=pb.ham(G,n)
def perts(H,t,m):
    res=[]
    for eps in (0.01,0.03):
        D=np.zeros_like(H); 
        for i in range(len(H)-1): d=eps*rng.normal(); D[i,i+1]=D[i+1,i]=d
        Ht=H+D+np.diag(eps*rng.normal(size=len(H))); res.append((f'Hamiltonian error {eps:g} (hopping and on-site)',b.evolution(Ht,t)[None]*m[:,None,:]))
    for sig in (0.02,0.05):
        mm=m*np.exp(1j*rng.normal(scale=sig,size=m.shape)); res.append((f'mask phase error {sig:g} rad',b.evolution(H,t)[None]*mm[:,None,:]))
    for dt in (0.01,0.03):
        res.append((f'evolution-time error {dt:g} (relative)',b.evolution(H,t*(1+dt))[None]*m[:,None,:]))
    return res
out.append(run_case('Chain-70, nominal model errors',G,H,3,'path',pert=perts))
# flux ring (complex hopping)
G=nx.cycle_graph(n); Hr,_=pb.ham(G,n); Hc=Hr.astype(complex)
for i in range(n):
    j=(i+1)%n; Hc[i,j]*=np.exp(1j*np.pi/2/n*n/ n*1.0) ; Hc[j,i]=np.conj(Hc[i,j])
Phi=1.3
Hc=Hr.astype(complex)
for i in range(n):
    j=(i+1)%n; Hc[i,j]=Hr[i,j]*np.exp(1j*Phi/n); Hc[j,i]=np.conj(Hc[i,j])
out.append(run_case('Ring-70 with flux 1.3 (complex hopping)',G,Hc,3,'cycle'))
# near-degenerate spectrum: uniform ring (no on-site potential)
out.append(run_case('Uniform ring-70 (degenerate spectrum)',G,-nx.to_numpy_array(G,nodelist=range(n)),3,'cycle'))
# frustrated triangular lattice with flux, L=2
T=nx.triangular_lattice_graph(5,8); coords=list(T.nodes()); Tg=nx.convert_node_labels_to_integers(T,ordering='default'); nt=len(Tg)
Ht=-nx.to_numpy_array(Tg,nodelist=range(nt)).astype(complex)
for (u,v) in Tg.edges(): ph=np.exp(1j*0.4*(coords[u][0]+coords[v][0])*(coords[v][1]-coords[u][1])); Ht[u,v]*=ph; Ht[v,u]=np.conj(Ht[u,v])
Ht+=np.diag(0.4*np.cos(2*np.pi*0.618*np.arange(nt)))
out.append(run_case(f'Triangular lattice {nt} sites with flux, L=2',Tg,Ht,2,'greedy',coords=[(c[0],c[1]) for c in coords]))
json.dump(out,open('robustness_v4.json','w'),indent=1,default=float)
