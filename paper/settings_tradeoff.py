import json, numpy as np, networkx as nx
import physical_benchmarks as pb
rng=np.random.default_rng(7); n=70; G=nx.path_graph(n); H,H0=pb.ham(G,n); x=np.arange(n,dtype=float)
fams=pb.families(G,n,H0,x,rng); keep=['B Slater ground state, phase-imprinted','R archived synthetic generator','C Haar-random Slater (dense long range)','D disordered ground state W=8']
out=[]
for L in (1,2,3,4,5,6):
    E,pairs,nuis=pb.model(G,n,L); c=pb.colouring(G,L,'path',None); m,p=pb.ffpc_masks(c); t=pb.b.fixed_time(H,E); us=pb.b.evolution(H,t)[None]*m[:,None,:]
    W,rank,smin,cond=pb.fit(us,pairs,E); cols=2*len(pairs)+n
    row=dict(L=L,colours=int(c.max()+1),prime=p,settings=len(m),rank=rank,columns=cols,identifiable=rank==cols,sigma_min=smin,cond=cond)
    for f in keep:
        r,nW=pb.evaluate(us,pairs,nuis,E,fams[f],W); row[f]=dict(rel10k=r[1]['rel_rmse_pct'],leak=r[1]['leak_rel_pct'],ridge=r[1]['ridge_rel_pct']); row['W_AN']=nW
    out.append(row); print({k:(round(v,3) if isinstance(v,float) else v) for k,v in row.items() if not isinstance(v,dict)},{f[:12]:round(row[f]['rel10k'],2) for f in keep})
json.dump(out,open('settings_tradeoff.json','w'),indent=1,default=float)
