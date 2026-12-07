"""Full FFPC vs SparseFFPC on the same 70-site Gaussian state ensemble."""
import numpy as np, networkx as nx,json
from pathlib import Path
from sympy import nextprime
import scale_benchmark as b
from robustness import evaluate
if __name__=='__main__':
 rng=np.random.default_rng(662026);n=70;G=nx.path_graph(n);E=list(G.edges());i,j=np.array(E).T;H=-nx.to_numpy_array(G)+np.diag(.4*np.cos(2*np.pi*(np.sqrt(5)-1)/2*np.arange(n)+.2));t=b.fixed_time(H,E);u=b.evolution(H,t);states=b.make_states(n,E,rng)['fermion'];dist=dict(nx.all_pairs_shortest_path_length(G,cutoff=3));es=set(E);pairs=E+[(a,c) for a in range(n) for c in range(a+1,n) if c in dist[a] and (a,c) not in es];m,p,c=b.masks_local(G);Q=u[None,:,:]*m[:,None,:];W,rank,sig=b.fit(Q,pairs,E);sparse=evaluate(Q,W,E,states,[Q]*len(states));p=int(nextprime(n-1));v=np.arange(n);a,c=np.meshgrid(np.arange(p),np.arange(p),indexing='ij');m=np.exp(2j*np.pi*((a.ravel()[:,None]*v+c.ravel()[:,None]*v*v)%p)/p);S=len(m);budgets=[10000,50000];alloc=[b.allocation(R,S) for R in budgets];coeff=u[:,i]*u[:,j].conj();V=(coeff.conj()/np.sum(abs(coeff)**2,axis=0)).T;den=denj=0.;var=np.zeros(2);varj=var.copy();maxerr=0.
 for C in states:
  z0=C[i,j];den+=np.sum(abs(z0)**2);denj+=np.sum(z0.imag**2);mean=np.zeros(len(E),complex)
  for l in range(0,S,128):
   mask=m[l:l+128];U=u[None,:,:]*mask[:,None,:];pr,cov=b.rowcov(U,C,'fermion');ph=(mask[:,i]*mask[:,j].conj()).conj();Z=ph[:,:,None]*V[None,:,:]/S;mean+=np.einsum('skv,sv->k',Z,pr);vs=np.maximum(np.sum((Z@cov)*Z.conj(),axis=2).real,0).sum(axis=1);vj=np.maximum(np.sum((Z.imag@cov)*Z.imag,axis=2),0).sum(axis=1)
   for k,al in enumerate(alloc):var[k]+=np.sum(vs/al[l:l+len(mask)]);varj[k]+=np.sum(vj/al[l:l+len(mask)])
  maxerr=max(maxerr,float(np.max(abs(mean-z0))))
 full=[{'budget':R,'rmse_pct':100*np.sqrt(var[k]/den),'current_rmse_pct':100*np.sqrt(varj[k]/denj)} for k,R in enumerate(budgets)];out={'graph':'Path-70','states':len(states),'full_settings':S,'sparse_settings':len(Q),'max_exact_data_error':maxerr,'full':full,'sparse':sparse};Path(__file__).with_name('full_comparison_results.json').write_text(json.dumps(out,indent=2));print(out)
