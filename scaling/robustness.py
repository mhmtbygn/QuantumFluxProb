"""Independent-state and calibration-error sensitivity, exact Gaussian shot MSE."""
import json,numpy as np,networkx as nx
from pathlib import Path
import scale_benchmark as b

def evaluate(us,W,E,states,actuals,flip=0.):
 i,j=np.array(E).T;s=len(us);out=[]
 for R in b.BUDGETS:
  den=denj=err=errj=bias=0.;a=b.allocation(R,s)
  for C,U in zip(states,actuals):
   pr,cov=b.rowcov(U,C,'fermion');pr=(1-2*flip)*pr+flip;cov*=(1-2*flip)**2;ii=np.arange(U.shape[1]);cov[:,ii,ii]=pr*(1-pr)
   z=C[i,j];x=np.column_stack((z.real,z.imag)).ravel();d=np.einsum('skv,sv->k',W,pr)-x;v=np.maximum(np.sum((W@cov)*W,axis=2),0).T@(1/a);den+=x@x;denj+=x[1::2]@x[1::2];err+=np.sum(d*d+v);errj+=np.sum(d[1::2]**2+v[1::2]);bias+=d@d
  out.append({'budget':R,'rmse_pct':100*np.sqrt(err/den),'current_rmse_pct':100*np.sqrt(errj/denj),'bias_pct':100*np.sqrt(bias/den)})
 return out

if __name__=='__main__':
 rng=np.random.default_rng(992026);b.NSTATE=30;out=[]
 for name,G in [('Path-70',nx.path_graph(70)),('Cycle-70',nx.cycle_graph(70))]:
  n=len(G);E=sorted(tuple(sorted(e)) for e in G.edges());dist=dict(nx.all_pairs_shortest_path_length(G,cutoff=b.RADIUS));es=set(E);pairs=E+[(i,j) for i in range(n) for j in range(i+1,n) if j in dist[i] and (i,j) not in es];H0=-nx.to_numpy_array(G,nodelist=range(n));angle=2*np.pi*(np.sqrt(5)-1)/2*np.arange(n);H=H0+np.diag(.4*np.cos(angle+.2));states=b.make_states(n,E,rng)['fermion'];m,p,c=b.masks_local(G);s=len(m);t=b.fixed_time(H,E);Q=b.evolution(H,t)[None,:,:]*m[:,None,:];hs=[H0+np.diag(rng.uniform(0,5)*np.cos(angle+rng.uniform(0,2*np.pi))) for _ in range(s)];ts=rng.uniform(.1,5,s);K=np.array([b.evolution(h,tt) for h,tt in zip(hs,ts)]);deltas=[rng.normal(0,.02,n) for _ in states];m_err=[m*np.exp(1j*rng.normal(0,.03,m.shape)) for _ in states]
  for method,us in [('SparseFFPC',Q),('Kiser-inspired',K)]:
   W,rank,sigma=b.fit(us,pairs,E);actual=[b.evolution(H+np.diag(d),t)[None,:,:]*me[:,None,:] for d,me in zip(deltas,m_err)] if method=='SparseFFPC' else [np.array([b.evolution(h+np.diag(d),tt) for h,tt in zip(hs,ts)]) for d in deltas]
   for scenario,st,usact,flip in [('independent',states,[us]*len(states),0.),('calibration_errors',states,actual,.005),('weak_coherences',[.5*np.eye(n)+.5*(C-.5*np.eye(n)) for C in states],[us]*len(states),0.)]:
    rows=evaluate(us,W,E,st,usact,flip);out.append({'graph':name,'method':method,'scenario':scenario,'settings':s,'rows':rows});print(name,method,scenario,[(x['budget'],round(x['rmse_pct'],3)) for x in rows],flush=True)
 Path(__file__).with_name('robustness_results.json').write_text(json.dumps({'seed':992026,'states':30,'diagonal_sd':.02,'phase_sd':.03,'readout_flip_probability':.005,'results':out},indent=2))
