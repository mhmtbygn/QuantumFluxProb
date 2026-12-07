import numpy as np, networkx as nx, json,csv,time
from scipy.linalg import eigh,solve
from sympy import nextprime
from pathlib import Path
SEED=20261202; BUDGETS=[1000,4000,10000,50000]; NSTATE=8; RADIUS=3; LAM=1e-5

def evolution(H,t):
 w,v=eigh(H);return (v*np.exp(-1j*t*w))@v.conj().T

def allocation(R,s):
 a=np.full(s,R//s);a[:R%s]+=1;return a

def make_states(n,E,rng):
 states={'single':[], 'fermion':[]}
 for k in range(NSTATE):
  x=rng.normal(size=(n,1 if k%2==0 else 3))+1j*rng.normal(size=(n,1 if k%2==0 else 3));rho=x@x.conj().T;states['single'].append(rho/np.trace(rho))
  C=np.zeros((n,n),complex)
  for i,j in E:
   z=np.exp(1j*rng.uniform(0,2*np.pi));C[i,j]=z;C[j,i]=z.conjugate()
  Z=rng.normal(size=(n,n))+1j*rng.normal(size=(n,n));C+=.12*(Z+Z.conj().T)/np.sqrt(n);C+=np.diag(rng.uniform(-.25,.25,n));C*=.45/np.max(abs(np.linalg.eigvalsh(C)));states['fermion'].append(C+.5*np.eye(n))
 return states

def design_rows(us,pairs):
 i,j=np.array(pairs).T;z=us[:,:,i]*us[:,:,j].conj();A=np.empty((len(us),us.shape[1],2*len(pairs)+us.shape[1]));A[:,:,0:2*len(pairs):2]=2*z.real;A[:,:,1:2*len(pairs):2]=-2*z.imag;A[:,:,2*len(pairs):]=abs(us)**2;return A

def rowcov(U,C,regime):
 P=U@C@U.conj().transpose(0,2,1);pr=np.diagonal(P,axis1=1,axis2=2).real
 cov=-pr[:,:,None]*pr[:,None,:] if regime=='single' else -abs(P)**2
 ii=np.arange(U.shape[1]);cov[:,ii,ii]=pr*(1-pr);return pr,cov

def masks_local(G):
 n=len(G);colors=nx.coloring.greedy_color(nx.power(G,RADIUS),strategy='saturation_largest_first');c=np.array([colors[i] for i in range(n)]);p=int(nextprime(max(2,c.max())));a,b=np.meshgrid(np.arange(p),np.arange(p),indexing='ij');ids=np.column_stack((a.ravel(),b.ravel()));return np.exp(2j*np.pi*((ids[:,0,None]*c+ids[:,1,None]*c*c)%p)/p),p,c

def fixed_time(H,E):
 i,j=np.array(E).T
 def score(t):
  u=evolution(H,t);return np.min(np.sum(abs(u[:,i]*u[:,j].conj())**2,axis=0))
 return max(np.linspace(.15,1.,18),key=score)

def fit(us,pairs,E):
 n=us.shape[1];A=design_rows(us,pairs).reshape(-1,2*len(pairs)+n);G=A.T@A;ev=np.linalg.eigvalsh(G);rank=int(np.sum(ev>max(ev[-1],1)*1e-10));sig=float(np.sqrt(max(ev[0],0))) if rank==len(ev) else 0.;W=solve(G+LAM*len(us)*np.eye(len(G)),A.T,assume_a='pos')[:2*len(E)];return W.reshape(2*len(E),len(us),n).transpose(1,0,2).copy(),rank,sig

def assess(us,W,E,states):
 s,n=us.shape[:2];i,j=np.array(E).T;out={}
 for regime,rr in states.items():
  denom=bias=denJ=biasJ=0.;var=np.zeros(len(BUDGETS));varJ=var.copy();maxabs=var.copy()
  for C in rr:
   pr,cov=rowcov(us,C,regime);z=C[i,j];x=np.column_stack((z.real,z.imag)).ravel();est=np.einsum('skv,sv->k',W,pr);delta=est-x;vs=np.maximum(np.sum((W@cov)*W,axis=2),0).T;denom+=x@x;bias+=delta@delta;denJ+=x[1::2]@x[1::2];biasJ+=delta[1::2]@delta[1::2]
   for b,R in enumerate(BUDGETS):
    v=vs@(1/allocation(R,s));var[b]+=v.sum();varJ[b]+=v[1::2].sum();maxabs[b]+=np.max((delta**2+v).reshape(-1,2).sum(axis=1))
  out[regime]=[{'budget':R,'rmse_pct':100*np.sqrt((bias+var[b])/denom),'current_rmse_pct':100*np.sqrt((biasJ+varJ[b])/denJ),'bias_pct':100*np.sqrt(bias/denom),'max_edge_rms':float(np.sqrt(maxabs[b]/len(rr)))} for b,R in enumerate(BUDGETS)]
 return out

def bench(name,G,rng):
 n=len(G);E=sorted(tuple(sorted(e)) for e in G.edges());dist=dict(nx.all_pairs_shortest_path_length(G,cutoff=RADIUS));es=set(E);pairs=E+[(i,j) for i in range(n) for j in range(i+1,n) if j in dist[i] and (i,j) not in es];H0=-nx.to_numpy_array(G,nodelist=range(n));angle=2*np.pi*(np.sqrt(5)-1)/2*np.arange(n);H=H0+np.diag(.4*np.cos(angle+.2));states=make_states(n,E,rng);m,p,c=masks_local(G);s=len(m);t=fixed_time(H,E);Q=evolution(H,t)[None,:,:]*m[:,None,:];K=np.array([evolution(H0+np.diag(rng.uniform(0,5)*np.cos(angle+rng.uniform(0,2*np.pi))),rng.uniform(.1,5)) for _ in range(s)]);T=np.array([evolution(H,tt) for tt in np.linspace(.1,5,s)]);results=[]
 for method,us in [('SparseFFPC',Q),('Kiser-inspired',K),('Fixed-H time grid',T)]:
  start=time.time();W,rank,sig=fit(us,pairs,E);data=assess(us,W,E,states);elapsed=time.time()-start
  for regime,vals in data.items():
   for d in vals:results.append(dict(graph=name,n=n,edges=len(E),method=method,regime=regime,settings=s,rank=rank,columns=2*len(pairs)+n,sigma_min=sig,seconds=elapsed,**d))
 return {'name':name,'n':n,'edges':len(E),'colors':int(c.max()+1),'prime':p,'time':float(t),'settings':s,'full_ffpc_settings':int(nextprime(max(2,n-1)))**2,'rows':results}

if __name__=='__main__':
 rng=np.random.default_rng(SEED);start=time.time();allres=[];out=Path(__file__).resolve().parent
 for n in (10,20,50,70,100):
  for name,G in [('Path',nx.path_graph(n)),('Cycle',nx.cycle_graph(n))]:
   r=bench(f'{name}-{n}',G,rng);allres.append(r);print(r['name'],r['settings'],[(d['method'],d['regime'],round(d['rmse_pct'],2)) for d in r['rows'] if d['budget']==10000],flush=True)
   flat=[d for r in allres for d in r['rows']];(out/'scale_results.json').write_text(json.dumps({'seed':SEED,'states_per_regime':NSTATE,'radius':RADIUS,'ridge_lambda':LAM,'elapsed_seconds':time.time()-start,'graphs':allres},indent=2));
   with (out/'scale_results.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=flat[0]);w.writeheader();w.writerows(flat)
