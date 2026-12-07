"""Kiser et al. arXiv:2510.23591v1 Fig.1 local parameter reimplementation.
Exact state-conditional shot risk, independently chosen input patch radius; not author code.
"""
import json, numpy as np, networkx as nx
from scipy.linalg import eigh_tridiagonal,eigh
from pathlib import Path
import scaling.scale_benchmark as b
rng=np.random.default_rng(20261204)
def evol(n,h,phase,t):
 d=h*np.cos(2*np.pi*np.cos(2/3)*np.arange(n)+phase);w,v=eigh_tridiagonal(d,-np.ones(n-1));return (v*np.exp(-1j*t*w))@v.T

def inverse(U,sites,patch,edge,cutoff):
 # Orthonormal real Hermitian coordinates, matching Hilbert-Schmidt norm.
 V=U[:,sites][:,:,patch];i,j=np.triu_indices(len(patch),1);z=V[:,:,i]*V[:,:,j].conj();A=np.concatenate([np.sqrt(2)*z.real,-np.sqrt(2)*z.imag,abs(V)**2],axis=2);S=len(U);A=A.reshape(-1,A.shape[-1]);F=A/S;ev,Q=eigh(F.T@F);keep=ev>cutoff**2;Qi=Q[:,keep];G=(Qi/ev[keep])@Qi.T@F.T;k=np.flatnonzero((patch[i]==edge[0])&(patch[j]==edge[1]))[0];W=G[[k,k+len(i)]]/np.sqrt(2);return W.reshape(2,S,len(sites)).transpose(1,0,2),int(keep.sum())

def risk(U,W,sites,edge,states,R):
 S=len(U);alloc=b.allocation(R,S);i,j=edge;num=den=ab=cur=curden=ran=0.;mx=0.
 for C in states:
  V=U[:,sites,:];P=V@C@V.conj().transpose(0,2,1);p=np.diagonal(P,axis1=1,axis2=2).real;cov=-abs(P)**2;k=np.arange(len(sites));cov[:,k,k]=p*(1-p)
  # W maps the one-shot random-setting observation to a target estimate; /S for stratified means.
  u=np.einsum('skv,sv->sk',W,p);mean=u.mean(axis=0);x=np.array([C[i,j].real,C[i,j].imag]);d=mean-x;v=np.maximum(np.sum((W@cov)*W,axis=2),0);var=(v/alloc[:,None]).sum(axis=0)/S**2;random_var=(v.mean(axis=0)+(u*u).mean(axis=0)-mean*mean)/R
  num+=(d*d+var).sum();den+=x@x;ab+=d@d;cur+=d[1]**2+var[1];curden+=x[1]**2;ran+=(d*d+random_var).sum();mx=max(mx,float(np.sqrt((d*d+var).sum())))
 return {'relative_rmse_pct':100*np.sqrt(num/den),'absolute_complex_rmse':np.sqrt(num/len(states)),'absolute_imag_rmse':np.sqrt(cur/len(states)),'relative_imag_rmse_pct':100*np.sqrt(cur/curden),'bias_abs':np.sqrt(ab/len(states)),'random_setting_relative_rmse_pct':100*np.sqrt(ran/den),'max_state_abs_rmse':mx}

def run():
 out=[];b.NSTATE=30
 for n in (20,70,100):
  G=nx.path_graph(n);E=list(G.edges());edge=(n//2-1,n//2);sites=np.arange(edge[0]-2,edge[0]+3);patch=np.arange(max(0,edge[0]-8),min(n,edge[0]+9));states=b.make_states(n,E,rng)['fermion'];tuples=rng.choice(30**3,400,replace=False);a,c,d=np.unravel_index(tuples,(30,30,30));K=np.array([evol(n,6*(h+1)/30,2*np.pi*(p+1)/30,5*(t+1)/30) for t,h,p in zip(a,c,d)]);H=-nx.to_numpy_array(G)+np.diag(.4*np.cos(2*np.pi*(np.sqrt(5)-1)/2*np.arange(n)+.2));m,_,_=b.masks_local(G);t=b.fixed_time(H,E);Q=b.evolution(H,t)[None,:,:]*m[:,None,:]
  for method,U in [('Kiser-local-400',K),('QFP-SparseFFPC',Q)]:
   W,rank=inverse(U,sites,patch,edge,1e-3)
   for R in (1000,4000,10000,50000):
    row={'n':n,'method':method,'settings':len(U),'copies':R,'edge':edge,'rank_truncated':rank,'input_radius':8,'output_radius':2,**risk(U,W,sites,edge,states,R)};out.append(row);print(n,method,R,round(row['relative_rmse_pct'],3),round(row['absolute_complex_rmse'],5),flush=True)
 Path('results/local_replication.json').write_text(json.dumps({'seed':20261204,'states':30,'cutoff_scaled_forward':1e-3,'results':out},indent=2))
if __name__=='__main__':run()
