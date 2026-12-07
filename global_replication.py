"""Global Kiser protocol: published geometry/controls, independent implementation.
Compare off-diagonal absolute HS-coordinate shot variance at C=I/2, not relative RMSE.
Empty ancillas, initial system along y=0 (explicit geometry convention).
"""
import json,numpy as np
from pathlib import Path
from scipy.sparse import diags,kron,eye
from scipy.sparse.linalg import expm_multiply
from scipy.linalg import cholesky,solve_triangular,eigh
from sympy import nextprime

def chain(n):return diags([np.ones(n-1),np.ones(n-1)],[-1,1],shape=(n,n),format='csr')
def run(n):
 ny=n+10;N=n*ny;x=np.tile(np.arange(n),ny);y=np.repeat(np.arange(ny),n);theta=.798;H=-kron(eye(ny),chain(n))-kron(chain(ny),eye(n))+diags(np.cos(2*np.pi*(np.cos(theta)*x+np.sin(theta)*y)));V0=np.zeros((N,n));V0[:n]=np.eye(n);V=expm_multiply(-1j*.75*n*H,V0);assert np.max(abs(V.conj().T@V-np.eye(n)))<1e-9
 i,j=np.triu_indices(n,1);M=len(i);D=n*n;F=np.empty((N,D));F[:,:n]=abs(V)**2
 # Build in chunks to reduce memory.
 for start in range(0,M,128):
  k=slice(start,min(M,start+128));z=V[:,i[k]]*V[:,j[k]].conj();F[:,n+start:n+k.stop]=np.sqrt(2)*z.real;F[:,n+M+start:n+M+k.stop]=-np.sqrt(2)*z.imag
 q=.5*np.sum(abs(V)**2,axis=1);W=np.empty((N,N));
 for start in range(0,N,128):
  sl=slice(start,min(N,start+128));W[sl]=-.25*abs(V[sl]@V.conj().T)**2
 W[np.diag_indices(N)]+=q
 L=cholesky(W,lower=True,overwrite_a=True,check_finite=False);del W
 Y=solve_triangular(L,F,lower=True,overwrite_b=True,check_finite=False);del F,L
 info=Y.T@Y;del Y
 # Same exact inverse model as published for empty ancillas, if full rank and well conditioned.
 e,Q=eigh(info,overwrite_a=True,check_finite=False);tol=max(e[-1]*1e-12,1e-15);rank=int((e>tol).sum());
 if rank==D:
  dg=np.sum(Q**2/e,axis=1);kr={'rank':rank,'columns':D,'condition_information':float(e[-1]/e[0]),'average_offdiag_variance':float(dg[n:].mean()),'max_coordinate_offdiag_variance':float(dg[n:].max()),'average_all_variance':float(dg.mean()),'worst_all_variance':float(1/e[0]),'middle_imag_variance':float(dg[n+M+np.flatnonzero((i==n//2-1)&(j==n//2))[0]]),'long_imag_variance':float(dg[n+M+np.flatnonzero((i==0)&(j==n//2))[0]])}
 else:kr={'rank':rank,'columns':D,'min_eig':float(e[0]),'max_eig':float(e[-1]),'status':'numerically unresolved full inverse'}
 del Q,e
 # QFP full finite-field coding, no ancillas; optimize one common time by average variance.
 h=-chain(n).toarray()+np.diag(.4*np.cos(2*np.pi*(np.sqrt(5)-1)/2*np.arange(n)+.2));w,u=eigh(h);best=None
 for t in np.linspace(.1*n,2*n,121):
  U=(u*np.exp(-1j*t*w))@u.T;norm=np.sum(abs(U[:,i])**2*abs(U[:,j])**2,axis=0);var=.25/np.maximum(norm,1e-300)
  if best is None or var.mean()<best[0]:best=(float(var.mean()),float(t),var)
 v,t,var=best;S=int(nextprime(max(2,n-1)))**2;R=10000;alloc=np.full(S,R//S);alloc[:R%S]+=1;factor=float(R*np.sum(1/alloc)/S**2) if min(alloc)>0 else None
 qr={'settings':S,'time':t,'average_offdiag_variance':v,'max_coordinate_offdiag_variance':float(var.max()),'middle_imag_variance':float(var[np.flatnonzero((i==n//2-1)&(j==n//2))[0]]),'long_imag_variance':float(var[np.flatnonzero((i==0)&(j==n//2))[0]]),'allocation_factor_at_10000':factor,'diagonal_recovery_not_evaluated':True}
 return {'n':n,'ancilla_sites':N-n,'total_sites':N,'Kiser_global':kr,'QFP_full':qr}
if __name__=='__main__':
 import sys
 ns=[int(a) for a in sys.argv[1:]] or [10,20,70];out=[]
 for n in ns:
  r=run(n);out.append(r);print(r,flush=True);Path('results/global_replication.json').write_text(json.dumps({'metric':'unit Hilbert-Schmidt real coordinate variance times copies, reference covariance I/2','geometry':'system y=0, N by N+10, empty ancillas','results':out},indent=2))
