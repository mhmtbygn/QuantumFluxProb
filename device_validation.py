"""Portable 4-qubit QASM2 validation for a one-excitation chain.
Default counts are SIMULATED. For device counts use --counts FILE with the same schema.
Qubit q[i] corresponds to integer bit i (QASM register strings are MSB first).
"""
import argparse,json, numpy as np
from pathlib import Path
from scipy.linalg import expm
N=4;P=5;S=P*P;T=.65;STEPS=8;SHOTS=2000;SEED=2712026
E=[(0,1),(1,2),(2,3)];OUT=Path('device');OUT.mkdir(exist_ok=True)
I=np.eye(2);X=np.array([[0,1],[1,0]],complex);Y=np.array([[0,-1j],[1j,0]],complex);Z=np.diag([1,-1]);H=np.array([[1,1],[1,-1]])/np.sqrt(2)
def one(M,i):
 out=np.ones((1,1),complex)
 for j in reversed(range(N)):out=np.kron(out,M if j==i else I)
 return out

def cx(i,j):
 a=np.zeros((2**N,2**N));
 for k in range(2**N):a[k^((1<<j) if k>>i&1 else 0),k]=1
 return a

def program(a,b):
 lines=['OPENQASM 2.0;','include "qelib1.inc";','qreg q[4];','creg c[4];'];U=np.eye(2**N,dtype=complex)
 def gate(name,mat,i,j=None,angle=None):
  nonlocal U
  arg=f'({angle:.17g})' if angle is not None else '';lines.append(f'{name}{arg} q[{i}]'+(f',q[{j}]' if j is not None else '')+';');U=(cx(i,j) if j is not None else one(mat,i))@U
 def rot(axis,t,i):gate('r'+axis,expm(-.5j*t*{'x':X,'z':Z}[axis]),i,angle=t)
 def pair(i,j,theta):
  # exp(+i theta (XX+YY)/2): nearest-neighbour exchange.
  for ax in ('x','y'):
   for k in (i,j):
    if ax=='x':gate('h',H,k)
    else:rot('x',-np.pi/2,k)
   gate('cx',None,i,j);rot('z',-theta,j);gate('cx',None,i,j)
   for k in (i,j):
    if ax=='x':gate('h',H,k)
    else:rot('x',np.pi/2,k)
 gate('x',X,0)
 for i,th in enumerate([np.arccos(.5),np.arccos(1/np.sqrt(3)),np.pi/4]):pair(i,i+1,th)
 psi=U[:,0].copy();U=np.eye(2**N,dtype=complex)
 for v in range(N):
  th=2*np.pi*((a*v+b*v*v)%P)/P;gate('u1',np.diag([1,np.exp(1j*th)]),v,angle=th)
 for _ in range(STEPS):
  for i,j in (E[0],E[2]):pair(i,j,T/(2*STEPS))
  pair(*E[1],T/STEPS)
  for i,j in (E[0],E[2]):pair(i,j,T/(2*STEPS))
 lines+=['measure q -> c;'];return '\n'.join(lines)+'\n',U,psi

def run(count_path=None):
 ids=[(a,b) for a in range(P) for b in range(P)];idx=2**np.arange(N);us=[];pr=[];rng=np.random.default_rng(SEED)
 for a,b in ids:
  q,U,psi=program(a,b);(OUT/f'mask_{a}_{b}.qasm').write_text(q);sub=U[np.ix_(idx,idx)];assert np.max(abs(sub.conj().T@sub-np.eye(N)))<1e-12;us.append(sub);p=abs(U@psi)**2;pr.append(p/p.sum())
 us=np.array(us);pr=np.array(pr);rho=np.outer(psi[idx],psi[idx].conj());truth=np.array([rho[i,j] for i,j in E]);labels=[format(k,'04b') for k in range(16)];occupation=((np.arange(16)[:,None]>>np.arange(N))&1).astype(float)
 def recover(q):
  u=us[0];c=np.array([u[:,i]*u[:,j].conj() for i,j in E]).T;mask=np.exp(2j*np.pi*np.array([[(a*(i-j)+b*(i*i-j*j))%P for i,j in E] for a,b in ids])/P);f=mask.conj().T@q/S;return np.sum(c.conj().T*f,axis=1)/np.sum(abs(c)**2,axis=0)
 exact=recover(pr@occupation);assert np.max(abs(exact-truth))<1e-12
 def evaluate(counts):
  a=np.array([[d.get(k,0) for k in labels] for d in counts],float);assert a.shape==(S,16) and np.all(a>=0) and np.all(a.sum(axis=1)>0) and np.all(a==np.floor(a));q=(a/a.sum(axis=1,keepdims=True))@occupation;est=recover(q);return {'shots':int(a.sum()),'relative_rmse_pct':float(100*np.linalg.norm(est-truth)/np.linalg.norm(truth)),'max_absolute_error':float(max(abs(est-truth))),'estimates':[[float(z.real),float(z.imag)] for z in est]}
 def make(flip):
  M=np.array([[flip**((i^j).bit_count())*(1-flip)**(N-(i^j).bit_count()) for j in range(16)] for i in range(16)]);counts=[dict(zip(labels,map(int,rng.multinomial(SHOTS,p@M)))) for p in pr];return counts
 if count_path:
  data=json.loads(Path(count_path).read_text());assert data['masks']==[list(t) for t in ids];print(json.dumps({'source':'user-supplied counts (provenance not verified)','result':evaluate(data['counts'])},indent=2));return
 results={'source':'simulated, not device data','truth':[[float(z.real),float(z.imag)] for z in truth],'noiseless_max_error':float(max(abs(exact-truth))),'trotter_steps':STEPS,'settings':S,'shots_per_setting':SHOTS,'scenarios':{}}
 for label,flip in [('ideal',0.),('readout_flip_1pct',.01)]:
  counts=make(flip);(OUT/f'{label}_SIMULATED_counts.json').write_text(json.dumps({'source':'simulated','masks':ids,'counts':counts},indent=2));results['scenarios'][label]=evaluate(counts)
 (OUT/'results_SIMULATED.json').write_text(json.dumps(results,indent=2));print(json.dumps(results,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--counts');run(p.parse_args().counts)
