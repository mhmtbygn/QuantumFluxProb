"""Exact modular witnesses for the subcubic theorem (not a general conjecture test)."""
import numpy as np, networkx as nx, json
from pathlib import Path
P=10091; L=1009; z=pow(2,10,P)
assert z!=1 and pow(z,L,P)==1

def rank(A):
 A=np.array(A,dtype=np.int64)%P;r=0
 for j in range(A.shape[1]):
  nz=np.flatnonzero(A[r:,j]);
  if not len(nz):continue
  k=r+nz[0];A[[r,k]]=A[[k,r]];A[r]=A[r]*pow(int(A[r,j]),-1,P)%P;A[r+1:]=(A[r+1:]-A[r+1:,j,None]*A[r])%P;r+=1
  if r==min(A.shape):break
 return r

def cert(G,rng):
 n=len(G);E=sorted(tuple(sorted(e)) for e in G.edges());i,j=np.array(E).T;B=np.zeros((n,len(E)),dtype=np.int64);B[i,np.arange(len(E))]=1;B[j,np.arange(len(E))]=-1;cut=set(nx.articulation_points(G));v=next(v for v in G if v not in cut);a,b,c=sorted(G[v]);rec={'n':n,'edges':E,'v':v,'a':a,'b':b,'c':c,'certificates':{}}
 for kind,m in [('K',2),('J',1),('C',1)]:
  for trial in range(100):
   d=rng.integers(-400,401,(m,n))*2;d[:,v]=(d[:,a]+d[:,b])//2;diff=d[:,i]-d[:,j];w=[]
   for row in diff:
    if kind=='C':w.append(row**2%P)
    else:w.append(np.array([(pow(z,int(g)%L,P)+(-1 if kind=='K' else 1)*pow(z,-int(g)%L,P))%P for g in row]))
   # Omitting 2i (sine) or 2 (cosine) only rescales an entire block.
   A=np.vstack(([B] if kind!='K' else [])+[B*row for row in w]);r=rank(A)
   if r==len(E):break
  assert r==len(E),(kind,n,r);rec['certificates'][kind]={'rank_mod':r,'profiles':d.tolist(),'trials':trial+1}
 return rec
if __name__=='__main__':
 rng=np.random.default_rng(20261203);graphs=[nx.complete_graph(4),nx.petersen_graph(),nx.complete_bipartite_graph(3,3)]
 for n in [8,10,14,20,30,50,70,100]:
  for _ in range(5):
   while True:
    G=nx.random_regular_graph(3,n,seed=int(rng.integers(2**31)))
    if nx.is_connected(G):break
   graphs.append(G)
 records=[cert(G,rng) for G in graphs];out={'prime':P,'root_order':L,'root':z,'graphs':len(records),'full_rank_certificates':3*len(records),'records':records};Path(__file__).with_name('subcubic_results.json').write_text(json.dumps(out,indent=2));print(out['graphs'],out['full_rank_certificates'])
