import numpy as np, networkx as nx
from networkx.generators.atlas import graph_atlas_g
rng=np.random.default_rng(7)
def Bmat(g):
    nodes=list(g.nodes()); idx={v:i for i,v in enumerate(nodes)}; E=list(g.edges())
    B=np.zeros((len(nodes),len(E)))
    for e,(u,v) in enumerate(E): B[idx[u],e]=1;B[idx[v],e]=-1
    return B
def Kmap(B,phis): return np.vstack([B@np.diag(np.sin(B.T@p)) for p in phis])
def Jmap(B,phis): return np.vstack([B]+[B@np.diag(np.cos(B.T@p)) for p in phis])
def fullrank(M,ncol,tries=3):
    best=0
    for _ in range(tries):
        s=np.linalg.svd(M(),compute_uv=False); r=(s>1e-9*s[0]).sum(); best=max(best,r)
        if best==ncol: return True,s[ncol-1]
    return False,None
def test(g,label=""):
    B=Bmat(g); N,Ecount=B.shape; D=max(d for _,d in g.degree())
    out={}
    for kind,m in (("K",D-1),("J",D-2)):
        f=(lambda: Kmap(B,[rng.uniform(0,2*np.pi,N) for _ in range(m)])) if kind=="K" else (lambda: Jmap(B,[rng.uniform(0,2*np.pi,N) for _ in range(m)]))
        ok,smin=fullrank(f,Ecount); out[kind]=ok
    return out
bad=[];cnt=0
for g in graph_atlas_g()[1:]:
    if g.number_of_nodes()<2 or not nx.is_connected(g): continue
    if max(d for _,d in g.degree())<3: continue
    cnt+=1; r=test(g)
    if not all(r.values()): bad.append((g.number_of_nodes(),list(g.edges()),r))
print("atlas graphs tested:",cnt,"failures:",len(bad)); print(bad[:5])
