import numpy as np, networkx as nx
src=open('o2.py').read().split('def ring')[0]; exec(src)
def gapinfo(H):
    E=np.linalg.eigvalsh(H); N=len(E)
    g=[E[a]-E[b] for a in range(N) for b in range(N) if a!=b]
    g=np.sort(np.abs(g)); d=np.diff(g)
    return np.min(np.diff(E)), np.min(d[d>-1]) if len(d) else None
rng=np.random.default_rng(5)
for name,g in {"K4":nx.complete_graph(4),"K5":nx.complete_graph(5),"petersen":nx.petersen_graph(),"tree":nx.balanced_tree(2,2)}.items():
  N=g.number_of_nodes()
  for trial in range(4):
    for zd in (True,False):
        H=np.zeros((N,N),complex) if zd else np.diag(rng.normal(size=N)).astype(complex)
        for u,v in g.edges(): z=rng.normal()+1j*rng.normal()*(trial%2); H[u,v]=z;H[v,u]=np.conj(z)
        print(name,trial,"zerodiag" if zd else "randdiag","kry",N*N-krylov(H),"spec",N*N-spectral(H),"minEgap,min gap-diff",np.round(gapinfo(H),6))
