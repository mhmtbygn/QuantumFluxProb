import numpy as np, networkx as nx
exec(open('o2.py').read().split('def ring')[0])
rng=np.random.default_rng(5)
gs={"star5":nx.star_graph(4),"P5":nx.path_graph(5),"K4":nx.complete_graph(4),"C6":nx.cycle_graph(6),"K23":nx.complete_bipartite_graph(2,3),"petersen":nx.petersen_graph(),"tree":nx.balanced_tree(2,2)}
for name,g in gs.items():
    N=g.number_of_nodes(); res=[]
    for trial in range(3):
        H=np.diag(rng.normal(size=N)).astype(complex)
        for u,v in g.edges(): z=rng.normal()+ (1j*rng.normal() if trial==2 else 0); H[u,v]=z; H[v,u]=np.conj(z)
        res.append(N*N-krylov(H))
    # random hopping but zero diagonal (bipartite chiral case)
    H=np.zeros((N,N))
    for u,v in g.edges(): H[u,v]=H[v,u]=rng.normal()
    print(name,"dimN_H random(real,real,complex)=",res," zero-diag random real:",N*N-krylov(H))
