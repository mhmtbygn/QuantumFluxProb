import numpy as np, networkx as nx
exec(open('a1.py').read().split('bad=[]')[0])
def onL(g,m,kind):
    B=Bmat(g); nodes=list(g.nodes()); idx={v:i for i,v in enumerate(nodes)}
    v=max(g.degree(),key=lambda x:x[1])[0]; nb=list(g.neighbors(v)); a,c=nb[0],nb[1]
    def prof():
        p=rng.uniform(0,2*np.pi,len(nodes)); p[idx[c]]=2*p[idx[v]]-p[idx[a]]; return p
    M=(lambda: Kmap(B,[prof() for _ in range(m)])) if kind=="K" else (lambda: Jmap(B,[prof() for _ in range(m)]))
    return fullrank(M,B.shape[1])[0]
gs={}
for n in range(4,10): gs[f"K{n}"]=nx.complete_graph(n)
for n in range(3,7): gs[f"K{n},{n}"]=nx.complete_bipartite_graph(n,n)
gs["K3,6"]=nx.complete_bipartite_graph(3,6); gs["K2,7"]=nx.complete_bipartite_graph(2,7)
for n in range(5,12): gs[f"W{n}"]=nx.wheel_graph(n)
gs["K3,3,3"]=nx.complete_multipartite_graph(3,3,3); gs["K2,2,2,2"]=nx.complete_multipartite_graph(2,2,2,2)
gs["icosa"]=nx.icosahedral_graph(); gs["dodeca"]=nx.dodecahedral_graph(); gs["Q5"]=nx.hypercube_graph(5)
for i in range(12):
    g=nx.gnm_random_graph(rng.integers(8,16),rng.integers(15,40),seed=int(rng.integers(1e9)))
    if nx.is_connected(g): gs[f"gnm{i}"]=g
for i,(n,d) in enumerate([(10,5),(12,5),(10,6),(14,6),(12,7)]): gs[f"{d}reg{n}"]=nx.random_regular_graph(d,n,seed=i)
# two hubs joined, many degree-3 vertices
g=nx.Graph(); g.add_edges_from([(0,i) for i in range(2,8)]+[(1,i) for i in range(2,8)]+[(i,i+1) for i in range(2,7)]+[(0,1)]); gs["twohub"]=g
for name,g in gs.items():
    g=nx.convert_node_labels_to_integers(g); D=max(d for _,d in g.degree())
    r=test(g); rl={k:onL(g,D-1 if k=="K" else D-2,k) for k in "KJ"}
    neg=test_neg=None
    # negative control: m one less
    B=Bmat(g); N=B.shape[0]
    negK=fullrank(lambda: Kmap(B,[rng.uniform(0,2*np.pi,N) for _ in range(D-2)]),B.shape[1])[0]
    print(f"{name:9s} N={g.number_of_nodes():3d} E={g.number_of_edges():3d} D={D} full:{r} onL:{rl} K at D-2 full? {negK}")
