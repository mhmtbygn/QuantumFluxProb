import networkx as nx, random, json, itertools
from degree_theorem_certs import certify, degeneracy, rank_mod, phi_matrix
rng=random.Random(5)
def arb_exact(G):
    # Nash-Williams via max density over subgraphs: exact using networkx-free closure is complex; use pebble-free check:
    # arboricity = max over subgraphs ceil(|E'|/(|V'|-1)); for these test graphs compute by greedy densest-subgraph LP-free bound:
    import math
    best=0;V=list(G.nodes())
    if len(V)<=11:
        for k in range(2,len(V)+1):
            for S in itertools.combinations(V,k):
                e=G.subgraph(S).number_of_edges(); best=max(best,-(-e//(k-1)))
        return best
    # exact for graphs where whole graph is densest (regular, vertex-transitive): report whole-graph value and core values
    vals=[]
    for k in range(1,max(nx.core_number(G).values())+1):
        C=nx.k_core(G,k)
        for comp in nx.connected_components(C):
            H=C.subgraph(comp); vals.append(-(-H.number_of_edges()//(H.number_of_nodes()-1)) if H.number_of_nodes()>1 else 0)
    return max(vals)
out=[]
# negative controls: below the lower bound must fail
for name,G,m,k in [("K5",nx.complete_graph(5),2,'K'),("K_{4,4}",nx.complete_bipartite_graph(4,4),2,'K'),("octahedron",nx.octahedral_graph(),1,'J')]:
    r=certify(nx.convert_node_labels_to_integers(G),m,k,None,rng,tries=3) is not None; out.append(dict(graph=name,test="negative control below a",m=m,map=k,full_rank=r)); print(out[-1])
fam=[("icosahedron (planar, 5-regular)",nx.icosahedral_graph()),("K6",nx.complete_graph(6)),("K7",nx.complete_graph(7)),
     ("random 5-regular N=12",nx.random_regular_graph(5,12,seed=1)),("random 5-regular N=20",nx.random_regular_graph(5,20,seed=2)),
     ("random 6-regular N=14",nx.random_regular_graph(6,14,seed=3)),("K_{5,5}",nx.complete_bipartite_graph(5,5)),("K_{6,6}",nx.complete_bipartite_graph(6,6)),
     ("hypercube Q5",nx.hypercube_graph(5)),("K_{3,3,3}",nx.complete_multipartite_graph(3,3,3))]
# planar triangulations (a=3, q up to 5): random Delaunay-like via stacked/apollonian & random maximal planar
def random_maximal_planar(n,seed):
    import numpy as np
    from scipy.spatial import Delaunay
    p=np.random.default_rng(seed).random((n,2)); T=Delaunay(p); G=nx.Graph()
    for s in T.simplices: G.add_edges_from(itertools.combinations(s,2))
    return G
for n,s in [(12,1),(20,2),(30,3)]: fam.append((f"Delaunay planar N={n}",random_maximal_planar(n,s)))
# Delta=4, a=2, q=3 graphs (open class): search small random graphs
cnt=0; seed=0
while cnt<6 and seed<4000:
    seed+=1; G=nx.gnm_random_graph(9,13,seed=seed)
    if not nx.is_connected(G) or max(dict(G.degree()).values())!=4: continue
    if degeneracy(G)==3 and arb_exact(G)==2: fam.append((f"Delta=4,a=2,q=3 gnm seed {seed}",G)); cnt+=1
for name,G in fam:
    G=nx.convert_node_labels_to_integers(G); a=arb_exact(G); q=degeneracy(G); D=max(dict(G.degree()).values())
    wK=certify(G,a,'K',None,rng,tries=6); wJ=certify(G,a-1,'J',None,rng,tries=6) if a>1 else []; rK=wK is not None; rJ=wJ is not None
    out.append(dict(graph=name,N=G.number_of_nodes(),edges=[list(e) for e in G.edges()],E=G.number_of_edges(),Delta=D,a=a,q=q,K_full_rank_at_a=rK,J_full_rank_at_a_minus_1=rJ,witness_labels=dict(K=wK,J=wJ))); print({k:v for k,v in out[-1].items() if k not in ('edges','witness_labels')})
json.dump(out,open("open_class_checks.json","w"),indent=1)
