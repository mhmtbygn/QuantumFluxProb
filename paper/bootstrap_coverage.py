import networkx as nx, json, random, itertools, time
from networkx.generators.atlas import graph_atlas_g
from bootstrap_prover import find_proof
def arb_exact(G):
    V=list(G.nodes()); best=0
    for k in range(2,len(V)+1):
        for S in itertools.combinations(V,k):
            e=G.subgraph(S).number_of_edges()
            if e: best=max(best,-(-e//(k-1)))
    return best
def degen(G): return max(nx.core_number(G).values())
out={'families':{}}
def run(name,graphs,arbf):
    rec=[];t=time.time()
    for G in graphs:
        G=nx.convert_node_labels_to_integers(G); a=arbf(G); q=degen(G); D=max(dict(G.degree()).values())
        k=find_proof(G,a,'K')[0]; j=find_proof(G,a-1,'J')[0] if a>1 else 'trivial'
        rec.append(dict(N=G.number_of_nodes(),E=G.number_of_edges(),a=a,q=q,Delta=D,K=k,J=j))
    pk=sum(r['K'] is not None for r in rec); pj=sum(r['J'] is not None for r in rec)
    out['families'][name]=dict(count=len(rec),proved_K=pk,proved_J=pj,proved_both=sum((r['K'] is not None and r['J'] is not None) for r in rec),records=rec,seconds=round(time.time()-t,1))
    print(f'{name:45s} n={len(rec):4d}  K proved {pk:4d}  J proved {pj:4d}  both {out["families"][name]["proved_both"]}',flush=True)
atlas=[G for G in graph_atlas_g()[1:] if G.number_of_nodes()>=2 and nx.is_connected(G)]
hard=[G for G in atlas if degen(G)>arb_exact(G)]
run('atlas N<=7, degeneracy > arboricity',hard,arb_exact)
rng=random.Random(3); a2q3=[]; s=0
while len(a2q3)<60 and s<20000:
    s+=1; n=rng.randint(8,12); G=nx.gnm_random_graph(n,rng.randint(n+3,2*n-3),seed=s)
    if nx.is_connected(G) and degen(G)==3 and arb_exact(G)==2: a2q3.append(G)
run('random graphs N=8-12 with a=2, q=3',a2q3,arb_exact)
reg=lambda d: (lambda G: -(-(d*G.number_of_nodes()//2)//(G.number_of_nodes()-1)))
run('random 5-regular N=8-20',[nx.random_regular_graph(5,n,seed=n) for n in (8,10,12,14,16,18,20)],reg(5))
run('random 6-regular N=8-20',[nx.random_regular_graph(6,n,seed=n) for n in (8,10,12,14,16,18,20)],reg(6))
run('4-regular (degree theorem, control)',[nx.random_regular_graph(4,n,seed=n) for n in (8,10,14,20)],reg(4))
json.dump(out,open('bootstrap_coverage.json','w'),indent=1,default=str)
