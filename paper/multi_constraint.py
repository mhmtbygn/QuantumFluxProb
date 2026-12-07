import networkx as nx, random, json
from bootstrap_prover import prove
def search(G,m,kind,tries=400,seed=1):
    rng=random.Random(seed); V=list(G.nodes())
    for t in range(tries):
        k=rng.randint(1,max(1,len(V)//2)); used=set(); cons=[]
        for v in rng.sample(V,len(V)):
            if len(cons)>=k: break
            nb=[w for w in G.neighbors(v)]
            if v in used: continue
            a,c=rng.sample(nb,2); cons.append((v,a,c)); used|={v}
        if prove(G,m,kind,tuple(cons)): return cons
    return None
res=[]
for d,a in [(5,3),(6,4)]:
    for n in (8,10,12):
        G=nx.random_regular_graph(d,n,seed=n)
        cK=search(G,a,'K'); cJ=search(G,a-1,'J')
        res.append(dict(d=d,N=n,a=a,K=cK,J=cJ)); print(d,n,'K',cK is not None,'J',cJ is not None,flush=True)
for G,name in [(nx.icosahedral_graph(),'icosahedron'),(nx.complete_graph(6),'K6'),(nx.complete_graph(7),'K7')]:
    a={'icosahedron':3,'K6':3,'K7':4}[name]; cK=search(G,a,'K'); cJ=search(G,a-1,'J'); res.append(dict(name=name,K=cK,J=cJ)); print(name,cK is not None,cJ is not None)
json.dump(res,open('multi_constraint.json','w'),indent=1,default=str)
