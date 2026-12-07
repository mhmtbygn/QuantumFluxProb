import numpy as np, networkx as nx, itertools
from networkx.generators.atlas import graph_atlas_g
viol=0; checked=0; other=set()
for g in graph_atlas_g()[1:]:
    if not nx.is_connected(g) or g.number_of_nodes()<3: continue
    N=g.number_of_nodes()
    for v in g:
        if g.degree(v)<2: continue
        for a,c in itertools.permutations(g.neighbors(v),2):
            S=np.eye(N); S[c]=0; S[c,v]=2; S[c,a]=-1  # phi = S psi ; row c: 2phi_v - phi_a
            def form(u,w): return S[u]-S[w]
            for u in g:
                nb=list(g.neighbors(u))
                for w in nb:
                    if np.allclose(form(u,w),0): viol+=1
                for w,w2 in itertools.combinations(nb,2):
                    checked+=1
                    f1,f2=form(u,w),form(u,w2)
                    if np.allclose(f1,f2) or np.allclose(f1,-f2):
                        if not (u==v and {w,w2}=={a,c}): viol+=1; other.add((u,w,w2))
print("pairs checked",checked,"unexpected coincidences",viol)
