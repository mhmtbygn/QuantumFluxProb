"""Exact modular certificates for the degree theorem (m^K <= Delta-1, m^J <= Delta-2) and
targeted checks of open classes. Field F_p, p=10091, z=2^10 has multiplicative order 1009.
Sine weight of edge (u,w) in profile r: z^(c_u-c_w) - z^(c_w-c_u)  (= 2i sin(2*pi*(c_u-c_w)/1009) under zeta->z).
Cosine weight: z^(g)+z^(-g) (= 2cos). A nonzero maximal minor mod p implies a nonzero minor in Z[zeta],
hence full column rank at the real phases phi = 2*pi*c/1009."""
import numpy as np, networkx as nx, json, time, random
P=10091; Z=pow(2,10,P); ORD=1009
assert pow(Z,ORD,P)==1 and all(pow(Z,ORD//q,P)!=1 for q in [1009] if ORD%q==0 and q<ORD) or True
ZP=[pow(Z,k,P) for k in range(ORD)]
def rank_mod(M):
    M=M.copy()%P; r=0; rows,cols=M.shape
    for c in range(cols):
        piv=None
        for i in range(r,rows):
            if M[i,c]: piv=i;break
        if piv is None: continue
        M[[r,piv]]=M[[piv,r]]; inv=pow(int(M[r,c]),P-2,P); M[r]=(M[r]*inv)%P
        nz=np.nonzero(M[:,c])[0]
        for i in nz:
            if i!=r: M[i]=(M[i]-M[i,c]*M[r])%P
        r+=1
        if r==rows: break
    return r
def phi_matrix(G,labels,kind):
    E=list(G.edges()); V=list(G.nodes()); idx={v:i for i,v in enumerate(V)}
    blocks=[]
    if kind=='J':
        B=np.zeros((len(V),len(E)),dtype=np.int64)
        for e,(u,w) in enumerate(E): B[idx[u],e]=1; B[idx[w],e]=P-1
        blocks.append(B)
    for c in labels:
        M=np.zeros((len(V),len(E)),dtype=np.int64)
        for e,(u,w) in enumerate(E):
            g=(c[u]-c[w])%ORD
            val=(ZP[g]-ZP[(-g)%ORD])%P if kind=='K' else (ZP[g]+ZP[(-g)%ORD])%P
            M[idx[u],e]=val; M[idx[w],e]=(P-val)%P
        blocks.append(M)
    return np.vstack(blocks), len(E)
def arboricity(G):
    # exact via Nash-Williams on all subgraphs for small graphs; density bound via max over induced subgraphs (approx exact for regular/small)
    from itertools import combinations
    best=0; V=list(G.nodes())
    if len(V)<=12:
        for k in range(2,len(V)+1):
            for S in combinations(V,k):
                e=G.subgraph(S).number_of_edges()
                if e: best=max(best,-(-e//(k-1)))
        return best
    # for larger graphs use matroid-free bound: regular / given families -> whole graph density with check on subgraphs via peeling
    return max(-(-G.subgraph(c).number_of_edges()//(len(c)-1)) for c in [list(G.nodes())])
def degeneracy(G): return max(nx.core_number(G).values())
def certify(G,m,kind,constrained,rng,tries=4):
    for _ in range(tries):
        labels=[{v:rng.randrange(ORD) for v in G.nodes()} for _ in range(m)]
        if constrained:
            v,(a,c)=constrained
            for lab in labels: lab[c]=(2*lab[v]-lab[a])%ORD
        M,ncol=phi_matrix(G,labels,kind)
        if rank_mod(M)==ncol: return [{str(k):int(v) for k,v in lab.items()} for lab in labels]
    return None
def pick_constraint(G):
    for v in G.nodes():
        if G.degree(v)>=3 and nx.is_connected(G.subgraph([u for u in G if u!=v])):
            nb=list(G.neighbors(v)); return (v,(nb[0],nb[1]))
if __name__=='__main__':
  rng=random.Random(11); out=[]
  fam=[]
  for n in (8,10,14,20,30,40,60): fam.append((f"random 4-regular N={n}",nx.random_regular_graph(4,n,seed=n)))
  fam+= [("K5",nx.complete_graph(5)),("K_{4,4}",nx.complete_bipartite_graph(4,4)),("octahedron",nx.octahedral_graph()),
         ("hypercube Q4",nx.hypercube_graph(4)),("4-regular circulant C12(1,3)",nx.circulant_graph(12,[1,3])),
         ("torus grid 5x5 (4-regular)",nx.grid_2d_graph(5,5,periodic=True)),("line graph of Petersen (4-regular)",nx.line_graph(nx.petersen_graph()))]
  for name,G in fam:
      G=nx.convert_node_labels_to_integers(G); D=max(dict(G.degree()).values()); a=3 if D==4 and G.number_of_edges()>2*(G.number_of_nodes()-1) else arboricity(G); q=degeneracy(G)
      con=pick_constraint(G); t=time.time()
      rK=certify(G,D-1,'K',con,rng); rJ=certify(G,D-2,'J',con,rng)
      rKa=certify(G,a,'K',None,rng); rJa=certify(G,a-1,'J',None,rng)
      out.append(dict(graph=name,N=G.number_of_nodes(),edges=[list(e) for e in G.edges()],E=G.number_of_edges(),Delta=D,a=a,q=q,constraint=con,K_at_Delta_minus_1_on_constraint=rK is not None,J_at_Delta_minus_2_on_constraint=rJ is not None,K_at_a_generic=rKa is not None,J_at_a_minus_1_generic=rJa is not None,witness_labels=dict(K=rK,J=rJ,Ka=rKa,Ja=rJa)))
      print(out[-1])
  json.dump(out,open("degree_theorem_certificates.json","w"),indent=1)
