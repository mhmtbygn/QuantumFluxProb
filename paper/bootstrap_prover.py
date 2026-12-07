"""Edge-bootstrap prover for m^K(G) <= m and m^J(G) <= m (rigorous, exact rational arithmetic).
Theory (Supplementary Proposition A.11): restrict all profiles to a linear subspace L of phase space given by
midpoint constraints phi_c = 2 phi_v - phi_a. At every vertex u group the incident edges by the restricted form
l_e = phi_u - phi_w up to sign. For K (sines), zero forms give zero vectors; nonzero, pairwise non-(anti)equal forms
give linearly independent characters, so for generic profiles on L any m group vectors at u are independent.
For J (cosines + baseline), every group (including a zero form) gives a vector in R^(m+1) and any m+1 of them are
independent. Deduction rule: at u, if the number of groups whose sum S_g = sum sigma_e K_e is not yet forced to vanish
is <= m (K) or <= m+1 (J), all those S_g vanish. If the deduced linear equations force K = 0, the map is injective at a
generic point of L^m, hence generically injective. All steps are exact (Fractions)."""
from fractions import Fraction as Fr
import itertools, networkx as nx
def nullspace_basis(rows, n):
    # rows: list of dict var->coef; return basis of solutions (list of vectors length n) exactly
    A=[[Fr(r.get(j,0)) for j in range(n)] for r in rows]; piv=[]; r=0
    for c in range(n):
        p=next((i for i in range(r,len(A)) if A[i][c]!=0),None)
        if p is None: continue
        A[r],A[p]=A[p],A[r]; pv=A[r][c]; A[r]=[x/pv for x in A[r]]
        for i in range(len(A)):
            if i!=r and A[i][c]!=0:
                f=A[i][c]; A[i]=[a-f*b for a,b in zip(A[i],A[r])]
        piv.append(c); r+=1
    free=[c for c in range(n) if c not in piv]; basis=[]
    for f in free:
        v=[Fr(0)]*n; v[f]=Fr(1)
        for i,c in enumerate(piv): v[c]=-A[i][f]
        basis.append(v)
    return basis
class Elim:
    """incremental exact row-reduction to test whether a linear functional is implied."""
    def __init__(s,n): s.n=n; s.rows={}  # pivot -> row
    def reduce(s,v):
        v=list(v)
        for p,row in s.rows.items():
            if v[p]!=0:
                f=v[p]; v=[a-f*b for a,b in zip(v,row)]
        return v
    def implied(s,v): return all(x==0 for x in s.reduce(v))
    def add(s,v):
        v=s.reduce(v); p=next((i for i,x in enumerate(v) if x!=0),None)
        if p is None: return False
        pv=v[p]; v=[x/pv for x in v]
        for q in list(s.rows):
            if s.rows[q][p]!=0:
                f=s.rows[q][p]; s.rows[q]=[a-f*b for a,b in zip(s.rows[q],v)]
        s.rows[p]=v; return True
def prove(G, m, kind='K', constraints=()):
    V=list(G.nodes()); idx={v:i for i,v in enumerate(V)}; n=len(V)
    E=[tuple(e) for e in G.edges()]; eidx={frozenset(e):k for k,e in enumerate(E)}
    rows=[{idx[c]:1, idx[v]:-2, idx[a]:1} for (v,a,c) in constraints]
    B=nullspace_basis(rows,n)  # columns of L
    def form(u,w):  # (phi_u - phi_w) restricted to L, as coefficient tuple
        return tuple(B_k[idx[u]]-B_k[idx[w]] for B_k in B)
    groups={}
    for u in V:
        g={}
        for w in G.neighbors(u):
            f=form(u,w); neg=tuple(-x for x in f)
            key=f if f>=neg else neg; sgn=1 if f==key else -1
            if kind=='J': sgn=1  # cos even; incidence sign handled below
            g.setdefault(key,[]).append((eidx[frozenset((u,w))],sgn,w))
        groups[u]=g
    El=Elim(len(E)); nE=len(E)
    def vec(members,u):
        v=[Fr(0)]*nE
        for e,sgn,w in members:
            if kind=='K': v[e]+=sgn
            else:
                a,b=E[e]; v[e]+= (1 if u==a else -1)  # incidence sign
        return v
    changed=True
    while changed:
        changed=False
        for u in V:
            live=[]
            for key,mem in groups[u].items():
                if kind=='K' and all(x==0 for x in key): continue
                vv=vec(mem,u)
                if not El.implied(vv): live.append(vv)
            cap=m if kind=='K' else m+1
            if live and len(live)<=cap:
                for vv in live:
                    if El.add(vv): changed=True
        if len(El.rows)==nE: return True
    return len(El.rows)==nE
def find_proof(G,m,kind='K',max_single=True,greedy_multi=0):
    if prove(G,m,kind,()): return ('no constraint',())
    for v in G.nodes():
        nb=list(G.neighbors(v))
        for a,c in itertools.permutations(nb,2):
            if prove(G,m,kind,((v,a,c),)): return ('one midpoint constraint',((v,a,c),))
    return (None,())
if __name__=='__main__':
    import json,random
    # sanity: theorem cases and negative controls
    for name,G,m in [('K4',nx.complete_graph(4),2),('K5',nx.complete_graph(5),3),('K5 below a',nx.complete_graph(5),2),('Petersen',nx.petersen_graph(),2),('octahedron',nx.octahedral_graph(),3)]:
        print(name,m,find_proof(G,m,'K')[0],find_proof(G,m-1 if m>1 else m,'J')[0])
