"""Exact certificate stress tests and edge-contraction reduction. No universal proof is claimed."""
import numpy as np,networkx as nx,json
from pathlib import Path
from quantumfluxprob import incidence,edges_of,degeneracy
from scaling.subcubic_certificates import rank,P,L,z
rng=np.random.default_rng(9122026)

def arbor(G):
    # Exact Nash-Williams feasibility via maximum-weight closure: edge nodes weight +1,
    # vertex nodes weight -a. Force one vertex into the subset; exclude empty set.
    n=len(G);E=edges_of(G)
    for a in range(1,degeneracy(G)+1):
        ok=True
        for root in G:
            F=nx.DiGraph();s='s';t='t';big=len(E)+a*n+1
            for i,j in E:
                e=('e',i,j);F.add_edge(s,e,capacity=1);F.add_edge(e,i,capacity=big);F.add_edge(e,j,capacity=big)
            for v in G:F.add_edge(v,t,capacity=a)
            F.add_edge(s,root,capacity=big)
            value=nx.minimum_cut_value(F,s,t)
            if len(E)-value > -a:ok=False;break
        if ok:return a
    return 0

def witness(G,a):
    E=edges_of(G);n=len(G);i,j=np.array(E).T;B=incidence(n,E);out={}
    for kind in ('K','J','C'):
        m=a-int(kind!='K')
        for trial in range(12):
            d=rng.integers(0,L,(m,n));diff=d[:,i]-d[:,j];w=[]
            for row in diff:
                if kind=='C':w.append(row**2%P)
                else:w.append(np.array([(pow(z,int(g)%L,P)+(-1 if kind=='K' else 1)*pow(z,-int(g)%L,P))%P for g in row]))
            A=np.vstack(([B] if kind!='K' else [])+[B*row for row in w]);r=rank(A)
            if r==len(E):break
        out[kind]={'rank':int(r),'profiles':d.tolist(),'trials':trial+1}
    return out

def reduction(G,a):
    G=G.copy();steps=[]
    while len(G)>1:
        v=next((v for v,d in G.degree() if d<=a),None)
        if v is not None:steps.append(['delete',v]);G.remove_node(v);continue
        # Contraction is allowed only when no shared neighbour and contracted graph retains bound.
        found=False
        for i,j in list(G.edges()):
            if set(G[i])&set(G[j]):continue
            H=nx.contracted_nodes(G,i,j,self_loops=False)
            if arbor(H)<=a:steps.append(['contract',i,j]);G=H;found=True;break
        if not found:break
    return {'remaining_vertices':len(G),'steps':steps}

if __name__=='__main__':
    records=[];graphs=[]
    for n in (16,24,32,48):
        for d in (4,5,6,7):
            for _ in range(3):
                G=nx.random_regular_graph(d,n,seed=int(rng.integers(2**31)));graphs.append((f'regular-{d}',G))
    for n in (8,12,16,24):
        graphs.append(('complete-bipartite',nx.complete_bipartite_graph(n,n)))
    for name,G in graphs:
        a=arbor(G);rec={'family':name,'n':len(G),'edges':edges_of(G),'a':a,'q':degeneracy(G),'witnesses':witness(G,a)};records.append(rec)
        print(name,len(G),a,[v['rank'] for v in rec['witnesses'].values()],flush=True)
    # Find previously unresolved core examples whose contraction reduction succeeds.
    examples=[]
    for G in nx.graph_atlas_g():
        if len(G)<5 or not nx.is_connected(G):continue
        a=arbor(G)
        if degeneracy(G)<=a or max(dict(G.degree()).values())<=3:continue
        # skip previously settled complete-graph upper bound
        if a >= (len(G)+1)//2:continue
        r=reduction(G,a)
        if r['remaining_vertices']==1 and any(s[0]=='contract' for s in r['steps']):examples.append({'edges':edges_of(G),'n':len(G),'a':a,'q':degeneracy(G),**r})
    from quantumfluxprob import arboricity
    atlas=[G for G in nx.graph_atlas_g() if len(G)>1 and nx.is_connected(G)]
    assert all(arbor(G)==arboricity(G) for G in atlas)
    out={'prime':P,'root_order':L,'root':z,'graphs':records,'reduction_examples':examples,'arboricity_crosscheck_atlas':len(atlas)}
    Path('results/final_audit.json').write_text(json.dumps(out,indent=2));print('SUMMARY',len(records),sum(v['rank']==len(x['edges']) for x in records for v in x['witnesses'].values()),len(examples))
