"""Search and independently verify exact full-rank witnesses for an input graph.
A successful witness proves generic injectivity at the arboricity threshold on
that graph only. Exhausting the search is inconclusive, never a counterexample.
Usage: python arboricity_certificate.py search graph.json --output cert.json
       python arboricity_certificate.py verify cert.json
Input JSON: {"n": 4, "edges": [[0,1],[0,2],...]}; isolated vertices permitted.
"""
import argparse,json
from pathlib import Path
import numpy as np
import networkx as nx
from sympy import isprime
from quantumfluxprob import edges_of,incidence
from final_audit import arbor
from scaling.subcubic_certificates import rank,P,L,z
assert isprime(P) and isprime(L) and z!=1 and pow(z,L,P)==1

def graph(data):
    n=data['n']; E=data['edges']; assert isinstance(n,int) and n>=2
    assert all(len(e)==2 and all(isinstance(i,int) and 0<=i<n for i in e) and e[0]!=e[1] for e in E)
    G=nx.Graph();G.add_nodes_from(range(n));G.add_edges_from(E)
    assert len(E)==G.number_of_edges() and len(E)>0
    return G

def matrix(G,kind,labels):
    E=edges_of(G); B=incidence(len(G),E);i,j=np.array(E).T;rows=[B] if kind!='K' else []
    for d in labels:
        assert len(d)==len(G) and all(isinstance(x,int) and 0<=x<L for x in d)
        g=np.array(d,dtype=np.int64)[i]-np.array(d,dtype=np.int64)[j]
        w=g*g%P if kind=='C' else np.array([(pow(z,int(x)%L,P)+(-1 if kind=='K' else 1)*pow(z,-int(x)%L,P))%P for x in g])
        rows.append(B*w)
    return np.vstack(rows)

def verify(data):
    G=graph(data);a=arbor(G);assert data['arboricity']==a and data['prime']==P and data['root_order']==L and data['root']==z
    out={};
    for kind in ('K','J','C'):
        c=data['witnesses'][kind];assert len(c['labels'])==a-int(kind!='K')
        r=rank(matrix(G,kind,c['labels']));assert r==c['rank'];out[kind]={'rank':r,'full_rank':r==G.number_of_edges()}
    return out

def search(G,trials=64,seed=9122026):
    rng=np.random.default_rng(seed);a=arbor(G);E=edges_of(G);d={'n':len(G),'edges':E,'arboricity':a,'prime':P,'root_order':L,'root':z,'seed':seed,'witnesses':{}}
    for kind in ('K','J','C'):
        best=-1;m=a-int(kind!='K')
        for t in range(trials):
            labels=rng.integers(0,L,(m,len(G))).tolist();r=rank(matrix(G,kind,labels))
            if r>best:best=r;d['witnesses'][kind]={'labels':labels,'rank':int(r),'trials':t+1}
            if r==len(E):break
    d['verification']=verify(d);return d

def suite():
    rng=np.random.default_rng(5012026);Gs=[]
    for n in (24,40,64,100):
        for degree in (4,6,8):
            G=nx.random_regular_graph(degree,n,seed=int(rng.integers(2**31)));Gs.append((f'regular-{degree}',G))
        Gs.append(('barabasi-albert',nx.barabasi_albert_graph(n,3,seed=int(rng.integers(2**31)))))
        Gs.append(('watts-strogatz',nx.watts_strogatz_graph(n,6,.2,seed=int(rng.integers(2**31)))))
    Gs.extend([('complete-bipartite',nx.complete_bipartite_graph(8,16)),('complete-bipartite',nx.complete_bipartite_graph(16,24)),('grid',nx.convert_node_labels_to_integers(nx.grid_2d_graph(8,8))),('joined-cliques',nx.barbell_graph(10,8))])
    out=[]
    for name,G in Gs:
        d=search(G,seed=int(rng.integers(2**31)));d['family']=name;out.append(d);print(name,len(G),len(G.edges()),d['arboricity'],[x['rank'] for x in d['verification'].values()],flush=True)
    Path('results/graph_certificates_new.json').write_text(json.dumps({'scope':'finite graph witnesses only','records':out,'successful':sum(x['full_rank'] for d in out for x in d['verification'].values()),'total':3*len(out)},indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();s=p.add_subparsers(dest='cmd');a=s.add_parser('search');a.add_argument('graph');a.add_argument('--output',default='certificate.json');a.add_argument('--trials',type=int,default=64);a.add_argument('--seed',type=int,default=9122026);b=s.add_parser('verify');b.add_argument('certificate');s.add_parser('suite');args=p.parse_args()
    if args.cmd=='search':
        if args.trials<1:raise ValueError('trials must be positive')
        d=search(graph(json.loads(Path(args.graph).read_text())),args.trials,args.seed);Path(args.output).write_text(json.dumps(d,indent=2));print(json.dumps(d['verification'],indent=2))
    elif args.cmd=='verify':print(json.dumps(verify(json.loads(Path(args.certificate).read_text())),indent=2))
    else:suite()
