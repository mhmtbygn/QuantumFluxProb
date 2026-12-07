import numpy as np, networkx as nx, json, itertools
import physical_benchmarks as pb
# clique lower bound for distance-3 colouring of the square grid
g=nx.grid_2d_graph(7,7); P=nx.power(g,3); cl=max(len(c) for c in nx.find_cliques(P)); print('max clique of grid^3:',cl)
# GF(9) = F3[i]/(i^2+1); elements (a,b) -> a+b i
els=[(a,b) for a in range(3) for b in range(3)]
def mul(x,y): a,b=x;c,d=y; return ((a*c-b*d)%3,(a*d+b*c)%3)
def add(x,y): return ((x[0]+y[0])%3,(x[1]+y[1])%3)
def tr(x): return (2*x[0])%3
# check additive characters: orthogonality of (alpha,beta) code separates ordered pairs
lab=lambda c: els[c]
def masks_gf9(c):
    M=[]
    for al in els:
        for be in els:
            M.append([np.exp(2j*np.pi*tr(add(mul(al,lab(cv)),mul(be,mul(lab(cv),lab(cv)))))/3) for cv in c])
    return np.array(M)
# pair-frequency uniqueness over all ordered label pairs
freq={}
for u in range(9):
    for w in range(9):
        if u!=w:
            f=(add(lab(u),mul((2,0),lab(w))) , add(mul(lab(u),lab(u)),mul((2,0),mul(lab(w),lab(w)))))
            assert f not in freq; freq[f]=(u,w)
print('GF(9) ordered-pair frequencies distinct:',len(freq))
rng=np.random.default_rng(9); g=nx.grid_2d_graph(8,8); coords=list(g.nodes()); G=nx.convert_node_labels_to_integers(g,ordering='default'); n=64
H,H0=pb.ham(G,n); x=np.array([c[0] for c in coords],float); fams=pb.families(G,n,H0,x,rng)
E,pairs,nuis=pb.model(G,n,3); c=pb.colouring(G,3,'grid',coords); m=masks_gf9(c); t=pb.b.fixed_time(H,E); us=pb.b.evolution(H,t)[None]*m[:,None,:]
W,rank,smin,cond=pb.fit(us,pairs,E); out={'max_clique_grid_cube':cl,'settings':len(m),'rank':rank,'columns':2*len(pairs)+n,'sigma_min':smin,'cond':cond,'families':{}}
print('GF(9) design: settings',len(m),'rank',rank,'/',2*len(pairs)+n,'cond',round(cond,1))
for f,sts in fams.items():
    r,nW=pb.evaluate(us,pairs,nuis,E,sts,W); out['families'][f]=r[1]; out['W_AN']=nW
    print('  %-48s rel %.2f%% abs %.4f leak %.2f%%'%(f,r[1]['rel_rmse_pct'],r[1]['abs_rmse_per_edge'],r[1]['leak_rel_pct']))
json.dump(out,open('gf9_grid.json','w'),indent=1,default=float)
