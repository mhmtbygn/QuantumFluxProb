import networkx as nx, itertools, numpy as np
def colorable(G,k):
    nodes=sorted(G.nodes(),key=lambda v:-G.degree(v)); col={}
    def bt(i):
        if i==len(nodes): return True
        v=nodes[i]; used={col[u] for u in G[v] if u in col}
        for c in range(min(k,max(col.values(),default=-1)+2)):
            if c not in used:
                col[v]=c
                if bt(i+1): return True
                del col[v]
        return False
    return bt(0)
def chi(G):
    k=1
    while not colorable(G,k): k+=1
    return k
res={n:chi(nx.power(nx.cycle_graph(n),3)) for n in range(4,31)}
print("chi(C_n^3):",res)
print("claim (4 if 4|n else 5, n>=12) holds:",all(res[n]==(4 if n%4==0 else 5) for n in range(12,31)))
print("paths L=2,3:",[chi(nx.power(nx.path_graph(n),2)) for n in range(3,9)],[chi(nx.power(nx.path_graph(n),3)) for n in range(4,10)])
# lattice
ok=all((dx+3*dy)%8!=0 for dx in range(-3,4) for dy in range(-3,4) if 0<abs(dx)+abs(dy)<=3)
cl=[(0,0),(1,0),(2,0),(0,1),(1,1),(2,1),(1,-1),(1,2)]
print("lattice colouring valid:",ok," 8-clique:",all(abs(a[0]-b[0])+abs(a[1]-b[1])<=3 for a,b in itertools.combinations(cl,2)))
G=nx.power(nx.grid_2d_graph(7,7),3); print("max clique G^3 7x7:",max(len(c) for c in nx.find_cliques(G)))
# F_q frequency injectivity (prime q=5,7 and F_9)
for p in (3,5,7):
    fr={((a-b)%p,(a*a-b*b)%p) for a in range(p) for b in range(p) if a!=b}
    print("F_%d: %d ordered pairs -> %d distinct freqs"%(p,p*(p-1),len(fr)))
# F_9 = F_3[i], i^2=-1
els=[(x,y) for x in range(3) for y in range(3)]
mul=lambda u,v:((u[0]*v[0]-u[1]*v[1])%3,(u[0]*v[1]+u[1]*v[0])%3); sub=lambda u,v:((u[0]-v[0])%3,(u[1]-v[1])%3)
fr={(sub(a,b),sub(mul(a,a),mul(b,b))) for a in els for b in els if a!=b}; print("F_9:",len(fr),"of",72)
# char 2 failure F_4? use F_2[w]/(w^2+w+1)
E4=[(x,y) for x in range(2) for y in range(2)]
m4=lambda u,v:((u[0]*v[0]+u[1]*v[1])%2,(u[0]*v[1]+u[1]*v[0]+u[1]*v[1])%2); s4=lambda u,v:((u[0]+v[0])%2,(u[1]+v[1])%2)
fr={(s4(a,b),s4(m4(a,a),m4(b,b))) for a in E4 for b in E4 if a!=b}; print("F_4 (char 2):",len(fr),"of",12)
