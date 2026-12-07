import numpy as np, networkx as nx
from scipy.linalg import expm
from math import factorial
rng=np.random.default_rng(2)
def f(r,x): 
    s=0.0;term=x**r/factorial(r);n=r
    while term>1e-300 and n<r+200: s+=term; n+=1; term*=x/n
    return s
worst=0
for g in [nx.path_graph(8),nx.cycle_graph(9),nx.grid_2d_graph(3,4),nx.petersen_graph()]:
    g=nx.convert_node_labels_to_integers(g); N=g.number_of_nodes(); dist=dict(nx.all_pairs_shortest_path_length(g))
    T=np.zeros((N,N),complex)
    for u,v in g.edges(): z=rng.normal()+1j*rng.normal(); T[u,v]=z;T[v,u]=np.conj(z)
    nT=np.linalg.norm(T,2)
    for trial in range(20):
        dt=0.01; U=np.eye(N,dtype=complex); t=0
        D=np.diag(rng.normal(scale=20,size=N))
        for step in range(150):
            if step%7==0: D=np.diag(rng.normal(scale=20,size=N))
            if rng.random()<0.05: U=np.diag(np.exp(1j*rng.uniform(0,2*np.pi,N)))@U  # impulsive kick
            U=expm(-1j*(T+D)*dt)@U; t+=dt
            for i in range(N):
                for k in range(N):
                    d=dist[i][k]
                    if d>0: worst=max(worst,abs(U[i,k])/f(d,nT*t))
print("max |U_ik|/f_d(||T||t) =",worst)
