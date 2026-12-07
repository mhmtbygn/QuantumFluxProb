"""Geometric light cone under time-dependent diagonal control: |U_ik(t)| <= f_d(||T|| t)."""
import numpy as np, json
from math import factorial
from scipy.linalg import expm
rng=np.random.default_rng(3)
def f(r,x): return sum(x**n/factorial(n) for n in range(r,r+80))
res=[]
for trial in range(4):
    N=9; T=np.zeros((N,N),complex)
    edges=[(i,i+1) for i in range(N-1)]+[(0,3),(4,8)]
    for i,j in edges: h=rng.normal()+1j*rng.normal(); T[i,j]=h; T[j,i]=np.conj(h)
    import networkx as nx; G=nx.Graph(edges); d=dict(nx.all_pairs_shortest_path_length(G))
    nT=np.linalg.norm(T,2); U=np.eye(N,dtype=complex); t=0; dt=0.02; worst=0
    for step in range(100):
        D=np.diag(rng.normal(scale=5,size=N))   # strong, piecewise-constant diagonal control
        U=expm(-1j*dt*(T+D))@U; t+=dt
        for i in range(N):
            for k in range(N):
                b=f(d[i][k],nT*t); worst=max(worst,abs(U[i,k])/b if b>0 else 0)
    res.append(dict(trial=trial,t=t,max_ratio=worst)); print(trial,"max |U_ik|/f_d(||T||t) =",round(worst,4))
json.dump(res,open("distance_td_results.json","w"),indent=1)
# persistent current revealed by a diagonal kick
N=6;v=lambda k: np.exp(2j*np.pi*k*np.arange(N)/N)/np.sqrt(N)
X=np.outer(v(1),v(1).conj())-np.outer(v(-1),v(-1).conj())
H=np.zeros((N,N));
for i in range(N): H[i,(i+1)%N]=H[(i+1)%N,i]=1
K=np.diag(np.exp(-1j*np.array([0,0.9,0,0,0,0]))); Xk=K@X@K.conj().T
E,V=np.linalg.eigh(H); mx=0
for t in np.linspace(0,5,60):
    U=V@np.diag(np.exp(-1j*E*t))@V.conj().T; mx=max(mx,np.abs(np.diag(U@Xk@U.conj().T)).max())
print("after one-site kick: max population signal",round(mx,4))
