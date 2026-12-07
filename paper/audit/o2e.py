import numpy as np, networkx as nx
rng=np.random.default_rng(3)
def hbasis(N):
    B=[]
    for a in range(N):
        X=np.zeros((N,N),complex);X[a,a]=1;B.append(X)
        for b in range(a+1,N):
            X=np.zeros((N,N),complex);X[a,b]=X[b,a]=1/np.sqrt(2);B.append(X)
            X=np.zeros((N,N),complex);X[a,b]=1j/np.sqrt(2);X[b,a]=-1j/np.sqrt(2);B.append(X)
    return B
def analyze(H,g):
    N=len(H); E,V=np.linalg.eigh(H); Bs=hbasis(N); rows=[]
    for j in range(N):
        for t in rng.uniform(0,50,4*N*N):
            U=V@np.diag(np.exp(-1j*E*t))@V.conj().T; O=U.conj().T@np.diag(np.eye(N)[j])@U
            rows.append([np.real(np.trace(O@X)) for X in Bs])
    R=np.array(rows); U_,s,Vt=np.linalg.svd(R); r=(s>1e-8*s[0]).sum(); Nul=Vt[r:]
    Js=[[2*np.imag(H[a,b]*sum(c*X for c,X in zip(x,Bs))[b,a]) for a,b in g.edges()] for x in Nul]
    return len(Nul), (np.linalg.matrix_rank(np.array(Js),1e-7) if len(Js) else 0)
for name,g in {"C4":nx.cycle_graph(4),"C6":nx.cycle_graph(6),"K4":nx.complete_graph(4),"grid2x3":nx.convert_node_labels_to_integers(nx.grid_2d_graph(2,3))}.items():
    N=g.number_of_nodes()
    for cplx in (0,1):
        H=np.zeros((N,N),complex)
        for u,v in g.edges(): z=rng.normal()+1j*cplx*rng.normal(); H[u,v]=z;H[v,u]=np.conj(z)
        print(name,"complex" if cplx else "real","zero-diag: (dim N_H, rank of currents in N_H) =",analyze(H,g))
print("--- explicit check C6 complex zero-diag")
g=nx.cycle_graph(6); N=6; H=np.zeros((N,N),complex)
for u,v in g.edges(): z=rng.normal()+1j*rng.normal(); H[u,v]=z;H[v,u]=np.conj(z)
src=open('o2.py').read().split('def ring')[0]; exec(src)
print("spectral formula dim N_H:",36-spectral(H)," krylov:",36-krylov(H))
E,V=np.linalg.eigh(H); Bs=hbasis(N); rows=[]
for j in range(N):
    for t in rng.uniform(0,50,200):
        U=V@np.diag(np.exp(-1j*E*t))@V.conj().T; O=U.conj().T@np.diag(np.eye(N)[j])@U
        rows.append([np.real(np.trace(O@X)) for X in Bs])
_,s,Vt=np.linalg.svd(np.array(rows)); r=(s>1e-8*s[0]).sum()
best=None
for x in Vt[r:]:
    X=sum(c*Y for c,Y in zip(x,Bs)); J=[2*np.imag(H[a,b]*X[b,a]) for a,b in g.edges()]
    if np.max(np.abs(J))>1e-3: best=(X,J)
X,J=best; print("currents (a,b) 2Im(H_ab X_ba):",np.round(J,4))
mx=0
for t in rng.uniform(0,1000,2000):
    U=V@np.diag(np.exp(-1j*E*t))@V.conj().T; mx=max(mx,np.abs(np.diag(U@X@U.conj().T)).max())
print("max population change over t in [0,1000]:",mx, " spectrum:",np.round(E,4))
