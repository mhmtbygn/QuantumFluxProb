import numpy as np, networkx as nx
src=open('o2.py').read().split('def ring')[0]; exec(src)
rng=np.random.default_rng(3)
def nullspace_currents(H,g):
    N=len(H); vecs=[]
    for j in range(N):
        X=np.zeros((N,N),complex);X[j,j]=1
        for n in range(2*N*N):
            vecs.append(hv(X)); X=1j*(H@X-X@H); X/=max(np.linalg.norm(X),1e-300)
    O=np.array(vecs); U,s,Vt=np.linalg.svd(O); r=(s>1e-8*s[0]).sum(); Nul=Vt[r:]
    # map hermitian basis vec -> currents on edges
    Js=[]
    for x in Nul:
        X=(x[:N*N]+1j*x[N*N:]).reshape(N,N); X=(X+X.conj().T)/2
        Js.append([2*np.imag(H[a,b]*X[b,a]) for a,b in g.edges()])
    Js=np.array(Js) if len(Js) else np.zeros((0,1))
    return len(Nul), (np.linalg.matrix_rank(Js,1e-8) if len(Js) else 0)
for name,g in {"C6":nx.cycle_graph(6),"C4":nx.cycle_graph(4),"K4":nx.complete_graph(4),"grid2x3":nx.convert_node_labels_to_integers(nx.grid_2d_graph(2,3))}.items():
    N=g.number_of_nodes()
    for cplx in (0,1):
        H=np.zeros((N,N),complex)
        for u,v in g.edges(): z=rng.normal()+1j*cplx*rng.normal(); H[u,v]=z;H[v,u]=np.conj(z)
        print(name,"complex" if cplx else "real","zero-diag random hopping: dim N_H, rank of currents carried by N_H =",nullspace_currents(H,g))
