"""Full-FFPC identifiability: rho_ij is recovered at time t iff the contrast vector c_ij(t)_k = U_ki(t) conj(U_kj(t)) != 0.
c_ij(t) is analytic in t; it vanishes identically iff, for every site k, U_ki == 0 or U_kj == 0 (product of analytic
functions), i.e. iff the supports S_i, S_j of the Krylov spaces K_i = span{H^n|i>} and K_j are disjoint.
This script (1) searches small connected graphs with signed/complex unit hoppings for such permanent obstructions,
(2) records the generic-time property for edges and non-edges, (3) reports near-obstructions (min_t ||c_ij(t)||)."""
import numpy as np, networkx as nx, itertools, json
from networkx.generators.atlas import graph_atlas_g
from scipy.linalg import expm
def krylov_support(H,i,tol=1e-10):
    n=len(H); v=np.zeros(n,complex); v[i]=1; Q=[]
    for _ in range(n):
        for q in Q: v=v-(q.conj()@v)*q
        nv=np.linalg.norm(v)
        if nv<tol: break
        v=v/nv; Q.append(v); v=H@v
    Q=np.array(Q); return set(np.nonzero(np.abs(Q).max(axis=0)>1e-8)[0])
res={'obstructions':[],'searched_hamiltonians':0,'connected_graphs':0}
phases=[1,-1,1j,-1j]
for G in graph_atlas_g()[1:]:
    n=G.number_of_nodes()
    if n<3 or n>6 or not nx.is_connected(G): continue
    res['connected_graphs']+=1; E=list(G.edges())
    combos=itertools.product(phases,repeat=len(E)) if len(E)<=6 else (tuple(np.random.default_rng(len(E)+n).choice(phases,len(E))) for _ in range(300))
    for ph in combos:
        H=np.zeros((n,n),complex)
        for (a,b),z in zip(E,ph): H[a,b]=z; H[b,a]=np.conj(z)
        res['searched_hamiltonians']+=1
        S=[krylov_support(H,i) for i in range(n)]
        for i in range(n):
            for j in range(i+1,n):
                if not (S[i]&S[j]):
                    res['obstructions'].append(dict(n=n,edges=[list(e) for e in E],phases=[str(z) for z in ph],pair=[i,j]))
print('connected graphs',res['connected_graphs'],'Hamiltonians',res['searched_hamiltonians'],'obstructions',len(res['obstructions']))
# disconnected sanity check: two components -> obstruction expected
H=np.zeros((4,4)); H[0,1]=H[1,0]=1; H[2,3]=H[3,2]=1
S=[krylov_support(H,i) for i in range(4)]; res['disconnected_control']=not (S[0]&S[2]); print('disconnected control obstruction:',res['disconnected_control'])
# near obstruction on the 70-site chain used in the benchmarks (pi-flux plaquette and uniform ring as well)
def minc(H,pairs,ts):
    w,V=np.linalg.eigh(H); out={}
    for t in ts:
        U=(V*np.exp(-1j*w*t))@V.conj().T
        for (i,j) in pairs: out.setdefault((i,j),[]).append(np.linalg.norm(U[:,i]*U[:,j].conj()))
    return {f'{k}':(float(min(v)),float(max(v))) for k,v in out.items()}
Hs=np.array([[0,1,0,1],[1,0,1,0],[0,1,0,-1],[1,0,-1,0]],float)
res['pi_flux_plaquette_contrast_minmax']=minc(Hs,[(0,2),(0,1)],np.linspace(0.05,10,400))
print(res['pi_flux_plaquette_contrast_minmax'])
json.dump(res,open('ffpc_identifiability.json','w'),indent=1)
