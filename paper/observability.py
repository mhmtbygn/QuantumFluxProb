"""All-time population observability: Krylov definition vs spectral (gap) formula."""
import numpy as np, itertools, json
rng=np.random.default_rng(7)
def herm_basis_vec(X): return np.concatenate([X.real.ravel(),X.imag.ravel()])
def krylov_dim(H,nmax=None):
    N=len(H); nmax=nmax or 2*N*N
    vecs=[]
    for j in range(N):
        X=np.zeros((N,N),complex);X[j,j]=1
        for n in range(nmax):
            vecs.append(herm_basis_vec((1j)**n*X)); X=H@X-X@H
            nrm=np.linalg.norm(X); 
            if nrm>0: X=X/nrm
    M=np.array(vecs); s=np.linalg.svd(M,compute_uv=False)
    return int((s>1e-8*s[0]).sum())
def spectral_dim(H,tol=1e-9):
    E,V=np.linalg.eigh(H); N=len(H)
    pairs=[(a,b) for a in range(N) for b in range(N)]
    gaps={}
    for a,b in pairs:
        w=E[a]-E[b]; key=None
        for k in gaps:
            if abs(k-w)<tol: key=k;break
        gaps.setdefault(w if key is None else key,[]).append((a,b))
    dim=0; detail={}
    for w,pl in gaps.items():
        if w< -tol: continue
        M=np.array([[np.conj(V[j,a])*V[j,b] for (a,b) in pl] for j in range(N)])
        s=np.linalg.svd(M,compute_uv=False); r=int((s>1e-8).sum()) if s.size else 0
        dim+= r if abs(w)<tol else 2*r
        detail[round(float(w),6)]=(len(pl),r)
    return dim,detail
def report(name,H):
    N=len(H); k=krylov_dim(H); s,_=spectral_dim(H)
    E=np.linalg.eigvalsh(H); deg=sum(c**2 for c in np.unique(np.round(E,8),return_counts=True)[1])
    print(f"{name:28s} N={N} dim O_H krylov={k} spectral={s} invisible dim N^2-dimO={N*N-k}  lower bound sum d_E^2-N={deg-N}")
    return dict(name=name,N=N,dimO=k,dimO_spectral=s,invisible=N*N-k,lower_bound=int(deg-N))
res=[]
H=np.array([[0,1,1],[1,1,1],[1,1,3]],float); res.append(report("counterexample K3",H))
def ring(N,flux=0.0,J=1.0):
    H=np.zeros((N,N),complex)
    for i in range(N): H[i,(i+1)%N]=J*np.exp(1j*flux/N); H[(i+1)%N,i]=np.conj(H[i,(i+1)%N])
    return H
def path(N):
    H=np.zeros((N,N));
    for i in range(N-1): H[i,i+1]=H[i+1,i]=1
    return H
for N in (4,5,6): res.append(report(f"uniform ring C{N}",ring(N)))
res.append(report("ring C6 flux 0.7",ring(6,0.7)))
for N in (4,6): res.append(report(f"uniform path P{N}",path(N)))
G=ring(6); G=G*(1+0.3*rng.random((6,6))); G=(G+G.conj().T)/2; G+=np.diag(rng.normal(size=6)); res.append(report("random-weight ring C6",G))
# flux-pi plaquette (caging)
Hs=np.array([[0,1,0,1],[1,0,1,0],[0,1,0,1],[1,0,-1,0]],float); Hs=np.array([[0,1,0,1],[1,0,1,0],[0,1,0,-1],[1,0,-1,0]],float)
res.append(report("square flux pi",Hs))
json.dump(res,open("observability_results.json","w"),indent=1)
# persistent-current example: uniform ring, X=|k><k|-|-k><-k|
N=6; k=1; v=lambda k: np.exp(2j*np.pi*k*np.arange(N)/N)/np.sqrt(N)
X=np.outer(v(k),v(k).conj())-np.outer(v(-k),v(-k).conj())
H=ring(N); E,V=np.linalg.eigh(H)
mx=0
for t in np.linspace(0,7,50):
    U=V@np.diag(np.exp(-1j*E*t))@V.conj().T; mx=max(mx,np.abs(np.diag(U@X@U.conj().T)).max())
cur=[2*np.imag(H[i,(i+1)%N]*X[(i+1)%N,i]) for i in range(N)]
print("persistent current X: max |population change| over t:",mx," bond currents:",np.round(cur,4))
