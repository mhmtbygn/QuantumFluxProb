import numpy as np
rng=np.random.default_rng(1)
def hv(X): return np.concatenate([X.real.ravel(),X.imag.ravel()])
def krylov(H):
    N=len(H); vecs=[]
    for j in range(N):
        X=np.zeros((N,N),complex);X[j,j]=1
        for n in range(2*N*N+2):
            vecs.append(hv(X)); X=1j*(H@X-X@H)
            nrm=np.linalg.norm(X)
            if nrm>0: X=X/nrm
    M=np.array(vecs); s=np.linalg.svd(M,compute_uv=False)
    return int((s>1e-8*s[0]).sum())
def spectral(H,tol=1e-7):
    N=len(H); E,V=np.linalg.eigh(H)
    pairs=[(a,b,E[a]-E[b]) for a in range(N) for b in range(N)]
    # cluster gaps
    om=sorted(set(np.round([p[2] for p in pairs],6)))
    tot=0; lb=0
    for w in om:
        if w< -1e-6: continue
        P=[(a,b) for a,b,g in pairs if abs(g-w)<1e-5]
        M=np.array([[V[j,a].conj()*V[j,b] for (a,b) in P] for j in range(N)])  # <a|j><j|b>
        s=np.linalg.svd(M,compute_uv=False); r=int((s>tol).sum())
        tot+= r if abs(w)<1e-6 else 2*r
    return tot
def ring(N,flux=0.0):
    H=np.zeros((N,N),complex)
    for i in range(N): H[i,(i+1)%N]=np.exp(1j*flux/N); H[(i+1)%N,i]=np.exp(-1j*flux/N)
    return H
def path(N):
    H=np.zeros((N,N));
    for i in range(N-1): H[i,i+1]=H[i+1,i]=1
    return H
cases={"C4":ring(4),"C5":ring(5),"C6":ring(6),"C6flux0.7":ring(6,0.7),"P4":path(4),"P6":path(6),
 "piflux":np.array([[0,1,0,1],[1,0,1,0],[0,1,0,-1],[1,0,-1,0]],float),
 "O1":np.array([[0,1,1],[1,1,1],[1,1,3]],float)}
A=rng.normal(size=(6,6))*(np.abs(ring(6))>0); A=(A+A.T)/2+np.diag(rng.normal(size=6)); cases["randC6"]=A
# star graph (has zero eigenvector overlaps) and a degenerate-gap but nondegenerate spectrum example
S=np.zeros((5,5)); S[0,1:]=S[1:,0]=1; cases["star K1,4"]=S
for k,H in cases.items():
    N=len(H); kd=krylov(H); sd=spectral(H); print(f"{k:10s} N^2={N*N} krylov={kd} spectral={sd} dimN_H={N*N-kd}")
