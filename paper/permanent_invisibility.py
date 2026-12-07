"""Permanent quantum invisibility (permanent full-FFPC obstructions): exact verification of the six-site example, block characterization checks,
minimality, an infinite family, gauge invariance, stability, and removal by diagonal control (exact where stated)."""
import sympy as sp, numpy as np, networkx as nx, itertools, json
from fractions import Fraction as Fr
from scipy.linalg import expm
out={}
# ---------------- exact Krylov support (Gaussian rationals as pairs of Fractions)
def krylov_support_exact(H,i):
    n=len(H); basis=[]; piv=[]
    v=[(Fr(0),Fr(0))]*n; v[i]=(Fr(1),Fr(0))
    def mul(a,b): return (a[0]*b[0]-a[1]*b[1], a[0]*b[1]+a[1]*b[0])
    def sub(a,b): return (a[0]-b[0],a[1]-b[1])
    def div(a,b):
        d=b[0]*b[0]+b[1]*b[1]; return ((a[0]*b[0]+a[1]*b[1])/d,(a[1]*b[0]-a[0]*b[1])/d)
    def matvec(x): return [ (sum((mul(H[r][c],x[c]) for c in range(n)),(Fr(0),Fr(0))) if False else
                            (sum(mul(H[r][c],x[c])[0] for c in range(n)),sum(mul(H[r][c],x[c])[1] for c in range(n)))) for r in range(n)]
    vecs=[]
    for step in range(n+1):
        w=list(v)
        for b,p in zip(basis,piv):
            if w[p]!=(0,0): f=w[p]; w=[sub(x,mul(f,y)) for x,y in zip(w,b)]
        nz=[k for k in range(n) if w[k]!=(0,0)]
        if not nz: break
        p=nz[0]; f=w[p]; w=[div(x,f) for x in w]
        for idx,b in enumerate(basis):
            if b[p]!=(0,0): g=b[p]; basis[idx]=[sub(x,mul(g,y)) for x,y in zip(b,w)]
        basis.append(w); piv.append(p); vecs.append(v); v=matvec(v)
    supp=sorted({k for b in basis for k in range(n) if b[k]!=(0,0)})
    return supp,len(basis)
def to_gauss(M): return [[(Fr(int(round(complex(x).real))),Fr(int(round(complex(x).imag)))) for x in row] for row in M]
def walk_support(H,i):
    """S_i = union over n < N of supp(H^n e_i): exact walk sums (Gaussian rationals). Equals supp(K_i)
    because {H^n e_i : n < N} spans the Krylov space K_i."""
    n=len(H); v=[(Fr(0),Fr(0))]*n; v[i]=(Fr(1),Fr(0)); S={i}
    for _ in range(n-1):
        v=[(sum(H[r][c][0]*v[c][0]-H[r][c][1]*v[c][1] for c in range(n) if H[r][c]!=(0,0)),
            sum(H[r][c][0]*v[c][1]+H[r][c][1]*v[c][0] for c in range(n) if H[r][c]!=(0,0))) for r in range(n)]
        S|={r for r in range(n) if v[r]!=(0,0)}
    return S
def obstructed_pairs(H):
    n=len(H); S=[walk_support(H,i) for i in range(n)]
    P=[(i,j) for i in range(n) for j in range(i+1,n) if not (S[i]&S[j])]
    if n<=5 or P:   # cross-check with an independent exact algorithm (incremental Krylov elimination)
        assert S==[set(krylov_support_exact(H,i)[0]) for i in range(n)]; CROSS[0]+=1
    return P,S
CROSS=[0]
# ---------------- 1. six-site example
H6=sp.Matrix([[0,1,1,0,0,0],[1,0,0,0,1,-1],[1,0,0,0,-1,1],[0,0,0,0,1,1],[0,1,-1,1,0,0],[0,-1,1,1,0,0]])
G6=nx.Graph([(i,j) for i in range(6) for j in range(i+1,6) if H6[i,j]!=0])
e=lambda k: sp.Matrix([1 if r==k else 0 for r in range(6)])
rec=dict(hermitian=H6==H6.T, connected=nx.is_connected(G6), edges=sorted(G6.edges()), n_edges=G6.number_of_edges())
rec['He0']=list(H6*e(0)); rec['H(e1+e2)']=list(H6*(e(1)+e(2))); rec['He3']=list(H6*e(3)); rec['H(e4+e5)']=list(H6*(e(4)+e(5)))
pairs,S=obstructed_pairs(to_gauss(H6.tolist())); rec['supports']={i:sorted(S[i]) for i in range(6)}; rec['obstructed_pairs']=pairs
# exact propagator entries by eigen-decomposition (sympy): U_k0 U_k3^* == 0 for all k and t
t=sp.symbols('t',real=True); U=sp.simplify((-sp.I*t*H6).exp())
rec['c03_identically_zero']=all(sp.simplify(U[k,0]*sp.conjugate(U[k,3]))==0 for k in range(6))
rec['U03_identically_zero']=sp.simplify(U[0,3])==0
# plaquette fluxes: product of hoppings around each 4-cycle
cyc=[c for c in nx.cycle_basis(G6)]
rec['cycle_sign_products']={str(c):int(np.prod([H6[c[k],c[(k+1)%len(c)]] for k in range(len(c))])) for c in cyc}
# geodesic interference
d=nx.shortest_path_length(G6,0,3); geos=list(nx.all_shortest_paths(G6,0,3))
rec['distance_0_3']=d; rec['geodesics']=[[int(x) for x in p] for p in geos]; rec['Gamma_03']=int(sum(np.prod([H6[p[k],p[k+1]] for k in range(len(p)-1)]) for p in geos))
out['six_site']=rec; print('six-site:',{k:v for k,v in rec.items() if k not in ('edges',)})
# ---------------- 2. minimality and edge count: exhaustive search over connected graphs on 4,5,6 vertices, weights +-1
from networkx.generators.atlas import graph_atlas_g
mins={}
for G in graph_atlas_g()[1:]:
    n=G.number_of_nodes()
    if n<4 or n>6 or not nx.is_connected(G): continue
    E=list(G.edges())
    for signs in itertools.product([1,-1],repeat=len(E)-1):
        Hm=[[(Fr(0),Fr(0))]*n for _ in range(n)]
        for (a,b),s in zip(E,(1,)+signs): Hm[a][b]=(Fr(s),Fr(0)); Hm[b][a]=(Fr(s),Fr(0))
        p,_=obstructed_pairs(Hm)
        if p:
            key=n; m=len(E)
            if key not in mins or m<mins[key]['edges']: mins[key]=dict(edges=m,graph=[list(x) for x in E],signs=(1,)+signs,pairs=p)
            break
out['exhaustive_signed_search']={'searched_vertex_counts':[4,5,6],'minimal_by_n':mins}
print('minimal obstructed signed graphs by n:',{k:(v['edges'],v['pairs']) for k,v in mins.items()})
# ---------------- 3. infinite family: two stars joined by a zero-row/column-sum coupling
fam=[]; rng=np.random.default_rng(1)
for k in range(2,7):
    n=2*k+2; Hm=np.zeros((n,n),int); i,j=0,k+1; A=list(range(1,k+1)); B=list(range(k+2,2*k+2))
    for a in A: Hm[i,a]=Hm[a,i]=1
    for b in B: Hm[j,b]=Hm[b,j]=1
    while True:
        C=rng.integers(-2,3,size=(k,k)); C=C-C.mean(axis=0,keepdims=True); C=C-C.mean(axis=1,keepdims=True)
        if np.allclose(C,np.round(C)) and np.abs(C).sum()>0: C=np.round(C).astype(int); break
        C=np.zeros((k,k),int); C[0,0]=C[1,1]=1; C[0,1]=C[1,0]=-1; break
    for x,a in enumerate(A):
        for y,b in enumerate(B): Hm[a,b]=Hm[b,a]=C[x,y]
    Gf=nx.Graph([(p,q) for p in range(n) for q in range(p+1,n) if Hm[p,q]!=0])
    pr,_=obstructed_pairs(to_gauss(Hm.tolist())); fam.append(dict(k=k,n=n,connected=nx.is_connected(Gf) and Gf.number_of_nodes()==n,obstructed=(i,j) in pr))
out['infinite_family']=fam; print('family:',fam)
# ---------------- 4. gauge invariance and stability
Hn=np.array(H6.tolist(),float); g=np.exp(1j*rng.uniform(0,2*np.pi,6)); Hg=np.diag(g)@Hn@np.diag(g.conj())
def cnorm(H,i,j,ts):
    w,V=np.linalg.eigh(H); return [float(np.linalg.norm(((V*np.exp(-1j*w*t))@V.conj().T)[:,i]*((V*np.exp(-1j*w*t))@V.conj().T)[:,j].conj())) for t in ts]
ts=np.linspace(0.1,10,200)
out['gauge']=dict(max_c03_after_random_gauge=max(cnorm(Hg,0,3,ts)))
stab=[]
mask=(Hn!=0)
for eps in (1e-1,1e-2,1e-3):
    R=rng.normal(size=(6,6)); R=(R+R.T)/2*mask; R/=np.linalg.norm(R,2)
    c=cnorm(Hn+eps*R,0,3,ts); stab.append(dict(eps=eps,max_c=max(c),bound_at_tmax=float(2*eps*ts.max()+(eps*ts.max())**2),ratio_max_c_over_eps=max(c)/eps))
out['stability_edge_weight_perturbation']=stab; print('stability:',stab)
# ---------------- 5. removal by a single-site static potential (exact, symbolic delta)
dl=sp.symbols('delta',nonzero=True)
rem={}
for site in range(6):
    Hp=H6+dl*sp.diag(*[1 if r==site else 0 for r in range(6)])
    # Krylov supports with symbolic delta via sympy rank of Krylov matrices
    def supp(i):
        K=[e(i)]
        for _ in range(5): K.append(Hp*K[-1])
        M=sp.Matrix.hstack(*K); return sorted({r for r in range(6) if any(sp.simplify(M[r,c])!=0 for c in range(6))})
    s0,s3=supp(0),supp(3); rem[site]=dict(support0=s0,support3=s3,removed=bool(set(s0)&set(s3)))
out['single_site_static_removal']=rem; print('single-site removal:',{k:v['removed'] for k,v in rem.items()})
# first nonzero order of c03(t) under a static potential delta on site s (series of exp)
orders={}
for site in [k for k,v in rem.items() if v['removed']]:
    Hp=H6+dl*sp.diag(*[1 if r==site else 0 for r in range(6)])
    P=[sp.eye(6)]
    for n_ in range(1,11): P.append(Hp*P[-1])
    # U(t)=sum (-it)^n P_n/n! ; c_k(t)=U_k0 conj(U_k3); coefficient of t^m: sum_{a+b=m} (-i)^a i^b/(a!b!) P_a[k,0] P_b[k,3]
    found=None
    for m in range(1,11):
        coef=[sp.expand(sum(((-sp.I)**a*(sp.I)**(m-a)/(sp.factorial(a)*sp.factorial(m-a)))*P[a][k,0]*P[m-a][k,3] for a in range(m+1))) for k in range(6)]
        if any(c!=0 for c in coef): found=(m,[str(sp.factor(c)) for c in coef]); break
    orders[site]=dict(first_order=found[0],coefficients=found[1])
out['first_visibility_order_static']=orders; print('first orders:',{k:v['first_order'] for k,v in orders.items()})
# uncontrolled first order (sanity): c03 has no nonzero coefficient up to order 10
P=[sp.eye(6)]
for n_ in range(1,11): P.append(H6*P[-1])
out['uncontrolled_coefficients_zero_to_order_10']=all(sp.expand(sum(((-sp.I)**a*(sp.I)**(m-a)/(sp.factorial(a)*sp.factorial(m-a)))*P[a][k,0]*P[m-a][k,3] for a in range(m+1)))==0 for m in range(1,11) for k in range(6))
# ---------------- 6. intermediate single-site phase kick: U(t2) exp(-i phi P_s) U(t1), numeric
kick={}
for site in range(6):
    vals=[]
    for trial in range(20):
        t1,t2,phi=rng.uniform(0.3,3),rng.uniform(0.3,3),rng.uniform(0.3,2.8)
        Kk=np.eye(6,dtype=complex); Kk[site,site]=np.exp(-1j*phi)
        Uc=expm(-1j*t2*Hn)@Kk@expm(-1j*t1*Hn); vals.append(float(np.linalg.norm(Uc[:,0]*Uc[:,3].conj())))
    kick[site]=dict(min_c=min(vals),max_c=max(vals))
out['intermediate_kick_removal']=kick; print('kick:',{k:round(v['max_c'],3) for k,v in kick.items()})
# ---------------- 7. geodesic-potential removal theorem check: random potentials on one geodesic only
P0=[0,1,4,3]; rr=[]
for trial in range(5):
    D=np.zeros(6); D[P0]=rng.normal(size=4); Hd=Hn+np.diag(D)
    w,V=np.linalg.eigh(Hd); rr.append(max(abs(((V*np.exp(-1j*w*t))@V.T)[0,3]) for t in ts))
out['geodesic_potential_U03_max']=[float(x) for x in rr]; print('geodesic potential U03 max:',np.round(rr,3))


# ---------------- 8. exhaustive signed search on 7 vertices (graphs with at most 9 edges): edge minimum and equality case
mins7={}; cnt7=0
for G in graph_atlas_g()[1:]:
    n=G.number_of_nodes()
    if n!=7 or not nx.is_connected(G) or G.number_of_edges()>9: continue
    E=list(G.edges()); cnt7+=1
    for signs in itertools.product([1,-1],repeat=len(E)-1):
        Hm=[[(Fr(0),Fr(0))]*n for _ in range(n)]
        for (a,b),s_ in zip(E,(1,)+signs): Hm[a][b]=(Fr(s_),Fr(0)); Hm[b][a]=(Fr(s_),Fr(0))
        p,_=obstructed_pairs(Hm)
        if p:
            m=len(E)
            if m not in mins7: mins7[m]=dict(graph=[list(x) for x in E],signs=(1,)+signs,pairs=p)
            break
out['exhaustive_signed_search_7']=dict(connected_graphs_searched=cnt7,edge_counts_with_obstruction=sorted(mins7),minimum_edges=min(mins7) if mins7 else None,examples={str(k):v for k,v in mins7.items()})
print('7-vertex search:',out['exhaustive_signed_search_7'])
# ---------------- 9. six-site classification: random complex members and random violations (exact Gaussian rationals)
def rand_gauss(r): return (Fr(int(r.integers(-4,5)) or 1),Fr(int(r.integers(-4,5))))
def gmul(a,b): return (a[0]*b[0]-a[1]*b[1],a[0]*b[1]+a[1]*b[0])
def gconj(a): return (a[0],-a[1])
cls=dict(members=0,members_obstructed=0,violations=0,violations_obstructed=0)
r=np.random.default_rng(5)
for trial in range(200):
    # labels i=0,a=1,b=2,j=3,c=4,d=5 ; v_A=(H_1 0,H_2 0) ; v_B=(H_4 3,H_5 3)
    hai,hbi,hcj,hdj=[rand_gauss(r) for _ in range(4)]
    al=rand_gauss(r)
    # rank-one cross block C (rows c,d ; cols a,b) with C v_A = 0 and C^H v_B = 0 : C = al * x y^H, y ⟂ v_A, x ⟂ v_B
    y=(gconj(hbi),(-gconj(hai)[0],-gconj(hai)[1]))         # y^H v_A = hbi*hai - hai*hbi = 0
    x=(gconj(hdj),(-gconj(hcj)[0],-gconj(hcj)[1]))         # x^H v_B = 0
    C=[[gmul(al,gmul(x[p],gconj(y[q]))) for q in range(2)] for p in range(2)]
    viol = trial%2==1
    if viol: C[0][0]=(C[0][0][0]+1,C[0][0][1])
    Hm=[[(Fr(0),Fr(0))]*6 for _ in range(6)]
    def put(p,q,z): Hm[p][q]=z; Hm[q][p]=gconj(z)
    put(1,0,hai); put(2,0,hbi); put(4,3,hcj); put(5,3,hdj)
    for pi,pp in enumerate((4,5)):
        for qi,qq in enumerate((1,2)): put(pp,qq,C[pi][qi])
    # a-b and c-d blocks: zero hopping, equal on-site energies -> v_A, v_B are eigenvectors
    pr,_=obstructed_pairs(Hm); ob=(0,3) in pr
    if viol: cls['violations']+=1; cls['violations_obstructed']+=int(ob)
    else: cls['members']+=1; cls['members_obstructed']+=int(ob)
out['six_site_classification_check']=cls; print('classification:',cls)
# ---------------- 10. gluing corollary: any Hamiltonian attached only at i (or j) preserves the obstruction -> every N>=6
glue=[]
for extra in range(1,7):
    n=6+extra; Hm=np.zeros((n,n),dtype=object); Hm[:6,:6]=np.array(H6.tolist(),dtype=object)
    T=list(range(6,n)); Gt=nx.gnp_random_graph(extra,0.6,seed=extra)
    for p,q in Gt.edges(): w=Fr(int(r.integers(1,5)),int(r.integers(1,4))); Hm[T[p],T[q]]=Hm[T[q],T[p]]=w
    for k in range(extra):   # every attached vertex reachable: chain through T, root attached to site 0
        if k==0: Hm[0,T[0]]=Hm[T[0],0]=Fr(int(r.integers(1,5)))
        elif not any(Hm[T[k],T[l]]!=0 for l in range(k)): Hm[T[k],T[k-1]]=Hm[T[k-1],T[k]]=1
    for k in T: Hm[k,k]=Fr(int(r.integers(-3,4)),int(r.integers(1,3)))
    Hg=[[(Fr(Hm[p,q]),Fr(0)) for q in range(n)] for p in range(n)]
    Gf=nx.Graph([(p,q) for p in range(n) for q in range(p+1,n) if Hm[p,q]!=0])
    pr,_=obstructed_pairs(Hg); glue.append(dict(N=n,connected=nx.is_connected(Gf) and Gf.number_of_nodes()==n,pair_0_3_obstructed=(0,3) in pr,n_obstructed_pairs=len(pr)))
out['gluing_corollary']=glue; print('gluing:',glue)
# ---------------- 11. persistence criterion on a glued example: potentials on T and on {0,3} never remove; one site of {1,2,4,5} does
n=9; Hm=np.zeros((n,n),dtype=object); Hm[:6,:6]=np.array(H6.tolist(),dtype=object); Hm[0,6]=Hm[6,0]=1; Hm[6,7]=Hm[7,6]=2; Hm[7,8]=Hm[8,7]=1
pers=[]
for trial in range(20):
    D=[Fr(0)]*n
    if trial<10:
        for v in (0,3,6,7,8): D[v]=Fr(int(r.integers(-9,10)),int(r.integers(1,7)))
    else:
        D[int(r.choice([1,2,4,5]))]=Fr(int(r.integers(1,10)),int(r.integers(1,7)))
    Hg=[[(Fr(Hm[p,q])+(D[p] if p==q else 0),Fr(0)) for q in range(n)] for p in range(n)]
    pr,_=obstructed_pairs(Hg); pers.append(dict(controlled=[v for v in range(n) if D[v]!=0],removed=(0,3) not in pr))
out['persistence_criterion_check']=dict(outside_set_never_removes=all(not x['removed'] for x in pers[:10]),single_inside_site_always_removes=all(x['removed'] for x in pers[10:]),trials=pers)
print('persistence:',out['persistence_criterion_check']['outside_set_never_removes'],out['persistence_criterion_check']['single_inside_site_always_removes'])
# ---------------- 12. removal theorem: exact monomial coefficient on the geodesic 0-1-4-3 (d=3, power 2d+1=7)
dv=sp.symbols('d0 d1 d4 d3'); Dm=sp.zeros(6); 
for v,sym in zip((0,1,4,3),dv): Dm[v,v]=sym
M=(H6+Dm)**7; poly=sp.Poly(sp.expand(M[0,3]),*dv)
coef=poly.coeff_monomial(dv[0]*dv[1]*dv[2]*dv[3]); path_prod=H6[0,1]*H6[1,4]*H6[4,3]
out['removal_theorem_monomial']=dict(geodesic=[0,1,4,3],coefficient=int(coef),product_of_hoppings=int(path_prod),equal=bool(coef==path_prod))
# all geodesics: coefficient equals the path product for each
allg=[]
for P_ in nx.all_shortest_paths(G6,0,3):
    ds=sp.symbols('x0:%d'%len(P_)); Dm=sp.zeros(6)
    for v,sym in zip(P_,ds): Dm[v,v]=sym
    pol=sp.Poly(sp.expand(((H6+Dm)**(2*len(P_)-1))[0,3]),*ds); allg.append(dict(path=[int(v) for v in P_],coefficient=int(pol.coeff_monomial(sp.prod(ds))),product=int(sp.prod([H6[P_[k],P_[k+1]] for k in range(len(P_)-1)]))))
out['removal_theorem_all_geodesics']=allg; print('removal monomials:',allg)
# single-site sufficient condition Gamma_iv Gamma_vj for the example (fails for every v, removal still occurs via k != i)
def Gam(a,b_):
    if a==b_: return 1
    return int(sum(np.prod([H6[p[k],p[k+1]] for k in range(len(p)-1)]) for p in nx.all_shortest_paths(G6,a,b_)))
dist=dict(nx.all_pairs_shortest_path_length(G6))
out['single_site_sufficient_condition']={v:dict(on_geodesic=dist[0][v]+dist[v][3]==dist[0][3],Gamma_0v_Gamma_v3=Gam(0,v)*Gam(v,3)) for v in range(6)}
# ---------------- 13. four observability notions on the six-site example (certified numerics for 3 and 4)
import flint, sys, os
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__))))
flint.ctx.prec=128
def design_full(Hnum,times,q=7):
    n=len(Hnum); c=np.arange(n); a_,b_=np.meshgrid(np.arange(q),np.arange(q),indexing='ij'); ids=np.column_stack((a_.ravel(),b_.ravel()))
    m=np.exp(2j*np.pi*((ids[:,0,None]*c+ids[:,1,None]*c*c)%q)/q); rows=[]; pairs=[(i,j) for i in range(n) for j in range(i+1,n)]
    for t in times:
        w,V=np.linalg.eigh(Hnum); U=(V*np.exp(-1j*w*t))@V.conj().T; us=U[None]*m[:,None,:]
        i,j=np.array(pairs).T; z=us[:,:,i]*us[:,:,j].conj(); A=np.empty((len(m),n,2*len(pairs)+n)); A[:,:,0:2*len(pairs):2]=2*z.real; A[:,:,1:2*len(pairs):2]=-2*z.imag; A[:,:,2*len(pairs):]=abs(us)**2
        rows.append(A.reshape(-1,A.shape[2]))
    return np.vstack(rows),pairs,U
def null_pairs(A,pairs,tol=1e-9):
    U_,S_,Vt=np.linalg.svd(A); null=Vt[S_<tol*S_[0]] if (S_<tol*S_[0]).any() else np.zeros((0,A.shape[1]))
    nd=A.shape[1]-int((S_>tol*S_[0]).sum()); loads=np.abs(Vt[A.shape[1]-nd:]).sum(axis=0) if nd else np.zeros(A.shape[1])
    hit=sorted({pairs[k//2] for k in range(2*len(pairs)) if loads[k]>1e-6}); return nd,hit,float(S_[-1])
four={}
Hn6=np.array(H6.tolist(),float)
A1,pairs6,_=design_full(Hn6,[0.4,0.9,1.7,2.6]); four['2_initial_masks_uncontrolled']=dict(zip(('null_dimension','pairs_in_null_space','sigma_min_float'),null_pairs(A1,pairs6)))
Hc=Hn6.copy(); Hc[1,1]=1.0
A2,_,_=design_full(Hc,[0.4,0.9,1.7,2.6]); four['3_static_potential_site1']=dict(zip(('null_dimension','pairs_in_null_space','sigma_min_float'),null_pairs(A2,pairs6)))
# certified versions (ball arithmetic for the exact propagator and masks, componentwise rounding bounds)
from e2e_certified import deltaU, mask_errors, design_with_bound, sigma_min_lower, fro_up
def certified_design(Hint, times, q=7):
    n = len(Hint); c = np.arange(n); a_, b_ = np.meshgrid(np.arange(q), np.arange(q), indexing='ij'); ids = np.column_stack((a_.ravel(), b_.ravel()))
    m = np.exp(2j*np.pi*((ids[:,0,None]*c+ids[:,1,None]*c*c)%q)/q); dm = mask_errors(m, q); pairs = [(i,j) for i in range(n) for j in range(i+1,n)]
    AMs = []; dAMs = []
    for t in times:
        Hx = flint.acb_mat([[flint.acb(0,-1)*flint.arb(float(t))*flint.arb(int(Hint[i][j])) for j in range(n)] for i in range(n)]); Ux = Hx.exp()
        w, V = np.linalg.eigh(np.array(Hint, float)); Uf = (V*np.exp(-1j*w*t))@V.conj().T; dU = deltaU(Uf, Ux)
        us, AM, dAM, AN, dAN = design_with_bound(Uf, dU, m, dm, pairs, []); AMs.append(AM); dAMs.append(dAM)
    return np.vstack(AMs), np.vstack(dAMs), pairs
times = [0.4, 0.9, 1.7, 2.6]
Hu = [[int(H6[i,j]) for j in range(6)] for i in range(6)]
AMu, dAMu, pairs6 = certified_design(Hu, times)
k03 = pairs6.index((0,3)); keep = [c for c in range(AMu.shape[1]) if c not in (2*k03, 2*k03+1)]
four['2_initial_masks_uncontrolled']['rho03_columns_max_abs_float'] = float(np.abs(AMu[:, [2*k03, 2*k03+1]]).max())
four['2_initial_masks_uncontrolled']['rho03_columns_exactly_zero'] = 'yes: c_03 vanishes identically (symbolic, section 1)'
four['2_initial_masks_uncontrolled']['sigma_min_other_columns_certified_lower'] = sigma_min_lower(AMu[:, keep]) - fro_up(dAMu[:, keep])
Hc_int = [row[:] for row in Hu]; Hc_int[1][1] = 1
AMc, dAMc, _ = certified_design(Hc_int, times)
four['3_static_potential_site1']['sigma_min_certified_lower'] = sigma_min_lower(AMc) - fro_up(dAMc)
four['settings'] = dict(field='F_7', masks=49, times=times, rows_per_design=int(AMc.shape[0]), columns=int(AMc.shape[1]))
print('four notions:',four)
out['four_notions']=four
out['cross_checked_hamiltonians']=CROSS[0]
json.dump(out,open('permanent_invisibility.json','w'),indent=1,default=str)
