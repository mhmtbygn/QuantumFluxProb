"""Exact graph certificates and finite-field phase coding; single-particle simulations."""
import json, os
import numpy as np, networkx as nx
from scipy.linalg import eigh
from sympy import nextprime
import quantumfluxprob as q
from advanced_verification import rank_mod
rng=np.random.default_rng(20261202); P=1000003

def arbor(n,E):
    adj=[0]*n
    for i,j in E:adj[i]|=1<<j;adj[j]|=1<<i
    es=[0]*(1<<n);a=1
    for s in range(1,1<<n):
        b=s&-s;t=s^b;es[s]=es[t]+(adj[b.bit_length()-1]&t).bit_count();k=s.bit_count()
        if k>1:a=max(a,(es[s]+k-2)//(k-1))
    return a

def stress():
    out=[];seen=set()
    for n in range(8,15):
        for idx in range(20):
            for _ in range(3000):
                G=nx.gnp_random_graph(n,float(rng.uniform(.2,.85)),seed=int(rng.integers(2**31)));E=q.edges_of(G);key=(n,tuple(E))
                if not nx.is_connected(G) or key in seen:continue
                a=arbor(n,E);d=q.degeneracy(G)
                if idx<8 and d<=a:continue
                break
            else:raise RuntimeError('graph cap')
            seen.add(key);rec={'n':n,'edges':E,'a':a,'q':d}
            for kind in ('K','J','C'):
                m=a-(kind!='K');best=0
                for trial in range(250):
                    L=4 if trial<80 else 6
                    ph=rng.integers(-15,16,(m,n)) if kind=='C' else rng.integers(0,L,(m,n))
                    r=rank_mod(q.lattice_matrix(n,E,ph.tolist(),kind,L),P);best=max(best,r)
                    if r==len(E):rec[kind]={'profiles':ph.tolist(),'L':L,'rank_mod':r};break
                else:rec[kind]={'best_rank':best,'failed':True}
            out.append(rec)
    return {'graphs':len(out),'hard':sum(x['q']>x['a'] for x in out),'prime':P,'certified':{k:sum('profiles'in x[k] for x in out) for k in ('K','J','C')},'records':out}

def U(H,t):
    w,V=eigh(H);return (V*np.exp(-1j*t*w))@V.conj().T

def bench(name,G):
    n=len(G);E=q.edges_of(G);M=len(E);pairs=E+[e for e in q.edges_of(nx.complete_graph(n)) if e not in E];basis=[]
    for i,j in pairs:
        A=np.zeros((n,n),complex);A[i,j]=A[j,i]=1/np.sqrt(2);basis.append(A)
        A=np.zeros((n,n),complex);A[i,j]=1j/np.sqrt(2);A[j,i]=-1j/np.sqrt(2);basis.append(A)
    for k in range(1,n):
        x=np.zeros(n);x[:k]=1;x[k]=-k;basis.append(np.diag(x)/np.sqrt(k*(k+1)))
    basis=np.array(basis);D=len(basis);H0=-nx.to_numpy_array(G);angle=2*np.pi*(np.sqrt(5)-1)/2*np.arange(n);H=H0+np.diag(.4*np.cos(angle+.2))
    p=int(nextprime(max(2,n-1)));v=np.arange(n);ids=np.array([(a,b) for a in range(p) for b in range(p)]);S=p*p;shots=1000
    masks=np.exp(2j*np.pi*((ids[:,0,None]*v+ids[:,1,None]*v*v)%p)/p)
    assert len({((i-j)%p,(i*i-j*j)%p) for i in range(n) for j in range(n) if i!=j})==n*(n-1)
    def rows(u):return np.einsum('ij,kjl,il->ik',u,basis,u.conj(),optimize=True).real
    def contrast(u):return min(np.linalg.norm(u[:,i]*u[:,j].conj()) for i,j in E)
    t=float(max(np.linspace(.1,5,70),key=lambda t:contrast(U(H,t))));u=U(H,t);F=u[None,:,:]*masks[:,None,:]
    ph=masks[:,[i for i,j in E]]*masks[:,[j for i,j in E]].conj();C=np.array([u[:,i]*u[:,j].conj() for i,j in E]).T
    def fourier(prob):
        y=ph.conj().T@prob/S;return np.sum(C.conj().T*y,axis=1)/np.sum(abs(C)**2,axis=0)
    # Kiser local random quasiperiodic potential and time, balanced single-particle shots.
    hs=[H0+np.diag(rng.uniform(0,5)*np.cos(angle+rng.uniform(0,2*np.pi))) for _ in range(S)];kt=rng.uniform(.1,5,S);K=np.array([U(h,t) for h,t in zip(hs,kt)])
    # Peruzzo finite-grid AOT: maximize residual projector norm, group readouts by time.
    grid=np.linspace(0,5,max(160,S));UU=np.array([U(H,t) for t in grid]);res=np.array([rows(u) for u in UU]).reshape(-1,D);chosen=[];used=set()
    for _ in range(D):
        j=int(np.argmax(np.linalg.norm(res,axis=1)));z=res[j];nv=np.linalg.norm(z)
        if nv<1e-10:break
        if j//n not in used:chosen.append(j//n);used.add(j//n)
        z=z/nv;res-=np.outer(res@z,z)
        if len(chosen)==S:break
    while len(chosen)<S:
        k=max((k for k in range(len(grid)) if k not in used),key=lambda k:min(abs(k-j) for j in chosen));chosen.append(k);used.add(k)
    T=UU[chosen];states=[]
    for r in range(30):
        X=rng.normal(size=(n,1 if r%2==0 else 3))+1j*rng.normal(size=(n,1 if r%2==0 else 3));rho=X@X.conj().T;states.append(rho/np.trace(rho))
    def probs(us,rho):return np.maximum(np.einsum('sij,jk,sik->si',us,rho,us.conj(),optimize=True).real,0)
    maxerr=max(float(np.max(abs(fourier(probs(F,rho))-np.array([rho[i,j] for i,j in E])))) for rho in states);assert maxerr<1e-12
    methods={}
    for method,us in [('QFP',F),('Kiser',K),('Peruzzo',T)]:
        A=np.vstack([rows(u) for u in us]);s=np.linalg.svd(A,compute_uv=False);rank=int(np.sum(s>s[0]*1e-10));nr=np.linalg.matrix_rank(A[:,2*M:],tol=s[0]*1e-10)
        inv=np.linalg.solve(A.T@A/S+1e-4*np.eye(D),A.T/S);pinv=np.linalg.pinv(A,rcond=1e-10);errors={}
        for err in (False,True):
            sq=0.;sl=0.;den=0.
            for rho in states:
                actual=us
                if err:
                    delta=rng.normal(0,.02,n)
                    if method=='QFP':actual=U(H+np.diag(delta),t)[None,:,:]*(masks*np.exp(1j*rng.normal(0,.03,masks.shape)))[:,None,:]
                    elif method=='Kiser':actual=np.array([U(h+np.diag(delta),tt) for h,tt in zip(hs,kt)])
                    else:actual=np.array([U(H+np.diag(delta),grid[k]) for k in chosen])
                pr=probs(actual,rho);pr/=pr.sum(axis=1,keepdims=True)
                if err:pr=.99*pr+.01/n
                y=np.array([rng.multinomial(shots,row)/shots for row in pr]);x=np.einsum('kij,ji->k',basis,rho).real[:2*M];den+=x@x
                z=inv@(y.ravel()-1/n);sq+=np.sum((z[:2*M]-x)**2)
                if method=='QFP':
                    z=fourier(y);est=np.column_stack((z.real,z.imag)).ravel()*np.sqrt(2)
                else:est=(pinv@(y.ravel()-1/n))[:2*M]
                sl+=np.sum((est-x)**2)
            errors['imperfect' if err else 'ideal']={'ridge':float(np.sqrt(sq/den)),'linear':float(np.sqrt(sl/den))}
        methods[method]={'rank':rank,'target_rank':int(rank-nr),'errors':errors}
    return {'graph':name,'n':n,'edges':M,'p':p,'settings':S,'shots':S*shots,'time':t,'exact_error':maxerr,'methods':methods}

if __name__=='__main__':
    st=stress();print({k:v for k,v in st.items() if k!='records'},flush=True)
    b=[bench(n,g) for n,g in [('Path6',nx.path_graph(6)),('Cycle6',nx.cycle_graph(6)),('Grid3x3',nx.convert_node_labels_to_integers(nx.grid_2d_graph(3,3))),('K4',nx.complete_graph(4)),('Petersen',nx.petersen_graph())]]
    for x in b:print(x,flush=True)
    path=os.environ.get('QFP_OUT','results');os.makedirs(path,exist_ok=True);json.dump({'seed':20261202,'stress':st,'finite_time':b,'replicates':30,'shots_per_setting':1000,'ridge_lambda':1e-4,'error_model':{'diagonal_sd':.02,'phase_sd':.03,'readout_uniform_mix':.01}},open(os.path.join(path,'results_extension.json'),'w'),indent=2)
