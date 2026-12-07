"""Matched single-particle benchmark; external-method adaptations, not full reproductions."""
import json, os
import numpy as np
import networkx as nx
from scipy.linalg import expm
import quantumfluxprob as q
rng=np.random.default_rng(20261202)
def rank(A):
    s=np.linalg.svd(A,compute_uv=False)
    return int(np.sum(s>1e-10*max(1.,s[0]))) if len(s) else 0

def exact_comparison():
    count=0
    for c in json.load(open('atlas_certificates.json')):
        n=c['N']; E=c['edges']; M=len(E)
        for k in ('K','J'):
            x=c[k]; A=q.lattice_matrix(n,E,x['profiles'],k,x['lattice'])
            assert q.exact_rank(A)==M
            # PSD matrix-weight Laplacian W_e=w_e w_e^T, up to row permutation.
            assert q.exact_rank(A@A.T)==M
        count+=1
    E=q.edges_of(nx.complete_graph(4)); B=q.incidence(4,E)
    w=np.array([int(e in {(0,1),(1,2),(2,3)}) for e in E]); free=np.vstack([B*w,B*(1-w)])
    D=q.lattice_matrix(4,E,[[0,1,0,2],[0,0,1,3]],'D'); K=q.lattice_matrix(4,E,[[1,0,3,2],[3,1,2,2]],'K',4)
    assert [q.exact_rank(x) for x in (free,D,K)]==[6,5,6]
    return {'graphs':count,'PSD_embeddings':2*count,'K4_free_D_K_ranks':[6,5,6]}

def compare(c):
    n=c['N']; E=[tuple(e) for e in c['edges']]; M=len(E); a=c['a']; non=[e for e in q.edges_of(nx.complete_graph(n)) if e not in E]
    basis=[]
    for i,j in E+non:
        R=np.zeros((n,n),complex); R[i,j]=R[j,i]=1/np.sqrt(2)
        I=np.zeros((n,n),complex); I[i,j]=1j/np.sqrt(2); I[j,i]=-1j/np.sqrt(2); basis.extend([R,I])
    basis=np.array(basis); H=np.diag(rng.uniform(-.5,.5,n)).astype(complex)
    for i,j in E:
        H[i,j]=rng.uniform(.5,1.5)*np.exp(1j*rng.uniform(-np.pi,np.pi)); H[j,i]=H[i,j].conjugate()
    H/=np.ptp(np.linalg.eigvalsh(H))
    def block(t,ph=None):
        U=expm(-1j*t*H)
        if ph is not None: U=U*np.exp(-1j*np.asarray(ph))[None,:]
        return np.einsum('ij,kjl,il->ik',U,basis,U.conj()).real
    def deriv(ph):
        U=np.diag(np.exp(-1j*np.asarray(ph))); X=U[None,:,:]@basis@U.conj().T[None,:,:]
        return np.diagonal(-1j*(H@X-X@H),axis1=1,axis2=2).real.T
    k=c['K']; phases=np.array(k['profiles'])*2*np.pi/k['lattice']
    for _ in range(1000):
        if rank(q.real_matrix(n,E,phases,'K'))==M and rank(q.real_matrix(n,E,phases,'J'))==M: break
        phases=rng.uniform(-np.pi,np.pi,(a,n))
    else: raise RuntimeError('no joint design')
    phs=[np.zeros(n)]+[s*p for p in phases for s in (1,-1)]; b=len(phs); dt=.2
    ideal=np.vstack([deriv(p) for p in phs]); assert rank(ideal[:,:2*M])==2*M and np.max(np.abs(ideal[:,2*M:]),initial=0)<1e-12
    kick=np.vstack([block(dt,p) for p in phs]); random=np.vstack([block(t) for t in rng.uniform(.05,4,b)])
    cand=[block(t) for t in np.linspace(.05,4,80)]; chosen=[]; F=1e-9*np.eye(2*M)
    for _ in range(b):
        idx=max((i for i in range(len(cand)) if i not in chosen),key=lambda i:np.linalg.slogdet(F+cand[i][:,:2*M].T@cand[i][:,:2*M])[1]); chosen.append(idx); A=cand[idx][:,:2*M]; F+=A.T@A
    greedy=np.vstack([cand[i] for i in chosen]); out={}
    # Same number of paired-phase settings; optimize the common evolution time
    # and phase profiles on a fixed candidate budget, without using the state.
    designs=[phs]
    for _ in range(19):
        pp=rng.uniform(-np.pi,np.pi,(a,n)); designs.append([np.zeros(n)]+[s*p for p in pp for s in (1,-1)])
    opt=None; best=-np.inf; best_time=None
    for pp in designs:
        for t in np.linspace(.05,4,20):
            X=np.vstack([block(t,p) for p in pp]); T=X[:,:2*M]
            score=np.linalg.slogdet(T.T@T+1e-9*np.eye(2*M))[1]
            if score>best: best=score; opt=X; best_time=float(t)

    coeff=rng.normal(size=2*M); perturb=np.einsum('k,kij->ij',coeff,basis[:2*M]); coeff/=2*n*np.linalg.norm(perturb,2)
    for name,A in [('ideal_derivative',ideal),('phase_kick',kick),('random_time',random),('greedy_time',greedy),('optimized_phase_time',opt)]:
        target=A[:,:2*M]; nuisance=A[:,2*M:]; z={'edge_rank':rank(target),'identifiable_with_unknown_nonedge':rank(A)-rank(nuisance)}
        if name!='ideal_derivative':
            z['sigma_min']=float(np.linalg.svd(target,compute_uv=False)[-1]); probs=1/n+(target@coeff).reshape(b,n); assert probs.min()>0
            noise=np.array([[rng.multinomial(10000,p/p.sum())/10000 for p in probs] for _ in range(100)]).reshape(100,-1)-1/n
            est=noise@np.linalg.pinv(target,rcond=1e-10).T
            z['relative_rmse']=float(np.sqrt(np.mean(np.sum((est-coeff)**2,axis=1)))/np.linalg.norm(coeff))
        out[name]=z
    return {'graph':c['graph'],'n':n,'M':M,'a':a,'settings':b,'optimized_time':best_time,'methods':out}
if __name__=='__main__':
    ex=exact_comparison(); print(ex,flush=True)
    records=[x for x in json.load(open('certificates.json')) if x['graph'] in ['Cycle C6','K4','K6','K3,3','3x3 grid','Petersen']]
    out={'exact':ex,'finite_time':[compare(x) for x in records],'seed':20261202,'shots_per_setting':10000,'replicates':100,'time_window':[.05,4],'kick_time':.2}
    path=os.environ.get('QFP_OUT','results'); os.makedirs(path,exist_ok=True); json.dump(out,open(os.path.join(path,'results_literature.json'),'w'),indent=2)
    for x in out['finite_time']: print(x,flush=True)
