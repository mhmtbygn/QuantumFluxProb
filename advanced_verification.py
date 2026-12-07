"""New analytic witnesses, conditioning test, and reproducible phase design.
Exact ranks over the rationals or a prime field; numerical illustrations separately.
"""
import json, os
import numpy as np
import networkx as nx
import scipy.linalg as la
from scipy.optimize import minimize
import quantumfluxprob as q


def join_witness(n, kind):
    # F vertices 0..n-1; new vertices x,y, with edges oriented x->v,y->v,x->y.
    m=(n-1)//2 if n%2 else n//2-1
    E=[(n,v) for v in range(n)]+[(n+1,v) for v in range(n)]+[(n,n+1)]
    B=q.incidence(n+2,E)
    rows=[B[n:n+2]]
    for r in range(m):
        # Old profile: choose pair values; default is zero of both restricted rows.
        if kind=='J':
            # theta in multiples of pi/3; cos table scaled by 2.
            theta=np.zeros(n,dtype=int); theta[2*r:2*r+2]=[3,1]
            lookup=np.array([2,1,-1,-2,-1,1]); w=np.r_[lookup[theta%6],lookup[(theta+1)%6],1]
        else:
            theta=np.full(n,-2,dtype=int); theta[2*r:2*r+2]=[0,1]
            w=np.r_[theta**2,(theta+1)**2,1]
        rows.append((B*w)[n:n+2])
    a=2 if kind=='J' else 4
    new=B*np.r_[np.full(n,a),np.ones(n+1,dtype=int)]
    A=np.vstack(rows+[new[1:]])
    rank=q.exact_rank(A)
    if n%2:
        assert rank==2*n+1
        return {'n':n,'kind':kind,'rank':rank,'columns':2*n+1}
    assert rank==2*n
    # derivative of baseline-y minus new-y on the last unused pair.
    # null coordinates are u=(0,...,0,1,-1), w=-a*u, t=0.
    u=np.zeros(n,dtype=int); u[-2:]=[1,-1]
    z=np.r_[u,-a*u,0]
    assert not np.any(A@z)
    delta=np.zeros(n,dtype=int);delta[-2]=1
    derivative=np.r_[np.zeros(n,dtype=int),delta*(1 if kind=='J' else 2),0]
    assert derivative@z!=0
    assert q.exact_rank(np.vstack([A,derivative]))==2*n+1
    return {'n':n,'kind':kind,'rank_at_degenerate_point':rank,'columns':2*n+1,'left_null_derivative_on_kernel':int(derivative@z),'augmented_rank':2*n+1}


def rank_mod(A,p=1000003):
    A=np.asarray(A,dtype=np.int64).copy()%p; r=0
    for c in range(A.shape[1]):
        idx=np.flatnonzero(A[r:,c])
        if not len(idx):continue
        j=r+idx[0]; A[[r,j]]=A[[j,r]]
        A[r]=(A[r]*pow(int(A[r,c]),-1,p))%p
        A[r+1:]=(A[r+1:]-A[r+1:,c,None]*A[r])%p
        r+=1
        if r==min(A.shape):break
    return r


def extra_complete():
    rng=np.random.default_rng(701); out=[]
    for n in [18,20,22,24]:
        E=q.edges_of(nx.complete_graph(n)); m=(n+1)//2-1
        for _ in range(30):
            profiles=rng.integers(-20,21,size=(m,n)).tolist()
            A=q.lattice_matrix(n,E,profiles,'C'); r=rank_mod(A)
            if r==len(E):break
        assert r==len(E)
        out.append({'N':n,'m':m,'columns':len(E),'rank_mod_1000003':r,'profiles':profiles})
    return out


def cubic_tests():
    rng=np.random.default_rng(431);out=[]
    for n in [4,5,6,7,8,10,12]:
        E=q.edges_of(nx.complete_graph(n));B=q.incidence(n,E);m=(n+1)//2
        P=rng.normal(size=(m,n));g=np.array([[ph[i]-ph[j] for i,j in E] for ph in P]);
        L=np.vstack([B*w for w in g]); C=np.vstack([-B*w**3/6 for w in g]);U,S,Vh=la.svd(L,full_matrices=True); r=np.sum(S>1e-9);V=Vh[r:].T
        T=U[:,r:].T@C@V;s=la.svdvals(T); val=float(s[-1]) if V.shape[1] else None
        ratios=[]
        for t in [0.05,0.025,0.0125]:
            A=np.vstack([B*np.sin(t*w) for w in g]); ratios.append(float(la.svdvals(A)[-1]/t**3))
        out.append({'N':n,'m':m,'linear_nullity':int(V.shape[1]),'projected_cubic_rank':int(np.linalg.matrix_rank(T,tol=1e-9)),'projected_sigma_min':val,'sigma_min_over_t_cubed':ratios})
    return out


def design():
    # Local D-optimality for leading-order K information at uniform populations,
    # equal shots in + and - settings. Optimize log det of Gram; no global claim.
    rng=np.random.default_rng(81);out=[]
    for G in [nx.complete_graph(6),nx.petersen_graph(),nx.grid_2d_graph(3,3)]:
        G=nx.convert_node_labels_to_integers(G);n=len(G);E=q.edges_of(G);m=q.arboricity(G);M=len(E);B=q.incidence(n,E).astype(float);i,j=np.array(E).T;bound=np.pi/4
        def mat(x):return q.real_matrix(n,E,x.reshape(m,n),'K')
        def obj(x):
            A=mat(x);gram=A.T@A+1e-8*np.eye(M);_,ld=np.linalg.slogdet(gram)
            # analytic gradient, d logdet = 2 tr((A Gram^-1)^T dA)
            F=2*la.solve(gram,A.T,assume_a='pos').T
            grad=np.zeros((m,n));P=x.reshape(m,n)
            for r in range(m):
                gg=np.sum(F[r*n:(r+1)*n]*B,axis=0)*np.cos(P[r,i]-P[r,j]);np.add.at(grad[r],i,gg);np.add.at(grad[r],j,-gg)
            return -ld,-grad.ravel()
        samples=rng.uniform(-bound,bound,size=(80,m*n)); values=np.array([obj(x)[0] for x in samples]);idx=np.argsort(values)[:4];best=samples[idx[0]];bestval=values[idx[0]]
        for k in idx:
            sol=minimize(obj,samples[k],jac=True,bounds=[(-bound,bound)]*(m*n),method='L-BFGS-B',options={'maxiter':200,'ftol':1e-10})
            if sol.fun<bestval:bestval=sol.fun;best=sol.x
        base=mat(samples[idx[0]]); opt=mat(best);s0=la.svdvals(base);s1=la.svdvals(opt)
        out.append({'N':n,'M':M,'m':m,'phase_bound':bound,'random_draws':80,'starts':4,'random_best_logdet':float(-values[idx[0]]),'optimized_logdet':float(-bestval),'random_sigma_min':float(s0[-1]),'optimized_sigma_min':float(s1[-1]),'random_trace_inverse':float(np.sum(s0**-2)),'optimized_trace_inverse':float(np.sum(s1**-2)),'optimized_profiles':best.reshape(m,n).tolist()})
    return out

if __name__=='__main__':
    out={'join_witnesses':[join_witness(n,k) for n in range(1,17) for k in ['J','C']], 'complete_quench_certificates':extra_complete(),'cubic':cubic_tests(),'phase_design':design()}
    d=os.environ.get('QFP_OUT','results');os.makedirs(d,exist_ok=True)
    json.dump(out,open(os.path.join(d,'results_advanced.json'),'w'),indent=2);print('Advanced checks passed:',len(out['join_witnesses']), 'join witnesses and',len(out['complete_quench_certificates']),'complete graph certificates')
