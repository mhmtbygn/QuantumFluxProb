import sympy as sp
H=sp.Matrix([[0,1,1],[1,1,1],[1,1,3]])
A=sp.Matrix([[0,1,-1],[-1,0,1],[1,-1,0]])
rho=sp.eye(3)/3+sp.I/10*A
assert rho==rho.H and sp.simplify(rho.trace())==1
ev=[sp.nsimplify(e) for e in rho.eigenvals()]
print("rho eigenvalues", rho.eigenvals())
def ad(X): return H*X-X*H
out={}
for i in range(3):
    P=sp.zeros(3);P[i,i]=1;X=P;vals=[]
    for n in range(0,7):
        vals.append(sp.simplify(sp.I**n*(rho*X).trace()))
        X=ad(X)
    out[i]=vals;print("site",i,vals)
# currents J_ij = 2 Im(H_ij rho_ji)  (hbar=1)
J={(i,j):2*sp.im(H[i,j]*rho[j,i]) for i in range(3) for j in range(3) if i<j}
print("edge currents",J)
