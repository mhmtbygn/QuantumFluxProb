import sympy as sp
H=sp.Matrix([[0,1,1],[1,1,1],[1,1,3]]); A=sp.Matrix([[0,1,-1],[-1,0,1],[1,-1,0]])
rho=sp.eye(3)/3+sp.I/10*A
print("eig",[sp.nsimplify(e) for e in rho.eigenvals()], "herm",rho==rho.H)
for j in range(3):
    P=sp.zeros(3);P[j,j]=1; X=P; out=[]
    for n in range(7):
        out.append(sp.simplify(sp.I**n*(rho*X).trace())); X=H*X-X*H
    print(j,out)
# currents: pdot_j = sum_l 2 Im(H_jl rho_lj)
for (a,b) in [(0,1),(0,2),(1,2)]: print((a,b),"2Im(H_ab rho_ba)=",sp.im(2*H[a,b]*rho[b,a]))
# ring current
N=6;th=2*sp.pi/N
v=lambda k: sp.Matrix([sp.exp(sp.I*2*sp.pi*k*j/N) for j in range(N)])/sp.sqrt(N)
X=v(1)*v(1).H-v(-1)*v(-1).H
print("ring current 2Im(X_{1,0})=",sp.nsimplify(sp.im(2*X[1,0]).simplify()), " 2sin/N=",sp.nsimplify(2*sp.sin(th)/N), "4sin/N=",4*sp.sin(th)/N)
