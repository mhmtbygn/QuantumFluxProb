import sympy as sp
k,d=sp.symbols('kappa delta',real=True)
x,y=sp.symbols('x y',real=True)
for site in range(4):
    H=k*sp.Matrix([[0,1,0,1],[1,0,1,0],[0,1,0,-1],[1,0,-1,0]]); H[site,site]=d
    rho=sp.zeros(4); rho[0,2]=x+sp.I*y; rho[2,0]=x-sp.I*y
    P=sp.zeros(4);P[0,0]=1; X=P; out=[]
    for n in range(4): out.append(sp.expand(sp.I**n*(rho*X).trace())); X=H*X-X*H
    print("quench site",site, out)
