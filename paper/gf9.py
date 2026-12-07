import numpy as np
els=[(a,b) for a in range(3) for b in range(3)]
def mul(x,y): a,b=x;c,d=y; return ((a*c-b*d)%3,(a*d+b*c)%3)
def add(x,y): return ((x[0]+y[0])%3,(x[1]+y[1])%3)
def tr(x): return (2*x[0])%3
# check additive characters: orthogonality of (alpha,beta) code separates ordered pairs
lab=lambda c: els[c]
def masks_gf9(c):
    M=[]
    for al in els:
        for be in els:
            M.append([np.exp(2j*np.pi*tr(add(mul(al,lab(cv)),mul(be,mul(lab(cv),lab(cv)))))/3) for cv in c])
    return np.array(M)
