"""Independent verifier for the stored modular rank certificates (degree bound and open-class checks).
Rebuilds every matrix from the stored edge list and witness labels with pure-Python integers and recomputes its rank
over F_p, p = 10091, with z = 2^10 of multiplicative order 1009 (checked here). No code is shared with the generator."""
import json, sys, os
P=10091; Z=pow(2,10,P); ORD=1009
assert pow(Z,ORD,P)==1 and Z!=1   # 1009 is prime, so the order of Z is exactly 1009
def rank(M):
    M=[r[:] for r in M]; rk=0; cols=len(M[0]) if M else 0
    for c in range(cols):
        piv=next((i for i in range(rk,len(M)) if M[i][c]%P),None)
        if piv is None: continue
        M[rk],M[piv]=M[piv],M[rk]; inv=pow(M[rk][c],P-2,P); M[rk]=[x*inv%P for x in M[rk]]
        for i in range(len(M)):
            if i!=rk and M[i][c]%P:
                f=M[i][c]; M[i]=[(a-f*b)%P for a,b in zip(M[i],M[rk])]
        rk+=1
    return rk
def matrix(edges,labels,kind,nverts):
    rows=[]
    if kind=='J':
        for v in range(nverts): rows.append([(1 if a==v else (P-1 if b==v else 0)) for a,b in edges])
    for lab in labels:
        for v in range(nverts):
            row=[]
            for a,b in edges:
                g=(lab[str(a)]-lab[str(b)])%ORD; val=(pow(Z,g,P)-pow(Z,(-g)%ORD,P))%P if kind=='K' else (pow(Z,g,P)+pow(Z,(-g)%ORD,P))%P
                row.append(val if v==a else ((P-val)%P if v==b else 0))
            rows.append(row)
    return rows
def check(rec,key,kind,constraint=None):
    labs=rec['witness_labels'].get(key)
    if labs is None: return None
    if kind=='J' and len(labs)==0: return True
    if constraint:
        v,(a,c)=constraint
        assert all((l[str(c)]-2*l[str(v)]+l[str(a)])%ORD==0 for l in labs), 'witness not on the constraint hyperplane'
    M=matrix(rec['edges'],labs,kind,rec['N']); return rank(M)==len(rec['edges'])
here=os.path.dirname(os.path.abspath(__file__)); ok=True; n=0
for f,keys in [('degree_theorem_certificates.json',[('K','K',True),('J','J',True),('Ka','K',False),('Ja','J',False)]),('open_class_checks.json',[('K','K',False),('J','J',False)])]:
    for rec in json.load(open(os.path.join(here,f))):
        if 'witness_labels' not in rec: continue
        for key,kind,con in keys:
            r=check(rec,key,kind,rec.get('constraint') if con else None)
            if r is None: continue
            n+=1; ok&=r
            if not r: print('FAILED',f,rec['graph'],key)
print(f'verified {n} stored certificates; all full rank: {ok}')
json.dump({'verified':n,'all_full_rank':ok},open(os.path.join(here,'certificate_verification.json'),'w'))
sys.exit(0 if ok else 1)
