"""Exact adjacent complex Givens synthesis in the one-excitation subspace.
Replaces Trotter evolution with <= N(N-1)/2 pair rotations. Hardware-like noise
benchmark is a simulation, using the same error parameters and shots for both designs.
"""
from pathlib import Path
import json
import numpy as np
from scipy.linalg import expm
from device_validation import N,P,T,SHOTS,OUT,program
from device_noise_validation import parse,simulate

def qline(name,i,angle=None,j=None):return name+(f'({angle:.17g})' if angle is not None else '')+f' q[{i}]'+(f',q[{j}]' if j is not None else '')+';'
def pair(i,j,t):
    out=[]
    for ax in ('x','y'):
        for k in (i,j):out.append(qline('h' if ax=='x' else 'rx',k,None if ax=='x' else -np.pi/2))
        out.extend([qline('cx',i,j=j),qline('rz',j,-t),qline('cx',i,j=j)])
        for k in (i,j):out.append(qline('h' if ax=='x' else 'rx',k,None if ax=='x' else np.pi/2))
    return out

def decompose(U):
    A=U.copy();n=len(A);rot=[]
    for j in range(n-1):
        for i in range(n-1,j,-1):
            a,b=A[i-1,j],A[i,j];r=np.hypot(abs(a),abs(b))
            if abs(b)<1e-14:continue
            c=abs(a)/r;s=1+0j if abs(a)<1e-14 else c*np.conj(b/a)
            G=np.array([[c,s],[-s.conjugate(),c]])
            A[[i-1,i]]=G@A[[i-1,i]];rot.append((i-1,i,c,s))
    assert np.max(abs(A-np.diag(np.diag(A))))<1e-12
    lines=[qline('u1',i,np.angle(A[i,i])) for i in range(n)]
    for i,j,c,s in reversed(rot):
        theta=np.arctan2(abs(s),c);delta=np.angle(-s)-np.pi/2
        lines.append(qline('u1',i,-delta));lines+=pair(i,j,theta);lines.append(qline('u1',i,delta))
    return lines,len(rot)

def run():
    ids=[(a,b) for a in range(P) for b in range(P)];idx=2**np.arange(N);occ=((np.arange(16)[:,None]>>np.arange(N))&1).astype(float);E=[(0,1),(1,2),(2,3)]
    A=np.diag(np.ones(N-1),1)+np.diag(np.ones(N-1),-1);U=expm(1j*T*A);evo,nrot=decompose(U);assert nrot<=N*(N-1)//2
    path=Path('device_compact');path.mkdir(exist_ok=True);old=[];new=[];mask=np.exp(2j*np.pi*np.array([[(a*(i-j)+b*(i*i-j*j))%P for i,j in E] for a,b in ids])/P)
    for a,b in ids:
        q,V,psi=program(a,b);lines=q.splitlines();start=next(i for i,l in enumerate(lines) if l.startswith('u1'));base=lines[:start]+[qline('u1',v,2*np.pi*((a*v+b*v*v)%P)/P) for v in range(N)];text='\n'.join(base+evo+['measure q -> c;'])+'\n';(path/f'mask_{a}_{b}.qasm').write_text(text);g=parse(text);old.append(parse(q));new.append(g)
        # Independently reconstruct compact evolution matrix on the single-excitation subspace.
        em=np.eye(16,dtype=complex)
        for W,_ in parse('\n'.join(evo)):em=W@em
        assert np.max(abs(em[np.ix_(idx,idx)]-U))<1e-12
    truth=np.array([psi[idx[i]]*psi[idx[j]].conj() for i,j in E]);V=program(0,0)[1][np.ix_(idx,idx)];rng=np.random.default_rng(8122026);rows=[]
    for name,gates,F in [('original_trotter',old,V),('compact_exact',new,U)]:
        c=np.array([F[:,i]*F[:,j].conj() for i,j in E]).T;w=c.conj().T/np.sum(abs(c)**2,axis=0)[:,None]
        def est(q):return np.sum(w*(mask.conj().T@q/len(ids)),axis=1)
        for scenario,p1,p2,ad,ro in [('ideal',0,0,0,0),('low',.0001,.0005,.00005,.01),('moderate',.0005,.002,.0002,.02),('high',.001,.005,.0005,.03)]:
            M=np.array([[ro**((i^j).bit_count())*(1-ro)**(N-(i^j).bit_count()) for j in range(16)] for i in range(16)]);probs=np.array([simulate(g,p1,p2,ad)@M for g in gates]);bias=100*np.linalg.norm(est(probs@occ)-truth)/np.linalg.norm(truth)
            if scenario=='ideal':assert bias<1e-8
            vals=[]
            for _ in range(100):
                counts=np.array([rng.multinomial(SHOTS,p) for p in probs]);vals.append(float(100*np.linalg.norm(est(counts@occ/SHOTS)-truth)/np.linalg.norm(truth)))
            d={'design':name,'scenario':scenario,'settings':len(ids),'shots':len(ids)*SHOTS,'gates_per_circuit':len(gates[0]),'cx_per_circuit':sum(len(qs)==2 for _,qs in gates[0]),'bias_pct':float(bias),'mean_rmse_pct':float(np.mean(vals)),'sd_rmse_pct':float(np.std(vals,ddof=1)),'single_excitation_probability':float(probs[:,idx].sum(axis=1).mean())};rows.append(d);print(d,flush=True)
    Path('results/compact_device.json').write_text(json.dumps({'source':'simulation only; identical error parameters and shots','givens_rotations':nrot,'records':rows},indent=2))
    (path/'README.md').write_text('Exact one-excitation Givens circuits; simulated only. These replace the Trotter evolution and use the same preparation and phase masks. See compact_device.py and results/compact_device.json. Do not use the old Trotter calibration to evaluate these circuits.\n')
if __name__=='__main__':run()
