"""Independent QASM2 parser and density-matrix simulator for bundled circuits.
Simulated hardware-like noise only, not measurements or a device-specific noise model.
After each 1q or CX gate apply independent local depolarization and amplitude damping;
readout bit flips are then applied to measured probabilities.
"""
import json,re
from pathlib import Path
import numpy as np
from device_validation import N,P,SHOTS,OUT,one,cx,program
X=np.array([[0,1],[1,0]],complex);Y=np.array([[0,-1j],[1j,0]],complex);Z=np.diag([1,-1]);I=np.eye(2);H=np.array([[1,1],[1,-1]])/np.sqrt(2)

def parse(qasm):
    gates=[]
    for line in qasm.splitlines():
        if line.startswith(('OPENQASM','include','qreg','creg','measure')):continue
        m=re.fullmatch(r'(x|h|rx|rz|u1|cx)(?:\(([^)]+)\))? q\[(\d+)\](?:,q\[(\d+)\])?;',line)
        if not m:raise ValueError(line)
        op,a,i,j=m.groups();i=int(i);j=None if j is None else int(j)
        if op=='cx':gates.append((cx(i,j),(i,j)));continue
        if op=='x':A=X
        elif op=='h':A=H
        else:
            a=float(a);A=np.diag([1,np.exp(1j*a)]) if op=='u1' else np.cos(a/2)*I-1j*np.sin(a/2)*(X if op=='rx' else Z)
        gates.append((one(A,i),(i,)))
    return gates

def simulate(gates,p1,p2,damping):
    rho=np.zeros((16,16),complex);rho[0,0]=1
    pauli={i:[one(A,i) for A in (X,Y,Z)] for i in range(N)}
    K={i:[one(np.diag([1,np.sqrt(1-damping)]),i),one(np.array([[0,np.sqrt(damping)],[0,0]]),i)] for i in range(N)}
    for U,qs in gates:
        rho=U@rho@U.conj().T;p=p1 if len(qs)==1 else p2
        for i in qs:
            if p:rho=(1-p)*rho+p/3*sum(A@rho@A.conj().T for A in pauli[i])
            if damping:rho=sum(A@rho@A.conj().T for A in K[i])
    assert abs(np.trace(rho)-1)<1e-9 and np.linalg.eigvalsh(rho)[0]>-1e-9
    a=np.maximum(np.diag(rho).real,0);return a/a.sum()

def run():
    ids=[(a,b) for a in range(P) for b in range(P)];rng=np.random.default_rng(6122026);labels=[format(k,'04b') for k in range(16)];idx=2**np.arange(N);occup=((np.arange(16)[:,None]>>np.arange(N))&1).astype(float)
    parsed=[];Us=[];err=[]
    for a,b in ids:
        q,U,psi=program(a,b);g=parse((OUT/f'mask_{a}_{b}.qasm').read_text());parsed.append(g);Us.append(U[np.ix_(idx,idx)]);err.append(np.max(abs(simulate(g,0,0,0)-abs(U@psi)**2)))
    assert max(err)<1e-10
    from vertex_cycle import OMEGA
    E=[(0,1),(1,2),(2,3)];rho=np.outer(psi[idx],psi[idx].conj());truth=np.array([rho[i,j] for i,j in E]);u=Us[0];c=np.array([u[:,i]*u[:,j].conj() for i,j in E]).T;mask=np.exp(2j*np.pi*np.array([[(a*(i-j)+b*(i*i-j*j))%P for i,j in E] for a,b in ids])/P);w=c.conj().T/np.sum(abs(c)**2,axis=0)[:,None]
    def reconstruct(q):return np.sum(w*(mask.conj().T@q/len(ids)),axis=1)
    rows=[]
    for name,p1,p2,ad,ro in [('noiseless',0,0,0,0),('low',.0001,.0005,.00005,.01),('moderate',.0005,.002,.0002,.02),('high',.001,.005,.0005,.03)]:
        M=np.array([[ro**((i^j).bit_count())*(1-ro)**(N-(i^j).bit_count()) for j in range(16)] for i in range(16)]);prob=np.array([simulate(g,p1,p2,ad)@M for g in parsed]);q=prob@occup;est=reconstruct(q);rm=[]
        for _ in range(100):
            cnt=np.array([rng.multinomial(SHOTS,a) for a in prob]);z=reconstruct(cnt@occup/SHOTS);rm.append(float(100*np.linalg.norm(z-truth)/np.linalg.norm(truth)))
        rows.append({'scenario':name,'p1':p1,'p2_per_qubit':p2,'amplitude_damping_per_gate_qubit':ad,'readout_flip':ro,'shots':SHOTS*len(ids),'bias_pct':float(100*np.linalg.norm(est-truth)/np.linalg.norm(truth)),'mean_relative_rmse_pct':float(np.mean(rm)),'std_relative_rmse_pct':float(np.std(rm,ddof=1)),'mean_single_excitation_prob':float(prob[:,idx].sum(axis=1).mean())});print(rows[-1],flush=True)
    Path('results/device_noise_validation.json').write_text(json.dumps({'source':'independent QASM interpreter; simulated only','independent_noiseless_probability_max_error':float(max(err)),'repetitions':100,'records':rows},indent=2))
if __name__=='__main__':run()
