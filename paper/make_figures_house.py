import json, os, numpy as np, matplotlib, csv; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Circle
from scipy.linalg import expm
from math import factorial, ceil
HERE=os.path.dirname(os.path.abspath(__file__)); OUT=os.environ.get('QFP_FIGS',os.path.join(HERE,'figures_house'))+'/'; os.makedirs(OUT,exist_ok=True)
B,O,G,GR='#4C72B0','#C44E52','#55A868','#8a8a8a'; K='#000000'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7.5,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':K,
 'axes.labelcolor':K,'xtick.color':K,'ytick.color':K,'text.color':K,'axes.grid':True,'grid.color':'#e6e6e6','grid.linewidth':0.5,'lines.linewidth':1.6,'axes.titlesize':7.5,'legend.fontsize':6.5})

plt.rcParams.update({'font.family':['Times New Roman','STIXGeneral','DejaVu Serif'],'mathtext.fontset':'stix','axes.grid':False,
 'font.size':7,'axes.titlesize':7,'axes.labelsize':7,'xtick.labelsize':6.5,'ytick.labelsize':6.5,'legend.fontsize':6.3,'legend.frameon':False,'savefig.bbox':'standard','lines.linewidth':1.4})
_TITLES=iter(['First-order invisibility', 'Third-order reappearance', 'Persistent current and one kick', 'Light cone under diagonal control', 'Complete graphs', 'Proof status by arboricity and degree', 'Graphs with exact certificates', 'Phase-mask settings', 'Error components, chain of 70 sites', 'Worst-case leakage bounds', 'Locality radius', 'Error against copies', 'Chain of 70 sites', 'Square 8 × 8 lattice', 'Circuit compilation', 'Calibration copies', 'Shared calibration'])
def lab(ax,s): getattr(ax,'set_title')('('+s+') '+next(_TITLES),loc='left',fontsize=7,pad=5)
def _st(ax,*a,**k): pass
def _noop(*a,**k): pass

def save(fig,name): fig.tight_layout(); fig.savefig(OUT+name+'.png',dpi=600);  plt.close(fig)
J=lambda f: json.load(open(os.path.join(HERE,f)))
# ------------------------------------------------ Fig 1
fig,axs=plt.subplots(2,2,figsize=(5.7,4.3)); axs=axs.ravel()
ax=axs[0]; ax.set_aspect('equal'); ax.axis('off'); lab(ax,'a')
n=6; ang=np.pi/2+2*np.pi*np.arange(n)/n; P=np.c_[np.cos(ang),np.sin(ang)]
for i in range(n):
    a,b=P[i],P[(i+1)%n]; ax.plot(*zip(a,b),color=GR,lw=1,zorder=1); m=(a+b)/2; d=(b-a)/np.linalg.norm(b-a)*.18
    ax.add_patch(FancyArrowPatch(m-d,m+d,arrowstyle='-|>',mutation_scale=8,color=O,lw=1.4,zorder=3))
for i in range(n): ax.add_patch(Circle(P[i],.14,fc='white',ec=B,lw=1.4,zorder=4))
ax.text(0,.1,'J ∈ ker B',ha='center',fontsize=7); ax.text(0,-.2,'ṗ = BJ = 0',ha='center',fontsize=7)
ax.text(0,-1.5,'invisible at first order only',ha='center',fontsize=6.4); ax.set_xlim(-1.4,1.4); ax.set_ylim(-1.65,1.3)
ax=axs[1]; lab(ax,'b')
H=np.array([[0,1,1],[1,1,1],[1,1,3]],float); A=np.array([[0,1,-1],[-1,0,1],[1,-1,0]]); rho=np.eye(3)/3+.1j*A
ts=np.logspace(-2,-0.3,60); w,V=np.linalg.eigh(H)
for i,c in zip(range(3),[B,O,G]):
    dev=[abs(np.real((V@np.diag(np.exp(-1j*w*t))@V.T@rho@V@np.diag(np.exp(1j*w*t))@V.T)[i,i])-1/3) for t in ts]
    ax.loglog(ts,dev,color=c,label=f'site {i}')
ax.loglog(ts,0.47*ts**3,'--',color=K,lw=1); ax.text(0.02,4e-6,'∝ t³',fontsize=7)
ax.set_xlabel('time t'); ax.set_ylabel(r'$|p_i(t)-p_i(0)|$'); ax.legend(frameon=False,loc='lower right')
ax=axs[2]; lab(ax,'c')
N=6; v=lambda k: np.exp(2j*np.pi*k*np.arange(N)/N)/np.sqrt(N); X=np.outer(v(1),v(1).conj())-np.outer(v(-1),v(-1).conj())
Hr=np.zeros((N,N));
for i in range(N): Hr[i,(i+1)%N]=Hr[(i+1)%N,i]=1
E,Vr=np.linalg.eigh(Hr); kick=np.diag(np.exp(-1j*np.array([0,.9,0,0,0,0]))); tt=np.linspace(0,5,200)
for XX,c,l in [(X,GR,'no control'),(kick@X@kick.conj().T,B,'after one-site kick')]:
    s=[np.real(np.diag(Vr@np.diag(np.exp(-1j*E*t))@Vr.conj().T@XX@Vr@np.diag(np.exp(1j*E*t))@Vr.conj().T))[0] for t in tt]
    ax.plot(tt,s,color=c,label=l)
ax.set_xlabel('time t'); ax.set_ylabel('population signal, site 0'); ax.legend(frameon=False,loc='upper right'); ax.set_ylim(-.35,.45)
ax=axs[3]; lab(ax,'d')
rng=np.random.default_rng(3); n=9; T=np.zeros((n,n),complex)
for i in range(n-1): h=rng.normal()+1j*rng.normal(); T[i,i+1]=h; T[i+1,i]=np.conj(h)
nT=np.linalg.norm(T,2); U=np.eye(n,dtype=complex); tgrid=[];vals={2:[],4:[],6:[]}; dt=.02; t=0
f=lambda r,x: sum(x**k/factorial(k) for k in range(r,r+60))
for step in range(120):
    U=expm(-1j*dt*(T+np.diag(rng.normal(scale=5,size=n))))@U; t+=dt; tgrid.append(t)
    for d in vals: vals[d].append(abs(U[0,d]))
for (d,c) in zip(vals,[B,O,G]):
    ax.semilogy(tgrid,vals[d],color=c,label=f'd = {d}'); ax.semilogy(tgrid,[min(1,f(d,nT*x)) for x in tgrid],'--',color=c,lw=1)
ax.set_xlabel('time t'); ax.set_ylabel(r'$|U_{0d}(t)|$'); ax.legend(frameon=False,loc='lower right'); ax.set_ylim(1e-9,2)
save(fig,'Fig1')
# ------------------------------------------------ Fig 2
fig=plt.figure(figsize=(5.7,4.5)); _gs=fig.add_gridspec(2,2); axs=[fig.add_subplot(_gs[0,0]),fig.add_subplot(_gs[0,1]),fig.add_subplot(_gs[1,:])]
ax=axs[0]; lab(ax,'a'); Ns=np.arange(2,15)
ax.plot(Ns,Ns-1,'o-',color=O,ms=3); ax.plot(Ns,[ceil(n/2) for n in Ns],'s-',color=B,ms=3)
ax.text(13.6,12.3,'linearized, N − 1',ha='right',fontsize=6.4); ax.text(14.2,7.8,'finite kicks, ⌈N/2⌉',ha='right',fontsize=6.4)
ax.set_xlabel(r'$N$ (complete graph $K_N$)'); ax.set_ylabel('profiles for real coherences')
ax=axs[1]; lab(ax,'b'); _noop(False)
amax,Dmax=5,9
for a in range(1,amax+1):
    for D in range(2,Dmax+1):
        if D<max(2*a-2,a): continue
        dark=(a==1) or (a==2 and D<=3) or (a==3 and D==4)
        ax.add_patch(plt.Rectangle((D-.45,a-.45),.9,.9,color=B if dark else '#d9d9d9',ec='white'))
ax.set_xlim(1.5,Dmax+.5); ax.set_ylim(.5,amax+.5); ax.set_xlabel('maximum degree Δ'); ax.set_ylabel('arboricity a')
ax.set_xticks(range(2,Dmax+1)); ax.set_yticks(range(1,amax+1))
ax.text(2.0,4.6,'blue: conjecture proved\nfor every graph in the cell\ngrey: open in general',fontsize=6.4,va='center')
ax=axs[2]; lab(ax,'c')
fam=['N ≤ 7 atlas','N = 8–14','cubic ≤ 100','q > a, 16–48','other (v2)','4-regular & Δ=4 (new)','open classes (new)','bootstrap proofs (new)']; cnt=[995,140,43,52,24,14,19,333]
cols=[GR]*5+[B,O,G]; y=np.arange(len(fam))[::-1]
ax.barh(y,cnt,color=cols,height=.6); ax.set_yticks(y); ax.set_yticklabels(fam,fontsize=6); ax.set_xscale('log'); _noop(axis='y',visible=False)
for yy,v in zip(y,cnt): ax.text(v*1.12,yy,str(v),va='center',fontsize=6)
ax.set_xlim(8,4000); ax.set_xlabel('graphs with exact certificates')
save(fig,'Fig2')
# ------------------------------------------------ Fig 3
pb=J('physical_benchmarks.json'); st=J('settings_tradeoff.json')
fig,axs=plt.subplots(2,2,figsize=(5.7,4.3)); axs=axs.ravel()
ax=axs[0]; lab(ax,'a')
names=['chain, L = 2','chain, L = 3','ring 70, greedy','ring 70, optimal','square, prime 11','square, field F9','full FFPC, N = 70']; vals=[9,25,49,25,121,81,5041]; cc=[B,B,GR,B,GR,B,O]
yy=np.arange(len(vals))[::-1]; ax.barh(yy,vals,color=cc,height=.65); ax.set_xscale('log'); ax.set_yticks(yy); ax.set_yticklabels(names,fontsize=6.4); _noop(axis='y',visible=False)
for i,v in zip(yy,vals): ax.text(v*1.15,i,str(v),va='center',fontsize=6.4)
ax.set_xlabel('phase-mask settings'); ax.set_xlim(5,4e4)
ax=axs[1]; lab(ax,'b'); c0=[c for c in pb['cases'] if c['graph']=='Path-70'][0]; sp=c0['methods']['SparseFFPC']['families']
fk=['A thermal beta=2, boosted','B Slater ground state, phase-imprinted','C Haar-random Slater (dense long range)','D disordered ground state W=8','R archived synthetic generator']
short=['therm.','Slater','Haar','dis.','synth.']
x=np.arange(len(fk)); w=.26
for k,(key,c,l) in enumerate([('noise_rel_pct',B,'shot noise'),('leak_rel_pct',O,'leakage'),('ridge_rel_pct',G,'ridge bias')]):
    ax.bar(x+(k-1)*w,[max(sp[f][1][key],1e-3) for f in fk],w*.95,color=c,label=l)
ax.set_yscale('log'); ax.set_xticks(x); ax.set_xticklabels(short,fontsize=6.4,rotation=35); ax.set_ylabel('relative error component (%)'); ax.legend(frameon=False,fontsize=6.4,loc='upper left'); _noop(axis='x',visible=False); ax.set_ylim(1e-3,300)
ax=axs[2]; lab(ax,'c'); cj=J('certified.json')
labs=['Sparse\nFFPC','A-opt','D-opt','leak-\nopt']; xx=np.arange(4); w=.38
for k,(case,c_) in enumerate(zip(cj['cases'],[B,O])):
    ax.bar(xx+(k-.5)*w,[d['worst_case_leakage_norm_bound'] for d in case['designs']],w*.92,color=c_,label={'Path-70':'chain 70','Square-8x8':'square 8×8'}[case['graph']])
ax.set_yscale('log'); ax.set_xticks(xx); ax.set_xticklabels(labs,fontsize=6.4); ax.set_ylabel('worst-case leakage, all 0 ⪯ C ⪯ 1'); ax.legend(frameon=False,fontsize=6.4,loc='upper left'); _noop(axis='x',visible=False); ax.set_ylim(5e-3,3)
meths=list(c0['methods'])
ax=axs[3]; lab(ax,'d')
S=[r['settings'] for r in st]; Ls=[r['L'] for r in st]
for f,c,l in [('R archived synthetic generator',B,'synthetic'),('B Slater ground state, phase-imprinted',G,'Slater'),('C Haar-random Slater (dense long range)',O,'Haar Slater')]:
    ax.plot(Ls,[r[f]['rel10k'] for r in st],'o-',color=c,ms=3,label=l)
ax.set_yscale('log'); ax.set_xlabel('locality radius L'); ax.set_ylabel('relative error at 10⁴ copies (%)'); ax.legend(frameon=False,fontsize=6.4)
for L_,s_ in zip(Ls,S): ax.text(L_,2.3,str(s_),ha='center',fontsize=6.4)
ax.text(3.5,1.75,'settings',ha='center',fontsize=6.4); ax.set_ylim(1.6,80); ax.set_yticks([2,5,10,20,50]); ax.set_yticklabels(['2','5','10','20','50']); ax.minorticks_off()
save(fig,'Fig3')
# ------------------------------------------------ Fig 4
fig=plt.figure(figsize=(5.7,4.7)); _gs=fig.add_gridspec(2,2,height_ratios=[0.85,1]); axs=[fig.add_subplot(_gs[0,:]),fig.add_subplot(_gs[1,0]),fig.add_subplot(_gs[1,1])]
mcol={meths[0]:B,meths[1]:GR,meths[2]:O}; mlab={meths[0]:'SparseFFPC',meths[1]:'random local phases',meths[2]:'random global control'}
ax=axs[0]; lab(ax,'a')
for m in meths:
    r=c0['methods'][m]['families']['B Slater ground state, phase-imprinted']; ax.loglog([x['copies'] for x in r],[x['rel_rmse_pct'] for x in r],'o-',color=mcol[m],ms=3,label=mlab[m])
ax.set_xlabel('total copies'); ax.set_ylabel('relative error (%)'); ax.set_yticks([2,3,5,10,20]); ax.set_yticklabels(['2','3','5','10','20']); ax.minorticks_off(); ax.legend(frameon=False,fontsize=6.4); _st(ax,'chain 70, phase-imprinted Slater',fontsize=6.4)
for ax,gname,title,lb in [(axs[1],'Path-70','chain 70, 10⁴ copies','b'),(axs[2],'Square-8x8','square 8×8, 10⁴ copies','c')]:
    lab(ax,lb); cg=[c for c in pb['cases'] if c['graph']==gname][0]
    fk2=['A thermal beta=0.5, boosted','A thermal beta=10, boosted','B Slater ground state, phase-imprinted','C Haar-random Slater (dense long range)','C long-range dimers mixed with local thermal','D disordered ground state W=1','D disordered ground state W=8','F weak coherence (thermal beta=0.1, boosted)']
    sh=['thermal β=0.5','thermal β=10','Slater','Haar Slater','long-range dimers','disorder W=1','disorder W=8','weak coherence']
    y=np.arange(len(fk2))[::-1]; w=.26
    for k,m in enumerate(meths):
        ax.barh(y+(1-k)*w,[cg['methods'][m]['families'][f][1]['rel_rmse_pct'] for f in fk2],w*.95,color=mcol[m])
    ax.set_yticks(y); ax.set_yticklabels(sh,fontsize=6.4); ax.set_xscale('log'); ax.set_xticks([3,10,30,100]); ax.set_xticklabels(['3','10','30','100']); ax.minorticks_off(); ax.set_xlabel('relative error (%)'); _st(ax,title,fontsize=6.4); _noop(axis='y',visible=False)
save(fig,'Fig4')
# ------------------------------------------------ Fig 5
cal=J('calibration_study.json')['records']; R=os.path.join(HERE,'results_v2')
comp=list(csv.DictReader(open(os.path.join(R,'compact_device.csv'))))
fig,axs=plt.subplots(1,3,figsize=(5.7,2.6))
ax=axs[0]; lab(ax,'a'); sc=['ideal','low','moderate','high']; x=np.arange(4); w=.36
for j,(d,c,l) in enumerate([('original_trotter',O,'Trotter (607 gates, 172 CX)'),('compact_exact',B,'compact (147 gates, 36 CX)')]):
    mm=[float(r['mean_rmse_pct']) for s in sc for r in comp if r['design']==d and r['scenario']==s]; sd=[float(r['sd_rmse_pct']) for s in sc for r in comp if r['design']==d and r['scenario']==s]
    ax.bar(x+(j-.5)*w,mm,w*.92,yerr=sd,color=c,label=l,error_kw={'lw':.7,'ecolor':K})
ax.set_xticks(x); ax.set_xticklabels(['ideal','low','mod.','high']); ax.set_ylabel('mean edge error (%)'); ax.set_ylim(0,105); ax.legend(frameon=False,fontsize=6.4,loc='upper left'); _noop(axis='x',visible=False)
ax=axs[1]; lab(ax,'b')
for rec,c in zip(cal,[G,B,O]):
    cs=[1e5,4e5,1.6e6]; e=[rec[f'cal_{k}_per_state_mask']['error'][0] for k in (250,1000,4000)]
    ax.semilogx(cs,e,'o-',color=c,ms=3,label=rec['noise']); ax.axhline(rec['uncal_exact_probabilities'][0],color=c,ls='--',lw=1)
ax.set_xlabel('calibration copies'); ax.set_ylabel('edge error (%)'); ax.legend(frameon=False,fontsize=6.4,title='noise',title_fontsize=6.4); None
ax=axs[2]; lab(ax,'c'); M=np.logspace(0,3,40)
for cs,c in [(1e5,G),(4e5,B),(1.6e6,O)]: ax.loglog(M,5e4+cs/M,color=c,label=f'{cs/1e6:g}M calibration')
ax.axhline(5e4,color=K,ls=':',lw=1); ax.text(1.2,5.6e4,'measurement only (5×10⁴)',fontsize=6.4)
ax.set_xlabel('states per calibration, M'); ax.set_ylabel('effective copies per state'); ax.legend(frameon=False,fontsize=6.4)
save(fig,'Fig5')
print('figures written to',OUT)
