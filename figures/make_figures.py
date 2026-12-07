import numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, csv
from scipy.linalg import expm
from math import factorial, ceil
from matplotlib.patches import FancyArrowPatch, Circle
B,O,G='#257de0','#f47230','#00b894'; INK='#222'; MUT='#777'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,'axes.spines.right':False,
 'axes.edgecolor':MUT,'axes.labelcolor':INK,'xtick.color':MUT,'ytick.color':MUT,'axes.grid':True,'grid.color':'#e6e6e6','grid.linewidth':0.6,'lines.linewidth':2})
import os; R=os.environ.get('QFP_RESULTS',os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','run_logs','npj_verification'))+'/'
def lab(ax,s): ax.text(-0.14,1.04,s,transform=ax.transAxes,fontsize=10,fontweight='bold',va='bottom')
out=os.path.dirname(os.path.abspath(__file__))+'/'
# ---- Fig 1
fig,axs=plt.subplots(1,2,figsize=(7.0,3.0))
ax=axs[0]; ax.set_aspect('equal'); ax.axis('off'); lab(ax,'a')
n=6; ang=np.pi/2+2*np.pi*np.arange(n)/n; P=np.c_[np.cos(ang),np.sin(ang)]
for i in range(n):
    a,b=P[i],P[(i+1)%n]; ax.plot(*zip(a,b),color=MUT,lw=1.2,zorder=1)
    m=(a+b)/2; d=(b-a)/np.linalg.norm(b-a)*0.18
    ax.add_patch(FancyArrowPatch(m-d,m+d,arrowstyle='-|>',mutation_scale=10,color=O,lw=1.8,zorder=3))
for i in range(n):
    ax.add_patch(Circle(P[i],0.13,fc='white',ec=B,lw=1.8,zorder=4)); ax.text(*P[i],str(i),ha='center',va='center',fontsize=7,zorder=5)
ax.text(0,0.08,'J ∈ ker B',ha='center',fontsize=8,color=INK); ax.text(0,-0.18,'ṗ = BJ = 0',ha='center',fontsize=8,color=INK)
ax.text(0,-1.45,'circulating current: every population unchanged',ha='center',fontsize=7,color=MUT)
ax.set_xlim(-1.5,1.5); ax.set_ylim(-1.6,1.35)
ax=axs[1]; ax.axis('off'); lab(ax,'b')
xs={'k':0,'v1':1,'i':2,'u1':3,'u2':4,'l':5}
for name,x in xs.items():
    ax.add_patch(Circle((x,0),0.17,fc='white',ec=B if name in('k','i','l') else MUT,lw=1.6,zorder=4))
    ax.text(x,0,name if name in('k','i','l') else '',ha='center',va='center',fontsize=8,zorder=5)
ax.plot([0,5],[0,0],color=MUT,lw=1,zorder=1)
ax.add_patch(FancyArrowPatch((0,0.25),(2,0.25),connectionstyle='arc3,rad=-0.45',arrowstyle='-|>',mutation_scale=10,color=B,lw=1.8))
ax.text(1,-0.6,'ket walk k → i',ha='center',color=INK,fontsize=7)
ax.add_patch(FancyArrowPatch((2,-0.25),(5,-0.25),connectionstyle='arc3,rad=0.4',arrowstyle='-|>',mutation_scale=10,color=G,lw=1.8))
ax.text(3.5,-1.25,'bra walk i → l',ha='center',color=INK,fontsize=7)
ax.add_patch(FancyArrowPatch((5,0.25),(0,0.25),connectionstyle='arc3,rad=0.62',arrowstyle='-',color=O,lw=1.4,linestyle=(0,(3,2))))
ax.text(2.5,2.15,'chord ρ_lk',ha='center',color=INK,fontsize=7)
ax.text(2.5,-1.85,'first visible at order r = d(k,i) + d(i,l) = 2 + 3',ha='center',fontsize=7,color=MUT)
ax.set_xlim(-0.6,5.6); ax.set_ylim(-2.1,2.6)
fig.tight_layout(); fig.savefig(out+'fig1.png',dpi=300); plt.close()
# ---- Fig 2
N=7; H=np.diag(np.ones(N-1),1); H=H+H.T; x_of=lambda t:2*t
def f(r,x): return sum(x**n/factorial(n) for n in range(r,r+60))
ts=np.logspace(-2,0.3,120); i=3
fig,ax=plt.subplots(figsize=(3.4,2.8))
for (k,l),c in zip([(2,4),(1,5),(0,6)],[B,O,G]):
    r=abs(k-i)+abs(i-l)
    ex=[abs(expm(-1j*t*H)[i,k]*expm(-1j*t*H)[i,l]) for t in ts]
    bd=[min(1,f(abs(k-i),x_of(t))*f(abs(i-l),x_of(t))) for t in ts]
    ax.loglog(ts,ex,color=c); ax.loglog(ts,bd,color=c,ls='--',lw=1.3)
    ax.text(ts[18],ex[18]*0.25,f'r = {r}',color=INK,fontsize=7)
ax.set_xlabel('time t (ħ / hopping)'); ax.set_ylabel('sensitivity |U_ik U_il|'); ax.set_ylim(1e-14,2)
ax.plot([],[],color=MUT,label='exact'); ax.plot([],[],color=MUT,ls='--',lw=1.3,label='bound'); ax.legend(frameon=False,loc='lower right')
fig.tight_layout(); fig.savefig(out+'fig2.png',dpi=300); plt.close()
# ---- Fig 3
fig,axs=plt.subplots(1,2,figsize=(7.0,2.8))
ax=axs[0]; lab(ax,'a'); Ns=np.arange(2,15)
ax.plot(Ns,Ns-1,'o-',color=O,ms=4); ax.plot(Ns,[ceil(n/2) for n in Ns],'s-',color=B,ms=4)
ax.text(13.6,12.2,'linearized, N − 1',color=INK,fontsize=7,ha='right',va='bottom'); ax.text(14.2,7.7,'finite kicks, ⌈N/2⌉',color=INK,fontsize=7,ha='right',va='bottom')
ax.set_xlabel('N (complete graph K_N)'); ax.set_ylabel('profiles for real coherences')
ax=axs[1]; lab(ax,'b')
fam=['N ≤ 7 atlas','N = 8–14','cubic ≤ 100','q > a, 16–48','other']; cnt=[995,140,43,52,24]
ax.barh(fam[::-1],cnt[::-1],color=B,height=0.6); ax.set_xscale('log'); ax.grid(axis='y',visible=False)
for y,v in enumerate(cnt[::-1]): ax.text(v*1.1,y,str(v),va='center',fontsize=7,color=INK)
ax.set_xlabel('certified instances (all attain arboricity)'); ax.set_xlim(10,3000)
fig.tight_layout(); fig.savefig(out+'fig3.png',dpi=300); plt.close()
# ---- Fig 4
fig,axs=plt.subplots(1,3,figsize=(7.2,2.6))
ax=axs[0]; lab(ax,'a'); cp=[1e3,4e3,1e4,5e4]
ax.loglog(cp,[15.47,7.74,4.89,2.19],'o-',color=B,ms=4); ax.loglog(cp,[29.11,14.57,9.23,4.18],'s-',color=O,ms=4)
ax.text(7e4,2.19,'SparseFFPC',fontsize=7,va='center'); ax.text(7e4,4.18,'random',fontsize=7,va='center')
ax.set_xlim(7e2,6e5); ax.set_yticks([2,5,10,20,30]); ax.set_yticklabels(['2','5','10','20','30']); ax.minorticks_off(); ax.set_xlabel('total copies'); ax.set_ylabel('relative error (%)')
ax=axs[1]; lab(ax,'b'); rows=list(csv.DictReader(open(R+'local_replication.csv')))
for meth,c,m,nm in [('QFP-SparseFFPC',B,'o','SparseFFPC (25)'),('Kiser-local-400',O,'s','random (400)')]:
    pts=[(int(r['n']),float(r['relative_rmse_pct'])) for r in rows if r['method']==meth and r['copies']=='10000']
    ax.plot(*zip(*pts),m+'-',color=c,ms=4); ax.text(pts[-1][0]+5,pts[-1][1],nm,fontsize=7,va='center')
ax.set_xlim(10,175); ax.set_ylim(0,9); ax.set_xlabel('chain length N'); ax.set_ylabel('midpoint error (%)')
ax=axs[2]; lab(ax,'c'); rows=list(csv.DictReader(open(R+'compact_device.csv')))
sc=['ideal','low','moderate','high']; x=np.arange(4); w=0.36
for j,(d,c,nm) in enumerate([('original_trotter',O,'Trotter'),('compact_exact',B,'compact')]):
    m=[float(r['mean_rmse_pct']) for s in sc for r in rows if r['design']==d and r['scenario']==s]
    sd=[float(r['sd_rmse_pct']) for s in sc for r in rows if r['design']==d and r['scenario']==s]
    ax.bar(x+(j-0.5)*w,m,w*0.92,yerr=sd,color=c,label=nm,error_kw={'lw':0.8,'ecolor':INK})
ax.set_xticks(x); ax.set_xticklabels(['ideal','low','mod.','high']); ax.set_ylabel('mean edge error (%)'); ax.legend(frameon=False,loc='upper left'); ax.grid(axis='x',visible=False)
fig.tight_layout(); fig.savefig(out+'fig4.png',dpi=300); plt.close()
