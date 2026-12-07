"""Figure 6: permanent invisibility and its removal by diagonal control (six-site minimal obstruction)."""
import os, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.environ.get('QFP_FIGS', os.path.join(HERE, 'figures_house')) + '/'; os.makedirs(OUT, exist_ok=True)
B, O, G, GR = '#4C72B0', '#C44E52', '#55A868', '#8a8a8a'; K = '#000000'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7.5, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': K,
                     'axes.labelcolor': K, 'xtick.color': K, 'ytick.color': K, 'text.color': K, 'axes.grid': True, 'grid.color': '#e6e6e6',
                     'grid.linewidth': 0.5, 'lines.linewidth': 1.6, 'axes.titlesize': 7.5, 'legend.fontsize': 6.5})

plt.rcParams.update({'font.family':['Times New Roman','STIXGeneral','DejaVu Serif'],'mathtext.fontset':'stix','axes.grid':False,
 'font.size':7,'axes.titlesize':7,'axes.labelsize':7,'xtick.labelsize':6.5,'ytick.labelsize':6.5,'legend.fontsize':6.3,'legend.frameon':False,'savefig.bbox':'standard','lines.linewidth':1.4})
_TITLES=iter(['Minimal six-site obstruction', 'Control on one site', 'Onset for a potential on site 1', 'Fragility under bond perturbations'])
def lab(ax,s): getattr(ax,'set_title')('('+s+') '+next(_TITLES),loc='left',fontsize=7,pad=5)
def _st(ax,*a,**k): pass
def _noop(*a,**k): pass

H6 = np.array([[0, 1, 1, 0, 0, 0], [1, 0, 0, 0, 1, -1], [1, 0, 0, 0, -1, 1], [0, 0, 0, 0, 1, 1], [0, 1, -1, 1, 0, 0], [0, -1, 1, 1, 0, 0]], float)
def prop(H, t): w, V = np.linalg.eigh(H); return (V * np.exp(-1j * w * t)) @ V.conj().T
def cnorm(H, t, i=0, j=3): U = prop(H, t); return float(np.linalg.norm(U[:, i] * U[:, j].conj()))
fig, axs = plt.subplots(2, 2, figsize=(5.7, 4.3)); axs = axs.ravel()
# a: graph
ax = axs[0]; ax.set_aspect('equal'); ax.axis('off'); lab(ax, 'a')
P = {0: (-1.55, 0), 1: (-0.5, 0.75), 2: (-0.5, -0.75), 4: (0.5, 0.75), 5: (0.5, -0.75), 3: (1.55, 0)}
ax.add_patch(Polygon([(-1.9, 0), (-0.35, 1.08), (-0.35, -1.08)], closed=True, fc=B, alpha=0.12, ec='none'))
ax.add_patch(Polygon([(1.9, 0), (0.35, 1.08), (0.35, -1.08)], closed=True, fc=O, alpha=0.12, ec='none'))
for i in range(6):
    for j in range(i + 1, 6):
        if H6[i, j] != 0:
            (x1, y1), (x2, y2) = P[i], P[j]
            ax.plot([x1, x2], [y1, y2], color=K if H6[i, j] > 0 else O, lw=1.2, ls='-' if H6[i, j] > 0 else '--', zorder=1)
for v, (x, y) in P.items():
    ax.add_patch(Circle((x, y), 0.2, fc='white', ec=B if v in (0, 1, 2) else O, lw=1.4, zorder=3)); ax.text(x, y, str(v), ha='center', va='center', fontsize=7, zorder=4)
ax.text(-1.0, 0.0, 'π', ha='center', va='center', fontsize=8); ax.text(1.0, 0.0, 'π', ha='center', va='center', fontsize=8)
ax.text(-1.25, -1.35, 'S₀', color=B, fontsize=7.5, ha='center'); ax.text(1.25, -1.35, 'S₃', color=O, fontsize=7.5, ha='center')
ax.text(0, 1.3, 'solid +1, dashed −1', ha='center', fontsize=6.4)
ax.set_xlim(-2.0, 2.0); ax.set_ylim(-1.6, 1.55)
# b: contrast with and without control
ax = axs[1]; lab(ax, 'b'); ts = np.linspace(0, 6, 400)
for site, col, lb in ((None, GR, 'no control'), (0, O, 'δ on site 0'), (1, B, 'δ on site 1')):
    H = H6.copy()
    if site is not None: H[site, site] = 0.5
    ax.plot(ts, [cnorm(H, t) for t in ts], color=col, label=lb, ls='--' if site == 0 else '-')
ax.set_xlabel('time t'); ax.set_ylabel('‖c₀₃(t)‖'); ax.legend(frameon=False, loc='upper left', ncol=1); ax.set_ylim(-0.02, 0.42)
# c: onset t^4
ax = axs[2]; lab(ax, 'c'); ts = np.logspace(-2, 0, 50)
for d, col in ((0.5, B), (0.05, G)):
    H = H6.copy(); H[1, 1] = d; ax.loglog(ts, [cnorm(H, t) for t in ts], color=col, label=f'δ = {d:g}')
    ax.loglog(ts, np.sqrt(2) * d / 6 * ts ** 4, ':', color=K, lw=1, label='√2 δ t⁴/6' if d == 0.05 else None)
ax.set_xlabel('time t'); ax.set_ylabel('‖c₀₃(t)‖'); ax.legend(frameon=False, loc='upper left')
# d: fragility
ax = axs[3]; lab(ax, 'd'); rng = np.random.default_rng(20261203); Tm = 5.0; tt = np.linspace(0.05, Tm, 120)
eps = np.logspace(-4, -1, 7); vals = []
for e in eps:
    m = 0.0
    for _ in range(6):
        R = rng.normal(size=(6, 6)); R = (R + R.T) / 2 * (H6 != 0); R /= np.linalg.norm(R, 2); m = max(m, max(cnorm(H6 + e * R, t) for t in tt))
    vals.append(m)
ax.loglog(eps, vals, 'o-', color=B, ms=3, label='max over t ≤ 5')
ax.loglog(eps, 2 * eps * Tm + (eps * Tm) ** 2, '--', color=K, lw=1, label='2εt + (εt)², t = 5')
ax.set_xlabel('bond perturbation ε'); ax.set_ylabel('‖c₀₃‖'); ax.set_ylim(1e-4, 3e2); ax.legend(frameon=False, loc='upper left')
fig.tight_layout(); fig.savefig(OUT + 'Fig6.png', dpi=600);  plt.close(fig)
print('Fig6 written; fragility max values', [float('%.3g' % v) for v in vals])
