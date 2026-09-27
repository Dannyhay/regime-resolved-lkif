#!/usr/bin/env python3
"""Figure 1: how regimes are defined (label at the start of each step), the regime-initialized ensemble, and
continual selection.  Synthetic Ornstein-Uhlenbeck source; no field data.  Writes figures/fig_regimes.

Run from the repository root:  python code/regime_schematic.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import figstyle as F
F.setup()
DRY, MID, WET, OUTC = F.COL['dry'], F.COL['mid'], F.COL['wet'], F.LIGHT
lo, hi, mu = 0.21, 0.29, 0.25
col = lambda x: DRY if x < lo else (WET if x >= hi else MID)
lab = lambda x: 0 if x < lo else (2 if x >= hi else 1)

def path(n, x0, seed, phi=0.90, sd=0.021):
    r = np.random.default_rng(seed); x = [x0]
    for _ in range(n - 1): x.append(mu + phi * (x[-1] - mu) + sd * r.standard_normal())
    return np.array(x)

# a drying sequence interrupted by one rain day
x = np.array([.318, .309, .298, .286, .271, .254, .237, .224, .213, .203, .194, .187, .304, .295, .284, .268, .252, .236])
fig, ax = plt.subplots(1, 3, figsize=(F.W2, 2.75), sharey=True, gridspec_kw=dict(wspace=0.16, left=0.08, right=0.985, top=0.70, bottom=0.17))
def thr(a):
    for v in (lo, hi): a.axhline(v, color=F.GREY, lw=0.8, ls='--')
a = ax[0]; thr(a)
for i in range(len(x) - 1): a.plot([i, i + 1], x[i:i + 2], color=col(x[i]), lw=1.8, solid_capstyle='butt', zorder=2)
for i in range(len(x)): a.plot(i, x[i], 'o', ms=4, color=col(x[i]), mec='white', mew=0.5, zorder=3)
cr = [i for i in range(len(x) - 1) if lab(x[i]) != lab(x[i + 1])]
a.plot(cr, x[cr], 'o', ms=7.5, mfc='none', mec='k', mew=0.9, zorder=4)
a.set_xlabel('time step'); a.set_ylabel('source state $x$ (soil moisture)')
n, T = 28, 13
r = np.random.default_rng(3); x0 = r.uniform(0.150, lo - 0.002, n)
P = np.array([path(T, v, 100 + i) for i, v in enumerate(x0)]); t = np.arange(T)
a = ax[1]; thr(a)
for p in P: a.plot(t, p, color=DRY, lw=0.8, alpha=0.75)
a.plot(np.zeros(n), P[:, 0], 'o', ms=2.6, color=DRY)
Q = np.array([path(T, v, 300 + i) for i, v in enumerate(np.r_[x0[:11], r.uniform(lo, 0.33, 17)])])
a = ax[2]; thr(a)
for p in Q:
    for i in range(T - 1):
        inside = p[i] < lo
        a.plot(t[i:i + 2], p[i:i + 2], color=DRY if inside else OUTC, lw=0.9 if inside else 0.5, alpha=0.85 if inside else 0.55, zorder=3 if inside else 2)
ent = [(t[i + 1], p[i + 1]) for p in Q for i in range(T - 1) if p[i] >= lo > p[i + 1]]
lea = [(t[i + 1], p[i + 1]) for p in Q for i in range(T - 1) if p[i] < lo <= p[i + 1]]
a.plot(*zip(*ent), 'v', ms=3.6, color='k', zorder=5); a.plot(*zip(*lea), '^', ms=3.6, mfc='white', mec='k', mew=0.7, zorder=5)
for a in ax[1:]: a.set_xlabel('steps after $t_0$'); a.set_xticks([0, 4, 8, 12])
ax[0].set_ylim(0.135, 0.355); ax[0].set_yticks([0.15, 0.20, 0.25, 0.30, 0.35])
L = lambda c, **k: Line2D([], [], color=c, **k)
kw = dict(loc='lower left', borderaxespad=0.0, handletextpad=0.5, columnspacing=0.9, handlelength=1.5, fontsize=6.1)
ax[0].legend([L(DRY, lw=1.8), L(MID, lw=1.8), L(WET, lw=1.8), L('k', marker='o', ls='none', mfc='none', ms=6), L(F.GREY, ls='--', lw=0.8)],
             ['starts dry', 'starts middle', 'starts wet', 'crosses, kept', 'threshold'], ncol=2, bbox_to_anchor=(-0.02, 1.03), **kw)
ax[1].legend([L(DRY, marker='o', ms=3, lw=0.9)], ['selected as dry at $t_0$,\nthen followed freely'], bbox_to_anchor=(-0.02, 1.03), **kw)
ax[2].legend([L(DRY, lw=0.9), L(OUTC, lw=0.9), L('k', marker='v', ls='none', ms=4), L('k', marker='^', mfc='white', ls='none', ms=4)],
             ['currently dry', 'not counted', 'enters', 'leaves'], ncol=2, bbox_to_anchor=(-0.02, 1.03), **kw)
for a, s in zip(ax, 'abc'): F.panel_label(a, s, x=-0.10 if s != 'a' else -0.24, y=1.30)
F.save(fig, 'fig_regimes')
