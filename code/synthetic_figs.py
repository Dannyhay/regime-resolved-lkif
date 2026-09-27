#!/usr/bin/env python3
"""Figures 2 (concept) and 3 (precision scales with process time) from synthetic linear systems.
Run from the repository root: python3 code/synthetic_figs.py   (writes out/synth_*.csv, figures/fig1_concept, fig2_scaling)
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import rlkif as R, figstyle as F

F.setup()
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'out')
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(1)


# ----------------------------------------------------------------------------- simulators
def ou_pair(n_steps, dt, a=-0.25, b=-1.0, aX=-0.2, sX=0.05, sY=1.0, x0=0.25, regime_shift=None, seed=0):
    """Source X (OU around x0), target Y: dY = (aY + bX)dt + sY dW.  Euler with sub-steps."""
    r = np.random.default_rng(seed)
    sub = 20
    h = dt / sub
    X = np.empty(n_steps); Y = np.empty(n_steps)
    # stationary initial state and a burn-in of 20 source relaxation times
    x = x0 + sX / np.sqrt(-2 * aX) * r.standard_normal()
    y = 0.0
    for _ in range(int(20 / (-aX) / h)):
        x += aX * (x - x0) * h + sX * np.sqrt(h) * r.standard_normal()
        y += (a * y + b * (x - x0)) * h + sY * np.sqrt(h) * r.standard_normal()
    for i in range(n_steps):
        for _ in range(sub):
            x += aX * (x - x0) * h + sX * np.sqrt(h) * r.standard_normal()
            y += (a * y + b * (x - x0)) * h + sY * np.sqrt(h) * r.standard_normal()
        X[i], Y[i] = x, y
    return X, Y


# ============================================================================ FIGURE 1: concept
fig = plt.figure(figsize=(F.W2, 2.9))
gs = fig.add_gridspec(1, 3, wspace=0.45, top=0.76)

# (a) fixed nonlinear law traversed vs changed law  (no text inside the axes: everything in the legend)
ax = fig.add_subplot(gs[0])
s = np.linspace(0.05, 0.40, 300)
def law(s):   # saturating response of the temperature tendency to soil moisture (sensitivity largest mid-range)
    return -2.5 * (1 / (1 + np.exp(-(s - 0.20) / 0.03)))
ax.plot(s, law(s), color=F.GREY, lw=1.8, label='fixed response')
ax.plot(s, 0.6 * law(s) - 0.4, color=F.GREY, lw=1.2, ls='--', label='changed response')
slopes = {}
for mu, sd, col, nm in [(0.13, 0.025, F.COL['dry'], 'dry states'), (0.30, 0.035, F.COL['wet'], 'wet states')]:
    d = np.exp(-0.5 * ((s - mu) / sd) ** 2); d = d / d.max() * 0.9
    ax.fill_between(s, -3.2, -3.2 + d, color=col, alpha=0.35, lw=0, label=nm)
    k = (law(mu + 0.01) - law(mu - 0.01)) / 0.02
    slopes[nm] = k
    ax.plot([mu - 0.04, mu + 0.04], [law(mu) - 0.04 * k, law(mu) + 0.04 * k], color=col, lw=2.4)
ax.plot([], [], color='k', lw=2.4, label='local slope')
pd.DataFrame([slopes]).to_csv(f'{OUT}/synth_fig1_local_slopes.csv', index=False)
ax.set_xlabel('source state $x$')
ax.set_ylabel(r'response $\mathrm{d}Y/\mathrm{d}t$ at $y=0$')
ax.set_ylim(-3.3, 0.3); ax.set_yticks([-3, -2, -1, 0])
F.legend_above(ax, ncol=2, expand=False, fontsize=6)
F.panel_label(ax, 'a', x=-0.28, y=1.30)

# (b) within / between covariance: simulated two regimes with different means
ax = fig.add_subplot(gs[1])
n = 400
xs, ys, lab = [], [], []
for mu_x, mu_y, col, nm in [(0.12, 2.0, F.COL['dry'], 'dry regime'), (0.30, -2.0, F.COL['wet'], 'wet regime')]:
    x = mu_x + 0.025 * rng.standard_normal(n)
    y = mu_y - 20 * (x - mu_x) + 1.2 * rng.standard_normal(n)
    ax.scatter(x, y, s=5, color=col, alpha=0.5, lw=0, label=nm)
    xs.append(x); ys.append(y); lab += [mu_x] * n
X = np.concatenate(xs); Y = np.concatenate(ys); lab = np.array(lab)
wb = R.within_between(X, Y, lab)
pd.DataFrame([{k: v for k, v in wb.items() if k != 'table'}]).to_csv(f'{OUT}/synth_fig1_within_between.csv', index=False)
for m, col in zip([0.12, 0.30], [F.COL['dry'], F.COL['wet']]):
    mm = lab == m
    p = np.polyfit(X[mm], Y[mm], 1); xx = np.array([X[mm].min(), X[mm].max()])
    ax.plot(xx, np.polyval(p, xx), color=col, lw=1.8)
ax.plot([], [], color='k', lw=1.8, label='within fit')
p = np.polyfit(X, Y, 1); xx = np.array([X.min(), X.max()])
ax.plot(xx, np.polyval(p, xx), color=F.GREY, lw=1.2, ls='--', label='pooled fit')
ax.plot([0.12, 0.30], [2, -2], 'o-', color='k', ms=4, lw=0.8, label='regime means')
ax.set_xlabel('source $X$'); ax.set_ylabel('target $Y$')
F.legend_above(ax, ncol=2, expand=False, fontsize=6)
F.panel_label(ax, 'b', x=-0.28, y=1.30)

# (c) exact law / occupancy split for three cases
ax = fig.add_subplot(gs[2])
cases = [('$b$ only', -1, -0.01, -2, -0.01),
         ('$c$ only', -1, -0.01, -1, -0.02),
         ('both', -1, -0.01, -2, -0.02)]
rows = []
for i, (nm, b1, c1, b2, c2) in enumerate(cases):
    sp = R.shapley_split(b1, c1, b2, c2)
    rows.append(dict(case=nm, **{k: v for k, v in sp.items()}))
    ax.bar(i - 0.18, sp['law'] * 1e3, 0.34, color=F.COL['law'], label='coefficient term $\\bar c\\,\\Delta b$' if i == 0 else None)
    ax.bar(i + 0.18, sp['occ'] * 1e3, 0.34, color=F.COL['occ'], label='covariance-factor term $\\bar b\\,\\Delta c$' if i == 0 else None)
    ax.plot([i - 0.35, i + 0.35], [sp['dT'] * 1e3] * 2, color='k', lw=1.4)
pd.DataFrame(rows).to_csv(f'{OUT}/synth_fig1_shapley.csv', index=False)
ax.plot([], [], color='k', lw=1.4, label='$\\Delta T = T_2 - T_1$')
ax.set_xticks(range(3)); ax.set_xticklabels([c[0] for c in cases], fontsize=7); ax.set_xlabel('factor that changes')
ax.set_ylim(0, 32); ax.set_xlim(-0.6, 2.6)
ax.set_ylabel(r'$\Delta T$ and its parts ($10^{-3}$ d$^{-1}$)')
ax.axhline(0, color=F.GREY, lw=0.6)
F.legend_above(ax, ncol=1, expand=False, fontsize=6)
F.panel_label(ax, 'c', x=-0.28, y=1.30)
F.save(fig, 'fig1_concept')

# ============================================================================ FIGURE 2: scaling
# (a) RMSE(b_hat) against total process time N*h, for several sampling steps h, from a linear OU pair.
a, b = -0.25, -1.0           # tau_Y = 4 d
configs = [(h, N) for h in (0.25, 0.5, 1.0) for N in (64, 128, 256, 512, 1024, 2048)]
reps = 60
rows = []
CACHE = f'{OUT}/synth_fig2_scaling.csv'
if os.path.exists(CACHE) and not os.environ.get('RERUN'):
    configs = []
    rows = pd.read_csv(CACHE).to_dict('records')
for h, N in configs:
    est = []
    for r_ in range(reps):
        X, Y = ou_pair(N + 1, h, a=a, b=b, seed=1000 * r_ + int(N) + int(100 * h))
        dy = (Y[1:] - Y[:-1]) / h
        f = R.linear_fit(dy, Y[:-1], X[:-1] - 0.25, None, dt=1.0)
        est.append(f['b'])
    est = np.array(est)
    rows.append(dict(h=h, N=N, T=N * h, rmse=np.sqrt(np.mean((est - b) ** 2)), bias=est.mean() - b))
    print(rows[-1])
sc = pd.DataFrame(rows); sc.to_csv(f'{OUT}/synth_fig2_scaling.csv', index=False)
asym = sc[sc['T'] >= 32]      # T = 16 d (4 relaxation times) is pre-asymptotic
slope = np.polyfit(np.log(asym['T']), np.log(asym['rmse']), 1)[0]
kappa = float(np.median(asym['rmse'] * np.sqrt(asym['T'] / 4.0)))   # in units of relaxation times: T/tau
# the same constant with the finite-step bias removed, and the days needed for 80% power (Appendix C)
kappa_spread = float(np.median(np.sqrt(asym['rmse'] ** 2 - asym['bias'] ** 2) * np.sqrt(asym['T'] / 4.0)))
days80 = lambda kp, d: 4.0 / ((d * abs(b) / (1.959964 + 0.841621)) ** 2 / kp ** 2 - 4.0 / (25 * 92))
pd.DataFrame([dict(slope=slope, kappa=kappa, kappa_bias_removed=kappa_spread,
                   days80_2b=days80(kappa, 2), days80_1b=days80(kappa, 1), days80_2b_bias_removed=days80(kappa_spread, 2),
                   days80_1b_bias_removed=days80(kappa_spread, 1))]).to_csv(f'{OUT}/synth_fig2_slope.csv', index=False)

fig = plt.figure(figsize=(F.W2, 2.9))
gs = fig.add_gridspec(1, 3, wspace=0.5, top=0.76)
ax = fig.add_subplot(gs[0])
for h, col, mk in zip((0.25, 0.5, 1.0), (F.C[0], F.C[2], F.C[1]), ('o', 's', '^')):
    d = sc[sc.h == h]
    ax.loglog(d['T'] / 4.0, d['rmse'], mk, color=col, ms=4, label=f'$\\Delta t/\\tau_Y$ = 1/{int(round(4/h))}')
tt = np.array([4, 2500]) / 4.0
ax.loglog(tt, kappa / np.sqrt(tt), color=F.GREY, lw=1, ls='--', label=f'slope −1/2')
ax.set_xlabel(r'observed process time $N\Delta t/\tau_Y$'); ax.set_ylabel(r'RMSE of $\hat b$')
F.legend_above(ax, ncol=1, expand=False, fontsize=6)
F.panel_label(ax, 'a', x=-0.3, y=1.30)

# (b) event-term saturation: Var(Δb) = k^2 (1/T_base + 1/T_event) with T_event fixed
ax = fig.add_subplot(gs[1])
Te = 3.0   # event length in relaxation times (12 d / 4 d)
Tb = np.logspace(0, 3.5, 100)
for Te_, col, nm in [(1, F.C[1], '1 $\\tau_Y$ (4 d)'), (3, F.C[0], '3 $\\tau_Y$ (12 d)'), (10, F.C[2], '10 $\\tau_Y$ (40 d)')]:
    ax.loglog(Tb, kappa * np.sqrt(1 / Tb + 1 / Te_), color=col, label=f'{nm}')
    ax.axhline(kappa / np.sqrt(Te_), color=col, lw=0.6, ls=':')
ax.set_xlabel(r'baseline process time $T_{\rm base}/\tau_Y$'); ax.set_ylabel(r'RMSE of $\hat b_{\rm event}-\hat b_{\rm base}$')
ax.set_yticks([3, 4, 6, 10]); ax.set_yticklabels(['3', '4', '6', '10']); ax.yaxis.set_minor_formatter(plt.NullFormatter())
ax.plot([], [], color=F.GREY, lw=0.6, ls=':', label='event floor')
F.legend_above(ax, ncol=2, expand=False, fontsize=6)
F.panel_label(ax, 'b', x=-0.3, y=1.30)

# (c) power to detect a change of b of size delta*|b| inside a window of L days, from the same OU (dt = 1 d),
#     against a long baseline (25 summers x 92 d), 5% two-sided test on the studentised contrast (analytic, using kappa)
ax = fig.add_subplot(gs[2])
from scipy.stats import norm
L = np.array([4, 8, 12, 20, 30, 46, 92, 92 * 5, 92 * 25])
Tbase = 25 * 92 / 4.0
for delta, col in [(0.5, F.C[2]), (1.0, F.C[0]), (2.0, F.C[1])]:
    se = kappa * np.sqrt(1 / Tbase + 4.0 / L)
    z = delta * abs(b) / se
    power = 1 - norm.cdf(1.96 - z) + norm.cdf(-1.96 - z)
    ax.semilogx(L, power, 'o-', color=col, ms=3.5, label=f'$\\Delta b$ = {delta:g}$|b|$')
    pd.DataFrame(dict(L=L, se=se, power=power)).to_csv(f'{OUT}/synth_fig2_power_delta{delta:g}.csv', index=False)
ax.axhline(0.8, color=F.GREY, lw=0.6, ls=':'); ax.axhline(0.05, color=F.GREY, lw=0.6, ls=':')
ax.axvspan(4, 46, color=F.COL['event'], alpha=0.08, lw=0, label='4–46 d')
ax.set_xlabel('days in the compared regime', loc='right'); ax.set_ylabel('power of a 5% test')
ax.set_ylim(0, 1.02); F.legend_above(ax, ncol=2, expand=False, fontsize=6)
F.panel_label(ax, 'c', x=-0.3, y=1.30)
F.save(fig, 'fig2_scaling')
print('slope', slope, 'kappa', kappa)
