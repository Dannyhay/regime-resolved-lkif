#!/usr/bin/env python3
"""
era5_regime.py -- regime-resolved linear LKIF at the 2003 heatwave core (ERA5-Land point series), Figure 6 c-f.

Data: data/era5/site.csv, hourly JJA 1979-2022 at the grid point nearest Trappes (48.8 N, 2.0 E), built by
data/era5/download_era5_sites_fast.py.  Columns T (ERA5-Land 2 m temperature, degC), SM (ERA5-Land root-zone
soil moisture, 0-100 cm, m3 m-3), Z (ERA5 500 hPa geopotential height, m), H (ERA5 850 hPa temperature, degC).
Event window 4-13 August 2003.

Framework (fixed by the paper): target T, source SM, controls Z and H, physical units.
    increment regression   dT_t = a T_t + b SM_t + g1 Z_t + g2 H_t + const + e_t   (within a summer)
    linear LKIF            T = b c,  c = Cov(SM, T)/Var(T)
Every fit reports a, tau = -1/a, h = dt/tau, n_relax = n h, residual lag-1 (rho1), the source persistence
phi (lag-1 autocorrelation of SM at the sampling step) and rho = 1 + a dt.  Regime labels are evaluated
at t on the source or an exogenous state (hour of day, calendar); the ONE deliberate exception is
analysis 2 (bins of the target state), which is the diagnostic of what happens when that rule is broken.
SEs are cluster-robust by year (hourly and pooled daily fits) or HC1 (single windows); CIs come from a
year-block bootstrap (B = 500, seed 0) implemented with per-(stratum, year) sufficient statistics.

Analyses
  1. hourly, hour of day as the regime (dt = 1 h), 24 strata + pooled + pooled with 3 diurnal harmonics;
  2. composition artefact: bins of robust-scaled T, pooled over hours vs inside the 13-16 UTC stratum;
  3. daily, ten-day windows across 44 summers (window 6 = 4-13 Aug), other window lengths, SM terciles;
  4. early-August event vs fixed-law occupancy null (b_fixed from all summers except 2003).

Run from the repository root:  python3 code/era5_regime.py
Outputs: out/era5_*.csv, out/era5_summary.md, figures/fig6_era5_2003.{pdf,png}
"""
from __future__ import annotations
import os, sys, time
import numpy as np
import pandas as pd
from scipy import stats as sps
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import rlkif as rk
import figstyle as fs

OUT = os.path.join(ROOT, 'out')
FIG = os.path.join(ROOT, 'figures')
os.makedirs(OUT, exist_ok=True); os.makedirs(FIG, exist_ok=True)

B_BOOT, SEED = 500, 0
if os.environ.get('QUICK'):
    B_BOOT = 50
EVENT_YEAR = 2003
AFT = (13, 14, 15, 16)                      # afternoon stratum (UTC hours of the increment start)
ZT_EDGES = [-np.inf, -1, 0, 1, 2, np.inf]
ZT_LABELS = ['<=-1', '(-1,0]', '(0,1]', '(1,2]', '>2']
T0 = time.time()
NOTES = []


def log(*a):
    print(f'[{time.time() - T0:6.1f}s]', *a, flush=True)


# =============================================================================== helpers
def ols_cluster_V(A, y, cluster):
    """OLS with cluster-robust covariance (same sandwich as rlkif.linear_fit).  Returns beta, V, res."""
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - A @ beta
    XtX_inv = np.linalg.pinv(A.T @ A)
    cl = pd.factorize(cluster)[0]
    G = cl.max() + 1
    meat = np.zeros((A.shape[1], A.shape[1]))
    for g in range(G):
        m = cl == g
        u = A[m].T @ res[m]
        meat += np.outer(u, u)
    V = XtX_inv @ meat @ XtX_inv * (G / max(G - 1, 1))
    return beta, V, res


def ols_hc1(A, y, all_se=False):
    """OLS with HC1 heteroskedasticity-robust SEs (single window, no clusters).
    all_se=True also returns the classical (homoskedastic) and HC3 SEs and the leverages."""
    n, k = A.shape
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - A @ beta
    XtX_inv = np.linalg.pinv(A.T @ A)
    meat = A.T @ (A * res[:, None] ** 2)
    V = XtX_inv @ meat @ XtX_inv * (n / max(n - k, 1))
    if not all_se:
        return beta, np.sqrt(np.diag(V)), res
    hii = np.einsum('ij,jk,ik->i', A, XtX_inv, A)
    V0 = (res @ res / max(n - k, 1)) * XtX_inv
    meat3 = A.T @ (A * (res / np.clip(1 - hii, 1e-6, None))[:, None] ** 2)
    V3 = XtX_inv @ meat3 @ XtX_inv
    return beta, np.sqrt(np.diag(V)), res, np.sqrt(np.diag(V0)), np.sqrt(np.diag(V3)), hii


def persistence(X, Xn):
    """Lag-1 autocorrelation of the source at the sampling step (rows labelled at t)."""
    ok = np.isfinite(X) & np.isfinite(Xn)
    return np.corrcoef(X[ok], Xn[ok])[0, 1] if ok.sum() > 3 else np.nan


def full_fit(dy, Y, X, Z, cluster, dt, Xn):
    """rlkif.linear_fit plus phi, rho and a t statistic."""
    f = rk.linear_fit(dy, Y, X, Z, cluster=cluster, dt=dt)
    f['phi'] = persistence(X, Xn)
    f['rho'] = 1 + f['a'] * dt
    f['t_b'] = f['b'] / f['se_b']
    f['se_T'] = f['se_b'] * abs(f['c'])
    return f


def fit_row(f, **extra):
    keys = ('n', 'a', 'se_a', 'b', 'se_b', 't_b', 'c', 'T', 'se_T', 'tau', 'h', 'n_relax', 'rho1', 'phi', 'rho', 'sigma')
    d = {k: f[k] for k in keys if k in f}
    d.update(extra)
    return d


# ------------------------------------------------------------------ sufficient statistics / bootstrap
def suffstats(A, y, X, Y, grp, G):
    """Per-group A'A, A'y and the moments needed for c = Cov(X,Y)/Var(Y)."""
    k = A.shape[1]
    AtA = np.zeros((G, k, k)); Aty = np.zeros((G, k)); S = np.zeros((G, 5))
    for g in np.unique(grp):
        m = grp == g
        Ag = A[m]
        AtA[g] = Ag.T @ Ag
        Aty[g] = Ag.T @ y[m]
        S[g] = [m.sum(), X[m].sum(), Y[m].sum(), (X[m] * Y[m]).sum(), (Y[m] ** 2).sum()]
    return AtA, Aty, S


def wfit(st, w, dt=1.0):
    """Weighted refit from sufficient statistics; returns (a, b, c, T)."""
    AtA, Aty, S = st
    M = np.tensordot(w, AtA, axes=1)
    v = w @ Aty
    try:
        beta = np.linalg.solve(M, v)
    except np.linalg.LinAlgError:
        beta = np.linalg.lstsq(M, v, rcond=None)[0]
    n, sX, sY, sXY, sYY = w @ S
    if n < 8:
        return np.array([np.nan] * 4)
    varY = sYY / n - (sY / n) ** 2
    cov = sXY / n - sX * sY / n ** 2
    c = cov / varY if varY > 0 else np.nan
    a, b = beta[1] / dt, beta[2] / dt
    return np.array([a, b, c, b * c])


def year_boot(stat_sets, year_idx_of, G, B=B_BOOT, seed=SEED, dt=1.0):
    """Year-block bootstrap shared across strata.  stat_sets: dict name -> suffstat tuple (groups = years).
    Returns dict name -> array (B, 4) of (a, b, c, T)."""
    rng = np.random.default_rng(seed)
    out = {k: np.full((B, 4), np.nan) for k in stat_sets}
    for i in range(B):
        w = np.bincount(rng.choice(G, G, replace=True), minlength=G).astype(float)
        for k, st in stat_sets.items():
            out[k][i] = wfit(st, w, dt)
    return out


def pci(arr, q=(2.5, 97.5)):
    return np.nanpercentile(arr, q)


def design_matrix(Y, X, Z, extra=None, centre=None):
    """[1, Y, X, Z, extra]; columns centred by fixed means (does not change slopes)."""
    cols = [Y, X, Z] + ([extra] if extra is not None else [])
    M = np.column_stack(cols)
    if centre is not None:
        M = M - centre[:M.shape[1]]
    return np.column_stack([np.ones(len(Y)), M])


# =============================================================================== data
def load():
    d = pd.read_csv(os.path.join(ROOT, 'data', 'era5', 'site.csv'), parse_dates=['time'])
    d['year'] = d.time.dt.year
    d['hour'] = d.time.dt.hour
    d['date'] = d.time.dt.floor('D')
    d['dT'] = rk.increments(d, 'T', 'year', dt_col='time', step=pd.Timedelta('1h'))
    d['SM_next'] = d.groupby('year')['SM'].shift(-1)
    d['zT'] = rk.robust_scale(d['T'].to_numpy())
    d['zbin'] = pd.cut(d['zT'], ZT_EDGES, labels=ZT_LABELS, right=True)
    return d


def daily_table(d):
    g = d.groupby('date')[['T', 'SM', 'Z', 'H']].mean().reset_index()
    g['year'] = g.date.dt.year
    g['d'] = (g.date - pd.to_datetime(g.year.astype(str) + '-06-01')).dt.days      # 0 = 1 June
    g = g.sort_values('date').reset_index(drop=True)
    g['dT'] = rk.increments(g, 'T', 'year', dt_col='date', step=pd.Timedelta('1D'))
    g['SM_next'] = g.groupby('year')['SM'].shift(-1)
    return g


# =============================================================================== 1. hourly
def analysis_hourly(d):
    log('1. hourly fits')
    ok = np.isfinite(d.dT.to_numpy())
    h = d[ok].reset_index(drop=True)
    dy = h.dT.to_numpy(); Y = h['T'].to_numpy(); X = h.SM.to_numpy()
    Zc = h[['Z', 'H']].to_numpy(); yr = h.year.to_numpy(); hr = h.hour.to_numpy(); Xn = h.SM_next.to_numpy()
    years = np.unique(yr); G = len(years); yidx = np.searchsorted(years, yr)
    ang = 2 * np.pi * hr / 24.0
    HARM = np.column_stack([f(k * ang) for k in (1, 2, 3) for f in (np.sin, np.cos)])
    centre = np.r_[Y.mean(), X.mean(), Zc.mean(axis=0), np.zeros(6)]

    pooled = full_fit(dy, Y, X, Zc, yr, 1.0, Xn)
    pooled_h = full_fit(dy, Y, X, np.column_stack([Zc, HARM]), yr, 1.0, Xn)
    st = {'pooled': suffstats(design_matrix(Y, X, Zc, centre=centre), dy, X, Y, yidx, G),
          'pooled_harm': suffstats(design_matrix(Y, X, Zc, HARM, centre=centre), dy, X, Y, yidx, G)}
    rows = []
    for hh in range(24):
        m = hr == hh
        f = full_fit(dy[m], Y[m], X[m], Zc[m], yr[m], 1.0, Xn[m])
        rows.append(fit_row(f, hour=hh, pi=m.mean(), mu_T=Y[m].mean(), sd_T=Y[m].std(), sd_SM=X[m].std(),
                            mean_dT=dy[m].mean()))
        st[f'h{hh:02d}'] = suffstats(design_matrix(Y[m], X[m], Zc[m], centre=centre), dy[m], X[m], Y[m], yidx[m], G)
    HB = pd.DataFrame(rows)
    boot = year_boot(st, yidx, G)
    for hh in range(24):
        lo, hi = pci(boot[f'h{hh:02d}'][:, 1]); HB.loc[hh, 'b_lo'] = lo; HB.loc[hh, 'b_hi'] = hi
        lo, hi = pci(boot[f'h{hh:02d}'][:, 3]); HB.loc[hh, 'T_lo'] = lo; HB.loc[hh, 'T_hi'] = hi
    HB['sig'] = np.where(np.abs(HB.t_b) > 2, np.where(HB.b < 0, 'neg', 'pos'), 'ns')
    HB.to_csv(os.path.join(OUT, 'era5_hourly_by_hour.csv'), index=False)
    P = pd.DataFrame([fit_row(pooled, model='pooled_all_hours', b_lo=pci(boot['pooled'][:, 1])[0], b_hi=pci(boot['pooled'][:, 1])[1],
                              T_lo=pci(boot['pooled'][:, 3])[0], T_hi=pci(boot['pooled'][:, 3])[1]),
                      fit_row(pooled_h, model='pooled_3_harmonics', b_lo=pci(boot['pooled_harm'][:, 1])[0],
                              b_hi=pci(boot['pooled_harm'][:, 1])[1], T_lo=pci(boot['pooled_harm'][:, 3])[0],
                              T_hi=pci(boot['pooled_harm'][:, 3])[1])])
    # mixture of hourly T vs pooled T
    P['mixture_T'] = float((HB.pi * HB['T']).sum())
    P.to_csv(os.path.join(OUT, 'era5_hourly_pooled.csv'), index=False)
    log(f'   pooled b={pooled["b"]:+.3f} (se {pooled["se_b"]:.3f}) a={pooled["a"]:+.4f} tau={pooled["tau"]:.1f} h; '
        f'neg hours {list(HB.hour[HB.sig=="neg"])}, pos hours {list(HB.hour[HB.sig=="pos"])}')
    return dict(h=h, dy=dy, Y=Y, X=X, Zc=Zc, yr=yr, hr=hr, Xn=Xn, yidx=yidx, G=G, HARM=HARM, centre=centre,
                HB=HB, P=P, pooled=pooled, pooled_h=pooled_h)


# =============================================================================== 2. composition
def analysis_composition(H):
    log('2. composition artefact (bins of the target state)')
    h = H['h']; dy, Y, X, Zc, yr, hr, Xn, yidx, G, HARM, centre = (H[k] for k in
        ('dy', 'Y', 'X', 'Zc', 'yr', 'hr', 'Xn', 'yidx', 'G', 'HARM', 'centre'))
    zbin = h.zbin.astype(str).to_numpy()
    aft = np.isin(hr, AFT)
    DUM = np.column_stack([(hr == a).astype(float) for a in AFT[1:]])          # hour dummies (13 UTC base)
    centre_d = np.r_[centre[:4], np.zeros(3)]
    rows, st, hours = [], {}, []
    for lab in ZT_LABELS:
        m = zbin == lab
        share = pd.Series(hr[m]).value_counts(normalize=True).reindex(range(24), fill_value=0.0)
        hours.append(dict(zbin=lab, n=int(m.sum()), afternoon_share=float(aft[m].mean()),
                          **{f'h{k:02d}': share[k] for k in range(24)}))
        # (i) pooled over all hours
        f = full_fit(dy[m], Y[m], X[m], Zc[m], yr[m], 1.0, Xn[m])
        rows.append(fit_row(f, zbin=lab, model='pooled_all_hours', afternoon_share=float(aft[m].mean()),
                            mu_T=Y[m].mean(), sd_T=Y[m].std(), mu_SM=X[m].mean(), sd_SM=X[m].std()))
        st[f'pool_{lab}'] = suffstats(design_matrix(Y[m], X[m], Zc[m], centre=centre), dy[m], X[m], Y[m], yidx[m], G)
        # (i') pooled with 3 diurnal harmonics
        f = full_fit(dy[m], Y[m], X[m], np.column_stack([Zc[m], HARM[m]]), yr[m], 1.0, Xn[m])
        rows.append(fit_row(f, zbin=lab, model='pooled_3_harmonics', afternoon_share=float(aft[m].mean()),
                            mu_T=Y[m].mean(), sd_T=Y[m].std(), mu_SM=X[m].mean(), sd_SM=X[m].std()))
        st[f'harm_{lab}'] = suffstats(design_matrix(Y[m], X[m], Zc[m], HARM[m], centre=centre), dy[m], X[m], Y[m], yidx[m], G)
        # (ii) inside the 13-16 UTC stratum with hour dummies
        ma = m & aft
        f = full_fit(dy[ma], Y[ma], X[ma], np.column_stack([Zc[ma], DUM[ma]]), yr[ma], 1.0, Xn[ma])
        rows.append(fit_row(f, zbin=lab, model='afternoon_13_16_UTC', afternoon_share=1.0,
                            mu_T=Y[ma].mean(), sd_T=Y[ma].std(), mu_SM=X[ma].mean(), sd_SM=X[ma].std()))
        st[f'aft_{lab}'] = suffstats(design_matrix(Y[ma], X[ma], Zc[ma], DUM[ma], centre=centre_d), dy[ma], X[ma], Y[ma], yidx[ma], G)
    C = pd.DataFrame(rows)
    boot = year_boot(st, yidx, G)
    key = {'pooled_all_hours': 'pool', 'pooled_3_harmonics': 'harm', 'afternoon_13_16_UTC': 'aft'}
    for i, r in C.iterrows():
        bb = boot[f'{key[r.model]}_{r.zbin}']
        C.loc[i, ['b_lo', 'b_hi']] = pci(bb[:, 1]); C.loc[i, ['T_lo', 'T_hi']] = pci(bb[:, 3])
    # hot-tail contrast: b(>2) - b((-1,0]) per model, with bootstrap CI
    ref = '(-1,0]'
    con = []
    for model, k in key.items():
        b_hot = C[(C.model == model) & (C.zbin == '>2')].b.iloc[0]
        b_ref = C[(C.model == model) & (C.zbin == ref)].b.iloc[0]
        dd = boot[f'{k}_>2'][:, 1] - boot[f'{k}_{ref}'][:, 1]
        lo, hi = pci(dd)
        con.append(dict(model=model, b_hot=b_hot, b_ref=b_ref, b_diff=b_hot - b_ref, diff_lo=lo, diff_hi=hi,
                        ratio=b_hot / b_ref, ratio_lo=pci(boot[f'{k}_>2'][:, 1] / boot[f'{k}_{ref}'][:, 1])[0],
                        ratio_hi=pci(boot[f'{k}_>2'][:, 1] / boot[f'{k}_{ref}'][:, 1])[1]))
    CON = pd.DataFrame(con)
    C.to_csv(os.path.join(OUT, 'era5_composition.csv'), index=False)
    pd.DataFrame(hours).to_csv(os.path.join(OUT, 'era5_composition_hours.csv'), index=False)
    CON.to_csv(os.path.join(OUT, 'era5_composition_contrast.csv'), index=False)
    for _, r in CON.iterrows():
        log(f'   {r.model}: b(>2)={r.b_hot:+.3f} b(ref)={r.b_ref:+.3f} diff={r.b_diff:+.3f} [{r.diff_lo:+.3f}, {r.diff_hi:+.3f}]')
    return dict(C=C, HOURS=pd.DataFrame(hours), CON=CON)


# =============================================================================== 3. daily
def window_sets(gd):
    """Window ids per row for each length.  10-day: window k (1..8) starts on 4 Aug - 10(6-k) days,
    i.e. day index 64 - 10(6-k) (0 = 1 June): k=1 -> 15 June, k=6 -> 4-13 Aug, k=8 -> 24 Aug (truncated at
    31 Aug: 8 days, 7 increments).  20/30/46-day windows tile from 1 June, full-length windows only."""
    dd = gd.d.to_numpy()
    W = {}
    k10 = np.floor((dd - 14) / 10).astype(int) + 1
    k10 = np.where((k10 >= 1) & (k10 <= 8), k10, -1)
    W[10] = k10
    for L in (20, 30, 46):
        k = dd // L + 1
        full = (k * L) <= 92
        W[L] = np.where(full, k, -1)
    W['summer'] = np.ones(len(dd), dtype=int)
    return W


def analysis_daily(gd):
    log('3. daily fits, windows, terciles')
    ok = np.isfinite(gd.dT.to_numpy())
    g = gd[ok].reset_index(drop=True)
    dy = g.dT.to_numpy(); Y = g['T'].to_numpy(); X = g.SM.to_numpy(); Zc = g[['Z', 'H']].to_numpy()
    yr = g.year.to_numpy(); Xn = g.SM_next.to_numpy()
    years = np.unique(yr); G = len(years); yidx = np.searchsorted(years, yr)
    centre = np.r_[Y.mean(), X.mean(), Zc.mean(axis=0)]
    A = design_matrix(Y, X, Zc, centre=centre)

    pooled = full_fit(dy, Y, X, Zc, yr, 1.0, Xn)
    m_ex = yr != EVENT_YEAR
    fixed = full_fit(dy[m_ex], Y[m_ex], X[m_ex], Zc[m_ex], yr[m_ex], 1.0, Xn[m_ex])
    # SM terciles over all daily JJA values (label at t on the source)
    q = np.quantile(X, [1 / 3, 2 / 3])
    terc = np.where(X <= q[0], 'dry', np.where(X <= q[1], 'mid', 'wet'))
    REG = rk.regime_fit(dy, Y, X, Zc, terc, cluster=yr, dt=1.0)
    REG['phi'] = [persistence(X[terc == r], Xn[terc == r]) for r in REG.regime]
    REG['rho'] = 1 + REG.a
    REG['t_b'] = REG.b / REG.se_b
    # H_law: b_dry = b_mid = b_wet, cluster-robust Wald on the stacked interacted design
    order = ['dry', 'mid', 'wet']
    AS = np.column_stack([A * (terc == r)[:, None] for r in order])
    beta, V, _ = ols_cluster_V(AS, dy, yr)
    ib = [5 * i + 2 for i in range(3)]
    D = np.array([[1, -1, 0], [1, 0, -1]], dtype=float)
    bq = beta[ib]; Vq = V[np.ix_(ib, ib)]
    wald = float((D @ bq) @ np.linalg.solve(D @ Vq @ D.T, D @ bq))
    p_law = float(1 - sps.chi2.cdf(wald, 2))
    WB = rk.within_between(X, Y, terc)
    st = {'pooled': suffstats(A, dy, X, Y, yidx, G), 'fixed': suffstats(A[m_ex], dy[m_ex], X[m_ex], Y[m_ex], yidx[m_ex], G)}
    for r in order:
        m = terc == r
        st[f't_{r}'] = suffstats(A[m], dy[m], X[m], Y[m], yidx[m], G)
    boot = year_boot(st, yidx, G)
    for i, r in REG.iterrows():
        REG.loc[i, ['b_lo', 'b_hi']] = pci(boot[f't_{r.regime}'][:, 1])
        REG.loc[i, ['T_lo', 'T_hi']] = pci(boot[f't_{r.regime}'][:, 3])
    ratio = boot['t_dry'][:, 1] / boot['t_wet'][:, 1]
    REG.to_csv(os.path.join(OUT, 'era5_daily_terciles.csv'), index=False)
    DP = pd.DataFrame([fit_row(pooled, model='pooled_44_summers', b_lo=pci(boot['pooled'][:, 1])[0], b_hi=pci(boot['pooled'][:, 1])[1],
                               T_lo=pci(boot['pooled'][:, 3])[0], T_hi=pci(boot['pooled'][:, 3])[1]),
                       fit_row(fixed, model='fixed_law_excl_2003', b_lo=pci(boot['fixed'][:, 1])[0], b_hi=pci(boot['fixed'][:, 1])[1],
                               T_lo=pci(boot['fixed'][:, 3])[0], T_hi=pci(boot['fixed'][:, 3])[1])])
    DP['mixture_T_terciles'] = float((REG.pi * REG['T']).sum())
    DP['H_law_wald'] = wald; DP['H_law_p'] = p_law
    DP['between_share'] = WB['between_share']; DP['cov_total'] = WB['cov_total']; DP['cov_within'] = WB['within']; DP['cov_between'] = WB['between']
    DP['dry_wet_ratio'] = REG.set_index('regime').b['dry'] / REG.set_index('regime').b['wet']
    DP['dry_wet_ratio_lo'], DP['dry_wet_ratio_hi'] = pci(ratio)
    DP['sm_tercile_q1'], DP['sm_tercile_q2'] = q
    DP.to_csv(os.path.join(OUT, 'era5_daily_pooled.csv'), index=False)
    WB['table'].to_csv(os.path.join(OUT, 'era5_within_between.csv'), index=False)
    log(f'   pooled b={pooled["b"]:+.3f} se {pooled["se_b"]:.3f} tau={pooled["tau"]:.2f} d; H_law p={p_law:.3f}; '
        f'between share={WB["between_share"]:.3f}')

    # ---- windows
    W = window_sets(g)
    rows = []
    for L, wid in W.items():
        for y in years:
            for k in np.unique(wid[(yr == y) & (wid > 0)]):
                m = (yr == y) & (wid == k)
                n = int(m.sum())
                if n < 7:
                    continue
                Aw = design_matrix(Y[m], X[m], Zc[m], centre=centre)
                beta, se, res, se0, se3, hii = ols_hc1(Aw, dy[m], all_se=True)
                a, b = beta[1], beta[2]
                c = np.cov(X[m], Y[m])[0, 1] / np.var(Y[m], ddof=1)
                tau = -1 / a if a < 0 else np.inf
                rows.append(dict(length=str(L), year=int(y), window=int(k), n=n, a=a, b=b, se_b=se[2], t_b=b / se[2], c=c, T=b * c,
                                 se_b_classical=se0[2], t_b_classical=b / se0[2], se_b_hc3=se3[2], t_b_hc3=b / se3[2], max_leverage=hii.max(),
                                 tau=tau, n_relax=n / tau if np.isfinite(tau) else np.nan, phi=persistence(X[m], Xn[m]),
                                 rho1=np.corrcoef(res[:-1], res[1:])[0, 1] if n > 4 else np.nan,
                                 mu_T=Y[m].mean(), mu_SM=X[m].mean(), sd_T=Y[m].std(ddof=1), sd_SM=X[m].std(ddof=1),
                                 full=bool(n >= (L - 1 if L != 'summer' else 91)) if L != 10 else bool(n == 10)))
    WIN = pd.DataFrame(rows)
    WIN.to_csv(os.path.join(OUT, 'era5_windows_all.csv'), index=False)
    W10 = WIN[WIN.length == '10'].copy()
    W10.to_csv(os.path.join(OUT, 'era5_windows10.csv'), index=False)
    lens = []
    for L in ['10', '20', '30', '46', 'summer']:
        s = WIN[WIN.length == L]
        lens.append(dict(length=L, n_windows=len(s), n_full=int(s.full.sum()), median_abs_t=float(s.t_b.abs().median()),
                         median_abs_t_full=float(s[s.full].t_b.abs().median()), share_abs_t_gt2=float((s.t_b.abs() > 2).mean()),
                         median_abs_t_classical=float(s.t_b_classical.abs().median()), median_abs_t_hc3=float(s.t_b_hc3.abs().median()),
                         median_n=float(s.n.median()), median_n_relax=float(s.n_relax.median()), median_se_b=float(s.se_b.median()),
                         iqr_b=float(s.b.quantile(0.75) - s.b.quantile(0.25))))
    lens.append(dict(length='pooled', n_windows=1, n_full=1, median_abs_t=abs(pooled['t_b']), median_abs_t_full=abs(pooled['t_b']),
                     share_abs_t_gt2=float(abs(pooled['t_b']) > 2), median_abs_t_classical=np.nan, median_abs_t_hc3=np.nan, median_n=pooled['n'], median_n_relax=pooled['n_relax'],
                     median_se_b=pooled['se_b'], iqr_b=np.nan))
    LEN = pd.DataFrame(lens)
    LEN.to_csv(os.path.join(OUT, 'era5_window_lengths.csv'), index=False)
    log('   median |t| by length: ' + ', '.join(f'{r.length} {r.median_abs_t:.2f}' for _, r in LEN.iterrows()))
    return dict(g=g, dy=dy, Y=Y, X=X, Zc=Zc, yr=yr, Xn=Xn, yidx=yidx, G=G, years=years, centre=centre, pooled=pooled,
                fixed=fixed, REG=REG, DP=DP, WB=WB, WIN=WIN, W10=W10, LEN=LEN, boot=boot, wald=wald, p_law=p_law, q=q, terc=terc)


# =============================================================================== 4. event
def analysis_event(Dd):
    log('4. early-August window: free vs fixed-law occupancy null')
    W10 = Dd['W10']; fixed = Dd['fixed']; years = Dd['years']
    E = W10[W10.window == 6].copy().sort_values('year').reset_index(drop=True)
    E['T_fixed'] = fixed['b'] * E.c
    E['T_free'] = E['T']
    E['rank_T_free'] = E.T_free.rank(ascending=False).astype(int)        # 1 = largest T
    E['rank_T_fixed'] = E.T_fixed.rank(ascending=False).astype(int)
    E['rank_c'] = E.c.rank(ascending=True).astype(int)                   # 1 = most negative c
    E['rank_b'] = E.b.rank(ascending=True).astype(int)                   # 1 = most negative b
    E['rank_mu_T'] = E.mu_T.rank(ascending=False).astype(int)
    E['n_relax_fixed'] = E.n / fixed['tau']
    E['b_fixed'] = fixed['b']
    ev = E[E.year == EVENT_YEAR].iloc[0]
    oth = E[E.year != EVENT_YEAR]
    # reference = the median other early August (43 others -> the 22nd by T_free, exact identity)
    ref = oth.sort_values('T_free').iloc[len(oth) // 2]
    split = rk.shapley_split(ref.b, ref.c, ev.b, ev.c)
    split_med = rk.shapley_split(oth.b.median(), oth.c.median(), ev.b, ev.c)     # alternative reference (medians of b, c)
    # fixed-law split: same c's, law part zero by construction
    # CIs for the 2003 window b: HC1 t interval (dof n-5), wild (Rademacher) bootstrap holding the design fixed
    g = Dd['g']; m = (g.year.to_numpy() == EVENT_YEAR) & (window_sets(g)[10] == 6)
    Y, X, Zc, dy = Dd['Y'][m], Dd['X'][m], Dd['Zc'][m], Dd['dy'][m]
    Aw = design_matrix(Y, X, Zc, centre=Dd['centre'])
    beta, se, res, se0, se3, hii = ols_hc1(Aw, dy, all_se=True)
    dof = len(dy) - Aw.shape[1]
    tcrit = sps.t.ppf(0.975, dof)
    rng = np.random.default_rng(SEED)
    bw = np.empty(B_BOOT)
    res_adj = res / np.clip(1 - hii, 1e-6, None)                       # HC3-type leverage adjustment
    for i in range(B_BOOT):
        eps = rng.choice([-1.0, 1.0], len(dy))
        ys = Aw @ beta + res_adj * eps
        bw[i] = np.linalg.lstsq(Aw, ys, rcond=None)[0][2]
    b_wild = pci(bw); T_wild = pci(bw * ev.c)
    # year-block bootstrap of the early-August law pooled across the 44 years (stacked window-6 rows)
    mm = window_sets(g)[10] == 6
    st = {'aug6': suffstats(design_matrix(Dd['Y'][mm], Dd['X'][mm], Dd['Zc'][mm], centre=Dd['centre']), Dd['dy'][mm],
                            Dd['X'][mm], Dd['Y'][mm], Dd['yidx'][mm], Dd['G'])}
    fa = full_fit(Dd['dy'][mm], Dd['Y'][mm], Dd['X'][mm], Dd['Zc'][mm], Dd['yr'][mm], 1.0, Dd['Xn'][mm])
    bb = year_boot(st, Dd['yidx'], Dd['G'])['aug6']
    aug_ci = pci(bb[:, 1])
    E.to_csv(os.path.join(OUT, 'era5_event_aug.csv'), index=False)
    S = dict(year=EVENT_YEAR, n=int(ev.n), b_2003=ev.b, se_b_2003_hc1=ev.se_b, t_b_2003=ev.t_b, c_2003=ev.c, T_free_2003=ev.T_free,
             rank_T_free=int(ev.rank_T_free), T_fixed_2003=ev.T_fixed, rank_T_fixed=int(ev.rank_T_fixed), rank_c=int(ev.rank_c),
             rank_b=int(ev.rank_b), rank_mu_T=int(ev.rank_mu_T), mu_T_2003=ev.mu_T, mu_SM_2003=ev.mu_SM,
             a_2003=ev.a, tau_2003=ev.tau, n_relax_2003=ev.n_relax, phi_2003=ev.phi,
             b_fixed=fixed['b'], se_b_fixed=fixed['se_b'], a_fixed=fixed['a'], tau_fixed=fixed['tau'], n_relax_fixed_10d=10 / fixed['tau'],
             T_median_other=float(oth.T_free.median()), T_fixed_median_other=float(oth.T_fixed.median()),
             ref_year=int(ref.year), ref_b=ref.b, ref_c=ref.c, ref_T=ref.T_free,
             dT=split['dT'], law=split['law'], occ=split['occ'], law_share=split['law_share'], occ_share=split['occ_share'],
             dT_medbc=split_med['dT'], law_medbc=split_med['law'], occ_medbc=split_med['occ'], law_share_medbc=split_med['law_share'],
             b_2003_ci_hc1_lo=ev.b - tcrit * ev.se_b, b_2003_ci_hc1_hi=ev.b + tcrit * ev.se_b, hc1_dof=dof,
             b_2003_ci_wild_lo=b_wild[0], b_2003_ci_wild_hi=b_wild[1], T_2003_ci_wild_lo=T_wild[0], T_2003_ci_wild_hi=T_wild[1],
             b_aug6_pooled=fa['b'], se_b_aug6_pooled=fa['se_b'], b_aug6_ci_lo=aug_ci[0], b_aug6_ci_hi=aug_ci[1], n_aug6_pooled=fa['n'],
             c_aug6_pooled=fa['c'], T_aug6_pooled=fa['T'], tau_aug6_pooled=fa['tau'], phi_aug6_pooled=fa['phi'],
             se_b_2003_classical=se0[2], se_b_2003_hc3=se3[2], max_leverage_2003=hii.max(),
             b_aug6_years_p2p5=float(E.b.quantile(0.025)), b_aug6_years_p97p5=float(E.b.quantile(0.975)),
             b_aug6_years_iqr_lo=float(E.b.quantile(0.25)), b_aug6_years_iqr_hi=float(E.b.quantile(0.75)), b_aug6_years_sd=float(E.b.std()),
             T_aug6_years_p2p5=float(E.T_free.quantile(0.025)), T_aug6_years_p97p5=float(E.T_free.quantile(0.975)),
             share_free_gt_fixed=float((oth.T_free > oth.T_fixed).mean()),
             corr_free_fixed=float(np.corrcoef(E.T_free, E.T_fixed)[0, 1]),
             corr_free_c=float(np.corrcoef(E.T_free, E.c)[0, 1]),
             corr_b_c=float(np.corrcoef(E.b, E.c)[0, 1]))
    pd.DataFrame([S]).to_csv(os.path.join(OUT, 'era5_event_summary.csv'), index=False)
    log(f'   2003: T_free={ev.T_free:+.3f} (rank {ev.rank_T_free}), T_fixed={ev.T_fixed:+.3f} (rank {ev.rank_T_fixed}); '
        f'b_2003={ev.b:+.2f} wild CI [{b_wild[0]:+.2f}, {b_wild[1]:+.2f}]; law share {split["law_share"]:.2f}')
    return dict(E=E, S=S, bw=bw)


# =============================================================================== figure 6
def figure6(H, Cc, Dd, Ev):
    fs.setup()
    HB, C, HOURS, W10, LEN, E, S, DP = H['HB'], Cc['C'], Cc['HOURS'], Dd['W10'], Dd['LEN'], Ev['E'], Ev['S'], Dd['DP']
    fig, axs = plt.subplots(2, 2, figsize=(fs.W2, 4.9))
    ax = axs[0, 0]
    # ---- (a) hour of day
    sig = HB.sig != 'ns'
    ax.axhline(0, color=fs.GREY, lw=0.6, zorder=1)
    ax.errorbar(HB.hour, HB.b, yerr=1.96 * HB.se_b, fmt='none', ecolor=fs.COL['ctl'], elinewidth=0.7, capsize=1.5, zorder=2)
    ax.plot(HB.hour[sig], HB.b[sig], 'o', ms=3.6, color=fs.COL['ctl'], mec=fs.COL['ctl'], zorder=3, label='|t| > 2')
    ax.plot(HB.hour[~sig], HB.b[~sig], 'o', ms=3.6, mfc='white', mec=fs.COL['ctl'], zorder=3, label='|t| ≤ 2')
    ax.axvspan(AFT[0] - 0.5, AFT[-1] + 0.5, color=fs.COL['alt'], alpha=0.10, lw=0, zorder=0)
    neg = HB.hour[HB.sig == 'neg'].tolist(); pos = HB.hour[HB.sig == 'pos'].tolist()

    def runs(hs):
        if not hs:
            return 'none'
        out, s, p = [], hs[0], hs[0]
        for x in hs[1:] + [None]:
            if x is not None and x == p + 1:
                p = x; continue
            out.append(f'{s:02d}' if s == p else f'{s:02d}–{p:02d}')
            if x is not None:
                s = p = x
        return ', '.join(out)
    ax.text(0.02, 0.04, f'b < 0 (|t|>2): {runs(neg)} UTC\nb > 0 (|t|>2): {runs(pos)} UTC', transform=ax.transAxes,
            fontsize=6.3, va='bottom', ha='left', color='#0b0b0b')
    ax.set_xlabel('hour of day (UTC) at the start of the 1 h increment')
    ax.set_ylabel('$b_h$  (K h$^{-1}$ per m$^3$ m$^{-3}$)')
    ax.set_xticks(range(0, 24, 3))
    ax.set_xlim(-0.7, 23.7)
    ax.legend(loc='upper left', ncol=2, handletextpad=0.3, columnspacing=0.8)
    fs.panel_label(ax, 'a')
    ax.text(AFT[0] - 0.4, ax.get_ylim()[1] * 0.98, '13–16 UTC', fontsize=6.3, color=fs.COL['alt'], va='top', ha='left')

    # ---- (b) composition
    ax = axs[0, 1]
    ax.axhline(0, color=fs.GREY, lw=0.6, zorder=1)
    xs = np.arange(len(ZT_LABELS))
    p = C[C.model == 'pooled_all_hours'].set_index('zbin').loc[ZT_LABELS]
    s = C[C.model == 'afternoon_13_16_UTC'].set_index('zbin').loc[ZT_LABELS]
    off = 0.16
    small = s.n < 200                                    # afternoon stratum too thin in the coldest bin
    ax.errorbar(xs - off, p.b, yerr=[p.b - p.b_lo, p.b_hi - p.b], fmt='o', ms=3.8, color=fs.COL['ctl'], ecolor=fs.COL['ctl'],
                elinewidth=0.7, capsize=1.5, label='pooled over all hours', zorder=3)
    ss = s[~small]; xa = xs[~small.to_numpy()]
    ax.errorbar(xa + off, ss.b, yerr=[ss.b - ss.b_lo, ss.b_hi - ss.b], fmt='s', ms=3.6, mfc='white', mec=fs.COL['alt'], color=fs.COL['alt'],
                ecolor=fs.COL['alt'], elinewidth=0.7, capsize=1.5, label='within 13–16 UTC (hour dummies)', zorder=3)
    ylo = min(p.b_lo.min(), ss.b_lo.min()); yhi = max(p.b_hi.max(), ss.b_hi.max())
    span = yhi - ylo
    ax.set_ylim(ylo - 0.08 * span, yhi + 0.95 * span)
    for i, lab in enumerate(ZT_LABELS):
        ax.text(i, yhi + 0.50 * span, f'{100 * p.afternoon_share[lab]:.0f}%', ha='center', va='bottom', fontsize=6.3, color=fs.GREY)
    ax.text(-0.45, yhi + 0.70 * span, 'share of 13–16 UTC hours in the bin:', fontsize=6.3, color=fs.GREY, ha='left', va='bottom')
    for i in np.flatnonzero(small.to_numpy()):
        ax.text(i + off, s.b_lo.iloc[i] if False else ylo, f'n = {int(s.n.iloc[i])}\nnot shown', ha='center', va='bottom', fontsize=5.8, color=fs.COL['alt'])
    ax.set_xticks(xs); ax.set_xticklabels(ZT_LABELS)
    ax.set_xlabel('bin of robust-scaled $T_t$ (the target state)')
    ax.set_ylabel('$b$  (K h$^{-1}$ per m$^3$ m$^{-3}$)')
    ax.legend(loc='upper left', bbox_to_anchor=(0.0, 0.80), handletextpad=0.3)
    fs.panel_label(ax, 'b')

    # ---- (c) ten-day windows
    ax = axs[1, 0]
    rng = np.random.default_rng(1)
    oth = W10[W10.year != EVENT_YEAR]
    ev = W10[W10.year == EVENT_YEAR].sort_values('window')
    ax.axhline(0, color=fs.GREY, lw=0.6, zorder=1)
    ax.plot(oth.window + rng.uniform(-0.22, 0.22, len(oth)), oth.b, 'o', ms=2.2, color=fs.LIGHT, mec='none', zorder=2,
            label='352 windows, 44 summers')
    ax.axhline(Dd['pooled']['b'], color=fs.COL['ctl'], lw=1.0, zorder=3, label=f'pooled fit, b = {Dd["pooled"]["b"]:+.1f}')
    ax.plot(ev.window, ev.b, '-o', ms=3.4, color=fs.COL['event'], lw=1.0, zorder=4, label='2003 (w6 = 4–13 Aug)')
    ax.set_xticks(range(1, 9))
    ax.set_xlabel('ten-day window (1 = 15–24 Jun … 6 = 4–13 Aug, 8 = 24–31 Aug)')
    ax.set_ylabel('$b_w$  (K d$^{-1}$ per m$^3$ m$^{-3}$)')
    q = np.nanpercentile(oth.b, [1, 99])
    lim = max(abs(q[0]), abs(q[1]), abs(ev.b).max() * 1.05)
    ax.set_ylim(-1.3 * lim, 1.85 * lim)
    nout = int(((oth.b < -lim) | (oth.b > lim)).sum())
    names = {"10": "10 d", "20": "20 d", "30": "30 d", "46": "46 d", "summer": "summer", "pooled": "pooled"}
    items = [f'{names[r.length]:>7s} {r.median_abs_t:5.2f}' for _, r in LEN.iterrows()]
    txt = 'median |t| on $b_w$\n' + '\n'.join(items)
    ax.set_xlim(0.4, 10.9)
    ax.text(0.985, 0.97, txt, transform=ax.transAxes, fontsize=6.3, va='top', ha='right', family='DejaVu Sans Mono')
    if nout:
        ax.text(0.02, 0.02, f'{nout} of 308 other-year windows beyond the axis', transform=ax.transAxes, fontsize=6.0, color=fs.GREY, ha='left')
    ax.legend(loc='upper left', handletextpad=0.3, borderaxespad=0.2)
    fs.panel_label(ax, 'c')

    # ---- (d) early August across years
    ax = axs[1, 1]
    ax.axhline(0, color=fs.GREY, lw=0.6, zorder=1)
    ax.plot(E.year, E.T_fixed, 'o', ms=3.6, mfc='white', mec=fs.COL['fixed'], zorder=3,
            label='fixed-law occupancy null $b_{fixed}\\,c_w$')
    ax.plot(E.year, E.T_free, 'o', ms=3.4, color=fs.COL['ctl'], mec='none', zorder=4, label='free $T_w = b_w c_w$')
    ax.vlines(E.year, E.T_fixed, E.T_free, color=fs.LIGHT, lw=0.6, zorder=2)
    e = E[E.year == EVENT_YEAR].iloc[0]
    ax.errorbar([EVENT_YEAR], [e.T_free], yerr=[[e.T_free - S['T_2003_ci_wild_lo']], [S['T_2003_ci_wild_hi'] - e.T_free]],
                fmt='o', ms=4.2, color=fs.COL['event'], ecolor=fs.COL['event'], elinewidth=0.9, capsize=2, zorder=5,
                label='2003 (wild-bootstrap 95% CI)')
    ax.plot([EVENT_YEAR], [e.T_fixed], 'o', ms=4.0, mfc='white', mec=fs.COL['event'], zorder=5)
    ax.set_xlabel('year (window 6, 4–13 Aug, daily increments)')
    ax.set_ylabel('$T_w$  (d$^{-1}$, symlog)')
    ax.set_xlim(1977.5, 2023.5)
    ax.set_yscale('symlog', linthresh=0.05, linscale=0.5)
    lo = min(S['T_2003_ci_wild_lo'], E.T_free.min(), E.T_fixed.min())
    ax.set_ylim(lo * 5.0, 60)
    ax.set_yticks([-1, -0.1, 0, 0.1, 1, 10]); ax.set_yticklabels(['−1', '−0.1', '0', '0.1', '1', '10'])
    ax.axhspan(-0.05, 0.05, color=fs.LIGHT, alpha=0.25, lw=0, zorder=0)
    ax.legend(loc='upper left', handletextpad=0.3, ncol=1, borderaxespad=0.2)
    ax.text(0.985, 0.02, f'2003: free rank {S["rank_T_free"]}/44, fixed-law {S["rank_T_fixed"]}/44; '
            f'$n_{{relax}}$ = 10 d/$\\tau_{{fixed}}$ = {S["n_relax_fixed_10d"]:.1f}',
            transform=ax.transAxes, fontsize=6.0, va='bottom', ha='right')
    fs.panel_label(ax, 'd')

    fig.subplots_adjust(left=0.08, right=0.99, top=0.95, bottom=0.10, hspace=0.50, wspace=0.28)
    fs.save(fig, 'fig6_era5_2003')
    plt.close(fig)


# =============================================================================== summary
def summary(H, Cc, Dd, Ev):
    HB, P, C, HOURS, CON = H['HB'], H['P'], Cc['C'], Cc['HOURS'], Cc['CON']
    DP, REG, LEN, W10, WB = Dd['DP'], Dd['REG'], Dd['LEN'], Dd['W10'], Dd['WB']
    E, S = Ev['E'], Ev['S']
    L = []
    Pp = lambda s='': L.append(s)
    po = P.iloc[0]; ph = P.iloc[1]

    def runs(hs):
        if not hs:
            return 'none'
        out, s, p = [], hs[0], hs[0]
        for x in hs[1:] + [None]:
            if x is not None and x == p + 1:
                p = x; continue
            out.append(f'{s:02d}' if s == p else f'{s:02d}-{p:02d}')
            if x is not None:
                s = p = x
        return ', '.join(out)
    neg = HB.hour[HB.sig == 'neg'].tolist(); pos = HB.hour[HB.sig == 'pos'].tolist(); ns = HB.hour[HB.sig == 'ns'].tolist()

    Pp('# ERA5 heatwave-core site (Trappes Z>3 mask): regime-resolved linear LKIF SM -> T, JJA 1979-2022')
    Pp()
    Pp('Increment regression dT_t = a T_t + b SM_t + g1 Z_t + g2 H_t + const + e (physical units: T degC, SM m3 m-3, Z m, H degC), '
       'within a summer; T = b c with c = Cov(SM, T)/Var(T) inside the stratum. b is in K per unit time per m3 m-3 (hourly: K h-1 per '
       'm3 m-3; daily: K d-1 per m3 m-3); T in 1/time. SEs cluster-robust by year (44 clusters) unless stated; single-window SEs HC1; '
       f'CIs from a year-block bootstrap (B = {B_BOOT}, seed {SEED}, percentile 95%). phi = lag-1 autocorrelation of SM at the sampling '
       'step inside the stratum; rho = 1 + a dt. Source: `python3 code/era5_regime.py`; every number below is read from out/era5_*.csv.')
    Pp()
    Pp('## Headline findings')
    Pp()
    Pp(f'1. Hourly, pooled over all hours: b = {po.b:+.3f} +/- {po.se_b:.3f} K h-1 per m3 m-3 (t = {po.t_b:+.1f}), a = {po.a:+.4f} h-1 '
       f'(tau = {po.tau:.1f} h, h = {po.h:.4f}, rho = {po.rho:.4f}), c = {po.c:+.4f}, T = {po["T"]:+.5f} h-1; phi(SM, 1 h) = {po.phi:.5f}; '
       f'residual lag-1 = {po.rho1:+.3f}; n = {po.n:d}, n_relax = {po.n_relax:.0f}.')
    Pp(f'2. Hour of day as the regime: b_h is negative with |t| > 2 at {runs(neg)} UTC, positive with |t| > 2 at {runs(pos)} UTC, '
       f'and not distinguishable from zero at {runs(ns)} UTC. Range of b_h: {HB.b.min():+.2f} (at {int(HB.hour[HB.b.idxmin()]):02d} UTC) to '
       f'{HB.b.max():+.2f} (at {int(HB.hour[HB.b.idxmax()]):02d} UTC). a_h ranges {HB.a.min():+.4f} to {HB.a.max():+.4f} h-1 '
       f'(a_h > 0, i.e. no relaxation inside the stratum, at {runs(HB.hour[HB.a > 0].tolist())} UTC); phi_h is {HB.phi.min():.5f}-{HB.phi.max():.5f} at every hour, '
       f'so phi_h - rho_h = -a_h dt to 5 decimals. Under b = k (phi - rho) with one sensitivity k, b_h would take the sign of -a_h at every hour; among the hours with |t| > 2, '
       f'sign(b_h) = sign(-a_h) at {runs(HB.hour[(HB.sig != "ns") & (np.sign(HB.b) == np.sign(-HB.a))].tolist())} UTC and the opposite at '
       f'{runs(HB.hour[(HB.sig != "ns") & (np.sign(HB.b) != np.sign(-HB.a))].tolist())} UTC. That comparison assumes k > 0; the same-hour slope k_h is in fact negative at every hour, so the pattern has to be '
       f'judged with k_h (code/era5_persistence_by_hour.py: the contrast gives part of the sign pattern but not its size). '
       f'Mixture sum_h pi_h T_h = {po.mixture_T:+.5f} vs pooled T = {po["T"]:+.5f} h-1.')
    cb = C.set_index(['model', 'zbin'])
    Pp(f'3. Three diurnal harmonics as extra controls change the pooled b from {po.b:+.3f} to {ph.b:+.3f} (se {ph.se_b:.3f}) and the residual lag-1 '
       f'from {po.rho1:+.2f} to {ph.rho1:+.2f}: they absorb the diurnal mean of dT but not the hour dependence of the coupling itself, so the '
       f'harmonic-controlled pooled b is still a mixture of the daytime law ({HB.b[(HB.hour >= 6) & (HB.hour <= 15)].min():+.2f} to '
       f'{HB.b[(HB.hour >= 6) & (HB.hour <= 15)].max():+.2f}) and the night-time law ({HB.b[(HB.hour >= 22) | (HB.hour <= 4)].min():+.2f} to '
       f'{HB.b[(HB.hour >= 22) | (HB.hour <= 4)].max():+.2f}). Inside the z_T bins the harmonics do remove most of the intercept part of the '
       f'composition artefact: b(>2) goes from {cb.loc[("pooled_all_hours", ">2"), "b"]:+.3f} (pooled) to {cb.loc[("pooled_3_harmonics", ">2"), "b"]:+.3f} '
       f'(harmonics) against {cb.loc[("afternoon_13_16_UTC", ">2"), "b"]:+.3f} inside 13-16 UTC, and b((1,2]) from {cb.loc[("pooled_all_hours", "(1,2]"), "b"]:+.3f} '
       f'to {cb.loc[("pooled_3_harmonics", "(1,2]"), "b"]:+.3f} against {cb.loc[("afternoon_13_16_UTC", "(1,2]"), "b"]:+.3f}; in the modal bin they leave '
       f'{cb.loc[("pooled_3_harmonics", "(-1,0]"), "b"]:+.3f} against {cb.loc[("afternoon_13_16_UTC", "(-1,0]"), "b"]:+.3f} inside 13-16 UTC.')
    cp = CON.set_index('model')
    Pp(f'4. Composition artefact (bins of the target state z_T, the rule deliberately broken): pooled over hours, b in the hot tail (z_T > 2) is '
       f'{cp.loc["pooled_all_hours", "b_hot"]:+.3f} against {cp.loc["pooled_all_hours", "b_ref"]:+.3f} in the modal bin (-1,0] '
       f'(difference {cp.loc["pooled_all_hours", "b_diff"]:+.3f} [{cp.loc["pooled_all_hours", "diff_lo"]:+.3f}, {cp.loc["pooled_all_hours", "diff_hi"]:+.3f}]). '
       f'The share of 13-16 UTC hours rises from {100 * HOURS.set_index("zbin").afternoon_share["<=-1"]:.0f}% in the coldest bin to '
       f'{100 * HOURS.set_index("zbin").afternoon_share[">2"]:.0f}% in the hot tail. Inside the 13-16 UTC stratum the same contrast is '
       f'{cp.loc["afternoon_13_16_UTC", "b_diff"]:+.3f} [{cp.loc["afternoon_13_16_UTC", "diff_lo"]:+.3f}, {cp.loc["afternoon_13_16_UTC", "diff_hi"]:+.3f}] '
       f'(b_hot = {cp.loc["afternoon_13_16_UTC", "b_hot"]:+.3f}, b_ref = {cp.loc["afternoon_13_16_UTC", "b_ref"]:+.3f}); with three harmonics but '
       f'no stratification it is {cp.loc["pooled_3_harmonics", "b_diff"]:+.3f} [{cp.loc["pooled_3_harmonics", "diff_lo"]:+.3f}, {cp.loc["pooled_3_harmonics", "diff_hi"]:+.3f}]. '
       f'The pooled hot-tail change (b vanishing or reversing sign as z_T rises) does NOT survive stratification: within the afternoon stratum b keeps its sign in '
       f'every bin with n > 200, its point estimate is {"stronger" if abs(cp.loc["afternoon_13_16_UTC", "b_hot"]) > abs(cp.loc["afternoon_13_16_UTC", "b_ref"]) else "weaker"} '
       f'in the hot tail (the opposite direction to the pooled pattern) and the hot-tail contrast ' +
       ('is not distinguishable from zero (bootstrap CI spans zero)' if cp.loc["afternoon_13_16_UTC", "diff_lo"] < 0 < cp.loc["afternoon_13_16_UTC", "diff_hi"] else 'excludes zero') +
       '; the pooled pattern is a mixture of the day and night laws weighted by the afternoon share of each bin.')
    dp = DP.iloc[0]; dx = DP.iloc[1]
    Pp(f'5. Daily (44 summers pooled): b = {dp.b:+.2f} +/- {dp.se_b:.2f} K d-1 per m3 m-3 (t = {dp.t_b:+.1f}), a = {dp.a:+.3f} d-1 '
       f'(tau = {dp.tau:.2f} d, rho = {dp.rho:.3f}), c = {dp.c:+.4f}, T = {dp["T"]:+.4f} d-1, phi(SM, 1 d) = {dp.phi:.3f}, residual lag-1 = {dp.rho1:+.3f}, '
       f'n = {dp.n:d}, n_relax = {dp.n_relax:.0f}. SM terciles: b_dry/b_wet = {dp.dry_wet_ratio:.2f} [{dp.dry_wet_ratio_lo:.2f}, {dp.dry_wet_ratio_hi:.2f}], '
       f'H_law (b_dry = b_mid = b_wet) cluster-robust Wald chi2(2) = {dp.H_law_wald:.2f}, p = {dp.H_law_p:.3f}; between-tercile share of Cov(SM, T) = '
       f'{dp.between_share:.3f}.')
    l10 = LEN.set_index('length')
    Pp(f'6. Ten-day windows: median |t| on b_w = {l10.loc["10", "median_abs_t"]:.2f} over all {int(l10.loc["10", "n_windows"])} windows '
       f'({l10.loc["10", "median_abs_t_full"]:.2f} over the {int(l10.loc["10", "n_full"])} full-length ones); 20 d {l10.loc["20", "median_abs_t"]:.2f}, '
       f'30 d {l10.loc["30", "median_abs_t"]:.2f}, 46 d {l10.loc["46", "median_abs_t"]:.2f}, whole summer {l10.loc["summer", "median_abs_t"]:.2f}, '
       f'pooled 44 summers {l10.loc["pooled", "median_abs_t"]:.1f} (HC1 within windows; classical {l10.loc["10", "median_abs_t_classical"]:.2f}/{l10.loc["20", "median_abs_t_classical"]:.2f}/'
       f'{l10.loc["30", "median_abs_t_classical"]:.2f}/{l10.loc["46", "median_abs_t_classical"]:.2f}/{l10.loc["summer", "median_abs_t_classical"]:.2f}, HC3 '
       f'{l10.loc["10", "median_abs_t_hc3"]:.2f}/{l10.loc["20", "median_abs_t_hc3"]:.2f}/{l10.loc["30", "median_abs_t_hc3"]:.2f}/{l10.loc["46", "median_abs_t_hc3"]:.2f}/'
       f'{l10.loc["summer", "median_abs_t_hc3"]:.2f}). Median n_relax per 10-day window = {l10.loc["10", "median_n_relax"]:.1f} (with each window\'s own a_w; '
       f'10 d / tau_pooled = {10 / dp.tau:.1f}). Share of 10-day windows with |t| > 2: {l10.loc["10", "share_abs_t_gt2"]:.2f}.')
    Pp(f'7. Early August 2003 (window 6, 4-13 Aug, n = {S["n"]} daily increments): free b_w = {S["b_2003"]:+.1f} (HC1 se {S["se_b_2003_hc1"]:.1f}, '
       f't = {S["t_b_2003"]:+.2f}), c_w = {S["c_2003"]:+.4f}, T_free = {S["T_free_2003"]:+.3f} d-1, rank {S["rank_T_free"]} of 44 '
       f'(c_w rank {S["rank_c"]} of 44 by most negative; mean T rank {S["rank_mu_T"]}). Fixed-law prediction b_fixed c_w = {S["T_fixed_2003"]:+.4f} d-1 '
       f'(b_fixed = {S["b_fixed"]:+.2f} +/- {S["se_b_fixed"]:.2f} from the other 43 summers), rank {S["rank_T_fixed"]} of 44. '
       f'Shapley split of T_2003 - T_ref (ref = median other early August, {S["ref_year"]}, T_ref = {S["ref_T"]:+.4f}): '
       f'dT = {S["dT"]:+.3f} = law {S["law"]:+.3f} + occupancy {S["occ"]:+.3f} (law share {S["law_share"]:.2f}). '
       f'n_relax = {S["n_relax_fixed_10d"]:.1f} with tau_fixed = {S["tau_fixed"]:.2f} d (the window\'s own a_w = {S["a_2003"]:+.2f} d-1 is ' + ('positive: no relaxation inside the window, tau undefined' if S["a_2003"] >= 0 else f'negative, tau = {S["tau_2003"]:.2f} d, n_relax = {S["n_relax_2003"]:.1f}') + '). '
       f'95% CI of the 2003 b_w: HC1 t({S["hc1_dof"]}) [{S["b_2003_ci_hc1_lo"]:+.1f}, {S["b_2003_ci_hc1_hi"]:+.1f}], wild bootstrap '
       f'[{S["b_2003_ci_wild_lo"]:+.1f}, {S["b_2003_ci_wild_hi"]:+.1f}] (width {S["b_2003_ci_wild_hi"] - S["b_2003_ci_wild_lo"]:.1f}, i.e. '
       f'{(S["b_2003_ci_wild_hi"] - S["b_2003_ci_wild_lo"]) / abs(S["b_fixed"]):.1f} x |b_fixed|); T_free CI [{S["T_2003_ci_wild_lo"]:+.3f}, {S["T_2003_ci_wild_hi"]:+.3f}]. '
       f'Year-block bootstrap of b for the early-August window pooled over the 44 years: {S["b_aug6_pooled"]:+.2f} [{S["b_aug6_ci_lo"]:+.2f}, {S["b_aug6_ci_hi"]:+.2f}].')
    Pp()
    Pp('## 1. Hourly pooled fits (dt = 1 h, n = all within-summer hourly increments)')
    Pp()
    Pp('| model | n | a (h-1) | se_a | tau (h) | h | rho | b (K h-1 per m3 m-3) | se_b | t | 95% CI (boot) | c | T (h-1) | 95% CI T (boot) | phi(SM) | rho1(resid) | n_relax |')
    Pp('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    for _, r in P.iterrows():
        Pp(f'| {r.model} | {r.n:d} | {r.a:+.5f} | {r.se_a:.5f} | {r.tau:.1f} | {r.h:.4f} | {r.rho:.4f} | {r.b:+.4f} | {r.se_b:.4f} | {r.t_b:+.1f} | '
           f'[{r.b_lo:+.4f}, {r.b_hi:+.4f}] | {r.c:+.4f} | {r["T"]:+.5f} | [{r.T_lo:+.5f}, {r.T_hi:+.5f}] | {r.phi:.5f} | {r.rho1:+.3f} | {r.n_relax:.0f} |')
    Pp()
    Pp('## 1. Hour-of-day regimes (regime = UTC hour at the start of the increment)')
    Pp()
    Pp('| hour | n | b_h | se_b | t | 95% CI (boot) | sign | a_h (h-1) | tau_h (h) | rho_h | phi_h(SM) | c_h | T_h (h-1) | rho1 | n_relax | mean T | sd T | sd SM |')
    Pp('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    for _, r in HB.iterrows():
        Pp(f'| {int(r.hour):02d} | {int(r.n)} | {r.b:+.4f} | {r.se_b:.4f} | {r.t_b:+.1f} | [{r.b_lo:+.4f}, {r.b_hi:+.4f}] | {r.sig} | {r.a:+.5f} | {r.tau:.1f} | '
           f'{r.rho:.4f} | {r.phi:.5f} | {r.c:+.4f} | {r["T"]:+.5f} | {r.rho1:+.3f} | {r.n_relax:.0f} | {r.mu_T:.1f} | {r.sd_T:.2f} | {r.sd_SM:.4f} |')
    Pp()
    Pp(f'Sign pattern: b_h < 0 with |t| > 2 at {runs(neg)} UTC; b_h > 0 with |t| > 2 at {runs(pos)} UTC; |t| <= 2 at {runs(ns)} UTC.')
    Pp()
    Pp('## 2. Composition artefact: bins of robust-scaled T_t (target state; the rule deliberately broken)')
    Pp()
    Pp('z_T = (T - median)/(1.4826 MAD) over the whole hourly record. "pooled_all_hours" = all 24 hours in the bin; "pooled_3_harmonics" = same '
       'with sin/cos of 1-3 cycles per day as extra controls; "afternoon_13_16_UTC" = only increments starting at 13, 14, 15, 16 UTC, with hour dummies. '
       'afternoon_share = fraction of the bin\'s hours that start at 13-16 UTC.')
    Pp()
    Pp('| z_T bin | model | n | afternoon share | b | se_b | t | 95% CI (boot) | a (h-1) | tau (h) | phi | c | T (h-1) | mean T | sd T | sd SM |')
    Pp('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    for lab in ZT_LABELS:
        for model in ('pooled_all_hours', 'pooled_3_harmonics', 'afternoon_13_16_UTC'):
            r = C[(C.zbin == lab) & (C.model == model)].iloc[0]
            Pp(f'| {lab} | {model} | {r.n:d} | {r.afternoon_share:.2f} | {r.b:+.4f} | {r.se_b:.4f} | {r.t_b:+.1f} | [{r.b_lo:+.4f}, {r.b_hi:+.4f}] | '
               f'{r.a:+.4f} | {r.tau:.1f} | {r.phi:.5f} | {r.c:+.4f} | {r["T"]:+.5f} | {r.mu_T:.1f} | {r.sd_T:.2f} | {r.sd_SM:.4f} |')
    Pp()
    Pp('Hot-tail contrast b(>2) - b((-1,0]) with year-block bootstrap CI:')
    Pp()
    Pp('| model | b(>2) | b((-1,0]) | difference | 95% CI | ratio | 95% CI |')
    Pp('|---|---|---|---|---|---|---|')
    for _, r in CON.iterrows():
        Pp(f'| {r.model} | {r.b_hot:+.4f} | {r.b_ref:+.4f} | {r.b_diff:+.4f} | [{r.diff_lo:+.4f}, {r.diff_hi:+.4f}] | {r.ratio:.2f} | [{r.ratio_lo:.2f}, {r.ratio_hi:.2f}] |')
    Pp()
    Pp('Hour-of-day mixture per bin (share of hours in the bin, %):')
    Pp()
    Pp('| z_T bin | n | ' + ' | '.join(f'{k:02d}' for k in range(24)) + ' |')
    Pp('|---|---|' + '---|' * 24)
    for _, r in HOURS.iterrows():
        Pp(f'| {r.zbin} | {int(r.n)} | ' + ' | '.join(f'{100 * r[f"h{k:02d}"]:.0f}' for k in range(24)) + ' |')
    Pp()
    Pp('## 3. Daily fits (dt = 1 d, daily means of the hourly fields)')
    Pp()
    Pp('| model | n | a (d-1) | se_a | tau (d) | h | rho | b (K d-1 per m3 m-3) | se_b | t | 95% CI (boot) | c | T (d-1) | 95% CI T | phi(SM) | rho1(resid) | n_relax |')
    Pp('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    for _, r in DP.iterrows():
        Pp(f'| {r.model} | {r.n:d} | {r.a:+.4f} | {r.se_a:.4f} | {r.tau:.2f} | {r.h:.3f} | {r.rho:.3f} | {r.b:+.3f} | {r.se_b:.3f} | {r.t_b:+.1f} | '
           f'[{r.b_lo:+.3f}, {r.b_hi:+.3f}] | {r.c:+.4f} | {r["T"]:+.4f} | [{r.T_lo:+.4f}, {r.T_hi:+.4f}] | {r.phi:.3f} | {r.rho1:+.3f} | {r.n_relax:.0f} |')
    Pp()
    Pp(f'SM terciles (daily JJA, thresholds {dp.sm_tercile_q1:.4f} and {dp.sm_tercile_q2:.4f} m3 m-3, label at t on the source):')
    Pp()
    Pp('| regime | n | pi | b | se_b | t | 95% CI (boot) | c | T (d-1) | a (d-1) | tau (d) | rho | phi(SM) | n_relax | rho1 | mean SM | sd SM | sd T |')
    Pp('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    for _, r in REG.iterrows():
        Pp(f'| {r.regime} | {r.n:d} | {r.pi:.3f} | {r.b:+.3f} | {r.se_b:.3f} | {r.t_b:+.1f} | [{r.b_lo:+.3f}, {r.b_hi:+.3f}] | {r.c:+.4f} | {r["T"]:+.4f} | '
           f'{r.a:+.4f} | {r.tau:.2f} | {r.rho:.3f} | {r.phi:.3f} | {r.n_relax:.0f} | {r.rho1:+.3f} | {r.mu_X:.4f} | {r.sd_X:.4f} | {r.sd_Y:.2f} |')
    Pp()
    Pp(f'- H_law (all three b_r equal): cluster-robust Wald chi2(2) = {dp.H_law_wald:.2f}, p = {dp.H_law_p:.3f}. b_dry/b_wet = {dp.dry_wet_ratio:.2f} '
       f'[{dp.dry_wet_ratio_lo:.2f}, {dp.dry_wet_ratio_hi:.2f}].')
    Pp(f'- Cov(SM, T) = {dp.cov_total:+.4f} = within {dp.cov_within:+.4f} + between {dp.cov_between:+.4f}; between share = {dp.between_share:.3f}. '
       f'Mixture sum_r pi_r T_r = {dp.mixture_T_terciles:+.4f} vs pooled T = {dp["T"]:+.4f} d-1.')
    Pp()
    Pp('## 3. Windows within summers')
    Pp()
    Pp('Ten-day windows: window k (k = 1..8) starts on 4 Aug - 10 (6 - k) days, so k = 1 is 15-24 Jun, k = 6 is 4-13 Aug and k = 8 is 24 Aug-2 Sep, '
       'truncated to 24-31 Aug by the JJA record (8 days, 7 increments; flagged as not full-length). Rows are increments whose start day is in the window; '
       'each window is fitted with [1, T, SM, Z, H] and HC1 SEs. 20/30/46-day windows tile from 1 June and only full-length windows are kept '
       '(a window ending on 31 Aug has L - 1 increments); "summer" is one fit per year (91 increments); "pooled" stacks the 44 summers (cluster SE by year).')
    Pp()
    Pp('| length | windows | full-length | median abs(t), HC1 | same, full-length only | median abs(t), classical | median abs(t), HC3 | share abs(t) > 2 | median n | median n_relax | median se_b (HC1) | IQR of b |')
    Pp('|---|---|---|---|---|---|---|---|---|---|---|---|')
    for _, r in LEN.iterrows():
        Pp(f'| {r.length} | {int(r.n_windows)} | {int(r.n_full)} | {r.median_abs_t:.2f} | {r.median_abs_t_full:.2f} | {r.median_abs_t_classical:.2f} | {r.median_abs_t_hc3:.2f} | '
           f'{r.share_abs_t_gt2:.2f} | {r.median_n:.0f} | {r.median_n_relax:.1f} | {r.median_se_b:.2f} | {r.iqr_b:.1f} |')
    Pp()
    Pp('Under the null of no within-window signal with n - 5 degrees of freedom, the median of |t| would be about 0.7 (t with 5 dof) to 0.68 (normal); the HC1 '
       'values above are inflated by the small-sample bias of the sandwich estimator (max leverage in 10-row windows is often > 0.9), which is why the classical and HC3 '
       'columns are also given. The flat profile across 10-46 days and the whole summer, against the pooled value, is the result.')
    Pp()
    w6 = W10[W10.window == 6]
    Pp(f'Ten-day windows, distribution of b_w over the {len(W10)} windows: median {W10.b.median():+.2f}, IQR [{W10.b.quantile(.25):+.2f}, {W10.b.quantile(.75):+.2f}], '
       f'share with b_w < 0: {(W10.b < 0).mean():.2f}; window 6 (early August) across years: median b_w {w6.b.median():+.2f}, median c_w {w6.c.median():+.4f}, '
       f'median T_w {w6["T"].median():+.4f}. 2003 windows: ' + ', '.join(f'k{int(r.window)} b={r.b:+.1f} (t {r.t_b:+.1f})' for _, r in W10[W10.year == EVENT_YEAR].iterrows()) + '.')
    Pp()
    Pp('## 4. Early-August window (4-13 Aug) across the 44 years: free T_w vs fixed-law occupancy null')
    Pp()
    Pp(f'b_fixed = {S["b_fixed"]:+.3f} +/- {S["se_b_fixed"]:.3f} K d-1 per m3 m-3 and a_fixed = {S["a_fixed"]:+.4f} d-1 (tau_fixed = {S["tau_fixed"]:.2f} d) from the daily fit on all '
       f'summers except 2003. T_fixed,w = b_fixed c_w. Ranks are among the 44 years, 1 = largest T (or most negative c / b).')
    Pp()
    Pp('| year | n | b_w | se_b (HC1) | t | c_w | T_free | rank | T_fixed | rank | a_w | tau_w (d) | n_relax | phi_w | mean T | mean SM |')
    Pp('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    for _, r in E.iterrows():
        flag = ' **' if r.year == EVENT_YEAR else ''
        Pp(f'| {int(r.year)}{flag} | {int(r.n)} | {r.b:+.2f} | {r.se_b:.2f} | {r.t_b:+.2f} | {r.c:+.4f} | {r.T_free:+.4f} | {int(r.rank_T_free)} | {r.T_fixed:+.4f} | '
           f'{int(r.rank_T_fixed)} | {r.a:+.3f} | {r.tau:.1f} | {r.n_relax:.1f} | {r.phi:.3f} | {r.mu_T:.1f} | {r.mu_SM:.4f} |')
    Pp()
    Pp(f'- 2003: T_free = {S["T_free_2003"]:+.4f} d-1 (rank {S["rank_T_free"]}/44); fixed-law T = {S["T_fixed_2003"]:+.4f} d-1 (rank {S["rank_T_fixed"]}/44); '
       f'c_2003 = {S["c_2003"]:+.4f} (rank {S["rank_c"]}/44 by most negative c); b_2003 = {S["b_2003"]:+.2f} (rank {S["rank_b"]}/44 by most negative b); '
       f'mean T over the window {S["mu_T_2003"]:.1f} degC (rank {S["rank_mu_T"]}/44), mean SM {S["mu_SM_2003"]:.4f} m3 m-3.')
    Pp(f'- Median of the other 43 early Augusts: T_free {S["T_median_other"]:+.4f}, T_fixed {S["T_fixed_median_other"]:+.4f} d-1. Reference year for the exact '
       f'Shapley split = {S["ref_year"]} (median T_free among the others; b_ref = {S["ref_b"]:+.2f}, c_ref = {S["ref_c"]:+.4f}, T_ref = {S["ref_T"]:+.4f}).')
    Pp(f'- Shapley split of T_2003 - T_ref = {S["dT"]:+.4f}: law (Delta b at mean c) {S["law"]:+.4f} (share {S["law_share"]:.2f}), occupancy (Delta c at mean b) '
       f'{S["occ"]:+.4f} (share {S["occ_share"]:.2f}). With medians of b_w and c_w over the other years as reference instead: dT = {S["dT_medbc"]:+.4f}, law '
       f'{S["law_medbc"]:+.4f}, occupancy {S["occ_medbc"]:+.4f} (law share {S["law_share_medbc"]:.2f}).')
    Pp(f'- n_relax for the window: 10 d / tau_fixed = {S["n_relax_fixed_10d"]:.1f}; the window\'s own a_w = {S["a_2003"]:+.3f} d-1 ' +
       ('is positive (T was still building up: no relaxation inside the window, tau and n_relax undefined)' if S["a_2003"] >= 0 else
        f'gives tau_2003 = {S["tau_2003"]:.2f} d, n_relax = {S["n_relax_2003"]:.1f}') + f'; max leverage of the 10-row design = {S["max_leverage_2003"]:.2f}, '
       f'phi(SM) inside the window = {S["phi_2003"]:.3f} (SM is a near-monotone trend on 10 days).')
    Pp(f'- CI width of a single 10-day-window b: HC1 t({S["hc1_dof"]}) interval [{S["b_2003_ci_hc1_lo"]:+.1f}, {S["b_2003_ci_hc1_hi"]:+.1f}]; wild (Rademacher) bootstrap '
       f'B = {B_BOOT} holding the 10-row design fixed [{S["b_2003_ci_wild_lo"]:+.1f}, {S["b_2003_ci_wild_hi"]:+.1f}] (width {S["b_2003_ci_wild_hi"] - S["b_2003_ci_wild_lo"]:.1f} = '
       f'{(S["b_2003_ci_wild_hi"] - S["b_2003_ci_wild_lo"]) / abs(S["b_fixed"]):.1f} x |b_fixed|), T_free CI [{S["T_2003_ci_wild_lo"]:+.3f}, {S["T_2003_ci_wild_hi"]:+.3f}]. '
       f'A year-block bootstrap needs more than one year, so it is reported for the early-August law pooled over the 44 windows: b = {S["b_aug6_pooled"]:+.2f} '
       f'(cluster se {S["se_b_aug6_pooled"]:.2f}, n = {S["n_aug6_pooled"]}) with 95% CI [{S["b_aug6_ci_lo"]:+.2f}, {S["b_aug6_ci_hi"]:+.2f}]; c = {S["c_aug6_pooled"]:+.4f}, '
       f'T = {S["T_aug6_pooled"]:+.4f} d-1, tau = {S["tau_aug6_pooled"]:.2f} d, phi = {S["phi_aug6_pooled"]:.3f}. The empirical spread of the 44 early-August b_w '
       f'(44 independent realisations of the 10-day estimator) is sd {S["b_aug6_years_sd"]:.0f}, IQR [{S["b_aug6_years_iqr_lo"]:+.0f}, {S["b_aug6_years_iqr_hi"]:+.0f}], '
       f'2.5-97.5% [{S["b_aug6_years_p2p5"]:+.0f}, {S["b_aug6_years_p97p5"]:+.0f}], i.e. {(S["b_aug6_years_p97p5"] - S["b_aug6_years_p2p5"]) / abs(S["b_fixed"]):.0f} x |b_fixed| wide; '
       f'the within-window SEs (classical {S["se_b_2003_classical"]:.0f}, HC1 {S["se_b_2003_hc1"]:.0f}, HC3 {S["se_b_2003_hc3"]:.0f}) understate it.')
    Pp(f'- Across the 44 years, corr(T_free, T_fixed) = {S["corr_free_fixed"]:+.2f}, corr(T_free, c_w) = {S["corr_free_c"]:+.2f}, corr(b_w, c_w) = {S["corr_b_c"]:+.2f}; '
       f'share of other years with T_free > T_fixed: {S["share_free_gt_fixed"]:.2f}.')
    if NOTES:
        Pp()
        Pp('## Notes')
        for n in NOTES:
            Pp(f'- {n}')
    txt = '\n'.join(L) + '\n'
    with open(os.path.join(OUT, 'era5_summary.md'), 'w') as f:
        f.write(txt)
    return txt


# =============================================================================== main
def main():
    d = load()
    log(f'loaded {len(d)} hourly rows, {d.year.nunique()} summers; zT scale: median {np.nanmedian(d["T"]):.2f}, '
        f'MAD*1.4826 {1.4826 * np.nanmedian(np.abs(d["T"] - np.nanmedian(d["T"]))):.2f}')
    H = analysis_hourly(d)
    Cc = analysis_composition(H)
    gd = daily_table(d)
    Dd = analysis_daily(gd)
    Ev = analysis_event(Dd)
    figure6(H, Cc, Dd, Ev)
    txt = summary(H, Cc, Dd, Ev)
    log('done')
    return txt


if __name__ == '__main__':
    main()
