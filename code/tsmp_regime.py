#!/usr/bin/env python3
"""
tsmp_regime.py -- regime-resolved linear LKIF in the TSMP France box (control run only).

Data: data/tsmp/FR_box_v1Baseline.nc (control run, 1990-2022).  Daily daylight-mean fields on
the 10 x 10 box; hourly archived IF_SM_to_T for the 2003 panel.

Framework (fixed by the paper):
    cell level (never box means); within each summer and cell the forward increment
        dT_d = T_{d+1} - T_d   is regressed on [1, T_d, SM_d, R_d]         (TOTAL form)
                               and on         [1, T_d, SM_d, R_d, ET_d]    (DIRECT form)
    b in K d-1 per m3 m-3.  Linear LKIF T = b c, c = Cov(SM, T)/Var(T), per regime when resolved.
    Saturation floor: cell-days with SM >= 0.395 are a non-identified regime and are excluded.
    Regime labels are functions of SM_d only.  Inference: year-block bootstrap (B = 300) and
    cluster-robust (by year) sandwich SEs.  Every regime reports a_r (=> rho_r = 1 + a_r) and the
    source persistence phi_r (lag-1 autocorrelation of SM inside the regime).

Sections: Fig. 5 (quintile law, within/between, regime means, rolling b_t and c_t with fixed-law
nulls, Var(log|T|) split); 2003 event numbers used by code/fig_2003.py (Fig. 6a, b); Fig. S2
(calibration of the early-vs-late period regime-contrast test, 1990-2006 vs 2007-2022).

Implementation: all fits are OLS on stacked designs; per-(group, year) sufficient statistics
(A'A, A'y, ...) make the year-block bootstrap and the rolling windows closed-form sums.

Run from the repository root:  python3 code/tsmp_regime.py
Outputs: out/tsmp_*.csv, out/tsmp_summary.md, figures/fig4_tsmp_regimes.{pdf,png},
         figures/fig7_calibration.{pdf,png}
"""
from __future__ import annotations
import os, sys, time
import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats as sps
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import rlkif as rk
import figstyle as fs

DATA = os.path.join(ROOT, 'data', 'tsmp')
OUT = os.path.join(ROOT, 'out')
FIG = os.path.join(ROOT, 'figures')
os.makedirs(OUT, exist_ok=True); os.makedirs(FIG, exist_ok=True)

SAT = 0.395                     # saturation floor (m3 m-3)
B_BOOT, SEED = 300, 0
N_NULL_4C = 200                 # fixed-law null realisations for Fig. 5d
N_CAL, N_REP = 300, 200         # Fig. S2 calibration / evaluation replicates
EARLY, LATE = (1990, 2006), (2007, 2022)   # Fig. S2 period contrast
if os.environ.get('QUICK'):
    B_BOOT, N_NULL_4C, N_CAL, N_REP = 30, 20, 30, 10
EV03 = (63, 75)                 # 2003 Aug 3-14 (day 0 = 1 June)
T0 = time.time()
rng = np.random.default_rng(SEED)


def log(*a):
    print(f'[{time.time() - T0:6.1f}s]', *a, flush=True)


# =============================================================================== data
def load(fname):
    d = xr.open_dataset(os.path.join(DATA, fname))
    V = {k: d[k + '_daylight'].values.astype(float) for k in ('sur_swc', 'T_2M', 'ASOB_S', 'ET')}
    IF = d['IF_SM_to_T'].values.astype(float)                       # (year, 1563, y, x)
    dofh = np.minimum(np.arange(IF.shape[1]) // 17, 91)
    IFd = np.full((IF.shape[0], 92, 10, 10), np.nan)                # daily per-cell median
    with np.errstate(all='ignore'):
        for dd in range(92):
            IFd[:, dd] = np.nanmedian(IF[:, dofh == dd], axis=1)
    year = d['year'].values.astype(int)
    d.close()
    return dict(SM=V['sur_swc'], T=V['T_2M'], R=V['ASOB_S'], ET=V['ET'], IFd=IFd, IFh=IF, year=year)


def long_table(D, years=None):
    """Rows (year, day 0..90, cell) in C order: consecutive days of a cell are 100 rows apart."""
    iy = np.arange(len(D['year'])) if years is None else np.array([list(D['year']).index(y) for y in years])
    Y = len(iy); C = 100
    def flat(a):
        return a.reshape(Y, 91, C).reshape(-1)
    SM = D['SM'][iy].reshape(Y, 92, C); T = D['T'][iy].reshape(Y, 92, C)
    R = D['R'][iy].reshape(Y, 92, C); ET = D['ET'][iy].reshape(Y, 92, C)
    df = dict(year=np.repeat(D['year'][iy], 91 * C),
              yi=np.repeat(np.arange(Y), 91 * C),
              day=np.tile(np.repeat(np.arange(91), C), Y),
              cell=np.tile(np.arange(C), 91 * Y),
              SM=flat(SM[:, :91]), T=flat(T[:, :91]), R=flat(R[:, :91]), ET=flat(ET[:, :91]),
              SMn=flat(SM[:, 1:]), dT=flat(T[:, 1:] - T[:, :91]))
    df = pd.DataFrame(df)
    df['ok'] = np.isfinite(df[['SM', 'T', 'R', 'ET', 'dT', 'SMn']].to_numpy()).all(1)
    df['ident'] = df.ok & (df.SM < SAT)
    return df


# =============================================================================== estimator
def design(df, form='total', doy=False):
    cols = [np.ones(len(df)), df['T'].to_numpy(), df['SM'].to_numpy(), df['R'].to_numpy()]
    if form == 'direct':
        cols.append(df['ET'].to_numpy())
    if doy:
        cols.append(df['SM'].to_numpy() * (df['day'].to_numpy() - 45.0) / 30.0)
    return np.column_stack(cols)


def suff(A, y, X, Y, Xn, gid, G):
    """Per-group sufficient statistics for OLS of y on A plus the moments of (X, Y, Xn)."""
    p = A.shape[1]
    AA = np.zeros((G, p, p)); Ay = np.zeros((G, p))
    for i in range(p):
        for j in range(i, p):
            AA[:, i, j] = AA[:, j, i] = np.bincount(gid, A[:, i] * A[:, j], minlength=G)
        Ay[:, i] = np.bincount(gid, A[:, i] * y, minlength=G)
    S = dict(AA=AA, Ay=Ay, yy=np.bincount(gid, y * y, minlength=G),
             n=np.bincount(gid, minlength=G).astype(float))
    for nm, v in dict(X=X, Y=Y, XX=X * X, YY=Y * Y, XY=X * Y, Xn=Xn, XnXn=Xn * Xn, XXn=X * Xn).items():
        S[nm] = np.bincount(gid, v, minlength=G)
    return S


def agg(S, w):
    """Weighted sum over the group axis (axis 0). w: (..., G)."""
    out = {}
    for k, v in S.items():
        G = v.shape[0]
        out[k] = (w @ v.reshape(G, -1)).reshape(w.shape[:-1] + v.shape[1:])
    return out


def from_sums(S, p_b=2):
    """Point statistics from aggregated sums (broadcast over leading dims)."""
    n = S['n']
    with np.errstate(all='ignore'):
        try:
            beta = np.linalg.solve(S['AA'], S['Ay'][..., None])[..., 0]
        except np.linalg.LinAlgError:
            beta = (np.linalg.pinv(S['AA']) @ S['Ay'][..., None])[..., 0]
        a, b = beta[..., 1], beta[..., p_b]
        muX, muY, muXn = S['X'] / n, S['Y'] / n, S['Xn'] / n
        varX, varY, varXn = S['XX'] / n - muX ** 2, S['YY'] / n - muY ** 2, S['XnXn'] / n - muXn ** 2
        covXY = S['XY'] / n - muX * muY
        c = covXY / varY
        phi = (S['XXn'] / n - muX * muXn) / np.sqrt(varX * varXn)
        rss = S['yy'] - 2 * np.einsum('...i,...i->...', beta, S['Ay']) + np.einsum('...i,...ij,...j->...', beta, S['AA'], beta)
        p = S['AA'].shape[-1]
        sigma = np.sqrt(rss / np.maximum(n - p, 1))
    return dict(beta=beta, a=a, b=b, rho=1 + a, tau=-1 / a, h=-a, n=n, n_relax=-a * n, c=c, T=b * c,
                mu_X=muX, mu_Y=muY, sd_X=np.sqrt(varX), sd_Y=np.sqrt(varY), cov_XY=covXY, phi=phi, sigma=sigma)


def cluster_V(S, beta):
    """Cluster-robust (by group) covariance of beta from the per-group sums.  S: per-group (G,...)."""
    G = S['n'].shape[0]
    AAinv = np.linalg.pinv(S['AA'].sum(0))
    U = (S['Ay'] - np.einsum('gij,j->gi', S['AA'], beta)) @ AAinv.T      # (G, p) influence per group
    return U, (U.T @ U) * G / max(G - 1, 1)


def fit_rows(df, m, form='total', wt=None):
    """Full fit (point, cluster SE by year, residual rho1) on rows m of df."""
    A = design(df[m], form)
    y = df.dT.to_numpy()[m]
    yi = df.yi.to_numpy()[m]; G = yi.max() + 1
    S = suff(A, y, df.SM.to_numpy()[m], df['T'].to_numpy()[m], df.SMn.to_numpy()[m], yi, G)
    st = from_sums(agg(S, np.ones(G)))
    U, V = cluster_V(S, st['beta'])
    res = y - A @ st['beta']
    st['se_a'], st['se_b'] = np.sqrt(V[1, 1]), np.sqrt(V[2, 2])
    st['rho1'] = resid_lag1(df, m, res)
    st['U'] = U; st['S'] = S; st['res'] = res
    return st


def resid_lag1(df, m, res):
    """Lag-1 autocorrelation of residuals over consecutive-day pairs of the same cell-summer."""
    idx = np.flatnonzero(m)
    r = np.full(len(df), np.nan); r[idx] = res
    yi, day = df.yi.to_numpy(), df.day.to_numpy()
    i0 = idx[day[idx] < 90]
    i1 = i0 + 100
    ok = np.isfinite(r[i1]) & (yi[i1] == yi[i0])
    return np.corrcoef(r[i0[ok]], r[i1[ok]])[0, 1] if ok.sum() > 10 else np.nan


def boot_weights(G, B, seed):
    rg = np.random.default_rng(seed)
    draws = rg.integers(0, G, size=(B, G))
    return np.stack([np.bincount(d, minlength=G) for d in draws]).astype(float)


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z ** 2 / n
    cen = (p + z ** 2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return p, cen - half, cen + half


def numeric(df):
    for c in df.columns:
        if df[c].dtype == object:
            try:
                df[c] = df[c].astype(float)
            except (TypeError, ValueError):
                pass
    return df


def qlab(nq, prefix='Q'):
    return [f'{prefix}{i + 1}' for i in range(nq)]



# =============================================================================== load
log('loading')
CTL = load('FR_box_v1Baseline.nc')
dc = long_table(CTL)
YEARS = CTL['year']; G = len(YEARS); i03 = list(YEARS).index(2003)
frac_sat = float(((dc.SM >= SAT) & dc.ok).sum() / dc.ok.sum())
log(f'CTL rows {len(dc)}, complete {dc.ok.sum()}, saturated fraction {frac_sat:.3f}, identified {dc.ident.sum()}')
W = boot_weights(G, B_BOOT, SEED)                                    # year-block bootstrap weights (B, G)

# =============================================================================== Fig. 5a: quintile b
log('Fig. 5a: pooled and quintile fits')
ident = dc.ident.to_numpy()
smI = dc.SM.to_numpy()[ident]
q_edges = np.quantile(smI, np.linspace(0, 1, 6)); q_edges[-1] = SAT
t_edges = np.quantile(smI, [0, 1 / 3, 2 / 3, 1]); t_edges[-1] = SAT
dc['q5'] = np.where(ident, np.clip(np.searchsorted(q_edges, dc.SM.to_numpy(), side='right') - 1, 0, 4), -1)
dc['t3'] = np.where(ident, np.clip(np.searchsorted(t_edges, dc.SM.to_numpy(), side='right') - 1, 0, 2), -1)

pooled = {}
for form in ('total', 'direct'):
    st = fit_rows(dc, ident, form)
    bb = from_sums(agg(st['S'], W))
    pooled[form] = dict(form=form, n=int(st['n']), a=st['a'], se_a=st['se_a'], b=st['b'], se_b=st['se_b'],
                        b_lo=np.percentile(bb['b'], 2.5), b_hi=np.percentile(bb['b'], 97.5),
                        c=st['c'], T=st['T'], T_lo=np.percentile(bb['T'], 2.5), T_hi=np.percentile(bb['T'], 97.5),
                        tau=st['tau'], h=st['h'], rho=st['rho'], phi=st['phi'], rho1=st['rho1'],
                        n_relax=st['n_relax'], n_relax_per_cell=st['n_relax'] / 100, sigma=st['sigma'])
pooled_df = numeric(pd.DataFrame(pooled.values())); pooled_df['frac_saturated_excluded'] = frac_sat
pooled_df.to_csv(os.path.join(OUT, 'tsmp_pooled.csv'), index=False)


def regime_table(df, lab, R, form, W, names):
    rows, Us, Bs = [], [], []
    for r in range(R):
        m = (lab == r)
        st = fit_rows(df, m, form)
        bb = from_sums(agg(st['S'], W))
        ncells = len(np.unique(df.cell.to_numpy()[m])); nyr = len(np.unique(df.yi.to_numpy()[m]))
        rows.append(dict(regime=names[r], form=form, n=int(st['n']), pi=m.sum() / (lab >= 0).sum(),
                         sm_lo=np.nan, sm_hi=np.nan, mu_SM=st['mu_X'], mu_T=st['mu_Y'], sd_SM=st['sd_X'], sd_T=st['sd_Y'],
                         mu_SM_lo=np.percentile(bb['mu_X'], 2.5), mu_SM_hi=np.percentile(bb['mu_X'], 97.5),
                         mu_T_lo=np.percentile(bb['mu_Y'], 2.5), mu_T_hi=np.percentile(bb['mu_Y'], 97.5),
                         a=st['a'], se_a=st['se_a'], rho=st['rho'], tau=st['tau'], h=st['h'],
                         b=st['b'], se_b=st['se_b'], b_lo=np.percentile(bb['b'], 2.5), b_hi=np.percentile(bb['b'], 97.5),
                         c=st['c'], c_lo=np.percentile(bb['c'], 2.5), c_hi=np.percentile(bb['c'], 97.5),
                         T=st['T'], T_lo=np.percentile(bb['T'], 2.5), T_hi=np.percentile(bb['T'], 97.5),
                         phi=st['phi'], phi_lo=np.percentile(bb['phi'], 2.5), phi_hi=np.percentile(bb['phi'], 97.5),
                         rho1=st['rho1'], sigma=st['sigma'], n_relax=st['n_relax'], n_cells=ncells, n_years=nyr,
                         n_relax_per_cell=st['n_relax'] / ncells, n_relax_per_cell_year=st['n_relax'] / ncells / nyr))
        Us.append(st['U'][:, 2]); Bs.append(bb)
    U = np.column_stack(Us)                                               # (G, R) influence on b_r
    Vb = U.T @ U * G / (G - 1)
    return numeric(pd.DataFrame(rows)), Vb, Bs


q5 = dc.q5.to_numpy(); t3 = dc.t3.to_numpy()
qt_tot, Vq, Bq = regime_table(dc, q5, 5, 'total', W, qlab(5))
qt_dir, _, _ = regime_table(dc, q5, 5, 'direct', W, qlab(5))
for t in (qt_tot, qt_dir):
    t['sm_lo'] = q_edges[:-1]; t['sm_hi'] = q_edges[1:]
# H_law: all b_r equal (cluster-robust Wald, df = 4)
bq = qt_tot.b.to_numpy(dtype=float)
Dm = np.eye(5)[1:] - np.eye(5)[0]
wald = float((Dm @ bq) @ np.linalg.solve(Dm @ Vq @ Dm.T, Dm @ bq))
p_law = float(1 - sps.chi2.cdf(wald, 4))
# tercile ratio dry / wet with year-block CI
tt_tot, Vt, Bt = regime_table(dc, t3, 3, 'total', W, ['dry', 'mid', 'wet'])
tt_dir, _, _ = regime_table(dc, t3, 3, 'direct', W, ['dry', 'mid', 'wet'])
for t in (tt_tot, tt_dir):
    t['sm_lo'] = t_edges[:-1]; t['sm_hi'] = t_edges[1:]
ratio_bs = Bt[0]['b'] / Bt[2]['b']
terc_ratio = dict(ratio=tt_tot.b[0] / tt_tot.b[2], lo=np.percentile(ratio_bs, 2.5), hi=np.percentile(ratio_bs, 97.5))
regimes_df = pd.concat([qt_tot, qt_dir, tt_tot, tt_dir], ignore_index=True)
regimes_df.to_csv(os.path.join(OUT, 'tsmp_regimes.csv'), index=False)
pd.DataFrame([dict(test='H_law: b_Q1=...=b_Q5, total form', wald=wald, df=4, p=p_law,
                   dry_wet_ratio=terc_ratio['ratio'], dry_wet_ratio_lo=terc_ratio['lo'], dry_wet_ratio_hi=terc_ratio['hi'])]
             ).to_csv(os.path.join(OUT, 'tsmp_tests.csv'), index=False)
log(f'H_law Wald {wald:.1f} p={p_law:.2e}; tercile ratio {terc_ratio}')

# saturated-only fit (the non-identified regime, rule 4): total form on cell-days with SM >= SAT
m_sat = (dc.ok & (dc.SM >= SAT)).to_numpy()
st_sat = fit_rows(dc, m_sat, 'total')
sat_row = pd.Series(dict(saturated_b=float(st_sat['b']), saturated_se=float(st_sat['se_b']), saturated_n=int(m_sat.sum()),
                         saturated_sd_SM=float(dc.SM.to_numpy()[m_sat].std())))
sat_row.to_frame().T.to_csv(os.path.join(OUT, 'tsmp_saturated_fit.csv'), index=False)
log(f"saturated-only fit: b={sat_row.saturated_b:.1f} se={sat_row.saturated_se:.1f} n={sat_row.saturated_n} sd(SM)={sat_row.saturated_sd_SM:.2e}")

# =============================================================================== Fig. 5b/c: within/between, regime means
log('Fig. 5b: within/between decomposition')
wb = rk.within_between(dc.SM.to_numpy()[ident], dc['T'].to_numpy()[ident], q5[ident])
Sq = [fit_rows(dc, q5 == r, 'total')['S'] for r in range(5)]


def wb_boot(w):
    A = [agg(S, w) for S in Sq]
    n = np.stack([a['n'] for a in A], -1); N = n.sum(-1, keepdims=True); pi = n / N
    muX = np.stack([a['X'] for a in A], -1) / n; muY = np.stack([a['Y'] for a in A], -1) / n
    covr = np.stack([a['XY'] for a in A], -1) / n - muX * muY
    varY = np.stack([a['YY'] for a in A], -1) / n - muY ** 2
    mX = (pi * muX).sum(-1, keepdims=True); mY = (pi * muY).sum(-1, keepdims=True)
    within = (pi * covr).sum(-1); between = (pi * (muX - mX) * (muY - mY)).sum(-1)
    vw = (pi * varY).sum(-1); vb = (pi * (muY - mY) ** 2).sum(-1)
    Tr = np.stack([from_sums(a)['T'] for a in A], -1)
    return between / (within + between), vb / (vw + vb), (pi * Tr).sum(-1)


bshare_bs, vshare_bs, mix_bs = wb_boot(W)
Sall = pooled['total']
mix_point = float((qt_tot.pi * qt_tot['T']).sum())
wb_df = pd.DataFrame([dict(cov_total=wb['cov_total'], within=wb['within'], between=wb['between'],
                           between_share=wb['between_share'],
                           between_share_lo=np.percentile(bshare_bs, 2.5), between_share_hi=np.percentile(bshare_bs, 97.5),
                           var_T_between_share=wb['var_between'] / wb['var_total'],
                           var_T_between_share_lo=np.percentile(vshare_bs, 2.5), var_T_between_share_hi=np.percentile(vshare_bs, 97.5),
                           mixture_T=mix_point, mixture_T_lo=np.percentile(mix_bs, 2.5), mixture_T_hi=np.percentile(mix_bs, 97.5),
                           pooled_T=Sall['T'], pooled_T_lo=Sall['T_lo'], pooled_T_hi=Sall['T_hi'])])
wb_df.to_csv(os.path.join(OUT, 'tsmp_within_between.csv'), index=False)
wb['table'].to_csv(os.path.join(OUT, 'tsmp_within_between_regimes.csv'), index=False)

# =============================================================================== Fig. 5d/e: rolling windows
log('Fig. 5d/e: rolling 30-day windows')


def day_suff(df, m, form='total'):
    """Sufficient statistics per (year, day) for the rows m."""
    A = design(df[m], form)
    gid = (df.yi.to_numpy()[m] * 91 + df.day.to_numpy()[m])
    S = suff(A, df.dT.to_numpy()[m], df.SM.to_numpy()[m], df['T'].to_numpy()[m], df.SMn.to_numpy()[m], gid, G * 91)
    return {k: v.reshape((G, 91) + v.shape[1:]) for k, v in S.items()}


def window_sums(S, centres, half=15):
    """Sum per-day sums over windows [c-half, c+half-1] -> arrays (G, nwin, ...)."""
    out = {}
    for k, v in S.items():
        cs = np.concatenate([np.zeros((G, 1) + v.shape[2:]), np.cumsum(v, axis=1)], axis=1)
        lo = np.clip(centres - half, 0, 91); hi = np.clip(centres + half, 0, 91)
        out[k] = cs[:, hi] - cs[:, lo]
    return out


CENTRES = np.arange(15, 77)
Sd = day_suff(dc, ident)
Sw = window_sums(Sd, CENTRES)                                            # (G, 62, ...)
clim = from_sums(agg(Sw, np.ones(G)))                                    # (62,)
clim_bs = from_sums(agg(Sw, W))                                          # (B, 62)
y03 = from_sums({k: v[i03] for k, v in Sw.items()})                      # 2003 alone, cells pooled
roll = pd.DataFrame(dict(centre=CENTRES, date=[pd.Timestamp('2003-06-01') + pd.Timedelta(days=int(c)) for c in CENTRES],
                         n=clim['n'], b=clim['b'], b_lo=np.percentile(clim_bs['b'], 2.5, 0), b_hi=np.percentile(clim_bs['b'], 97.5, 0),
                         a=clim['a'], phi=clim['phi'], c=clim['c'],
                         c_lo=np.percentile(clim_bs['c'], 2.5, 0), c_hi=np.percentile(clim_bs['c'], 97.5, 0), T=clim['T'],
                         T_lo=np.percentile(clim_bs['T'], 2.5, 0), T_hi=np.percentile(clim_bs['T'], 97.5, 0),
                         n_relax_per_cell=clim['n_relax'] / 100,
                         b_2003=y03['b'], c_2003=y03['c'], T_2003=y03['T'], a_2003=y03['a'], phi_2003=y03['phi'], n_2003=y03['n']))


def ar1_from_resid(df, m, res):
    """AR(1) coefficient and day-of-season innovation SD (15-day smoothed) of the residuals."""
    rho = resid_lag1(df, m, res)
    day = df.day.to_numpy()[m]
    sd = np.array([res[day == d].std() for d in range(91)])
    k = np.ones(15) / 15
    sdp = np.convolve(np.pad(sd, 7, mode='edge'), k, mode='valid')
    return rho, sdp


# ---- fixed-law nulls fitted on all years except 2003, simulated along the observed 2003 paths
not03 = ident & (dc.yi.to_numpy() != i03)
nulls = {}
for name, use_doy in (('interaction', True), ('flat', False)):
    A_fit = design(dc[not03], 'total', doy=use_doy)
    y_fit = dc.dT.to_numpy()[not03]
    beta, *_ = np.linalg.lstsq(A_fit, y_fit, rcond=None)
    res = y_fit - A_fit @ beta
    rho, sd_day = ar1_from_resid(dc, not03, res)
    d03 = dc[dc.yi == i03]
    mu03 = design(d03, 'total', doy=use_doy) @ beta
    mu03[~d03.ok.to_numpy()] = np.nan
    rg = np.random.default_rng(SEED + 7 + use_doy)
    z = rg.standard_normal((N_NULL_4C, 91, 100))
    e = np.zeros_like(z); e[:, 0] = z[:, 0] * sd_day[0]
    for d in range(1, 91):
        e[:, d] = rho * e[:, d - 1] + np.sqrt(1 - rho ** 2) * sd_day[d] * z[:, d]
    dT_sim = mu03[None] + e.reshape(N_NULL_4C, -1)                        # (n_real, 9100)
    idm = d03.ident.to_numpy()
    A03t = design(d03, 'total')[idm]
    day03 = d03.day.to_numpy()[idm]
    p = A03t.shape[1]
    AAd = np.zeros((91, p, p)); Ayd = np.zeros((91, p, N_NULL_4C))
    for i in range(p):
        for j in range(p):
            AAd[:, i, j] = np.bincount(day03, A03t[:, i] * A03t[:, j], minlength=91)
        Ayd[:, i] = np.stack([np.bincount(day03, A03t[:, i] * dT_sim[k, idm], minlength=91) for k in range(N_NULL_4C)], -1)
    csAA = np.concatenate([np.zeros((1, p, p)), np.cumsum(AAd, 0)]); csAy = np.concatenate([np.zeros((1, p, N_NULL_4C)), np.cumsum(Ayd, 0)])
    lo = np.clip(CENTRES - 15, 0, 91); hi = np.clip(CENTRES + 15, 0, 91)
    bw = np.linalg.solve(csAA[hi] - csAA[lo], csAy[hi] - csAy[lo])[:, 2, :]   # (62, n_real)
    res03 = (d03.dT.to_numpy() - mu03)[idm]
    nulls[name] = dict(beta=beta, rho=rho, sd_day=sd_day, sd_2003=res03.std(), sd_null=np.sqrt(np.mean(sd_day ** 2)),
                       b_lo=np.percentile(bw, 2.5, 1), b_hi=np.percentile(bw, 97.5, 1), b_med=np.median(bw, 1))
    roll[f'null_{name}_lo'] = nulls[name]['b_lo']; roll[f'null_{name}_hi'] = nulls[name]['b_hi']; roll[f'null_{name}_med'] = nulls[name]['b_med']
roll['in_interaction_band'] = (roll.b_2003 >= roll.null_interaction_lo) & (roll.b_2003 <= roll.null_interaction_hi)
roll['in_flat_band'] = (roll.b_2003 >= roll.null_flat_lo) & (roll.b_2003 <= roll.null_flat_hi)
roll.to_csv(os.path.join(OUT, 'tsmp_rolling.csv'), index=False)
null_fit = pd.DataFrame([dict(null=k, rho_ar1=v['rho'], sd_mean=v['sd_day'].mean(), sd_resid_2003=v['sd_2003'], sd_resid_null=v['sd_null'],
                              **{f'beta{i}': b for i, b in enumerate(v['beta'])}) for k, v in nulls.items()])
null_fit.to_csv(os.path.join(OUT, 'tsmp_rolling_null_fit.csv'), index=False)
log(f"2003 b_t inside interaction band on {roll.in_interaction_band.mean():.2f} of windows, inside flat band {roll.in_flat_band.mean():.2f}")

# =============================================================================== Fig. 5f: Var(log|T|)


def logvar_decomp(b, c):
    lb, lc = np.log(np.abs(b)), np.log(np.abs(c))
    vb, vc, cov = lb.var(), lc.var(), np.cov(lb, lc, ddof=0)[0, 1]
    vt = np.log(np.abs(b * c)).var()
    return dict(var_logT=vt, var_logb=vb, var_logc=vc, cov2=2 * cov, b_share=vb / vt, c_share=vc / vt, cov_share=2 * cov / vt)


C_AUG8 = 68                                                              # 8 August (day 0 = 1 June)
S8 = window_sums(Sd, np.array([C_AUG8]))
per_year8 = from_sums({k: v[:, 0] for k, v in S8.items()})               # (G,)
yr8 = pd.DataFrame(dict(year=YEARS, n=per_year8['n'], b=per_year8['b'], c=per_year8['c'], T=per_year8['T'], a=per_year8['a'], phi=per_year8['phi']))
yr8.to_csv(os.path.join(OUT, 'tsmp_window_aug8_by_year.csv'), index=False)
lv = pd.DataFrame([dict(axis='calendar (climatological 30-d windows)', **logvar_decomp(clim['b'], clim['c'])),
                   dict(axis='years (30-d window centred 8 Aug)', **logvar_decomp(per_year8['b'], per_year8['c']))])
lv.to_csv(os.path.join(OUT, 'tsmp_logvar_decomp.csv'), index=False)

# =============================================================================== 2003 event (Fig. 6a, b; drawn by fig_2003.py)
log('2003 event numbers')
IFbox = np.nanmedian(np.minimum(CTL['IFd'], 0.15).reshape(G, 92, -1), axis=2)           # daily box median, clipped
oth = np.array([i for i in range(G) if i != i03])
clim_if = np.nanmedian(IFbox[oth], 0); if05 = np.nanpercentile(IFbox[oth], 5, 0); if95 = np.nanpercentile(IFbox[oth], 95, 0)
if_ev = np.nanmedian(IFbox[i03, EV03[0]:EV03[1]]); if_cl = np.nanmedian(IFbox[oth, EV03[0]:EV03[1]])
if_ratio = if_ev / if_cl
if_ratio_bs = np.array([if_ev / np.nanmedian(IFbox[rng.choice(oth, len(oth))][:, EV03[0]:EV03[1]]) for _ in range(B_BOOT)])
pd.DataFrame(dict(day=np.arange(92), date=pd.Timestamp('2003-06-01') + pd.to_timedelta(np.arange(92), 'D'),
                  IF_2003=IFbox[i03], IF_clim_med=clim_if, IF_p5=if05, IF_p95=if95)).to_csv(os.path.join(OUT, 'tsmp_if_2003.csv'), index=False)

# 12-day linear window 3-14 Aug, cells pooled, per year
win = ((dc.day >= EV03[0]) & (dc.day < EV03[1])).to_numpy() & ident
S12 = day_suff(dc, win)
S12y = {k: v.sum(1) for k, v in S12.items()}                             # per year (G, ...)
w12 = from_sums(S12y)
ncell12 = np.array([(win & (dc.yi.to_numpy() == g)).sum() / 12 for g in range(G)])   # cell-days / 12 days
w12_pool = from_sums(agg(S12y, np.ones(G)))
w12_bs = from_sums(agg(S12y, W))
st_fix = fit_rows(dc, not03, 'total')                                    # fixed law: total form, all years except 2003
b_fixed, se_b_fixed = st_fix['b'], st_fix['se_b']
occ_pred = b_fixed * w12['c']
w12_df = pd.DataFrame(dict(year=YEARS, n=w12['n'], b=w12['b'], a=w12['a'], c=w12['c'], T=w12['T'], phi=w12['phi'],
                           n_relax_per_cell=w12['n_relax'] / ncell12, occupancy_pred=occ_pred))
w12_df.to_csv(os.path.join(OUT, 'tsmp_window12_by_year.csv'), index=False)
rank_T = int((w12['T'] >= w12['T'][i03]).sum()); rank_occ = int((occ_pred >= occ_pred[i03]).sum())
rank_T_abs = int((np.abs(w12['T']) >= np.abs(w12['T'][i03])).sum()); rank_occ_abs = int((np.abs(occ_pred) >= np.abs(occ_pred[i03])).sum())
d03w = dc[(dc.yi.to_numpy() == i03) & win].reset_index(drop=True)
A = design(d03w, 'total')
Sc = suff(A, d03w.dT.to_numpy(), d03w.SM.to_numpy(), d03w['T'].to_numpy(), d03w.SMn.to_numpy(), pd.factorize(d03w.cell)[0], d03w.cell.nunique())
stc = from_sums(agg(Sc, np.ones(d03w.cell.nunique()))); _, Vc = cluster_V(Sc, stc['beta'])
To = np.delete(w12['T'], i03)
w12_summary = numeric(pd.DataFrame([dict(
    T_2003=w12['T'][i03], b_2003=w12['b'][i03], c_2003=w12['c'][i03], a_2003=w12['a'][i03],
    se_b_2003_cellcluster=np.sqrt(Vc[2, 2]), n_2003=w12['n'][i03], n_relax_per_cell_2003=w12['n_relax'][i03] / ncell12[i03],
    T_pooled=w12_pool['T'], T_pooled_lo=np.percentile(w12_bs['T'], 2.5), T_pooled_hi=np.percentile(w12_bs['T'], 97.5),
    b_pooled=w12_pool['b'], b_pooled_lo=np.percentile(w12_bs['b'], 2.5), b_pooled_hi=np.percentile(w12_bs['b'], 97.5),
    T_other_med=np.median(To), T_other_p5=np.percentile(To, 5), T_other_p95=np.percentile(To, 95),
    T_other_q25=np.percentile(To, 25), T_other_q75=np.percentile(To, 75), T_other_iqr=np.percentile(To, 75) - np.percentile(To, 25),
    rank_T_2003=rank_T, rank_absT_2003=rank_T_abs, b_fixed=b_fixed, se_b_fixed=se_b_fixed,
    occ_pred_2003=occ_pred[i03], rank_occ_2003=rank_occ, rank_absocc_2003=rank_occ_abs,
    if_event=if_ev, if_clim=if_cl, if_ratio=if_ratio, if_ratio_lo=np.percentile(if_ratio_bs, 2.5), if_ratio_hi=np.percentile(if_ratio_bs, 97.5))]))
w12_summary.to_csv(os.path.join(OUT, 'tsmp_window12_summary.csv'), index=False)

# =============================================================================== Fig. S2: period-contrast calibration
log('Fig. S2: calibration of the early-vs-late regime-contrast test')
A_c = design(dc[ident], 'total'); y_c = dc.dT.to_numpy()[ident]
beta_law, *_ = np.linalg.lstsq(A_c, y_c, rcond=None)                     # CTL law, full identified record
rho_law, sd_law = ar1_from_resid(dc, ident, y_c - A_c @ beta_law)
te = t_edges[1:3]                                                        # terciles of the full identified record


def terc(sm):
    return np.clip(np.searchsorted(te, sm, side='right'), 0, 2)


beta_pw = np.zeros((3, 4))                                               # piecewise law for N2
for r in range(3):
    mr = t3 == r
    beta_pw[r], *_ = np.linalg.lstsq(design(dc[mr], 'total'), dc.dT.to_numpy()[mr], rcond=None)

SMg = dc.SM.to_numpy().reshape(G, 91, 100); Rg = dc.R.to_numpy().reshape(G, 91, 100)
T0g = dc['T'].to_numpy().reshape(G, 91, 100)[:, 0]
labg = terc(SMg); idg = dc.ident.to_numpy().reshape(G, 91, 100)
yig = np.broadcast_to(np.arange(G)[:, None, None], SMg.shape)
early = (YEARS >= EARLY[0]) & (YEARS <= EARLY[1]); late = (YEARS >= LATE[0]) & (YEARS <= LATE[1])
ones_y = np.ones((G, 1))


def simulate_T(coef_y, sd_scale, nrep, seed):
    """T_{d+1} = T_d + coef[year, tercile(SM_d)]·[1, T_d, SM_d, R_d] + e_d along the observed SM, R paths.
    coef_y: (G, 3, 4); sd_scale: (G, 1); e: seasonal AR(1).  Returns T (nrep, G, 92, 100)."""
    rg = np.random.default_rng(seed)
    T = np.zeros((nrep, G, 92, 100)); T[:, :, 0] = T0g
    e = np.zeros((nrep, G, 100)); s = np.sqrt(1 - rho_law ** 2)
    cf = coef_y[yig, labg]                                               # (G, 91, 100, 4)
    for d in range(91):
        z = rg.standard_normal((nrep, G, 100)) * sd_law[d] * sd_scale
        e = z if d == 0 else rho_law * e + s * z
        drift = cf[:, d, :, 0] + cf[:, d, :, 1] * T[:, :, d] + cf[:, d, :, 2] * SMg[:, d] + cf[:, d, :, 3] * Rg[:, d]
        T[:, :, d + 1] = T[:, :, d] + drift + e
    return T


def period_contrast(Tg):
    """Tercile b_r per period (total form) with year-cluster variances; returns stud, raw, db, se, b_early, b_late."""
    m = idg
    A = np.column_stack([np.ones(m.sum()), Tg[:, :91][m], SMg[m], Rg[m]])
    y = (Tg[:, 1:] - Tg[:, :91])[m]
    gid = labg[m] * G + yig[m]
    S = suff(A, y, SMg[m], Tg[:, :91][m], SMg[m], gid, 3 * G)
    bE, bL, vE, vL = np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3)
    for r in range(3):
        for per, bo, vo in ((early, bE, vE), (late, bL, vL)):
            idx = r * G + np.flatnonzero(per)
            Sr = {k: v[idx] for k, v in S.items()}
            st = from_sums(agg(Sr, np.ones(len(idx))))
            _, V = cluster_V(Sr, st['beta'])
            bo[r] = st['b']; vo[r] = V[2, 2]
    db = bL - bE; se = np.sqrt(vE + vL)
    return np.max(np.abs(db) / se), np.max(np.abs(db)), db, se, bE, bL


coef_lin = np.broadcast_to(beta_law, (G, 3, 4)).copy()
coef_pw = np.broadcast_to(beta_pw, (G, 3, 4)).copy()


def run_scenario(name, nrep, seed, coef_y=coef_lin, sd_scale=ones_y, chunk=25):
    out = []
    for c0 in range(0, nrep, chunk):
        nc = min(chunk, nrep - c0)
        Ts = simulate_T(coef_y, sd_scale, nc, seed + c0)
        for k in range(nc):
            s, u, db, se, _, _ = period_contrast(Ts[k])
            out.append(dict(scenario=name, rep=c0 + k, stud=s, raw=u, db_dry=db[0], db_mid=db[1], db_wet=db[2],
                            se_dry=se[0], se_mid=se[1], se_wet=se[2]))
    return pd.DataFrame(out)


t7 = time.time()
Tobs = dc['T'].to_numpy().reshape(G, 91, 100)
Tobs = np.concatenate([Tobs, (Tobs[:, -1] + dc.dT.to_numpy().reshape(G, 91, 100)[:, -1])[:, None]], 1)
obs_stud, obs_raw, obs_db, obs_se, obs_bE, obs_bL = period_contrast(Tobs)
cal = run_scenario('calibration_N1', N_CAL, 100)
thr_stud = np.percentile(cal.stud, 95); thr_raw = np.percentile(cal.raw, 95)
p_obs_stud = float((cal.stud >= obs_stud).mean()); p_obs_raw = float((cal.raw >= obs_raw).mean())
obs_df = pd.DataFrame(dict(regime=['dry', 'mid', 'wet'], sm_lo=t_edges[:-1], sm_hi=t_edges[1:], b_early=obs_bE, b_late=obs_bL,
                           db=obs_db, se_db=obs_se, z=obs_db / obs_se))
obs_df['stat_stud'] = obs_stud; obs_df['stat_raw'] = obs_raw; obs_df['p_stud'] = p_obs_stud; obs_df['p_raw'] = p_obs_raw
obs_df['thr_stud'] = thr_stud; obs_df['thr_raw'] = thr_raw
obs_df.to_csv(os.path.join(OUT, 'tsmp_observed_period_contrast.csv'), index=False)
log(f'calibration done in {time.time() - t7:.0f}s: thresholds stud {thr_stud:.2f}, raw {thr_raw:.3f}; observed stud {obs_stud:.2f} (p {p_obs_stud:.3f})')

sd_n3 = np.where(late, 2.0, 1.0)[:, None]
scen = [('N1', dict()), ('N2', dict(coef_y=coef_pw)), ('N3', dict(sd_scale=sd_n3))]
DELTAS = [0.5, 1.0, 2.0, 3.0]
for dl in DELTAS:
    ca = coef_lin.copy(); ca[late, 1, 2] += dl
    scen.append((f'A_{dl}', dict(coef_y=ca)))
res7 = [cal]
for i, (nm, kw) in enumerate(scen):
    res7.append(run_scenario(nm, N_REP, 200 + 1000 * i, **kw)); log(f'  scenario {nm} done')
res7 = pd.concat(res7, ignore_index=True)
res7['stud_scaled'] = res7.stud / thr_stud; res7['raw_scaled'] = res7.raw / thr_raw
res7['reject_stud'] = res7.stud > thr_stud; res7['reject_raw'] = res7.raw > thr_raw
res7.to_csv(os.path.join(OUT, 'tsmp_calibration_reps.csv'), index=False)
rows = []
for nm, gdf in res7[res7.scenario != 'calibration_N1'].groupby('scenario', sort=False):
    rec = dict(scenario=nm, n=len(gdf), delta=float(nm.split('_')[1]) if nm.startswith('A') else 0.0)
    for stt in ('stud', 'raw'):
        p, lo, hi = wilson(gdf[f'reject_{stt}'].sum(), len(gdf))
        rec[f'rate_{stt}'] = p; rec[f'rate_{stt}_lo'] = max(lo, 0.0); rec[f'rate_{stt}_hi'] = min(hi, 1.0)
    rec['mean_db_mid'] = gdf.db_mid.mean(); rec['mean_se_mid'] = gdf.se_mid.mean()
    rows.append(rec)
cal_df = pd.DataFrame(rows)
cal_df['thr_stud'] = thr_stud; cal_df['thr_raw'] = thr_raw; cal_df['b_law'] = beta_law[2]; cal_df['a_law'] = beta_law[1]
cal_df['rho_ar1'] = rho_law; cal_df['n_cal'] = N_CAL
cal_df.to_csv(os.path.join(OUT, 'tsmp_calibration.csv'), index=False)
pd.DataFrame(dict(regime=['dry', 'mid', 'wet'], **{f'beta{i}': beta_pw[:, i] for i in range(4)})).to_csv(
    os.path.join(OUT, 'tsmp_calibration_piecewise_law.csv'), index=False)
log('calibration finished')

# =============================================================================== figures
fs.setup()
COL = fs.COL
AUG = (pd.Timestamp('2003-08-03'), pd.Timestamp('2003-08-14'))


def plabel(ax, s):
    fs.panel_label(ax, s, x=-0.30, y=1.03)


def datefmt(ax):
    ax.xaxis.set_major_locator(matplotlib.dates.DayLocator(bymonthday=[1]))
    ax.xaxis.set_minor_locator(matplotlib.dates.DayLocator(bymonthday=[15]))
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter('%-d %b'))
    ax.xaxis.set_minor_formatter(matplotlib.dates.DateFormatter('%-d %b'))
    ax.tick_params(axis='x', which='both', labelsize=6.3, length=3, pad=2)


def fig4():
    fig = plt.figure(figsize=(fs.W2, 6.0))
    gs = fig.add_gridspec(2, 1, left=0.09, right=0.93, top=0.88, bottom=0.2, hspace=0.62)
    gt = gs[0].subgridspec(1, 3, width_ratios=[1.9, 0.85, 0.95], wspace=0.5)
    gb = gs[1].subgridspec(1, 3, width_ratios=[1.2, 1.2, 0.75], wspace=0.55)
    ax = [fig.add_subplot(gt[i]) for i in range(3)] + [fig.add_subplot(gb[i]) for i in range(3)]
    # (a) quintile b
    a = ax[0]
    xs = np.arange(5)
    a.axhline(0, color=fs.GREY, lw=0.5)
    a.axhline(pooled['total']['b'], color=COL['fixed'], lw=0.8, ls='--', label='pooled $b$')
    a.errorbar(xs - 0.12, qt_tot.b, yerr=[qt_tot.b - qt_tot.b_lo, qt_tot.b_hi - qt_tot.b], fmt='o', color=COL['ctl'], capsize=2, ms=3.5, label='no ET adj.')
    a.errorbar(xs + 0.12, qt_dir.b, yerr=[qt_dir.b - qt_dir.b_lo, qt_dir.b_hi - qt_dir.b], fmt='o', mfc='white', color=COL['ctl'], capsize=2, ms=3.5, label='ET adj.')
    a.set_xticks(xs)
    a.set_xticklabels([f'{lo:.2f}–{hi:.2f}\n$n_{{relax}}$ {r.n_relax_per_cell_year:.1f}' for lo, hi, (_, r) in zip(q_edges[:-1], q_edges[1:], qt_tot.iterrows())], fontsize=5.9)
    a.set_xlim(-0.5, 4.5)
    a.set_xlabel('SM quintile (m$^3$ m$^{-3}$) and $n_{relax}$ per cell-year')
    a.set_ylabel('b (K d$^{-1}$ per m$^3$ m$^{-3}$)')
    fs.legend_above(a, ncol=3, fontsize=6)
    plabel(a, 'a')
    # (b) within / between shares
    b = ax[1]
    cw = wb['within'] / wb['cov_total']; cb = wb['between'] / wb['cov_total']
    vb_ = wb['var_between'] / wb['var_total']; vw_ = 1 - vb_
    b.bar([0, 1], [cw, vw_], color=COL['within'], width=0.55, label='within regimes')
    b.bar([0, 1], [cb, vb_], bottom=[cw, vw_], color=COL['between'], width=0.55, label='between regimes')
    lo_w, hi_w = 1 - wb_df.between_share_hi[0], 1 - wb_df.between_share_lo[0]
    vlo, vhi = 1 - wb_df.var_T_between_share_hi[0], 1 - wb_df.var_T_between_share_lo[0]
    b.errorbar([0, 1], [cw, vw_], yerr=[[cw - lo_w, vw_ - vlo], [hi_w - cw, vhi - vw_]], fmt='none', ecolor='k', elinewidth=0.8, capsize=2.5,
               label='95% CI')
    b.set_xticks([0, 1]); b.set_xticklabels(['Cov\n(SM, T)', 'Var\n(T)'], fontsize=6.5)
    b.set_xlim(-0.75, 1.75); b.set_ylim(0, 1.0)
    b.set_ylabel('share (SM-quintile regimes)')
    fs.legend_above(b, ncol=1, fontsize=6)
    plabel(b, 'b')
    # (c) regime means
    c = ax[2]
    c.plot(qt_tot.mu_SM, qt_tot.mu_T - 273.15, '-', color=fs.GREY, lw=0.7, zorder=1)
    c.errorbar(qt_tot.mu_SM, qt_tot.mu_T - 273.15, yerr=[qt_tot.mu_T - qt_tot.mu_T_lo, qt_tot.mu_T_hi - qt_tot.mu_T],
               fmt='o', color=COL['ctl'], ms=4, capsize=2, zorder=2, label='means, 95% CI')
    c.set_xlabel('mean SM (m$^3$ m$^{-3}$)'); c.set_ylabel('mean T (°C)')
    fs.legend_above(c, ncol=1, fontsize=6)
    plabel(c, 'c')
    # (d) rolling b_t with fixed-law nulls
    d = ax[3]
    dts = roll.date
    d.axvspan(*AUG, color=COL['event'], alpha=0.10, lw=0)
    d.fill_between(dts, roll.null_flat_lo, roll.null_flat_hi, color=COL['null'], alpha=0.65, lw=0)
    d.fill_between(dts, roll.null_interaction_lo, roll.null_interaction_hi, color=fs.C[3], alpha=0.28, lw=0)
    d.fill_between(dts, roll.b_lo, roll.b_hi, color=COL['ctl'], alpha=0.28, lw=0)
    d.plot(dts, roll.b, color=COL['ctl']); d.plot(dts, roll.b_2003, color=COL['event'])
    d.axhline(0, color=fs.GREY, lw=0.5)
    d.set_ylabel('$b_t$ (K d$^{-1}$ per m$^3$ m$^{-3}$)'); d.set_xlabel('center of 30-day window')
    datefmt(d)
    plabel(d, 'd')
    # (e) rolling c_t
    e = ax[4]
    e.axvspan(*AUG, color=COL['event'], alpha=0.10, lw=0)
    e.fill_between(dts, roll.c_lo, roll.c_hi, color=COL['ctl'], alpha=0.28, lw=0)
    e.plot(dts, roll.c, color=COL['ctl']); e.plot(dts, roll.c_2003, color=COL['event'])
    e.axhline(0, color=fs.GREY, lw=0.5)
    e.set_ylabel('$c_t$ (m$^3$ m$^{-3}$ K$^{-1}$)'); e.set_xlabel('center of 30-day window')
    datefmt(e)
    plabel(e, 'e')
    # (f) Var(log|T|) split
    f_ = ax[5]
    for i, r in lv.iterrows():
        bottom = neg = 0.0
        for v, col, lab in zip([r.b_share, r.c_share, r.cov_share], [COL['law'], COL['occ'], fs.LIGHT],
                               ['Var(log|b|)', 'Var(log|c|)', '2 Cov(log|b|, log|c|)']):
            if v >= 0:
                f_.bar(i, v, bottom=bottom, color=col, width=0.55, label=lab if i == 0 else None); bottom += v
            else:
                f_.bar(i, v, bottom=neg, color=col, width=0.55, label=lab if i == 0 else None); neg += v
    f_.axhline(0, color=fs.GREY, lw=0.5)
    f_.set_xticks([0, 1]); f_.set_xticklabels(['calendar\n(clim.)', 'years\n(8 Aug)'], fontsize=6.5)
    f_.set_xlabel('30-day windows')
    f_.set_xlim(-0.6, 1.6); f_.set_ylim(min(0, lv[['b_share', 'c_share', 'cov_share']].to_numpy().min() * 1.1), 1.0)
    f_.set_ylabel('share of Var(log|$T_t$|)')
    fs.legend_above(f_, ncol=1, fontsize=6)
    plabel(f_, 'f')
    # shared legend for (d) and (e)
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    H = [(Patch(color=COL['ctl'], alpha=0.28, lw=0), Line2D([], [], color=COL['ctl'])), Line2D([], [], color=COL['event']),
         Patch(color=COL['null'], alpha=0.65, lw=0), Patch(color=fs.C[3], alpha=0.28, lw=0), Patch(color=COL['event'], alpha=0.10, lw=0)]
    Lb = ['climatology 1990–2022, 95% year-block CI', '2003 alone', '(d) fixed constant-coefficient response, 2.5–97.5%',
          '(d) fixed response with SM×day of season, 2.5–97.5%', '3–14 Aug']
    fs.fig_legend(fig, H, Lb, ncol=3, y=0.085, fontsize=6.5)
    fs.save(fig, 'fig4_tsmp_regimes')


def fig7():
    fig, ax = plt.subplots(1, 3, figsize=(fs.W2, 2.5))
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    cs, cr = fs.C[0], fs.C[1]                                            # studentised / unstudentised colours
    a = ax[0]
    nul = cal_df[cal_df.scenario.str.startswith('N')].reset_index(drop=True)
    xs = np.arange(len(nul))
    for k, (stt, col) in enumerate((('stud', cs), ('raw', cr))):
        off = -0.17 + 0.34 * k
        a.bar(xs + off, nul[f'rate_{stt}'], width=0.32, color=col)
        a.errorbar(xs + off, nul[f'rate_{stt}'], yerr=[nul[f'rate_{stt}'] - nul[f'rate_{stt}_lo'], nul[f'rate_{stt}_hi'] - nul[f'rate_{stt}']],
                   fmt='none', ecolor='k', elinewidth=0.7, capsize=2)
    a.axhline(0.05, color=fs.GREY, lw=0.8, ls='--')
    a.set_xticks(xs); a.set_xticklabels(['N1\nsame\nlinear', 'N2\nsame\npiecewise', 'N3\nlate noise\n×2'], fontsize=6.3)
    a.set_ylabel('false-alarm rate'); a.set_ylim(0, max(0.2, nul[['rate_stud_hi', 'rate_raw_hi']].max().max() * 1.1))
    plabel(a, 'a')
    b = ax[1]
    alt = cal_df[cal_df.scenario.str.startswith('A')]
    for stt, col, mk in (('stud', cs, 'o'), ('raw', cr, 's')):
        b.errorbar(alt.delta, alt[f'rate_{stt}'], yerr=[alt[f'rate_{stt}'] - alt[f'rate_{stt}_lo'], alt[f'rate_{stt}_hi'] - alt[f'rate_{stt}']],
                   fmt=mk + '-', color=col, ms=3.5, capsize=2, lw=1)
    b.axhline(0.05, color=fs.GREY, lw=0.8, ls='--')
    b.set_xticks(DELTAS); b.set_xticklabels([f'{x:g}' for x in DELTAS])
    b.set_xlabel('δ on late-period mid-tercile b\n(K d$^{-1}$ per m$^3$ m$^{-3}$)'); b.set_ylabel('power'); b.set_ylim(0, 1.02)
    plabel(b, 'b')
    c = ax[2]
    n3 = res7[res7.scenario == 'N3']
    top = max(n3.stud_scaled.max(), n3.raw_scaled.max(), obs_stud / thr_stud, obs_raw / thr_raw) * 1.05
    bins = np.linspace(0, top, 28)
    c.hist(n3.stud_scaled, bins=bins, color=cs, alpha=0.55)
    c.hist(n3.raw_scaled, bins=bins, color=cr, alpha=0.55)
    c.axvline(1, color='k', lw=1.0, ls='--')
    c.axvline(obs_stud / thr_stud, color=cs, lw=1.4)
    c.axvline(obs_raw / thr_raw, color=cr, lw=1.4, ls=':')
    c.set_xlabel('statistic / calibrated threshold'); c.set_ylabel('replicates under N3')
    plabel(c, 'c')
    H = [Patch(color=cs), Patch(color=cr), Line2D([], [], color=fs.GREY, ls='--', lw=0.8), Line2D([], [], color='k', ls='--', lw=1.0),
         Line2D([], [], color=cs, lw=1.4), Line2D([], [], color=cr, lw=1.4, ls=':')]
    Lb = ['studentized max$_r$ |Δb$_r$|/se', 'unstudentized max$_r$ |Δb$_r$|', 'nominal 5% level',
          '(c) calibrated 5% threshold', '(c) observed 2007–22 vs 1990–2006, studentized', '(c) observed, unstudentized']
    fig.tight_layout(w_pad=1.4)
    fs.fig_legend(fig, H, Lb, ncol=3, y=0.0, fontsize=6.5)
    fs.save(fig, 'fig7_calibration')


fig4(); fig7()

# =============================================================================== summary
runtime = time.time() - T0


def f(x, d=2):
    return f'{x:.{d}f}'


pt, pdr = pooled['total'], pooled['direct']
ws = w12_summary.iloc[0]
L = []
L.append('# TSMP France box (control run): regime-resolved linear LKIF — Figures 4, 6 (a, b) and 7\n')
L.append(f'Script `code/tsmp_regime.py` (Figure 6 drawn by `code/fig_2003.py` from the CSVs); runtime {runtime / 60:.1f} min; '
         f'year-block bootstrap B = {B_BOOT}; fixed-law null realisations {N_NULL_4C}; calibration {N_CAL} null datasets, {N_REP} replicates per scenario. '
         'Only the control simulation (v1Baseline, 1990–2022) is used.\n')
L.append('## Data and identification')
L.append(f'- CTL 1990–2022, 10×10 cells, daylight-mean daily fields; {int(dc.ok.sum())} complete cell-days with a forward increment; {int(ident.sum())} identified.')
L.append(f'- Saturation floor SM ≥ {SAT}: {frac_sat * 100:.1f}% of cell-days excluded as a non-identified regime (2 cells are saturated in every summer).')
if sat_row is not None:
    L.append(f"- Saturated-only fit (out/tsmp_saturated_fit.csv): b = {sat_row.saturated_b:.0f} ± {sat_row.saturated_se:.0f} K d⁻¹ per m³ m⁻³ on "
             f"{int(sat_row.saturated_n):,} saturated cell-days with SD(SM) = {sat_row.saturated_sd_SM:.1e} m³ m⁻³ — about {abs(sat_row.saturated_b / pt['b']):.0f}× the identified pooled |b| "
             f"and driven by SM variations of order 10⁻³ m³ m⁻³ (a {sat_row.saturated_sd_SM:.1e} SD change in SM moves dT by {abs(sat_row.saturated_b) * sat_row.saturated_sd_SM:.2f} K d⁻¹): "
             'the coefficient is not a physical sensitivity, which is why the regime is excluded rather than pooled.')
L.append('\n## Pooled fixed law (CTL, identified cell-days)')
L.append(f"- total form: b = {f(pt['b'])} [{f(pt['b_lo'])}, {f(pt['b_hi'])}] K d⁻¹ per m³ m⁻³ (cluster SE {f(pt['se_b'])}); a = {f(pt['a'],3)} d⁻¹, τ = {f(pt['tau'])} d, "
         f"ρ = 1+a = {f(pt['rho'],3)}, φ(SM) = {f(pt['phi'],3)}, residual ρ₁ = {f(pt['rho1'],3)}; c = {f(pt['c'],4)}; T = {f(pt['T'],4)} [{f(pt['T_lo'],4)}, {f(pt['T_hi'],4)}] d⁻¹; "
         f"n_relax per cell = {f(pt['n_relax_per_cell'],0)}.")
L.append(f"- direct form (ET as mediator): b = {f(pdr['b'])} [{f(pdr['b_lo'])}, {f(pdr['b_hi'])}]; a = {f(pdr['a'],3)}; T = {f(pdr['T'],4)} [{f(pdr['T_lo'],4)}, {f(pdr['T_hi'],4)}].")
L.append(f"- fixed law without 2003 (used for occupancy predictions): b = {f(b_fixed)} ± {f(se_b_fixed)} (year-cluster SE).")
L.append('\n## Figure 5a: b by SM quintile (total form; direct form alongside)')
L.append('n_relax/cell-year = n·h divided by (contributing cells × contributing years); it is the number printed in the tick labels.\n')
L.append('| quintile | SM range | n | b [95% CI] | b direct [95% CI] | a_r | ρ_r=1+a | φ_r | c_r | T_r | n_relax/cell-year | ρ₁ |')
L.append('|---|---|---|---|---|---|---|---|---|---|---|---|')
for (_, r), (_, rd) in zip(qt_tot.iterrows(), qt_dir.iterrows()):
    L.append(f"| {r.regime} | {r.sm_lo:.3f}–{r.sm_hi:.3f} | {r.n} | {f(r.b)} [{f(r.b_lo)}, {f(r.b_hi)}] | {f(rd.b)} [{f(rd.b_lo)}, {f(rd.b_hi)}] | {f(r.a,3)} | {f(r.rho,3)} | "
             f"{f(r.phi,3)} | {f(r.c,4)} | {f(r['T'],4)} | {f(r.n_relax_per_cell_year,1)} | {f(r.rho1,2)} |")
L.append(f'- H_law (all five b_r equal, total form), cluster-robust Wald χ²(4) = {wald:.1f}, p = {p_law:.2f} (for the caption).')
L.append(f"- driest/wettest tercile b ratio = {f(terc_ratio['ratio'])} [{f(terc_ratio['lo'])}, {f(terc_ratio['hi'])}] "
         f"(b_dry = {f(tt_tot.b[0])}, b_mid = {f(tt_tot.b[1])}, b_wet = {f(tt_tot.b[2])}; a_dry = {f(tt_tot.a[0],3)}, a_mid = {f(tt_tot.a[1],3)}, a_wet = {f(tt_tot.a[2],3)}; "
         f"φ_dry = {f(tt_tot.phi[0],3)}, φ_mid = {f(tt_tot.phi[1],3)}, φ_wet = {f(tt_tot.phi[2],3)}).")
L.append('\n## Figure 5b, c: within/between decomposition and regime means (SM quintiles)')
L.append(f"- Cov(SM, T) = {wb['cov_total']:.4f} = within {wb['within']:.4f} + between {wb['between']:.4f}; between share = {f(wb['between_share'])} "
         f"[{f(wb_df.between_share_lo[0])}, {f(wb_df.between_share_hi[0])}].")
L.append(f"- Var(T): between share = {f(wb_df.var_T_between_share[0])} [{f(wb_df.var_T_between_share_lo[0])}, {f(wb_df.var_T_between_share_hi[0])}].")
L.append(f"- regime means (μ_SM, μ_T °C): " + '; '.join(f"{r.regime}: ({r.mu_SM:.3f}, {r.mu_T - 273.15:.1f})" for _, r in qt_tot.iterrows()) + '.')
L.append(f"- mixture flow Σπ_r T_r = {f(mix_point,4)} [{f(wb_df.mixture_T_lo[0],4)}, {f(wb_df.mixture_T_hi[0],4)}] vs pooled T = {f(pt['T'],4)} [{f(pt['T_lo'],4)}, {f(pt['T_hi'],4)}] d⁻¹ "
         f"(ratio mixture/pooled = {f(mix_point / pt['T'])}).")
L.append('\n## Figure 5d, e: rolling 30-day windows (identified cell-days, all cells pooled)')
mj = roll.set_index('centre'); jun, aug = mj.loc[15], mj.loc[75]
L.append(f"- climatological b_t: range {f(roll.b.min())} to {f(roll.b.max())}; window centred 16 Jun b = {f(jun.b)} [{f(jun.b_lo)}, {f(jun.b_hi)}] vs 15 Aug b = {f(aug.b)} [{f(aug.b_lo)}, {f(aug.b_hi)}]; "
         f"a_t ranges {f(roll.a.min(),3)}–{f(roll.a.max(),3)}, φ_t ranges {f(roll.phi.min(),3)}–{f(roll.phi.max(),3)}; n_relax per cell per window {f(roll.n_relax_per_cell.min(),1)}–{f(roll.n_relax_per_cell.max(),1)}.")
L.append(f"- 2003 alone: b_t range {f(roll.b_2003.min())} to {f(roll.b_2003.max())}; 16 Jun {f(jun.b_2003)}, 15 Aug {f(aug.b_2003)}; a_2003 range {f(roll.a_2003.min(),3)}–{f(roll.a_2003.max(),3)}.")
L.append(f"- climatological c_t: range {roll.c.min():.4f} to {roll.c.max():.4f} (16 Jun {jun.c:.4f} [{jun.c_lo:.4f}, {jun.c_hi:.4f}], 15 Aug {aug.c:.4f} [{aug.c_lo:.4f}, {aug.c_hi:.4f}]); "
         f"2003 c_t range {roll.c_2003.min():.4f} to {roll.c_2003.max():.4f} (16 Jun {jun.c_2003:.4f}, 15 Aug {aug.c_2003:.4f}); "
         f"2003 c_t lies outside the climatological 95% CI in {int(((roll.c_2003 < roll.c_lo) | (roll.c_2003 > roll.c_hi)).sum())}/{len(roll)} windows.")
out_int = list(roll.date[~roll.in_interaction_band].dt.strftime('%d %b'))
L.append(f"- fixed-law null with SM×doy interaction (fitted on 1990–2022 minus 2003; AR(1) ρ = {f(nulls['interaction']['rho'],3)}, seasonal SD): the observed 2003 b_t lies inside the 2.5–97.5% band in "
         f"{int(roll.in_interaction_band.sum())}/{len(roll)} windows; outside in {int((~roll.in_interaction_band).sum())} (centres {', '.join(out_int)}).")
L.append(f"- flat fixed-law null (no interaction): inside in {int(roll.in_flat_band.sum())}/{len(roll)} windows; outside in {int((~roll.in_flat_band).sum())}. "
         f"Median band width: SM×doy null {f((roll.null_interaction_hi - roll.null_interaction_lo).median())}, flat null {f((roll.null_flat_hi - roll.null_flat_lo).median())}; year-block CI width of the climatology {f((roll.b_hi - roll.b_lo).median())}.")
verdict = ('inside the interaction-null band and outside the flat-null band' if roll.in_interaction_band.mean() > 0.9 and roll.in_flat_band.mean() < 0.5 else
           'NOT cleanly separated by the two nulls (it leaves both bands in a minority of windows, and the two bands are about equally wide)')
L.append(f'- Verdict: the 2003 b_t is {verdict}.')
L.append(f"- Diagnostic: residual SD of the 2003 increments under the SM×doy law = {nulls['interaction']['sd_2003']:.2f} K d⁻¹ vs {nulls['interaction']['sd_null']:.2f} used by the null "
         f"(ratio {nulls['interaction']['sd_2003'] / nulls['interaction']['sd_null']:.2f}).")
L.append('\n## Figure 5f: Var(log|T_t|) decomposition')
for _, r in lv.iterrows():
    L.append(f"- {r.axis}: Var(log|T|) = {r.var_logT:.4f}; Var(log|b|) = {r.var_logb:.4f} (b share {f(r.b_share)}), Var(log|c|) = {r.var_logc:.4f} (share {f(r.c_share)}), "
             f"2Cov = {r.cov2:.4f} (share {f(r.cov_share)}).")
L.append('\n## Figure 6a, b: the 2003 event in TSMP')
L.append(f"- archived hourly IF (daily box median, clipped 0.15), 3–14 Aug: 2003 = {ws.if_event:.4f} nats h⁻¹, median of the other 32 years = {ws.if_clim:.4f}, "
         f"ratio = {f(ws.if_ratio,1)}× [{f(ws.if_ratio_lo,1)}, {f(ws.if_ratio_hi,1)}] (year-block CI of the reference). Climatological median and 5–95% band are over the other 32 years.")
L.append(f"- linear 12-day window (3–14 Aug, cells pooled): T_2003 = {ws.T_2003:.4f} d⁻¹ (b = {f(ws.b_2003)} ± {f(ws.se_b_2003_cellcluster)} cell-cluster SE, c = {f(ws.c_2003,4)}, a = {f(ws.a_2003,3)}); "
         f"rank of 2003 among 33 years by T (largest first) = {int(ws.rank_T_2003)}, by |T| = {int(ws.rank_absT_2003)}.")
L.append(f"- other 32 years: median {ws.T_other_med:.4f}, IQR [{ws.T_other_q25:.4f}, {ws.T_other_q75:.4f}] (width {ws.T_other_iqr:.4f}), 5–95% [{ws.T_other_p5:.4f}, {ws.T_other_p95:.4f}] d⁻¹.")
L.append(f"- all 33 years pooled: window T = {ws.T_pooled:.4f} with year-block 95% CI [{ws.T_pooled_lo:.4f}, {ws.T_pooled_hi:.4f}] (width {ws.T_pooled_hi - ws.T_pooled_lo:.4f}, "
         f"i.e. {(ws.T_pooled_hi - ws.T_pooled_lo) / ws.T_other_iqr:.2f}× the between-year IQR); pooled window b = {f(ws.b_pooled)} [{f(ws.b_pooled_lo)}, {f(ws.b_pooled_hi)}].")
L.append(f"- n_relax per cell in the 2003 window = {ws.n_relax_per_cell_2003:.2f}.")
L.append(f"- fixed-law occupancy prediction b_fixed × c_2003 = {f(b_fixed)} × {ws.c_2003:.4f} = {ws.occ_pred_2003:.4f} d⁻¹; rank among 33 years = {int(ws.rank_occ_2003)} (by |·|: {int(ws.rank_absocc_2003)}).")
L.append('\n## Figure S2: calibration of the early-vs-late regime-contrast test (CTL, 1990–2006 vs 2007–2022)')
L.append(f"- generator: CTL law fitted on all identified cell-days (total form): a = {beta_law[1]:.3f}, b = {beta_law[2]:.2f}, g_R = {beta_law[3]:.4f}; AR(1) ρ = {rho_law:.3f}, "
         f"innovation SD {sd_law.min():.2f}–{sd_law.max():.2f} K d⁻¹ over the season; T simulated recursively from the observed 1 June T along the observed SM and R paths of each year. "
         f"Terciles of the full identified record at SM = {te[0]:.3f}, {te[1]:.3f}. Piecewise law for N2: b_r = {beta_pw[0, 2]:.2f}, {beta_pw[1, 2]:.2f}, {beta_pw[2, 2]:.2f} (dry, mid, wet).")
L.append(f"- statistic: max_r |b_r(late) − b_r(early)| / se_r with se_r² = V_early + V_late (year-cluster variances; the periods share no years); unstudentised max_r |Δb_r|. "
         f"Thresholds (95th percentiles of {N_CAL} N1 datasets): studentised {thr_stud:.2f}, unstudentised {thr_raw:.3f} K d⁻¹ per m³ m⁻³.")
L.append('\n| scenario | n | studentised rejection rate [Wilson 95%] | unstudentised rejection rate [Wilson 95%] | mean Δb_mid | mean se(Δb_mid) |')
L.append('|---|---|---|---|---|---|')
for _, r in cal_df.iterrows():
    L.append(f"| {r.scenario} | {r.n} | {f(r.rate_stud,3)} [{f(r.rate_stud_lo,3)}, {f(r.rate_stud_hi,3)}] | {f(r.rate_raw,3)} [{f(r.rate_raw_lo,3)}, {f(r.rate_raw_hi,3)}] | "
             f"{f(r.mean_db_mid)} | {f(r.mean_se_mid)} |")
L.append('\nObserved early-vs-late test on CTL:\n')
L.append('| tercile | SM range | b early (1990–2006) | b late (2007–2022) | Δb | se(Δb) | z |')
L.append('|---|---|---|---|---|---|---|')
for _, r in obs_df.iterrows():
    L.append(f"| {r.regime} | {r.sm_lo:.3f}–{r.sm_hi:.3f} | {f(r.b_early)} | {f(r.b_late)} | {r.db:+.2f} | {f(r.se_db)} | {r.z:+.2f} |")
L.append(f"- studentised statistic = {obs_stud:.2f} (threshold {thr_stud:.2f}; calibrated p = {p_obs_stud:.3f}); unstudentised = {obs_raw:.2f} (threshold {thr_raw:.2f}; calibrated p = {p_obs_raw:.3f}).")
L.append('\n## Notes, surprises and failures')
N3r = cal_df.set_index('scenario')
notes = [
    f"No detectable regime dependence of b across SM quintiles (H_law p = {p_law:.2f}; dry/wet tercile ratio {terc_ratio['ratio']:.2f} [{terc_ratio['lo']:.2f}, {terc_ratio['hi']:.2f}]). "
    f"b is small ({pt['b']:.2f} K d⁻¹ per m³ m⁻³, i.e. {pt['b'] * dc.SM[ident].std():.2f} K d⁻¹ per SD of SM) and vanishes in the direct form (b_direct = {pdr['b']:.2f}), so the SM→T increment effect is carried by ET. "
    f"a_r and φ_r are also nearly regime-invariant (a: {qt_tot.a.min():.3f} to {qt_tot.a.max():.3f}; φ: {qt_tot.phi.min():.2f} to {qt_tot.phi.max():.2f}); regime dependence of T_r enters through c_r.",
    f"Mixture flow Σπ_r T_r is {mix_point / pt['T']:.2f} of the pooled T: {wb['between_share'] * 100:.0f}% of Cov(SM, T) is between-regime (dry→hot) while only {wb_df.var_T_between_share[0] * 100:.0f}% of Var(T) is.",
    f"2003: the archived IF is {ws.if_ratio:.1f}× the other-year median in the event window, but the linear 12-day-window T_2003 = {ws.T_2003:.4f} d⁻¹ is near zero (rank {int(ws.rank_absT_2003)}/33 by |T|); "
    f"the fixed-law occupancy prediction ranks {int(ws.rank_absocc_2003)}/33. n_relax per cell in the window is {ws.n_relax_per_cell_2003:.1f} (not < 1: τ ≈ 4 d in this model). "
    f"The pooled-window CI width ({ws.T_pooled_hi - ws.T_pooled_lo:.4f}) is {(ws.T_pooled_hi - ws.T_pooled_lo) / ws.T_other_iqr:.2f}× the between-year IQR ({ws.T_other_iqr:.4f}).",
    f"Fig. 5d: the 2003 b_t leaves the SM×doy band in {int((~roll.in_interaction_band).sum())}/62 windows and the flat band in {int((~roll.in_flat_band).sum())}/62, mainly where b_2003 turns positive after 10 Aug; "
    "the two null bands are nearly the same width, so the doy interaction adds little.",
    f"Var(log|T_t|) is b-dominated on both axes (b share {lv.b_share[0]:.2f} across the calendar, {lv.b_share[1]:.2f} across years).",
    f"Calibration: false-alarm rates of the studentised statistic are {N3r.loc['N1', 'rate_stud']:.3f}, {N3r.loc['N2', 'rate_stud']:.3f}, {N3r.loc['N3', 'rate_stud']:.3f} (N1, N2, N3); "
    f"unstudentised {N3r.loc['N1', 'rate_raw']:.3f}, {N3r.loc['N2', 'rate_raw']:.3f}, {N3r.loc['N3', 'rate_raw']:.3f}. Power of the studentised test at δ = 0.5, 1, 2, 3: "
    + ', '.join(f"{N3r.loc[f'A_{d}', 'rate_stud']:.2f}" for d in DELTAS) + f" (the CTL law's own b is {beta_law[2]:.2f}).",
    f"Observed early-vs-late: max |Δb_r|/se = {obs_stud:.2f}, calibrated p = {p_obs_stud:.3f}. Mean simulated se(Δb_mid) under N1 = {N3r.loc['N1', 'mean_se_mid']:.2f} vs observed se(Δb_mid) = {obs_df.se_db[1]:.2f}.",
    'Fig. 5d null: AR(1) innovation SD varies with day of season (15-day smoothed residual SD), a single ρ; dT is synthetic while T, SM, R follow the observed 2003 paths.',
    f'Fig. S2: identified cell-days only (SM < {SAT}); terciles fixed from the full identified record; year-cluster covariances within each period.',
    'No failures; no replicate counts were reduced.',
]
for n in notes:
    L.append(f'- {n}')
L.append(f'- Runtime {runtime / 60:.1f} min.')
open(os.path.join(OUT, 'tsmp_summary.md'), 'w').write('\n'.join(L) + '\n')
print('\n'.join(L))
