#!/usr/bin/env python3
"""
mead_regime.py -- regime-resolved linear LKIF at the Mead, Nebraska flux towers (Figure 3).

Sites (within ~1.6 km of each other, same weather and soil, different water supply):
    US-Ne1  irrigated continuous maize
    US-Ne2  irrigated maize-soy rotation
    US-Ne3  rainfed   maize-soy rotation

Framework (fixed by the paper):
    within each summer (JJA, 2001-2024) the daily forward increment  dLE_t = LE_{t+1} - LE_t
    is regressed on [1, LE_t, SW_IN_t, TA_t, SWC_t]   (target LE, source SW_IN, controls TA, SWC)
    in physical units (W m-2), so b is in d-1.  Linear LKIF  T = b c,  c = Cov(SW_IN, LE)/Var(LE),
    both evaluated inside the regime.  Regime labels are functions of the source-side / exogenous
    state at time t only (SWC terciles, phenology GPP_t/max GPP of the site-year, month of season,
    and SWC median split x GPP tercile).  SEs are cluster-robust by year; CIs are a year-block
    bootstrap (B = 1000, seed 0).

Identification check: the same-day instantaneous regression  LE_t on [1, SW_IN_t, TA_t, SWC_t]
inside each regime (coefficient k_r) is compared with b_r.  Robustness: (i) hourly within-day
sensitivity k_h from  LE_h = day FE + hour-of-day dummies + k_h SW_IN_h + beta TA_h (+ VPD_h),
measured LE and SW_IN only (QC == 0), daytime 08-17 LST, regime = the day's SWC tercile (daily
thresholds); (ii) the daily b / k tercile fits restricted to days with high LE data quality.
tau_LE = -1/a by SWC tercile with year-block CIs.

Run from the repository root:  python3 code/mead_regime.py
Outputs: out/mead_*.csv, out/mead_summary.md, figures/fig3_mead.{pdf,png}, figures/figA1_mead_2d.{pdf,png}
"""
from __future__ import annotations
import os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import rlkif as rk
import figstyle as fs

DATA = os.path.join(ROOT, 'data', 'mead')
OUT = os.path.join(ROOT, 'out')
FIG = os.path.join(ROOT, 'figures')
os.makedirs(OUT, exist_ok=True); os.makedirs(FIG, exist_ok=True)

SITES = ['US-Ne1', 'US-Ne2', 'US-Ne3']
SITE_DESC = {'US-Ne1': 'irrigated continuous maize', 'US-Ne2': 'irrigated maize-soy',
             'US-Ne3': 'rainfed maize-soy'}
SITE_KEY = {'US-Ne1': 'ne1', 'US-Ne2': 'ne2', 'US-Ne3': 'ne3'}
B_BOOT, SEED = 1000, 0
SWC_LAB = ['dry', 'mid', 'wet']
GPP_LAB = ['low', 'mid', 'high']
DOS_LAB = ['Jun', 'Jul', 'Aug']


# ----------------------------------------------------------------------------- data
def load(site: str) -> pd.DataFrame:
    f = os.path.join(DATA, f'AMF_{site}_FLUXNET_FLUXMET_DD_2001-2024_v1.3_r1.csv')
    d = pd.read_csv(f, na_values=[-9999], low_memory=False).copy()
    d['t'] = pd.to_datetime(d.TIMESTAMP.astype(str), format='%Y%m%d')
    d = d[['t', 'LE_F_MDS', 'LE_F_MDS_QC', 'SW_IN_F', 'TA_F', 'VPD_F', 'P_F', 'SWC_F_MDS_1', 'SWC_F_MDS_2',
           'SWC_F_MDS_3', 'GPP_NT_VUT_REF']].rename(
        columns={'LE_F_MDS': 'LE', 'LE_F_MDS_QC': 'LEqc', 'SW_IN_F': 'SW_IN', 'TA_F': 'TA', 'VPD_F': 'VPD',
                 'P_F': 'P', 'SWC_F_MDS_1': 'SWC', 'GPP_NT_VUT_REF': 'GPP'}).copy()
    d['SWC23'] = d[['SWC_F_MDS_2', 'SWC_F_MDS_3']].mean(axis=1)
    d['year'] = d.t.dt.year
    d['month'] = d.t.dt.month
    # phenology: GPP_t relative to the site-year peak daily GPP (peak over the whole year)
    d['GPPmax'] = d.groupby('year').GPP.transform('max')
    d['GPPrel'] = d.GPP / d.GPPmax
    d = d[d.month.isin([6, 7, 8])].reset_index(drop=True)
    d['site'] = site
    # forward increments within a summer (NaN at gaps / summer end)
    d['dLE'] = rk.increments(d, 'LE', 'year', dt_col='t', step=pd.Timedelta(days=1))
    d['dTA'] = rk.increments(d, 'TA', 'year', dt_col='t', step=pd.Timedelta(days=1))
    d['SW_IN_next'] = d.SW_IN + rk.increments(d, 'SW_IN', 'year', dt_col='t', step=pd.Timedelta(days=1))
    # regime labels (site-specific terciles on the JJA distribution), evaluated at t
    d['r_swc'] = tercile(d.SWC, SWC_LAB)
    d['r_swc23'] = tercile(d.SWC23, SWC_LAB)
    d['r_gpp'] = tercile(d.GPPrel, GPP_LAB)
    d['r_dos'] = d.month.map({6: 'Jun', 7: 'Jul', 8: 'Aug'})
    d['r_swc2'] = np.where(d.SWC.isna(), None, np.where(d.SWC <= d.SWC.median(), 'dry', 'wet'))
    d['r_2d'] = np.where(d.r_swc2.isna() | d.r_gpp.isna(), None, d.r_swc2.astype(str) + '/' + d.r_gpp.astype(str))
    return d


def tercile(x: pd.Series, labels):
    q = x.quantile([1 / 3, 2 / 3]).to_numpy()
    out = pd.Series(pd.cut(x, [-np.inf, q[0], q[1], np.inf], labels=labels), index=x.index).astype(object)
    out[x.isna()] = None
    return out


# ----------------------------------------------------------------------------- helpers
def ols_cluster(A, y, cluster=None):
    """OLS with cluster-robust SEs (same sandwich as rlkif.linear_fit).  Returns (beta, se)."""
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - A @ beta
    XtX_inv = np.linalg.pinv(A.T @ A)
    if cluster is None:
        V = (res @ res / max(len(y) - A.shape[1], 1)) * XtX_inv
    else:
        cl = pd.factorize(cluster)[0]
        G = cl.max() + 1
        meat = np.zeros((A.shape[1], A.shape[1]))
        for g in range(G):
            m = cl == g
            u = A[m].T @ res[m]
            meat += np.outer(u, u)
        V = XtX_inv @ meat @ XtX_inv * (G / max(G - 1, 1))
    return beta, np.sqrt(np.diag(V))


def instantaneous(Y, X, Z, cluster=None):
    """Same-day regression Y on [1, X, Z]; returns coefficient on X and its SE."""
    A = np.column_stack([np.ones(len(Y)), X, Z])
    beta, se = ols_cluster(A, Y, cluster)
    return beta[1], se[1]


def persistence(X, Xn):
    """Lag-1 persistence of the source: OLS slope of X_{t+1} on X_t (rows labelled at t)."""
    ok = np.isfinite(X) & np.isfinite(Xn)
    return np.cov(X[ok], Xn[ok])[0, 1] / np.var(X[ok], ddof=1) if ok.sum() > 3 else np.nan


def arrays(d: pd.DataFrame, y='LE', x='SW_IN', controls=('TA', 'SWC'), dy='dLE'):
    """Complete-case design; returns dict of aligned arrays."""
    dyv, Y, X, Z, idx = rk.design(d, y, x, list(controls), d[dy].to_numpy(dtype=float))
    sub = d.iloc[idx]
    return dict(dy=dyv, Y=Y, X=X, Z=Z, idx=idx, year=sub.year.to_numpy(),
                Xn=sub.SW_IN_next.to_numpy(dtype=float),
                lab={k: sub[k].to_numpy(dtype=object) for k in
                     ('r_swc', 'r_swc23', 'r_gpp', 'r_dos', 'r_swc2', 'r_2d')})


def fit_regimes(ar, labkey, cluster=True, order=None):
    lab = ar['lab'][labkey]
    ok = ~pd.isna(lab)
    cl = ar['year'][ok] if cluster else None
    tab = rk.regime_fit(ar['dy'][ok], ar['Y'][ok], ar['X'][ok], ar['Z'][ok], lab[ok], cluster=cl)
    # instantaneous coefficient k_r inside each regime
    ks, kse, ph = [], [], []
    for r in tab.regime:
        m = ok & (lab == r)
        k, s = instantaneous(ar['Y'][m], ar['X'][m], ar['Z'][m], ar['year'][m] if cluster else None)
        ks.append(k); kse.append(s); ph.append(persistence(ar['X'][m], ar['Xn'][m]))
    tab['k'] = ks; tab['se_k'] = kse; tab['phi_X'] = ph
    # diagnostic: if LE_t = M_t + k X_t with M_{t+1} = rho M_t + noise and X_{t+1} = phi X_t + noise,
    # then dLE_t = (rho - 1) LE_t + k (phi - rho) X_t, i.e. a = rho - 1 and b = k (phi - rho)
    tab['b_pred'] = tab.k * (tab.phi_X - (1 + tab.a))
    if order is not None:
        tab['regime'] = pd.Categorical(tab.regime, order, ordered=True)
        tab = tab.sort_values('regime').reset_index(drop=True)
        tab['regime'] = tab.regime.astype(str)
    return tab


def sub_arrays(ar, rows):
    return dict(dy=ar['dy'][rows], Y=ar['Y'][rows], X=ar['X'][rows], Z=ar['Z'][rows],
                year=ar['year'][rows], Xn=ar['Xn'][rows], lab={k: v[rows] for k, v in ar['lab'].items()})


def _fit3(ar, labkey, r):
    """(b, c, a) of the increment regression inside regime r (no SEs; used in the bootstrap)."""
    lab = ar['lab'][labkey]
    m = lab == r
    if m.sum() < 40:
        return np.nan, np.nan, np.nan
    f = rk.linear_fit(ar['dy'][m], ar['Y'][m], ar['X'][m], ar['Z'][m])
    return f['b'], f['c'], f['a']


BOOT_STATS = (['b_swc_' + r for r in SWC_LAB] + ['b_gpp_' + r for r in GPP_LAB] +
              ['b_dos_' + r for r in DOS_LAB] +
              ['ratio_b_dry_wet', 'dT_dry_wet', 'law', 'occ', 'law_share', 'occ_share',
               'k_dry', 'k_wet', 'ratio_k_dry_wet'] + ['k_swc_' + r for r in SWC_LAB] +
              ['tau_swc_' + r for r in SWC_LAB] + ['ratio_tau_dry_wet'])


def boot_stat(ar):
    """Returns stat_fn(wt) for rlkif.block_bootstrap: all daily bootstrap statistics for one site."""
    def fn(wt):
        rows = rk.weighted_rows(wt)
        s = sub_arrays(ar, rows)
        out = []
        bca = {r: _fit3(s, 'r_swc', r) for r in SWC_LAB}
        out += [bca[r][0] for r in SWC_LAB]
        out += [_fit3(s, 'r_gpp', r)[0] for r in GPP_LAB]
        out += [_fit3(s, 'r_dos', r)[0] for r in DOS_LAB]
        (bd, cd, _), (bw, cw, _) = bca['dry'], bca['wet']
        sp = rk.shapley_split(bw, cw, bd, cd)          # T_dry - T_wet
        out += [bd / bw, sp['dT'], sp['law'], sp['occ'], sp['law_share'], sp['occ_share']]
        k = {r: instantaneous(*(s[q][s['lab']['r_swc'] == r] for q in ('Y', 'X', 'Z')))[0] for r in SWC_LAB}
        out += [k['dry'], k['wet'], k['dry'] / k['wet']]
        out += [k[r] for r in SWC_LAB]
        tau = [-1.0 / bca[r][2] if bca[r][2] < 0 else np.nan for r in SWC_LAB]
        out += tau + [tau[0] / tau[2]]
        return np.array(out, dtype=float)
    return fn


def two_cluster_1d(x):
    """Two-cluster split of a 1-D sample (exact k-means: best threshold on the sorted values)."""
    xs = np.sort(x)
    best, thr = np.inf, None
    for i in range(1, len(xs)):
        lo, hi = xs[:i], xs[i:]
        ss = ((lo - lo.mean()) ** 2).sum() + ((hi - hi.mean()) ** 2).sum()
        if ss < best:
            best, thr = ss, 0.5 * (xs[i - 1] + xs[i])
    return thr


# ----------------------------------------------------------------------------- hourly within-day sensitivity
HR = os.path.join(ROOT, 'data', 'mead_hr')
HOURS = list(range(8, 18))            # TIMESTAMP_START hour 08..17 local standard time (08:00-17:59)
HR_SPECS = (('TA', ('TA',)), ('TA+VPD', ('TA', 'VPD')))


def load_hourly(site: str, d: pd.DataFrame) -> pd.DataFrame:
    """Hourly JJA extract with the day's SWC tercile label taken from the DAILY analysis (same thresholds)."""
    h = pd.read_csv(os.path.join(HR, f'{site}_HR_JJA.csv.gz'), na_values=[-9999])
    h['t'] = pd.to_datetime(h.TIMESTAMP_START.astype(str), format='%Y%m%d%H%M')
    h['date'] = h.t.dt.normalize()
    h['hour'] = h.t.dt.hour
    h['year'] = h.t.dt.year
    h['r_swc'] = h.date.map(d.set_index('t').r_swc)
    return h.rename(columns={'LE_F_MDS': 'LE', 'SW_IN_F': 'SW_IN', 'TA_F': 'TA', 'VPD_F': 'VPD'})


def measured_fraction(h: pd.DataFrame) -> pd.Series:
    """Per day: fraction of the 24 hours with MEASURED LE (LE_F_MDS_QC == 0; missing counts as not measured)."""
    return h.groupby('date').LE_F_MDS_QC.apply(lambda x: float((x == 0).sum()) / 24.0)


def hourly_fe(h: pd.DataFrame, controls):
    """Within-day design: rows = daytime hours with measured LE and SW_IN; day FE removed by within-day
    demeaning (exact FWL, days nest inside regimes and years); hour-of-day dummies (ref. 08) and controls."""
    day = h[(h.SW_IN_POT > 0) & h.hour.isin(HOURS)].copy()
    need = ['LE', 'SW_IN'] + list(controls)
    day = day[np.isfinite(day[need].to_numpy(float)).all(axis=1) & day.r_swc.notna()]
    keep = ((day.LE_F_MDS_QC == 0) & (day.SW_IN_F_QC == 0)).to_numpy()
    ret = day[keep].copy()
    ret = ret[ret.groupby('date').LE.transform('size') >= 2]          # a day needs >= 2 hours to inform k_h
    Hd = (ret.hour.to_numpy()[:, None] == np.array(HOURS[1:])[None, :]).astype(float)
    M = np.column_stack([ret.SW_IN.to_numpy(float), ret[list(controls)].to_numpy(float), Hd,
                         ret.LE.to_numpy(float)])
    g = pd.factorize(ret.date)[0]
    sums = np.zeros((g.max() + 1, M.shape[1]))
    np.add.at(sums, g, M)
    Mt = M - (sums / np.bincount(g)[:, None])[g]
    lab_all = day.r_swc.to_numpy(object)
    return dict(X=Mt[:, :-1], y=Mt[:, -1], year=ret.year.to_numpy(), lab=ret.r_swc.to_numpy(object),
                date=ret.date.to_numpy(),
                n_daytime={r: int((lab_all == r).sum()) for r in SWC_LAB} | {'pooled': len(day)},
                n_qc={r: int(((lab_all == r) & keep).sum()) for r in SWC_LAB} | {'pooled': int(keep.sum())})


def hourly_tables(site: str, h: pd.DataFrame):
    """k_h per SWC tercile and pooled, cluster SE by year, year-block bootstrap (B, seed as daily)."""
    rows, boots = [], []
    for spec, ctl in HR_SPECS:
        H = hourly_fe(h, ctl)
        years = np.unique(H['year'])
        regs = SWC_LAB + ['pooled']
        mask = {r: (H['lab'] == r) if r != 'pooled' else np.ones(len(H['y']), bool) for r in regs}
        XtX = {r: np.array([H['X'][mask[r] & (H['year'] == y)].T @ H['X'][mask[r] & (H['year'] == y)]
                            for y in years]) for r in regs}
        Xty = {r: np.array([H['X'][mask[r] & (H['year'] == y)].T @ H['y'][mask[r] & (H['year'] == y)]
                            for y in years]) for r in regs}

        def fn(wt):
            k = {r: np.linalg.solve(np.tensordot(wt, XtX[r], 1), np.tensordot(wt, Xty[r], 1))[0] for r in regs}
            return np.array([k['dry'], k['mid'], k['wet'], k['pooled'], k['dry'] / k['wet']])
        draws = rk.block_bootstrap(fn, years, B=B_BOOT, seed=SEED)
        lo, hi = rk.ci(draws)
        point = fn(np.ones(len(years)))
        for j, r in enumerate(regs):
            m = mask[r]
            beta, se = ols_cluster(H['X'][m], H['y'][m], H['year'][m])
            assert abs(beta[0] - point[j]) < 1e-9
            rows.append(dict(site=site, spec=spec, regime=r, k_h=beta[0], se_k_h=se[0], k_h_lo=lo[j], k_h_hi=hi[j],
                             beta_TA=beta[1], n_hours=int(m.sum()), n_days=int(len(np.unique(H['date'][m]))),
                             n_years=int(len(np.unique(H['year'][m]))), n_daytime=H['n_daytime'][r],
                             n_qc_pass=H['n_qc'][r], frac_qc_retained=H['n_qc'][r] / H['n_daytime'][r]))
        boots.append(dict(site=site, spec=spec, stat='ratio_k_h_dry_wet', value=point[4], lo=lo[4], hi=hi[4],
                          n_valid=int(np.isfinite(draws[:, 4]).sum())))
    return rows, boots


# ----------------------------------------------------------------------------- daily QC restriction
QC_FILTERS = ('daily LE_F_MDS_QC >= 0.8', 'measured fraction >= 0.8')


def qc_daily(site, d, ar, meas):
    """Daily b and k by SWC tercile on days whose LE quality passes a filter on BOTH t and t+1
    (the increment uses LE_{t+1}); tercile labels keep the full-sample thresholds."""
    rows = []
    flag = {QC_FILTERS[0]: d.LEqc >= 0.8, QC_FILTERS[1]: d.t.map(meas) >= 0.8}
    for name, f in flag.items():
        f = f.fillna(False).astype(float)
        fn = f.groupby(d.year).shift(-1).fillna(0.0)
        ok = ((f > 0) & (fn > 0)).to_numpy()[ar['idx']]
        sa = sub_arrays(ar, np.flatnonzero(ok))
        tab = fit_regimes(sa, 'r_swc', order=SWC_LAB).set_index('regime')
        for r in SWC_LAB:
            rows.append(dict(site=site, filter=name, regime=r, n=int(tab.n[r]), frac_rows_kept=ok.mean(),
                             frac_days_pass=float((f > 0).mean()),
                             b=tab.b[r], se_b=tab.se_b[r], k=tab.k[r], se_k=tab.se_k[r], a=tab.a[r],
                             tau=tab.tau[r], ratio_b_dry_wet=tab.b['dry'] / tab.b['wet'],
                             ratio_k_dry_wet=tab.k['dry'] / tab.k['wet']))
    return rows


def ordering(v: pd.Series, absval=False):
    v = v.abs() if absval else v
    return ' > '.join(v.sort_values(ascending=False).index)


# ----------------------------------------------------------------------------- main analysis
def main():
    D = {s: load(s) for s in SITES}
    AR = {s: arrays(D[s]) for s in SITES}

    regime_rows, pooled_rows, boot_rows = [], [], []
    for s in SITES:
        ar = AR[s]
        f = rk.linear_fit(ar['dy'], ar['Y'], ar['X'], ar['Z'], cluster=ar['year'])
        k, se_k = instantaneous(ar['Y'], ar['X'], ar['Z'], ar['year'])
        wb = rk.within_between(ar['X'], ar['Y'], ar['lab']['r_swc'])
        pooled_rows.append(dict(site=s, n=f['n'], n_years=len(np.unique(ar['year'])), b=f['b'], se_b=f['se_b'],
                                c=f['c'], T=f['T'], a=f['a'], se_a=f['se_a'], tau=f['tau'], h=f['h'],
                                n_relax=f['n_relax'], rho1=f['rho1'], sigma=f['sigma'], k=k, se_k=se_k,
                                sd_SWIN=ar['X'].std(), sd_LE=ar['Y'].std(),
                                phi_X=persistence(ar['X'], ar['Xn']),
                                cov_between_share_swc=wb['between_share']))
        for key, name, order in (('r_swc', 'swc', SWC_LAB), ('r_swc23', 'swc23', SWC_LAB),
                                 ('r_gpp', 'gpp', GPP_LAB), ('r_dos', 'dos', DOS_LAB),
                                 ('r_swc2', 'swc2', ['dry', 'wet'])):
            tab = fit_regimes(ar, key, order=order)
            tab['T_mix'] = (tab.pi * tab['T']).sum()
            for _, r in tab.iterrows():
                regime_rows.append(dict(site=s, regime_var=name, **r.to_dict()))
        draws = rk.block_bootstrap(boot_stat(ar), ar['year'], B=B_BOOT, seed=SEED)
        lo, hi = rk.ci(draws)
        point = boot_stat(ar)(np.ones(len(ar['dy'])))
        for j, nm in enumerate(BOOT_STATS):
            boot_rows.append(dict(site=s, stat=nm, value=point[j], lo=lo[j], hi=hi[j],
                                  boot_median=np.nanmedian(draws[:, j]),
                                  n_valid=int(np.isfinite(draws[:, j]).sum())))
        print(f'{s}: pooled b={f["b"]:+.4f} (se {f["se_b"]:.4f})  a={f["a"]:+.3f}  tau={f["tau"]:.2f} d'
              f'  n={f["n"]}  rho1={f["rho1"]:+.3f}')

    REG = pd.DataFrame(regime_rows)
    POOL = pd.DataFrame(pooled_rows)
    BOOT = pd.DataFrame(boot_rows)

    def _ci(row):
        out = {f'{q}_{e}': np.nan for q in ('b', 'k', 'tau') for e in ('lo', 'hi')}
        for q in ('b', 'k', 'tau'):
            m = (BOOT.site == row.site) & (BOOT.stat == f"{q}_{row.regime_var}_{row.regime}")
            if m.any():
                out[f'{q}_lo'], out[f'{q}_hi'] = BOOT[m].lo.iloc[0], BOOT[m].hi.iloc[0]
        return pd.Series(out)
    REG = pd.concat([REG, REG.apply(_ci, axis=1)], axis=1)
    REG.to_csv(os.path.join(OUT, 'mead_regimes.csv'), index=False)
    POOL.to_csv(os.path.join(OUT, 'mead_pooled.csv'), index=False)
    BOOT.to_csv(os.path.join(OUT, 'mead_bootstrap.csv'), index=False)

    # 2-D table: SWC median split x GPP tercile
    rows2 = []
    for s in SITES:
        tab = fit_regimes(AR[s], 'r_2d')
        for _, r in tab.iterrows():
            sw, gp = r.regime.split('/')
            rows2.append(dict(site=s, swc=sw, gpp=gp, **{k: v for k, v in r.to_dict().items() if k != 'regime'}))
    TAB2 = pd.DataFrame(rows2)
    TAB2['t_b'] = TAB2.b / TAB2.se_b
    TAB2.to_csv(os.path.join(OUT, 'mead_2d.csv'), index=False)

    # hourly within-day k_h and daily QC-restricted check
    hr_rows, hr_boot, qc_rows = [], [], []
    for s in SITES:
        h = load_hourly(s, D[s])
        r_, b_ = hourly_tables(s, h)
        hr_rows += r_; hr_boot += b_
        qc_rows += qc_daily(s, D[s], AR[s], measured_fraction(h))
        print(f'{s}: hourly done')
    HRS = pd.DataFrame(hr_rows)
    HRB = pd.DataFrame(hr_boot)
    QC = pd.DataFrame(qc_rows)
    HRS.to_csv(os.path.join(OUT, 'mead_hourly_k.csv'), index=False)
    HRB.to_csv(os.path.join(OUT, 'mead_hourly_boot.csv'), index=False)
    QC.to_csv(os.path.join(OUT, 'mead_qc_daily.csv'), index=False)

    # SWC -> TA null (target TA, source SWC, control SW_IN), pooled and by SWC tercile
    null_rows = []
    for s in SITES:
        ar = arrays(D[s], y='TA', x='SWC', controls=('SW_IN',), dy='dTA')
        f = rk.linear_fit(ar['dy'], ar['Y'], ar['X'], ar['Z'], cluster=ar['year'])
        null_rows.append(dict(site=s, regime='pooled', n=f['n'], b=f['b'], se_b=f['se_b'], t=f['b'] / f['se_b'],
                              c=f['c'], T=f['T'], a=f['a'], tau=f['tau'], rho1=f['rho1']))
        tab = rk.regime_fit(ar['dy'], ar['Y'], ar['X'], ar['Z'], ar['lab']['r_swc'], cluster=ar['year'])
        for _, r in tab.iterrows():
            null_rows.append(dict(site=s, regime=r.regime, n=r.n, b=r.b, se_b=r.se_b, t=r.b / r.se_b,
                                  c=r.c, T=r['T'], a=r.a, tau=r.tau, rho1=r.rho1))
    NULL = pd.DataFrame(null_rows)
    NULL.to_csv(os.path.join(OUT, 'mead_swc_ta_null.csv'), index=False)

    # crop split (Ne2 / Ne3): two-cluster split on the site-year peak daily GPP
    crop_rows, cropfit_rows = [], []
    for s in SITES:
        d = D[s]
        peak = d.groupby('year').GPPmax.first().dropna()
        if s == 'US-Ne1':
            thr = np.nan
            crop = pd.Series('maize', index=peak.index)
        else:
            thr = two_cluster_1d(peak.to_numpy())
            crop = pd.Series(np.where(peak > thr, 'maize', 'soy'), index=peak.index)
        for y in sorted(d.year.unique()):
            crop_rows.append(dict(site=s, year=int(y), peak_GPP=peak.get(y, np.nan), threshold=thr,
                                  crop=crop.get(y, 'unassigned')))
        d['crop'] = d.year.map(crop)
        ar = AR[s]
        cropv = d.crop.to_numpy(dtype=object)[ar['idx']]
        for cr in ('maize', 'soy'):
            m = cropv == cr
            if m.sum() < 100:
                continue
            sa = sub_arrays(ar, np.flatnonzero(m))
            tab = fit_regimes(sa, 'r_swc', order=SWC_LAB)
            bd = tab.set_index('regime').b
            for _, r in tab.iterrows():
                cropfit_rows.append(dict(site=s, crop=cr, n_years=int(len(np.unique(sa['year']))),
                                         regime=r.regime, n=r.n, b=r.b, se_b=r.se_b, c=r.c, T=r['T'], a=r.a,
                                         k=r.k, se_k=r.se_k,
                                         ratio_b_dry_wet=bd.get('dry', np.nan) / bd.get('wet', np.nan)))
    CROP = pd.DataFrame(crop_rows)
    CROPFIT = pd.DataFrame(cropfit_rows)
    CROP.to_csv(os.path.join(OUT, 'mead_crop_assignment.csv'), index=False)
    CROPFIT.to_csv(os.path.join(OUT, 'mead_crop_swc.csv'), index=False)

    figure3(REG, POOL, BOOT, HRS)
    figure_a1(TAB2)
    summary(REG, POOL, TAB2, BOOT, NULL, CROP, CROPFIT, HRS, HRB, QC)


# ----------------------------------------------------------------------------- figures
def figure3(REG, POOL, BOOT, HRS):
    """2 x 3 panels; house rule: nothing inside the data area except data marks (legend shared below)."""
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fs.setup()
    fig = plt.figure(figsize=(fs.W2, 4.9))
    gs = GridSpec(2, 3, figure=fig, hspace=0.72, wspace=0.62, left=0.085, right=0.99, top=0.93, bottom=0.16)
    ax = {k: fig.add_subplot(gs[i // 3, i % 3]) for i, k in enumerate('abcdef')}
    off = {'US-Ne1': -0.22, 'US-Ne2': 0.0, 'US-Ne3': 0.22}
    handles = {}

    def dots(a, get, labels, xt, pooled):
        for s in SITES:
            col = fs.COL[SITE_KEY[s]]
            v, lo, hi = get(s)
            a.axhline(pooled(s), color=col, lw=0.8, ls=(0, (3, 2)), alpha=0.45, zorder=1)
            handles[s] = a.errorbar(np.arange(len(labels)) + off[s], v, yerr=[v - lo, hi - v], fmt='o', color=col,
                                    ms=3.2, elinewidth=0.8, capsize=1.8, capthick=0.8, zorder=3)
        a.set_xticks(np.arange(len(labels)))
        a.set_xticklabels(xt)
        a.grid(axis='x', visible=False)
        a.set_xlim(-0.55, len(labels) - 0.45)

    def reg(var, q, labels):
        def get(s):
            t = REG[(REG.site == s) & (REG.regime_var == var)].set_index('regime').reindex(labels)
            return t[q].to_numpy(), t[q + '_lo'].to_numpy(), t[q + '_hi'].to_numpy()
        return get

    def pool(q):
        return lambda s: POOL[POOL.site == s][q].iloc[0]

    swc_xt = ['dry', 'mid', 'wet']
    # (a) increment coefficient b by SWC tercile
    dots(ax['a'], reg('swc', 'b', SWC_LAB), SWC_LAB, swc_xt, pool('b'))
    ax['a'].set_ylabel('increment $b$ (d$^{-1}$)')
    ax['a'].set_title('increment regression, daily')
    # (b) daily same-day k
    dots(ax['b'], reg('swc', 'k', SWC_LAB), SWC_LAB, swc_xt, pool('k'))
    ax['b'].set_ylabel('same-day $k$ (–)')
    ax['b'].set_title('same-day regression, daily')
    # (c) hourly within-day k_h (TA control)
    hk = HRS[HRS.spec == 'TA']

    def get_h(s):
        t = hk[hk.site == s].set_index('regime').reindex(SWC_LAB)
        return t.k_h.to_numpy(), t.k_h_lo.to_numpy(), t.k_h_hi.to_numpy()
    dots(ax['c'], get_h, SWC_LAB, swc_xt, lambda s: hk[(hk.site == s) & (hk.regime == 'pooled')].k_h.iloc[0])
    ax['c'].set_ylabel('within-day $k_h$ (–)')
    ax['c'].set_title('within-day, hourly')
    top = max(ax['b'].get_ylim()[1], ax['c'].get_ylim()[1])
    for k_ in 'bc':
        ax[k_].set_ylim(0, top)
    # (d) tau_LE by SWC tercile
    dots(ax['d'], reg('swc', 'tau', SWC_LAB), SWC_LAB, swc_xt, pool('tau'))
    ax['d'].set_ylabel(r'$\tau_{LE} = -1/a$ (d)')
    ax['d'].set_title('LE relaxation time')
    for k_ in 'abcd':
        ax[k_].set_xlabel('SWC tercile at $t$')
    # (e) b by GPP tercile, within-regime SD of SW_IN (mean over sites) in the tick labels
    sd = REG[REG.regime_var == 'gpp'].groupby('regime').sd_X.mean()
    dots(ax['e'], reg('gpp', 'b', GPP_LAB), GPP_LAB, [f'{r}\n$\\sigma$={sd[r]:.0f}' for r in GPP_LAB], pool('b'))
    ax['e'].set_ylabel('increment $b$ (d$^{-1}$)')
    ax['e'].set_xlabel('GPP$_t$ / max GPP tercile')
    ax['e'].set_title('increment by phenology')
    # (f) law / occupancy split of T_dry - T_wet
    xs, w = np.arange(3), 0.34
    a = ax['f']
    for i, s in enumerate(SITES):
        b = BOOT[BOOT.site == s].set_index('stat')
        for j, (st, col) in enumerate((('law', fs.COL['law']), ('occ', fs.COL['occ']))):
            v, l, h = b.loc[st, ['value', 'lo', 'hi']]
            a.bar(xs[i] + (j - 0.5) * w, v, w * 0.9, color=col, alpha=0.85, lw=0, zorder=2)
            a.errorbar(xs[i] + (j - 0.5) * w, v, yerr=[[v - l], [h - v]], fmt='none', ecolor=fs.GREY,
                       elinewidth=0.8, capsize=1.8, capthick=0.8, zorder=3)
        a.plot(xs[i], b.loc['dT_dry_wet', 'value'], marker='_', ms=12, mew=1.3, color='#0b0b0b', ls='none', zorder=4)
    a.axhline(0, color=fs.GREY, lw=0.6, zorder=1)
    a.set_xticks(xs)
    a.set_xticklabels([s.replace('US-', '') for s in SITES])
    for tl, s in zip(a.get_xticklabels(), SITES):
        tl.set_color(fs.COL[SITE_KEY[s]])
    a.set_xlim(-0.6, 2.6)
    a.set_ylabel(r'$T_{dry}-T_{wet}$ (d$^{-1}$)')
    a.set_xlabel('site')
    a.grid(axis='x', visible=False)
    a.set_title('split of the flow difference')
    for k_ in 'abcdef':
        ax[k_].title.set_fontsize(7.5)
        ax[k_].title.set_color(fs.GREY)
        fs.panel_label(ax[k_], k_, x=-0.34, y=1.03)
    H = [handles[s] for s in SITES] + [Line2D([], [], color=fs.GREY, lw=0.8, ls=(0, (3, 2))),
                                       Patch(color=fs.COL['law'], alpha=0.85), Patch(color=fs.COL['occ'], alpha=0.85),
                                       Line2D([], [], color='#0b0b0b', marker='_', ms=10, mew=1.3, ls='none')]
    L = SITES + ['pooled (per site)', r'coefficient term $\bar c\,\Delta b$', r'covariance-factor term $\bar b\,\Delta c$',
                 r'$T_{dry}-T_{wet}$ (f)']
    order = [0, 4, 1, 5, 2, 6, 3]            # legend fills by column: row 1 sites + pooled, row 2 split parts
    fs.fig_legend(fig, [H[i] for i in order], [L[i] for i in order], ncol=4, y=0.035, fontsize=6.8)
    fs.save(fig, 'fig3_mead')


def figure_a1(TAB2):
    """Supporting Information: SWC median split x GPP tercile heatmap of b; no numbers; |t| < 2 hatched."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, Patch
    fs.setup()
    plt.rcParams['hatch.linewidth'] = 0.6
    fig, axs = plt.subplots(1, 3, figsize=(fs.W2, 2.25),
                            gridspec_kw=dict(wspace=0.08, left=0.075, right=0.88, top=0.87, bottom=0.27))
    vals = TAB2.b.to_numpy()
    pad = 0.05 * (np.nanmax(vals) - np.nanmin(vals))
    norm = plt.Normalize(np.nanmin(vals) - pad, np.nanmax(vals) + pad)
    for i, s in enumerate(SITES):
        a = axs[i]
        M = np.full((2, 3), np.nan)
        T = np.full((2, 3), np.nan)
        for _, r in TAB2[TAB2.site == s].iterrows():
            ii, jj = ['wet', 'dry'].index(r.swc), GPP_LAB.index(r.gpp)
            M[ii, jj], T[ii, jj] = r.b, r.t_b
        im = a.imshow(M, cmap=fs.SEQ, norm=norm, aspect='auto')
        for ii in range(2):
            for jj in range(3):
                if np.isfinite(T[ii, jj]) and abs(T[ii, jj]) < 2:
                    a.add_patch(Rectangle((jj - 0.5, ii - 0.5), 1, 1, fill=False, hatch='////',
                                          edgecolor='#7d7c76', lw=0))
        a.set_xticks(range(3))
        a.set_xticklabels(['low', 'mid', 'high'])
        a.set_yticks([0, 1])
        a.set_yticklabels(['wet', 'dry'] if i == 0 else [])
        a.grid(False)
        for sp in a.spines.values():
            sp.set_visible(False)
        a.tick_params(length=0)
        a.set_title(s, color=fs.COL[SITE_KEY[s]], fontsize=8, pad=3)
        a.set_xlabel('GPP$_t$ / max GPP tercile', labelpad=2)
        if i == 0:
            a.set_ylabel('SWC half at $t$')
    cax = fig.add_axes([0.9, 0.27, 0.015, 0.6])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label('increment $b$ (d$^{-1}$)', fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    cb.outline.set_linewidth(0.5)
    cb.ax.grid(False)
    fs.fig_legend(fig, [Patch(facecolor='white', edgecolor='#7d7c76', hatch='////', lw=0.5)],
                  ['|t| < 2 (cluster-robust SE by year)'], ncol=1, y=0.06)
    fs.save(fig, 'figA1_mead_2d')


# ----------------------------------------------------------------------------- summary
def _f(v, f='{:+.3f}'):
    return f.format(v)


def _ci(v, lo, hi, f='{:+.3f}'):
    return f'{f.format(v)} [{f.format(lo)}, {f.format(hi)}]'


def _rng(vals, f='{:.2f}'):
    vals = np.asarray(vals, float)
    return f'{f.format(np.nanmin(vals))} to {f.format(np.nanmax(vals))}'


def summary(REG, POOL, TAB2, BOOT, NULL, CROP, CROPFIT, HRS, HRB, QC):
    L = []
    P = L.append
    bt = {s: BOOT[BOOT.site == s].set_index('stat') for s in SITES}
    swc = {s: REG[(REG.site == s) & (REG.regime_var == 'swc')].set_index('regime') for s in SITES}
    gpp = REG[REG.regime_var == 'gpp']
    hk = HRS[HRS.spec == 'TA']
    hb = {(r.site, r.spec): r for _, r in HRB.iterrows()}

    def bstat(s, st, f='{:.2f}'):
        return _ci(bt[s].loc[st, 'value'], bt[s].loc[st, 'lo'], bt[s].loc[st, 'hi'], f)

    P('# Mead (US-Ne1/2/3) regime-resolved linear LKIF: SW_IN -> LE, JJA 2001-2024')
    P('')
    P('Increment regression dLE_t = a LE_t + b SW_IN_t + g1 TA_t + g2 SWC_t + e (physical units, daily), '
      'T = b c with c = Cov(SW_IN, LE)/Var(LE) inside the regime. SEs cluster-robust by year; CIs from a '
      f'year-block bootstrap (B = {B_BOOT}, seed {SEED}, percentile 95%). Regime labels evaluated at t on SWC '
      '(SWC_F_MDS_1, site-specific JJA terciles), phenology GPP_t/max GPP of the site-year (terciles), or month. '
      'Source: `python3 code/mead_regime.py`; every number below is generated from out/mead_*.csv.')
    P('')

    # ------------------------------------------------------------ headline
    P('## Headline findings and failures')
    P('')
    neg_swc = int((REG[REG.regime_var.isin(['swc', 'dos'])].b < 0).sum())
    tot_swc = int(REG.regime_var.isin(['swc', 'dos']).sum())
    g_hi = gpp[gpp.regime == 'high']
    P(f'1. **Sign.** Pooled b is negative at all three sites ('
      + ', '.join(f'{r.site} {r.b:+.3f} +/- {r.se_b:.3f}' for _, r in POOL.iterrows()) + ' d-1) and in '
      f'{neg_swc} of {tot_swc} SWC-tercile and month regimes; the same-day coefficient k is positive ('
      + ', '.join(f'{r.k:+.3f}' for _, r in POOL.iterrows()) + '). The exception is the GPP-high tercile, where b = '
      + ', '.join(f'{r.b:+.3f} [{r.b_lo:+.3f}, {r.b_hi:+.3f}]' for _, r in g_hi.iterrows())
      + ' (CIs span zero). LE relaxes with tau = ' + ', '.join(f'{r.tau:.2f}' for _, r in POOL.iterrows())
      + ' d, SW_IN has lag-1 persistence phi = ' + ', '.join(f'{r.phi_X:.2f}' for _, r in POOL.iterrows())
      + '; conditional on LE_t a sunny day predicts lower LE tomorrow, so T = b c is negative wherever b is.')
    P('2. **SWC-regime reversal.** b_dry/b_wet = ' + ', '.join(f'{s} {bstat(s, "ratio_b_dry_wet")}' for s in SITES)
      + '; daily same-day k_dry/k_wet = ' + ', '.join(f'{s} {bstat(s, "ratio_k_dry_wet")}' for s in SITES)
      + '. |b| is smallest in the dry tercile while k is largest there.')
    P('3. **Hourly within-day robustness (measured LE and SW_IN only, day fixed effects).** k_h,dry/k_h,wet = '
      + ', '.join(f'{s} {_ci(hb[(s, "TA")].value, hb[(s, "TA")].lo, hb[(s, "TA")].hi, "{:.2f}")}' for s in SITES)
      + ' (TA control); with VPD added: '
      + ', '.join(f'{s} {_ci(hb[(s, "TA+VPD")].value, hb[(s, "TA+VPD")].lo, hb[(s, "TA+VPD")].hi, "{:.2f}")}'
                  for s in SITES) + '. k_h ordering: '
      + '; '.join(f'{s} {ordering(hk[hk.site == s].set_index("regime").k_h.reindex(SWC_LAB))}' for s in SITES)
      + ' (daily k ordering: ' + '; '.join(f'{s} {ordering(swc[s].k)}' for s in SITES) + '). '
      + f'The within-day dry/wet ratio is smaller than the daily one at '
      + f'{sum(hb[(s, "TA")].value < bt[s].loc["ratio_k_dry_wet", "value"] for s in SITES)}/3 sites, is >= 1 at '
      + f'{sum(hb[(s, "TA")].value >= 1 for s in SITES)}/3, and its CI excludes 1 at '
      + f'{sum(hb[(s, "TA")].lo > 1 for s in SITES)}/3 ('
      + ', '.join(s for s in SITES if hb[(s, "TA")].lo > 1) + '). Wet-tercile k_h exceeds daily k_wet by '
      + ', '.join(f'{hk[(hk.site == s) & (hk.regime == "wet")].k_h.iloc[0] - swc[s].k["wet"]:+.3f}' for s in SITES)
      + '. So the radiation sensitivity is at least as large in the dry tercile (b\'s dry-tercile attenuation is not '
        'a loss of sensitivity), but the size of the daily k contrast is not reproduced by within-day variation.')
    tau_line = '; '.join(f'{s} ' + ', '.join(f'{r} {_ci(swc[s].tau[r], swc[s].tau_lo[r], swc[s].tau_hi[r], "{:.2f}")}'
                                            for r in SWC_LAB) for s in SITES)
    P('4. **Mechanism: LE memory by SWC tercile.** tau_LE (d) = ' + tau_line + '. tau_dry/tau_wet = '
      + ', '.join(f'{s} {bstat(s, "ratio_tau_dry_wet")}' for s in SITES)
      + '. With b ~ k (phi - rho), rho = 1 - 1/tau, a shorter LE memory in the dry tercile shrinks |b| even though '
        'k is larger there; k_r (phi_r - rho_r) gives |b_dry| < |b_wet| at '
      + f'{sum(abs(swc[s].b_pred["dry"]) < abs(swc[s].b_pred["wet"]) for s in SITES)}/3 sites but the full '
        'three-tercile ordering at '
      + f'{sum(ordering(swc[s].b_pred, True) == ordering(swc[s].b, True) for s in SITES)}/3 (see identification table).')
    qsurv = []
    for flt in QC_FILTERS:
        q = QC[QC['filter'] == flt]
        ok_b = sum(ordering(q[q.site == s].set_index('regime').b, True) == ordering(swc[s].b, True) for s in SITES)
        ok_k = sum(ordering(q[q.site == s].set_index('regime').k) == ordering(swc[s].k) for s in SITES)
        qsurv.append(f'"{flt}" (keeps {_rng(q.drop_duplicates("site").frac_rows_kept, "{:.2f}")} of rows): '
                     f'|b| ordering unchanged at {ok_b}/3 sites, k ordering unchanged at {ok_k}/3 sites')
    P('5. **Daily QC restriction.** ' + '; '.join(qsurv) + '. NB the FLUXNET daily LE_F_MDS_QC is the fraction of '
      'hours with QC 0 OR 1 (measured + good-quality MDS gap-fill), so the literal filter is nearly a no-op; the '
      'strict filter uses the hourly fraction of MEASURED hours (QC == 0).')
    P('6. **Law/occupancy split of T_dry - T_wet:** law part '
      + ', '.join(f'{s} {bstat(s, "law", "{:+.3f}")}' for s in SITES) + '; occupancy part '
      + ', '.join(f'{s} {bstat(s, "occ", "{:+.3f}")}' for s in SITES) + '; total '
      + ', '.join(f'{s} {bstat(s, "dT_dry_wet", "{:+.3f}")}' for s in SITES) + '.')
    cf = CROPFIT.drop_duplicates(['site', 'crop']).set_index(['site', 'crop']).ratio_b_dry_wet
    P('7. **Crop split** (b_dry/b_wet within crop): ' + ', '.join(f'{s} {c} {v:.2f}' for (s, c), v in cf.items()) + '.')
    tn = NULL.t.abs()
    P(f'8. **SWC -> TA null:** max |t| pooled = {NULL[NULL.regime == "pooled"].t.abs().max():.2f}, '
      f'max |t| over SWC terciles = {NULL[NULL.regime != "pooled"].t.abs().max():.2f} (all sites).')
    hi_col = TAB2[TAB2.gpp == 'high']
    P(f'9. **Phenology regimes are a forcing-variance selection:** within-regime SD of SW_IN is '
      f'{_rng(gpp[gpp.regime == "low"].sd_X, "{:.0f}")} W m-2 in the GPP-low tercile vs '
      f'{_rng(gpp[gpp.regime == "high"].sd_X, "{:.0f}")} in the GPP-high tercile. In the 2-D table the GPP-high '
      f'column has b >= 0 in {int((hi_col.b >= 0).sum())} of {len(hi_col)} cells and |t| < 2 in '
      f'{int((hi_col.t_b.abs() < 2).sum())} of {len(hi_col)}.')
    P('')

    # ------------------------------------------------------------ caption
    P('## Figure 3 caption (draft; the ratios formerly printed on panel f)')
    P('')
    sdm = gpp.groupby('regime').sd_X.mean()
    P('**Figure 3.** Regime-resolved SW_IN -> LE response at the Mead towers (JJA 2001-2024; US-Ne1 irrigated '
      'maize, US-Ne2 irrigated maize-soy, US-Ne3 rainfed maize-soy). (a) Increment coefficient b of the daily '
      'regression dLE_t on [LE_t, SW_IN_t, TA_t, SWC_t] by SWC tercile at t. (b) Same-day sensitivity k of '
      'LE_t on [SW_IN_t, TA_t, SWC_t] (W m-2 per W m-2, dimensionless). (c) Within-day sensitivity k_h from hourly measured LE and SW_IN '
      '(QC = 0, 08-17 LST) with day fixed effects, hour-of-day dummies and TA. (d) LE relaxation time '
      'tau_LE = -1/a. (e) b by phenology tercile (GPP_t / max GPP of the site-year); sigma in the tick labels is '
      'the within-regime SD of SW_IN averaged over the three sites (' +
      ', '.join(f'{r} {sdm[r]:.0f}' for r in GPP_LAB) + ' W m-2). (f) Exact two-factor split of T_dry - T_wet into '
      'a law part and an occupancy part. Dots/bars: point estimates; whiskers: 95% year-block bootstrap CIs '
      f'(B = {B_BOOT}); dashed lines: pooled value per site. Ratios dry/wet: b '
      + ', '.join(f'{bt[s].loc["ratio_b_dry_wet", "value"]:.2f}' for s in SITES) + '; k '
      + ', '.join(f'{bt[s].loc["ratio_k_dry_wet", "value"]:.2f}' for s in SITES) + '; k_h '
      + ', '.join(f'{hb[(s, "TA")].value:.2f}' for s in SITES) + '; tau '
      + ', '.join(f'{bt[s].loc["ratio_tau_dry_wet", "value"]:.2f}' for s in SITES) + ' (Ne1, Ne2, Ne3).')
    P('')

    # ------------------------------------------------------------ pooled
    P('## Pooled fits (per site, all JJA days)')
    P('')
    P('| site | description | n | years | b (d-1) | se_b | a (d-1) | tau (d) | n_relax | c | T (d-1) | rho1(resid) | k inst. | se_k | phi(SW_IN) |')
    P('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    for _, r in POOL.iterrows():
        P(f'| {r.site} | {SITE_DESC[r.site]} | {r.n} | {r.n_years} | {r.b:+.4f} | {r.se_b:.4f} | {r.a:+.3f} | '
          f'{r.tau:.2f} | {r.n_relax:.0f} | {r.c:+.3f} | {r["T"]:+.4f} | {r.rho1:+.3f} | {r.k:+.3f} | {r.se_k:.3f} | '
          f'{r.phi_X:.2f} |')
    P('')

    # ------------------------------------------------------------ regime tables
    P('## Regime fits: b_r, se, c_r, T_r, n, n_relax (and a_r, k_r, within-regime SDs)')
    P('')
    for var, title in (('swc', 'SWC tercile (SWC_F_MDS_1)'), ('gpp', 'phenology GPP_t / max GPP (tercile)'),
                       ('dos', 'day of season (month)'), ('swc23', 'sensitivity: SWC layers 2-3 mean (tercile)')):
        P(f'### {title}')
        P('')
        P('| site | regime | n | pi | b (d-1) | se_b | 95% CI (boot) | c | T (d-1) | a (d-1) | tau (d) | n_relax | k inst. | se_k | phi(SW_IN) | k(phi-1-a) | sd SW_IN | sd LE | rho1 |')
        P('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
        for _, r in REG[REG.regime_var == var].iterrows():
            ci = f'[{r.b_lo:+.4f}, {r.b_hi:+.4f}]' if np.isfinite(r.b_lo) else 'n/a'
            P(f'| {r.site} | {r.regime} | {r.n} | {r.pi:.2f} | {r.b:+.4f} | {r.se_b:.4f} | {ci} | {r.c:+.3f} | '
              f'{r["T"]:+.4f} | {r.a:+.3f} | {r.tau:.2f} | {r.n_relax:.0f} | {r.k:+.3f} | {r.se_k:.3f} | '
              f'{r.phi_X:.2f} | {r.b_pred:+.3f} | {r.sd_X:.1f} | {r.sd_Y:.1f} | {r.rho1:+.3f} |')
        P('')

    # ------------------------------------------------------------ tau
    P('## tau_LE = -1/a by SWC tercile (year-block bootstrap 95% CI)')
    P('')
    P('| site | tau dry (d) | tau mid (d) | tau wet (d) | tau pooled (d) | tau_dry/tau_wet |')
    P('|---|---|---|---|---|---|')
    for s in SITES:
        t = swc[s]
        P(f'| {s} | ' + ' | '.join(_ci(t.tau[r], t.tau_lo[r], t.tau_hi[r], '{:.2f}') for r in SWC_LAB)
          + f' | {POOL[POOL.site == s].tau.iloc[0]:.2f} | {bstat(s, "ratio_tau_dry_wet")} |')
    P('')

    # ------------------------------------------------------------ hourly
    P('## Hourly within-day sensitivity k_h by SWC tercile (robustness)')
    P('')
    P('LE_h = day FE + hour-of-day dummies (ref. 08) + k_h SW_IN_h + beta TA_h (+ VPD_h); daytime hours 08-17 LST '
      'with SW_IN_POT > 0; only LE_F_MDS_QC == 0 and SW_IN_F_QC == 0; days with < 2 retained hours dropped; '
      'regime = the day\'s SWC tercile with the daily thresholds. SE cluster-robust by year; CI year-block '
      f'bootstrap (B = {B_BOOT}, seed {SEED}; same year resamples as the daily bootstrap). '
      'frac QC = retained / daytime hours before the >= 2-hours-per-day rule.')
    P('')
    P('| site | spec | regime | k_h | se (cluster) | 95% CI (boot) | n hours | n days | frac QC retained |')
    P('|---|---|---|---|---|---|---|---|---|')
    for _, r in HRS.iterrows():
        P(f'| {r.site} | {r.spec} | {r.regime} | {r.k_h:+.3f} | {r.se_k_h:.3f} | [{r.k_h_lo:+.3f}, {r.k_h_hi:+.3f}] | '
          f'{r.n_hours} | {r.n_days} | {r.frac_qc_retained:.3f} |')
    P('')
    P('| site | spec | k_h,dry / k_h,wet [95% CI] | daily k_dry / k_wet [95% CI] |')
    P('|---|---|---|---|')
    for _, r in HRB.iterrows():
        P(f'| {r.site} | {r.spec} | {_ci(r.value, r.lo, r.hi, "{:.2f}")} | {bstat(r.site, "ratio_k_dry_wet")} |')
    P('')

    # ------------------------------------------------------------ QC daily
    P('## Daily b and k by SWC tercile on quality-filtered days (robustness)')
    P('')
    P('Filter applied to both t and t+1 (the increment uses LE_{t+1}); tercile thresholds unchanged. '
      '"daily LE_F_MDS_QC >= 0.8" is the literal FLUXNET daily flag, which counts measured AND good-quality '
      'gap-filled hours (it equals the hourly fraction of QC in {0, 1} exactly); "measured fraction >= 0.8" uses '
      'the fraction of the 24 hours with LE_F_MDS_QC == 0 from the hourly file. "frac days pass" is over all JJA '
      'days (days with missing LE fail); "frac rows kept" is over the complete-case regression rows (t and t+1 pass).')
    P('')
    P('| site | filter | frac days pass | frac rows kept | regime | n | b | se_b | k | se_k | tau (d) |')
    P('|---|---|---|---|---|---|---|---|---|---|---|')
    for _, r in QC.iterrows():
        P(f'| {r.site} | {r["filter"]} | {r.frac_days_pass:.3f} | {r.frac_rows_kept:.3f} | {r.regime} | {r.n} | '
          f'{r.b:+.4f} | {r.se_b:.4f} | {r.k:+.3f} | {r.se_k:.3f} | {r.tau:.2f} |')
    P('')
    P('| site | filter | b_dry/b_wet | k_dry/k_wet | abs(b) ordering | k ordering | same as full sample? |')
    P('|---|---|---|---|---|---|---|')
    for (s, flt), q in QC.groupby(['site', 'filter'], sort=False):
        q = q.set_index('regime')
        ob, ok_ = ordering(q.b, True), ordering(q.k)
        same = ('yes' if ob == ordering(swc[s].b, True) else 'NO') + ' / ' + ('yes' if ok_ == ordering(swc[s].k) else 'NO')
        P(f'| {s} | {flt} | {q.ratio_b_dry_wet.iloc[0]:.2f} | {q.ratio_k_dry_wet.iloc[0]:.2f} | {ob} | {ok_} | {same} |')
    P('')

    # ------------------------------------------------------------ 2-D
    P('### Supplementary table (Fig. S1): SWC median split x GPP tercile (b +/- cluster se; t; n)')
    P('')
    P('| site | SWC | GPP low | GPP mid | GPP high |')
    P('|---|---|---|---|---|')
    for s in SITES:
        for sw in ('dry', 'wet'):
            cells = []
            for gp in GPP_LAB:
                t = TAB2[(TAB2.site == s) & (TAB2.swc == sw) & (TAB2.gpp == gp)]
                cells.append(f'{t.b.iloc[0]:+.4f} +/- {t.se_b.iloc[0]:.4f} (t={t.t_b.iloc[0]:+.2f}; n={t.n.iloc[0]})'
                             if len(t) else 'n/a')
            P(f'| {s} | {sw} | ' + ' | '.join(cells) + ' |')
    P('')

    # ------------------------------------------------------------ split table
    P('## SWC-regime ratio b_dry/b_wet, law/occupancy split of T_dry - T_wet, instantaneous k ratio')
    P('')
    P('| site | b_dry/b_wet [95% CI] | T_dry - T_wet [CI] | law part [CI] | occupancy part [CI] | law share | occ share | k_dry | k_wet | k_dry/k_wet [CI] |')
    P('|---|---|---|---|---|---|---|---|---|---|')
    for s in SITES:
        b = bt[s]
        P(f'| {s} | {bstat(s, "ratio_b_dry_wet")} | {bstat(s, "dT_dry_wet", "{:+.4f}")} | {bstat(s, "law", "{:+.4f}")} | '
          f'{bstat(s, "occ", "{:+.4f}")} | {b.loc["law_share", "value"]:.2f} | {b.loc["occ_share", "value"]:.2f} | '
          f'{b.loc["k_dry", "value"]:+.3f} | {b.loc["k_wet", "value"]:+.3f} | {bstat(s, "ratio_k_dry_wet")} |')
    P('')

    # ------------------------------------------------------------ identification
    P('### Identification check (instantaneous k_r vs increment b_r)')
    P('')
    P('With LE_t = M_t + k SW_IN_t, M_{t+1} = rho M_t + noise (slow state) and SW_IN_{t+1} = phi SW_IN_t + noise, '
      'the increment regression gives a = rho - 1 and b = k (phi - rho): b is the instantaneous sensitivity times '
      'the persistence contrast between forcing and state, so its regime pattern mixes k_r with a_r and phi_r.')
    P('')
    P('| site | regime | b_r | abs(b_r) | k_r | phi_r(SW_IN) | rho_r = 1 + a_r | k_r (phi_r - rho_r) | sd SW_IN | sd LE |')
    P('|---|---|---|---|---|---|---|---|---|---|')
    for s in SITES:
        t = swc[s]
        for r in SWC_LAB:
            P(f'| {s} | {r} | {t.b[r]:+.4f} | {abs(t.b[r]):.4f} | {t.k[r]:+.3f} | {t.phi_X[r]:.2f} | '
              f'{1 + t.a[r]:.2f} | {t.b_pred[r]:+.3f} | {t.sd_X[r]:.1f} | {t.sd_Y[r]:.1f} |')
    P('')
    for s in SITES:
        t = swc[s]
        ob, ok_ = ordering(t.b, True), ordering(t.k)
        P(f'- {s}: |b| ranks {ob}; k ranks {ok_}; {"same" if ob == ok_ else "DIFFERENT"} ordering. '
          f'|b_dry|/|b_wet| = {abs(t.b["dry"] / t.b["wet"]):.2f} vs k_dry/k_wet = {t.k["dry"] / t.k["wet"]:.2f}.')
    P('')
    P('### Same-day sensitivity k_r by SWC tercile (year-block bootstrap 95% CI) and b_fit vs k(phi - rho)')
    P('')
    P('| site | regime | k_r | se_k (cluster) | 95% CI (boot) | b_fit | k_r (phi_r - rho_r) |')
    P('|---|---|---|---|---|---|---|')
    sw_all = REG[REG.regime_var == 'swc']
    for _, r in sw_all.iterrows():
        P(f'| {r.site} | {r.regime} | {r.k:+.3f} | {r.se_k:.3f} | [{r.k_lo:+.3f}, {r.k_hi:+.3f}] | '
          f'{r.b:+.4f} | {r.b_pred:+.4f} |')
    P('')
    n_ord = sum(ordering(swc[s].b_pred, True) == ordering(swc[s].b, True) for s in SITES)
    P(f'k(phi - rho) ranges {_rng(sw_all.b_pred, "{:+.3f}")} vs b_fit {_rng(sw_all.b, "{:+.3f}")}; it reproduces '
      f'the abs(b) ordering across SWC terciles at {n_ord} of 3 sites.')
    P('')

    # ------------------------------------------------------------ null
    P('## SWC -> TA null (target TA, source SWC, control SW_IN)')
    P('')
    P('| site | pooled b (se, t) | dry b (se, t) | mid b (se, t) | wet b (se, t) |')
    P('|---|---|---|---|---|')
    for s in SITES:
        t = NULL[NULL.site == s].set_index('regime')
        P(f'| {s} | ' + ' | '.join(f'{t.b[r]:+.4f} ({t.se_b[r]:.4f}, t={t.t[r]:+.2f})'
                                   for r in ('pooled', 'dry', 'mid', 'wet')) + ' |')
    P('')
    P('Units: b in K d-1 per % (vol.) SWC; T in d-1.')
    P('')

    # ------------------------------------------------------------ crop
    P('## Crop split (Ne2/Ne3 rotation; two-cluster split on site-year peak daily GPP)')
    P('')
    for s in ('US-Ne2', 'US-Ne3'):
        c = CROP[CROP.site == s]
        mz = c[c.crop == 'maize'].year.tolist()
        sy = c[c.crop == 'soy'].year.tolist()
        un = c[c.crop == 'unassigned'].year.tolist()
        P(f'- {s}: threshold peak GPP = {c.threshold.iloc[0]:.1f} umol m-2 s-1; maize ({len(mz)}): {mz}; '
          f'soy ({len(sy)}): {sy}; unassigned (no GPP) ({len(un)}): {un}')
    P('')
    P('| site | crop | years | regime | n | b (d-1) | se_b | c | T | k inst. | b_dry/b_wet |')
    P('|---|---|---|---|---|---|---|---|---|---|---|')
    for _, r in CROPFIT.iterrows():
        P(f'| {r.site} | {r.crop} | {r.n_years} | {r.regime} | {r.n} | {r.b:+.4f} | {r.se_b:.4f} | {r.c:+.3f} | '
          f'{r["T"]:+.4f} | {r.k:+.3f} | {r.ratio_b_dry_wet:.2f} |')
    P('')

    # ------------------------------------------------------------ mixture
    P('## Mixture vs pooled T (SWC terciles): sum_r pi_r T_r vs T_pooled')
    P('')
    for s in SITES:
        P(f'- {s}: mixture {swc[s].T_mix.iloc[0]:+.4f} d-1 vs pooled {POOL[POOL.site == s]["T"].iloc[0]:+.4f} d-1; '
          f'between-regime share of Cov(SW_IN, LE) = {POOL[POOL.site == s].cov_between_share_swc.iloc[0]:.3f}')
    P('')

    # ------------------------------------------------------------ notes
    P('## Notes')
    P('')
    P('- Residual lag-1 autocorrelation (pooled): ' + '; '.join(f'{r.site} {r.rho1:+.3f}' for _, r in POOL.iterrows())
      + '. Regime-level rho1 uses consecutive rows of the same year, which are not always consecutive days.')
    P('- The bootstrap resamples years with replacement (24 blocks); regime tercile thresholds are held fixed at '
      'their full-sample values.')
    P('- Law/occupancy SHARES are uninformative where T_dry - T_wet is near zero; read the parts and their CIs.')
    P('- Fig. 3 carries no numbers; ratios are in the caption above. Fig. S1 (figures/figA1_mead_2d) is a heatmap '
      'of b with |t| < 2 cells hatched; its numbers are the supplementary table above and out/mead_2d.csv.')
    P(f'- Correction to the previous version of this summary: the GPP-high column of the 2-D table has b >= 0 in '
      f'{int((hi_col.b >= 0).sum())} of {len(hi_col)} cells (previously misstated as 4 of 6), and b is not '
      'negative in every regime (the GPP-high tercile point estimates are positive, CIs spanning zero).')
    P('- Hourly extract check: daily means of the hourly LE, SW_IN, TA and SWC_F_MDS_1 reproduce the daily file.')
    qs = QC[QC['filter'] == QC_FILTERS[1]]
    P('- Measurement gaps are regime-dependent: the fraction of daytime hours with measured LE and SW_IN is '
      + ', '.join(f'{s} dry {hk[(hk.site == s) & (hk.regime == "dry")].frac_qc_retained.iloc[0]:.2f} / wet '
                  f'{hk[(hk.site == s) & (hk.regime == "wet")].frac_qc_retained.iloc[0]:.2f}' for s in SITES)
      + '; under the strict daily filter n(dry) / n(wet) = '
      + ', '.join(f'{s} {qs[(qs.site == s) & (qs.regime == "dry")].n.iloc[0]} / '
                  f'{qs[(qs.site == s) & (qs.regime == "wet")].n.iloc[0]}' for s in SITES)
      + '. Gap-filled LE (MDS look-up on SW_IN, TA, VPD) is therefore over-represented in the wet tercile of the '
        'full-sample daily fits.')
    txt = '\n'.join(L) + '\n'
    with open(os.path.join(OUT, 'mead_summary.md'), 'w') as fh:
        fh.write(txt)
    print(txt)


if __name__ == '__main__':
    main()
