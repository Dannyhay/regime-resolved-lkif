#!/usr/bin/env python3
"""
china_regime.py -- Southeast China application (main-text figure fig_china) and the Amazon comparison
(supplementary figure figA2_amazon) of regime-resolved linear Liang-Kleeman information flow (LKIF).

Data (Siddique, Hagan, Wang, Docquier & Vannitsem, Earth Syst. Dynam. 2026, doi:10.5194/esd-17-1551-2026):
    data/china/01-China_GPP.mat  GPP, SM, SSR, T, VPD  444 x 169  (Jan 1982 - Dec 2018; climate = anomalies)
    data/china/02-China_LAI.mat  LAI, SM, SSR, T, VPD  456 x 169  (Jan 1981 - Dec 2018)
    data/china/03..08-*_amazon   VPD, T, SSR, SM, LAI, GPP  444 x 525 (raw values; 4 all-NaN LAI columns)
Primary window Jan 2004 - Dec 2018 (rows 264:444 of the 444-row files, 276:456 of the China LAI file).
Every variable is converted to monthly anomalies by subtracting its 2004-2018 calendar-month mean per
cell, then divided by ONE constant per variable: the standard deviation of its regional-mean anomaly
(same constant in both spatial designs, so b is in the same units in both; T is scale-invariant).

Framework (fixed by the paper):
    increment regression  Y_{t+1}-Y_t = alpha + a Y_t + b X_t + g'Z_t + e   (original adjacent months)
    T = b c,  c = Cov(X,Y)/Var(Y) on the same rows;  tau = -1/a, h = 1/tau, n_relax = n h, rho = 1 + a
    regimes: source-state terciles at t (thresholds fixed over 2004-2018; per cell in design C)
    designs: (R) regional-mean series; (C) all cells stacked, cluster-robust by YEAR, year-block bootstrap
    identities: Shapley law/occupancy split, within/between covariance split, mixture vs pooled, H_law Wald
    persistence contrast: b = k (phi - rho), k from the same-month regression
MtvLK: faithful Python port of Zhou et al. (2024) multiLK_code.m (MAlen = 10, NN = 80, 'UWMA', np = 1),
verified against the MATLAB reference run in GNU Octave when available; fixed-law (linear and two-hinge)
nulls along the observed forcing paths; rolling-OLS comparison.

Run from the repository root:  python3 code/china_regime.py      (QUICK=1 for a fast test)
Outputs: out/china_*.csv, out/amazon_*.csv, out/china_summary.md,
         figures/fig_china.{pdf,png}, figures/figA2_amazon.{pdf,png}
"""
from __future__ import annotations
import os, sys, time, json, shutil, subprocess, tempfile
import numpy as np
import pandas as pd
import scipy.io as sio
from scipy import stats as sps
from scipy.linalg import solve_discrete_lyapunov, block_diag
from numpy.lib.stride_tricks import sliding_window_view
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import rlkif as rk
import figstyle as fs

DATA = os.path.join(ROOT, 'data', 'china')
OUT = os.path.join(ROOT, 'out')
FIG = os.path.join(ROOT, 'figures')
MREF = os.path.join(ROOT, 'third_party', 'mtvlk_matlab')
os.makedirs(OUT, exist_ok=True); os.makedirs(FIG, exist_ok=True)

QUICK = bool(os.environ.get('QUICK'))
SEED = 0
B_BOOT = 600                     # year-block bootstrap
N_NULL = 300                     # China fixed-law null realisations (each law)
N_NULL_AMZ = 200                 # Amazon
N_TOY = 200                      # toy-model realisations (the MATLAB script used 1000)
N_SYN = 400                      # stationary bivariate verification realisations
if QUICK:
    B_BOOT, N_NULL, N_NULL_AMZ, N_TOY, N_SYN = 40, 12, 8, 10, 40
MALEN, NN = 10, 80               # released MtvLK settings (multiLK_huananrealtest.m)
MBB_L = 12                       # moving-block length (months)
# fixed-law nulls: (name, two-hinge SM, same-month forcing response)
NULLS = [('linear', False, False), ('hinge', True, False), ('linear_sm', False, True), ('hinge_sm', True, True)]
FIG_NULLS = ('linear_sm', 'hinge_sm')   # nulls drawn in the figures (they reproduce c; see summary)
Y0, NY, NM = 2004, 15, 180       # primary window
ROW0 = 264                       # Jan 2004 in the 444-row files (Jan 1982 start)
EARLY_YEARS = 7                  # 2004-2010 vs 2011-2018
T0 = time.time()
NOTES = []                       # surprises / failures for the summary
DATES = pd.date_range(f'{Y0}-01-01', periods=NM, freq='MS')
REG3 = ['low', 'mid', 'high']
SRC = ['SM', 'VPD', 'T', 'SSR']


def log(*a):
    print(f'[{time.time() - T0:7.1f}s]', *a, flush=True)


# =============================================================================== data
def calendar_anom(x):
    """Subtract the calendar-month mean over the rows given (x: months x cells, Jan first)."""
    out = np.array(x, dtype=float, copy=True)
    for m in range(12):
        out[m::12] -= out[m::12].mean(axis=0)
    return out


def prepare(raw, region):
    """raw: dict var -> (NM, ncell) primary-window raw arrays (complete cells only).
    Returns anomalies (physical), scale constants, scaled cell arrays and scaled regional series."""
    anom = {v: calendar_anom(x) for v, x in raw.items()}
    scale = {v: float(np.std(anom[v].mean(axis=1), ddof=1)) for v in anom}
    cell = {v: anom[v] / scale[v] for v in anom}
    reg = {v: cell[v].mean(axis=1)[:, None] for v in cell}     # regional mean of scaled anomalies (SD = 1)
    return dict(region=region, anom=anom, scale=scale, cell=cell, reg=reg, ncell=raw['SM'].shape[1])


def load_china():
    g = sio.loadmat(os.path.join(DATA, '01-China_GPP.mat'))
    l = sio.loadmat(os.path.join(DATA, '02-China_LAI.mat'))
    audit = []
    for v in ['SM', 'SSR', 'T', 'VPD']:
        A, L = g[v + '_China'], l[v + '_China']
        exact = bool(np.array_equal(A, L[12:456]))
        maxabs = float(np.max(np.abs(A - L[12:456])))
        off0 = float(np.max(np.abs(A - L[0:444])))
        calmean456 = float(np.max(np.abs([L[m::12].mean() for m in range(12)])))
        audit.append(dict(region='China', check=f'{v}: GPP-file rows 0:444 == LAI-file rows 12:456', exact_equal=exact,
                          max_abs_diff=maxabs, max_abs_diff_offset0=off0,
                          max_abs_calendar_mean_LAI_file_1981_2018=calmean456))
    raw = dict(GPP=g['GPP_China'][ROW0:ROW0 + NM], LAI=l['LAI_China'][12 + ROW0:12 + ROW0 + NM],
               SM=g['SM_China'][ROW0:ROW0 + NM], VPD=g['VPD_China'][ROW0:ROW0 + NM],
               T=g['T_China'][ROW0:ROW0 + NM], SSR=g['SSR_China'][ROW0:ROW0 + NM])
    ok = np.all([np.isfinite(x).all(axis=0) for x in raw.values()], axis=0)
    raw = {v: x[:, ok] for v, x in raw.items()}
    full = dict(GPP=g['GPP_China'][:, ok], SM=g['SM_China'][:, ok], VPD=g['VPD_China'][:, ok],
                T=g['T_China'][:, ok], SSR=g['SSR_China'][:, ok])            # 1982-2018, for a sensitivity run
    audit.append(dict(region='China', check='cells complete in all six variables 2004-2018', exact_equal=True,
                      n_cells=int(ok.sum()), n_cells_supplied=int(len(ok)), rows_primary=NM,
                      rows_GPP_file=int(g['GPP_China'].shape[0]), rows_LAI_file=int(l['LAI_China'].shape[0])))
    # seasonal phase check (raw GPP/LAI minimum should be in Dec-Feb if row 264 is January)
    gm = raw['GPP'].mean(axis=1).reshape(NY, 12).mean(axis=0)
    lm = raw['LAI'].mean(axis=1).reshape(NY, 12).mean(axis=0)
    audit.append(dict(region='China', check='raw GPP / LAI climatological minimum month (1 = Jan) if row 264 = Jan 2004',
                      exact_equal=True, gpp_min_month=int(gm.argmin() + 1), gpp_max_month=int(gm.argmax() + 1),
                      lai_min_month=int(lm.argmin() + 1), lai_max_month=int(lm.argmax() + 1)))
    return raw, full, audit


def load_amazon():
    names = [('VPD', '03'), ('T', '04'), ('SSR', '05'), ('SM', '06'), ('LAI', '07'), ('GPP', '08')]
    arr = {v: sio.loadmat(os.path.join(DATA, f'{f}-{v}_amazon.mat'))[v + '_amazon'] for v, f in names}
    nan_lai = np.flatnonzero(np.isnan(arr['LAI']).all(axis=0))
    drop = np.array([357, 358, 378, 379])
    keep = np.setdiff1d(np.arange(arr['GPP'].shape[1]), drop)
    raw = {v: x[ROW0:ROW0 + NM, keep] for v, x in arr.items()}
    ok = np.all([np.isfinite(x).all(axis=0) for x in raw.values()], axis=0)
    raw = {v: x[:, ok] for v, x in raw.items()}
    full = {v: arr[v][:, keep][:, ok] for v in ['GPP', 'SM', 'VPD', 'T', 'SSR']}          # 1982-2018, for MtvLK
    assert all(np.isfinite(x).all() for x in full.values())
    sm = raw['SM'].mean(axis=1).reshape(NY, 12).mean(axis=0)
    audit = [dict(region='Amazon', check='all-NaN LAI columns (0-based) == [357, 358, 378, 379]',
                  exact_equal=bool(np.array_equal(nan_lai, drop)), n_cells=int(ok.sum()),
                  n_cells_supplied=int(arr['GPP'].shape[1]), rows_primary=NM, rows_GPP_file=int(arr['GPP'].shape[0])),
             dict(region='Amazon', check='climate fields supplied as raw values (not anomalies): calendar-mean SM range',
                  exact_equal=True, sm_clim_min=float(sm.min()), sm_clim_max=float(sm.max()),
                  sm_min_month=int(sm.argmin() + 1))]
    return raw, full, audit


# =============================================================================== design + sufficient statistics
# W columns: 0 one, 1 Y, 2 SM, 3 VPD, 4 T, 5 SSR, 6..9 next-month SM, VPD, T, SSR, 10 dY
XC = [0, 1, 2, 3, 4, 5]          # increment-regression design
KC = [0, 2, 3, 4, 5]             # same-month regression Y_t on [1, SM, VPD, T, SSR]
NX = [6, 7, 8, 9]
DY = 10
SIDX = {s: i for i, s in enumerate(SRC)}


def build_W(D, target):
    """D: dict var -> (NM, ncell) scaled anomalies.  Returns rows (cell-major) and their indices."""
    Y = D[target]
    ncell = Y.shape[1]
    cols = [np.ones_like(Y[:-1]), Y[:-1]] + [D[s][:-1] for s in SRC] + [D[s][1:] for s in SRC] + [Y[1:] - Y[:-1]]
    W = np.stack(cols, axis=-1)                                   # (NM-1, ncell, 11)
    W = W.transpose(1, 0, 2).reshape(-1, W.shape[-1])
    t = np.tile(np.arange(NM - 1), ncell)
    cell = np.repeat(np.arange(ncell), NM - 1)
    return W, t, cell


def tercile_labels(x, q=(1 / 3, 2 / 3)):
    """Per-column quantile labels of x (NM, ncell) with thresholds over all NM months."""
    edges = np.quantile(x, q, axis=0)                              # (len(q), ncell)
    lab = np.zeros(x.shape, dtype=int)
    for e in edges:
        lab += (x > e[None, :]).astype(int)
    return lab, edges


def suff(W, year, lab, R=3, G=NY):
    S = np.zeros((G, R, W.shape[1], W.shape[1]))
    for g in range(G):
        for r in range(R):
            m = (year == g) & (lab == r)
            if m.any():
                S[g, r] = W[m].T @ W[m]
    return S


def _sub(S, rows, cols):
    return S[..., rows, :][..., :, cols]


def stats(S):
    """All fit quantities from cross-product matrices S (..., 11, 11).  Vectorised over leading dims."""
    n = S[..., 0, 0]
    AtA = _sub(S, XC, XC); Aty = S[..., XC, DY]
    beta = np.linalg.solve(AtA, Aty[..., None])[..., 0]
    mu = S[..., 0, :] / n[..., None]
    C = S / n[..., None, None] - mu[..., :, None] * mu[..., None, :]
    a = beta[..., 1]; b = beta[..., 2:6]
    varY = C[..., 1, 1]
    c = C[..., 1, 2:6] / varY[..., None]
    varX = np.stack([C[..., j, j] for j in range(2, 6)], -1)
    varXn = np.stack([C[..., j, j] for j in range(6, 10)], -1)
    cXXn = np.stack([C[..., j, j + 4] for j in range(2, 6)], -1)
    kk = np.linalg.solve(_sub(S, KC, KC), S[..., KC, 1][..., None])[..., 0]
    k = kk[..., 1:5]
    Pa = np.linalg.solve(_sub(S, KC, KC), _sub(S, KC, NX))          # (..., 5, 4): column l = eq. for next X_l
    Phi = np.swapaxes(Pa[..., 1:5, :], -1, -2)                      # Phi[l, j]: X_l,t+1 on X_j,t
    rho = 1 + a
    phi_s = cXXn / varX
    rss = S[..., DY, DY] - 2 * (beta * Aty).sum(-1) + np.einsum('...i,...ij,...j->...', beta, AtA, beta)
    with np.errstate(divide='ignore', invalid='ignore'):
        tau = np.where(a < 0, -1.0 / a, np.inf)
        h = np.where(a < 0, -a, np.nan)
    return dict(n=n, beta=beta, a=a, b=b, c=c, T=b * c, rho=rho, tau=tau, h=h, n_relax=n * h,
                phi=cXXn / np.sqrt(varX * varXn), phi_slope=phi_s, k=k, Phi=Phi,
                pred=k * (phi_s - rho[..., None]), pred_corr=k * (cXXn / np.sqrt(varX * varXn) - rho[..., None]),
                pred_var=np.einsum('...lj,...l->...j', Phi, k) - rho[..., None] * k,
                sigma=np.sqrt(rss / (n - len(XC))), mu=mu, cov=C, sd_Y=np.sqrt(varY), sd_X=np.sqrt(varX))


def cluster_V(Sg, beta):
    """Cluster-robust (by the leading index of Sg: years) sandwich for the increment regression."""
    keep = Sg[:, 0, 0] > 0
    Sg = Sg[keep]; G = len(Sg)
    AtAi = np.linalg.inv(_sub(Sg.sum(0), XC, XC))
    u = Sg[:, XC, DY] - np.einsum('gij,j->gi', _sub(Sg, XC, XC), beta)
    return AtAi @ (u.T @ u) @ AtAi * G / max(G - 1, 1), G


def joint_V(Sgr, betas):
    """Joint cluster-robust covariance of separately fitted regime regressions (fully interacted model)."""
    G, R = Sgr.shape[:2]
    keep = Sgr[:, :, 0, 0].sum(1) > 0
    Sgr = Sgr[keep]; G = len(Sgr)
    u = np.concatenate([Sgr[:, r, XC, DY] - np.einsum('gij,j->gi', _sub(Sgr[:, r], XC, XC), betas[r])
                        for r in range(R)], axis=1)
    bread = block_diag(*[np.linalg.inv(_sub(Sgr[:, r].sum(0), XC, XC)) for r in range(R)])
    return bread @ (u.T @ u) @ bread * G / max(G - 1, 1), G


def wald_equal(bvec, V, G):
    """H: all entries of bvec equal.  Returns chi2 stat, df, p_chi2, p_F(df, G-1)."""
    R = len(bvec)
    D = np.zeros((R - 1, R))
    for i in range(R - 1):
        D[i, i], D[i, i + 1] = 1, -1
    d = D @ bvec
    W = float(d @ np.linalg.solve(D @ V @ D.T, d))
    df = R - 1
    return W, df, float(sps.chi2.sf(W, df)), float(sps.f.sf(W / df, df, G - 1))


def boot_counts(B, G, seed=SEED):
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, G, size=(B, G))
    return np.stack([np.bincount(d, minlength=G) for d in draws]).astype(float)


def pci(a, axis=0):
    return np.nanpercentile(a, 2.5, axis=axis), np.nanpercentile(a, 97.5, axis=axis)


def resid_lag1(W, beta, t, cell, mask):
    """Lag-1 autocorrelation of residuals over pairs (t, t+1) in the same cell, both in the fit sample."""
    e = np.full(len(W), np.nan)
    e[mask] = W[mask, DY] - W[mask][:, XC] @ beta
    key = cell * NM + t
    pos = pd.Series(np.arange(len(W)), index=key)
    nxt = pos.reindex(key + 1).to_numpy()
    ok = mask & np.isfinite(nxt)
    j = nxt[ok].astype(int)
    ok2 = np.isfinite(e[j])
    x0, x1 = e[ok][ok2], e[j][ok2]
    return float(np.corrcoef(x0, x1)[0, 1]) if len(x0) > 3 else np.nan


# =============================================================================== stationary analysis
def stationary(P, counts, tag):
    """Full stationary regime analysis of one region.  Returns dict of DataFrames."""
    region = P['region']
    rows_pool, rows_reg, rows_test, rows_wb, rows_pers, rows_per, rows_perpool, rows_occ = [], [], [], [], [], [], [], []
    B = counts.shape[0]
    rng_p = np.random.default_rng(SEED + 1)
    ce = np.stack([np.bincount(rng_p.integers(0, EARLY_YEARS, EARLY_YEARS), minlength=EARLY_YEARS) for _ in range(B)])
    cl = np.stack([np.bincount(rng_p.integers(0, NY - EARLY_YEARS, NY - EARLY_YEARS), minlength=NY - EARLY_YEARS) for _ in range(B)])
    counts_per = np.concatenate([ce, np.zeros_like(cl)], 1).astype(float), np.concatenate([np.zeros_like(ce), cl], 1).astype(float)
    out_S = {}
    for design in ['R', 'C']:
        D = P['reg'] if design == 'R' else P['cell']
        ncell = D['SM'].shape[1]
        labs = {s: tercile_labels(D[s]) for s in ['SM', 'VPD']}
        for target in ['GPP', 'LAI']:
            W, t, cell = build_W(D, target)
            year = t // 12
            for src in ['SM', 'VPD']:
                lab_full, edges = labs[src]
                lab = lab_full[t, cell]
                S = suff(W, year, lab)
                out_S[(design, target, src)] = (S, W, t, cell, lab, edges)
                j = SIDX[src]
                key = dict(region=region, design=design, target=target, source=src,
                           controls=','.join(s for s in SRC if s != src))
                # ---------- pooled
                Sp = S.sum(axis=(0, 1)); st = stats(Sp)
                V, G = cluster_V(S.sum(1), st['beta'])
                Sb = np.einsum('bg,gij->bij', counts, S.sum(1)); sb = stats(Sb)
                blo, bhi = pci(sb['b'][:, j]); Tlo, Thi = pci(sb['T'][:, j]); clo, chi = pci(sb['c'][:, j])
                klo, khi = pci(sb['k'][:, j]); plo, phi_ = pci(sb['pred'][:, j]); dlo, dhi = pci(sb['b'][:, j] - sb['pred'][:, j])
                if src == 'SM' or target == 'GPP':
                    pass
                rows_pool.append(dict(**key, n=int(st['n']), n_cells=ncell, a=st['a'], se_a=np.sqrt(V[1, 1]), tau=st['tau'], h=st['h'],
                                      n_relax=st['n_relax'], n_relax_per_cell=st['n_relax'] / ncell,
                                      rho=st['rho'], phi=st['phi'][j], phi_slope=st['phi_slope'][j],
                                      resid_lag1=resid_lag1(W, st['beta'], t, cell, np.ones(len(W), bool)),
                                      b=st['b'][j], se_b=np.sqrt(V[2 + j, 2 + j]), b_lo=blo, b_hi=bhi,
                                      c=st['c'][j], c_lo=clo, c_hi=chi, T=st['T'][j], T_lo=Tlo, T_hi=Thi,
                                      k=st['k'][j], k_lo=klo, k_hi=khi, pred=st['pred'][j], pred_lo=plo, pred_hi=phi_,
                                      b_minus_pred_lo=dlo, b_minus_pred_hi=dhi, G_clusters=G))
                # ---------- regimes
                str_ = stats(S.sum(0))                                  # (R, ...)
                Sbr = np.einsum('bg,grij->brij', counts, S); sbr = stats(Sbr)
                Vj, Gj = joint_V(S, str_['beta'])
                for r in range(3):
                    m = lab == r
                    Vr, _ = cluster_V(S[:, r], str_['beta'][r])
                    rows_reg.append(dict(**key, regime=REG3[r], thr_lo=(np.nan if r == 0 else float(np.mean(edges[r - 1]))),
                                         thr_hi=(np.nan if r == 2 else float(np.mean(edges[r]))),
                                         n=int(str_['n'][r]), pi=float(str_['n'][r] / st['n']),
                                         a=str_['a'][r], se_a=np.sqrt(Vr[1, 1]), tau=str_['tau'][r], h=str_['h'][r],
                                         n_relax=str_['n_relax'][r], n_relax_per_cell=str_['n_relax'][r] / ncell,
                                         rho=str_['rho'][r], phi=str_['phi'][r, j], phi_slope=str_['phi_slope'][r, j],
                                         resid_lag1=resid_lag1(W, str_['beta'][r], t, cell, m),
                                         b=str_['b'][r, j], se_b=np.sqrt(Vr[2 + j, 2 + j]),
                                         b_lo=pci(sbr['b'][:, r, j])[0], b_hi=pci(sbr['b'][:, r, j])[1],
                                         c=str_['c'][r, j], c_lo=pci(sbr['c'][:, r, j])[0], c_hi=pci(sbr['c'][:, r, j])[1],
                                         T=str_['T'][r, j], T_lo=pci(sbr['T'][:, r, j])[0], T_hi=pci(sbr['T'][:, r, j])[1],
                                         k=str_['k'][r, j], k_lo=pci(sbr['k'][:, r, j])[0], k_hi=pci(sbr['k'][:, r, j])[1],
                                         pred=str_['pred'][r, j], pred_lo=pci(sbr['pred'][:, r, j])[0], pred_hi=pci(sbr['pred'][:, r, j])[1],
                                         sd_X=str_['sd_X'][r, j], sd_Y=str_['sd_Y'][r], mu_X=str_['mu'][r, 2 + j], mu_Y=str_['mu'][r, 1]))
                # ---------- tests / identities
                bvec = str_['b'][:, j]
                idx = [6 * r + 2 + j for r in range(3)]
                Wd, df, p_chi, p_F = wald_equal(bvec, Vj[np.ix_(idx, idx)], Gj)
                sh = rk.shapley_split(str_['b'][2, j], str_['c'][2, j], str_['b'][0, j], str_['c'][0, j])   # T_low - T_high
                bb, cc = sbr['b'][:, :, j], sbr['c'][:, :, j]
                law_b = 0.5 * (cc[:, 0] + cc[:, 2]) * (bb[:, 0] - bb[:, 2])
                occ_b = 0.5 * (bb[:, 0] + bb[:, 2]) * (cc[:, 0] - cc[:, 2])
                pi_r = str_['n'] / st['n']
                mix = float((pi_r * str_['T'][:, j]).sum())
                pib = sbr['n'] / sbr['n'].sum(1, keepdims=True)
                mix_b = (pib * sbr['T'][:, :, j]).sum(1)
                # within / between Cov(X, Y) over the regimes of this source (same rows as the fits)
                def wb_from(Sr):
                    nr = Sr[..., 0, 0]; ntot = nr.sum(-1)
                    pi = nr / ntot[..., None]
                    muX = Sr[..., 0, 2 + j] / nr; muY = Sr[..., 0, 1] / nr
                    mX = (pi * muX).sum(-1); mY = (pi * muY).sum(-1)
                    covr = Sr[..., 1, 2 + j] / nr - muX * muY
                    within = (pi * covr).sum(-1)
                    between = (pi * (muX - mX[..., None]) * (muY - mY[..., None])).sum(-1)
                    return within, between
                wi, be = wb_from(S.sum(0)); wib, beb = wb_from(Sbr)
                # cross-check the identity with rlkif.within_between on the rows
                chk = rk.within_between(W[:, 2 + j], W[:, 1], lab)
                assert abs(chk['within'] - wi) < 1e-9 and abs(chk['between'] - be) < 1e-9
                tot, totb = wi + be, wib + beb
                rows_wb.append(dict(**key, regimes=f'{src} terciles', cov_total=tot, within=wi, between=be,
                                    within_share=wi / tot, between_share=be / tot,
                                    between_share_lo=pci(beb / totb)[0], between_share_hi=pci(beb / totb)[1],
                                    var_Y_total=chk['var_total'], var_Y_between_share=chk['var_between'] / chk['var_total']))
                rb = bb[:, 0] / bb[:, 2]; rT = sbr['T'][:, 0, j] / sbr['T'][:, 2, j]
                rows_test.append(dict(**key, H_law_wald=Wd, H_law_df=df, H_law_p_chi2=p_chi, H_law_p_F=p_F, G_clusters=Gj,
                                      b_low=bvec[0], b_mid=bvec[1], b_high=bvec[2],
                                      ratio_b_low_high=bvec[0] / bvec[2], ratio_b_lo=pci(rb)[0], ratio_b_hi=pci(rb)[1],
                                      ratio_T_low_high=str_['T'][0, j] / str_['T'][2, j], ratio_T_lo=pci(rT)[0], ratio_T_hi=pci(rT)[1],
                                      dT_low_minus_high=sh['dT'], dT_lo=pci(law_b + occ_b)[0], dT_hi=pci(law_b + occ_b)[1],
                                      law=sh['law'], law_lo=pci(law_b)[0], law_hi=pci(law_b)[1],
                                      occ=sh['occ'], occ_lo=pci(occ_b)[0], occ_hi=pci(occ_b)[1],
                                      law_share=sh['law_share'], occ_share=sh['occ_share'],
                                      T_pooled=st['T'][j], T_mixture=mix, mix_lo=pci(mix_b)[0], mix_hi=pci(mix_b)[1],
                                      mix_minus_pooled=mix - st['T'][j], mix_minus_pooled_lo=pci(mix_b - sb['T'][:, j])[0],
                                      mix_minus_pooled_hi=pci(mix_b - sb['T'][:, j])[1],
                                      between_share=be / tot, between_share_lo=pci(beb / totb)[0], between_share_hi=pci(beb / totb)[1]))
                # ---------- persistence contrast (target GPP; SM for SM terciles, VPD for VPD terciles)
                if target == 'GPP':
                    for rr, (lab_r, s_one, s_boot) in enumerate([('pooled', st, sb)] + [(REG3[r], {k_: v[r] for k_, v in str_.items()},
                                                                                             {k_: v[:, r] for k_, v in sbr.items()}) for r in range(3)]):
                        rows_pers.append(dict(**key, regime=lab_r, n=int(s_one['n']), k=s_one['k'][j],
                                              k_lo=pci(s_boot['k'][:, j])[0], k_hi=pci(s_boot['k'][:, j])[1],
                                              phi=s_one['phi'][j], phi_slope=s_one['phi_slope'][j], Phi_jj_VAR=s_one['Phi'][j, j],
                                              a=s_one['a'], rho=s_one['rho'],
                                              pred=s_one['pred'][j], pred_lo=pci(s_boot['pred'][:, j])[0], pred_hi=pci(s_boot['pred'][:, j])[1],
                                              pred_phi_autocorr=s_one['pred_corr'][j], pred_VAR=s_one['pred_var'][j],
                                              b=s_one['b'][j], b_lo=pci(s_boot['b'][:, j])[0], b_hi=pci(s_boot['b'][:, j])[1],
                                              b_minus_pred_lo=pci(s_boot['b'][:, j] - s_boot['pred'][:, j])[0],
                                              b_minus_pred_hi=pci(s_boot['b'][:, j] - s_boot['pred'][:, j])[1],
                                              sign_b_equals_sign_k=bool(np.sign(s_one['b'][j]) == np.sign(s_one['k'][j]))))
                # ---------- period contrast (SM terciles, fixed whole-window thresholds)
                if target == 'GPP':
                    per_st = {}
                    for pname, yrs, cw in [('2004-2010', np.arange(0, EARLY_YEARS), counts_per[0]),
                                           ('2011-2018', np.arange(EARLY_YEARS, NY), counts_per[1])]:
                        Sq = S[yrs]
                        sp = stats(Sq.sum(0)); spp = stats(Sq.sum((0, 1)))
                        Vq, Gq = joint_V(Sq, sp['beta'])
                        Vpp, _ = cluster_V(Sq.sum(1), spp['beta'])
                        sbq = stats(np.einsum('bg,gij->bij', cw, S.sum(1)))
                        per_st[pname] = (sp, spp, Vq, Gq, sbq)
                        inper = np.isin(year, yrs)
                        for r in range(3):
                            rows_per.append(dict(**key, period=pname, regime=REG3[r], n=int(sp['n'][r]), a=sp['a'][r],
                                                 tau=sp['tau'][r], h=sp['h'][r], rho=sp['rho'][r], phi=sp['phi'][r, j],
                                                 resid_lag1=resid_lag1(W, sp['beta'][r], t, cell, inper & (lab == r)),
                                                 b=sp['b'][r, j], se_b=np.sqrt(Vq[6 * r + 2 + j, 6 * r + 2 + j]),
                                                 c=sp['c'][r, j], T=sp['T'][r, j], n_relax=sp['n_relax'][r], G_clusters=Gq))
                        rows_perpool.append(dict(**key, period=pname, n=int(spp['n']), a=spp['a'], tau=spp['tau'], h=spp['h'],
                                                 phi=spp['phi'][j], resid_lag1=resid_lag1(W, spp['beta'], t, cell, inper), b=spp['b'][j],
                                                 se_b=np.sqrt(Vpp[2 + j, 2 + j]), b_lo=pci(sbq['b'][:, j])[0], b_hi=pci(sbq['b'][:, j])[1],
                                                 c=spp['c'][j], c_lo=pci(sbq['c'][:, j])[0], c_hi=pci(sbq['c'][:, j])[1],
                                                 T=spp['T'][j], T_lo=pci(sbq['T'][:, j])[0], T_hi=pci(sbq['T'][:, j])[1],
                                                 n_relax=spp['n_relax'], k=spp['k'][j], rho=spp['rho'],
                                                 phi_slope=spp['phi_slope'][j], pred=spp['pred'][j], G_clusters=Gq))
                    (se_, pe, Ve, Ge, sbe), (sl_, pl, Vl, Gl, sbl) = per_st['2004-2010'], per_st['2011-2018']
                    dvec = sl_['b'][:, j] - se_['b'][:, j]
                    Vd = Ve[np.ix_(idx, idx)] + Vl[np.ix_(idx, idx)]
                    for r in range(3):
                        z = dvec[r] / np.sqrt(Vd[r, r])
                        rows_per.append(dict(**key, period='late-early', regime=REG3[r], n=np.nan, a=np.nan, b=dvec[r],
                                             se_b=np.sqrt(Vd[r, r]), z=z, p=2 * sps.norm.sf(abs(z)), c=np.nan, T=np.nan))
                    Wp = float(dvec @ np.linalg.solve(Vd, dvec))
                    shp = rk.shapley_split(pe['b'][j], pe['c'][j], pl['b'][j], pl['c'][j])
                    law_p = 0.5 * (sbe['c'][:, j] + sbl['c'][:, j]) * (sbl['b'][:, j] - sbe['b'][:, j])
                    occ_p = 0.5 * (sbe['b'][:, j] + sbl['b'][:, j]) * (sbl['c'][:, j] - sbe['c'][:, j])
                    rows_perpool.append(dict(**key, period='late-early', b=pl['b'][j] - pe['b'][j],
                                             se_b=np.sqrt(cluster_V(S[:EARLY_YEARS].sum(1), pe['beta'])[0][2 + j, 2 + j] +
                                                          cluster_V(S[EARLY_YEARS:].sum(1), pl['beta'])[0][2 + j, 2 + j]),
                                             b_lo=pci(sbl['b'][:, j] - sbe['b'][:, j])[0], b_hi=pci(sbl['b'][:, j] - sbe['b'][:, j])[1],
                                             c=pl['c'][j] - pe['c'][j], c_lo=pci(sbl['c'][:, j] - sbe['c'][:, j])[0], c_hi=pci(sbl['c'][:, j] - sbe['c'][:, j])[1],
                                             T=shp['dT'], T_lo=pci(law_p + occ_p)[0], T_hi=pci(law_p + occ_p)[1],
                                             law=shp['law'], law_lo=pci(law_p)[0], law_hi=pci(law_p)[1],
                                             occ=shp['occ'], occ_lo=pci(occ_p)[0], occ_hi=pci(occ_p)[1],
                                             wald_terciles_equal_across_periods=Wp, wald_df=3, wald_p_chi2=float(sps.chi2.sf(Wp, 3)),
                                             wald_p_F=float(sps.f.sf(Wp / 3, 3, min(Ge, Gl) - 1))))
        # ---------- occupancy by 5-year block (SM terciles, fixed thresholds)
        labSM = labs['SM'][0]
        for bi, (y0, y1) in enumerate([(2004, 2008), (2009, 2013), (2014, 2018)]):
            m = slice((y0 - Y0) * 12, (y1 - Y0 + 1) * 12)
            L = labSM[m]
            rows_occ.append(dict(region=region, design=design, block=f'{y0}-{y1}', months=L.shape[0],
                                 **{f'frac_{REG3[r]}': float((L == r).mean()) for r in range(3)},
                                 mean_SM_anom=float(D['SM'][m].mean())))
    res = dict(pooled=pd.DataFrame(rows_pool), regimes=pd.DataFrame(rows_reg), tests=pd.DataFrame(rows_test),
               within_between=pd.DataFrame(rows_wb), persistence=pd.DataFrame(rows_pers),
               period=pd.DataFrame(rows_per), period_pooled=pd.DataFrame(rows_perpool), occupancy=pd.DataFrame(rows_occ))
    # ---------- joint SM x VPD quartile grid, regional series (Fig. 3 of the source paper)
    D = P['reg']
    qs, es = tercile_labels(D['SM'], q=(0.25, 0.5, 0.75)); qv, ev = tercile_labels(D['VPD'], q=(0.25, 0.5, 0.75))
    h = res['pooled'].query("design=='R' and target=='GPP' and source=='SM'").h.iloc[0]
    rows_q = []
    for i in range(4):
        for k in range(4):
            cnt = int(((qs[:-1, 0] == i) & (qv[:-1, 0] == k)).sum())
            rows_q.append(dict(region=region, SM_quartile=f'Q{i + 1}', VPD_quartile=f'Q{k + 1}', transitions=cnt,
                               months=int(((qs[:, 0] == i) & (qv[:, 0] == k)).sum()), h_pooled=h, n_relax=cnt * h))
    res['joint_quartiles'] = pd.DataFrame(rows_q)
    res['_S'] = out_S
    return res


# =============================================================================== MtvLK port
def uwma(z, L):
    """UWMA.m: trailing unweighted mean over L samples along axis -2; zeros for the first L-1 samples."""
    out = np.zeros_like(z)
    if z.shape[-2] >= L:
        out[..., L - 1:, :] = sliding_window_view(z, L, axis=-2).mean(axis=-1)
    return out


def win_cov(d, NNw, e0, mode='direct'):
    """StandardCovEst.m 'R': covariance (ddof 1) over the trailing NNw samples of d, windows ending at
    e = e0..n-1 (0-based).  d: (..., n, K).  Returns (..., n - e0, K, K)."""
    if mode == 'direct':
        V = sliding_window_view(d, NNw, axis=-2)[..., e0 - NNw + 1:, :, :]     # (..., nwin, K, NNw)
        Vc = V - V.mean(axis=-1, keepdims=True)
        return np.einsum('...ik,...jk->...ij', Vc, Vc) / (NNw - 1)
    P = d[..., :, :, None] * d[..., :, None, :]
    z0 = np.zeros(P.shape[:-3] + (1,) + P.shape[-2:])
    cP = np.concatenate([z0, np.cumsum(P, axis=-3)], axis=-3)
    cs = np.concatenate([np.zeros(d.shape[:-2] + (1, d.shape[-1])), np.cumsum(d, axis=-2)], axis=-2)
    sP = cP[..., NNw:, :, :] - cP[..., :-NNw, :, :]                               # windows ending at NNw-1..n-1
    s1 = cs[..., NNw:, :] - cs[..., :-NNw, :]
    cov = (sP - s1[..., :, None] * s1[..., None, :] / NNw) / (NNw - 1)
    return cov[..., e0 - NNw + 1:, :, :]


def _pass(xx, MAlen, NNw, highpass=True, mode='direct'):
    """One pass of multiLK_code.m.  xx: (..., N, M), column 0 = target, 1 = source, 2.. = conditioners.
    Returns arrays of length n = N-1 (index = lagged-state month), NaN where MATLAB gives NaN."""
    N, M = xx.shape[-2:]
    n = N - 1
    z = np.concatenate([xx[..., :n, :], xx[..., 1:, :1] - xx[..., :n, :1]], axis=-1)   # [nx; fx1]
    if highpass:
        d = z - uwma(z, MAlen); e0 = NNw + MAlen - 2          # startIndex = N + MAlen - 1 (1-based)
    else:
        d = z; e0 = NNw - 1
    R = win_cov(d, NNw, e0, mode)
    Z = R[..., :M, :M]; dZ = R[..., :M, M]
    a = np.einsum('...ij,...j->...i', np.linalg.inv(Z), dZ)                          # inv(Z) * dZ
    c = Z[..., 0, 1] / Z[..., 0, 0]
    b = a[..., 1]
    full = lambda v: np.concatenate([np.full(v.shape[:-1] + (e0,), np.nan), v], axis=-1)
    af = np.concatenate([np.full(a.shape[:-2] + (e0, M), np.nan), a], axis=-2)
    return dict(T=full(c * b), b=full(b), c=full(c), a=af, e0=e0)


def _err(xx, a, c, np_=1, dt=1.0):
    """Error-bar block of multiLK_code.m (forward pass, full-record residuals).  Returns err90/95/99 (..., n)."""
    N, M = xx.shape[-2:]
    N2 = N - np_
    x = xx[..., :N2, :]
    dx1 = (xx[..., np_:, 0] - xx[..., :N2, 0]) / (np_ * dt)
    f1 = dx1.mean(-1)[..., None] - np.einsum('...tk,...k->...t', a, x.mean(-2))
    R1 = dx1[..., None, :] - f1[..., :, None] - np.einsum('...sk,...tk->...ts', x, a)
    Q1 = (R1 * R1).sum(-1)
    b1 = np.sqrt(Q1 * dt / N2)
    n = a.shape[-2]
    NI = np.zeros(a.shape[:-1] + (M + 2, M + 2))
    NI[..., 0, 0] = N2 * dt / b1 ** 2
    NI[..., M + 1, M + 1] = 3 * dt / b1 ** 4 * Q1 - N2 / b1 ** 2
    NI[..., 0, 1:M + 1] = dt / b1[..., None] ** 2 * x.sum(-2)[..., None, :]
    NI[..., 0, M + 1] = 2 * dt / b1 ** 3 * R1.sum(-1)
    NI[..., 1:M + 1, 1:M + 1] = dt / b1[..., None, None] ** 2 * np.einsum('...sj,...sk->...jk', x, x)[..., None, :, :]
    NI[..., 1:M + 1, M + 1] = 2 * dt / b1[..., None] ** 3 * np.einsum('...ts,...sk->...tk', R1, x)
    iu = np.triu_indices(M + 2, 1)
    NI[..., iu[1], iu[0]] = NI[..., iu[0], iu[1]]
    ok = np.isfinite(NI).all(axis=(-1, -2))
    var_a12 = np.full(a.shape[:-1], np.nan)
    var_a12[ok] = np.linalg.inv(NI[ok])[..., 2, 2]
    varT = c ** 2 * var_a12
    sd = np.where(np.isfinite(varT), np.sqrt(np.clip(varT, 0, None)), np.nan)            # real(sqrt(.)) = 0 if < 0
    return {z: zz * sd for z, zz in [('err90', 1.65), ('err95', 1.96), ('err99', 2.56)]}


def mtvlk(target, source, *cond, MAlen=MALEN, NN=NN, mode='direct', return_err=False, forward_only=False):
    """Faithful port of multiLK_code(MAlen, NN, 'UWMA', 1, target, source, cond...).
    Inputs (..., N).  Returns a dict with
      T       : the function's output T21zheng (forward pass; index 0 = 0 as in MATLAB, NaN until startIndex)
      T_fwd, b_fwd, c_fwd : forward pass with NaN where undefined (T = b c; b = a(source), c = Z12/Z11)
      T_splice etc.: the local 'dd' of the MATLAB code (first MAlen+NN points replaced by the flipped reverse
                pass, which swaps target and source) -- not returned by the MATLAB function; skipped if forward_only
      err*    : err90/95/99 as returned by the MATLAB function, if return_err."""
    xx = np.stack([target, source] + list(cond), axis=-1).astype(float)
    M = xx.shape[-1]
    f = _pass(xx, MAlen, NN, True, mode)
    cal = MAlen + NN
    out = dict(e0=f['e0'], cal=cal)
    if forward_only:
        for k in ['T', 'b', 'c']:
            out[k + '_fwd'] = f[k]
    else:
        perm = [1, 0] + list(range(2, M))
        r = _pass(xx[..., ::-1, :][..., perm], MAlen, NN, True, mode)
        for k in ['T', 'b', 'c']:
            fwd = f[k].copy()
            fan = r[k][..., ::-1]
            sp = fwd.copy(); sp[..., :cal] = fan[..., :cal]
            out[k + '_fwd'] = fwd
            out[k + '_rev'] = fan
            out[k + '_splice'] = sp
    Tout = f['T'].copy(); Tout[..., 0] = 0.0                                             # MATLAB zero-fill of T_2_1(1)
    out['T'] = Tout; out['b'] = f['b']; out['c'] = f['c']; out['a'] = f['a']
    if return_err:
        if xx.ndim == 3 and xx.shape[0] > 24:                                            # chunk over series (memory)
            parts = [_err(xx[i:i + 24], f['a'][i:i + 24], f['c'][i:i + 24]) for i in range(0, xx.shape[0], 24)]
            e = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
        else:
            e = _err(xx, f['a'], f['c'])
        for k, v in e.items():
            v = v.copy(); v[..., 0] = 0.0
            v[..., :cal - 2] = v[..., cal - 2:2 * (cal - 2)].copy()
            out[k] = v
    return out


def rolling_ols(target, source, *cond, NNw=NN, mode='direct'):
    """Trailing NNw-transition rolling OLS of the increment regression on the unfiltered series
    (= the MtvLK formula with the UWMA high-pass removed).  Index = lagged-state month; valid from NNw-1."""
    xx = np.stack([target, source] + list(cond), axis=-1).astype(float)
    return _pass(xx, 0, NNw, False, mode)


# =============================================================================== MtvLK verification
def octave_check(P):
    """Run the released MATLAB code in GNU Octave on a few series and compare with the port."""
    if shutil.which('octave') is None:
        NOTES.append('Octave not available: the port was not checked against the MATLAB reference.')
        return pd.DataFrame([dict(test='octave', status='not run (octave missing)')])
    rng = np.random.default_rng(SEED + 7)
    D = P['cell']
    series = {}
    for ci_ in [0, 84, 168]:
        series[f'china_cell{ci_}'] = np.column_stack([D[v][:, ci_] for v in ['GPP', 'SM', 'VPD', 'T', 'SSR']])
    series['china_regional'] = np.column_stack([P['reg'][v][:, 0] for v in ['GPP', 'SM', 'VPD', 'T', 'SSR']])
    series['white_noise_3var'] = rng.standard_normal((NM, 3))
    rows = []
    with tempfile.TemporaryDirectory() as td:
        # copy of multiLK_code.m with ONE change: 'dd' appended to the output list (to test the splice port)
        src = open(os.path.join(MREF, 'multiLK_code.m')).read()
        src2 = src.replace('function [T21zheng,err90,err95,err99] = multiLK_code(',
                           'function [T21zheng,err90,err95,err99,dd] = multiLK_code_dd(', 1)
        assert src2 != src
        open(os.path.join(td, 'multiLK_code_dd.m'), 'w').write(src2)
        lines = [f"addpath('{MREF}'); addpath('{td}');",
                 "printf('exist_myUnitTriSysSol=%d\\n', exist('myUnitTriSysSol'));"]
        for name, X in series.items():
            np.savetxt(os.path.join(td, f'{name}.csv'), X, delimiter=',', fmt='%.17g')
            args = ','.join(f'X(:,{k + 1})' for k in range(X.shape[1]))
            lines += [f"X = csvread('{td}/{name}.csv');",
                      f"[T,e90,e95,e99] = multiLK_code({MALEN},{NN},'UWMA',1,{args});",
                      f"[T2,f90,f95,f99,dd] = multiLK_code_dd({MALEN},{NN},'UWMA',1,{args});",
                      f"dlmwrite('{td}/{name}_out.csv', [T, e90, e95, e99, dd], 'precision', '%.17g');"]
        open(os.path.join(td, 'run_check.m'), 'w').write('\n'.join(lines) + '\n')
        t0 = time.time()
        pr = subprocess.run(['octave', '--no-gui', '--quiet', '--no-window-system', os.path.join(td, 'run_check.m')],
                            capture_output=True, text=True, timeout=1800, cwd=td)
        exist_flag = [l for l in pr.stdout.splitlines() if l.startswith('exist_myUnitTriSysSol')]
        try:
            over = subprocess.run(['octave', '--version'], capture_output=True, text=True, timeout=60).stdout.splitlines()[0]
        except Exception:
            over = 'octave version unknown'
        for name, X in series.items():
            fn = os.path.join(td, f'{name}_out.csv')
            if not os.path.exists(fn):
                rows.append(dict(test=f'octave {name}', status='octave failed', stderr=pr.stderr[-500:]))
                continue
            O = np.genfromtxt(fn, delimiter=',')
            py = mtvlk(*[X[:, k] for k in range(X.shape[1])], return_err=True)
            def cmp(a, b):
                both = np.isfinite(a) & np.isfinite(b)
                same_nan = bool(np.array_equal(np.isnan(a), np.isnan(b)))
                return float(np.max(np.abs(a[both] - b[both]))), float(np.max(np.abs(b[both]))), same_nan
            for k, col in [('T (returned T21zheng)', 0), ('err90', 1), ('err95', 2), ('err99', 3), ('dd (splice, not returned)', 4)]:
                pv = {0: py['T'], 1: py['err90'], 2: py['err95'], 3: py['err99'], 4: py['T_splice']}[col]
                mx, scale, same_nan = cmp(pv, O[:, col])
                rows.append(dict(test=f'octave vs port: {name}', quantity=k, max_abs_diff=mx, max_abs_value=scale,
                                 rel_diff=mx / scale if scale > 0 else np.nan, nan_pattern_identical=same_nan,
                                 n_finite=int(np.isfinite(O[:, col]).sum()), n_total=len(O),
                                 octave_first_values=';'.join(f'{v:.6g}' for v in O[:3, col])))
        rows.append(dict(test='octave runtime (s)', max_abs_diff=time.time() - t0,
                         status=(exist_flag[0] if exist_flag else 'exist flag not printed'), quantity=over))
    return pd.DataFrame(rows)


def synthetic_checks(rng):
    """(i) stationary bivariate linear system with known b; (ii) toy model 1 of the released package."""
    rows = []
    # ---- (i) Y_{t+1} - Y_t = a Y_t + b X_t + e,  X_{t+1} = phi X_t + xi
    a0, b0, phi0 = -0.5, 0.2, 0.7
    A = np.array([[1 + a0, b0], [0, phi0]])
    Sig = solve_discrete_lyapunov(A, np.eye(2))
    c_pop = Sig[0, 1] / Sig[0, 0]
    for N in [NM, 2000]:
        nrep = N_SYN if N == NM else max(N_SYN // 8, 5)
        burn = 200
        e = rng.standard_normal((nrep, N + burn, 2))
        x = np.zeros((nrep, N + burn, 2))
        for t in range(N + burn - 1):
            x[:, t + 1] = x[:, t] @ A.T + e[:, t]
        x = x[:, burn:]
        o = mtvlk(x[..., 0], x[..., 1], mode='fast')
        ro = rolling_ols(x[..., 0], x[..., 1], mode='fast')
        # pooled whole-record OLS
        dy = x[:, 1:, 0] - x[:, :-1, 0]
        bw = []
        for i in range(nrep):
            f = rk.linear_fit(dy[i], x[i, :-1, 0], x[i, :-1, 1])
            bw.append((f['b'], f['c'], f['T']))
        bw = np.array(bw)
        ok = np.isfinite(o['b_fwd'])
        # T = b c identity (forward and splice)
        idmax = float(np.nanmax(np.abs(o['T_fwd'] - o['b_fwd'] * o['c_fwd'])))
        rows.append(dict(test=f'stationary bivariate N={N} ({nrep} reps)', a_true=a0, b_true=b0, phi=phi0,
                         c_pop=c_pop, T_pop=b0 * c_pop,
                         mtvlk_b_median=float(np.nanmedian(o['b_fwd'][ok])), mtvlk_c_median=float(np.nanmedian(o['c_fwd'][ok])),
                         mtvlk_T_median=float(np.nanmedian(o['T_fwd'][ok])),
                         mtvlk_T_mean=float(np.nanmean(o['T_fwd'][ok])),
                         mtvlk_b_p05=float(np.nanpercentile(o['b_fwd'][ok], 5)), mtvlk_b_p95=float(np.nanpercentile(o['b_fwd'][ok], 95)),
                         rolling_b_median=float(np.nanmedian(ro['b'])), rolling_c_median=float(np.nanmedian(ro['c'])),
                         rolling_T_median=float(np.nanmedian(ro['T'])),
                         wholerecord_b_median=float(np.median(bw[:, 0])), wholerecord_T_median=float(np.median(bw[:, 2])),
                         reverse_fill_T_median=float(np.nanmedian(o['T_rev'][..., :o['cal']])),
                         T_minus_bc_maxabs=idmax))
    # ---- (ii) toymodel1.m / multiLK_toymodel1.m: target x3, source x2, conditioner x1, NN = 290
    q, r = N_TOY, 2000
    x = np.zeros((q, r, 3)); x[:, 0] = rng.random((q, 3))
    ep = rng.standard_normal((q, r, 3))
    cc = np.zeros(r)
    for i in range(1, r):
        ii = i + 1                                                                     # MATLAB 1-based index
        cc[i] = 0 if ii <= 500 else (ii - 500) * 0.001 if ii <= 1000 else 0.5 - (ii - 1000) * 0.001 if ii <= 1500 else 0
        c_ = cc[i]
        x1, x2, x3 = x[:, i - 1, 0], x[:, i - 1, 1], x[:, i - 1, 2]
        x[:, i, 0] = 0.35 * x1 + c_ * x2 + ep[:, i, 0]
        x[:, i, 1] = 0.35 * x2 + c_ * x1 + ep[:, i, 1]
        x[:, i, 2] = 0.35 * x3 + c_ * x2 + ep[:, i, 2]
    o = mtvlk(x[..., 2], x[..., 1], x[..., 0], MAlen=10, NN=290, mode='fast')
    Tm = np.nanmean(o['T'], axis=0)                                                    # returned output, averaged
    # analytic stationary LKIF T_{2->3|1} = a_32 C_32 / C_33 at coupling c (all three couplings = c)
    def Tpop(c_):
        A = np.array([[0.35, c_, 0], [c_, 0.35, 0], [0, c_, 0.35]])
        S_ = solve_discrete_lyapunov(A, np.eye(3))
        return c_ * S_[1, 2] / S_[2, 2]
    Tan = np.array([Tpop(v) for v in cc[:-1]])
    # window-averaged analytic curve (trailing 290 samples, the estimator's support)
    Tan_w = pd.Series(Tan).rolling(290).mean().to_numpy()
    k_pk = int(np.nanargmax(Tm)); k_an = int(np.nanargmax(Tan))
    toy = pd.DataFrame(dict(t=np.arange(1, r), coupling=cc[:-1], T_mtvlk_mean=Tm, T_analytic=Tan, T_analytic_trailing290=Tan_w,
                            b_mtvlk_mean=np.nanmean(o['b'], 0), c_mtvlk_mean=np.nanmean(o['c'], 0)))
    rows.append(dict(test=f'toy model 1 ({q} realisations; MATLAB script used 1000)',
                     mtvlk_peak_T=float(Tm[k_pk]), mtvlk_peak_t=k_pk + 1, analytic_peak_T=float(Tan[k_an]), analytic_peak_t=k_an + 1,
                     analytic_trailing290_peak_T=float(np.nanmax(Tan_w)), analytic_trailing290_peak_t=int(np.nanargmax(Tan_w)) + 1,
                     mtvlk_mean_T_t400_500=float(np.nanmean(Tm[399:499])), mtvlk_mean_T_t1850_1999=float(np.nanmean(Tm[1849:])),
                     corr_mtvlk_vs_trailing_analytic=float(pd.Series(Tm).corr(pd.Series(Tan_w))),
                     ratio_peak_mtvlk_to_trailing_analytic=float(Tm[k_pk] / np.nanmax(Tan_w))))
    return pd.DataFrame(rows), toy


# =============================================================================== MtvLK application + nulls
def hinge_basis(sm, knots):
    """sm (..., N, ncell) ; knots (2, ncell)."""
    return [sm, np.maximum(sm - knots[0], 0.0), np.maximum(sm - knots[1], 0.0)]


def law_drift(law, F):
    """Deterministic part of a fixed law along forcing paths F (dict of (N, ncell) arrays); returns (N-1, ncell)."""
    if law['nonlinear']:
        basis = hinge_basis(F['SM'], law['knots']) + [F['VPD'], F['T'], F['SSR']]
    else:
        basis = [F['SM'], F['VPD'], F['T'], F['SSR']]
    nxt = [F[v][1:] for v in SRC] if law['same_month'] else []
    beta = law['beta']
    drift = beta[0] + sum(beta[2 + i] * x[:-1] for i, x in enumerate(basis))
    return drift + sum(beta[2 + len(basis) + i] * x for i, x in enumerate(nxt))


def fit_null_law(D, nonlinear, same_month=False):
    """Pooled increment regression on the stacked design (all cells) for the fixed-law nulls, fitted on D
    (the 2004-2018 window).  nonlinear: SM enters through a continuous two-hinge function (knots at the
    2004-2018 SM terciles, per cell).  same_month: the law also contains the month-(t+1) forcing (SM, VPD,
    T, SSR at t+1), a fixed within-month response; without it the resampled residuals lose their
    correlation with the forcing."""
    Y = D['GPP']
    ncell = Y.shape[1]
    _, knots = tercile_labels(D['SM'])
    if nonlinear:
        basis = hinge_basis(D['SM'], knots) + [D['VPD'], D['T'], D['SSR']]
    else:
        basis = [D['SM'], D['VPD'], D['T'], D['SSR']]
    nxt = [D[v][1:] for v in SRC] if same_month else []
    A = np.stack([np.ones_like(Y[:-1]), Y[:-1]] + [x[:-1] for x in basis] + nxt, -1).reshape(-1, 2 + len(basis) + len(nxt))
    dy = (Y[1:] - Y[:-1]).reshape(-1)
    beta, *_ = np.linalg.lstsq(A, dy, rcond=None)
    res = (dy - A @ beta).reshape(Y.shape[0] - 1, ncell)
    rc = {f'resid_corr_next_{v}': float(np.corrcoef(res.ravel(), D[v][1:].ravel())[0, 1]) for v in SRC}
    slopes = np.cumsum(beta[2:5]) if nonlinear else np.array([beta[2]])
    law = dict(beta=beta, resid=res, a=beta[1], nonlinear=nonlinear, same_month=same_month, knots=knots,
               b_SM=beta[2], slopes=slopes, resid_sd=float(res.std()),
               resid_lag1=float(np.corrcoef(res[:-1].ravel(), res[1:].ravel())[0, 1]), **rc)
    law['drift'] = law_drift(law, D)
    return law


def mbb_index(rng, n=NM - 1, L=MBB_L, pool=None):
    """Moving-block bootstrap indices: ceil(n/L) blocks of length L with random starts in the residual pool."""
    pool = n if pool is None else pool
    nb = int(np.ceil(n / L))
    starts = rng.integers(0, pool - L + 1, nb)
    return (starts[:, None] + np.arange(L)[None, :]).ravel()[:n]


def run_null(law, nrep, rng, chunk, F, clim_rows=(0, NM), disp=None, forward_only=False):
    """Synthetic GPP from a fixed law along the observed forcing paths F (dict of (N, ncell); F['GPP'][0]
    gives the initial value), residual fields by moving blocks from the law's 2004-2018 residuals, the same
    calendar centring (climatology over rows clim_rows), then MtvLK and rolling OLS on every record.
    Returns per-realisation cell-averaged curves (nrep, months in disp)."""
    Yobs = F['GPP']; N, ncell = Yobs.shape
    drift = law_drift(law, F)
    disp = slice(0, N - 1) if disp is None else disp
    nd = len(range(N - 1)[disp])
    out = {k: np.zeros((nrep, nd)) for k in ['T', 'b', 'c', 'T_ols', 'b_ols', 'T_f', 'b_f', 'c_f']}
    rho = 1 + law['a']
    r0, r1 = clim_rows
    key = '_fwd' if forward_only else '_splice'
    Fl = [F[v].T for v in ['SM', 'VPD', 'T', 'SSR']]
    for s in range(0, nrep, chunk):
        m = min(chunk, nrep - s)
        eps = np.stack([law['resid'][mbb_index(rng, n=N - 1, pool=len(law['resid']))] for _ in range(m)])  # (m, N-1, ncell)
        Y = np.zeros((m, N, ncell)); Y[:, 0] = Yobs[0]
        for t in range(N - 1):
            Y[:, t + 1] = rho * Y[:, t] + drift[t] + eps[:, t]
        for mm in range(12):                                                             # same calendar centring
            Y[:, mm::12] -= Y[:, r0 + mm:r1:12].mean(axis=1, keepdims=True)
        Yc = np.moveaxis(Y, 2, 1)                                                        # (m, ncell, N)
        Fb = [np.broadcast_to(x, Yc.shape) for x in Fl]
        o = mtvlk(Yc, *Fb, mode='fast', forward_only=forward_only)
        ro = rolling_ols(Yc, *Fb, mode='fast')
        out['T'][s:s + m] = o['T' + key].mean(1)[:, disp]; out['b'][s:s + m] = o['b' + key].mean(1)[:, disp]
        out['c'][s:s + m] = o['c' + key].mean(1)[:, disp]
        out['T_ols'][s:s + m] = ro['T'].mean(1)[:, disp]; out['b_ols'][s:s + m] = ro['b'].mean(1)[:, disp]
        for k in ['T', 'b', 'c']:
            out[k + '_f'][s:s + m] = o[k + '_fwd'].mean(1)[:, disp]
    return out


def exceed(obs, sims, valid):
    """Pointwise 2.5-97.5% band; fraction of valid months outside, and the null distribution of that fraction."""
    lo, hi = np.nanpercentile(sims, 2.5, axis=0), np.nanpercentile(sims, 97.5, axis=0)
    out_obs = ((obs < lo) | (obs > hi))[valid]
    frac_null = (((sims < lo) | (sims > hi))[:, valid]).mean(1)
    f = float(out_obs.mean())
    return lo, hi, f, float(np.percentile(frac_null, 95)), float((frac_null >= f).mean())


def shapley_months(b, c):
    """Exact per-month split of T_t - Tbar (per series along the last axis) into law and occupancy parts."""
    bb, cb = np.nanmean(b, -1, keepdims=True), np.nanmean(c, -1, keepdims=True)
    law = 0.5 * (c + cb) * (b - bb)
    occ = 0.5 * (b + bb) * (c - cb)
    law = law - np.nanmean(law, -1, keepdims=True)
    occ = occ - np.nanmean(occ, -1, keepdims=True)
    return law, occ


def logvar(b, c):
    lb, lc = np.log(np.abs(b)), np.log(np.abs(c))
    vt = np.var(lb + lc)
    return dict(var_logT=vt, b_share=np.var(lb) / vt, c_share=np.var(lc) / vt, cov_share=2 * np.cov(lb, lc, ddof=0)[0, 1] / vt)


def _null_row(region, design, nm_, q_, obs, sim, valid, law):
    lo, hi, f, f95, p = exceed(obs, sim, valid)
    rr = dict(region=region, design=design, null=nm_, quantity=q_, months=int(valid.sum()),
              frac_outside=f, null_frac_outside_p95=f95, p_value=p,
              obs_time_mean=float(np.nanmean(obs[valid])), null_median_time_mean=float(np.nanmedian(np.nanmean(sim[:, valid], 1))),
              obs_time_sd=float(np.nanstd(obs[valid])), null_median_time_sd=float(np.nanmedian(np.nanstd(sim[:, valid], 1))))
    rr.update({k_: law[k_] for k_ in ['a', 'b_SM', 'resid_sd', 'resid_lag1'] + [f'resid_corr_next_{v}' for v in SRC]})
    rr['law_SM_slopes'] = ';'.join(f'{v:.4f}' for v in law['slopes'])
    return rr, lo, hi


def timevarying_window(P, nrep):
    """SENSITIVITY: MtvLK on the 2004-2018 record alone (both passes as in multiLK_code.m; the forward pass
    has values from month NN + MAlen - 1 on), all four fixed-law nulls simulated on 2004-2018."""
    region = P['region']
    rng = np.random.default_rng(SEED + 11)
    res = {}
    rows_sum, ts = [], {}
    for design in ['C', 'R']:
        D = P['cell'] if design == 'C' else P['reg']
        Yc = D['GPP'].T; F = [D[v].T for v in ['SM', 'VPD', 'T', 'SSR']]
        o = mtvlk(Yc, *F, mode='direct', return_err=True)
        ro = rolling_ols(Yc, *F, mode='direct')
        Tobs, bobs, cobs = o['T_splice'].mean(0), o['b_splice'].mean(0), o['c_splice'].mean(0)
        fobs = {'T': o['T_fwd'].mean(0), 'b': o['b_fwd'].mean(0), 'c': o['c_fwd'].mean(0)}
        fwd = np.isfinite(o['T_fwd'][0])                        # months with a forward-pass estimate (the returned output)
        rev = np.arange(NM - 1) < o['cal']                      # months overwritten by the reverse-time fill in dd
        laws = {nm_: fit_null_law(D, nonlinear=nl_, same_month=sm_) for nm_, nl_, sm_ in NULLS}
        chunk = max(1, int(6e6 // (len(Yc) * (NM - 1) * 25)))
        t0 = time.time()
        sims_all = {nm_: run_null(laws[nm_], nrep, rng, chunk, F=D) for nm_ in laws}
        log(f'{region} {design} (2004-2018 record, sensitivity): nulls {nrep}x{len(laws)} in {time.time() - t0:.0f}s')
        valid_all = np.isfinite(Tobs)
        rolv = np.isfinite(ro['T'][0])
        for nm_, sims in sims_all.items():
            for q_, obs, sim in [('T', Tobs, sims['T']), ('b', bobs, sims['b']), ('c', cobs, sims['c']),
                                 ('T_rolling', ro['T'].mean(0), sims['T_ols']), ('b_rolling', ro['b'].mean(0), sims['b_ols'])]:
                v_ = rolv if 'rolling' in q_ else valid_all
                rr, lo, hi = _null_row(region, design, nm_, q_, obs, sim, v_, laws[nm_])
                if q_ in ('T', 'b', 'c'):
                    _, _, f2, _, p2 = exceed(fobs[q_], sims[q_ + '_f'], fwd)
                    rr['frac_outside_forward'] = f2; rr['p_value_forward'] = p2; rr['months_forward'] = int(fwd.sum())
                    rr['obs_time_mean_forward'] = float(np.mean(fobs[q_][fwd]))
                    rr['null_median_time_mean_forward'] = float(np.median(sims[q_ + '_f'][:, fwd].mean(1)))
                    _, _, f3, _, p3 = exceed(obs, sim, rev)
                    rr['frac_outside_fill'] = f3; rr['p_value_fill'] = p3; rr['months_fill'] = int(rev.sum())
                rows_sum.append(rr)
        err95 = o['err95'].mean(0)
        summ = dict(region=region, design=design, run='2004-2018 record only (sensitivity)', n_series=len(Yc),
                    months_forward=int(fwd.sum()), months_fill=int(rev.sum()),
                    first_forward_month=str(DATES[np.flatnonzero(fwd)[0]].date())[:7],
                    T_mean_fwd=float(np.mean(fobs['T'][fwd])), T_mean_fill=float(np.mean(Tobs[rev])),
                    b_mean_fwd=float(np.mean(fobs['b'][fwd])), c_mean_fwd=float(np.mean(fobs['c'][fwd])),
                    frac_fwd_months_T_gt_err95=float((o['T'].mean(0)[fwd] > err95[fwd]).mean()))
        res[design] = summ
        ts[design] = pd.DataFrame(dict(date=DATES[:-1].strftime('%Y-%m'), in_dd_fill=rev,
                                       T=Tobs, b=bobs, c=cobs, T_fwd=o['T_fwd'].mean(0), T_returned=o['T'].mean(0),
                                       err95_returned=err95, T_rolling=ro['T'].mean(0)))
        ts[design].insert(0, 'design', design); ts[design].insert(0, 'region', region)
    return pd.DataFrame([res[d] for d in ['C', 'R']]), pd.DataFrame(rows_sum), pd.concat([ts['C'], ts['R']], ignore_index=True)


def full_record_anoms(P, full_raw, baseline='2004-2018'):
    """Full-record (1982-2018) anomalies relative to the calendar-month climatology of the baseline period,
    per cell, divided by the same constants as the primary window."""
    F = {}
    for v, x in full_raw.items():
        if baseline == '2004-2018':
            cl = np.stack([x[ROW0 + m:ROW0 + NM:12].mean(axis=0) for m in range(12)])
        else:
            cl = np.stack([x[m::12].mean(axis=0) for m in range(12)])
        F[v] = (x - np.tile(cl, (x.shape[0] // 12, 1))) / P['scale'][v]
    return F


def timevarying_full(P, full_raw, nrep):
    """PRIMARY time-varying design: MtvLK forward pass (MAlen 10, NN 80) on the full aligned record
    Jan 1982 - Dec 2018 with anomalies relative to the 2004-2018 calendar-month climatology; 2004-2018
    displayed.  Cells (estimator per cell, averaged) and the regional-mean series.  Fixed-law nulls: laws
    fitted on 2004-2018 with the same-month forcing response, simulated along the observed 1982-2018 forcing."""
    region = P['region']
    rng = np.random.default_rng(SEED + 13)
    Fc = full_record_anoms(P, full_raw, '2004-2018')
    Fb = full_record_anoms(P, full_raw, '1982-2018')
    Nf = Fc['GPP'].shape[0]
    disp = slice(ROW0, ROW0 + NM - 1)                          # lagged-state months Jan 2004 .. Nov 2018
    align_dev = max(float(np.max(np.abs(Fc[v][ROW0:ROW0 + NM] - P['cell'][v]))) for v in Fc)
    args = lambda G: [G['GPP'].T] + [G[v].T for v in ['SM', 'VPD', 'T', 'SSR']]
    rows_sum, rows_exc, ts, percell = [], [], {}, None
    for design in ['C', 'R']:
        if design == 'C':
            F, Fbase, Dw = Fc, Fb, P['cell']
        else:
            F = {v: x.mean(axis=1)[:, None] for v, x in Fc.items()}
            Fbase = {v: x.mean(axis=1)[:, None] for v, x in Fb.items()}
            Dw = P['reg']
        o = mtvlk(*args(F), mode='direct', return_err=True, forward_only=True)
        of = mtvlk(*args(F), mode='fast', forward_only=True)
        T = o['T_fwd'][:, disp]; b = o['b_fwd'][:, disp]; c = o['c_fwd'][:, disp]
        assert np.isfinite(T).all()
        fast_dev = float(np.max(np.abs(of['T_fwd'][:, disp] - T)) / np.max(np.abs(T)))
        idmax = float(np.max(np.abs(T - b * c)))
        err95 = o['err95'].mean(0)[disp]
        Tm, bm, cm = T.mean(0), b.mean(0), c.mean(0)
        # the 2004-2018 record alone: forward values must coincide where they exist; its reverse fill for comparison
        ow = mtvlk(*args(Dw), mode='direct')
        fw = np.isfinite(ow['T_fwd'][0])
        win_dev = float(np.max(np.abs(ow['T_fwd'][:, fw] - T[:, fw])))
        Tw_fill = ow['T_splice'].mean(0)
        fill = np.arange(NM - 1) < ow['cal']
        # anomaly-baseline sensitivity: 1982-2018 calendar climatology
        Tbase = mtvlk(*args(Fbase), mode='direct', forward_only=True)['T_fwd'].mean(0)[disp]
        # exact decompositions over the displayed months (per series, then averaged)
        law, occ = shapley_months(b, c)
        dT = T - T.mean(-1, keepdims=True)
        split_err = float(np.max(np.abs(law + occ - dT)))
        law_m, occ_m, dT_m = law.mean(0), occ.mean(0), dT.mean(0)
        vT = np.var(dT_m)
        lv = pd.DataFrame([logvar(b[i], c[i]) for i in range(len(T))])
        # rolling OLS (80 transitions) on the unfiltered full-record anomalies
        ro = rolling_ols(*args(F), mode='direct')
        Trol, brol, crol = ro['T'].mean(0)[disp], ro['b'].mean(0)[disp], ro['c'].mean(0)[disp]
        # fixed-law nulls (with the same-month response), fitted on 2004-2018, simulated over 1982-2018
        laws = {nm_: fit_null_law(Dw, nonlinear=nl_, same_month=sm_) for nm_, nl_, sm_ in NULLS if nm_ in FIG_NULLS}
        chunk = max(1, int(2e7 // (T.shape[0] * (Nf - 1) * 25)))
        t0 = time.time()
        sims = {nm_: run_null(laws[nm_], nrep, rng, chunk, F=F, clim_rows=(ROW0, ROW0 + NM), disp=disp, forward_only=True)
                for nm_ in laws}
        log(f'{region} {design} (full record, primary): nulls {nrep}x{len(laws)} in {time.time() - t0:.0f}s')
        valid = np.ones(NM - 1, bool)
        E = {}
        for nm_, sm in sims.items():
            for q_, obs, sim in [('T', Tm, sm['T']), ('b', bm, sm['b']), ('c', cm, sm['c']),
                                 ('T_rolling', Trol, sm['T_ols']), ('b_rolling', brol, sm['b_ols'])]:
                rr, lo, hi = _null_row(region, design, nm_, q_, obs, sim, valid, laws[nm_])
                E[(nm_, q_)] = (lo, hi)
                rows_exc.append(rr)
        summ = dict(region=region, design=design,
                    run='forward pass on the full record Jan 1982 - Dec 2018, anomalies vs 2004-2018 calendar climatology; 2004-2018 displayed',
                    n_series=T.shape[0], full_record_months=Nf, months_display=NM - 1,
                    first_month=str(DATES[0].date())[:7], last_month=str(DATES[NM - 2].date())[:7],
                    window_alignment_maxabs=align_dev, fast_vs_direct_rel_dev=fast_dev, T_eq_bc_maxabs=idmax,
                    split_identity_maxabs=split_err,
                    T_mean=float(Tm.mean()), b_mean=float(bm.mean()), c_mean=float(cm.mean()), T_sd=float(Tm.std()),
                    frac_months_T_negative=float((Tm < 0).mean()),
                    var_share_law=float(np.var(law_m) / vT), var_share_occ=float(np.var(occ_m) / vT),
                    var_share_2cov=float(2 * np.cov(law_m, occ_m, ddof=0)[0, 1] / vT),
                    logvar_b_share_mean=float(lv.b_share.mean()), logvar_c_share_mean=float(lv.c_share.mean()),
                    logvar_cov_share_mean=float(lv.cov_share.mean()), logvar_b_share_median=float(lv.b_share.median()),
                    logvar_c_share_median=float(lv.c_share.median()),
                    frac_months_T_gt_err95=float((Tm > err95).mean()),
                    rolling_T_mean=float(Trol.mean()), rolling_T_sd=float(Trol.std()), rolling_b_mean=float(brol.mean()),
                    rolling_c_mean=float(crol.mean()), corr_mtvlk_vs_rolling_T=float(np.corrcoef(Tm, Trol)[0, 1]),
                    corr_mtvlk_vs_rolling_b=float(np.corrcoef(bm, brol)[0, 1]), sd_ratio_mtvlk_to_rolling_T=float(Tm.std() / Trol.std()),
                    sens_w2004_months_with_estimates=int(fw.sum()), sens_w2004_first_month=str(DATES[np.flatnonzero(fw)[0]].date())[:7],
                    sens_w2004_maxabs_diff_common_months=win_dev,
                    sens_w2004_fill_months=int(fill.sum()),
                    sens_w2004_fill_corr_with_primary=float(np.corrcoef(Tw_fill[fill], Tm[fill])[0, 1]),
                    sens_w2004_fill_mean=float(Tw_fill[fill].mean()), primary_mean_fill_months=float(Tm[fill].mean()),
                    sens_baseline1982_T_mean=float(Tbase.mean()), sens_baseline1982_T_sd=float(Tbase.std()),
                    sens_baseline1982_corr_2004_2018=float(np.corrcoef(Tbase, Tm)[0, 1]),
                    sens_baseline1982_corr_common_months=float(np.corrcoef(Tbase[fw], Tm[fw])[0, 1]))
        rows_sum.append(summ)
        tsd = pd.DataFrame(dict(date=DATES[:-1].strftime('%Y-%m'), T=Tm, b=bm, c=cm, law_part=law_m, occ_part=occ_m,
                                T_minus_Tbar=dT_m, err95=err95, T_rolling=Trol, b_rolling=brol, c_rolling=crol,
                                T_baseline1982=Tbase, T_w2004_forward=np.where(fw, ow['T_fwd'].mean(0), np.nan),
                                b_over_mean=bm / bm.mean(), c_over_mean=cm / cm.mean()))
        for nm_ in laws:
            for q_ in ['T', 'b', 'c', 'T_rolling']:
                tsd[f'{q_}_{nm_}_lo'] = E[(nm_, q_)][0]; tsd[f'{q_}_{nm_}_hi'] = E[(nm_, q_)][1]
            tsd[f'b_{nm_}_lo_over_mean'] = E[(nm_, 'b')][0] / bm.mean()
            tsd[f'b_{nm_}_hi_over_mean'] = E[(nm_, 'b')][1] / bm.mean()
        tsd.insert(0, 'design', design); tsd.insert(0, 'region', region)
        ts[design] = tsd
        if design == 'C':
            percell = pd.DataFrame(dict(cell=np.repeat(np.arange(T.shape[0]), NM - 1), date=np.tile(DATES[:-1].strftime('%Y-%m'), T.shape[0]),
                                        T=T.ravel(), b=b.ravel(), c=c.ravel(), law_part=law.ravel(), occ_part=occ.ravel()))
    percell.to_csv(os.path.join(OUT, f"{region.lower()}_mtvlk_percell.csv"), index=False, float_format='%.6g')
    return pd.DataFrame(rows_sum), pd.DataFrame(rows_exc), pd.concat([ts['C'], ts['R']], ignore_index=True)


# =============================================================================== figures
DARK = '#1f1f1d'
LEGKW = dict(loc='lower left', bbox_to_anchor=(-0.02, 1.015), borderaxespad=0.0, frameon=False, fontsize=6.3,
             handlelength=1.3, handletextpad=0.4, columnspacing=0.9)


def _terc_ticks(reg, design='R'):
    r = reg.query(f"design=='{design}'")
    return [f"{nm}\nn={int(n)}" for nm, n in zip(['low SM', 'mid SM', 'high SM'], r.n)]


def panel_occ(ax, occ):
    o = occ.query("design=='R'")
    ax.set_axisbelow(True)
    x = np.arange(len(o)); bottom = np.zeros(len(o))
    for r, col, lab in zip(REG3, [fs.COL['dry'], fs.COL['mid'], fs.COL['wet']], ['low SM', 'mid SM', 'high SM']):
        v = o[f'frac_{r}'].to_numpy()
        ax.bar(x, v, bottom=bottom, color=col, width=0.62, label=lab, edgecolor='white', linewidth=0.4)
        bottom += v
    ax.set_xticks(x); ax.set_xticklabels([b.replace('-', '–\n') for b in o.block])
    ax.set_ylim(0, 1); ax.set_ylabel('fraction of months'); ax.grid(axis='x', visible=False)
    ax.legend(ncol=3, **{**LEGKW, 'handlelength': 0.9, 'columnspacing': 0.7})


def panel_b(ax, reg, pooled):
    g = reg.query("target=='GPP' and source=='SM'")
    cols = [fs.COL['dry'], fs.COL['mid'], fs.COL['wet']]
    for design, dx, filled in [('R', -0.12, True), ('C', 0.12, False)]:
        r = g.query(f"design=='{design}'")
        for i, (_, row) in enumerate(r.iterrows()):
            ax.errorbar(i + dx, row.b, yerr=[[row.b - row.b_lo], [row.b_hi - row.b]], fmt='o', color=cols[i],
                        mfc=cols[i] if filled else 'white', mew=1.0, ms=4.2, capsize=2, lw=0.9)
        pb = pooled.query(f"design=='{design}' and target=='GPP' and source=='SM'").b.iloc[0]
        ax.axhline(pb, color=fs.GREY, lw=0.8, ls='--' if design == 'R' else ':')
    ax.axhline(0, color=fs.LIGHT, lw=0.6, zorder=0)
    ax.set_xticks(range(3)); ax.set_xticklabels(_terc_ticks(g))
    ax.set_xlim(-0.5, 2.5); ax.grid(axis='x', visible=False)
    ax.set_ylabel('$b_r$ (SD month$^{-1}$ per SD)')
    h = [Line2D([], [], marker='o', color=fs.GREY, mfc=fs.GREY, ls='none', ms=4), Line2D([], [], marker='o', color=fs.GREY, mfc='white', ls='none', ms=4),
         Line2D([], [], color=fs.GREY, ls='--', lw=0.8), Line2D([], [], color=fs.GREY, ls=':', lw=0.8)]
    ax.legend(h, ['regional', 'cells', 'pooled, regional', 'pooled, cells'], ncol=2, **LEGKW)


def panel_grid(fig, ax, jq):
    M = np.zeros((4, 4)); Cn = np.zeros((4, 4))
    for _, r in jq.iterrows():
        i = int(r.SM_quartile[1]) - 1; k = int(r.VPD_quartile[1]) - 1
        M[k, i] = r.n_relax; Cn[k, i] = r.transitions
    Mm = np.ma.masked_where(Cn == 0, M)
    im = ax.pcolormesh(np.arange(5), np.arange(5), Mm, cmap=fs.SEQ, vmin=0, vmax=max(M.max(), 1), edgecolors='white', linewidth=0.6)
    for k in range(4):
        for i in range(4):
            if Cn[k, i] == 0:
                ax.add_patch(plt.Rectangle((i, k), 1, 1, fill=False, hatch='////', edgecolor=fs.LIGHT, lw=0))
    ax.set_xlim(0, 4); ax.set_ylim(0, 4)
    ax.set_xticks(np.arange(4) + 0.5); ax.set_xticklabels(['Q1\ndry', 'Q2', 'Q3', 'Q4\nwet'])
    ax.set_yticks(np.arange(4) + 0.5); ax.set_yticklabels(['Q1\nmoist', 'Q2', 'Q3', 'Q4\ndry'])
    ax.set_xlabel('SM anomaly quartile'); ax.set_ylabel('VPD anomaly quartile')
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.07, pad=0.04)
    cb.set_label('$n_{relax}$ = transitions × h', fontsize=7); cb.ax.tick_params(labelsize=6.5); cb.outline.set_linewidth(0.4)
    return cb


def panel_wb(ax, wb):
    g = wb.query("target=='GPP'")
    order = [('SM', 'R'), ('SM', 'C'), ('VPD', 'R'), ('VPD', 'C')]
    ax.set_axisbelow(True)
    lo = 0.0
    for x, (s_, d) in enumerate(order):
        r = g.query(f"source=='{s_}' and design=='{d}'").iloc[0]
        pos = neg = 0.0
        for v, col in [(r.within_share, fs.COL['within']), (r.between_share, fs.COL['between'])]:
            if v >= 0:
                ax.bar(x, v, bottom=pos, color=col, width=0.62); pos += v
            else:
                ax.bar(x, v, bottom=neg, color=col, width=0.62); neg += v
        # CI of the between share, drawn at the within/between boundary (boundary = 1 - between share)
        if r.within_share >= 0 and r.between_share >= 0:
            ax.errorbar(x, r.within_share, yerr=[[r.between_share_hi - r.between_share], [r.between_share - r.between_share_lo]],
                        fmt='none', ecolor=DARK, elinewidth=0.7, capsize=1.8)
        lo = min(lo, neg)
    ax.axhline(0, color=fs.GREY, lw=0.5)
    ax.set_xticks(range(4)); ax.set_xticklabels([f'{s_}\n{"regional" if d == "R" else "cells"}' for s_, d in order], fontsize=6.5)
    ax.set_ylabel('share of Cov(source, GPP)'); ax.grid(axis='x', visible=False)
    ax.set_ylim(min(lo, 0) - 0.02, 1.0)
    h = [Patch(color=fs.COL['within']), Patch(color=fs.COL['between'])]
    ax.legend(h, ['within-regime', 'between-regime'], ncol=2, **{**LEGKW, 'handlelength': 1.0})


def _date_axis(ax):
    ax.set_xlim(pd.Timestamp('2004-01-01'), pd.Timestamp('2019-01-01'))
    ax.xaxis.set_major_locator(matplotlib.dates.YearLocator(4, month=1, day=1))
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter('%Y'))
    ax.xaxis.set_minor_locator(matplotlib.dates.YearLocator(1))


def panel_T(ax, ts, nl=True):
    d = pd.to_datetime(ts.date)
    L, H = FIG_NULLS
    ax.fill_between(d, ts[f'T_{L}_lo'], ts[f'T_{L}_hi'], color=fs.COL['null'], alpha=0.8, lw=0)
    if nl:
        ax.plot(d, ts[f'T_{H}_lo'], color=fs.C[3], lw=0.8); ax.plot(d, ts[f'T_{H}_hi'], color=fs.C[3], lw=0.8)
    ax.plot(d, ts['T'], color=DARK, lw=1.1)
    ax.axhline(0, color=fs.GREY, lw=0.4)
    _date_axis(ax)
    ax.set_ylabel('$T_t$ SM→GPP (month$^{-1}$)')


def panel_bc(ax, ts):
    """b_t and c_t divided by their 2004-2018 time means, with the fixed-linear-law band for b_t."""
    d = pd.to_datetime(ts.date)
    L = FIG_NULLS[0]
    bm, cm = ts['b'].mean(), ts['c'].mean()
    ax.fill_between(d, ts[f'b_{L}_lo'] / bm, ts[f'b_{L}_hi'] / bm, color=fs.COL['null'], alpha=0.8, lw=0)
    ax.plot(d, ts['b'] / bm, color=fs.COL['law'], lw=1.1)
    ax.plot(d, ts['c'] / cm, color=fs.COL['occ'], lw=1.1)
    ax.axhline(1, color=fs.GREY, lw=0.4); ax.axhline(0, color=fs.GREY, lw=0.4, ls=':')
    _date_axis(ax)
    ax.set_ylabel('ratio to time mean')


def _tv_handles(with_bc=True):
    h = [Line2D([], [], color=DARK, lw=1.1), Patch(color=fs.COL['null'], alpha=0.8), Line2D([], [], color=fs.C[3], lw=0.8)]
    l = ['time-varying LKIF (MtvLK), cell mean', 'fixed linear response, 2.5–97.5%', 'fixed two-hinge response, 2.5–97.5%']
    if with_bc:
        h += [Line2D([], [], color=fs.COL['law'], lw=1.1), Line2D([], [], color=fs.COL['occ'], lw=1.1)]
        l += [r'$b_t$ / mean', r'$c_t$ / mean']
    return h, l


def figure_china(res, tsC):
    fs.setup()
    fig, ax = plt.subplots(2, 3, figsize=(fs.W2, 5.4))
    panel_occ(ax[0, 0], res['occupancy'])
    panel_b(ax[0, 1], res['regimes'], res['pooled'])
    panel_grid(fig, ax[0, 2], res['joint_quartiles'])
    panel_wb(ax[1, 0], res['within_between'])
    t = tsC.query("design=='C'")
    panel_T(ax[1, 1], t)
    panel_bc(ax[1, 2], t)
    fig.subplots_adjust(left=0.085, right=0.965, top=0.915, bottom=0.155, wspace=0.62, hspace=0.6)
    for a_, l_ in zip(ax.ravel(), 'abcdef'):
        fs.panel_label(a_, l_, x=-0.33, y=1.03)
    h, l = _tv_handles()
    order = [0, 3, 1, 4, 2]                                     # row-major reading with ncol=3: curve and nulls, then factors
    fs.fig_legend(fig, [h[i] for i in order], [l[i] for i in order], ncol=3, y=0.06, fontsize=6.5)
    fs.save(fig, 'fig_china', FIG)
    plt.close(fig)


def figure_amazon(res, tsA):
    fs.setup()
    fig, ax = plt.subplots(1, 3, figsize=(fs.W2, 2.9))
    panel_occ(ax[0], res['occupancy'])
    panel_b(ax[1], res['regimes'], res['pooled'])
    t = tsA.query("design=='C'")
    panel_T(ax[2], t)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.83, bottom=0.3, wspace=0.62)
    for a_, l_ in zip(ax, 'abc'):
        fs.panel_label(a_, l_, x=-0.33, y=1.03)
    h, l = _tv_handles(with_bc=False)
    fs.fig_legend(fig, h, l, ncol=3, y=0.12, fontsize=6.5)
    fs.save(fig, 'figA2_amazon', FIG)
    plt.close(fig)


# =============================================================================== summary
def _f(x, d=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return 'n/a'
    try:
        x = float(x)
    except (TypeError, ValueError):
        return str(x)
    if not np.isfinite(x):
        return 'n/a'
    if x != 0 and (abs(x) < 10 ** (-d) or abs(x) >= 1e4):
        return f'{x:.{max(d - 1, 1)}e}'
    return f'{x:.{d}f}'


def _ci(lo, hi, d=3):
    return f'[{_f(lo, d)}, {_f(hi, d)}]'


def _p(x):
    x = float(x)
    return f'{x:.2g}' if x >= 1e-3 else f'{x:.1e}'


def write_summary(runtime=None):
    """Build out/china_summary.md exclusively from the CSV outputs."""
    rd = lambda n: pd.read_csv(os.path.join(OUT, n))
    meta = json.load(open(os.path.join(OUT, 'china_run_meta.json')))
    runtime = meta['runtime_s'] if runtime is None else runtime
    L = []
    A = L.append
    A('# Southeast China (and Amazon comparison): regime-resolved linear LKIF and the time-varying MtvLK estimator\n')
    A(f"Generated by `code/china_regime.py` ({'QUICK test run' if meta['quick'] else 'full run'}): year-block bootstrap B = {meta['B_BOOT']} (seed 0), "
      f"fixed-law null realisations {meta['N_NULL']} (China) / {meta['N_NULL_AMZ']} (Amazon) per law, runtime {runtime / 60:.1f} min. "
      "Every number below is read back from the CSV files in `out/` (named in each section).\n")
    # ------------------------------------------------------------------ 1 audit
    au = rd('china_audit.csv'); aa = rd('amazon_audit.csv')
    A('## 1. Data audit (`china_audit.csv`, `amazon_audit.csv`)\n')
    al = au[au.check.str.contains('==', regex=False)]
    A('- **Alignment check (China).** For each climate variable, rows 0:444 of the GPP file equal rows 12:456 of the LAI file: ' +
      '; '.join(f"{r.check.split(':')[0]} exact = {bool(r.exact_equal)}, max |diff| = {_f(r.max_abs_diff, 3)} (at offset 0 instead: {_f(r.max_abs_diff_offset0, 3)})" for r in al.itertuples()) +
      f". The LAI-file climate arrays have calendar-month means of zero over all 456 rows (max |mean| = {_f(al.max_abs_calendar_mean_LAI_file_1981_2018.max(), 3)}), i.e. they are anomalies relative to 1981-2018. "
      "LAI rows 12:456 therefore align with GPP rows 0:444; the primary window is GPP rows 264:444 and LAI rows 276:456 (Jan 2004 - Dec 2018, 180 months, 179 adjacent-month transitions).")
    ph = au[au.check.str.contains('minimum month')].iloc[0]
    A(f"- Calendar sanity check (row 264 = January 2004): raw regional GPP has its climatological minimum in month {int(ph.gpp_min_month)} and maximum in month {int(ph.gpp_max_month)}; LAI minimum {int(ph.lai_min_month)}, maximum {int(ph.lai_max_month)} - consistent with a January start.")
    nc = au[au.check.str.contains('cells complete')].iloc[0]
    a0 = aa.iloc[0]; a1 = aa.iloc[1]
    A(f"- Cells: China {int(nc.n_cells)} of {int(nc.n_cells_supplied)} complete in all six variables over 2004-2018. Amazon: the all-NaN LAI columns are exactly [357, 358, 378, 379] ({bool(a0.exact_equal)}); dropped from every Amazon variable, leaving {int(a0.n_cells)} of {int(a0.n_cells_supplied)} cells.")
    A(f"- The Amazon climate fields are supplied as **raw values, not anomalies** (calendar-mean SM ranges {_f(a1.sm_clim_min, 3)}-{_f(a1.sm_clim_max, 3)} m3 m-3, minimum in month {int(a1.sm_min_month)}); only the China climate fields are pre-computed anomalies. All variables in both regions are converted to anomalies by subtracting their 2004-2018 calendar-month mean per cell, so this does not affect the analysis.")
    sc = pd.concat([au.dropna(subset=['scale_regional_sd']), aa.dropna(subset=['scale_regional_sd'])])
    A('- Units: every variable is divided by ONE constant, the standard deviation of its regional-mean 2004-2018 anomaly (same constant in the regional and the cell design, so b is in the same units in both; T is invariant). Constants (physical units as stored): ' +
      '; '.join(f"{r.region} {r.variable} {_f(r.scale_regional_sd, 4)}" for r in sc.itertuples()) + '. GPP storage units are unknown; b is reported in SD(target) per month per SD(source).')
    npc = pd.read_csv(os.path.join(OUT, 'china_pooled.csv')).query("design=='C'").n.iloc[0]
    A(f'- Designs: (R) regional equal-weight mean series ({NM - 1} transitions); (C) all cells stacked (China {int(npc)} cell-transitions), SEs cluster-robust by year of the start month (15 clusters), CIs from a year-block bootstrap resampling whole years with all cells. Regime labels: terciles of the source anomaly at t, thresholds fixed over 2004-2018 (per cell in design C). Cells share weather and are not replicates; n_relax is also given per cell.\n')
    # ------------------------------------------------------------------ 2 pooled
    po = rd('china_pooled.csv')
    A('## 2. Pooled fits, China (`china_pooled.csv`)\n')
    A('| pair | design | n | a | tau (mo) | h | n_relax (per cell) | rho = 1+a | phi (source lag-1) | resid lag-1 | b [95% CI] (cluster SE) | c [95% CI] | T [95% CI] (month^-1) |')
    A('|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    for r in po.itertuples():
        A(f"| {r.source}->{r.target} | {r.design} | {int(r.n)} | {_f(r.a)} | {_f(r.tau, 2)} | {_f(r.h)} | {_f(r.n_relax, 0)} ({_f(r.n_relax_per_cell, 1)}) | {_f(r.rho)} | {_f(r.phi)} | {_f(r.resid_lag1, 2)} | "
          f"{_f(r.b)} {_ci(r.b_lo, r.b_hi)} ({_f(r.se_b)}) | {_f(r.c)} {_ci(r.c_lo, r.c_hi)} | {_f(r.T, 4)} {_ci(r.T_lo, r.T_hi, 4)} |")
    A('\nControls: SM->target uses VPD, T, SSR; VPD->target uses SM, T, SSR (the same regression, so a, h and n_relax are shared).\n')
    # ------------------------------------------------------------------ 3 regimes
    rg = rd('china_regimes.csv'); te = rd('china_tests.csv'); wb = rd('china_within_between.csv')
    A('## 3. Regime-resolved SM -> GPP | VPD, T, SSR, China (`china_regimes.csv`, `china_tests.csv`, `china_within_between.csv`)\n')
    A('| design | SM tercile | n | a | tau | phi | b [95% CI] | c [95% CI] | T [95% CI] | n_relax (per cell) | resid lag-1 |')
    A('|---|---|---|---|---|---|---|---|---|---|---|')
    for r in rg.query("target=='GPP' and source=='SM'").itertuples():
        A(f"| {r.design} | {r.regime} | {int(r.n)} | {_f(r.a)} | {_f(r.tau, 2)} | {_f(r.phi)} | {_f(r.b)} {_ci(r.b_lo, r.b_hi)} | {_f(r.c)} {_ci(r.c_lo, r.c_hi)} | {_f(r.T, 4)} {_ci(r.T_lo, r.T_hi, 4)} | {_f(r.n_relax, 0)} ({_f(r.n_relax_per_cell, 1)}) | {_f(r.resid_lag1, 2)} |")
    A('')
    for d in ['R', 'C']:
        t = te.query(f"design=='{d}' and target=='GPP' and source=='SM'").iloc[0]
        A(f"- **{d}:** H_law (all three b_r equal), cluster-robust Wald chi2({int(t.H_law_df)}) = {_f(t.H_law_wald, 2)}, p = {_p(t.H_law_p_chi2)} (F({int(t.H_law_df)}, {int(t.G_clusters) - 1}) version p = {_p(t.H_law_p_F)}). "
          f"Ratio b_low/b_high = {_f(t.ratio_b_low_high, 2)} {_ci(t.ratio_b_lo, t.ratio_b_hi, 2)}; T_low/T_high = {_f(t.ratio_T_low_high, 2)} {_ci(t.ratio_T_lo, t.ratio_T_hi, 2)}. "
          f"Shapley split of T_low - T_high = {_f(t.dT_low_minus_high, 4)} {_ci(t.dT_lo, t.dT_hi, 4)}: law part c_bar*db = {_f(t.law, 4)} {_ci(t.law_lo, t.law_hi, 4)}, occupancy part b_bar*dc = {_f(t.occ, 4)} {_ci(t.occ_lo, t.occ_hi, 4)}. "
          f"Mixture sum_r pi_r T_r = {_f(t.T_mixture, 4)} {_ci(t.mix_lo, t.mix_hi, 4)} vs pooled T = {_f(t.T_pooled, 4)} (difference {_f(t.mix_minus_pooled, 4)} {_ci(t.mix_minus_pooled_lo, t.mix_minus_pooled_hi, 4)}). "
          f"Within/between split of Cov(SM, GPP) over SM terciles: between share {_f(t.between_share, 2)} {_ci(t.between_share_lo, t.between_share_hi, 2)}.")
    A('- Ratios are reported as requested but are uninformative whenever the denominator coefficient is close to zero relative to its interval; the Shapley parts (with intervals) are the reportable quantities.')
    A('\nSecondary pairs (tables only):\n')
    A('| pair | design | b_low | b_mid | b_high | H_law p (chi2 / F) | T_low - T_high = law + occ | mixture vs pooled T | between share [CI] |')
    A('|---|---|---|---|---|---|---|---|---|')
    for t in te.query("not (target=='GPP' and source=='SM')").itertuples():
        A(f"| {t.source}->{t.target} ({t.source} terciles) | {t.design} | {_f(t.b_low)} | {_f(t.b_mid)} | {_f(t.b_high)} | {_p(t.H_law_p_chi2)} / {_p(t.H_law_p_F)} | {_f(t.dT_low_minus_high, 4)} = {_f(t.law, 4)} + {_f(t.occ, 4)} | {_f(t.T_mixture, 4)} vs {_f(t.T_pooled, 4)} | {_f(t.between_share, 2)} {_ci(t.between_share_lo, t.between_share_hi, 2)} |")
    A('\nRegime tables for the secondary pairs are in `china_regimes.csv` (VPD->GPP and VPD->LAI use VPD terciles; "low" = low VPD = moist air).\n')
    # ------------------------------------------------------------------ 4 persistence
    pe = rd('china_persistence.csv')
    A('## 4. Persistence-contrast check, b = k (phi - rho) (`china_persistence.csv`)\n')
    A('k: same-month regression GPP_t on [1, SM_t, VPD_t, T_t, SSR_t]. phi: lag-1 autocorrelation of the source; phi_s: AR(1) slope of X_{t+1} on X_t (what the identity uses; equal to phi in the pooled series, but unbiased under selection on X_t inside a tercile). rho = 1 + a from the increment regression. Prediction k(phi_s - rho); "VAR" uses the full four-source VAR(1) matrix Phi: b = Phi\'k - rho k. Regimes: SM terciles for SM, VPD terciles for VPD.\n')
    A('| source | design | regime | n | k [CI] | phi | phi_s | rho | k(phi_s - rho) [CI] | VAR pred | fitted b [CI] | b - pred [CI] | sign(b) = sign(k) |')
    A('|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    for r in pe.itertuples():
        A(f"| {r.source} | {r.design} | {r.regime} | {int(r.n)} | {_f(r.k)} {_ci(r.k_lo, r.k_hi)} | {_f(r.phi)} | {_f(r.phi_slope)} | {_f(r.rho)} | {_f(r.pred)} {_ci(r.pred_lo, r.pred_hi)} | {_f(r.pred_VAR)} | {_f(r.b)} {_ci(r.b_lo, r.b_hi)} | {_ci(r.b_minus_pred_lo, r.b_minus_pred_hi)} | {bool(r.sign_b_equals_sign_k)} |")
    A('')
    # ------------------------------------------------------------------ 5 joint quartiles
    jq = rd('china_joint_quartiles.csv')
    A('## 5. Joint SM x VPD quartile grid (regional series; the source paper\'s Fig. 3 binning) (`china_joint_quartiles.csv`)\n')
    A(f"- Transitions per cell (179 in total, 16 cells): min {int(jq.transitions.min())}, max {int(jq.transitions.max())}, median {_f(jq.transitions.median(), 1)}; empty cells: {int((jq.transitions == 0).sum())} "
      f"({', '.join(f'SM {r.SM_quartile} x VPD {r.VPD_quartile}' for r in jq.query('transitions == 0').itertuples())}).")
    A(f"- n_relax per cell = transitions x h with the pooled regional h = {_f(jq.h_pooled.iloc[0])}: range {_f(jq.n_relax.min(), 1)}-{_f(jq.n_relax.max(), 1)}; cells with n_relax < 5: {int((jq.n_relax < 5).sum())} of 16 (including the empty ones); cells with n_relax >= 10: {int((jq.n_relax >= 10).sum())}.")
    A('- Grid (rows VPD Q4 (dry air) to Q1, columns SM Q1 (dry) to Q4; transitions):\n')
    A('| VPD \\ SM | Q1 | Q2 | Q3 | Q4 |'); A('|---|---|---|---|---|')
    for vq in ['Q4', 'Q3', 'Q2', 'Q1']:
        A(f"| {vq} | " + ' | '.join(str(int(jq.query(f"SM_quartile=='{sq}' and VPD_quartile=='{vq}'").transitions.iloc[0])) for sq in ['Q1', 'Q2', 'Q3', 'Q4']) + ' |')
    A('')
    # ------------------------------------------------------------------ 6 occupancy
    oc = rd('china_occupancy.csv')
    A('## 6. SM-tercile occupancy by 5-year block (fixed 2004-2018 thresholds) (`china_occupancy.csv`)\n')
    A('| design | block | low SM | mid SM | high SM | mean SM anomaly (SD) |'); A('|---|---|---|---|---|---|')
    for r in oc.itertuples():
        A(f"| {r.design} | {r.block} | {_f(r.frac_low, 2)} | {_f(r.frac_mid, 2)} | {_f(r.frac_high, 2)} | {_f(r.mean_SM_anom, 2)} |")
    A('')
    # ------------------------------------------------------------------ 7 period
    pr = rd('china_period.csv'); pp = rd('china_period_pooled.csv')
    A('## 7. Period contrast 2004-2010 vs 2011-2018 (stationary within each period) (`china_period.csv`, `china_period_pooled.csv`)\n')
    A('| pair | design | tercile | b early (SE) | b late (SE) | late - early (SE) | z | p |'); A('|---|---|---|---|---|---|---|---|')
    for (src, d), g in pr.groupby(['source', 'design'], sort=False):
        for reg_ in REG3:
            e = g.query(f"period=='2004-2010' and regime=='{reg_}'").iloc[0]; l = g.query(f"period=='2011-2018' and regime=='{reg_}'").iloc[0]
            c = g.query(f"period=='late-early' and regime=='{reg_}'").iloc[0]
            A(f"| {src}->GPP | {d} | {reg_} (n {int(e.n)}/{int(l.n)}) | {_f(e.b)} ({_f(e.se_b)}) | {_f(l.b)} ({_f(l.se_b)}) | {_f(c.b)} ({_f(c.se_b)}) | {_f(c.z, 2)} | {_p(c.p)} |")
    A('')
    for (src, d), g in pp.groupby(['source', 'design'], sort=False):
        e = g.query("period=='2004-2010'").iloc[0]; l = g.query("period=='2011-2018'").iloc[0]; c = g.query("period=='late-early'").iloc[0]
        A(f"- {src}->GPP, {d}: pooled b early {_f(e.b)} {_ci(e.b_lo, e.b_hi)}, late {_f(l.b)} {_ci(l.b_lo, l.b_hi)}; c early {_f(e.c)}, late {_f(l.c)}; T early {_f(e['T'], 4)} {_ci(e.T_lo, e.T_hi, 4)}, late {_f(l['T'], 4)} {_ci(l.T_lo, l.T_hi, 4)}. "
          f"T_late - T_early = {_f(c['T'], 4)} {_ci(c.T_lo, c.T_hi, 4)} = law {_f(c.law, 4)} {_ci(c.law_lo, c.law_hi, 4)} + occupancy {_f(c.occ, 4)} {_ci(c.occ_lo, c.occ_hi, 4)}. "
          f"Wald test that all three tercile b are unchanged: chi2(3) = {_f(c.wald_terciles_equal_across_periods, 2)}, p = {_p(c.wald_p_chi2)} (F version p = {_p(c.wald_p_F)}). Period n_relax: {_f(e.n_relax, 0)} / {_f(l.n_relax, 0)}; tau {_f(e.tau, 2)} / {_f(l.tau, 2)} months. "
          f"Persistence contrast early / late: k {_f(e.k)} / {_f(l.k)}, phi_s({src}) {_f(e.phi_slope)} / {_f(l.phi_slope)}, rho {_f(e.rho)} / {_f(l.rho)}, k(phi_s - rho) {_f(e.pred)} / {_f(l.pred)} vs fitted b {_f(e.b)} / {_f(l.b)}.")
    A('\nStratified year-block bootstrap within each period (7 and 8 years); SEs cluster-robust by year (7 and 8 clusters, fewer than the 18 regime-by-period coefficients, so the chi2 p-values are anti-conservative; the F version is the more honest of the two).\n')
    # ------------------------------------------------------------------ 8 MtvLK verification
    ve = rd('china_mtvlk_verification.csv')
    A('## 8. Time-varying LKIF (MtvLK; Zhou et al., 2024): estimator, port and verification (`china_mtvlk_verification.csv`, `china_mtvlk_toymodel1.csv`)\n')
    A(f"- **Estimator.** At each month, the window covariance over the preceding NN = {NN} months of the series minus their trailing {MALEN}-month mean enters Liang's formula, so T_t = b_t c_t with both factors window estimates: "
      "b_t is the coefficient of the source in the regression of the filtered target increment on the filtered lagged states (target, source, conditioners), and c_t = Cov_w(target, source) / Var_w(target). "
      f"Settings as in the released application scripts: MAlen = {MALEN}, NN = {NN}, unweighted moving average, np = 1; an estimate at month t uses the {NN + MALEN - 1} months up to t. "
      "The Kalman-filter state estimate computed alongside in the reference code does not enter T_t, which depends only on the window covariances.")
    oc_ = ve[ve.test.str.startswith('octave vs port', na=False)]
    if len(oc_):
        rt = ve[ve.test == 'octave runtime (s)'].iloc[0]
        qT = oc_[oc_.quantity == 'T (returned T21zheng)']
        qE = oc_[oc_.quantity.str.startswith('err')]
        A(f"- **Port.** The Python port was run against the reference MATLAB code in {rt.quantity} on {oc_.test.nunique()} series (three China cells, the regional series, a white-noise three-variable series): "
          f"max relative difference {_f(qT.rel_diff.max(), 2)} for T_t and {_f(qE.rel_diff.max(), 2)} for the error band, missing-value patterns identical ({bool(qT.nan_pattern_identical.all() and qE.nan_pattern_identical.all())}). "
          "The port contains no Kalman filter, which confirms the previous statement numerically.")
    else:
        A('- Comparison with the reference code not run in this pass (Octave unavailable or QUICK mode).')
    sy = ve[ve.test.str.startswith('stationary', na=False)]
    for r in sy.itertuples():
        A(f"- Synthetic {r.test}: Y_(t+1) - Y_t = {_f(r.a_true, 1)} Y_t + {_f(r.b_true, 1)} X_t + e, X AR(1) phi = {_f(r.phi, 1)}; population c = {_f(r.c_pop, 3)}, T = {_f(r.T_pop, 4)}. "
          f"MtvLK median b_t = {_f(r.mtvlk_b_median, 3)} (5-95%: {_f(r.mtvlk_b_p05, 3)} to {_f(r.mtvlk_b_p95, 3)}), median c_t = {_f(r.mtvlk_c_median, 3)}, median T_t = {_f(r.mtvlk_T_median, 4)} (mean {_f(r.mtvlk_T_mean, 4)}); "
          f"80-month rolling OLS: b {_f(r.rolling_b_median, 3)}, c {_f(r.rolling_c_median, 3)}, T {_f(r.rolling_T_median, 4)}; whole-record OLS b {_f(r.wholerecord_b_median, 3)}, T {_f(r.wholerecord_T_median, 4)}. max |T_t - b_t c_t| = {_f(r.T_minus_bc_maxabs, 2)}. "
          "b_t is nearly unbiased; the high-pass shrinks c_t, hence T_t.")
    ty = ve[ve.test.str.startswith('toy', na=False)].iloc[0]
    A(f"- {ty.test}: x3 <- x2 coupling ramps 0 -> 0.5 -> 0 over t = 500-1500; MtvLK with MAlen 10, NN 290 as in `multiLK_toymodel1.m`. The realisation-mean T_2->3|1 peaks at {_f(ty.mtvlk_peak_T, 3)} at t = {int(ty.mtvlk_peak_t)}; "
      f"the analytic stationary flow a_32 C_32/C_33 peaks at {_f(ty.analytic_peak_T, 3)} (t = {int(ty.analytic_peak_t)}), its trailing-290 average at {_f(ty.analytic_trailing290_peak_T, 3)} (t = {int(ty.analytic_trailing290_peak_t)}); "
      f"correlation of the MtvLK mean curve with the trailing analytic curve {_f(ty.corr_mtvlk_vs_trailing_analytic, 3)}, peak ratio {_f(ty.ratio_peak_mtvlk_to_trailing_analytic, 2)}; mean T at t = 400-500 {_f(ty.mtvlk_mean_T_t400_500, 4)} and at t = 1850-1999 {_f(ty.mtvlk_mean_T_t1850_1999, 4)}. "
      "Sign, timing (a trailing-window lag) and order of magnitude are consistent with the released toy-model plotting script (y-axis labels 0-0.08); the high-pass filter shrinks the level relative to the analytic flow.")
    # ------------------------------------------------------------------ 9 MtvLK application
    ms = rd('china_mtvlk_summary.csv'); ex = rd('china_mtvlk_null_exceedance.csv')
    mw = rd('china_mtvlk_w2004_summary.csv'); exw = rd('china_mtvlk_w2004_null_exceedance.csv')
    c = ms.query("design=='C'").iloc[0]; r_ = ms.query("design=='R'").iloc[0]
    A('\n## 9. Time-varying LKIF for Southeast China, SM -> GPP | VPD, T, SSR (`china_mtvlk_summary.csv`, `china_mtvlk_null_exceedance.csv`, `china_mtvlk_timeseries.csv`, `china_mtvlk_percell.csv`)\n')
    A(f"- **Design.** Forward pass on the full aligned record (Jan 1982 - Dec 2018, {int(c.full_record_months)} months) with anomalies relative to the 2004-2018 calendar-month climatology of each cell (identical to the stationary-analysis anomalies over 2004-2018: max |difference| {_f(c.window_alignment_maxabs, 2)}); "
      f"per cell and averaged over cells (C, {int(c.n_series)} cells) and on the regional-mean series (R); {int(c.months_display)} months displayed, {c.first_month} to {c.last_month} (month t = lagged state of the increment t -> t+1).")
    A(f"- Checks: max |T_t - b_t c_t| = {_f(c.T_eq_bc_maxabs, 2)} (cells), {_f(r_.T_eq_bc_maxabs, 2)} (regional); exact split identity error {_f(c.split_identity_maxabs, 2)}; cumulative-sum vs direct window covariances, max relative deviation {_f(c.fast_vs_direct_rel_dev, 2)}.")
    for d, x in [('Cells (averaged)', c), ('Regional series', r_)]:
        A(f"- **{d}:** time-mean T_t = {_f(x.T_mean, 4)} month^-1, b_t = {_f(x.b_mean, 3)}, c_t = {_f(x.c_mean, 3)}; SD of T_t over time {_f(x.T_sd, 4)}; T_t < 0 in {_f(100 * x.frac_months_T_negative, 0)}% of months. "
          f"Split of T_t - T_bar into law c_bar-avg*db_t and occupancy b_bar-avg*dc_t (per series, then averaged): variance shares law {_f(x.var_share_law, 2)}, occupancy {_f(x.var_share_occ, 2)}, 2Cov {_f(x.var_share_2cov, 2)}. "
          f"Var(log|T_t|) = Var(log|b_t|) + Var(log|c_t|) + 2Cov: shares {_f(x.logvar_b_share_mean, 2)} / {_f(x.logvar_c_share_mean, 2)} / {_f(x.logvar_cov_share_mean, 2)} (mean over series; median b share {_f(x.logvar_b_share_median, 2)}). "
          f"Released error-band criterion (mean T_t > mean err95): met in {_f(100 * x.frac_months_T_gt_err95, 0)}% of months.")
    A('\n**Fixed-law nulls.** One law fitted on 2004-2018 (the stationary window) - linear, or with SM through a continuous two-hinge function (knots at the 2004-2018 SM terciles) - including a fixed same-month forcing response (SM, VPD, T, SSR at t+1); '
      'synthetic GPP generated recursively along the observed 1982-2018 forcing paths, residual fields drawn by a 12-month moving-block bootstrap from the 2004-2018 fit (whole spatial fields, so spatial correlation is kept); '
      'the same calendar centring, estimator and cell averaging; 2004-2018 displayed.\n')
    A('| design | null | T: outside / p | b: outside / p | c: outside / p | T time-mean obs vs null median | b time-mean obs vs null median | T SD obs vs null median |')
    A('|---|---|---|---|---|---|---|---|')
    for (d, nm_), g in ex.groupby(['design', 'null'], sort=False):
        T_ = g.query("quantity=='T'").iloc[0]; b_ = g.query("quantity=='b'").iloc[0]; c_ = g.query("quantity=='c'").iloc[0]
        A(f"| {d} | {nm_.replace('_sm', '')} | {_f(T_.frac_outside, 2)} / {_f(T_.p_value, 2)} | {_f(b_.frac_outside, 2)} / {_f(b_.p_value, 2)} | {_f(c_.frac_outside, 2)} / {_f(c_.p_value, 2)} | "
          f"{_f(T_.obs_time_mean, 4)} vs {_f(T_.null_median_time_mean, 4)} | {_f(b_.obs_time_mean, 3)} vs {_f(b_.null_median_time_mean, 3)} | {_f(T_.obs_time_sd, 4)} vs {_f(T_.null_median_time_sd, 4)} |")
    A(f"\n\"outside\" = fraction of the {int(ex.months.iloc[0])} displayed months in which the observed curve lies outside the pointwise 2.5-97.5% band; p = fraction of null realisations whose own outside-fraction is at least the observed one (a calibrated global test; pointwise exceedances are serially dependent). "
      "Law coefficients and residual statistics are in the CSV. A curve inside the band is consistent with a fixed law traversed along the observed trajectory; it does not prove that the law is fixed.\n")
    rl = ex.query("quantity=='T_rolling'")
    A(f"- **Rolling OLS** (trailing 80 transitions, unfiltered anomalies, same record and months): cells corr(T) = {_f(c.corr_mtvlk_vs_rolling_T, 2)}, corr(b) = {_f(c.corr_mtvlk_vs_rolling_b, 2)}; time-mean T {_f(c.T_mean, 4)} (MtvLK) vs {_f(c.rolling_T_mean, 4)} (rolling); SD ratio MtvLK/rolling {_f(c.sd_ratio_mtvlk_to_rolling_T, 2)}; "
      f"time-mean b {_f(c.b_mean, 3)} vs {_f(c.rolling_b_mean, 3)}, c {_f(c.c_mean, 3)} vs {_f(c.rolling_c_mean, 3)}. Regional: corr(T) = {_f(r_.corr_mtvlk_vs_rolling_T, 2)}, b {_f(r_.b_mean, 3)} vs {_f(r_.rolling_b_mean, 3)}. "
      'Rolling-OLS T_t against the same nulls (outside, p): ' + '; '.join(f"{r.design} {r.null.replace('_sm', '')} {_f(r.frac_outside, 2)} ({_f(r.p_value, 2)})" for r in rl.itertuples()) + '.')
    A('\n**Sensitivity rows.**\n')
    wc = mw.query("design=='C'").iloc[0]
    exf = exw.query("quantity in ['T', 'b'] and null in ['linear_sm', 'hinge_sm']")
    A(f"- (i) **2004-2018 record alone** (`china_mtvlk_w2004_*.csv`): with {NM} months the estimator gives values from {wc.first_forward_month} on ({int(wc.months_forward)} months), identical to the primary run there (max |difference| {_f(c.sens_w2004_maxabs_diff_common_months, 2)}). "
      f"On those months, against nulls fitted and simulated on 2004-2018 ({int(meta['N_NULL'])} realisations): " +
      '; '.join(f"{r.design} {r.null.replace('_sm', '')} {r.quantity} outside {_f(r.frac_outside_forward, 2)} (p {_f(r.p_value_forward, 2)})" for r in exf.itertuples()) + '.')
    lc = exw.query("design=='C' and null=='linear' and quantity=='c'").iloc[0]; lr = exw.query("design=='R' and null=='linear' and quantity=='c'").iloc[0]
    A(f"- (ii) **Lagged-only fixed law** (the increment regression without the same-month response; 2004-2018 record): the observed c_t is outside its band in {_f(100 * lc.frac_outside_forward, 0)}% (cells) and {_f(100 * lr.frac_outside_forward, 0)}% (regional) of the months with estimates "
      f"(time-mean c {_f(lc.obs_time_mean_forward, 3)} observed vs {_f(lc.null_median_time_mean_forward, 3)} null, cells), because the residual of that law is correlated with next-month VPD ({_f(lc.resid_corr_next_VPD, 2)}) and SSR ({_f(lc.resid_corr_next_SSR, 2)}) and resampling it breaks the link. Such a null cannot reproduce the covariance factor; hence the same-month response in the primary nulls.")
    A(f"- (iii) **Anomaly baseline.** With anomalies relative to the 1982-2018 calendar climatology (same record, same estimator): time-mean T {_f(c.sens_baseline1982_T_mean, 4)}, SD {_f(c.sens_baseline1982_T_sd, 4)}; correlation with the primary curve {_f(c.sens_baseline1982_corr_2004_2018, 2)} over 2004-2018 and {_f(c.sens_baseline1982_corr_common_months, 2)} over the {int(c.sens_w2004_months_with_estimates)} months from {c.sens_w2004_first_month} (regional: {_f(r_.sens_baseline1982_corr_2004_2018, 2)} and {_f(r_.sens_baseline1982_corr_common_months, 2)}). "
      "The two differ only by a calendar-month offset per cell, i.e. a 12-month periodic signal, which the 10-month UWMA high-pass does not remove.")
    # ------------------------------------------------------------------ 10 Amazon
    A('\n## 10. Amazon (54-60 W, 10-15 S) counterparts (`amazon_*.csv`)\n')
    apo = rd('amazon_pooled.csv'); arg = rd('amazon_regimes.csv'); ate = rd('amazon_tests.csv'); ape = rd('amazon_persistence.csv')
    aoc = rd('amazon_occupancy.csv'); ams = rd('amazon_mtvlk_summary.csv'); aex = rd('amazon_mtvlk_null_exceedance.csv'); ajq = rd('amazon_joint_quartiles.csv')
    aexw = rd('amazon_mtvlk_w2004_null_exceedance.csv')
    for r in apo.query("target=='GPP'").itertuples():
        A(f"- Pooled {r.source}->GPP, {r.design}: a = {_f(r.a)} (tau {_f(r.tau, 2)} mo, n_relax {_f(r.n_relax, 0)}; per cell {_f(r.n_relax_per_cell, 1)}), phi = {_f(r.phi)}, b = {_f(r.b)} {_ci(r.b_lo, r.b_hi)}, c = {_f(r.c)}, T = {_f(r.T, 4)} {_ci(r.T_lo, r.T_hi, 4)}.")
    A('\n| design | SM tercile | n | a | b [CI] | c | T [CI] |'); A('|---|---|---|---|---|---|---|')
    for r in arg.query("target=='GPP' and source=='SM'").itertuples():
        A(f"| {r.design} | {r.regime} | {int(r.n)} | {_f(r.a)} | {_f(r.b)} {_ci(r.b_lo, r.b_hi)} | {_f(r.c)} | {_f(r.T, 4)} {_ci(r.T_lo, r.T_hi, 4)} |")
    for d in ['R', 'C']:
        t = ate.query(f"design=='{d}' and target=='GPP' and source=='SM'").iloc[0]
        A(f"- {d}: H_law p = {_p(t.H_law_p_chi2)} (F: {_p(t.H_law_p_F)}); b_low/b_high = {_f(t.ratio_b_low_high, 2)} {_ci(t.ratio_b_lo, t.ratio_b_hi, 2)}; T_low - T_high = {_f(t.dT_low_minus_high, 4)} = law {_f(t.law, 4)} {_ci(t.law_lo, t.law_hi, 4)} + occ {_f(t.occ, 4)} {_ci(t.occ_lo, t.occ_hi, 4)}; "
          f"mixture {_f(t.T_mixture, 4)} vs pooled {_f(t.T_pooled, 4)}; between share of Cov(SM, GPP) {_f(t.between_share, 2)} {_ci(t.between_share_lo, t.between_share_hi, 2)}.")
    A('- (Ratios b_low/b_high are uninformative here: b_high is indistinguishable from zero.)')
    A('- Persistence contrast (pooled): ' + '; '.join(f"{r.source} {r.design}: k = {_f(r.k)} {_ci(r.k_lo, r.k_hi)}, phi = {_f(r.phi)}, rho = {_f(r.rho)}, k(phi_s - rho) = {_f(r.pred)} vs b = {_f(r.b)} {_ci(r.b_lo, r.b_hi)}" for r in ape.query("regime=='pooled'").itertuples()) + '.')
    A('- Occupancy (regional, low/mid/high): ' + '; '.join(f"{r.block} {_f(r.frac_low, 2)}/{_f(r.frac_mid, 2)}/{_f(r.frac_high, 2)}" for r in aoc.query("design=='R'").itertuples()) + '.')
    A(f"- Joint quartile grid: transitions {int(ajq.transitions.min())}-{int(ajq.transitions.max())} per cell, {int((ajq.transitions == 0).sum())} empty, {int((ajq.n_relax < 5).sum())} of 16 with n_relax < 5 (h = {_f(ajq.h_pooled.iloc[0])}).")
    ac = ams.query("design=='C'").iloc[0]; arr_ = ams.query("design=='R'").iloc[0]
    A(f"- Time-varying LKIF (primary design; cells averaged, {int(ac.n_series)} cells): time-mean T {_f(ac.T_mean, 4)}, b {_f(ac.b_mean, 3)}, c {_f(ac.c_mean, 3)}; SD of T_t {_f(ac.T_sd, 4)}; T_t < 0 in {_f(100 * ac.frac_months_T_negative, 0)}% of months; "
      f"law/occupancy/2Cov variance shares {_f(ac.var_share_law, 2)}/{_f(ac.var_share_occ, 2)}/{_f(ac.var_share_2cov, 2)}; Var(log|T|) shares b/c/2Cov {_f(ac.logvar_b_share_mean, 2)}/{_f(ac.logvar_c_share_mean, 2)}/{_f(ac.logvar_cov_share_mean, 2)}; "
      f"error-band criterion met in {_f(100 * ac.frac_months_T_gt_err95, 0)}% of months; corr with rolling OLS {_f(ac.corr_mtvlk_vs_rolling_T, 2)}. Regional: time-mean T {_f(arr_.T_mean, 4)}, negative in {_f(100 * arr_.frac_months_T_negative, 0)}% of months.")
    A('- Fixed-law nulls, 2004-2018 (outside fraction, p): ' + '; '.join(
        f"{r.design} {r.null.replace('_sm', '')} {r.quantity} {_f(r.frac_outside, 2)} ({_f(r.p_value, 2)})" for r in aex.query("quantity in ['T', 'b', 'c']").itertuples()) + '.')
    A(f"- Sensitivity: anomaly baseline 1982-2018, correlation with the primary curve {_f(ac.sens_baseline1982_corr_2004_2018, 2)} (2004-2018) and {_f(ac.sens_baseline1982_corr_common_months, 2)} (from {ac.sens_w2004_first_month}); "
      f"2004-2018 record alone identical over its {int(ac.sens_w2004_months_with_estimates)} months (max |difference| {_f(ac.sens_w2004_maxabs_diff_common_months, 2)}); "
      'lagged-only nulls on that record, c_t outside: ' + '; '.join(f"{r.design} {r.null} {_f(r.frac_outside_forward, 2)}" for r in aexw.query("quantity=='c' and null in ['linear', 'hinge']").itertuples()) + '.')
    # ------------------------------------------------------------------ 11 surprises
    A('\n## 11. Surprises, failures and caveats\n')
    A(SURPRISES_TEXT(po, te, pe, jq, ms, ex, ve, rg, ate, pr, ex_amz=aex, pp=pp, ape=ape, ams=ams, exw=exw, aexw=aexw))
    A('\n## 12. Draft figure captions\n')
    A(CAPTIONS)
    open(os.path.join(OUT, 'china_summary.md'), 'w').write('\n'.join(L) + '\n')
    log('wrote china_summary.md')


def SURPRISES_TEXT(po, te, pe, jq, ms, ex, ve, rg, ate, pr, ex_amz, pp, ape, ams, exw, aexw):
    """Data-driven list of surprises (numbers from the CSV tables passed in)."""
    out = []
    p = po.query("design=='R' and target=='GPP' and source=='SM'").iloc[0]
    pc = po.query("design=='C' and target=='GPP' and source=='SM'").iloc[0]
    pv = po.query("design=='R' and target=='GPP' and source=='VPD'").iloc[0]
    out.append(f"1. **Persistence contrasts at the monthly step.** The 0-289 cm SM anomaly has phi = {_f(p.phi)} (regional; {_f(pc.phi)} cells): more persistent than VPD (phi = {_f(pv.phi)}) and than the GPP relaxation (rho = 1 + a = {_f(p.rho)}), but far from the phi near 1 of a deep profile at a daily step; "
               f"phi - rho is {_f(p.phi - p.rho)} for SM and {_f(pv.phi - pv.rho)} for VPD. The two sources therefore sit on opposite sides of the target's persistence, which is what the identity makes decisive.")
    for d in ['R', 'C']:
        s_ = pe.query(f"design=='{d}' and source=='SM' and regime=='pooled'").iloc[0]; v_ = pe.query(f"design=='{d}' and source=='VPD' and regime=='pooled'").iloc[0]
        sm_fail = (s_.b_minus_pred_lo > 0) or (s_.b_minus_pred_hi < 0)
        vp_ok = (v_.b_minus_pred_lo <= 0 <= v_.b_minus_pred_hi)
        b_sig = v_.b_lo > 0 or v_.b_hi < 0
        out.append(f"   - {d}: SM: k = {_f(s_.k)} {_ci(s_.k_lo, s_.k_hi)}, k(phi - rho) = {_f(s_.pred)} {_ci(s_.pred_lo, s_.pred_hi)}, fitted b = {_f(s_.b)} {_ci(s_.b_lo, s_.b_hi)}, b - pred {_ci(s_.b_minus_pred_lo, s_.b_minus_pred_hi)}: "
                   + ("the identity does NOT account for SM->GPP (b - pred excludes 0); b has the opposite sign to the same-month SM sensitivity (VPD, T, SSR held), and the full-VAR prediction (" + _f(s_.pred_VAR) + ") is closer but still smaller. " if sm_fail else "the identity is not rejected for SM->GPP. ")
                   + f"VPD: k = {_f(v_.k)} {_ci(v_.k_lo, v_.k_hi)}, phi = {_f(v_.phi)} vs rho = {_f(v_.rho)}, k(phi - rho) = {_f(v_.pred)} {_ci(v_.pred_lo, v_.pred_hi)} vs fitted b = {_f(v_.b)} {_ci(v_.b_lo, v_.b_hi)}, b - pred {_ci(v_.b_minus_pred_lo, v_.b_minus_pred_hi)}: "
                   + (("high VPD lowers same-month GPP (k < 0), yet the increment coefficient is positive" + (" (interval excludes 0)" if b_sig else " (interval includes 0)") + " and matches k(phi - rho): the sign of b, and with c < 0 the sign of T VPD->GPP, is set by the persistence contrast, not by the sensitivity.") if vp_ok and v_.k < 0 else "the identity does not match."))
    t = te.query("design=='C' and target=='GPP' and source=='SM'").iloc[0]; tr = te.query("design=='R' and target=='GPP' and source=='SM'").iloc[0]
    out.append(f"2. **No detectable regime dependence of the SM->GPP law** (H_law p = {_p(tr.H_law_p_chi2)} regional, {_p(t.H_law_p_chi2)} cells), but the pooled flow is mostly between-regime covariance (between share {_f(tr.between_share, 2)} / {_f(t.between_share, 2)}) and the mixture flow is a fraction of the pooled one ({_f(tr.T_mixture, 4)} vs {_f(tr.T_pooled, 4)} regional).")
    vr = te.query("design=='R' and target=='GPP' and source=='VPD'").iloc[0]; vc = te.query("design=='C' and target=='GPP' and source=='VPD'").iloc[0]
    nvr = rg.query("design=='R' and target=='GPP' and source=='VPD'").n
    out.append(f"3. VPD->GPP regional H_law p = {_p(vr.H_law_p_chi2)} is driven by one tercile (b = {_f(vr.b_low)}, {_f(vr.b_mid)}, {_f(vr.b_high)}) and is not reproduced in the cell design (p = {_p(vc.H_law_p_chi2)}; b = {_f(vc.b_low)}, {_f(vc.b_mid)}, {_f(vc.b_high)}); {int(nvr.min())}-{int(nvr.max())} regional transitions per tercile with 6 coefficients and 15 year clusters is thin, and the middle tercile has the smallest within-regime source variance.")
    out.append(f"4. The joint SM x VPD quartile grid has {int((jq.transitions == 0).sum())} empty cells and {int((jq.n_relax < 5).sum())} of 16 cells with fewer than five relaxation times: months fall mainly on the dry-soil/dry-air to wet-soil/moist-air diagonal, so the source paper's 4 x 4 stratification cannot separate SM from VPD control off that diagonal.")
    c = ms.query("design=='C'").iloc[0]; r_ = ms.query("design=='R'").iloc[0]
    out.append(f"5. **The time variation of the MtvLK T_t is mostly b_t** (cells: law part {_f(c.var_share_law, 2)} of Var(T_t - T_bar), occupancy part {_f(c.var_share_occ, 2)}, 2Cov {_f(c.var_share_2cov, 2)}; Var(log|T|) shares b {_f(c.logvar_b_share_mean, 2)}, c {_f(c.logvar_c_share_mean, 2)}): the occupancy factor c_t moves little.")
    lc = exw.query("design=='C' and null=='linear' and quantity=='c'").iloc[0]
    out.append(f"6. **A fixed-law null without the same-month response cannot reproduce c_t** (2004-2018 record: observed c_t outside in {_f(100 * lc.frac_outside_forward, 0)}% of months; time-mean c {_f(lc.obs_time_mean_forward, 3)} vs {_f(lc.null_median_time_mean_forward, 3)}), because the GPP-increment residual is correlated with next-month VPD ({_f(lc.resid_corr_next_VPD, 2)}) and SSR ({_f(lc.resid_corr_next_SSR, 2)}). Both primary nulls therefore include the same-month forcing response (still one fixed law).")
    Tl = ex.query("design=='C' and null=='linear_sm' and quantity=='T'").iloc[0]; Th = ex.query("design=='C' and null=='hinge_sm' and quantity=='T'").iloc[0]
    bl = ex.query("design=='C' and null=='linear_sm' and quantity=='b'").iloc[0]; bh = ex.query("design=='C' and null=='hinge_sm' and quantity=='b'").iloc[0]
    TlR = ex.query("design=='R' and null=='linear_sm' and quantity=='T'").iloc[0]
    low = (Tl.obs_time_mean < Tl.null_median_time_mean) and (bl.obs_time_mean < bl.null_median_time_mean)
    pmin = min(Tl.p_value, Th.p_value, bl.p_value, bh.p_value)
    out.append(f"7. Against the fixed linear law, the cell-mean MtvLK T_t over 2004-2018 is outside the band in {_f(100 * Tl.frac_outside, 0)}% of months (global p = {_f(Tl.p_value, 2)}), against the two-hinge law in {_f(100 * Th.frac_outside, 0)}% (p = {_f(Th.p_value, 2)}); b_t is outside in {_f(100 * bl.frac_outside, 0)}% (p = {_f(bl.p_value, 2)}) and {_f(100 * bh.frac_outside, 0)}% (p = {_f(bh.p_value, 2)}). Regional T_t: {_f(100 * TlR.frac_outside, 0)}% (p = {_f(TlR.p_value, 2)}). "
               + (f"The observed curve sits in the lower part of the bands (time-mean b_t {_f(bl.obs_time_mean, 3)} vs null median {_f(bl.null_median_time_mean, 3)}; T_t {_f(Tl.obs_time_mean, 4)} vs {_f(Tl.null_median_time_mean, 4)}), a hint that the sub-10-month response is weaker than one first-order law fitted on unfiltered anomalies implies; it is not a detection. " if low else "")
               + ("Conclusion: the MtvLK curve for SE China is consistent with one fixed law traversed along the observed trajectory; this does not show that the law is fixed." if pmin >= 0.05 else "At least one global test rejects a fixed law at the 5% level (see table)."))
    out.append(f"8. The released error-band criterion (mean T_t > mean err95) is met in {_f(100 * c.frac_months_T_gt_err95, 0)}% of the 2004-2018 months (cells) and {_f(100 * r_.frac_months_T_gt_err95, 0)}% (regional); that band is built from full-record residuals (see the code notes) and is not used for inference here.")
    ac_ = ams.query("design=='C'").iloc[0]
    out.append(f"9. **In Southeast China the MtvLK T_t depends strongly on the anomaly baseline**: the same months computed from 1982-2018-baseline anomalies correlate {_f(c.sens_baseline1982_corr_2004_2018, 2)} with the primary (2004-2018-baseline) curve over 2004-2018 and {_f(c.sens_baseline1982_corr_common_months, 2)} over {c.sens_w2004_first_month} - {c.last_month}, because the 10-month UWMA high-pass does not remove a 12-month residual seasonal cycle "
               f"(Amazon: {_f(ac_.sens_baseline1982_corr_2004_2018, 2)} and {_f(ac_.sens_baseline1982_corr_common_months, 2)}; how much it matters depends on how much the calendar climatology differs between the two baselines).")
    sy = ve[ve.test.str.startswith('stationary', na=False)].iloc[0]
    out.append(f"10. Rolling OLS on the unfiltered anomalies correlates {_f(c.corr_mtvlk_vs_rolling_T, 2)} with the MtvLK curve. Ratios MtvLK/rolling of the time means: b {_f(c.b_mean / c.rolling_b_mean, 2)}, c {_f(c.c_mean / c.rolling_c_mean, 2)}; "
               f"in the stationary synthetic test (N = {NM}) they were b {_f(sy.mtvlk_b_median / sy.rolling_b_median, 2)}, c {_f(sy.mtvlk_c_median / sy.rolling_c_median, 2)}. What the high-pass removes depends on the spectra of forcing and response, so MtvLK and a plain rolling regression are different estimands.")
    prr = pr.query("design=='R' and period!='late-early'")
    out.append(f"11. The period contrast relies on {EARLY_YEARS} and {NY - EARLY_YEARS} year-clusters for 18 coefficients per period; chi2 Wald p-values are anti-conservative and even the F versions are approximate. The regional period-by-tercile fits have {int(prr.n.min())}-{int(prr.n.max())} transitions each.")
    vC = pp.query("design=='C' and source=='VPD' and period=='2004-2010'").iloc[0]; vL = pp.query("design=='C' and source=='VPD' and period=='2011-2018'").iloc[0]
    vd = pp.query("design=='C' and source=='VPD' and period=='late-early'").iloc[0]
    p_smC = pp.query("design=='C' and source=='SM' and period=='late-early'").iloc[0].wald_p_chi2
    out.append(f"12. **The VPD->GPP period change follows VPD persistence, not sensitivity (cells).** b fell from {_f(vC.b)} (2004-2010) to {_f(vL.b)} (2011-2018) (law part of T_late - T_early {_f(vd.law, 4)} {_ci(vd.law_lo, vd.law_hi, 4)}), while the same-month sensitivity became stronger (k {_f(vC.k)} -> {_f(vL.k)}) and VPD became more persistent (phi_s {_f(vC.phi_slope)} -> {_f(vL.phi_slope)}); "
               f"k(phi_s - rho) moves the same way ({_f(vC.pred)} -> {_f(vL.pred)}). The prediction moves in the right direction but covers only part of the change in b, so a 'weakening VPD control' read from b or T is here at least partly a change in the forcing's memory. SM->GPP shows no such change (cells: Wald p = {_p(p_smC)}).")
    wR = po.query("design=='R' and target=='GPP' and source=='SM'").iloc[0]
    eR = pp.query("design=='R' and source=='SM' and period=='2004-2010'").iloc[0]; lR = pp.query("design=='R' and source=='SM' and period=='2011-2018'").iloc[0]
    smo = pd.read_csv(os.path.join(OUT, 'china_occupancy.csv')).query("design=='R'").mean_SM_anom.to_numpy()
    out.append(f"13. The GPP relaxation time is shorter inside each period than over the whole window (regional tau {_f(eR.tau, 2)} / {_f(lR.tau, 2)} vs {_f(wR.tau, 2)} months): separate period intercepts absorb a low-frequency component (the SM anomaly mean moves from {_f(smo[0], 2)} to {_f(smo[-1], 2)} SD between the first and last block), which calendar anomalies do not remove.")
    av = ape.query("design=='C' and source=='VPD' and regime=='pooled'").iloc[0]
    arS = pd.read_csv(os.path.join(OUT, 'amazon_regimes.csv')).query("target=='GPP' and source=='SM'")
    sm_null = bool(((arS.b_lo <= 0) & (arS.b_hi >= 0)).all())
    rej = (av.b_minus_pred_lo > 0) or (av.b_minus_pred_hi < 0)
    alw = aexw.query("design=='C' and null=='linear' and quantity=='c'").iloc[0]
    asm = ex_amz.query("design=='C' and null=='linear_sm' and quantity=='T'").iloc[0]
    out.append(f"14. Amazon: SM->GPP b_r intervals " + ("include zero in every tercile of both designs" if sm_null else "exclude zero in at least one tercile") + "; for VPD the persistence identity " + ("is rejected" if rej else "is not rejected") +
               f" (cells: k = {_f(av.k)}, phi = {_f(av.phi)}, rho = {_f(av.rho)}, k(phi_s - rho) = {_f(av.pred)} vs b = {_f(av.b)} {_ci(av.b_lo, av.b_hi)}, b - pred {_ci(av.b_minus_pred_lo, av.b_minus_pred_hi)}): phi(VPD) is close to rho there, the prediction is near zero and the fitted b is negative, so the persistence argument that explains SE China's positive VPD coefficient does not carry over. "
               f"A lagged-only null misses c_t there too (outside {_f(100 * alw.frac_outside_forward, 0)}% of months on the 2004-2018 record). ")
    aT = {(r.design, r.null): r for r in ex_amz.query("quantity=='T'").itertuples()}
    rejC = max(aT[('C', 'linear_sm')].p_value, aT[('C', 'hinge_sm')].p_value) < 0.05
    txt = (f"With the same-month response, the Amazon cell-mean MtvLK T_t is outside the linear-law band in {_f(100 * aT[('C', 'linear_sm')].frac_outside, 0)}% of 2004-2018 months (p = {_f(aT[('C', 'linear_sm')].p_value, 2)}) "
           f"and the two-hinge band in {_f(100 * aT[('C', 'hinge_sm')].frac_outside, 0)}% (p = {_f(aT[('C', 'hinge_sm')].p_value, 2)}); regional: {_f(100 * aT[('R', 'linear_sm')].frac_outside, 0)}% (p = {_f(aT[('R', 'linear_sm')].p_value, 2)}) "
           f"and {_f(100 * aT[('R', 'hinge_sm')].frac_outside, 0)}% (p = {_f(aT[('R', 'hinge_sm')].p_value, 2)}). ")
    if rejC:
        txt += ("Unlike Southeast China, the cell-level curve is not consistent with either fixed law traversed along the observed trajectory, while the regional curve is; "
                "a law that changes in time is one explanation, a law outside the two tested forms (for instance a different within-month response) is another.")
    else:
        txt += "As in Southeast China, the curve is consistent with a fixed law traversed along the observed trajectory."
    out[-1] += txt
    out.append("15. Not done / limitations: no area weighting (cells equal-weighted, as in the source paper's boxes, no coordinates in the files); the MtvLK error band err95 is ported and reported but not used for inference; the fixed-law nulls hold the forcing paths fixed, so they test the response law only, not the forcing's own variability.")
    return '\n'.join(out)


CAPTIONS = (
    "**fig_china.** Southeast China (114.25-117.25 E, 25.25-28.25 N; 169 cells at 0.25 deg), monthly anomalies Jan 2004 - Dec 2018, SM -> GPP | VPD, T, SSR. "
    "(a) Occupancy of the regional SM-anomaly terciles (thresholds fixed over 2004-2018) in three 5-year blocks. "
    "(b) Regime coefficient b_r by SM tercile (label at t) for the regional series (filled) and all cells stacked (hollow), with year-block 95% intervals; dashed and dotted lines are the pooled coefficients. "
    "(c) Relaxation times n_relax = transitions x h in the 4 x 4 grid of joint SM x VPD anomaly quartiles (regional series; hatched cells are empty). "
    "(d) Within- and between-regime shares of Cov(source, GPP) over the source terciles, with the year-block 95% interval of the between share drawn at the boundary. "
    "(e) Time-varying LKIF (MtvLK; Zhou et al., 2024; MAlen = 10, NN = 80) estimated per cell on the full 1982-2018 record (anomalies relative to the 2004-2018 calendar climatology) and averaged over cells, 2004-2018 shown, "
    "with 2.5-97.5% bands of the same estimator applied to synthetic GPP generated by one fixed linear law (grey) and one fixed two-hinge law (yellow lines), each fitted on 2004-2018 with a same-month forcing response and run along the observed 1982-2018 forcing. "
    "(f) The factors b_t and c_t of the same estimator (T_t = b_t c_t), each divided by its 2004-2018 time mean, with the fixed-linear-law band for b_t.\n\n"
    "**figA2_amazon.** Amazon box (54-60 W, 10-15 S; 521 cells), as fig_china (a), (b) and (e).")


# =============================================================================== main
def _numeric(df):
    df = df.copy()
    for col in df.columns:
        if df[col].dtype == object:
            try:
                df[col] = pd.to_numeric(df[col].map(lambda v: v.item() if isinstance(v, np.ndarray) else v))
            except (ValueError, TypeError):
                pass
    return df


def write(df, name):
    df = _numeric(df)
    df.to_csv(os.path.join(OUT, name), index=False)
    return df


def main():
    log(f'QUICK={QUICK}  B={B_BOOT}  N_NULL={N_NULL}/{N_NULL_AMZ}')
    rawC, fullC, auditC = load_china()
    rawA, fullA, auditA = load_amazon()
    PC = prepare(rawC, 'China'); PA = prepare(rawA, 'Amazon')
    sc = pd.DataFrame([dict(region=P['region'], variable=v, scale_regional_sd=s, n_cells=P['ncell']) for P in (PC, PA) for v, s in P['scale'].items()])
    write(pd.concat([pd.DataFrame(auditC), sc.query("region=='China'")], ignore_index=True), 'china_audit.csv')
    write(pd.concat([pd.DataFrame(auditA), sc.query("region=='Amazon'")], ignore_index=True), 'amazon_audit.csv')
    counts = boot_counts(B_BOOT, NY)
    log('stationary China')
    resC = stationary(PC, counts, 'china')
    log('stationary Amazon')
    resA = stationary(PA, counts, 'amazon')
    for pre, res in [('china', resC), ('amazon', resA)]:
        for k in ['pooled', 'regimes', 'tests', 'within_between', 'persistence', 'period', 'period_pooled', 'occupancy', 'joint_quartiles']:
            write(res[k], f'{pre}_{k}.csv')
    # rlkif cross-check of the pooled regional fit
    W, t, cell = build_W(PC['reg'], 'GPP')
    f = rk.linear_fit(W[:, DY], W[:, 1], W[:, 2], W[:, 3:6], cluster=t // 12)
    pr = resC['pooled'].query("design=='R' and target=='GPP' and source=='SM'").iloc[0]
    assert abs(f['b'] - pr.b) < 1e-10 and abs(f['T'] - pr['T']) < 1e-10 and abs(f['se_b'] - pr.se_b) < 1e-10
    log('MtvLK verification')
    rng = np.random.default_rng(SEED + 5)
    ver, toy = synthetic_checks(rng)
    oc = octave_check(PC) if not QUICK else pd.DataFrame([dict(test='octave', status='skipped in QUICK mode')])
    write(pd.concat([oc, ver], ignore_index=True), 'china_mtvlk_verification.csv')
    write(toy.iloc[::5], 'china_mtvlk_toymodel1.csv')
    log('MtvLK China: primary design (full record, forward pass)')
    sumC, excC, tsC = timevarying_full(PC, fullC, N_NULL)
    write(sumC, 'china_mtvlk_summary.csv'); write(excC, 'china_mtvlk_null_exceedance.csv'); write(tsC, 'china_mtvlk_timeseries.csv')
    log('MtvLK China: sensitivity (2004-2018 record only)')
    swC, ewC, twC = timevarying_window(PC, N_NULL)
    write(swC, 'china_mtvlk_w2004_summary.csv'); write(ewC, 'china_mtvlk_w2004_null_exceedance.csv'); write(twC, 'china_mtvlk_w2004_timeseries.csv')
    log('MtvLK Amazon: primary design')
    sumA, excA, tsA = timevarying_full(PA, fullA, N_NULL_AMZ)
    write(sumA, 'amazon_mtvlk_summary.csv'); write(excA, 'amazon_mtvlk_null_exceedance.csv'); write(tsA, 'amazon_mtvlk_timeseries.csv')
    log('MtvLK Amazon: sensitivity (2004-2018 record only)')
    swA, ewA, twA = timevarying_window(PA, N_NULL_AMZ)
    write(swA, 'amazon_mtvlk_w2004_summary.csv'); write(ewA, 'amazon_mtvlk_w2004_null_exceedance.csv'); write(twA, 'amazon_mtvlk_w2004_timeseries.csv')
    log('figures')
    figure_china(resC, tsC)
    figure_amazon(resA, tsA)
    runtime = time.time() - T0
    json.dump(dict(runtime_s=runtime, quick=QUICK, B_BOOT=B_BOOT, N_NULL=N_NULL, N_NULL_AMZ=N_NULL_AMZ, N_TOY=N_TOY,
                   notes=NOTES), open(os.path.join(OUT, 'china_run_meta.json'), 'w'), indent=1)
    log('summary')
    write_summary(runtime)
    log('done')


if __name__ == '__main__':
    main()
