"""
rlkif.py -- regime-resolved linear Liang-Kleeman information flow (LKIF).

Shared estimator for the HESS paper.  Everything is deliberately elementary:

    increment regression      dY_t = a Y_t + b X_t + g'Z_t + e_t      (within a block)
    linear LKIF               T = b * c,   c = Cov(X, Y) / Var(Y)      [1/time unit of dt]
    regime-resolved form      T_r = b_r * c_r                          (regime label known at t)
    law / occupancy split     T_r - T_s = cbar*(b_r - b_s) + bbar*(c_r - c_s)     (exact, two-factor Shapley)
    within / between          Cov(X,Y) = sum_r pi_r Cov_r + sum_r pi_r (mu_Xr - mu_X)(mu_Yr - mu_Y)
    mixture vs pooled         sum_r pi_r T_r  !=  T_pooled            (report both)

Units: b is per unit source per unit time; c is dimensionless (source units per target unit);
T in 1/time.  The increment regression returns a FINITE-TIME response (h = dt/tau_Y is
reported), not a continuous-time drift.

Inference: year-block (or any block) bootstrap and cluster-robust sandwich SEs.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------- design
def increments(df: pd.DataFrame, y: str, block: str, dt_col: str | None = None,
               step: pd.Timedelta | float = 1) -> np.ndarray:
    """Forward increment of y within blocks (e.g. summers).  NaN at block ends / gaps."""
    nxt = df.groupby(block)[y].shift(-1)
    if dt_col is not None:
        gap = df.groupby(block)[dt_col].shift(-1) - df[dt_col]
        ok = gap == step
        return np.where(ok, nxt - df[y], np.nan)
    return (nxt - df[y]).to_numpy()


def design(df: pd.DataFrame, y: str, x: str, controls: list[str], dy: np.ndarray):
    """Rows with complete data; returns (dY, Y, X, Zmatrix, index)."""
    cols = [y, x] + list(controls)
    M = df[cols].to_numpy(dtype=float)
    ok = np.isfinite(M).all(axis=1) & np.isfinite(dy)
    return dy[ok], M[ok, 0], M[ok, 1], M[ok, 2:], np.flatnonzero(ok)


# ----------------------------------------------------------------------------- core fit
def linear_fit(dy, Y, X, Z=None, cluster=None, dt: float = 1.0):
    """OLS of dY on [1, Y, X, Z].  Returns dict with a, b, c, T, tau, h, n, SEs (cluster-robust if cluster given)."""
    n = len(dy)
    cols = [np.ones(n), Y, X]
    if Z is not None and Z.size:
        cols.append(Z)
    A = np.column_stack(cols)
    beta, *_ = np.linalg.lstsq(A, dy, rcond=None)
    res = dy - A @ beta
    XtX_inv = np.linalg.pinv(A.T @ A)
    if cluster is None:
        s2 = res @ res / max(n - A.shape[1], 1)
        V = s2 * XtX_inv
    else:
        # cluster-robust sandwich (Liang-Zeger), small-sample factor G/(G-1)
        cl = pd.factorize(cluster)[0]
        G = cl.max() + 1
        meat = np.zeros((A.shape[1], A.shape[1]))
        for g in range(G):
            m = cl == g
            u = A[m].T @ res[m]
            meat += np.outer(u, u)
        V = XtX_inv @ meat @ XtX_inv * (G / max(G - 1, 1))
    a, b = beta[1] / dt, beta[2] / dt
    c = np.cov(X, Y)[0, 1] / np.var(Y, ddof=1)
    tau = -1.0 / a if a < 0 else np.inf
    out = dict(a=a, b=b, c=c, T=b * c, tau=tau, h=dt / tau if np.isfinite(tau) else np.nan,
               n=n, n_relax=n * (dt / tau) if np.isfinite(tau) else np.nan,
               se_a=np.sqrt(V[1, 1]) / dt, se_b=np.sqrt(V[2, 2]) / dt,
               sigma=np.std(res, ddof=A.shape[1]) / np.sqrt(dt),
               rho1=_lag1(res, cluster), beta=beta, resid=res)
    return out


def _lag1(res, cluster):
    if cluster is None:
        return np.corrcoef(res[:-1], res[1:])[0, 1] if len(res) > 3 else np.nan
    cl = np.asarray(cluster)
    m = cl[:-1] == cl[1:]
    return np.corrcoef(res[:-1][m], res[1:][m])[0, 1] if m.sum() > 3 else np.nan


# ----------------------------------------------------------------------------- regimes
def regime_fit(dy, Y, X, Z, label, cluster=None, dt=1.0, min_n=40):
    """Separate linear fit inside each regime (label evaluated at t).  Returns DataFrame."""
    rows = []
    labs = pd.unique(label[~pd.isna(label)])
    for r in sorted(labs):
        m = label == r
        if m.sum() < min_n:
            continue
        f = linear_fit(dy[m], Y[m], X[m], Z[m] if Z is not None else None,
                       cluster[m] if cluster is not None else None, dt)
        rows.append(dict(regime=r, n=int(m.sum()), pi=m.mean(), b=f['b'], se_b=f['se_b'],
                         c=f['c'], T=f['T'], a=f['a'], tau=f['tau'], h=f['h'],
                         n_relax=f['n_relax'], sd_X=np.std(X[m]), sd_Y=np.std(Y[m]),
                         mu_X=X[m].mean(), mu_Y=Y[m].mean(), rho1=f['rho1']))
    return pd.DataFrame(rows)


def shapley_split(b1, c1, b2, c2):
    """Exact split of T2 - T1 = b2 c2 - b1 c1 into law (Delta b) and occupancy (Delta c) parts."""
    dT = b2 * c2 - b1 * c1
    law = 0.5 * (c1 + c2) * (b2 - b1)
    occ = 0.5 * (b1 + b2) * (c2 - c1)
    return dict(dT=dT, law=law, occ=occ,
                law_share=law / dT if dT != 0 else np.nan,
                occ_share=occ / dT if dT != 0 else np.nan)


def within_between(X, Y, label):
    """Cov(X,Y) = within + between, and same for Var(Y).  Exact identity."""
    lab, uniq = pd.factorize(label)
    R = lab.max() + 1
    muX, muY = X.mean(), Y.mean()
    within = between = 0.0
    varw = varb = 0.0
    rows = []
    for r in range(R):
        m = lab == r
        pi = m.mean()
        cov_r = np.cov(X[m], Y[m], ddof=0)[0, 1]
        within += pi * cov_r
        between += pi * (X[m].mean() - muX) * (Y[m].mean() - muY)
        varw += pi * Y[m].var()
        varb += pi * (Y[m].mean() - muY) ** 2
        rows.append(dict(regime=uniq[r], pi=pi, cov_within=cov_r, mu_X=X[m].mean(), mu_Y=Y[m].mean(),
                         var_Y=Y[m].var()))
    tot = np.cov(X, Y, ddof=0)[0, 1]
    return dict(cov_total=tot, within=within, between=between,
                between_share=between / tot if tot != 0 else np.nan,
                var_total=Y.var(), var_within=varw, var_between=varb,
                table=pd.DataFrame(rows))


# ----------------------------------------------------------------------------- bootstrap
def block_bootstrap(stat_fn, blocks, B=400, seed=0):
    """stat_fn(mask) -> scalar or array, where mask selects rows whose block is in the resample
    (with multiplicity handled by weights).  Blocks resampled with replacement."""
    rng = np.random.default_rng(seed)
    ub = np.unique(blocks)
    out = []
    for _ in range(B):
        draw = rng.choice(ub, len(ub), replace=True)
        # weight = multiplicity of each block in the draw
        w = pd.Series(draw).value_counts()
        wt = pd.Series(blocks).map(w).fillna(0).to_numpy()
        out.append(stat_fn(wt))
    return np.array(out)


def weighted_rows(wt):
    """Expand integer weights to a row index array (for use inside stat_fn)."""
    return np.repeat(np.arange(len(wt)), wt.astype(int))


def ci(arr, q=(2.5, 97.5), axis=0):
    return np.nanpercentile(arr, q, axis=axis)


# ----------------------------------------------------------------------------- rolling / windows
def window_fit(df_rows, dy, Y, X, Z, window_id, cluster=None, dt=1.0, min_n=30):
    """Fit per window id (e.g. rolling 30-day or 10-day bins).  Returns DataFrame indexed by window."""
    rows = []
    for w in pd.unique(window_id):
        m = window_id == w
        if m.sum() < min_n:
            continue
        f = linear_fit(dy[m], Y[m], X[m], Z[m] if Z is not None else None,
                       cluster[m] if cluster is not None else None, dt)
        rows.append(dict(window=w, n=int(m.sum()), b=f['b'], se_b=f['se_b'], c=f['c'], T=f['T'],
                         tau=f['tau'], n_relax=f['n_relax'], mu_X=X[m].mean(), mu_Y=Y[m].mean()))
    return pd.DataFrame(rows)


def robust_scale(a):
    med = np.nanmedian(a)
    s = 1.4826 * np.nanmedian(np.abs(a - med))
    return (a - med) / (s if s > 0 else np.nan)
