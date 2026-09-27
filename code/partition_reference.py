#!/usr/bin/env python3
"""Between-regime share of Cov(X, Y) against the single-line reference S0 (main text, Eq. 7), and the signed
within-regime departures D_r for the TSMP quintiles (Table S4).

Run from the repository root:  python code/partition_reference.py
Output: out/partition_reference.csv, out/tsmp_signed_contributions.csv
"""
import numpy as np, pandas as pd
from _partial import load_until
import china_regime as cr, era5_regime as er

rows = []


def shares(X, Y, lab, w=None):
    w = np.ones(len(X)) if w is None else w
    W = w.sum(); mx, my = (w * X).sum() / W, (w * Y).sum() / W
    cov = (w * (X - mx) * (Y - my)).sum() / W; vx = (w * (X - mx) ** 2).sum() / W
    sb = s0 = 0.0; D = []
    for r in np.unique(lab):
        m = lab == r; wr = w[m]; pr = wr.sum() / W
        x, y = (wr * X[m]).sum() / wr.sum(), (wr * Y[m]).sum() / wr.sum()
        sb += pr * (x - mx) * (y - my); s0 += pr * (x - mx) ** 2
        D.append(pr * ((wr * (X[m] - x) * (Y[m] - y)).sum() - cov / vx * (wr * (X[m] - x) ** 2).sum()) / wr.sum())
    return sb / cov, s0 / vx, np.array(D), cov


def add(name, X, Y, lab):
    s, s0, _, cov = shares(X, Y, lab)
    rows.append(dict(record=name, S=s, S0=s0, diff_pp=100 * (s - s0), cov=cov))


# TSMP: quintiles and terciles; year-block bootstrap (500 draws) of S - S0 and D_r for the quintiles
g = load_until('tsmp_regime.py', 'pooled = {}')
dc, ident = g['dc'], g['ident']
X, Y = dc.SM.to_numpy()[ident], dc['T'].to_numpy()[ident]
for nm, lb in (('TSMP quintiles', 'q5'), ('TSMP terciles', 't3')):
    add(nm, X, Y, dc[lb].to_numpy()[ident])
lab = dc.q5.to_numpy()[ident]; yr = dc.yi.to_numpy()[ident]; G = yr.max() + 1
rng = np.random.default_rng(42); d, Ds = [], []
for _ in range(500):
    w = np.bincount(rng.integers(0, G, G), minlength=G)[yr].astype(float)
    s, s0, D, _ = shares(X, Y, lab, w); d.append(100 * (s - s0)); Ds.append(D)
rows[0]['diff_lo'], rows[0]['diff_hi'] = np.percentile(d, [2.5, 97.5])
_, _, D, _ = shares(X, Y, lab)
pd.DataFrame(dict(quintile=range(1, 6), D=D, lo=np.percentile(Ds, 2.5, 0), hi=np.percentile(Ds, 97.5, 0))).to_csv(
    f"{g['OUT']}/tsmp_signed_contributions.csv", index=False)

# Southeast China: regional series and stacked cells (same rows and thresholds as china_regime.py)
raw, _, _ = cr.load_china(); P = cr.prepare(raw, 'China')
for nm, S in (('SE China regional', P['reg']), ('SE China cells', P['cell'])):
    W, t, cell = cr.build_W(S, 'GPP'); lb, _ = cr.tercile_labels(S['SM'])
    add(nm, W[:, 2 + cr.SIDX['SM']], W[:, 1], lb[:-1].T.reshape(-1))

# Trappes, daily terciles
gd = er.daily_table(er.load()); gd = gd[np.isfinite(gd.dT)]
x = gd.SM.to_numpy(); q = np.quantile(x, [1 / 3, 2 / 3])
add('Trappes daily terciles', x, gd['T'].to_numpy(), np.where(x <= q[0], 0, np.where(x <= q[1], 1, 2)))

T = pd.DataFrame(rows); T.to_csv(f"{g['OUT']}/partition_reference.csv", index=False)
print(T.round(4).to_string(index=False)); print('D_r', D.round(5))
