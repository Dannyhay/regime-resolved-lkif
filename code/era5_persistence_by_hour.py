#!/usr/bin/env python3
"""Trappes, hour of day: does the persistence contrast explain the sign change of b_h?  (main text Sect. 5.5)

k_h is the slope of hourly temperature on soil moisture at hour h with the same controls (Z500, T850); the prediction is
b_h = k_h (phi_h - rho_h).  Intervals of k_h and of (fitted - predicted) come from 200 year-block bootstrap draws.

Run from the repository root:  python code/era5_persistence_by_hour.py      Needs out/era5_hourly_by_hour.csv
Output: out/era5_persistence_by_hour.csv
"""
import os
import numpy as np, pandas as pd
import era5_regime as er

d = er.load(); d = d[np.isfinite(d.dT)]
years = np.unique(d.year); G = len(years); fitted = pd.read_csv(os.path.join(er.OUT, 'era5_hourly_by_hour.csv')).set_index('hour')


def fit(q):
    Y, X, Z, H, dy, Xn = (q[c].to_numpy(float) for c in ('T', 'SM', 'Z', 'H', 'dT', 'SM_next'))
    o = np.ones(len(q)); c = lambda v: v - v.mean()
    a, b = np.linalg.lstsq(np.column_stack([o, c(Y), c(X), c(Z), c(H)]), dy, rcond=None)[0][1:3]
    k = np.linalg.lstsq(np.column_stack([o, c(X), c(Z), c(H)]), Y, rcond=None)[0][1]
    phi = np.corrcoef(X, Xn)[0, 1]
    return b, a, k, phi, k * (phi - 1 - a)


W = np.random.default_rng(1).integers(0, G, (200, G)); rows = []
for h in range(24):
    q = d[d.hour == h]; b, a, k, phi, pred = fit(q); by = [q[q.year == y] for y in years]
    B = np.array([fit(pd.concat([by[i] for i in w])) for w in W])
    k_lo, k_hi = np.percentile(B[:, 2], [2.5, 97.5]); m_lo, m_hi = np.percentile(B[:, 0] - B[:, 4], [2.5, 97.5])
    assert abs(b - fitted.b[h]) < 1e-8
    rows.append(dict(hour=h, b=b, t_b=fitted.t_b[h], a=a, phi=phi, k=k, k_lo=k_lo, k_hi=k_hi, b_pred=pred, diff_lo=m_lo, diff_hi=m_hi))
D = pd.DataFrame(rows); D.to_csv(os.path.join(er.OUT, 'era5_persistence_by_hour.csv'), index=False)
s = D.t_b.abs() > 2
print(D.round(3).to_string(index=False))
print(f'{s.sum()} hours with |t| > 2; sign predicted at {(np.sign(D.b) == np.sign(D.b_pred))[s].sum()}; interval of the difference excludes 0 at {((D.diff_lo > 0) | (D.diff_hi < 0))[s].sum()}')
