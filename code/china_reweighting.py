#!/usr/bin/env python3
"""Southeast China: contribution of the change in regime frequencies to the change of the pooled flow (Table S2).

Each period (2004-2010, 2011-2018; transitions assigned to the year of their start) is refitted under the other
period's SM-tercile frequencies; intervals from 1000 draws that resample years within each period.

Run from the repository root:  python code/china_reweighting.py      Output: out/china_reweighting.csv
"""
import os
import numpy as np, pandas as pd
import china_regime as cr


def flow(W, w):
    """Weighted pooled estimate b*c of SM -> GPP | VPD, T, SSR."""
    sw = np.sqrt(w)[:, None]
    b = np.linalg.lstsq(W[:, :6] * sw, W[:, cr.DY] * sw[:, 0], rcond=None)[0][2]
    x, y = W[:, 2], W[:, 1]; n = w.sum(); mx, my = (w * x).sum() / n, (w * y).sum() / n
    return b * (w * (x - mx) * (y - my)).sum() / (w * (y - my) ** 2).sum()


def analyse(W, lab, year, mult=None):
    w0 = np.ones(len(W)) if mult is None else mult[year]
    per = {'A': year < 7, 'B': year >= 7}
    pi = {k: np.array([w0[m & (lab == r)].sum() for r in range(3)]) / w0[m].sum() for k, m in per.items()}

    def F(p, target):
        m = per[p]; return flow(W[m], w0[m] * (pi[target] / pi[p])[lab[m]])
    AA, AB, BA, BB = F('A', 'A'), F('A', 'B'), F('B', 'A'), F('B', 'B')
    return pi['A'][2], pi['B'][2], BB - AA, 0.5 * (AB - AA + BB - BA)


raw, _, _ = cr.load_china(); P = cr.prepare(raw, 'China'); rows = []
for name, S in (('regional', P['reg']), ('cells', P['cell'])):
    W, t, _ = cr.build_W(S, 'GPP'); lab, _ = cr.tercile_labels(S['SM']); lab = lab[:-1].T.reshape(-1).astype(int); year = t // 12
    a, b, dT, O = analyse(W, lab, year)
    rng = np.random.default_rng(42); bs = []
    for _ in range(1000):
        m = np.r_[np.bincount(rng.integers(0, 7, 7), minlength=7), np.bincount(rng.integers(7, 15, 8) - 7, minlength=8)].astype(float)
        try:
            with np.errstate(all='ignore'):
                u = analyse(W, lab, year, m)
        except np.linalg.LinAlgError:
            continue
        if np.isfinite(u).all(): bs.append((u[1] - u[0], u[2], u[3]))
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0); e = year < 7
    rows.append(dict(design=name, wet_early=int((lab[e] == 2).sum()), n_early=int(e.sum()), wet_late=int((lab[~e] == 2).sum()), n_late=int((~e).sum()),
                     d_occ=b - a, d_occ_lo=lo[0], d_occ_hi=hi[0], dT=dT, dT_lo=lo[1], dT_hi=hi[1], O_pool=O, O_lo=lo[2], O_hi=hi[2], n_boot=len(bs)))
R = pd.DataFrame(rows); R.to_csv(os.path.join(cr.OUT, 'china_reweighting.csv'), index=False); print(R.round(4).T.to_string())
