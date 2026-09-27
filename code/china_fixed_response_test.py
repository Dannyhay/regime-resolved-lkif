#!/usr/bin/env python3
"""Southeast China: how much the time-varying flow varies under one fixed linear response, and the power of the
fixed-response test (main text Sect. 5.2, Table S3).

GPP is generated along the observed 1982-2018 forcing paths from the linear response fitted on 2004-2018 (with the
same-month forcing response) and resampled 12-month blocks of the residual fields; every record passes through the same
centring, estimator and cell averaging as the observations.  Sets of NREP = 400 records:
  seed 1001 pointwise 2.5-97.5% band; seed 1002 reference distribution of the fraction of months outside; seed 2000
  unchanged response and, with the same innovations, eight changes of the lagged SM coefficient.
The peak-to-peak range uses the three unchanged sets (1200 records).

Run from the repository root:  python code/china_fixed_response_test.py     (about 15 min; NREP=20 for a test)
Output: out/china_power.csv, out/china_simulated_range.csv
"""
import os, time
import numpy as np, pandas as pd
import china_regime as cr

NREP = int(os.environ.get('NREP', 400))
raw, full, _ = cr.load_china(); P = cr.prepare(raw, 'China'); Fc = cr.full_record_anoms(P, full, '2004-2018')
ROW0, NM = cr.ROW0, cr.NM; disp = slice(ROW0, ROW0 + NM - 1)
law = cr.fit_null_law(P['cell'], nonlinear=False, same_month=True); rho = 1 + law['a']; base = cr.law_drift(law, Fc)
Fl = [Fc[v].T for v in ('SM', 'VPD', 'T', 'SSR')]; N, ncell = Fc['GPP'].shape
dates = pd.date_range('1982-01-01', periods=N, freq='MS')[:-1]


def simulate(seed, extra=0.0):
    """Cell-mean T_t over 2004-2018 for NREP synthetic records; `extra` is added to the drift."""
    rng = np.random.default_rng(seed); drift = base + extra; out = np.zeros((NREP, NM - 1))
    for s in range(0, NREP, 10):
        m = min(10, NREP - s)
        eps = np.stack([law['resid'][cr.mbb_index(rng, n=N - 1, pool=len(law['resid']))] for _ in range(m)])
        Y = np.zeros((m, N, ncell)); Y[:, 0] = Fc['GPP'][0]
        for t in range(N - 1): Y[:, t + 1] = rho * Y[:, t] + drift[t] + eps[:, t]
        for k in range(12): Y[:, k::12] -= Y[:, ROW0 + k:ROW0 + NM:12].mean(axis=1, keepdims=True)
        Yc = np.moveaxis(Y, 2, 1)
        out[s:s + m] = cr.mtvlk(Yc, *[np.broadcast_to(x, Yc.shape) for x in Fl], mode='fast', forward_only=True)['T_fwd'].mean(1)[:, disp]
    return out


t0 = time.time()
obs = cr.mtvlk(Fc['GPP'].T, *Fl, mode='direct', forward_only=True)['T_fwd'][:, disp].mean(0)
band, refset, ctrl = simulate(1001), simulate(1002), simulate(2000)
lo, hi = np.percentile(band, [2.5, 97.5], axis=0)
outside = lambda X: ((X < lo) | (X > hi)).mean(-1)
ref = outside(refset); pval = lambda f: (1 + (ref >= f).sum()) / (1 + len(ref))
reject = lambda X: np.mean([pval(f) <= 0.05 for f in outside(X)])

# simulated range against the observed range
X = np.vstack([band, refset, ctrl]); r = np.ptp(X, 1); R = np.ptp(obs)
rng_tab = pd.DataFrame([dict(n=len(X), obs_min=obs.min(), obs_max=obs.max(), obs_range=R, obs_mean=obs.mean(), n_range_ge_obs=int((r >= R).sum()),
                             n_both_signs=int(((X.min(1) < 0) & (X.max(1) > 0)).sum()), range_median=np.median(r), range_lo=np.percentile(r, 2.5),
                             range_hi=np.percentile(r, 97.5), mean_median=np.median(X.mean(1)), rel_range_obs=R / obs.mean(), rel_range_median=np.median(r / X.mean(1)))])
rng_tab.to_csv(os.path.join(cr.OUT, 'china_simulated_range.csv'), index=False); print(rng_tab.T.to_string(), flush=True)

# power: sustained change from January 2011, and a change confined to the 12 starts with the lowest regional mean SM
i0 = int(np.argmin(np.convolve(Fc['SM'].mean(1)[disp], np.ones(12) / 12, mode='valid')))
persistent = ((dates >= '2011-01-01') & (dates <= '2018-11-01')).astype(float)
temporary = np.zeros(N - 1); temporary[ROW0 + i0:ROW0 + i0 + 12] = 1
rows = [dict(scenario='unchanged', delta=0.0, rejection_rate=reject(ctrl)),
        dict(scenario='observed', delta=np.nan, frac_outside=outside(obs), p_value=pval(outside(obs)))]
for name, mask in (('persistent', persistent), ('temporary', temporary)):
    for d in (0.13, -0.13, 0.26, -0.26):
        rows.append(dict(scenario=name, delta=d, first=str(dates[mask > 0][0].date()), last=str(dates[mask > 0][-1].date()),
                         rejection_rate=reject(simulate(2000, d * mask[:, None] * Fc['SM'][:-1]))))
        print(rows[-1], f'{time.time() - t0:.0f}s', flush=True)
T = pd.DataFrame(rows); T['generator_b_SM'] = law['b_SM']; T['nrep'] = NREP
T.to_csv(os.path.join(cr.OUT, 'china_power.csv'), index=False); print(T.to_string())
