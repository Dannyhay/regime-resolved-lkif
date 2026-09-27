#!/usr/bin/env python3
"""Table B1: the persistence-contrast identities b = k (phi - rho) and T = k^2 Var(X)/Var(Y) (phi - rho) on synthetic data.

Y_t = M_t + k X_t with M and X independent Ornstein-Uhlenbeck processes (relaxation rates lamY and lamX
per day, unit noise), sampled daily for 4000 days (exact AR(1) discretisation, stationary start),
200 independent replicates per case.  The increment regression Y_{t+1} - Y_t = alpha + a Y_t + b X_t + e gives b and a; phi is the lag-1
autocorrelation of X and rho = 1 + a.  b_cont = k (lamY - lamX) is the continuous-time limit and
b_disc = k (exp(-lamX) - exp(-lamY)) the exact daily value.  The table reports replicate means, and the
replicate standard deviation of b (b_sd), i.e. the sampling error of one 4000-day record.

Run from the repository root:  python code/persistence_contrast_check.py
Output: out/synth_fast_channel_check.csv
"""
import os
import numpy as np
from scipy.signal import lfilter
import pandas as pd

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'out')
os.makedirs(OUT, exist_ok=True)
N = 4000
NREP = 200
CASES = [(0.05, 0.25, -1.0), (1.5, 0.30, 0.3), (0.30, 0.30, 0.5), (2.0, 0.25, -0.5)]   # (lamX, lamY, k)


def ou(rng, lam, n, nrep):
    """nrep daily samples of dZ = -lam Z dt + dW (exact discretisation), started from the stationary law."""
    e = np.exp(-lam)
    s = np.sqrt((1 - e * e) / (2 * lam))
    eps = s * rng.standard_normal((nrep, n))
    z0 = rng.standard_normal(nrep) / np.sqrt(2 * lam)
    return lfilter([1.0], [1.0, -e], eps, axis=1, zi=(e * z0)[:, None])[0]


rows = []
for i, (lamX, lamY, k) in enumerate(CASES):
    rng = np.random.default_rng(100 + i)
    X = ou(rng, lamX, N, NREP)
    M = ou(rng, lamY, N, NREP)
    Y = M + k * X
    R = []
    for r in range(NREP):
        dY = np.diff(Y[r])
        A = np.column_stack([np.ones(N - 1), Y[r, :-1], X[r, :-1]])
        _, a, b = np.linalg.lstsq(A, dY, rcond=None)[0]
        phi = np.corrcoef(X[r, :-1], X[r, 1:])[0, 1]
        C = np.cov(X[r, :-1], Y[r, :-1])
        rhoM = np.corrcoef(M[r, :-1], M[r, 1:])[0, 1]
        R.append((b, a, phi, 1 + a, k * (phi - (1 + a)), b * C[0, 1] / C[1, 1], k * k * C[0, 0] / C[1, 1] * (phi - rhoM)))
    R = np.array(R)
    rows.append(dict(lamX=lamX, lamY=lamY, k=k, b_fit=R[:, 0].mean(), b_sd=R[:, 0].std(ddof=1), a_fit=R[:, 1].mean(),
                     b_cont=k * (lamY - lamX), b_disc=k * (np.exp(-lamX) - np.exp(-lamY)),
                     phi=R[:, 2].mean(), rho=R[:, 3].mean(), b_kphirho=R[:, 4].mean(),
                     T_fit=R[:, 5].mean(), T_pred=R[:, 6].mean()))

df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT, 'synth_fast_channel_check.csv'), index=False)
print(df.round(3).to_string(index=False))
