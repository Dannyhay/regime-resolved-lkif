#!/usr/bin/env python3
"""Two checks of the theory section.
(1) Table S5: covariance factor c_r and average derivative E_r[m_r'(Y)] for a bivariate Gaussian pair initialized in
    the upper fifth of the source.
(2) Split of the change of T when only b is doubled in dX = -l X dt + dW1, dY = (aY + bX) dt + s dW2: with w the share
    of Var(Y) due to X before doubling, c changes by the factor 2/(1+3w), so the covariance-factor term is half of the
    change at w -> 0, zero at w = 1/3 and of the opposite sign beyond.

Run from the repository root:  python code/theory_checks.py
Output: out/theory_truncation.csv, out/theory_double_b.csv
"""
import os
import numpy as np, pandas as pd
from scipy.linalg import solve_continuous_lyapunov
from scipy.stats import norm

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'out')
q = norm.ppf(0.8); y = np.linspace(-9, 9, 400001); dy = y[1] - y[0]; rows = []
for r in (0.60, 0.90, 0.98):
    s = np.sqrt(1 - r * r); z = (q - r * y) / s
    f = norm.pdf(y) * norm.sf(z) / 0.2                                   # density of Y given X > q
    L = np.exp(norm.logpdf(z) - norm.logsf(z)); m = r * y + s * L         # E[X | Y = y, X > q]
    dm = r - r * L * (L - z)                                             # its derivative
    E = lambda g: (g * f).sum() * dy
    c = (E(m * y) - E(m) * E(y)) / (E(y * y) - E(y) ** 2)
    rows.append(dict(rho=r, c_r=c, mean_derivative=E(dm), excess_pct=100 * (c / E(dm) - 1)))
A = pd.DataFrame(rows); A.to_csv(f'{OUT}/theory_truncation.csv', index=False); print(A.round(4).to_string(index=False))


def factors(b, s, a=-0.5, l=0.2):
    S = solve_continuous_lyapunov(np.array([[-l, 0], [b, a]]), -np.diag([1.0, s * s]))
    return S[0, 1] / S[1, 1], 1 - (s * s / (-2 * a)) / S[1, 1]


rows = []
for s in (100, 4, 2, 1.5, 1.155, 1.0, 0.7, 0.3):
    c1, w = factors(0.3, s); c2, _ = factors(0.6, s); dT = 0.6 * c2 - 0.3 * c1
    rows.append(dict(source_share_of_var=w, dT=dT, coefficient_term=0.5 * (c1 + c2) * 0.3, covfactor_term=0.45 * (c2 - c1),
                     covfactor_share=0.45 * (c2 - c1) / dT, c_ratio=c2 / c1, c_ratio_formula=2 / (1 + 3 * w)))
B = pd.DataFrame(rows); B.to_csv(f'{OUT}/theory_double_b.csv', index=False); print(B.round(4).to_string(index=False))
