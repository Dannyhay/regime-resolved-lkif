# Southeast China and Amazon monthly series

Monthly time series of Siddique et al. (2026), https://doi.org/10.5194/esd-17-1551-2026, MATLAB v5 format (`scipy.io.loadmat`).

| file | variables | shape (months × cells) | period |
|---|---|---|---|
| `01-China_GPP.mat` | `GPP_China`, `SM_China`, `SSR_China`, `T_China`, `VPD_China` | 444 × 169 | Jan 1982 – Dec 2018 |
| `02-China_LAI.mat` | `LAI_China`, `SM_China`, `SSR_China`, `T_China`, `VPD_China` | 456 × 169 | Jan 1981 – Dec 2018 |
| `03-VPD_amazon.mat` … `08-GPP_amazon.mat` | one variable each: VPD, T, SSR, SM, LAI, GPP | 444 × 525 | Jan 1982 – Dec 2018 |

Southeast China: 114.25–117.25° E, 25.25–28.25° N, 169 cells at 0.25°. Amazon: 54–60° W, 10–15° S, 525 cells (521 with complete LAI).
In the China files the climate variables are anomalies and GPP/LAI are raw values; the Amazon files hold raw values. `code/china_regime.py` converts every variable to anomalies from its 2004–2018 calendar-month means.

Sources: GPP and LAI from GLASS (Liang et al., 2021, https://doi.org/10.1175/BAMS-D-18-0341.1), aggregated from 8-day to monthly; SM from ERA5-Land (0–289 cm, thickness-weighted); T, SSR and VPD from ERA5. Please cite Siddique et al. (2026) and the original products when you use these series.

Used by `code/china_regime.py` (Fig. 5, Fig. S2).
