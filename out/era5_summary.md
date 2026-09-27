# ERA5 heatwave-core site (Trappes Z>3 mask): regime-resolved linear LKIF SM -> T, JJA 1979-2022

Increment regression dT_t = a T_t + b SM_t + g1 Z_t + g2 H_t + const + e (physical units: T degC, SM m3 m-3, Z m, H degC), within a summer; T = b c with c = Cov(SM, T)/Var(T) inside the stratum. b is in K per unit time per m3 m-3 (hourly: K h-1 per m3 m-3; daily: K d-1 per m3 m-3); T in 1/time. SEs cluster-robust by year (44 clusters) unless stated; single-window SEs HC1; CIs from a year-block bootstrap (B = 500, seed 0, percentile 95%). phi = lag-1 autocorrelation of SM at the sampling step inside the stratum; rho = 1 + a dt. Source: `python3 code/era5_regime.py`; every number below is read from out/era5_*.csv.

## Headline findings

1. Hourly, pooled over all hours: b = -0.281 +/- 0.051 K h-1 per m3 m-3 (t = -5.5), a = -0.0305 h-1 (tau = 32.8 h, h = 0.0305, rho = 0.9695), c = -0.0030, T = +0.00085 h-1; phi(SM, 1 h) = 0.99997; residual lag-1 = +0.814; n = 97108, n_relax = 2961.
2. Hour of day as the regime: b_h is negative with |t| > 2 at 06-15, 18-20 UTC, positive with |t| > 2 at 00-04, 22-23 UTC, and not distinguishable from zero at 05, 16-17, 21 UTC. Range of b_h: -2.00 (at 06 UTC) to +1.46 (at 04 UTC). a_h ranges -0.2359 to +0.0456 h-1 (a_h > 0, i.e. no relaxation inside the stratum, at 00-03, 08-10, 23 UTC); phi_h is 0.99995-0.99999 at every hour, so phi_h - rho_h = -a_h dt to 5 decimals. Under b = k (phi - rho) with one sensitivity k, b_h would take the sign of -a_h at every hour; among the hours with |t| > 2, sign(b_h) = sign(-a_h) at 04, 08-10, 22 UTC and the opposite at 00-03, 06-07, 11-15, 18-20, 23 UTC. That comparison assumes k > 0; the same-hour slope k_h is in fact negative at every hour, so the pattern has to be judged with k_h (code/era5_persistence_by_hour.py: the contrast gives part of the sign pattern but not its size). Mixture sum_h pi_h T_h = +0.00159 vs pooled T = +0.00085 h-1.
3. Three diurnal harmonics as extra controls change the pooled b from -0.281 to -0.403 (se 0.054) and the residual lag-1 from +0.81 to +0.48: they absorb the diurnal mean of dT but not the hour dependence of the coupling itself, so the harmonic-controlled pooled b is still a mixture of the daytime law (-2.00 to -0.71) and the night-time law (+0.36 to +1.46). Inside the z_T bins the harmonics do remove most of the intercept part of the composition artefact: b(>2) goes from +0.289 (pooled) to -1.168 (harmonics) against -1.194 inside 13-16 UTC, and b((1,2]) from +0.057 to -1.043 against -0.802; in the modal bin they leave -0.280 against -0.511 inside 13-16 UTC.
4. Composition artefact (bins of the target state z_T, the rule deliberately broken): pooled over hours, b in the hot tail (z_T > 2) is +0.289 against -0.290 in the modal bin (-1,0] (difference +0.579 [+0.197, +1.065]). The share of 13-16 UTC hours rises from 1% in the coldest bin to 52% in the hot tail. Inside the 13-16 UTC stratum the same contrast is -0.682 [-1.488, +0.236] (b_hot = -1.194, b_ref = -0.511); with three harmonics but no stratification it is -0.888 [-1.388, -0.334]. The pooled hot-tail change (b vanishing or reversing sign as z_T rises) does NOT survive stratification: within the afternoon stratum b keeps its sign in every bin with n > 200, its point estimate is stronger in the hot tail (the opposite direction to the pooled pattern) and the hot-tail contrast is not distinguishable from zero (bootstrap CI spans zero); the pooled pattern is a mixture of the day and night laws weighted by the afternoon share of each bin.
5. Daily (44 summers pooled): b = -4.25 +/- 0.85 K d-1 per m3 m-3 (t = -5.0), a = -0.368 d-1 (tau = 2.72 d, rho = 0.632), c = -0.0061, T = +0.0260 d-1, phi(SM, 1 d) = 0.998, residual lag-1 = +0.247, n = 4004, n_relax = 1472. SM terciles: b_dry/b_wet = 0.32 [-1.39, 1.86], H_law (b_dry = b_mid = b_wet) cluster-robust Wald chi2(2) = 1.88, p = 0.391; between-tercile share of Cov(SM, T) = 0.866.
6. Ten-day windows: median |t| on b_w = 1.19 over all 352 windows (1.14 over the 308 full-length ones); 20 d 1.17, 30 d 1.19, 46 d 1.03, whole summer 1.03, pooled 44 summers 5.0 (HC1 within windows; classical 1.00/1.08/1.08/0.98/1.10, HC3 0.59/0.93/1.01/0.96/0.99). Median n_relax per 10-day window = 10.2 (with each window's own a_w; 10 d / tau_pooled = 3.7). Share of 10-day windows with |t| > 2: 0.30.
7. Early August 2003 (window 6, 4-13 Aug, n = 10 daily increments): free b_w = +276.1 (HC1 se 36.9, t = +7.48), c_w = -0.0014, T_free = -0.378 d-1, rank 40 of 44 (c_w rank 24 of 44 by most negative; mean T rank 1). Fixed-law prediction b_fixed c_w = +0.0057 d-1 (b_fixed = -4.17 +/- 0.86 from the other 43 summers), rank 24 of 44. Shapley split of T_2003 - T_ref (ref = median other early August, 2016, T_ref = +0.0289): dT = -0.407 = law +0.007 + occupancy -0.414 (law share -0.02). n_relax = 3.7 with tau_fixed = 2.71 d (the window's own a_w = +0.66 d-1 is positive: no relaxation inside the window, tau undefined). 95% CI of the 2003 b_w: HC1 t(5) [+181.2, +371.0], wild bootstrap [-21.1, +573.0] (width 594.1, i.e. 142.5 x |b_fixed|); T_free CI [-0.785, +0.029]. Year-block bootstrap of b for the early-August window pooled over the 44 years: -2.44 [-5.86, +0.48].

## 1. Hourly pooled fits (dt = 1 h, n = all within-summer hourly increments)

| model | n | a (h-1) | se_a | tau (h) | h | rho | b (K h-1 per m3 m-3) | se_b | t | 95% CI (boot) | c | T (h-1) | 95% CI T (boot) | phi(SM) | rho1(resid) | n_relax |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pooled_all_hours | 97108 | -0.03049 | 0.00036 | 32.8 | 0.0305 | 0.9695 | -0.2806 | 0.0509 | -5.5 | [-0.3764, -0.1854] | -0.0030 | +0.00085 | [+0.00048, +0.00130] | 0.99997 | +0.814 | 2961 |
| pooled_3_harmonics | 97108 | -0.04756 | 0.00126 | 21.0 | 0.0476 | 0.9524 | -0.4027 | 0.0538 | -7.5 | [-0.5056, -0.2975] | -0.0030 | +0.00122 | [+0.00080, +0.00172] | 0.99997 | +0.485 | 4619 |

## 1. Hour-of-day regimes (regime = UTC hour at the start of the increment)

| hour | n | b_h | se_b | t | 95% CI (boot) | sign | a_h (h-1) | tau_h (h) | rho_h | phi_h(SM) | c_h | T_h (h-1) | rho1 | n_relax | mean T | sd T | sd SM |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 00 | 4048 | +0.6696 | 0.1610 | +4.2 | [+0.3229, +0.9632] | pos | +0.01166 | inf | 1.0117 | 0.99999 | -0.0061 | -0.00408 | +0.080 | nan | 15.4 | 3.07 | 0.0485 |
| 01 | 4048 | +0.5653 | 0.1564 | +3.6 | [+0.2306, +0.8467] | pos | +0.01149 | inf | 1.0115 | 0.99999 | -0.0060 | -0.00339 | +0.079 | nan | 14.9 | 3.04 | 0.0485 |
| 02 | 4048 | +0.4317 | 0.1164 | +3.7 | [+0.2168, +0.6769] | pos | +0.00618 | inf | 1.0062 | 0.99999 | -0.0059 | -0.00255 | +0.061 | nan | 14.4 | 3.00 | 0.0485 |
| 03 | 4048 | +0.3618 | 0.1250 | +2.9 | [+0.1086, +0.6207] | pos | +0.00932 | inf | 1.0093 | 0.99999 | -0.0058 | -0.00211 | +0.044 | nan | 14.0 | 2.97 | 0.0484 |
| 04 | 4048 | +1.4580 | 0.2668 | +5.5 | [+1.0026, +2.0493] | pos | -0.04369 | 22.9 | 0.9563 | 0.99998 | -0.0058 | -0.00840 | +0.236 | 177 | 13.7 | 2.95 | 0.0484 |
| 05 | 4048 | +0.4628 | 0.5540 | +0.8 | [-0.5578, +1.7836] | ns | -0.20337 | 4.9 | 0.7966 | 0.99998 | -0.0055 | -0.00256 | +0.398 | 823 | 13.7 | 2.85 | 0.0484 |
| 06 | 4048 | -2.0030 | 0.4124 | -4.9 | [-2.7634, -1.2296] | neg | -0.23590 | 4.2 | 0.7641 | 0.99998 | -0.0055 | +0.01102 | +0.198 | 955 | 14.6 | 2.73 | 0.0484 |
| 07 | 4048 | -1.2986 | 0.3153 | -4.1 | [-1.9105, -0.6573] | neg | -0.02025 | 49.4 | 0.9797 | 0.99997 | -0.0055 | +0.00720 | +0.195 | 82 | 15.9 | 2.86 | 0.0484 |
| 08 | 4048 | -0.9659 | 0.2461 | -3.9 | [-1.4703, -0.4345] | neg | +0.04555 | inf | 1.0456 | 0.99997 | -0.0053 | +0.00511 | +0.164 | nan | 17.2 | 3.11 | 0.0484 |
| 09 | 4048 | -0.8828 | 0.1977 | -4.5 | [-1.2923, -0.4775] | neg | +0.03719 | inf | 1.0372 | 0.99998 | -0.0050 | +0.00441 | +0.070 | nan | 18.5 | 3.38 | 0.0484 |
| 10 | 4048 | -1.0327 | 0.1591 | -6.5 | [-1.3337, -0.7283] | neg | +0.00910 | inf | 1.0091 | 0.99997 | -0.0048 | +0.00491 | +0.006 | nan | 19.6 | 3.64 | 0.0484 |
| 11 | 4048 | -0.8510 | 0.1587 | -5.4 | [-1.1661, -0.5458] | neg | -0.01713 | 58.4 | 0.9829 | 0.99997 | -0.0046 | +0.00393 | +0.007 | 69 | 20.5 | 3.84 | 0.0484 |
| 12 | 4048 | -0.8193 | 0.1867 | -4.4 | [-1.2023, -0.4451] | neg | -0.03058 | 32.7 | 0.9694 | 0.99996 | -0.0045 | +0.00371 | +0.006 | 124 | 21.2 | 3.98 | 0.0483 |
| 13 | 4048 | -1.1300 | 0.1932 | -5.8 | [-1.4964, -0.7531] | neg | -0.04600 | 21.7 | 0.9540 | 0.99995 | -0.0045 | +0.00507 | +0.019 | 186 | 21.7 | 4.07 | 0.0483 |
| 14 | 4048 | -0.7082 | 0.1690 | -4.2 | [-1.0404, -0.3819] | neg | -0.05680 | 17.6 | 0.9432 | 0.99996 | -0.0045 | +0.00319 | +0.019 | 230 | 22.0 | 4.12 | 0.0483 |
| 15 | 4048 | -0.7376 | 0.2002 | -3.7 | [-1.1128, -0.3626] | neg | -0.06449 | 15.5 | 0.9355 | 0.99996 | -0.0045 | +0.00331 | +0.021 | 261 | 22.0 | 4.16 | 0.0483 |
| 16 | 4048 | -0.3420 | 0.1975 | -1.7 | [-0.7373, +0.1014] | ns | -0.05152 | 19.4 | 0.9485 | 0.99995 | -0.0045 | +0.00155 | +0.016 | 209 | 21.8 | 4.15 | 0.0483 |
| 17 | 4048 | -0.1234 | 0.1651 | -0.7 | [-0.4350, +0.2500] | ns | -0.06477 | 15.4 | 0.9352 | 0.99997 | -0.0046 | +0.00057 | +0.110 | 262 | 21.4 | 4.10 | 0.0483 |
| 18 | 4048 | -1.1461 | 0.3831 | -3.0 | [-1.9147, -0.3862] | neg | -0.13841 | 7.2 | 0.8616 | 0.99998 | -0.0048 | +0.00546 | +0.100 | 560 | 20.7 | 3.93 | 0.0484 |
| 19 | 4048 | -1.2350 | 0.2660 | -4.6 | [-1.7690, -0.7578] | neg | -0.12672 | 7.9 | 0.8733 | 0.99998 | -0.0051 | +0.00625 | +0.271 | 513 | 19.5 | 3.71 | 0.0484 |
| 20 | 4048 | -0.6734 | 0.2128 | -3.2 | [-1.1647, -0.3376] | neg | -0.07015 | 14.3 | 0.9299 | 0.99998 | -0.0056 | +0.00376 | +0.211 | 284 | 18.4 | 3.44 | 0.0484 |
| 21 | 4048 | +0.1459 | 0.1807 | +0.8 | [-0.2666, +0.4627] | ns | -0.02217 | 45.1 | 0.9778 | 0.99998 | -0.0059 | -0.00086 | +0.154 | 90 | 17.4 | 3.28 | 0.0484 |
| 22 | 4048 | +0.6648 | 0.1668 | +4.0 | [+0.3007, +0.9733] | pos | -0.00039 | 2571.9 | 0.9996 | 0.99998 | -0.0060 | -0.00402 | +0.099 | 2 | 16.7 | 3.18 | 0.0484 |
| 23 | 4004 | +0.5618 | 0.1433 | +3.9 | [+0.2447, +0.8253] | pos | +0.00804 | inf | 1.0080 | 0.99999 | -0.0061 | -0.00342 | +0.050 | nan | 16.0 | 3.11 | 0.0483 |

Sign pattern: b_h < 0 with |t| > 2 at 06-15, 18-20 UTC; b_h > 0 with |t| > 2 at 00-04, 22-23 UTC; |t| <= 2 at 05, 16-17, 21 UTC.

## 2. Composition artefact: bins of robust-scaled T_t (target state; the rule deliberately broken)

z_T = (T - median)/(1.4826 MAD) over the whole hourly record. "pooled_all_hours" = all 24 hours in the bin; "pooled_3_harmonics" = same with sin/cos of 1-3 cycles per day as extra controls; "afternoon_13_16_UTC" = only increments starting at 13, 14, 15, 16 UTC, with hour dummies. afternoon_share = fraction of the bin's hours that start at 13-16 UTC.

| z_T bin | model | n | afternoon share | b | se_b | t | 95% CI (boot) | a (h-1) | tau (h) | phi | c | T (h-1) | mean T | sd T | sd SM |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| <=-1 | pooled_all_hours | 13026 | 0.01 | -0.6952 | 0.0874 | -8.0 | [-0.8806, -0.5251] | -0.0613 | 16.3 | 0.99999 | -0.0047 | +0.00324 | 11.4 | 1.42 | 0.0468 |
| <=-1 | pooled_3_harmonics | 13026 | 0.01 | -0.3081 | 0.1529 | -2.0 | [-0.6183, +0.0169] | -0.0810 | 12.3 | 0.99999 | -0.0047 | +0.00144 | 11.4 | 1.42 | 0.0468 |
| <=-1 | afternoon_13_16_UTC | 81 | 1.00 | +1.5230 | 1.7714 | +0.9 | [-1.9627, +6.8151] | -0.0383 | 26.1 | 0.99986 | -0.0060 | -0.00914 | 12.2 | 0.65 | 0.0370 |
| (-1,0] | pooled_all_hours | 35514 | 0.06 | -0.2901 | 0.0536 | -5.4 | [-0.4004, -0.1862] | -0.0315 | 31.8 | 0.99998 | -0.0036 | +0.00104 | 15.5 | 1.25 | 0.0483 |
| (-1,0] | pooled_3_harmonics | 35514 | 0.06 | -0.2801 | 0.0835 | -3.4 | [-0.4394, -0.1386] | -0.0512 | 19.5 | 0.99998 | -0.0036 | +0.00100 | 15.5 | 1.25 | 0.0483 |
| (-1,0] | afternoon_13_16_UTC | 2171 | 1.00 | -0.5114 | 0.2823 | -1.8 | [-1.1788, +0.0207] | -0.0823 | 12.2 | 0.99993 | -0.0053 | +0.00270 | 16.1 | 1.07 | 0.0458 |
| (0,1] | pooled_all_hours | 30663 | 0.22 | -0.2818 | 0.0622 | -4.5 | [-0.4059, -0.1699] | -0.0319 | 31.3 | 0.99997 | -0.0020 | +0.00058 | 19.5 | 1.25 | 0.0464 |
| (0,1] | pooled_3_harmonics | 30663 | 0.22 | -0.4715 | 0.0843 | -5.6 | [-0.6339, -0.3072] | -0.0448 | 22.3 | 0.99997 | -0.0020 | +0.00096 | 19.5 | 1.25 | 0.0464 |
| (0,1] | afternoon_13_16_UTC | 6609 | 1.00 | -0.4727 | 0.1439 | -3.3 | [-0.7441, -0.1956] | -0.0616 | 16.2 | 0.99995 | -0.0050 | +0.00234 | 19.9 | 1.23 | 0.0463 |
| (1,2] | pooled_all_hours | 13438 | 0.37 | +0.0571 | 0.1137 | +0.5 | [-0.1353, +0.2799] | -0.0251 | 39.9 | 0.99996 | -0.0026 | -0.00015 | 23.8 | 1.24 | 0.0446 |
| (1,2] | pooled_3_harmonics | 13438 | 0.37 | -1.0435 | 0.1610 | -6.5 | [-1.3518, -0.7412] | -0.0433 | 23.1 | 0.99996 | -0.0026 | +0.00267 | 23.8 | 1.24 | 0.0446 |
| (1,2] | afternoon_13_16_UTC | 4995 | 1.00 | -0.8023 | 0.2111 | -3.8 | [-1.1854, -0.3738] | -0.0275 | 36.4 | 0.99995 | -0.0040 | +0.00319 | 24.0 | 1.26 | 0.0453 |
| >2 | pooled_all_hours | 4467 | 0.52 | +0.2889 | 0.2008 | +1.4 | [-0.0954, +0.7508] | -0.0086 | 116.9 | 0.99997 | -0.0053 | -0.00153 | 28.7 | 2.08 | 0.0388 |
| >2 | pooled_3_harmonics | 4467 | 0.52 | -1.1681 | 0.2306 | -5.1 | [-1.6111, -0.6373] | -0.0610 | 16.4 | 0.99997 | -0.0053 | +0.00619 | 28.7 | 2.08 | 0.0388 |
| >2 | afternoon_13_16_UTC | 2336 | 1.00 | -1.1939 | 0.3736 | -3.2 | [-1.9192, -0.3851] | -0.0519 | 19.3 | 0.99996 | -0.0051 | +0.00607 | 28.9 | 2.20 | 0.0400 |

Hot-tail contrast b(>2) - b((-1,0]) with year-block bootstrap CI:

| model | b(>2) | b((-1,0]) | difference | 95% CI | ratio | 95% CI |
|---|---|---|---|---|---|---|
| pooled_all_hours | +0.2889 | -0.2901 | +0.5789 | [+0.1974, +1.0646] | -1.00 | [-3.14, 0.35] |
| pooled_3_harmonics | -1.1681 | -0.2801 | -0.8880 | [-1.3876, -0.3341] | 4.17 | [1.81, 10.06] |
| afternoon_13_16_UTC | -1.1939 | -0.5114 | -0.6825 | [-1.4882, +0.2363] | 2.33 | [-19.19, 11.37] |

Hour-of-day mixture per bin (share of hours in the bin, %):

| z_T bin | n | 00 | 01 | 02 | 03 | 04 | 05 | 06 | 07 | 08 | 09 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| <=-1 | 13026 | 7 | 9 | 10 | 12 | 13 | 13 | 10 | 5 | 2 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 2 | 3 | 4 | 5 |
| (-1,0] | 35514 | 6 | 6 | 6 | 6 | 5 | 5 | 6 | 7 | 6 | 5 | 3 | 2 | 2 | 2 | 1 | 1 | 2 | 2 | 2 | 3 | 4 | 5 | 6 | 6 |
| (0,1] | 30663 | 3 | 2 | 2 | 2 | 1 | 1 | 2 | 3 | 4 | 5 | 6 | 6 | 6 | 6 | 5 | 5 | 5 | 6 | 6 | 6 | 6 | 5 | 4 | 3 |
| (1,2] | 13438 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 2 | 4 | 6 | 7 | 8 | 9 | 9 | 10 | 9 | 9 | 8 | 6 | 4 | 3 | 2 | 1 |
| >2 | 4467 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 4 | 7 | 10 | 12 | 13 | 14 | 13 | 11 | 8 | 4 | 1 | 1 | 0 | 0 |

## 3. Daily fits (dt = 1 d, daily means of the hourly fields)

| model | n | a (d-1) | se_a | tau (d) | h | rho | b (K d-1 per m3 m-3) | se_b | t | 95% CI (boot) | c | T (d-1) | 95% CI T | phi(SM) | rho1(resid) | n_relax |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pooled_44_summers | 4004 | -0.3677 | 0.0289 | 2.72 | 0.368 | 0.632 | -4.248 | 0.846 | -5.0 | [-5.919, -2.710] | -0.0061 | +0.0260 | [+0.0144, +0.0403] | 0.998 | +0.247 | 1472 |
| fixed_law_excl_2003 | 3913 | -0.3689 | 0.0298 | 2.71 | 0.369 | 0.631 | -4.170 | 0.860 | -4.9 | [-5.885, -2.627] | -0.0060 | +0.0249 | [+0.0131, +0.0385] | 0.998 | +0.250 | 1444 |

SM terciles (daily JJA, thresholds 0.2485 and 0.2976 m3 m-3, label at t on the source):

| regime | n | pi | b | se_b | t | 95% CI (boot) | c | T (d-1) | a (d-1) | tau (d) | rho | phi(SM) | n_relax | rho1 | mean SM | sd SM | sd T |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dry | 1335 | 0.333 | -1.831 | 3.437 | -0.5 | [-8.110, +5.438] | -0.0011 | +0.0021 | -0.3084 | 3.24 | 0.692 | 0.984 | 412 | +0.218 | 0.2232 | 0.0178 | 3.16 |
| mid | 1334 | 0.333 | -7.613 | 2.884 | -2.6 | [-12.969, -1.869] | -0.0005 | +0.0040 | -0.3845 | 2.60 | 0.616 | 0.977 | 513 | +0.228 | 0.2727 | 0.0146 | 2.92 |
| wet | 1335 | 0.333 | -5.784 | 1.876 | -3.1 | [-9.935, -2.165] | -0.0012 | +0.0072 | -0.4265 | 2.34 | 0.574 | 0.989 | 569 | +0.296 | 0.3315 | 0.0244 | 2.74 |

- H_law (all three b_r equal): cluster-robust Wald chi2(2) = 1.88, p = 0.391. b_dry/b_wet = 0.32 [-1.39, 1.86].
- Cov(SM, T) = -0.0619 = within -0.0083 + between -0.0536; between share = 0.866. Mixture sum_r pi_r T_r = +0.0044 vs pooled T = +0.0260 d-1.

## 3. Windows within summers

Ten-day windows: window k (k = 1..8) starts on 4 Aug - 10 (6 - k) days, so k = 1 is 15-24 Jun, k = 6 is 4-13 Aug and k = 8 is 24 Aug-2 Sep, truncated to 24-31 Aug by the JJA record (8 days, 7 increments; flagged as not full-length). Rows are increments whose start day is in the window; each window is fitted with [1, T, SM, Z, H] and HC1 SEs. 20/30/46-day windows tile from 1 June and only full-length windows are kept (a window ending on 31 Aug has L - 1 increments); "summer" is one fit per year (91 increments); "pooled" stacks the 44 summers (cluster SE by year).

| length | windows | full-length | median abs(t), HC1 | same, full-length only | median abs(t), classical | median abs(t), HC3 | share abs(t) > 2 | median n | median n_relax | median se_b (HC1) | IQR of b |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 10 | 352 | 308 | 1.19 | 1.14 | 1.00 | 0.59 | 0.30 | 10 | 10.2 | 106.99 | 244.9 |
| 20 | 176 | 176 | 1.17 | 1.17 | 1.08 | 0.93 | 0.24 | 20 | 15.9 | 42.49 | 104.6 |
| 30 | 132 | 132 | 1.19 | 1.19 | 1.08 | 1.01 | 0.20 | 30 | 20.8 | 26.30 | 53.0 |
| 46 | 88 | 88 | 1.03 | 1.03 | 0.98 | 0.96 | 0.20 | 46 | 26.0 | 16.86 | 36.6 |
| summer | 44 | 44 | 1.03 | 1.03 | 1.10 | 0.99 | 0.20 | 91 | 42.6 | 7.22 | 13.5 |
| pooled | 1 | 1 | 5.02 | 5.02 | nan | nan | 1.00 | 4004 | 1472.1 | 0.85 | nan |

Under the null of no within-window signal with n - 5 degrees of freedom, the median of |t| would be about 0.7 (t with 5 dof) to 0.68 (normal); the HC1 values above are inflated by the small-sample bias of the sandwich estimator (max leverage in 10-row windows is often > 0.9), which is why the classical and HC3 columns are also given. The flat profile across 10-46 days and the whole summer, against the pooled value, is the result.

Ten-day windows, distribution of b_w over the 352 windows: median +4.06, IQR [-120.76, +124.10], share with b_w < 0: 0.48; window 6 (early August) across years: median b_w -12.91, median c_w -0.0014, median T_w +0.0287. 2003 windows: k1 b=+30.4 (t +0.8), k2 b=-718.7 (t -1.5), k3 b=+127.2 (t +0.6), k4 b=+148.2 (t +5.0), k5 b=+30.3 (t +1.1), k6 b=+276.1 (t +7.5), k7 b=+12.6 (t +0.0), k8 b=-340.0 (t -1.2).

## 4. Early-August window (4-13 Aug) across the 44 years: free T_w vs fixed-law occupancy null

b_fixed = -4.170 +/- 0.860 K d-1 per m3 m-3 and a_fixed = -0.3689 d-1 (tau_fixed = 2.71 d) from the daily fit on all summers except 2003. T_fixed,w = b_fixed c_w. Ranks are among the 44 years, 1 = largest T (or most negative c / b).

| year | n | b_w | se_b (HC1) | t | c_w | T_free | rank | T_fixed | rank | a_w | tau_w (d) | n_relax | phi_w | mean T | mean SM |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1979 | 10 | +230.58 | 65.59 | +3.52 | -0.0002 | -0.0522 | 32 | +0.0009 | 36 | -1.124 | 0.9 | 11.2 | 0.638 | 17.6 | 0.2759 |
| 1980 | 10 | +171.90 | 177.50 | +0.97 | +0.0012 | +0.1983 | 13 | -0.0048 | 42 | -1.851 | 0.5 | 18.5 | 0.708 | 17.9 | 0.3437 |
| 1981 | 10 | -133.14 | 103.87 | -1.28 | -0.0009 | +0.1140 | 17 | +0.0036 | 31 | -1.236 | 0.8 | 12.4 | 0.576 | 18.7 | 0.3516 |
| 1982 | 10 | +120.60 | 60.21 | +2.00 | -0.0007 | -0.0871 | 33 | +0.0030 | 33 | +0.492 | inf | nan | 0.950 | 18.6 | 0.2474 |
| 1983 | 10 | +94.71 | 61.21 | +1.55 | -0.0014 | -0.1322 | 35 | +0.0058 | 22 | -0.752 | 1.3 | 7.5 | 0.996 | 18.4 | 0.2784 |
| 1984 | 10 | -99.24 | 95.34 | -1.04 | -0.0009 | +0.0884 | 19 | +0.0037 | 30 | -0.460 | 2.2 | 4.6 | 0.896 | 16.0 | 0.2790 |
| 1985 | 10 | -126.99 | 160.90 | -0.79 | -0.0002 | +0.0314 | 21 | +0.0010 | 35 | -0.565 | 1.8 | 5.6 | 0.807 | 15.5 | 0.2907 |
| 1986 | 10 | -300.05 | 66.79 | -4.49 | -0.0010 | +0.3109 | 10 | +0.0043 | 27 | -1.723 | 0.6 | 17.2 | 0.989 | 18.0 | 0.2342 |
| 1987 | 10 | -324.98 | 65.44 | -4.97 | -0.0030 | +0.9686 | 1 | +0.0124 | 9 | -1.368 | 0.7 | 13.7 | 0.996 | 15.9 | 0.3332 |
| 1988 | 10 | -51.01 | 18.27 | -2.79 | -0.0006 | +0.0327 | 20 | +0.0027 | 34 | -0.971 | 1.0 | 9.7 | 0.997 | 19.2 | 0.2687 |
| 1989 | 10 | -108.36 | 31.22 | -3.47 | -0.0061 | +0.6557 | 4 | +0.0252 | 2 | -0.752 | 1.3 | 7.5 | 0.788 | 19.1 | 0.2266 |
| 1990 | 10 | -635.56 | 197.98 | -3.21 | -0.0000 | +0.0284 | 23 | +0.0002 | 38 | -0.240 | 4.2 | 2.4 | 0.996 | 21.6 | 0.1840 |
| 1991 | 10 | -143.91 | 121.08 | -1.19 | +0.0011 | -0.1613 | 38 | -0.0047 | 41 | +0.649 | inf | nan | 0.944 | 19.7 | 0.2420 |
| 1992 | 10 | +193.75 | 108.43 | +1.79 | -0.0022 | -0.4232 | 41 | +0.0091 | 16 | -0.243 | 4.1 | 2.4 | 0.695 | 20.2 | 0.2073 |
| 1993 | 10 | -73.65 | 29.83 | -2.47 | +0.0029 | -0.2125 | 39 | -0.0120 | 44 | -0.774 | 1.3 | 7.7 | 0.963 | 17.0 | 0.2612 |
| 1994 | 10 | -189.18 | 78.54 | -2.41 | -0.0030 | +0.5586 | 5 | +0.0123 | 10 | -0.217 | 4.6 | 2.2 | 0.836 | 20.5 | 0.2695 |
| 1995 | 10 | +239.78 | 145.16 | +1.65 | -0.0024 | -0.5688 | 43 | +0.0099 | 12 | +0.916 | inf | nan | 0.759 | 21.0 | 0.2445 |
| 1996 | 10 | +69.46 | 64.01 | +1.09 | -0.0021 | -0.1487 | 37 | +0.0089 | 17 | -0.695 | 1.4 | 6.9 | 0.883 | 18.3 | 0.1984 |
| 1997 | 10 | +163.87 | 47.71 | +3.43 | -0.0044 | -0.7208 | 44 | +0.0183 | 5 | -0.416 | 2.4 | 4.2 | 0.690 | 22.6 | 0.2731 |
| 1998 | 10 | +42.29 | 233.05 | +0.18 | -0.0012 | -0.0504 | 31 | +0.0050 | 26 | -0.804 | 1.2 | 8.0 | 0.998 | 21.8 | 0.2285 |
| 1999 | 10 | -267.85 | 84.33 | -3.18 | -0.0033 | +0.8810 | 3 | +0.0137 | 6 | -0.268 | 3.7 | 2.7 | 0.921 | 19.1 | 0.2512 |
| 2000 | 10 | -284.77 | 285.91 | -1.00 | -0.0033 | +0.9313 | 2 | +0.0136 | 7 | -1.239 | 0.8 | 12.4 | 0.984 | 18.8 | 0.3391 |
| 2001 | 10 | +3.18 | 96.11 | +0.03 | -0.0023 | -0.0072 | 28 | +0.0094 | 14 | +0.116 | inf | nan | 0.718 | 17.3 | 0.2775 |
| 2002 | 10 | -1.97 | 47.23 | -0.04 | -0.0010 | +0.0019 | 26 | +0.0040 | 29 | -1.569 | 0.6 | 15.7 | 0.803 | 16.4 | 0.2811 |
| 2003 ** | 10 | +276.13 | 36.91 | +7.48 | -0.0014 | -0.3785 | 40 | +0.0057 | 24 | +0.664 | inf | nan | 0.999 | 28.1 | 0.2015 |
| 2004 | 10 | +97.09 | 54.14 | +1.79 | -0.0045 | -0.4357 | 42 | +0.0187 | 4 | -0.680 | 1.5 | 6.8 | 0.875 | 21.2 | 0.2229 |
| 2005 | 10 | -43.28 | 76.25 | -0.57 | -0.0023 | +0.0980 | 18 | +0.0094 | 15 | -1.453 | 0.7 | 14.5 | 0.985 | 17.0 | 0.2212 |
| 2006 | 10 | +4.79 | 107.90 | +0.04 | -0.0010 | -0.0048 | 27 | +0.0042 | 28 | -0.664 | 1.5 | 6.6 | 0.748 | 16.8 | 0.2010 |
| 2007 | 10 | +80.38 | 21.95 | +3.66 | -0.0017 | -0.1399 | 36 | +0.0073 | 19 | -0.408 | 2.5 | 4.1 | 0.816 | 17.5 | 0.2933 |
| 2008 | 10 | -154.95 | 256.13 | -0.60 | -0.0019 | +0.2953 | 11 | +0.0079 | 18 | -0.784 | 1.3 | 7.8 | 0.539 | 19.1 | 0.2436 |
| 2009 | 10 | +147.16 | 90.12 | +1.63 | +0.0013 | +0.1976 | 14 | -0.0056 | 43 | -0.742 | 1.3 | 7.4 | 0.982 | 20.3 | 0.2251 |
| 2010 | 10 | -414.24 | 172.92 | -2.40 | -0.0012 | +0.4995 | 8 | +0.0050 | 25 | -0.540 | 1.9 | 5.4 | 0.403 | 17.7 | 0.2020 |
| 2011 | 10 | -76.74 | 134.94 | -0.57 | -0.0023 | +0.1789 | 15 | +0.0097 | 13 | -1.016 | 1.0 | 10.2 | 0.373 | 17.2 | 0.2420 |
| 2012 | 10 | -104.03 | 22.74 | -4.57 | -0.0049 | +0.5130 | 7 | +0.0206 | 3 | -0.975 | 1.0 | 9.7 | 0.994 | 18.9 | 0.2646 |
| 2013 | 10 | +30.94 | 147.18 | +0.21 | -0.0032 | -0.0986 | 34 | +0.0133 | 8 | +0.164 | inf | nan | 0.660 | 18.2 | 0.2509 |
| 2014 | 10 | -23.86 | 110.30 | -0.22 | -0.0063 | +0.1499 | 16 | +0.0262 | 1 | -1.027 | 1.0 | 10.3 | 0.943 | 17.4 | 0.3394 |
| 2015 | 10 | -1.70 | 294.14 | -0.01 | -0.0015 | +0.0025 | 25 | +0.0061 | 21 | -0.533 | 1.9 | 5.3 | 0.816 | 22.0 | 0.1958 |
| 2016 | 10 | +287.27 | 74.75 | +3.84 | +0.0001 | +0.0289 | 22 | -0.0004 | 39 | -6.041 | 0.2 | 60.4 | 0.998 | 17.7 | 0.2731 |
| 2017 | 10 | +4.06 | 54.23 | +0.07 | -0.0026 | -0.0106 | 29 | +0.0109 | 11 | -1.065 | 0.9 | 10.7 | 0.885 | 16.9 | 0.2164 |
| 2018 | 10 | +117.61 | 280.11 | +0.42 | +0.0002 | +0.0240 | 24 | -0.0009 | 40 | -1.294 | 0.8 | 12.9 | 0.408 | 21.7 | 0.2189 |
| 2019 | 10 | -153.47 | 94.48 | -1.62 | -0.0014 | +0.2117 | 12 | +0.0058 | 23 | -0.295 | 3.4 | 3.0 | 0.816 | 19.7 | 0.2196 |
| 2020 | 10 | -508.56 | 374.93 | -1.36 | -0.0008 | +0.3975 | 9 | +0.0033 | 32 | +2.172 | inf | nan | 0.938 | 25.4 | 0.1870 |
| 2021 | 10 | +114.33 | 60.36 | +1.89 | -0.0001 | -0.0148 | 30 | +0.0005 | 37 | -1.357 | 0.7 | 13.6 | 0.647 | 17.8 | 0.3317 |
| 2022 | 10 | -326.96 | 71.59 | -4.57 | -0.0017 | +0.5541 | 6 | +0.0071 | 20 | -0.966 | 1.0 | 9.7 | 0.938 | 22.6 | 0.1925 |

- 2003: T_free = -0.3785 d-1 (rank 40/44); fixed-law T = +0.0057 d-1 (rank 24/44); c_2003 = -0.0014 (rank 24/44 by most negative c); b_2003 = +276.13 (rank 43/44 by most negative b); mean T over the window 28.1 degC (rank 1/44), mean SM 0.2015 m3 m-3.
- Median of the other 43 early Augusts: T_free +0.0289, T_fixed +0.0058 d-1. Reference year for the exact Shapley split = 2016 (median T_free among the others; b_ref = +287.27, c_ref = +0.0001, T_ref = +0.0289).
- Shapley split of T_2003 - T_ref = -0.4074: law (Delta b at mean c) +0.0071 (share -0.02), occupancy (Delta c at mean b) -0.4145 (share 1.02). With medians of b_w and c_w over the other years as reference instead: dT = -0.4118, law -0.4149, occupancy +0.0032 (law share 1.01).
- n_relax for the window: 10 d / tau_fixed = 3.7; the window's own a_w = +0.664 d-1 is positive (T was still building up: no relaxation inside the window, tau and n_relax undefined); max leverage of the 10-row design = 0.97, phi(SM) inside the window = 0.999 (SM is a near-monotone trend on 10 days).
- CI width of a single 10-day-window b: HC1 t(5) interval [+181.2, +371.0]; wild (Rademacher) bootstrap B = 500 holding the 10-row design fixed [-21.1, +573.0] (width 594.1 = 142.5 x |b_fixed|), T_free CI [-0.785, +0.029]. A year-block bootstrap needs more than one year, so it is reported for the early-August law pooled over the 44 windows: b = -2.44 (cluster se 1.53, n = 440) with 95% CI [-5.86, +0.48]; c = -0.0061, T = +0.0148 d-1, tau = 3.24 d, phi = 0.997. The empirical spread of the 44 early-August b_w (44 independent realisations of the 10-day estimator) is sd 207, IQR [-146, +101], 2.5-97.5% [-501, +273], i.e. 186 x |b_fixed| wide; the within-window SEs (classical 46, HC1 37, HC3 181) understate it.
- Across the 44 years, corr(T_free, T_fixed) = +0.20, corr(T_free, c_w) = -0.20, corr(b_w, c_w) = +0.06; share of other years with T_free > T_fixed: 0.56.
