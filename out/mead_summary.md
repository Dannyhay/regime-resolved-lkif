# Mead (US-Ne1/2/3) regime-resolved linear LKIF: SW_IN -> LE, JJA 2001-2024

Increment regression dLE_t = a LE_t + b SW_IN_t + g1 TA_t + g2 SWC_t + e (physical units, daily), T = b c with c = Cov(SW_IN, LE)/Var(LE) inside the regime. SEs cluster-robust by year; CIs from a year-block bootstrap (B = 1000, seed 0, percentile 95%). Regime labels evaluated at t on SWC (SWC_F_MDS_1, site-specific JJA terciles), phenology GPP_t/max GPP of the site-year (terciles), or month. Source: `python3 code/mead_regime.py`; every number below is generated from out/mead_*.csv.

## Headline findings and failures

1. **Sign.** Pooled b is negative at all three sites (US-Ne1 -0.176 +/- 0.012, US-Ne2 -0.190 +/- 0.011, US-Ne3 -0.192 +/- 0.010 d-1) and in 18 of 18 SWC-tercile and month regimes; the same-day coefficient k is positive (+0.312, +0.277, +0.231). The exception is the GPP-high tercile, where b = +0.016 [-0.085, +0.126], +0.004 [-0.103, +0.139], +0.042 [-0.046, +0.143] (CIs span zero). LE relaxes with tau = 3.03, 3.09, 3.98 d, SW_IN has lag-1 persistence phi = 0.27, 0.25, 0.26; conditional on LE_t a sunny day predicts lower LE tomorrow, so T = b c is negative wherever b is.
2. **SWC-regime reversal.** b_dry/b_wet = US-Ne1 0.51 [0.31, 0.68], US-Ne2 0.84 [0.50, 1.19], US-Ne3 0.54 [0.32, 0.72]; daily same-day k_dry/k_wet = US-Ne1 1.41 [1.18, 1.74], US-Ne2 1.49 [1.18, 2.00], US-Ne3 1.97 [1.52, 2.63]. |b| is smallest in the dry tercile while k is largest there.
3. **Hourly within-day robustness (measured LE and SW_IN only, day fixed effects).** k_h,dry/k_h,wet = US-Ne1 1.05 [0.98, 1.15], US-Ne2 1.09 [1.01, 1.20], US-Ne3 1.25 [1.11, 1.42] (TA control); with VPD added: US-Ne1 1.07 [0.99, 1.16], US-Ne2 1.10 [1.01, 1.20], US-Ne3 1.25 [1.11, 1.43]. k_h ordering: US-Ne1 mid > dry > wet; US-Ne2 dry > mid > wet; US-Ne3 dry > mid > wet (daily k ordering: US-Ne1 dry > mid > wet; US-Ne2 dry > mid > wet; US-Ne3 dry > mid > wet). The within-day dry/wet ratio is smaller than the daily one at 3/3 sites, is >= 1 at 3/3, and its CI excludes 1 at 2/3 (US-Ne2, US-Ne3). Wet-tercile k_h exceeds daily k_wet by +0.068, +0.100, +0.123. So the radiation sensitivity is at least as large in the dry tercile (b's dry-tercile attenuation is not a loss of sensitivity), but the size of the daily k contrast is not reproduced by within-day variation.
4. **Mechanism: LE memory by SWC tercile.** tau_LE (d) = US-Ne1 dry 2.13 [1.67, 2.55], mid 3.00 [2.31, 3.91], wet 3.59 [2.85, 4.46]; US-Ne2 dry 2.66 [2.16, 3.07], mid 2.96 [2.33, 3.72], wet 3.75 [3.05, 4.74]; US-Ne3 dry 2.17 [1.66, 2.71], mid 5.06 [3.69, 6.88], wet 4.25 [2.68, 8.02]. tau_dry/tau_wet = US-Ne1 0.59 [0.42, 0.81], US-Ne2 0.71 [0.51, 0.89], US-Ne3 0.51 [0.25, 0.87]. With b ~ k (phi - rho), rho = 1 - 1/tau, a shorter LE memory in the dry tercile shrinks |b| even though k is larger there; k_r (phi_r - rho_r) gives |b_dry| < |b_wet| at 3/3 sites but the full three-tercile ordering at 0/3 (see identification table).
5. **Daily QC restriction.** "daily LE_F_MDS_QC >= 0.8" (keeps 0.97 to 0.99 of rows): |b| ordering unchanged at 3/3 sites, k ordering unchanged at 3/3 sites; "measured fraction >= 0.8" (keeps 0.68 to 0.73 of rows): |b| ordering unchanged at 3/3 sites, k ordering unchanged at 3/3 sites. NB the FLUXNET daily LE_F_MDS_QC is the fraction of hours with QC 0 OR 1 (measured + good-quality MDS gap-fill), so the literal filter is nearly a no-op; the strict filter uses the hourly fraction of MEASURED hours (QC == 0).
6. **Law/occupancy split of T_dry - T_wet:** law part US-Ne1 +0.101 [+0.059, +0.159], US-Ne2 +0.030 [-0.030, +0.108], US-Ne3 +0.091 [+0.051, +0.150]; occupancy part US-Ne1 -0.036 [-0.085, +0.003], US-Ne2 +0.015 [-0.045, +0.078], US-Ne3 -0.123 [-0.169, -0.059]; total US-Ne1 +0.064 [-0.002, +0.134], US-Ne2 +0.045 [-0.015, +0.118], US-Ne3 -0.032 [-0.099, +0.061].
7. **Crop split** (b_dry/b_wet within crop): US-Ne1 maize 0.51, US-Ne2 maize 0.55, US-Ne2 soy 1.10, US-Ne3 maize 0.37, US-Ne3 soy 0.60.
8. **SWC -> TA null:** max |t| pooled = 1.25, max |t| over SWC terciles = 1.20 (all sites).
9. **Phenology regimes are a forcing-variance selection:** within-regime SD of SW_IN is 88 to 90 W m-2 in the GPP-low tercile vs 36 to 40 in the GPP-high tercile. In the 2-D table the GPP-high column has b >= 0 in 3 of 6 cells and |t| < 2 in 5 of 6.

## Figure 3 caption (draft; the ratios formerly printed on panel f)

**Figure 3.** Regime-resolved SW_IN -> LE response at the Mead towers (JJA 2001-2024; US-Ne1 irrigated maize, US-Ne2 irrigated maize-soy, US-Ne3 rainfed maize-soy). (a) Increment coefficient b of the daily regression dLE_t on [LE_t, SW_IN_t, TA_t, SWC_t] by SWC tercile at t. (b) Same-day sensitivity k of LE_t on [SW_IN_t, TA_t, SWC_t] (W m-2 per W m-2, dimensionless). (c) Within-day sensitivity k_h from hourly measured LE and SW_IN (QC = 0, 08-17 LST) with day fixed effects, hour-of-day dummies and TA. (d) LE relaxation time tau_LE = -1/a. (e) b by phenology tercile (GPP_t / max GPP of the site-year); sigma in the tick labels is the within-regime SD of SW_IN averaged over the three sites (low 90, mid 62, high 38 W m-2). (f) Exact two-factor split of T_dry - T_wet into a law part and an occupancy part. Dots/bars: point estimates; whiskers: 95% year-block bootstrap CIs (B = 1000); dashed lines: pooled value per site. Ratios dry/wet: b 0.51, 0.84, 0.54; k 1.41, 1.49, 1.97; k_h 1.05, 1.09, 1.25; tau 0.59, 0.71, 0.51 (Ne1, Ne2, Ne3).

## Pooled fits (per site, all JJA days)

| site | description | n | years | b (d-1) | se_b | a (d-1) | tau (d) | n_relax | c | T (d-1) | rho1(resid) | k inst. | se_k | phi(SW_IN) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| US-Ne1 | irrigated continuous maize | 2184 | 24 | -0.1764 | 0.0122 | -0.330 | 3.03 | 720 | +0.979 | -0.1728 | -0.057 | +0.312 | 0.016 | 0.27 |
| US-Ne2 | irrigated maize-soy | 2181 | 24 | -0.1897 | 0.0107 | -0.324 | 3.09 | 706 | +0.867 | -0.1644 | -0.060 | +0.277 | 0.019 | 0.25 |
| US-Ne3 | rainfed maize-soy | 2112 | 24 | -0.1920 | 0.0101 | -0.251 | 3.98 | 531 | +0.746 | -0.1432 | -0.090 | +0.231 | 0.015 | 0.26 |

## Regime fits: b_r, se, c_r, T_r, n, n_relax (and a_r, k_r, within-regime SDs)

### SWC tercile (SWC_F_MDS_1)

| site | regime | n | pi | b (d-1) | se_b | 95% CI (boot) | c | T (d-1) | a (d-1) | tau (d) | n_relax | k inst. | se_k | phi(SW_IN) | k(phi-1-a) | sd SW_IN | sd LE | rho1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| US-Ne1 | dry | 728 | 0.33 | -0.1021 | 0.0147 | [-0.1284, -0.0622] | +1.148 | -0.1172 | -0.469 | 2.13 | 341 | +0.362 | 0.017 | 0.30 | -0.085 | 68.1 | 40.9 | -0.015 |
| US-Ne1 | mid | 729 | 0.33 | -0.1825 | 0.0201 | [-0.2178, -0.1410] | +0.931 | -0.1699 | -0.334 | 3.00 | 243 | +0.353 | 0.027 | 0.23 | -0.152 | 60.7 | 40.2 | +0.014 |
| US-Ne1 | wet | 727 | 0.33 | -0.1999 | 0.0184 | [-0.2350, -0.1666] | +0.907 | -0.1813 | -0.279 | 3.59 | 203 | +0.256 | 0.024 | 0.26 | -0.118 | 77.5 | 44.0 | -0.014 |
| US-Ne2 | dry | 728 | 0.33 | -0.1714 | 0.0306 | [-0.2316, -0.1075] | +0.845 | -0.1449 | -0.375 | 2.66 | 273 | +0.342 | 0.033 | 0.30 | -0.110 | 60.8 | 40.8 | -0.046 |
| US-Ne2 | mid | 724 | 0.33 | -0.1858 | 0.0230 | [-0.2254, -0.1391] | +0.808 | -0.1502 | -0.338 | 2.96 | 244 | +0.288 | 0.025 | 0.25 | -0.118 | 69.5 | 44.8 | -0.050 |
| US-Ne2 | wet | 729 | 0.33 | -0.2049 | 0.0164 | [-0.2387, -0.1726] | +0.927 | -0.1900 | -0.266 | 3.75 | 194 | +0.229 | 0.028 | 0.22 | -0.117 | 77.8 | 41.8 | -0.048 |
| US-Ne3 | dry | 721 | 0.34 | -0.1151 | 0.0204 | [-0.1535, -0.0653] | +1.314 | -0.1511 | -0.462 | 2.17 | 333 | +0.336 | 0.026 | 0.31 | -0.078 | 60.9 | 32.6 | -0.062 |
| US-Ne3 | mid | 692 | 0.33 | -0.1935 | 0.0187 | [-0.2284, -0.1574] | +0.704 | -0.1362 | -0.198 | 5.06 | 137 | +0.243 | 0.034 | 0.21 | -0.144 | 69.0 | 42.7 | -0.059 |
| US-Ne3 | wet | 699 | 0.33 | -0.2126 | 0.0108 | [-0.2331, -0.1899] | +0.561 | -0.1192 | -0.236 | 4.25 | 165 | +0.171 | 0.021 | 0.26 | -0.085 | 78.5 | 44.9 | -0.115 |

### phenology GPP_t / max GPP (tercile)

| site | regime | n | pi | b (d-1) | se_b | 95% CI (boot) | c | T (d-1) | a (d-1) | tau (d) | n_relax | k inst. | se_k | phi(SW_IN) | k(phi-1-a) | sd SW_IN | sd LE | rho1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| US-Ne1 | low | 725 | 0.33 | -0.1958 | 0.0184 | [-0.2304, -0.1592] | +1.322 | -0.2589 | -0.423 | 2.36 | 307 | +0.171 | 0.015 | 0.24 | -0.057 | 90.4 | 33.5 | +0.085 |
| US-Ne1 | mid | 725 | 0.33 | -0.1358 | 0.0215 | [-0.1763, -0.0943] | +1.281 | -0.1740 | -0.478 | 2.09 | 346 | +0.378 | 0.021 | 0.28 | -0.090 | 57.1 | 31.9 | +0.004 |
| US-Ne1 | high | 734 | 0.34 | +0.0157 | 0.0526 | [-0.0848, +0.1261] | +0.701 | +0.0110 | -0.523 | 1.91 | 384 | +0.407 | 0.040 | 0.49 | +0.007 | 35.8 | 28.1 | -0.067 |
| US-Ne2 | low | 699 | 0.33 | -0.2086 | 0.0147 | [-0.2348, -0.1785] | +1.182 | -0.2466 | -0.410 | 2.44 | 287 | +0.148 | 0.015 | 0.23 | -0.053 | 90.2 | 32.1 | +0.072 |
| US-Ne2 | mid | 688 | 0.33 | -0.0843 | 0.0190 | [-0.1191, -0.0462] | +1.504 | -0.1268 | -0.640 | 1.56 | 440 | +0.339 | 0.017 | 0.32 | -0.012 | 63.7 | 31.4 | +0.047 |
| US-Ne2 | high | 703 | 0.34 | +0.0039 | 0.0586 | [-0.1033, +0.1390] | +0.823 | +0.0032 | -0.583 | 1.72 | 410 | +0.380 | 0.023 | 0.48 | +0.024 | 38.7 | 28.1 | -0.047 |
| US-Ne3 | low | 702 | 0.34 | -0.1997 | 0.0106 | [-0.2200, -0.1792] | +1.035 | -0.2066 | -0.378 | 2.64 | 266 | +0.118 | 0.015 | 0.23 | -0.046 | 88.4 | 30.5 | +0.032 |
| US-Ne3 | mid | 690 | 0.33 | -0.1363 | 0.0274 | [-0.1869, -0.0816] | +1.722 | -0.2348 | -0.486 | 2.06 | 335 | +0.312 | 0.012 | 0.27 | -0.076 | 66.3 | 29.3 | +0.030 |
| US-Ne3 | high | 701 | 0.33 | +0.0422 | 0.0482 | [-0.0457, +0.1429] | +1.034 | +0.0436 | -0.687 | 1.45 | 482 | +0.335 | 0.023 | 0.49 | +0.059 | 40.3 | 23.9 | +0.014 |

### day of season (month)

| site | regime | n | pi | b (d-1) | se_b | 95% CI (boot) | c | T (d-1) | a (d-1) | tau (d) | n_relax | k inst. | se_k | phi(SW_IN) | k(phi-1-a) | sd SW_IN | sd LE | rho1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| US-Ne1 | Jun | 720 | 0.33 | -0.1654 | 0.0185 | [-0.1999, -0.1298] | +0.871 | -0.1440 | -0.330 | 3.03 | 238 | +0.205 | 0.021 | 0.20 | -0.097 | 73.3 | 39.3 | -0.089 |
| US-Ne1 | Jul | 744 | 0.34 | -0.1554 | 0.0304 | [-0.2069, -0.0827] | +1.362 | -0.2116 | -0.466 | 2.15 | 347 | +0.462 | 0.016 | 0.20 | -0.153 | 67.3 | 41.7 | -0.006 |
| US-Ne1 | Aug | 720 | 0.33 | -0.1010 | 0.0446 | [-0.1768, -0.0069] | +1.362 | -0.1375 | -0.451 | 2.22 | 325 | +0.468 | 0.016 | 0.27 | -0.131 | 62.4 | 37.9 | -0.047 |
| US-Ne2 | Jun | 717 | 0.33 | -0.1877 | 0.0158 | [-0.2149, -0.1582] | +0.712 | -0.1337 | -0.312 | 3.21 | 224 | +0.174 | 0.024 | 0.19 | -0.088 | 74.6 | 39.8 | -0.107 |
| US-Ne2 | Jul | 744 | 0.34 | -0.1740 | 0.0219 | [-0.2108, -0.1232] | +1.295 | -0.2254 | -0.432 | 2.31 | 322 | +0.425 | 0.017 | 0.19 | -0.158 | 67.8 | 41.5 | -0.017 |
| US-Ne2 | Aug | 720 | 0.33 | -0.1006 | 0.0337 | [-0.1606, -0.0252] | +1.384 | -0.1392 | -0.469 | 2.13 | 337 | +0.452 | 0.016 | 0.27 | -0.118 | 63.5 | 37.5 | -0.038 |
| US-Ne3 | Jun | 709 | 0.34 | -0.1760 | 0.0143 | [-0.2013, -0.1455] | +0.535 | -0.0941 | -0.189 | 5.29 | 134 | +0.140 | 0.019 | 0.20 | -0.085 | 74.8 | 40.4 | -0.177 |
| US-Ne3 | Jul | 713 | 0.34 | -0.1484 | 0.0228 | [-0.1923, -0.1004] | +1.582 | -0.2349 | -0.468 | 2.14 | 334 | +0.383 | 0.014 | 0.19 | -0.129 | 67.0 | 34.4 | -0.024 |
| US-Ne3 | Aug | 690 | 0.33 | -0.1082 | 0.0390 | [-0.1851, -0.0292] | +1.478 | -0.1599 | -0.460 | 2.18 | 317 | +0.426 | 0.019 | 0.25 | -0.122 | 61.5 | 33.4 | -0.039 |

### sensitivity: SWC layers 2-3 mean (tercile)

| site | regime | n | pi | b (d-1) | se_b | 95% CI (boot) | c | T (d-1) | a (d-1) | tau (d) | n_relax | k inst. | se_k | phi(SW_IN) | k(phi-1-a) | sd SW_IN | sd LE | rho1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| US-Ne1 | dry | 724 | 0.33 | -0.0627 | 0.0222 | n/a | +1.180 | -0.0740 | -0.493 | 2.03 | 357 | +0.399 | 0.012 | 0.34 | -0.068 | 64.9 | 39.7 | -0.058 |
| US-Ne1 | mid | 730 | 0.33 | -0.1992 | 0.0231 | n/a | +1.040 | -0.2072 | -0.361 | 2.77 | 263 | +0.358 | 0.027 | 0.23 | -0.146 | 67.8 | 41.8 | -0.019 |
| US-Ne1 | wet | 730 | 0.33 | -0.1966 | 0.0162 | n/a | +0.843 | -0.1656 | -0.273 | 3.66 | 199 | +0.223 | 0.025 | 0.25 | -0.107 | 75.5 | 44.2 | -0.044 |
| US-Ne2 | dry | 724 | 0.33 | -0.1089 | 0.0250 | n/a | +1.162 | -0.1265 | -0.475 | 2.11 | 344 | +0.412 | 0.013 | 0.29 | -0.095 | 60.6 | 38.1 | -0.058 |
| US-Ne2 | mid | 728 | 0.33 | -0.2193 | 0.0157 | n/a | +0.650 | -0.1426 | -0.315 | 3.18 | 229 | +0.218 | 0.037 | 0.21 | -0.103 | 70.8 | 45.1 | -0.059 |
| US-Ne2 | wet | 729 | 0.33 | -0.1803 | 0.0169 | n/a | +1.032 | -0.1861 | -0.312 | 3.20 | 227 | +0.259 | 0.024 | 0.27 | -0.109 | 78.6 | 42.1 | -0.046 |
| US-Ne3 | dry | 725 | 0.34 | -0.0913 | 0.0334 | n/a | +1.519 | -0.1387 | -0.512 | 1.95 | 371 | +0.374 | 0.019 | 0.25 | -0.091 | 64.1 | 33.2 | -0.025 |
| US-Ne3 | mid | 694 | 0.33 | -0.1869 | 0.0168 | n/a | +0.845 | -0.1580 | -0.281 | 3.56 | 195 | +0.250 | 0.035 | 0.30 | -0.104 | 68.5 | 39.8 | -0.065 |
| US-Ne3 | wet | 693 | 0.33 | -0.2035 | 0.0098 | n/a | +0.514 | -0.1046 | -0.194 | 5.17 | 134 | +0.162 | 0.016 | 0.22 | -0.095 | 76.9 | 44.5 | -0.133 |

## tau_LE = -1/a by SWC tercile (year-block bootstrap 95% CI)

| site | tau dry (d) | tau mid (d) | tau wet (d) | tau pooled (d) | tau_dry/tau_wet |
|---|---|---|---|---|---|
| US-Ne1 | 2.13 [1.67, 2.55] | 3.00 [2.31, 3.91] | 3.59 [2.85, 4.46] | 3.03 | 0.59 [0.42, 0.81] |
| US-Ne2 | 2.66 [2.16, 3.07] | 2.96 [2.33, 3.72] | 3.75 [3.05, 4.74] | 3.09 | 0.71 [0.51, 0.89] |
| US-Ne3 | 2.17 [1.66, 2.71] | 5.06 [3.69, 6.88] | 4.25 [2.68, 8.02] | 3.98 | 0.51 [0.25, 0.87] |

## Hourly within-day sensitivity k_h by SWC tercile (robustness)

LE_h = day FE + hour-of-day dummies (ref. 08) + k_h SW_IN_h + beta TA_h (+ VPD_h); daytime hours 08-17 LST with SW_IN_POT > 0; only LE_F_MDS_QC == 0 and SW_IN_F_QC == 0; days with < 2 retained hours dropped; regime = the day's SWC tercile with the daily thresholds. SE cluster-robust by year; CI year-block bootstrap (B = 1000, seed 0; same year resamples as the daily bootstrap). frac QC = retained / daytime hours before the >= 2-hours-per-day rule.

| site | spec | regime | k_h | se (cluster) | 95% CI (boot) | n hours | n days | frac QC retained |
|---|---|---|---|---|---|---|---|---|
| US-Ne1 | TA | dry | +0.342 | 0.010 | [+0.326, +0.365] | 6363 | 724 | 0.865 |
| US-Ne1 | TA | mid | +0.361 | 0.013 | [+0.339, +0.385] | 6217 | 717 | 0.845 |
| US-Ne1 | TA | wet | +0.324 | 0.011 | [+0.304, +0.347] | 5777 | 667 | 0.785 |
| US-Ne1 | TA | pooled | +0.343 | 0.007 | [+0.329, +0.358] | 18357 | 2108 | 0.832 |
| US-Ne1 | TA+VPD | dry | +0.348 | 0.009 | [+0.334, +0.367] | 6363 | 724 | 0.865 |
| US-Ne1 | TA+VPD | mid | +0.363 | 0.013 | [+0.341, +0.387] | 6217 | 717 | 0.845 |
| US-Ne1 | TA+VPD | wet | +0.326 | 0.011 | [+0.306, +0.349] | 5777 | 667 | 0.785 |
| US-Ne1 | TA+VPD | pooled | +0.346 | 0.007 | [+0.334, +0.360] | 18357 | 2108 | 0.832 |
| US-Ne2 | TA | dry | +0.360 | 0.012 | [+0.339, +0.384] | 6694 | 731 | 0.911 |
| US-Ne2 | TA | mid | +0.334 | 0.013 | [+0.312, +0.362] | 6647 | 724 | 0.905 |
| US-Ne2 | TA | wet | +0.329 | 0.010 | [+0.309, +0.348] | 5977 | 703 | 0.815 |
| US-Ne2 | TA | pooled | +0.341 | 0.007 | [+0.328, +0.355] | 19318 | 2158 | 0.877 |
| US-Ne2 | TA+VPD | dry | +0.363 | 0.011 | [+0.342, +0.386] | 6694 | 731 | 0.911 |
| US-Ne2 | TA+VPD | mid | +0.336 | 0.013 | [+0.313, +0.364] | 6647 | 724 | 0.905 |
| US-Ne2 | TA+VPD | wet | +0.330 | 0.010 | [+0.310, +0.349] | 5977 | 703 | 0.815 |
| US-Ne2 | TA+VPD | pooled | +0.343 | 0.007 | [+0.329, +0.357] | 19318 | 2158 | 0.877 |
| US-Ne3 | TA | dry | +0.366 | 0.011 | [+0.345, +0.388] | 6599 | 707 | 0.905 |
| US-Ne3 | TA | mid | +0.328 | 0.017 | [+0.296, +0.357] | 6355 | 685 | 0.906 |
| US-Ne3 | TA | wet | +0.293 | 0.016 | [+0.262, +0.322] | 5991 | 668 | 0.850 |
| US-Ne3 | TA | pooled | +0.327 | 0.009 | [+0.310, +0.344] | 18945 | 2060 | 0.887 |
| US-Ne3 | TA+VPD | dry | +0.368 | 0.011 | [+0.347, +0.389] | 6599 | 707 | 0.905 |
| US-Ne3 | TA+VPD | mid | +0.329 | 0.017 | [+0.297, +0.358] | 6355 | 685 | 0.906 |
| US-Ne3 | TA+VPD | wet | +0.293 | 0.016 | [+0.261, +0.323] | 5991 | 668 | 0.850 |
| US-Ne3 | TA+VPD | pooled | +0.328 | 0.009 | [+0.312, +0.345] | 18945 | 2060 | 0.887 |

| site | spec | k_h,dry / k_h,wet [95% CI] | daily k_dry / k_wet [95% CI] |
|---|---|---|---|
| US-Ne1 | TA | 1.05 [0.98, 1.15] | 1.41 [1.18, 1.74] |
| US-Ne1 | TA+VPD | 1.07 [0.99, 1.16] | 1.41 [1.18, 1.74] |
| US-Ne2 | TA | 1.09 [1.01, 1.20] | 1.49 [1.18, 2.00] |
| US-Ne2 | TA+VPD | 1.10 [1.01, 1.20] | 1.49 [1.18, 2.00] |
| US-Ne3 | TA | 1.25 [1.11, 1.42] | 1.97 [1.52, 2.63] |
| US-Ne3 | TA+VPD | 1.25 [1.11, 1.43] | 1.97 [1.52, 2.63] |

## Daily b and k by SWC tercile on quality-filtered days (robustness)

Filter applied to both t and t+1 (the increment uses LE_{t+1}); tercile thresholds unchanged. "daily LE_F_MDS_QC >= 0.8" is the literal FLUXNET daily flag, which counts measured AND good-quality gap-filled hours (it equals the hourly fraction of QC in {0, 1} exactly); "measured fraction >= 0.8" uses the fraction of the 24 hours with LE_F_MDS_QC == 0 from the hourly file. "frac days pass" is over all JJA days (days with missing LE fail); "frac rows kept" is over the complete-case regression rows (t and t+1 pass).

| site | filter | frac days pass | frac rows kept | regime | n | b | se_b | k | se_k | tau (d) |
|---|---|---|---|---|---|---|---|---|---|---|
| US-Ne1 | daily LE_F_MDS_QC >= 0.8 | 0.981 | 0.972 | dry | 715 | -0.0974 | 0.0163 | +0.361 | 0.017 | 2.07 |
| US-Ne1 | daily LE_F_MDS_QC >= 0.8 | 0.981 | 0.972 | mid | 711 | -0.1813 | 0.0204 | +0.347 | 0.027 | 2.95 |
| US-Ne1 | daily LE_F_MDS_QC >= 0.8 | 0.981 | 0.972 | wet | 697 | -0.1964 | 0.0191 | +0.260 | 0.024 | 3.51 |
| US-Ne1 | measured fraction >= 0.8 | 0.793 | 0.678 | dry | 570 | -0.1249 | 0.0317 | +0.357 | 0.021 | 2.28 |
| US-Ne1 | measured fraction >= 0.8 | 0.793 | 0.678 | mid | 507 | -0.1973 | 0.0195 | +0.329 | 0.029 | 3.47 |
| US-Ne1 | measured fraction >= 0.8 | 0.793 | 0.678 | wet | 403 | -0.1974 | 0.0247 | +0.254 | 0.032 | 4.00 |
| US-Ne2 | daily LE_F_MDS_QC >= 0.8 | 0.995 | 0.994 | dry | 728 | -0.1714 | 0.0306 | +0.342 | 0.033 | 2.66 |
| US-Ne2 | daily LE_F_MDS_QC >= 0.8 | 0.995 | 0.994 | mid | 723 | -0.1881 | 0.0226 | +0.289 | 0.025 | 2.98 |
| US-Ne2 | daily LE_F_MDS_QC >= 0.8 | 0.995 | 0.994 | wet | 716 | -0.2119 | 0.0153 | +0.233 | 0.029 | 3.85 |
| US-Ne2 | measured fraction >= 0.8 | 0.821 | 0.718 | dry | 624 | -0.1808 | 0.0327 | +0.333 | 0.035 | 2.81 |
| US-Ne2 | measured fraction >= 0.8 | 0.821 | 0.718 | mid | 521 | -0.2212 | 0.0209 | +0.273 | 0.028 | 3.66 |
| US-Ne2 | measured fraction >= 0.8 | 0.821 | 0.718 | wet | 421 | -0.2310 | 0.0252 | +0.198 | 0.033 | 4.86 |
| US-Ne3 | daily LE_F_MDS_QC >= 0.8 | 0.946 | 0.974 | dry | 710 | -0.1128 | 0.0211 | +0.336 | 0.026 | 2.13 |
| US-Ne3 | daily LE_F_MDS_QC >= 0.8 | 0.946 | 0.974 | mid | 681 | -0.1880 | 0.0175 | +0.250 | 0.034 | 4.46 |
| US-Ne3 | daily LE_F_MDS_QC >= 0.8 | 0.946 | 0.974 | wet | 667 | -0.2118 | 0.0098 | +0.167 | 0.022 | 3.02 |
| US-Ne3 | measured fraction >= 0.8 | 0.802 | 0.735 | dry | 551 | -0.1131 | 0.0276 | +0.320 | 0.027 | 2.26 |
| US-Ne3 | measured fraction >= 0.8 | 0.802 | 0.735 | mid | 535 | -0.1975 | 0.0213 | +0.249 | 0.040 | 5.13 |
| US-Ne3 | measured fraction >= 0.8 | 0.802 | 0.735 | wet | 466 | -0.2175 | 0.0102 | +0.121 | 0.026 | 3.22 |

| site | filter | b_dry/b_wet | k_dry/k_wet | abs(b) ordering | k ordering | same as full sample? |
|---|---|---|---|---|---|---|
| US-Ne1 | daily LE_F_MDS_QC >= 0.8 | 0.50 | 1.39 | wet > mid > dry | dry > mid > wet | yes / yes |
| US-Ne1 | measured fraction >= 0.8 | 0.63 | 1.41 | wet > mid > dry | dry > mid > wet | yes / yes |
| US-Ne2 | daily LE_F_MDS_QC >= 0.8 | 0.81 | 1.47 | wet > mid > dry | dry > mid > wet | yes / yes |
| US-Ne2 | measured fraction >= 0.8 | 0.78 | 1.68 | wet > mid > dry | dry > mid > wet | yes / yes |
| US-Ne3 | daily LE_F_MDS_QC >= 0.8 | 0.53 | 2.01 | wet > mid > dry | dry > mid > wet | yes / yes |
| US-Ne3 | measured fraction >= 0.8 | 0.52 | 2.65 | wet > mid > dry | dry > mid > wet | yes / yes |

### Supplementary table (Fig. S1): SWC median split x GPP tercile (b +/- cluster se; t; n)

| site | SWC | GPP low | GPP mid | GPP high |
|---|---|---|---|---|
| US-Ne1 | dry | -0.1555 +/- 0.0336 (t=-4.63; n=244) | -0.1538 +/- 0.0295 (t=-5.22; n=385) | +0.0923 +/- 0.0515 (t=+1.79; n=464) |
| US-Ne1 | wet | -0.2078 +/- 0.0199 (t=-10.43; n=481) | -0.0954 +/- 0.0347 (t=-2.75; n=340) | -0.1163 +/- 0.1057 (t=-1.10; n=270) |
| US-Ne2 | dry | -0.1911 +/- 0.0286 (t=-6.68; n=252) | -0.0928 +/- 0.0329 (t=-2.82; n=371) | +0.0069 +/- 0.0698 (t=+0.10; n=463) |
| US-Ne2 | wet | -0.2187 +/- 0.0227 (t=-9.66; n=447) | -0.0792 +/- 0.0303 (t=-2.61; n=317) | -0.0264 +/- 0.0909 (t=-0.29; n=240) |
| US-Ne3 | dry | -0.2229 +/- 0.0237 (t=-9.39; n=122) | -0.1478 +/- 0.0315 (t=-4.70; n=401) | -0.0206 +/- 0.0534 (t=-0.39; n=548) |
| US-Ne3 | wet | -0.1962 +/- 0.0123 (t=-15.92; n=580) | -0.1287 +/- 0.0505 (t=-2.55; n=289) | +0.2288 +/- 0.0682 (t=+3.36; n=153) |

## SWC-regime ratio b_dry/b_wet, law/occupancy split of T_dry - T_wet, instantaneous k ratio

| site | b_dry/b_wet [95% CI] | T_dry - T_wet [CI] | law part [CI] | occupancy part [CI] | law share | occ share | k_dry | k_wet | k_dry/k_wet [CI] |
|---|---|---|---|---|---|---|---|---|---|
| US-Ne1 | 0.51 [0.31, 0.68] | +0.0641 [-0.0018, +0.1340] | +0.1006 [+0.0590, +0.1586] | -0.0364 [-0.0853, +0.0033] | 1.57 | -0.57 | +0.362 | +0.256 | 1.41 [1.18, 1.74] |
| US-Ne2 | 0.84 [0.50, 1.19] | +0.0451 [-0.0146, +0.1183] | +0.0296 [-0.0303, +0.1080] | +0.0154 [-0.0455, +0.0776] | 0.66 | 0.34 | +0.342 | +0.229 | 1.49 [1.18, 2.00] |
| US-Ne3 | 0.54 [0.32, 0.72] | -0.0319 [-0.0994, +0.0607] | +0.0914 [+0.0510, +0.1497] | -0.1234 [-0.1689, -0.0585] | -2.86 | 3.86 | +0.336 | +0.171 | 1.97 [1.52, 2.63] |

### Identification check (instantaneous k_r vs increment b_r)

With LE_t = M_t + k SW_IN_t, M_{t+1} = rho M_t + noise (slow state) and SW_IN_{t+1} = phi SW_IN_t + noise, the increment regression gives a = rho - 1 and b = k (phi - rho): b is the instantaneous sensitivity times the persistence contrast between forcing and state, so its regime pattern mixes k_r with a_r and phi_r.

| site | regime | b_r | abs(b_r) | k_r | phi_r(SW_IN) | rho_r = 1 + a_r | k_r (phi_r - rho_r) | sd SW_IN | sd LE |
|---|---|---|---|---|---|---|---|---|---|
| US-Ne1 | dry | -0.1021 | 0.1021 | +0.362 | 0.30 | 0.53 | -0.085 | 68.1 | 40.9 |
| US-Ne1 | mid | -0.1825 | 0.1825 | +0.353 | 0.23 | 0.67 | -0.152 | 60.7 | 40.2 |
| US-Ne1 | wet | -0.1999 | 0.1999 | +0.256 | 0.26 | 0.72 | -0.118 | 77.5 | 44.0 |
| US-Ne2 | dry | -0.1714 | 0.1714 | +0.342 | 0.30 | 0.62 | -0.110 | 60.8 | 40.8 |
| US-Ne2 | mid | -0.1858 | 0.1858 | +0.288 | 0.25 | 0.66 | -0.118 | 69.5 | 44.8 |
| US-Ne2 | wet | -0.2049 | 0.2049 | +0.229 | 0.22 | 0.73 | -0.117 | 77.8 | 41.8 |
| US-Ne3 | dry | -0.1151 | 0.1151 | +0.336 | 0.31 | 0.54 | -0.078 | 60.9 | 32.6 |
| US-Ne3 | mid | -0.1935 | 0.1935 | +0.243 | 0.21 | 0.80 | -0.144 | 69.0 | 42.7 |
| US-Ne3 | wet | -0.2126 | 0.2126 | +0.171 | 0.26 | 0.76 | -0.085 | 78.5 | 44.9 |

- US-Ne1: |b| ranks wet > mid > dry; k ranks dry > mid > wet; DIFFERENT ordering. |b_dry|/|b_wet| = 0.51 vs k_dry/k_wet = 1.41.
- US-Ne2: |b| ranks wet > mid > dry; k ranks dry > mid > wet; DIFFERENT ordering. |b_dry|/|b_wet| = 0.84 vs k_dry/k_wet = 1.49.
- US-Ne3: |b| ranks wet > mid > dry; k ranks dry > mid > wet; DIFFERENT ordering. |b_dry|/|b_wet| = 0.54 vs k_dry/k_wet = 1.97.

### Same-day sensitivity k_r by SWC tercile (year-block bootstrap 95% CI) and b_fit vs k(phi - rho)

| site | regime | k_r | se_k (cluster) | 95% CI (boot) | b_fit | k_r (phi_r - rho_r) |
|---|---|---|---|---|---|---|
| US-Ne1 | dry | +0.362 | 0.017 | [+0.328, +0.394] | -0.1021 | -0.0849 |
| US-Ne1 | mid | +0.353 | 0.027 | [+0.297, +0.399] | -0.1825 | -0.1524 |
| US-Ne1 | wet | +0.256 | 0.024 | [+0.207, +0.301] | -0.1999 | -0.1183 |
| US-Ne2 | dry | +0.342 | 0.033 | [+0.271, +0.406] | -0.1714 | -0.1102 |
| US-Ne2 | mid | +0.288 | 0.025 | [+0.237, +0.334] | -0.1858 | -0.1177 |
| US-Ne2 | wet | +0.229 | 0.028 | [+0.173, +0.274] | -0.2049 | -0.1174 |
| US-Ne3 | dry | +0.336 | 0.026 | [+0.288, +0.389] | -0.1151 | -0.0775 |
| US-Ne3 | mid | +0.243 | 0.034 | [+0.173, +0.301] | -0.1935 | -0.1438 |
| US-Ne3 | wet | +0.171 | 0.021 | [+0.131, +0.213] | -0.2126 | -0.0853 |

k(phi - rho) ranges -0.152 to -0.078 vs b_fit -0.213 to -0.102; it reproduces the abs(b) ordering across SWC terciles at 0 of 3 sites.

## SWC -> TA null (target TA, source SWC, control SW_IN)

| site | pooled b (se, t) | dry b (se, t) | mid b (se, t) | wet b (se, t) |
|---|---|---|---|---|
| US-Ne1 | +0.0042 (0.0072, t=+0.57) | +0.0261 (0.0250, t=+1.04) | -0.0234 (0.0634, t=-0.37) | -0.0025 (0.0341, t=-0.07) |
| US-Ne2 | -0.0034 (0.0074, t=-0.46) | +0.0214 (0.0363, t=+0.59) | +0.0480 (0.0594, t=+0.81) | -0.0381 (0.0318, t=-1.20) |
| US-Ne3 | -0.0080 (0.0064, t=-1.25) | -0.0043 (0.0182, t=-0.24) | -0.0170 (0.0333, t=-0.51) | -0.0262 (0.0296, t=-0.88) |

Units: b in K d-1 per % (vol.) SWC; T in d-1.

## Crop split (Ne2/Ne3 rotation; two-cluster split on site-year peak daily GPP)

- US-Ne2: threshold peak GPP = 25.2 umol m-2 s-1; maize (13): [2001, 2003, 2005, 2007, 2009, 2011, 2012, 2013, 2015, 2017, 2019, 2021, 2023]; soy (10): [2002, 2006, 2008, 2010, 2014, 2016, 2018, 2020, 2022, 2024]; unassigned (no GPP) (1): [2004]
- US-Ne3: threshold peak GPP = 21.5 umol m-2 s-1; maize (13): [2001, 2003, 2005, 2007, 2009, 2011, 2013, 2016, 2017, 2018, 2019, 2021, 2023]; soy (10): [2002, 2004, 2006, 2008, 2010, 2012, 2014, 2020, 2022, 2024]; unassigned (no GPP) (1): [2015]

| site | crop | years | regime | n | b (d-1) | se_b | c | T | k inst. | b_dry/b_wet |
|---|---|---|---|---|---|---|---|---|---|---|
| US-Ne1 | maize | 24 | dry | 728 | -0.1021 | 0.0147 | +1.148 | -0.1172 | +0.362 | 0.51 |
| US-Ne1 | maize | 24 | mid | 729 | -0.1825 | 0.0201 | +0.931 | -0.1699 | +0.353 | 0.51 |
| US-Ne1 | maize | 24 | wet | 727 | -0.1999 | 0.0184 | +0.907 | -0.1813 | +0.256 | 0.51 |
| US-Ne2 | maize | 13 | dry | 404 | -0.1212 | 0.0276 | +1.134 | -0.1374 | +0.410 | 0.55 |
| US-Ne2 | maize | 13 | mid | 428 | -0.2028 | 0.0400 | +1.018 | -0.2065 | +0.334 | 0.55 |
| US-Ne2 | maize | 13 | wet | 348 | -0.2194 | 0.0357 | +1.265 | -0.2775 | +0.282 | 0.55 |
| US-Ne2 | soy | 10 | dry | 324 | -0.2105 | 0.0490 | +0.563 | -0.1184 | +0.253 | 1.10 |
| US-Ne2 | soy | 10 | mid | 263 | -0.1446 | 0.0187 | +0.516 | -0.0747 | +0.211 | 1.10 |
| US-Ne2 | soy | 10 | wet | 323 | -0.1906 | 0.0217 | +0.740 | -0.1410 | +0.200 | 1.10 |
| US-Ne3 | maize | 13 | dry | 368 | -0.0707 | 0.0374 | +1.489 | -0.1053 | +0.382 | 0.37 |
| US-Ne3 | maize | 13 | mid | 422 | -0.2101 | 0.0243 | +1.028 | -0.2159 | +0.311 | 0.37 |
| US-Ne3 | maize | 13 | wet | 393 | -0.1909 | 0.0126 | +0.828 | -0.1580 | +0.184 | 0.37 |
| US-Ne3 | soy | 10 | dry | 353 | -0.1350 | 0.0288 | +1.102 | -0.1487 | +0.279 | 0.60 |
| US-Ne3 | soy | 10 | mid | 265 | -0.1552 | 0.0206 | +0.504 | -0.0782 | +0.151 | 0.60 |
| US-Ne3 | soy | 10 | wet | 292 | -0.2260 | 0.0154 | +0.569 | -0.1287 | +0.144 | 0.60 |

## Mixture vs pooled T (SWC terciles): sum_r pi_r T_r vs T_pooled

- US-Ne1: mixture -0.1561 d-1 vs pooled -0.1728 d-1; between-regime share of Cov(SW_IN, LE) = 0.067
- US-Ne2: mixture -0.1617 d-1 vs pooled -0.1644 d-1; between-regime share of Cov(SW_IN, LE) = 0.078
- US-Ne3: mixture -0.1357 d-1 vs pooled -0.1432 d-1; between-regime share of Cov(SW_IN, LE) = 0.046

## Notes

- Residual lag-1 autocorrelation (pooled): US-Ne1 -0.057; US-Ne2 -0.060; US-Ne3 -0.090. Regime-level rho1 uses consecutive rows of the same year, which are not always consecutive days.
- The bootstrap resamples years with replacement (24 blocks); regime tercile thresholds are held fixed at their full-sample values.
- Law/occupancy SHARES are uninformative where T_dry - T_wet is near zero; read the parts and their CIs.
- Fig. 3 carries no numbers; ratios are in the caption above. Fig. S1 (figures/figA1_mead_2d) is a heatmap of b with |t| < 2 cells hatched; its numbers are the supplementary table above and out/mead_2d.csv.
- Correction to the previous version of this summary: the GPP-high column of the 2-D table has b >= 0 in 3 of 6 cells (previously misstated as 4 of 6), and b is not negative in every regime (the GPP-high tercile point estimates are positive, CIs spanning zero).
- Hourly extract check: daily means of the hourly LE, SW_IN, TA and SWC_F_MDS_1 reproduce the daily file.
- Measurement gaps are regime-dependent: the fraction of daytime hours with measured LE and SW_IN is US-Ne1 dry 0.86 / wet 0.79, US-Ne2 dry 0.91 / wet 0.82, US-Ne3 dry 0.90 / wet 0.85; under the strict daily filter n(dry) / n(wet) = US-Ne1 570 / 403, US-Ne2 624 / 421, US-Ne3 551 / 466. Gap-filled LE (MDS look-up on SW_IN, TA, VPD) is therefore over-represented in the wet tercile of the full-sample daily fits.
