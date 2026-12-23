# TSMP France box (control run): regime-resolved linear LKIF — Figures 4, 6 (a, b) and 7

Script `code/tsmp_regime.py` (Figure 6 drawn by `code/fig_2003.py` from the CSVs); runtime 1.6 min; year-block bootstrap B = 300; fixed-law null realisations 200; calibration 300 null datasets, 200 replicates per scenario. Only the control simulation (v1Baseline, 1990–2022) is used.

## Data and identification
- CTL 1990–2022, 10×10 cells, daylight-mean daily fields; 300300 complete cell-days with a forward increment; 217548 identified.
- Saturation floor SM ≥ 0.395: 27.6% of cell-days excluded as a non-identified regime (2 cells are saturated in every summer).
- Saturated-only fit (out/tsmp_saturated_fit.csv): b = 388 ± 22 K d⁻¹ per m³ m⁻³ on 82,752 saturated cell-days with SD(SM) = 6.3e-04 m³ m⁻³ — about 283× the identified pooled |b| and driven by SM variations of order 10⁻³ m³ m⁻³ (a 6.3e-04 SD change in SM moves dT by 0.24 K d⁻¹): the coefficient is not a physical sensitivity, which is why the regime is excluded rather than pooled.

## Pooled fixed law (CTL, identified cell-days)
- total form: b = -1.37 [-1.78, -1.05] K d⁻¹ per m³ m⁻³ (cluster SE 0.20); a = -0.247 d⁻¹, τ = 4.04 d, ρ = 1+a = 0.753, φ(SM) = 0.978, residual ρ₁ = 0.129; c = -0.0060; T = 0.0082 [0.0055, 0.0117] d⁻¹; n_relax per cell = 538.
- direct form (ET as mediator): b = 0.03 [-0.38, 0.43]; a = -0.148; T = -0.0002 [-0.0024, 0.0024].
- fixed law without 2003 (used for occupancy predictions): b = -1.32 ± 0.20 (year-cluster SE).

## Figure 5a: b by SM quintile (total form; direct form alongside)
n_relax/cell-year = n·h divided by (contributing cells × contributing years); it is the number printed in the tick labels.

| quintile | SM range | n | b [95% CI] | b direct [95% CI] | a_r | ρ_r=1+a | φ_r | c_r | T_r | n_relax/cell-year | ρ₁ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Q1 | 0.039–0.154 | 43510 | -2.06 [-3.41, -0.36] | 1.63 [-0.01, 3.60] | -0.247 | 0.753 | 0.784 | -0.0017 | 0.0036 | 4.8 | 0.12 |
| Q2 | 0.154–0.214 | 43509 | -1.46 [-3.38, 0.26] | -0.78 [-2.55, 0.92] | -0.240 | 0.760 | 0.620 | -0.0002 | 0.0003 | 3.9 | 0.14 |
| Q3 | 0.214–0.261 | 43510 | -0.56 [-2.59, 1.23] | 0.38 [-1.75, 2.33] | -0.251 | 0.749 | 0.588 | -0.0001 | 0.0001 | 4.0 | 0.13 |
| Q4 | 0.261–0.318 | 43509 | -2.38 [-4.33, -0.68] | -0.43 [-2.18, 1.24] | -0.241 | 0.759 | 0.704 | -0.0001 | 0.0003 | 3.7 | 0.13 |
| Q5 | 0.318–0.395 | 43510 | -1.31 [-2.61, -0.05] | -1.19 [-2.54, 0.23] | -0.258 | 0.742 | 0.890 | -0.0005 | 0.0006 | 3.9 | 0.13 |
- H_law (all five b_r equal, total form), cluster-robust Wald χ²(4) = 2.6, p = 0.62 (for the caption).
- driest/wettest tercile b ratio = 0.84 [0.35, 1.77] (b_dry = -1.53, b_mid = -0.63, b_wet = -1.82; a_dry = -0.245, a_mid = -0.245, a_wet = -0.252; φ_dry = 0.878, φ_mid = 0.778, φ_wet = 0.935).

## Figure 5b, c: within/between decomposition and regime means (SM quintiles)
- Cov(SM, T) = -0.0839 = within -0.0072 + between -0.0768; between share = 0.91 [0.90, 0.93].
- Var(T): between share = 0.06 [0.04, 0.07].
- regime means (μ_SM, μ_T °C): Q1: (0.103, 19.0); Q2: (0.186, 17.7); Q3: (0.238, 17.3); Q4: (0.288, 16.9); Q5: (0.359, 16.4).
- mixture flow Σπ_r T_r = 0.0010 [0.0004, 0.0016] vs pooled T = 0.0082 [0.0055, 0.0117] d⁻¹ (ratio mixture/pooled = 0.12).

## Figure 5d, e: rolling 30-day windows (identified cell-days, all cells pooled)
- climatological b_t: range -2.00 to -0.61; window centred 16 Jun b = -1.44 [-2.02, -0.88] vs 15 Aug b = -0.66 [-1.17, -0.21]; a_t ranges -0.297–-0.242, φ_t ranges 0.971–0.981; n_relax per cell per window 164.8–216.2.
- 2003 alone: b_t range -3.01 to 1.89; 16 Jun -2.86, 15 Aug 1.89; a_2003 range -0.459–-0.151.
- climatological c_t: range -0.0069 to -0.0051 (16 Jun -0.0051 [-0.0064, -0.0040], 15 Aug -0.0054 [-0.0067, -0.0040]); 2003 c_t range -0.0113 to -0.0013 (16 Jun -0.0113, 15 Aug -0.0020); 2003 c_t lies outside the climatological 95% CI in 26/62 windows.
- fixed-law null with SM×doy interaction (fitted on 1990–2022 minus 2003; AR(1) ρ = 0.129, seasonal SD): the observed 2003 b_t lies inside the 2.5–97.5% band in 51/62 windows; outside in 11 (centres 05 Jul, 17 Jul, 18 Jul, 19 Jul, 20 Jul, 29 Jul, 30 Jul, 01 Aug, 14 Aug, 15 Aug, 16 Aug).
- flat fixed-law null (no interaction): inside in 45/62 windows; outside in 17. Median band width: SM×doy null 2.48, flat null 2.40; year-block CI width of the climatology 1.19.
- Verdict: the 2003 b_t is NOT cleanly separated by the two nulls (it leaves both bands in a minority of windows, and the two bands are about equally wide).
- Diagnostic: residual SD of the 2003 increments under the SM×doy law = 2.00 K d⁻¹ vs 2.18 used by the null (ratio 0.92).

## Figure 5f: Var(log|T_t|) decomposition
- calendar (climatological 30-d windows): Var(log|T|) = 0.1033; Var(log|b|) = 0.0653 (b share 0.63), Var(log|c|) = 0.0095 (share 0.09), 2Cov = 0.0285 (share 0.28).
- years (30-d window centred 8 Aug): Var(log|T|) = 1.7448; Var(log|b|) = 1.0609 (b share 0.61), Var(log|c|) = 0.4561 (share 0.26), 2Cov = 0.2278 (share 0.13).

## Figure 6a, b: the 2003 event in TSMP
- archived hourly IF (daily box median, clipped 0.15), 3–14 Aug: 2003 = 0.0734 nats h⁻¹, median of the other 32 years = 0.0142, ratio = 5.2× [4.4, 6.4] (year-block CI of the reference). Climatological median and 5–95% band are over the other 32 years.
- linear 12-day window (3–14 Aug, cells pooled): T_2003 = -0.0009 d⁻¹ (b = 0.22 ± 0.49 cell-cluster SE, c = -0.0041, a = -0.330); rank of 2003 among 33 years by T (largest first) = 28, by |T| = 32.
- other 32 years: median 0.0078, IQR [0.0029, 0.0154] (width 0.0125), 5–95% [-0.0098, 0.0268] d⁻¹.
- all 33 years pooled: window T = 0.0011 with year-block 95% CI [-0.0037, 0.0091] (width 0.0128, i.e. 1.03× the between-year IQR); pooled window b = -0.18 [-1.18, 0.70].
- n_relax per cell in the 2003 window = 3.96.
- fixed-law occupancy prediction b_fixed × c_2003 = -1.32 × -0.0041 = 0.0054 d⁻¹; rank among 33 years = 22 (by |·|: 22).

## Figure S2: calibration of the early-vs-late regime-contrast test (CTL, 1990–2006 vs 2007–2022)
- generator: CTL law fitted on all identified cell-days (total form): a = -0.247, b = -1.37, g_R = 0.0034; AR(1) ρ = 0.129, innovation SD 2.03–2.36 K d⁻¹ over the season; T simulated recursively from the observed 1 June T along the observed SM and R paths of each year. Terciles of the full identified record at SM = 0.197, 0.279. Piecewise law for N2: b_r = -1.53, -0.63, -1.82 (dry, mid, wet).
- statistic: max_r |b_r(late) − b_r(early)| / se_r with se_r² = V_early + V_late (year-cluster variances; the periods share no years); unstudentised max_r |Δb_r|. Thresholds (95th percentiles of 300 N1 datasets): studentised 2.57, unstudentised 1.366 K d⁻¹ per m³ m⁻³.

| scenario | n | studentised rejection rate [Wilson 95%] | unstudentised rejection rate [Wilson 95%] | mean Δb_mid | mean se(Δb_mid) |
|---|---|---|---|---|---|
| N1 | 200 | 0.055 [0.031, 0.096] | 0.055 [0.031, 0.096] | 0.00 | 0.70 |
| N2 | 200 | 0.040 [0.020, 0.077] | 0.035 [0.017, 0.070] | 0.04 | 0.71 |
| N3 | 200 | 0.030 [0.014, 0.064] | 0.240 [0.186, 0.304] | 0.01 | 1.09 |
| A_0.5 | 200 | 0.130 [0.090, 0.184] | 0.145 [0.103, 0.200] | 0.63 | 0.69 |
| A_1.0 | 200 | 0.210 [0.159, 0.272] | 0.345 [0.283, 0.413] | 1.08 | 0.70 |
| A_2.0 | 200 | 0.770 [0.707, 0.823] | 0.875 [0.822, 0.914] | 2.21 | 0.70 |
| A_3.0 | 200 | 0.980 [0.950, 0.992] | 0.995 [0.972, 0.999] | 3.34 | 0.70 |

Observed early-vs-late test on CTL:

| tercile | SM range | b early (1990–2006) | b late (2007–2022) | Δb | se(Δb) | z |
|---|---|---|---|---|---|---|
| dry | 0.039–0.197 | -0.77 | -2.24 | -1.47 | 0.68 | -2.14 |
| mid | 0.197–0.279 | -1.80 | 0.70 | +2.50 | 1.64 | +1.52 |
| wet | 0.279–0.395 | -1.45 | -2.36 | -0.90 | 0.97 | -0.93 |
- studentised statistic = 2.14 (threshold 2.57; calibrated p = 0.100); unstudentised = 2.50 (threshold 1.37; calibrated p = 0.000).

## Notes, surprises and failures
- No detectable regime dependence of b across SM quintiles (H_law p = 0.62; dry/wet tercile ratio 0.84 [0.35, 1.77]). b is small (-1.37 K d⁻¹ per m³ m⁻³, i.e. -0.12 K d⁻¹ per SD of SM) and vanishes in the direct form (b_direct = 0.03), so the SM→T increment effect is carried by ET. a_r and φ_r are also nearly regime-invariant (a: -0.258 to -0.240; φ: 0.59 to 0.89); regime dependence of T_r enters through c_r.
- Mixture flow Σπ_r T_r is 0.12 of the pooled T: 91% of Cov(SM, T) is between-regime (dry→hot) while only 6% of Var(T) is.
- 2003: the archived IF is 5.2× the other-year median in the event window, but the linear 12-day-window T_2003 = -0.0009 d⁻¹ is near zero (rank 32/33 by |T|); the fixed-law occupancy prediction ranks 22/33. n_relax per cell in the window is 4.0 (not < 1: τ ≈ 4 d in this model). The pooled-window CI width (0.0128) is 1.03× the between-year IQR (0.0125).
- Fig. 5d: the 2003 b_t leaves the SM×doy band in 11/62 windows and the flat band in 17/62, mainly where b_2003 turns positive after 10 Aug; the two null bands are nearly the same width, so the doy interaction adds little.
- Var(log|T_t|) is b-dominated on both axes (b share 0.63 across the calendar, 0.61 across years).
- Calibration: false-alarm rates of the studentised statistic are 0.055, 0.040, 0.030 (N1, N2, N3); unstudentised 0.055, 0.035, 0.240. Power of the studentised test at δ = 0.5, 1, 2, 3: 0.13, 0.21, 0.77, 0.98 (the CTL law's own b is -1.37).
- Observed early-vs-late: max |Δb_r|/se = 2.14, calibrated p = 0.100. Mean simulated se(Δb_mid) under N1 = 0.70 vs observed se(Δb_mid) = 1.64.
- Fig. 5d null: AR(1) innovation SD varies with day of season (15-day smoothed residual SD), a single ρ; dT is synthetic while T, SM, R follow the observed 2003 paths.
- Fig. S2: identified cell-days only (SM < 0.395); terciles fixed from the full identified record; year-cluster covariances within each period.
- No failures; no replicate counts were reduced.
- Runtime 1.6 min.
