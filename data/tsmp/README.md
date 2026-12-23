# TSMP EUR-11 control simulation — France box

`FR_box_v1Baseline.nc`: the control (baseline) simulation of Zhang et al. (2026) over the 120 km × 120 km box in the Rhône valley (10 × 10 cells at 12 km; centre 45.58° N, 4.38° E; extent 45.01–46.16° N, 3.56–5.20° E; slice `rlat[179:189], rlon[177:187]` of the EUR-11 grid), June–August 1990–2022. Grid cells are not averaged.

Dimensions `(year, hour | day, y, x)`: `year` 1990–2022; `day` 0–91 with day 0 = 1 June; `hour` 1563 daylight steps (92 days × 17 daylight hours, the last day one hour short); `lat`, `lon` are 2-D.

| variable | resolution | notes |
|---|---|---|
| `IF_SM_to_T` | hourly | archived time-varying LKIF, soil moisture → 2 m temperature, conditioned on evapotranspiration and net shortwave radiation (nats h⁻¹) |
| `IF_R_to_T` | hourly | net shortwave radiation → 2 m temperature (not used in the paper) |
| `*_daylight` | daily | mean over daylight hours (06–21 local time) |
| `*_daily` | daily | 24 h mean |

Meteorological variables: `sur_swc` (0–10 cm volumetric soil water, m³ m⁻³), `ET` (evapotranspiration, mm day⁻¹; the `mm s⁻¹` unit attribute in the source archive is incorrect), `T_2M` (2 m air temperature), `ASOB_S` (net shortwave radiation at the surface), `FSH` (sensible heat flux, positive upward; 24 h only). `ET` is missing for 2022.

Information-flow cells that the original computation never processed were stored as 0.0 and are `NaN` here (about 35 % of `IF_SM_to_T`). The archived hourly flow contains isolated extreme values, so the paper summarises it by daily medians over the box, clipped at 0.15 nats h⁻¹.

Source: Zhang, Y., Hagan, D. F. T., Miralles, D. G., Goergen, K., and Kollet, S.: Information flow causality reveals land–atmosphere coupling dynamics during compound dry–hot events in Europe, Climate Dynamics, https://doi.org/10.1007/s00382-026-08499-0, 2026; simulation code and data: https://doi.org/10.26165/JUELICH-DATA/2JHQSU. Please cite both when you use this file.

Used by `code/tsmp_regime.py` (Figs. 5 and S2) and, through its tables, `code/fig_2003.py` (Fig. 6a, b).
