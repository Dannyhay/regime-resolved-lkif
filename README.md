# Mechanism or State Occupancy? Regime-resolved linear information flow

Code and data for

> Siddique, F., Hagan, D. F. T., Wang, G., Zhang, Y., and Vannitsem, S.: Mechanism or State Occupancy? Interpreting Changes in Land–Atmosphere Information Flow, manuscript prepared for *Water Resources Research*, 2026.

Repository: https://github.com/Dannyhay/regime-resolved-lkif

The repository reproduces the figures and the numbers in the paper and its Supporting Information from the data in `data/`. The linear Liang–Kleeman information flow (LKIF) is the product of an increment coefficient *b* and a covariance factor *c*, T = b·c. The code estimates both factors by regime and through time, splits every change of flow exactly into a coefficient term and a covariance-factor term, and compares time-varying estimates with the flow that one fixed response produces.

**Names in the code and tables.** Earlier versions of the paper used other words for the same quantities. In variable names, table columns and the `*_summary.md` files, `law` is the coefficient term (or the fitted response), `occ`/`occupancy` in a split of T is the covariance-factor term, and `H_law` is the hypothesis H_b of a common coefficient. "Occupancy" in the paper means only how often each state or regime is visited.

## Contents

```
code/
  rlkif.py                        estimator library: increment regression, regime fits, two-factor (Shapley) split,
                                  within/between decomposition, year-block bootstrap, rolling windows
  figstyle.py, _partial.py        shared figure style; helper that reuses parts of a script in the checks
  regime_schematic.py             Fig. 1: definition of a regime estimate
  synthetic_figs.py               Fig. 2 (concept) and Fig. 3 (precision vs. process time), Appendix C numbers
  persistence_contrast_check.py   Table B1
  theory_checks.py                Table A1 and the split of T when only b is doubled (Sect. 2.2)
  mead_regime.py                  Fig. 4, Fig. S1, Table S1: Mead flux towers (US-Ne1, US-Ne2, US-Ne3)
  china_regime.py                 Fig. 5, Table D1 and Fig. S2 (Amazon), including a Python port of the
                                  time-varying LKIF estimator (MtvLK) of Zhou et al. (2024)
  china_figs_from_csv.py          redraws Figs. 5 and S2 from the tables in out/ without re-estimation
  china_reweighting.py            Table S2: contribution of the change in regime frequencies
  china_fixed_response_test.py    Table S3 (power) and the simulated range of the flow (Sect. 5.2)
  tsmp_regime.py                  Figs. 6 and 7: TSMP France box, control run; tables used by Fig. 8a,b
  tsmp_season_check.py            change of the coefficient through the season (Sect. 5.3)
  partition_reference.py          between-regime shares against the single-line reference; Table S4
  era5_regime.py                  ERA5-Land analysis at Trappes; tables used by Fig. 8c-f
  era5_persistence_by_hour.py     persistence contrast by hour of day (Sect. 5.5)
  fig_2003.py                     Fig. 8 (2003 heatwave), assembled from the TSMP and ERA5-Land tables
third_party/
  mtvlk_matlab/                   reference MATLAB implementation of MtvLK (Zhou et al., 2024), used only to verify the port
data/                             input data (see "Data" below and the README in each folder)
out/                              result tables and summaries written by the scripts (as used in the paper)
figures/                          figures as used in the paper (PDF and PNG)
```

Figure files keep the names under which they were first drafted. In the paper they appear as follows:

| paper | file | script |
|---|---|---|
| Fig. 1 | `fig_regimes` | `regime_schematic.py` |
| Fig. 2 | `fig1_concept` | `synthetic_figs.py` |
| Fig. 3 | `fig2_scaling` | `synthetic_figs.py` |
| Fig. 4 | `fig3_mead` | `mead_regime.py` |
| Fig. 5 | `fig_china` | `china_regime.py` |
| Fig. 6 | `fig4_tsmp_regimes` | `tsmp_regime.py` |
| Fig. 7 | `fig7_calibration` | `tsmp_regime.py` |
| Fig. 8 | `fig6_2003` | `tsmp_regime.py` and `era5_regime.py`, then `fig_2003.py` |
| Fig. S1 | `figA1_mead_2d` | `mead_regime.py` |
| Fig. S2 | `figA2_amazon` | `china_regime.py` |

`era5_regime.py` also writes a stand-alone diagnostic figure, `fig6_era5_2003`, which is not in the paper.

## Running

Python 3.10 or later:

```bash
pip install -r requirements.txt      # or: conda env create -f environment.yml
bash run_all.sh                      # about 45-60 minutes; mostly china_regime.py and china_fixed_response_test.py
```

or run the scripts individually from the repository root, e.g. `python code/mead_regime.py`. `fig_2003.py` must run after `tsmp_regime.py` and `era5_regime.py`, because it reads their tables in `out/`; `era5_persistence_by_hour.py` must run after `era5_regime.py`.

- `china_regime.py` checks the Python port of MtvLK against the reference MATLAB code if GNU Octave is installed (`octave` on the path). Without Octave the check is skipped and noted in `out/china_summary.md`; all other results are unaffected. `QUICK=1 python code/china_regime.py` runs a fast test with few bootstrap and null replicates, and so does `NREP=20 python code/china_fixed_response_test.py`; both overwrite the tables in `out/`.
- `synthetic_figs.py` caches its simulations in `out/synth_fig2_scaling.csv`; set `RERUN=1` to recompute them.
- All random numbers are drawn from fixed seeds, so a rerun reproduces the tables in `out/` up to floating-point rounding.

## Data

| folder | data set | source and licence |
|---|---|---|
| `data/mead/` | AmeriFlux FLUXNET daily files (v1.3_r1), US-Ne1, US-Ne2, US-Ne3, 2001–2024 | AmeriFlux, CC BY 4.0 |
| `data/mead_hr/` | hourly June–August extract of the same product (`extract_hourly.py` rebuilds it from the HR files) | AmeriFlux, CC BY 4.0 |
| `data/china/` | monthly Southeast China and Amazon series (GLASS GPP and LAI; ERA5-Land soil moisture; ERA5 temperature, radiation and VPD), 1981/82–2018 | Siddique et al. (2026) |
| `data/tsmp/` | TSMP EUR-11 control simulation, 10 × 10-cell France box, JJA 1990–2022, including the archived hourly LKIF | Zhang et al. (2026) |
| `data/era5/` | hourly JJA 1979–2022 at the grid point nearest Trappes (48.8° N, 2.0° E): ERA5-Land T and root-zone SM; ERA5 Z500 and T850 (`download_era5_sites_fast.py` rebuilds it) | Copernicus Climate Change Service, Copernicus licence |

Please cite the original data sources when you use these data:

- AmeriFlux sites: Suyker, A.: AmeriFlux FLUXNET-1F US-Ne1, US-Ne2, US-Ne3, Ver. 1.3, AmeriFlux AMP (see the site pages at https://ameriflux.lbl.gov for the DOIs), and Suyker and Verma (2012), https://doi.org/10.1016/j.agrformet.2012.05.021.
- Southeast China and Amazon: Siddique, F., Hagan, D. F. T., Wang, G., Docquier, D., and Vannitsem, S.: Benchmarking conditioners in Liang–Kleeman information flow: application to land–atmosphere interactions in humid forests, Earth Syst. Dynam., 17, 1551–1572, https://doi.org/10.5194/esd-17-1551-2026, 2026; GLASS: Liang et al. (2021), https://doi.org/10.1175/BAMS-D-18-0341.1.
- TSMP: Zhang, Y., Hagan, D. F. T., Miralles, D. G., Goergen, K., and Kollet, S.: Information flow causality reveals land–atmosphere coupling dynamics during compound dry–hot events in Europe, Climate Dynamics, https://doi.org/10.1007/s00382-026-08499-0, 2026; simulation code and data: https://doi.org/10.26165/JUELICH-DATA/2JHQSU.
- ERA5-Land: Muñoz-Sabater et al. (2021), https://doi.org/10.5194/essd-13-4349-2021; ERA5: Hersbach et al. (2020), https://doi.org/10.1002/qj.3803. The files contain modified Copernicus Climate Change Service information (2026).

## Time-varying LKIF (MtvLK)

`china_regime.py` contains a Python port of `multiLK_code.m` from the MtvLK MATLAB toolbox of Zhou et al. (2024), https://doi.org/10.1175/JCLI-D-23-0207.1, as distributed in https://github.com/FareehaSiddique/Conditioners-LKIF (MIT licence). With Octave installed, the port reproduces the reference code to machine precision (`out/china_mtvlk_verification.csv`). The reference code is included unchanged in `third_party/mtvlk_matlab/`; see `third_party/NOTICE.md`.

## Licence

Code: MIT (see `LICENSE`). Result tables in `out/` and figures in `figures/`: CC BY 4.0. Input data in `data/` remain under the terms of their original providers (table above). The MATLAB reference code in `third_party/` keeps its own licence.

## Citation

See `CITATION.cff`. Please cite the paper when you use this code.

## Contact

Daniel Fiifi Tawia Hagan, Ghent University (daniel.hagan@ugent.be)
