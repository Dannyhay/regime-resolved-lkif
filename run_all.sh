#!/usr/bin/env bash
# Reproduce all tables (out/) and figures (figures/) of the paper. Run from the repository root.
set -euo pipefail
cd "$(dirname "$0")"
# theory, concept figures and synthetic systems
python code/regime_schematic.py
python code/synthetic_figs.py
python code/persistence_contrast_check.py
python code/theory_checks.py
# applications
python code/mead_regime.py
python code/china_regime.py
python code/tsmp_regime.py
python code/era5_regime.py
python code/fig_2003.py                    # needs the tables written by tsmp_regime.py and era5_regime.py
# checks reported in the text and the Supporting Information
python code/partition_reference.py
python code/china_reweighting.py
python code/tsmp_season_check.py
python code/era5_persistence_by_hour.py    # needs out/era5_hourly_by_hour.csv
python code/china_fixed_response_test.py   # the longest step
echo "done: see out/ and figures/"
