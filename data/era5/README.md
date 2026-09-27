# ERA5-Land / ERA5 at Trappes (2003 heatwave core)

`site.csv`: hourly June–August 1979–2022 at the grid point nearest 48.8° N, 2.0° E.

| column | variable | source | unit |
|---|---|---|---|
| `time` | UTC | | |
| `T` | 2 m temperature | ERA5-Land | °C |
| `SM` | root-zone soil moisture, layers 1–3 weighted by thickness (0–7, 7–28, 28–100 cm) | ERA5-Land | m³ m⁻³ |
| `Z` | 500 hPa geopotential height (6-hourly, linearly interpolated to hourly) | ERA5 | m |
| `H` | 850 hPa temperature (6-hourly, linearly interpolated to hourly) | ERA5 | °C |

`download_era5_sites_fast.py` rebuilds the file from the Copernicus Climate Data Store point time-series products (needs a CDS account and `cdsapi`):

```bash
python data/era5/download_era5_sites_fast.py --site trappes --start 1979-01-01 --end 2022-12-31
```

Contains modified Copernicus Climate Change Service information (2026). Neither the European Commission nor ECMWF is responsible for any use of this information. Cite Muñoz-Sabater et al. (2021), https://doi.org/10.5194/essd-13-4349-2021, and Hersbach et al. (2020), https://doi.org/10.1002/qj.3803.

Used by `code/era5_regime.py` (Fig. 8c–f).
