#!/usr/bin/env python3
"""
Fast ERA5 point time-series downloader for the 2003/2010 heatwave attribution.

Primary route: Copernicus CDS time-series products backed by ARCO/Zarr.
This is much faster for long records at one point than requesting regional
ERA5/ERA5-Land grids year by year.

Output used in this repository (data/era5/site.csv):
  site.csv       -> Trappes / 2003 European heatwave
  site_2010.csv  -> Voronezh / 2010 Russian heatwave

Required variables:
  T   : ERA5-Land 2-m temperature [degC], hourly
  SM  : ERA5-Land 0-100 cm depth-weighted soil water [m3 m-3], hourly
  Z   : ERA5 500-hPa geopotential height [m], 6-hourly -> hourly interpolation
  H   : ERA5 850-hPa temperature [degC], 6-hourly -> hourly interpolation
Optional:
  VPD : from ERA5-Land T2m and D2m [hPa]

Examples
--------
# Both sites, current attribution baseline:
python download_era5_sites_fast.py --site all --start 1979-01-01 --end 2022-12-31

# One site only:
python download_era5_sites_fast.py --site trappes
python download_era5_sites_fast.py --site voronezh

# Cheap validation before committing to the full 1979-2022 pull:
python download_era5_sites_fast.py --site trappes --test

# Include VPD:
python download_era5_sites_fast.py --site all --vpd

# Redownload cached payloads:
python download_era5_sites_fast.py --site all --force

Credentials are read by cdsapi from ~/.cdsapirc.
"""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr


SITES = {
    # Coordinates intentionally preserve the focal coordinates used in the
    # earlier regional download workflow.
    "trappes": {
        "lat": 48.8,
        "lon": 2.0,
        "out": "site.csv",
        "label": "Trappes / 2003 European mega-heatwave",
    },
    "voronezh": {
        "lat": 51.7,
        "lon": 39.2,
        "out": "site_2010.csv",
        "label": "Voronezh / 2010 Russian mega-heatwave",
    },
}

LAND_DATASET = "reanalysis-era5-land-timeseries"
PL_DATASET = "reanalysis-era5-pressure-levels-timeseries"

# reanalysis-era5-land-timeseries groups its parameters ("2m temperature",
# "soil water", ...); a request mixing groups can silently return only one
# group's data, and even a request for 3 variables from the SAME group
# ("volumetric_soil_water_layer_1/2/3") has been observed to fail outright
# with MultiAdaptorNoDataError. So every land variable is requested on its
# own and the results are merged afterwards -- more requests, but each one
# is small and its failure mode is unambiguous.
TEMP_VARS = ["2m_temperature"]
DEWPOINT_VARS = ["2m_dewpoint_temperature"]      # only fetched when --vpd
SOIL_VARS = [
    "volumetric_soil_water_layer_1",
    "volumetric_soil_water_layer_2",
    "volumetric_soil_water_layer_3",
]
PL_VARS = ["geopotential", "temperature"]
PL_LEVELS = ["500", "850"]     # only these two are used downstream


def _looks_valid_payload(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 1000:
        return False
    if zipfile.is_zipfile(path):
        try:
            with zipfile.ZipFile(path) as zf:
                return any(n.lower().endswith((".nc", ".nc4", ".netcdf")) for n in zf.namelist())
        except Exception:
            return False
    try:
        with xr.open_dataset(path):
            return True
    except Exception:
        return False


def retrieve(client, dataset: str, request: dict, target: Path, force: bool = False) -> Path:
    """Restartable CDS retrieval; handles either NetCDF or ZIP responses."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if not force and _looks_valid_payload(target):
        print(f"  cached: {target}", flush=True)
        return target

    if force and target.exists():
        target.unlink()

    tmp = target.with_suffix(target.suffix + ".part")
    if tmp.exists():
        tmp.unlink()

    print(f"  requesting {dataset} -> {target}", flush=True)
    result = client.retrieve(dataset, request)
    result.download(str(tmp))

    if not _looks_valid_payload(tmp):
        raise RuntimeError(f"CDS returned an unreadable payload: {tmp}")
    os.replace(tmp, target)
    print(f"  wrote {target} ({target.stat().st_size / 1e6:.1f} MB)", flush=True)
    return target


def _normalise_time(ds: xr.Dataset) -> xr.Dataset:
    """Rename the dataset's time coordinate/dimension to 'time'."""
    for cand in ("time", "valid_time", "date"):
        if cand in ds.dims or cand in ds.coords:
            if cand != "time":
                ds = ds.rename({cand: "time"})
            return ds
    raise ValueError(f"No time coordinate found. dims={dict(ds.sizes)}, coords={list(ds.coords)}")


def open_payload(path: Path) -> xr.Dataset:
    """Open a CDS NetCDF payload, including multi-file ZIP responses."""
    tmpdir = None
    files: list[Path]
    if zipfile.is_zipfile(path):
        tmpdir = Path(tempfile.mkdtemp(prefix="era5_ts_"))
        with zipfile.ZipFile(path) as zf:
            members = [n for n in zf.namelist() if n.lower().endswith((".nc", ".nc4", ".netcdf"))]
            if not members:
                raise RuntimeError(f"No NetCDF files found inside {path}")
            files = [Path(zf.extract(n, tmpdir)) for n in members]
    else:
        files = [path]

    datasets = []
    for f in files:
        ds = xr.open_dataset(f)
        drop = [v for v in ("expver", "number") if v in ds]
        if drop:
            ds = ds.drop_vars(drop)
        ds = _normalise_time(ds)
        datasets.append(ds)

    # Different variable groups can be returned as separate NetCDFs.
    ds = xr.merge(datasets, compat="override", join="outer")
    ds = ds.sortby("time")

    # Load before deleting extracted temporary files.
    ds.load()
    for part in datasets:
        try:
            part.close()
        except Exception:
            pass
    if tmpdir is not None:
        shutil.rmtree(tmpdir, ignore_errors=True)
    return ds


def pick_var(ds: xr.Dataset, *names: str) -> xr.DataArray:
    for name in names:
        if name in ds.data_vars:
            return ds[name]
    lower = {k.lower(): k for k in ds.data_vars}
    for name in names:
        if name.lower() in lower:
            return ds[lower[name.lower()]]
    raise KeyError(f"None of {names} found; available variables: {list(ds.data_vars)}")


def pressure_dim(ds: xr.Dataset) -> str:
    for d in ds.dims:
        dl = d.lower()
        if "pressure" in dl or "isobaric" in dl or dl in {"level", "plev"}:
            return d
    for c in ds.coords:
        cl = c.lower()
        if "pressure" in cl or "isobaric" in cl or cl in {"level", "plev"}:
            return c
    raise KeyError(f"Could not identify pressure-level dimension: {list(ds.dims)}")


def series(da: xr.DataArray, name: str) -> pd.Series:
    """Convert a point DataArray to a clean DatetimeIndex Series."""
    # Remove scalar/length-one non-time coordinates left by the point request.
    da = da.squeeze(drop=True)
    s = da.to_series()
    if isinstance(s.index, pd.MultiIndex):
        if "time" in s.index.names:
            # Any residual singleton coordinates are discarded.
            s = s.reset_index().set_index("time")[0]
        else:
            raise ValueError(f"Unexpected index for {name}: {s.index.names}")
    s.index = pd.to_datetime(s.index)
    s = s[~s.index.duplicated(keep="first")].sort_index()
    s.name = name
    return s


def make_site_csv(land: xr.Dataset, pl: xr.Dataset, out: Path, jja_only: bool, include_vpd: bool) -> pd.DataFrame:
    t2m = pick_var(land, "t2m", "2m_temperature")
    sw1 = pick_var(land, "swvl1", "volumetric_soil_water_layer_1")
    sw2 = pick_var(land, "swvl2", "volumetric_soil_water_layer_2")
    sw3 = pick_var(land, "swvl3", "volumetric_soil_water_layer_3")

    # ERA5-Land layer thicknesses: 0-7, 7-28, 28-100 cm.
    w = np.array([7.0, 21.0, 72.0]) / 100.0
    root_sm = w[0] * sw1 + w[1] * sw2 + w[2] * sw3

    pdim = pressure_dim(pl)
    z = pick_var(pl, "z", "geopotential")
    t = pick_var(pl, "t", "temperature")
    z500 = z.sel({pdim: 500}, method="nearest") / 9.80665
    t850 = t.sel({pdim: 850}, method="nearest") - 273.15

    df = pd.DataFrame(index=series(t2m - 273.15, "T").index)
    df["T"] = series(t2m - 273.15, "T").reindex(df.index)
    df["SM"] = series(root_sm, "SM").reindex(df.index).interpolate("time")

    # Pressure-level ARCO/time-series data are 6-hourly. Preserve the old
    # pipeline's behaviour by linearly interpolating to the hourly land index.
    df["Z"] = series(z500, "Z").reindex(df.index).interpolate("time").ffill().bfill()
    df["H"] = series(t850, "H").reindex(df.index).interpolate("time").ffill().bfill()

    if include_vpd:
        d2m = pick_var(land, "d2m", "2m_dewpoint_temperature")
        tc = t2m - 273.15
        dc = d2m - 273.15
        es_t = 6.112 * np.exp(17.67 * tc / (tc + 243.5))
        es_d = 6.112 * np.exp(17.67 * dc / (dc + 243.5))
        df["VPD"] = series(es_t - es_d, "VPD").reindex(df.index)

    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["T", "SM", "Z", "H"])
    if jja_only:
        df = df[df.index.month.isin([6, 7, 8])]

    df.index.name = "time"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".part")
    df.to_csv(tmp)
    os.replace(tmp, out)
    return df


def report_grid(ds: xr.Dataset, label: str) -> None:
    vals = []
    for c in ("latitude", "longitude"):
        if c in ds.coords:
            arr = np.asarray(ds[c]).squeeze()
            if np.ndim(arr) == 0:
                vals.append(f"{c}={float(arr):.3f}")
    if vals:
        print(f"  {label} returned grid point: " + ", ".join(vals))


def process_site(client, key: str, args) -> None:
    s = SITES[key]
    print(f"\n=== {s['label']} ===")
    print(f"requested location: {s['lat']:.3f} N, {s['lon']:.3f} E")

    rawdir = Path(args.raw_dir)
    pl_target = rawdir / f"{key}_pl_{args.start}_{args.end}.payload"

    common = {
        "location": {"longitude": s["lon"], "latitude": s["lat"]},
        "date": [f"{args.start}/{args.end}"],
        "data_format": "netcdf",
    }
    # One request PER LAND VARIABLE (see the note above SOIL_VARS): grouping
    # even same-group variables together has failed with MultiAdaptorNoDataError.
    land_vars = list(TEMP_VARS) + list(SOIL_VARS)
    if args.vpd:
        land_vars += list(DEWPOINT_VARS)
    land_targets = []
    for v in land_vars:
        t = rawdir / f"{key}_{v}_{args.start}_{args.end}.payload"
        retrieve(client, LAND_DATASET, dict(common, variable=[v]), t, args.force)
        land_targets.append(t)

    # Restrict to the two levels used downstream. If the
    # dataset rejects "pressure_level" as a field name, the error from CDS
    # will name the correct key; the --test run below is meant to catch this
    # cheaply before the full 1979-2022 request is submitted.
    pl_req = dict(common, variable=PL_VARS, pressure_level=PL_LEVELS)
    retrieve(client, PL_DATASET, pl_req, pl_target, args.force)

    print("  opening downloaded point time series...")
    land_parts = [open_payload(t) for t in land_targets]
    land = xr.merge(land_parts, compat="override", join="outer").sortby("time")
    pl = open_payload(pl_target)
    report_grid(land, "ERA5-Land")
    report_grid(pl, "ERA5 pressure levels")

    out = Path(args.out) if args.out and args.site != "all" else Path(s["out"])
    df = make_site_csv(land, pl, out, not args.all_months, args.vpd)
    land.close(); pl.close()

    print(f"  wrote {out}: {len(df):,} rows, {df.index.min()} .. {df.index.max()}")
    print(df[["T", "SM", "Z", "H"]].describe().round(3))


def main() -> None:
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--site", choices=["all", "trappes", "voronezh"], default="all")
    ap.add_argument("--start", default="1979-01-01")
    ap.add_argument("--end", default="2022-12-31")
    ap.add_argument("--raw-dir", default="fast_raw", help="cache downloaded CDS payloads here")
    ap.add_argument("--out", default=None, help="custom output CSV; valid only for one site")
    ap.add_argument("--all-months", action="store_true", help="retain all months instead of JJA only")
    ap.add_argument("--vpd", action="store_true", help="also retrieve dewpoint and write VPD")
    ap.add_argument("--force", action="store_true", help="redownload cached payloads")
    ap.add_argument("--test", action="store_true",
                    help="one JJA season only (2003), to validate the request "
                         "schema and pressure_level field before the full pull")
    args = ap.parse_args()
    if args.test:
        args.start, args.end = "2003-06-01", "2003-08-31"

    if args.site == "all" and args.out:
        ap.error("--out can only be used with --site trappes or --site voronezh")

    try:
        import cdsapi
    except ImportError as e:
        raise SystemExit("Missing cdsapi. Install with: python -m pip install -U cdsapi") from e

    # Explicit timeout/retry settings make transient CDS issues less disruptive.
    client = cdsapi.Client(timeout=600, retry_max=8, sleep_max=60)
    keys = list(SITES) if args.site == "all" else [args.site]
    for key in keys:
        try:
            process_site(client, key, args)
        except Exception as e:
            msg = str(e)
            if "pressure_level" in msg.lower():
                print(f"\n!! request rejected on the pressure_level field: {msg}\n"
                      f"   the dataset may name this field differently -- check "
                      f"the error text above against the CDS web form for "
                      f"reanalysis-era5-pressure-levels-timeseries and adjust "
                      f"pl_req in this script.")
            raise

    print("\nDone.")


if __name__ == "__main__":
    main()
