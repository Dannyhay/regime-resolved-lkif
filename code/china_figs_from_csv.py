"""Redraw fig_china and figA2_amazon from the tables in out/ (no re-estimation)."""
import os, sys, pandas as pd
H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H)
src=open(f'{H}/china_regime.py').read(); src=src[:src.index('def write_summary')].replace('__file__',repr(f'{H}/china_regime.py'))
g={'__name__':'figs'}; exec(compile(src,'china','exec'),g)
def res(p): return {k:pd.read_csv(f"{g['OUT']}/{p}_{k}.csv") for k in ['pooled','regimes','within_between','occupancy','joint_quartiles']}
g['figure_china'](res('china'),pd.read_csv(f"{g['OUT']}/china_mtvlk_timeseries.csv"))
g['figure_amazon'](res('amazon'),pd.read_csv(f"{g['OUT']}/amazon_mtvlk_timeseries.csv"))
