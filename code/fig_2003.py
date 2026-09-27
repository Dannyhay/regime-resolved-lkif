#!/usr/bin/env python3
"""
fig_2003.py -- Figure 6: the 2003 heatwave in the model (TSMP France box) and in reanalysis (ERA5).

Reads only CSVs already in out/ (written by code/tsmp_regime.py and code/era5_regime.py):
    tsmp_if_2003.csv, tsmp_window12_by_year.csv, tsmp_window12_summary.csv
    era5_hourly_by_hour.csv, era5_composition.csv, era5_window_lengths.csv,
    era5_event_aug.csv, era5_event_summary.csv
Panels (double column, 2 x 3):
    (a) TSMP archived hourly IF_SM->T (daily box median, clipped 0.15): 2003 vs median and 5-95% band of the other 32 years
    (b) TSMP linear 12-day-window T (3-14 Aug, cells pooled): other 32 years, 2003, fixed-law occupancy prediction,
        all-years pooled year-block 95% CI (shaded span)
    (c) ERA5 hourly b_h by hour of day, 95% year-block CI, filled where |t| > 2
    (d) ERA5 composition: b per target-state bin, all hours pooled vs 13-16 UTC only (bins with n < 200 omitted);
        the 13-16 UTC share of each bin is in the tick labels
    (e) ERA5 median |t| on b vs window length, HC1 / HC3 / classical SEs (pooled: year-cluster SE)
    (f) ERA5 early-August window (4-13 Aug) across 44 years: free T_w and fixed-law T_fixed,w (symlog), 2003 with its
        wild-bootstrap 95% interval
Clean-figure rules: no text, legends or annotations inside any data area; legends above the axes.

Run from the repository root:  python3 code/fig_2003.py      Output: figures/fig6_2003.{pdf,png}
"""
from __future__ import annotations
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import figstyle as fs

OUT = os.path.join(ROOT, 'out')


def rd(name):
    return pd.read_csv(os.path.join(OUT, name))


# ----------------------------------------------------------------------------- data
ifd = rd('tsmp_if_2003.csv'); ifd['date'] = pd.to_datetime(ifd['date'])
w12 = rd('tsmp_window12_by_year.csv'); w12s = rd('tsmp_window12_summary.csv').iloc[0]
hh = rd('era5_hourly_by_hour.csv')
comp = rd('era5_composition.csv')
wl = rd('era5_window_lengths.csv')
ev = rd('era5_event_aug.csv'); evs = rd('era5_event_summary.csv').iloc[0]

fs.setup()
COL = fs.COL
EV_DAYS = (pd.Timestamp('2003-08-03'), pd.Timestamp('2003-08-14'))


def plabel(ax, s):
    fs.panel_label(ax, s, x=-0.30, y=1.03)


fig = plt.figure(figsize=(fs.W2, 6.1))
gs = fig.add_gridspec(2, 3, left=0.09, right=0.97, top=0.86, bottom=0.1, hspace=0.85, wspace=0.6)
ax = [fig.add_subplot(gs[i, j]) for i in range(2) for j in range(3)]

# (a) archived IF
a = ax[0]
a.axvspan(*EV_DAYS, color=COL['event'], alpha=0.10, lw=0)
a.fill_between(ifd.date, ifd.IF_p5, ifd.IF_p95, color=COL['null'], alpha=0.6, lw=0)
a.plot(ifd.date, ifd.IF_clim_med, color=COL['clim'], lw=1.1)
a.plot(ifd.date, ifd.IF_2003, color=COL['event'], lw=1.1)
a.set_ylim(0, None)
a.set_ylabel('TSMP IF$_{SM→T}$ (nats h$^{-1}$)')
a.xaxis.set_major_locator(matplotlib.dates.DayLocator(bymonthday=[1]))
a.xaxis.set_major_formatter(matplotlib.dates.DateFormatter('%-d %b'))
a.set_xlim(ifd.date.min(), ifd.date.max())
a.legend([Line2D([], [], color=COL['event'], lw=1.1), (Patch(color=COL['null'], alpha=0.6, lw=0), Line2D([], [], color=COL['clim'], lw=1.1)),
          Patch(color=COL['event'], alpha=0.10, lw=0)], ['2003', 'other 32 yr: median, 5–95%', '3–14 Aug'],
         loc='lower left', bbox_to_anchor=(0.0, 1.02, 1.0, 0.2), mode='expand', ncol=1, borderaxespad=0.0, handlelength=1.6, fontsize=5.8)
plabel(a, 'a')

# (b) linear 12-day window T across years
b = ax[1]
oth = w12[w12.year != 2003]
y03 = w12[w12.year == 2003].iloc[0]
b.axvspan(w12s.T_pooled_lo, w12s.T_pooled_hi, color=COL['ctl'], alpha=0.18, lw=0, zorder=3, label='pooled, 95% CI')
b.axvline(w12s.T_pooled, color=COL['ctl'], lw=0.9, zorder=3)
b.hist(oth['T'], bins=np.linspace(min(w12['T'].min(), w12s.T_pooled_lo) * 1.05, w12['T'].max() * 1.05, 13),
       color=COL['null'], edgecolor='white', label='other 32 yr')
b.axvline(y03['T'], color=COL['event'], lw=1.5, zorder=4, label='2003')
b.axvline(y03.occupancy_pred, color=COL['event'], lw=1.2, ls='--', zorder=4, label='fixed response × $c_{2003}$')
b.set_xlabel('TSMP linear $T$, 3–14 Aug (d$^{-1}$)'); b.set_ylabel('years')
h_, l_ = b.get_legend_handles_labels()
order = [1, 2, 3, 0]
h_[0] = (Patch(color=COL['ctl'], alpha=0.18, lw=0), Line2D([], [], color=COL['ctl'], lw=0.9))
b.legend([h_[i] for i in order], [l_[i] for i in order], loc='lower left', bbox_to_anchor=(0.0, 1.02, 1.0, 0.2), mode='expand',
         ncol=1, borderaxespad=0.0, handlelength=1.4, fontsize=5.8)
plabel(b, 'b')

# (c) ERA5 hourly b_h by hour
c = ax[2]
c.axvspan(12.5, 16.5, color=fs.C[3], alpha=0.15, lw=0, label='13–16 UTC')
c.axhline(0, color=fs.GREY, lw=0.5)
sig = hh.sig != 'ns'
for m_, face, lab in ((sig, COL['ctl'], '|t| > 2'), (~sig, 'white', '|t| ≤ 2')):
    d_ = hh[m_]
    c.errorbar(d_.hour, d_.b, yerr=[d_.b - d_.b_lo, d_.b_hi - d_.b], fmt='o', ms=3.2, mfc=face, mec=COL['ctl'],
               ecolor=COL['ctl'], elinewidth=0.8, capsize=1.2, label=lab)
c.set_xticks([0, 6, 12, 18, 23]); c.set_xlim(-0.8, 23.8)
c.set_xlabel('hour of day (UTC)'); c.set_ylabel('ERA5-Land $b_h$\n(K h$^{-1}$ per m$^3$ m$^{-3}$)')
h_, l_ = c.get_legend_handles_labels()
c.legend([h_[1], h_[2], h_[0]], [l_[1], l_[2], l_[0]], loc='lower left', bbox_to_anchor=(0.0, 1.02, 1.0, 0.2), mode='expand',
         ncol=1, borderaxespad=0.0, handlelength=1.4, fontsize=5.8)
plabel(c, 'c')

# (d) ERA5 composition artefact
d = ax[3]
BINS = ['<=-1', '(-1,0]', '(0,1]', '(1,2]', '>2']
PRETTY = {'<=-1': '≤−1', '(-1,0]': '(−1,0]', '(0,1]': '(0,1]', '(1,2]': '(1,2]', '>2': '>2'}
pool = comp[comp.model == 'pooled_all_hours'].set_index('zbin').loc[BINS]
aft = comp[comp.model == 'afternoon_13_16_UTC'].set_index('zbin').loc[BINS]
xs = np.arange(len(BINS))
d.axhline(0, color=fs.GREY, lw=0.5)
for tab, off, col, mk, lab in ((pool, -0.12, fs.GREY, 'o', 'all hours pooled'), (aft, 0.12, fs.C[1], 's', '13–16 UTC only')):
    keep = (tab.n >= 200).to_numpy()
    d.errorbar(xs[keep] + off, tab.b[keep], yerr=[(tab.b - tab.b_lo)[keep], (tab.b_hi - tab.b)[keep]], fmt=mk, color=col, ms=3.2,
               capsize=1.5, elinewidth=0.8, label=lab)
d.set_xticks(xs); d.set_xticklabels([f'{PRETTY[k]}\n{pool.afternoon_share[k] * 100:.0f}%' for k in BINS], fontsize=6)
d.set_xlim(-0.5, len(BINS) - 0.5)
d.set_xlabel('$z_T$ bin and share of 13–16 UTC hours'); d.set_ylabel('ERA5-Land $b$\n(K h$^{-1}$ per m$^3$ m$^{-3}$)')
fs.legend_above(d, ncol=1, fontsize=5.8)
plabel(d, 'd')

# (e) ERA5 median |t| vs window length
e = ax[4]
ORDER = ['10', '20', '30', '46', 'summer', 'pooled']
wl['length'] = wl['length'].astype(str)
wl = wl.set_index('length').loc[ORDER]
xs = np.arange(len(ORDER))
e.axhline(2, color=fs.GREY, lw=0.8, ls='--', label='|t| = 2')
for colname, mk, col, lab, off in (('median_abs_t', 'o', fs.C[0], 'HC1', -0.12),
                                   ('median_abs_t_hc3', 's', fs.C[1], 'HC3', 0.0),
                                   ('median_abs_t_classical', '^', fs.GREY, 'classical', 0.12)):
    v = wl[colname].to_numpy(dtype=float)
    ok = np.isfinite(v)
    e.plot(xs[ok] + off, v[ok], mk, color=col, ms=3.8, label=lab)
e.set_yscale('log'); e.set_ylim(0.4, 8)
e.set_yticks([0.5, 1, 2, 5]); e.set_yticklabels(['0.5', '1', '2', '5']); e.minorticks_off()
e.set_xticks(xs); e.set_xticklabels(['10', '20', '30', '46', '91', 'pooled'], fontsize=6)
e.set_xlim(-0.5, len(ORDER) - 0.5)
e.set_xlabel('window length (d)'); e.set_ylabel('ERA5-Land median |t| on b')
h_, l_ = e.get_legend_handles_labels()
e.legend([h_[1], h_[2], h_[3], h_[0]], [l_[1], l_[2], l_[3], l_[0]], loc='lower left', bbox_to_anchor=(0.0, 1.02, 1.0, 0.2), mode='expand',
         ncol=2, borderaxespad=0.0, handlelength=1.4, columnspacing=0.6, fontsize=5.8)
plabel(e, 'e')

# (f) ERA5 early-August window across years
f = ax[5]
f.axhline(0, color=fs.GREY, lw=0.5)
o = ev[ev.year != 2003]; e3 = ev[ev.year == 2003].iloc[0]
f.plot(o.year, o.T_free, 'o', ms=3, color=fs.C[0], label='free $T_w$')
f.plot(o.year, o.T_fixed, 's', ms=2.8, color=fs.GREY, label='fixed response × $c_w$')
f.errorbar([2003], [e3.T_free], yerr=[[e3.T_free - evs.T_2003_ci_wild_lo], [evs.T_2003_ci_wild_hi - e3.T_free]], fmt='o', ms=4.2,
           color=COL['event'], capsize=2, elinewidth=1.0, label='2003 free, 95% CI')
f.plot([2003], [e3.T_fixed], 's', ms=4, color=COL['event'], mfc='white', label='2003 fixed')
f.set_yscale('symlog', linthresh=0.01, linscale=0.6)
f.set_yticks([-1, -0.1, -0.01, 0, 0.01, 0.1, 1]); f.set_yticklabels(['−1', '−0.1', '−0.01', '0', '0.01', '0.1', '1'])
f.minorticks_off()
f.set_xlim(1977, 2024); f.set_xticks([1980, 1990, 2000, 2010, 2020])
f.set_xlabel('year'); f.set_ylabel('ERA5-Land $T$, 4–13 Aug (d$^{-1}$)')
f.legend(loc='lower left', bbox_to_anchor=(0.0, 1.02, 1.0, 0.2),
    mode='expand', ncol=1, borderaxespad=0.0, handlelength=1.4, fontsize=5.8)
plabel(f, 'f')

fs.save(fig, 'fig6_2003')
print(f"(a) IF ratio {w12s.if_ratio:.2f}; (b) T_2003 {y03['T']:.4f}, occupancy {y03.occupancy_pred:.4f}, pooled CI [{w12s.T_pooled_lo:.4f}, {w12s.T_pooled_hi:.4f}]; "
      f"(f) T_free_2003 {e3.T_free:.3f} [{evs.T_2003_ci_wild_lo:.3f}, {evs.T_2003_ci_wild_hi:.3f}], T_fixed_2003 {e3.T_fixed:.4f}")
