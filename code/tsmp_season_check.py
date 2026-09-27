#!/usr/bin/env python3
"""TSMP France box: is the change of the climatological 30-day coefficient through the season resolved?  (Sect. 5.3)

Run from the repository root:  python code/tsmp_season_check.py      Output: out/tsmp_season_change.csv
"""
import numpy as np, pandas as pd
from _partial import load_until

g = load_until('tsmp_regime.py', "log('2003 event numbers')")
b, bs, date = g['clim']['b'], g['clim_bs']['b'], [str(x.date())[5:] for x in g['roll'].date]
ix = {d: date.index(d) for d in ('06-16', '07-04', '08-15')}
R = pd.DataFrame([dict(from_=p, to=q, change=b[ix[q]] - b[ix[p]], lo=np.percentile(bs[:, ix[q]] - bs[:, ix[p]], 2.5), hi=np.percentile(bs[:, ix[q]] - bs[:, ix[p]], 97.5))
                  for p, q in (('06-16', '08-15'), ('06-16', '07-04'), ('07-04', '08-15'))])
R.to_csv(f"{g['OUT']}/tsmp_season_change.csv", index=False); print(R.round(3).to_string(index=False))
