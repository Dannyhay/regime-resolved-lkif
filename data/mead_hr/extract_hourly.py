#!/usr/bin/env python3
"""Extract the hourly June-August Mead records used for Fig. 3c from the AmeriFlux FLUXNET (v1.3_r1) HR files.

    python3 data/mead_hr/extract_hourly.py <folder containing AMF_US-Ne?_FLUXNET_2001-2024_v1 folders>

Writes data/mead_hr/US-Ne{1,2,3}_HR_JJA.csv.gz (missing values kept as -9999, as in the source files).
"""
import os, sys
import pandas as pd

COLS = ['TIMESTAMP_START', 'TA_F', 'SW_IN_POT', 'SW_IN_F', 'SW_IN_F_QC', 'VPD_F', 'NETRAD',
        'SWC_F_MDS_1', 'SWC_F_MDS_2', 'SWC_F_MDS_3', 'SWC_F_MDS_1_QC', 'LE_F_MDS', 'LE_F_MDS_QC',
        'H_F_MDS', 'GPP_NT_VUT_REF']
SRC = sys.argv[1] if len(sys.argv) > 1 else '.'
DST = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(os.path.abspath(__file__))

for site in ['US-Ne1', 'US-Ne2', 'US-Ne3']:
    fn = os.path.join(SRC, f'AMF_{site}_FLUXNET_2001-2024_v1',
                      f'AMF_{site}_FLUXNET_FLUXMET_HR_2001-2024_v1.3_r1.csv')
    d = pd.read_csv(fn, usecols=COLS)[COLS]
    month = (d.TIMESTAMP_START // 1000000) % 100
    d = d[month.isin([6, 7, 8])]
    out = os.path.join(DST, f'{site}_HR_JJA.csv.gz')
    d.to_csv(out, index=False, compression='gzip')
    print(site, len(d), '->', out)
