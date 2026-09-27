# Mead, Nebraska flux towers — hourly June–August extract

Hourly (`FLUXMET_HR`) AmeriFlux FLUXNET v1.3_r1 records for US-Ne1, US-Ne2 and US-Ne3, June–August 2001–2024, reduced to the 15 columns used in the paper (timestamp, TA_F, SW_IN_POT, SW_IN_F and its QC flag, VPD_F, NETRAD, SWC_F_MDS_1–3 and the QC flag of layer 1, LE_F_MDS and its QC flag, H_F_MDS, GPP_NT_VUT_REF). Values are unchanged; missing values are `-9999`.

Rebuild from the full AmeriFlux download:

```bash
python data/mead_hr/extract_hourly.py <folder with the AMF_US-Ne?_FLUXNET_2001-2024_v1 folders>
```

Licence and citation as for `data/mead/` (AmeriFlux, CC BY 4.0). Used by `code/mead_regime.py` for the within-day sensitivity (Fig. 4c).
