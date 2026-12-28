# External data

`scripts/semi_synthetic.py` (semi-synthetic column, Sec. "A semi-synthetic column" of the paper) needs the breakthrough
curves of the homogeneous 12.5 m sand column of Huang et al. (1995), as distributed by Ghanbarian et al. (2025) on
HydroShare (CC BY 4.0; reference `Ghanbarian2025` of the paper). Download the workbook and save it here as

    data/HydroShare_Ghanbarian2025_BTC.xlsx

The script reads the sheet `Huang et al. (1995) Homogeneous`. The file is not redistributed in this repository
(it is listed in `.gitignore`). Without it, `run_all.py --full` skips this one job; `--compare` then checks the E7
numbers against the stored output `results_reference/full/semi_synthetic.json`.
