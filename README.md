# NBCCS analysis code

Computational methods for *Nature-based carbon capture and storage for cost-effective, large-scale CO₂ reduction*. The scripts cover national biomass resource and engineering cost simulations, county land and pit-depth calculations, spatial allocation, and the electricity substitution and cumulative mitigation scenarios.

## Environment

```bash
python -m pip install -r requirements.txt
```

The study inputs accompany the journal submission in `NBCCS_Model_Data_20261128.zip`. Extract it at the repository root. The archive supplies `Data/`, `Inputs/`, `Results/` and `Sensitivity/Inputs/`. Use a working copy for the full spatial solver because it overwrites result files.

```bash
python Code/figure_tables.py
python Code/note7.py
python Code/postprocess_summary.py
```

The checks reconcile Figure 2 regional shares with the English province-level tables, preserve the submitted artwork's printed labels, and report their differences from calculated shares in percentage points. They also confirm each stage subtotal in manuscript Table 1 by pathway and verify the geographic allocation and cumulative mitigation accounting.

| Analysis | Entry point |
| --- | --- |
| National resource and engineering cost, by pathway | `Original_models/` |
| Main figure statistics and county land calculations | `python Code/figure_tables.py` |
| English workbook for Figure 2 | `python Code/export_figure2_grid.py Figure_2_Source_Data.xlsx` |
| Electricity substitution and cumulative mitigation | `python Code/note7.py` |
| Spatial allocation and verification | `python Code/solve_spatial_low_case.py`, then `python Code/verify_spatial_results.py` |
| Spatial figures | `python Code/make_canopy_figures.py` |
| Retention sensitivity | `python Sensitivity/Code/calculate_source_anchored_sensitivity.py` |

The economics benchmarks use pathway-specific retained or captured CO₂ denominators. The spatial results use operational net CO₂e under a common 20-year financial basis. The two Note 7 scenarios use separate allocations of the resource.
