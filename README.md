# NBCCS analysis code

Computational methods for *Nature-based carbon capture and storage for cost-effective, large-scale CO₂ reduction*. The scripts cover national biomass resource and engineering cost simulations, county land and pit-depth calculations, spatial allocation, and the electricity substitution and cumulative mitigation scenarios.

## Environment

```bash
python -m pip install -r requirements.txt
```

The study data and associated metadata accompany the journal submission. Place the figure-table inputs in `Data/` and unpack the prepared spatial model data at the repository root before running the corresponding routines. The manuscript and submission data are distributed through the journal submission.

| Analysis | Entry point |
| --- | --- |
| National resource and engineering cost, by pathway | `Original_models/` |
| Main figure statistics and county land calculations | `python Code/figure_tables.py` |
| Electricity substitution and cumulative mitigation | `python Code/note7.py` |
| Spatial allocation and verification | `python Code/solve_spatial_low_case.py`, then `python Code/verify_spatial_results.py` |
| Spatial figures | `python Code/make_canopy_figures.py` |
| Retention sensitivity | `python Sensitivity/Code/calculate_source_anchored_sensitivity.py` |

The economics benchmarks use pathway-specific retained or captured CO₂ denominators. The spatial results use operational net CO₂e under a common 20-year financial basis. The two Note 7 scenarios use separate allocations of the resource.
