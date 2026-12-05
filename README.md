# Uncertainty-Aware Spatial Modeling of Soil Hydraulic Conductivity Using Geostatistical Methods: Tabriz Metro Case Study

## Short Description
This repository rebuilds and verifies the 21-borehole hydraulic-conductivity table from the Tabriz Metro paper, then runs a compact geostatistical workflow for spatial estimation of soil hydraulic conductivity `K`.

The project includes:
- direct PDF verification of the Tabriz table
- empirical variogram analysis
- variogram model comparison
- ordinary kriging
- regression kriging using elevation
- uncertainty simulation
- probability exceedance mapping
- a local USGS subset run for workflow and scalability validation

The modeling variable is `log10(K)` unless otherwise stated. `K` is stored in `cm/s`.

## Study Case
- Case study: Tabriz Metro
- Number of boreholes: 21
- Core schema:
  - `borehole_id`
  - `easting`
  - `northing`
  - `elevation_m`
  - `k_cm_s`
- Modeling transform:
  - `log_k = log10(k_cm_s)`

The Tabriz PDF table was extracted from `data/raw/Unknown.pdf` and verified against `data/raw/tabriz_21_boreholes.csv` with exact row-by-row agreement.

## Repository Structure
- `data/raw/`
  - verified Tabriz source files
  - local USGS source files
- `data/processed/`
  - processed modeling tables
  - optional USGS subsets
- `src/geosim/`
  - core geostatistical code
  - variogram fitting
  - kriging
  - regression kriging
  - uncertainty modules
  - audit helpers
- `outputs/figures/`
  - variograms
  - diagnostic plots
- `outputs/maps/`
  - kriging and uncertainty maps for Tabriz
- `outputs/tables/`
  - comparison tables
  - LOOCV results
  - uncertainty summaries
- `outputs/reports/`
  - verification, audit, and decision reports
- `outputs/usgs/`
  - USGS subset outputs and scalability validation artifacts

## Main Methods
- Empirical variogram for `log10(K)`
- Variogram model comparison:
  - spherical
  - exponential
  - gaussian
- Ordinary kriging
- Regression kriging using `elevation_m` as an auxiliary variable
- Monte Carlo uncertainty simulation based on kriging mean and standard deviation
- Approximate spatially correlated Gaussian field simulation
- Probability exceedance mapping for a configurable `K` threshold

## Important Scientific Caution
- Regression kriging performed better on the Tabriz dataset, but elevation showed a weak statistical relationship with `log10(K)`.
- The main contribution is not that elevation is a strong predictor.
- The main contribution is uncertainty-aware spatial modeling and risk zoning.
- The spatially correlated simulation is approximate and should not be called SGS.
- USGS results are for workflow/scalability validation only and should not be interpreted as Tabriz geology.

## Key Results
### Tabriz LOOCV
- Ordinary kriging: `RMSE_log=0.4915`, `MAE_log=0.3115`, `R2_log=-0.4493`
- Regression kriging: `RMSE_log=0.2612`, `MAE_log=0.2269`, `R2_log=0.5906`

### Uncertainty
- Threshold: `k_cm_s = 0.000142`
- Monte Carlo cell-independent:
  - mean std = `0.0001470`
  - exceedance `>0.5 = 47.81%`
  - exceedance `>0.8 = 10.68%`
- Spatially correlated approximate field:
  - mean std = `0.0001498`
  - exceedance `>0.5 = 49.22%`
  - exceedance `>0.8 = 9.63%`

## How to Run
All commands below assume the local Python environment in this repository is available. On Windows, use `.venv\\Scripts\\python.exe` if preferred.

### 1. Main Tabriz workflow
```powershell
python run_pipeline.py
```

### 2. PDF verification and audit outputs
```powershell
python audit_pipeline.py
```

### 3. Monte Carlo uncertainty simulation
```powershell
python uncertainty_pipeline.py
```

### 4. Spatially correlated uncertainty simulation
```powershell
python spatial_uncertainty_pipeline.py
```

### 5. Real-data comparison summary
```powershell
python real_tabriz_comparison.py
```

### 6. Local USGS workflow and scalability validation
```powershell
python usgs_pipeline.py
```

Recommended order:
1. `run_pipeline.py`
2. `audit_pipeline.py`
3. `uncertainty_pipeline.py`
4. `spatial_uncertainty_pipeline.py`
5. `real_tabriz_comparison.py`
6. `usgs_pipeline.py`

## Outputs
### Core Tabriz outputs
- `outputs/tables/real_tabriz_model_comparison.csv`
- `outputs/reports/real_tabriz_comparison_report.md`
- `outputs/reports/experiment_decision_report.md`
- `outputs/tables/variogram_model_comparison.csv`
- `outputs/figures/variogram_log_k.png`
- `outputs/maps/ordinary_kriging_k_cm_s.png`
- `outputs/maps/ordinary_kriging_uncertainty.png`
- `outputs/maps/regression_kriging_k_cm_s.png`
- `outputs/maps/regression_kriging_uncertainty.png`
- `outputs/tables/loocv_predictions.csv`
- `outputs/tables/model_metrics.csv`
- `outputs/reports/data_quality_report.md`
- `outputs/reports/simulation_report.md`
- `outputs/reports/pdf_vs_csv_verification.md`
- `outputs/reports/pipeline_audit_report.md`

### Uncertainty outputs
- `outputs/tables/uncertainty_summary.csv`
- `outputs/tables/uncertainty_method_comparison.csv`
- `outputs/reports/uncertainty_simulation_report.md`
- `outputs/reports/spatial_uncertainty_simulation_report.md`
- `outputs/maps/tabriz_sim_p10_k_cm_s.png`
- `outputs/maps/tabriz_sim_p50_k_cm_s.png`
- `outputs/maps/tabriz_sim_p90_k_cm_s.png`
- `outputs/maps/tabriz_sim_std_k_cm_s.png`
- `outputs/maps/tabriz_probability_k_exceedance.png`
- `outputs/maps/tabriz_spatial_sim_p10_k_cm_s.png`
- `outputs/maps/tabriz_spatial_sim_p50_k_cm_s.png`
- `outputs/maps/tabriz_spatial_sim_p90_k_cm_s.png`
- `outputs/maps/tabriz_spatial_sim_mean_k_cm_s.png`
- `outputs/maps/tabriz_spatial_sim_std_k_cm_s.png`
- `outputs/maps/tabriz_spatial_probability_k_exceedance.png`

### USGS outputs
- `outputs/usgs/tables/usgs_model_metrics.csv`
- `outputs/usgs/tables/usgs_variogram_model_comparison.csv`
- `outputs/usgs/tables/usgs_uncertainty_grid.csv`
- `outputs/usgs/maps/usgs_ordinary_kriging_k.png`
- `outputs/usgs/maps/usgs_ordinary_kriging_uncertainty.png`
- `outputs/usgs/reports/usgs_simulation_report.md`

## USGS Validation
The local file `data/raw/Pleistocene_Sediments_1.txt` is used to build a subset for workflow validation. This subset is intended to test scalability and pipeline robustness only.

Do not interpret USGS outputs as geotechnical conclusions for the Tabriz Metro case study.


Done. Here's what got copied to outputs/base_article_reproduction/:

47 files organized exactly by what the base article used:

┌────────────────┬────────────────────────────────────────────────────────────────────┬─────────────────────┐
│    Category    │                               Files                                │ What it matches in  │
│                │                                                                    │     the article     │
├────────────────┼────────────────────────────────────────────────────────────────────┼─────────────────────┤
│                │ variogram_log_k.png, observed_vs_predicted_ok.png,                 │                     │
│ figures/ (7)   │ observed_vs_predicted_rk.png, residuals_ok.png, residuals_rk.png,  │ Figs 1-4            │
│                │ elevation_vs_log_k.png, paper_style_variogram_log_k.png            │                     │
├────────────────┼────────────────────────────────────────────────────────────────────┼─────────────────────┤
│ maps/ (11)     │ OK + RK prediction/uncertainty maps, paper-style maps, Tabriz      │ Kriging + Cokriging │
│                │ exceedance                                                         │  results            │
├────────────────┼────────────────────────────────────────────────────────────────────┼─────────────────────┤
│                │ model_metrics.csv, variogram_model_comparison.csv,                 │ Cross-validation +  │
│ tables/ (5)    │ tabriz_21_boreholes_from_pdf.csv, loocv_predictions.csv,           │ borehole data       │
│                │ paper_style_metrics.csv                                            │                     │
├────────────────┼────────────────────────────────────────────────────────────────────┼─────────────────────┤
│ reports/ (5)   │ data quality, pipeline audit, PDF verification, Tabriz comparison, │ Supporting evidence │
│                │  paper-style report                                                │                     │
├────────────────┼────────────────────────────────────────────────────────────────────┼─────────────────────┤
│ base_article/  │ OCR text + 4 figure crops + 10 full page scans                     │ Original source     │
│ (12)           │                                                                    │ material            │
└────────────────┴────────────────────────────────────────────────────────────────────┴─────────────────────┘

Plus a README.md explaining the mapping from each base article figure to your reproduction files.


## Synthetic Data Policy
Synthetic data was considered but not used as the primary basis because the verified Tabriz dataset already produced technically defensible outputs.

Any future synthetic data must be:
- labeled clearly as synthetic, augmented, or scenario-based
- kept separate from the verified PDF-derived dataset
- used only for sensitivity or scenario analysis

## Limitations
- Only 21 real boreholes are available for Tabriz
- Spatial modeling is 2D / 2.5D, not full 3D stratigraphy
- No PLAXIS or FEM model is included in this version
- No true SGS implementation is included
- Elevation is a weak covariate
- Results should be interpreted as spatial decision support, not deterministic ground truth

## Recommended Next Steps
1. Merge the runners into a single orchestrated command if you want one-click execution.
2. Add configuration files for thresholds, grid size, and simulation counts.
3. Add spatially conditioned simulation only if scientifically justified.
4. Add stronger covariates if real geotechnical data become available:
   - soil class
   - depth
   - SPT
   - fines content
   - groundwater level
5. Prepare thesis figures and method/report sections directly from the generated outputs.

## Files Not Included in This Repository
Some source files are excluded on purpose. Obtain or place them locally to reproduce every step:
- `data/raw/Unknown.pdf` — the published Tabriz Metro article. Not redistributed here. Needed only for PDF verification (`audit_pipeline.py`).
- `data/raw/Pleistocene_Sediments_1.txt` — the full USGS source file (~450 MB, above GitHub's file size limit). Needed only to rebuild `data/processed/usgs_pleistocene_subset.csv`.
- `outputs/` — generated by the scripts; regenerate with the commands above.

## Known Issues
- `audit_pipeline.py` expects a root-level `tabriz_21_boreholes.csv` (a surrogate source copy that is not in the repo). It fails with `FileNotFoundError` until that file is restored.
- `proposed_method_pipeline.py` fails in the robustness step. `outer_fold_predict` in `src/geosim/proposed_method.py` supports the ML model keys only, not the stacked `ensemble` selected as the final method.
- `run_pipeline.py` now uses `data/raw/tabriz_21_boreholes.csv` when the root copy is absent.

## Documentation Notes
- `Regression kriging` is used here as a practical substitute for true cokriging.
- The spatially correlated uncertainty module is approximate by design and is documented as such.
- The project emphasizes reproducible, auditable geostatistical workflow over exaggerated performance claims.
