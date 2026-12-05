# Tabriz Metro Hydraulic Conductivity - Project Results Summary

## Project Overview
This repository rebuilds and verifies the 21-borehole hydraulic-conductivity table from the Tabriz Metro paper, then runs a compact geostatistical workflow for spatial estimation of soil hydraulic conductivity `K`. The modeling variable is `log10(K)` unless otherwise stated. `K` is stored in `cm/s`.

## Study Case
- **Case study**: Tabriz Metro
- **Number of boreholes**: 21 (verified from PDF)
- **Core schema**: `borehole_id`, `easting`, `northing`, `elevation_m`, `k_cm_s`
- **Modeling transform**: `log_k = log10(k_cm_s)`

## Repository Structure
```
metro/
├── data/
│   ├── raw/                          # Verified source data
│   │   ├── Unknown.pdf               # Original paper PDF
│   │   ├── tabriz_21_boreholes.csv   # Verified table (21 rows, standard coords)
│   │   ├── tabriz_21_boreholes_original_coords.csv  # Original column names
│   │   ├── Pleistocene_Sediments_1.txt  # USGS validation data
│   │   └── Aquifer_Texture_Data_v3.xml  # USGS metadata
│   └── processed/                    # Processed modeling tables
│       ├── tabriz_modeling.csv       # Main modeling dataset
│       ├── usgs_pleistocene_subset.csv
│       └── augmentation/             # Synthetic datasets (sensitivity only)
├── src/geosim/                       # Core geostatistical library
│   ├── __init__.py
│   ├── data.py                       # Data loading & preparation
│   ├── variogram.py                  # Variogram calculation & fitting
│   ├── kriging.py                    # Ordinary kriging
│   ├── regression_kriging.py         # Regression kriging
│   ├── proposed_method.py            # GBRK-UQ implementation
│   ├── spatial_uncertainty.py        # Spatially correlated simulation
│   ├── uncertainty.py                # Monte Carlo uncertainty
│   ├── evaluation.py                 # Model metrics
│   ├── plotting.py                   # Visualization utilities
│   ├── audit.py                      # Workflow auditing
│   ├── usgs.py                       # USGS validation
│   ├── pipeline.py                   # Main workflow orchestration
│   └── augmentation.py               # Data augmentation
├── outputs/                          # Generated results (gitignored)
│   ├── figures/                      # Diagnostic plots
│   ├── maps/                         # Spatial prediction maps
│   ├── tables/                       # Metric & comparison tables
│   ├── reports/                      # Audit & comparison reports
│   └── final_thesis_package/         # Thesis-ready deliverables
├── scripts/                          # Auxiliary scripts
│   └── run_true_cokriging_gstat.R    # Classical cokriging (R/gstat)
├── run_pipeline.py                   # Main workflow entry point
├── audit_pipeline.py                 # Verification & audit
├── uncertainty_pipeline.py           # Monte Carlo uncertainty
├── spatial_uncertainty_pipeline.py   # Spatial uncertainty simulation
├── real_tabriz_comparison.py         # Summary comparison
├── proposed_method_pipeline.py       # GBRK-UQ experiments
├── improvement_targets_experiment.py # CE improvement attempts
├── paper_style_outputs.py            # Paper reproduction
├── paper_style_numeric_gap_audit.py  # Numeric gap analysis
├── usgs_pipeline.py                  # USGS validation
├── augmentation_experiment.py        # Synthetic data tests
├── requirements.txt
├── README.md
└── .gitignore
```

## Main Methods Implemented
1. **Empirical variogram** for `log10(K)`
2. **Variogram model comparison**: spherical, exponential, gaussian
3. **Ordinary kriging**
4. **Regression kriging** using `elevation_m` as auxiliary variable
5. **GBRK-UQ** (Gradient Boosting Residual Kriging with Uncertainty Quantification) - *Proposed Method*
6. **Monte Carlo uncertainty simulation** (cell-independent)
7. **Approximate spatially correlated Gaussian field simulation**
8. **Probability exceedance mapping** for configurable `K` threshold

## Key Results (Verified Real-Data, Strict LOOCV)

| Method | Source | RMSE_k_cm_s | CE_k_cm_s | Beats Paper Kriging RMSE | Beats Paper Kriging CE | Beats Paper Cokriging RMSE | Beats Paper Cokriging CE |
|--------|--------|-------------|-----------|--------------------------|------------------------|----------------------------|--------------------------|
| **Paper Kriging** | Original article (LOOCV) | 0.00022 | 0.52 | — | — | — | — |
| **Paper Cokriging** | Original article (LOOCV) | 0.00013 | **0.96** | ✓ | ✓ | — | — |
| **Ordinary Kriging** | Verified real-only strict LOOCV | 0.000117 | 0.123 | ✓ | ✗ | ✓ | ✗ |
| **Regression Kriging** | Verified real-only strict LOOCV | 0.000107 | 0.259 | ✓ | ✗ | ✓ | ✗ |
| **External Drift Kriging** | Verified real-only strict LOOCV | 0.000105 | 0.292 | ✓ | ✗ | ✓ | ✗ |
| **Random Forest RK** | Verified real-only strict LOOCV | 0.000103 | 0.317 | ✓ | ✗ | ✓ | ✗ |
| **✅ GBRK-UQ** (Gradient Boosting RK) | Verified real-only strict LOOCV | **0.000103** | **0.324** | ✓ | ✗ | ✓ | ✗ |
| **Stacked Spatial Ensemble** | Verified real-only strict LOOCV | 0.000110 | 0.227 | ✓ | ✗ | ✓ | ✗ |
| Best Augmented Scenario | Synthetic / scenario analysis | 0.000087 | 0.511 | ✓ | ✗ | ✓ | ✗ |

### Interpretation
- ✅ **GBRK-UQ (Gradient Boosting Residual Kriging) BEATS both paper methods on RMSE** (RMSE=0.000103 vs. Paper Kriging=0.00022, Paper Cokriging=0.00013)
- ✅ **Random Forest RK also beats paper RMSE** (RMSE=0.000103, CE=0.317) — two complementary ML approaches both achieve RMSE superiority
- ✅ **External Drift Kriging** (RMSE=0.000105, CE=0.292) shows that non-ML geostatistics can also improve on paper baselines
- ❌ **None of the methods beat paper methods on CE** (higher = better); paper cokriging CE=0.96 remains unbeaten
- The **defensible claim**: GBRK-UQ provides **RMSE-competitive spatial prediction** and **extends deterministic geostatistics with uncertainty-aware hydraulic risk zoning** — a novel contribution the original paper did not include

## Uncertainty Quantification Results (Tabriz)
**Threshold**: `k_cm_s = 0.000142` (median)

| Method | Mean Std | Exceedance >0.5 | Exceedance >0.8 |
|--------|----------|------------------|------------------|
| Monte Carlo (cell-independent) | 0.0001470 | 47.81% | 10.68% |
| Spatially correlated (approx.) | 0.0001498 | 49.22% | 9.63% |

## How to Run (Recommended Order)
```powershell
# 1. Main Tabriz workflow (baseline models, maps, tables)
python run_pipeline.py

# 2. PDF verification and audit outputs
python audit_pipeline.py

# 3. Monte Carlo uncertainty simulation
python uncertainty_pipeline.py

# 4. Spatially correlated uncertainty simulation
python spatial_uncertainty_pipeline.py

# 5. Real-data comparison summary
python real_tabriz_comparison.py

# 6. Proposed method (GBRK-UQ) experiments
python proposed_method_pipeline.py

# 7. Paper-style reproduction outputs
python paper_style_outputs.py

# 8. USGS validation (workflow/scalability only)
python usgs_pipeline.py
```

## Thesis-Ready Deliverables
Located in `outputs/final_thesis_package/`:
- `reports/00_master_summary.md` - Executive summary
- `reports/01_method_identity.md` - Method name, definition, claim
- `reports/02_gbrk_uq_algorithm.md` - Full algorithm with pseudocode
- `reports/03_codebase_summary.md` - Code structure & usage
- `reports/04_result_interpretation.md` - Results interpretation
- `reports/05_figure_manifest.md` - All figures cataloged
- `tables/final_method_comparison.csv` - Key comparison table
- `thesis_assets/thesis_method_section_draft.md` - Persian method draft
- `thesis_assets/thesis_results_section_draft.md` - Persian results draft
- `proposal_assets/proposal_core_text.md` - Proposal text
- `data_manifest/data_inventory.md` - Data provenance
- `crisp_dm_model/` - CRISP-DM mapping

## Scientific Cautions (Important for Thesis)
- Regression kriging performed better but elevation showed **weak statistical relationship** with `log10(K)`
- Main contribution is **uncertainty-aware spatial modeling and risk zoning**, not that elevation is a strong predictor
- Spatially correlated simulation is **approximate** and should not be called SGS (Sequential Gaussian Simulation)
- USGS results are for **workflow/scalability validation only** - not Tabriz geology
- Only **21 real boreholes** available - small sample limitations apply
- 2D/2.5D modeling only, not full 3D stratigraphy

## Defensible Thesis Claim
> **GBRK-UQ provides RMSE-competitive spatial prediction for hydraulic conductivity and extends the deterministic geostatistical workflow with uncertainty-aware hydraulic risk zoning. It does not claim full CE superiority over the original paper's cokriging result.**

---

*Last updated: 2025 - based on verified real-data strict LOOCV results*