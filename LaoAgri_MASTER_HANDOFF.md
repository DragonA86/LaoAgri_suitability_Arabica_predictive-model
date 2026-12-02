# LaoAgri-Suitability (LAOS) — Master Project Handoff

**Handoff date:** 2026-12-02  
**Baseline:** Dataset V2 / Model V3  
**Status:** Research prototype; independent agricultural validation pending  
**Repository:** [LaoAgri_suitability_Arabica_predictive-model](https://github.com/DragonA86/LaoAgri_suitability_Arabica_predictive-model)

## 1. Executive summary

LaoAgri ແມ່ນໂຄງການ GIS + Machine Learning ເພື່ອປະເມີນ Environmental Land Suitability ສຳລັບກາເຟ Arabica ໃນ ສປປ ລາວ. ລະບົບລວມຂໍ້ມູນ climate, terrain ແລະ soil ເຂົ້າກັບ suitability index, spatial ML benchmarking ແລະ Streamlit dashboard.

**ຂໍ້ຈຳກັດຫຼັກ:** V3 learns a rule-derived pseudo-target, not independently observed agricultural outcomes. Its evaluation measures rule emulation, not real-world crop suitability, yield, quality or profitability.

## 2. Scope and objectives

- ສ້າງ national geospatial dataset ສຳລັບ Lao PDR.
- ສ້າງ interpretable Arabica environmental screening index.
- ປຽບທຽບ regression models ດ້ວຍ spatial validation.
- ສ້າງ interactive map, site simulator and downloadable outputs.
- ເກັບ expert knowledge ແລະ farm evidence ເພື່ອກວດສອບ assumptions ແລະ external validity.

Out of current scope: field-validated plot recommendations, real-time monitoring, yield/profit prediction, Robusta suitability and operational land allocation.

## 3. Project evolution

| Version | Main contribution | Status |
|---|---|---|
| V1 | Initial GIS screening and environmental dataset | Historical baseline; exact counts/dates require archive verification |
| V2 | Expanded national environmental grid and nine factors | Active dataset |
| V3 | Weighted geometric score, spatial ML benchmarking and Streamlit application | Documented research baseline |
| Survey phase | Bilingual expert/farmer questionnaire | Design documented; implementation and responses require verification |
| V4 | Empirically informed or trained model | Proposed only; contingent on data quality |

Related repositories: [earlier GIS repository](https://github.com/DragonA86/LaoAgri_sattlite_prediction) (private), [related Streamlit repository](https://github.com/heuangvilaisaiyasing-droid/laoagri-streamlit-app). Their exact roles and contents have not been fully audited.

## 4. Architecture

```mermaid
flowchart TD
    A[WorldClim, Copernicus DEM, SoilGrids] --> B[GIS extraction and alignment]
    G[FAO GAUL 2024] --> B
    B --> C[Dataset V2]
    C --> D[V3 component curves and pseudo-target]
    D --> E[Spatial CV and model selection]
    E --> F[XGBoost surrogate]
    F --> H[National prediction grid]
    H --> I[Streamlit application]
    J[Expert survey and verified farm evidence] --> K[Independent validation and future research]
    D --> K
```

## 5. Dataset handoff

- 287,066 grid cells; 30 arc-seconds (~928 m nominal; physical cell size varies by latitude).
- Study area: Lao PDR, boundary derived from FAO GAUL 2024.
- Nine original environmental factors; derived model features include aspect encodings.
- Raw source: `data/raw/LaoAgri_Arabica_Environmental_Features_V2.csv`.
- Raw CSV is ignored by Git; recover it from original ZIP or versioned backup for retraining.

| Source | Role |
|---|---|
| FAO GAUL 2024 | Administrative boundary, not agronomic weights |
| WorldClim 2.1 | BIO1 temperature, BIO12 annual rainfall, BIO14 driest-month rainfall, BIO15 rainfall seasonality |
| Copernicus DEM GLO-30 2024_1 | Elevation and terrain derivatives; DSM, not bare-earth DTM |
| SoilGrids 2.0 | Predicted soil pH and SOC, native 250 m before aggregation |

WorldClim climate baseline is 1970–2000. Inputs must not be described as real-time satellite measurements. Preserve CRS, raster alignment, units, missing-data rules, data lineage and versioned checksums.

## 6. V3 suitability methodology

| Component | Weight |
|---|---:|
| Temperature | 28% |
| Elevation | 12% |
| Annual rainfall | 20% |
| Soil pH | 15% |
| Slope | 12% |
| BIO14 | 5% |
| Soil organic carbon (SOC) | 5% |
| Aspect | 3% |
| BIO15 | 0% |
| Total | 100% |

BIO15 remains a predictor/diagnostic but has no active target weight. Temperature and elevation together contribute 40%; this limits double-counting in the index but does not eliminate predictor collinearity.

Weighted geometric mean:

```text
S = 100 * exp(sum((w_i / 100) * ln(max(s_i, 1) / 100)))
```

Here s_i is the component score and w_i the percentage weight. The one-point floor is a modeling assumption. SOC is a within-Laos percentile rather than a validated absolute agronomic threshold. See [scoring.py](src/scoring.py) and the training notebook for exact curves and sensitivity analysis. Weights and interpolation points require independent validation.

| Band | Range |
|---|---|
| Low | [0, 50) |
| Fair | [50, 70) |
| Good | [70, 85) |
| Very Good | [85, 100] |

These are project-defined score bands, not FAO S1/S2/S3/N land suitability classes.

## 7. ML training and evaluation

Task: supervised regression to emulate `target_y`. Model selection uses lowest mean spatial-CV RMSE. Spatial blocks: 0.5° × 0.5°; 5-fold GroupKFold; up to 8,000 training rows per fold, 30,000 held-out benchmark training rows, 50,000 final deployment training rows.

| Model | Mean CV RMSE | RMSE SD | Mean CV MAE | Mean R² |
|---|---:|---:|---:|---:|
| XGBoost | 1.093 | 0.287 | 0.643 | 0.9951 |
| HistGradientBoosting | 1.106 | 0.320 | 0.613 | 0.9949 |
| RandomForest | 1.598 | 0.410 | 0.976 | 0.9895 |
| Ridge | 8.999 | 0.681 | 6.999 | 0.6830 |
| DummyMean | 16.803 | 1.244 | 15.215 | -0.0788 |

XGBoost is selected by RMSE, but HistGradientBoosting is a close competitor with lower MAE. The held-out spatial test uses 54,294 cells in 25 blocks: MAE 0.483, RMSE 0.812, R² 0.9971.

These metrics describe index points and rule emulation only. R² of 0.9971 is not 99.71% real-world accuracy. The deterministic scoring equation should remain a direct baseline; ML must demonstrate incremental value before operational use.

Finalizer configuration documented in source: 260 trees, depth 6, learning rate 0.05, subsample and column sample 0.85, L2 regularization 2, seed 42, histogram tree method. Final predictions clipped to 0–100.

## 8. Software and artifacts

| Path | Responsibility |
|---|---|
| `app.py` | Streamlit UI |
| `src/scoring.py` | Environmental preprocessing and scoring |
| `src/train.py` | Spatial benchmarking and training |
| `src/finalize_selected_model.py` | Fit deployment model and refresh outputs |
| `models/laoagri_best_model_v3.joblib` | Model bundle and scoring reference |
| `data/processed/LaoAgri_Arabica_Suitability_Predictions_V3.csv.gz` | National prediction layer |
| `outputs/` | CV, held-out metrics, VIF, correlation, feature importance and metadata |
| `docs/LaoAgri_V3_Training_Notebook.ipynb` | Methodological notebook |
| `docs/MODEL_CARD.md` | Intended use and limitations |
| `DATA_SOURCES.md` | Data and literature provenance |
| `README.md`, `README_Lao.md` | Setup documentation |

### Local Windows setup

```powershell
git clone https://github.com/DragonA86/LaoAgri_suitability_Arabica_predictive-model.git
cd LaoAgri_suitability_Arabica_predictive-model
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m streamlit run app.py
```

Open http://localhost:8501. Python 3.11 or 3.12 recommended. To reproduce training, restore raw V2 CSV first:

```bash
python src/train.py --cv-train-rows 8000 --test-train-rows 30000 --final-train-rows 50000
pip install -r requirements-dev.txt
python -m pytest
```

The quick training option is a smoke test only, not the final benchmark. Load serialized model artifacts only from trusted sources.

### Application pages

1. Overview — national distribution and model summary.
2. Suitability Map — classes, score filtering and export.
3. Site Simulator — rule score versus ML estimate.
4. Model & Methods — metrics, VIF, importance, assumptions and caveats.
5. Data & Downloads — predictions and diagnostics.

## 9. Current research phase: expert and farmer survey

Title: **Field Data and Expert Knowledge Survey on Arabica Coffee Land Suitability in Lao PDR**.

ຈຸດປະສົງ: ເກັບ expert knowledge, farm observations, environmental ranges, production records ແລະ evidence sources ເພື່ອທົບທວນ index ແລະ ວາງແຜນ independent validation.

Respondents: experts/researchers, farmers, agricultural officers and coffee business operators. Use Lao and English; preserve Arabica-specific records separately from Robusta or mixed-species information.

### Questionnaire flow

1. Consent and optional respondent profile; decline terminates survey.
2. Respondent category.
3. Expert background (3A) or farm background (3B).
4. Expert environmental assessment (4A) or farmer field observations (4B).
5. Farm management and production, where applicable.
6. Feedback and optional follow-up permission.

Expert questions: factor importance (1–5 plus cannot assess), minimum/optimal/maximum values with units, references, confidence and missing factors. Farmer questions: farm location, area, species, plantation age, management, field conditions, production quantity/unit/year/product form and supporting records. GPS is optional and consent-dependent.

### Planned data outputs

| Table | Purpose |
|---|---|
| Expert_Profile | Respondent classification |
| Expert_Environmental_Ranges | Threshold review |
| Expert_Factor_Importance | Perceived importance |
| Expert_Evidence_Sources | Evidence and provenance |
| Farmer_Profile | Farm characterization |
| Farmer_Field_Observations | Reported conditions |
| Farmer_Production | Species-specific production data |
| Survey_Feedback | System improvement |

Maintain immutable raw responses, cleaned tables and a data dictionary. Separate expert opinion, farmer reports, instrument measurements and verified records. Survey responses are not automatically ground truth. Avoid publishing identifiable farm coordinates or contact details. Pilot with approximately two experts and two to three farmers to test questionnaire clarity, not statistical validity.

The survey design handoff was dated 2026-11-29; actual Google Form implementation, publication and response status were not verified.

## 10. Risks and technical debt

| Risk | Priority | Action |
|---|---|---|
| Pseudo-target circularity | Critical | Independent field validation; retain direct rule baseline |
| Missing verified Arabica labels | Critical | Collect species-specific observations and document sampling bias |
| Unvalidated weights and curves | High | Literature triangulation, expert elicitation, sensitivity analysis |
| Spatial leakage / preprocessing | High | Audit fold-specific transformations and spatial separation |
| Temperature–elevation collinearity | High | Sensitivity analysis; avoid causal claims from importance |
| Historic climate normals | High | Evaluate newer climate data and temporal comparability |
| Finalizer hardcoded to XGBoost | Medium | Generalize if model-selection workflow changes |
| Coarse grid and predicted soil properties | High | Field verification; no plot-level recommendations |
| Raw data excluded from Git | Medium | Backup data and checksum, check licensing |
| Missing uncertainty and land-use constraints | High | Quantify uncertainty; include protected areas, land rights and other constraints |

Confirmed implementation constraint: the finalizer raises RuntimeError if CV winner is not XGBoost. This is compatible with the current fixed baseline but not with arbitrary future model selection. No source-code changes are proposed as already implemented.

## 11. Roadmap and immediate checklist

- [ ] Archive V2 raw CSV, model artifacts, metadata, code version and checksums.
- [ ] Run app and tests; reproduce benchmark when data is available.
- [ ] Verify current Google Form and survey status.
- [ ] Complete bilingual wording, consent and branching.
- [ ] Link Google Sheets and test respondent paths.
- [ ] Pilot with experts and farmers; revise questionnaire.
- [ ] Collect and clean evidence; record provenance and verification status.
- [ ] Review thresholds, weights and model uncertainty.
- [ ] Design independent spatial validation with verified observations.
- [ ] Decide whether an empirical V4 is justified by available data.

Future presence/background models require suitable sampling and bias correction; absence of a reported farm does not prove unsuitability. Yield-based models require standardized yield, year, species, farm area and management information. Compare empirical models against V3 and simple baselines using spatially independent evaluation.

## 12. Potential impact and business considerations

Potential users: farmers, agricultural researchers, cooperatives, agricultural authorities, NGOs and coffee businesses. Preliminary use cases: regional screening, prioritizing field investigations and research visualization. Market demand and product-market fit are not yet established. Keep research validity, engineering maturity and commercial feasibility separate.

## 13. References and source of truth

Technical sources:
- [README](README.md)
- [Model card](docs/MODEL_CARD.md)
- [Data sources](DATA_SOURCES.md)
- [Finalizer](src/finalize_selected_model.py)

Scientific references documented by the project:
- [FAO Arabica Coffee Manual for Lao PDR — site selection](https://www.fao.org/4/ae939e/ae939e03.htm)
- [FAO manual — soil nutrients](https://www.fao.org/4/ae939e/ae939e06.htm)
- [WorldClim 2.1](https://www.worldclim.org/data/worldclim21.html)
- [Copernicus DEM](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_DEM_GLO30_2024_1)
- [SoilGrids](https://docs.isric.org/globaldata/soilgrids/)
- [Grüter et al. 2022](https://doi.org/10.1371/journal.pone.0261976)
- [Ovalle-Rivera et al. 2015](https://doi.org/10.1371/journal.pone.0124155)

Check source licenses separately from code licensing. The references are taken from project documentation; their individual scientific claims were not independently re-reviewed for this handoff.

## 14. AI continuation instructions

Act as an AI/ML research supervisor, GIS specialist and software engineer. Use Lao with English technical terminology. Continue from Dataset V2 and Model V3; do not restart from scratch. Inspect code and documentation before technical claims. Distinguish confirmed results from proposed work; do not invent data, citations, survey results or performance. Do not change scoring weights or model scope without evidence and discussion. Prioritize independent validation, privacy, spatial methodology and reproducibility. Treat the current survey as the immediate research workstream and verify its implementation status first.

## 15. Verification boundary and conclusion

This handoff consolidates the preceding project discussion, the retrieved survey handoff and the main GitHub README, model card, data-source documentation and finalizer source. It is not an exhaustive audit of every historical chat, commit, dataset or repository. Application execution, tests, raw data availability and survey responses were not independently verified. Historical V1 dates and counts are intentionally omitted until confirmed. This Markdown is a documentation-only addition.

**Next milestone: better scientific validity, not merely better rule-emulation accuracy.**
