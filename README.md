<div align="center">

<img src="assets/logo.svg" alt="LaoAgri logo" width="88">

# LaoAgri-Suitability

**Arabica Land Suitability Explorer — Lao PDR**

*Geospatial intelligence for agricultural research and environmental screening.*

[![Live demo](https://img.shields.io/badge/Live%20Demo-Streamlit-34D399?style=for-the-badge&logo=streamlit&logoColor=white)](https://laoagri.streamlit.app)
[![License](https://img.shields.io/badge/Code%20License-MIT-blue?style=for-the-badge)](LICENSE)

[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)](requirements.txt)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.50%2B-FF4B4B?logo=streamlit&logoColor=white)](requirements.txt)
[![XGBoost](https://img.shields.io/badge/XGBoost-3.1.3-16834A)](docs/MODEL_CARD.md)
[![Dataset](https://img.shields.io/badge/Dataset-V2-64748B)](DATA_SOURCES.md)
[![Model](https://img.shields.io/badge/Model-V3-0E9F6E)](docs/MODEL_CARD.md)
[![Status](https://img.shields.io/badge/Status-Research%20Prototype-EABF65)](docs/MODEL_CARD.md)

[Live application](https://laoagri.streamlit.app) · [Quick start](#quick-start) · [Methodology](#methodology) · [Model card](docs/MODEL_CARD.md) · [ພາສາລາວ](README_Lao.md)

</div>

> [!IMPORTANT]
> LaoAgri estimates a provisional, rule-derived **environmental screening index**, not independently validated agricultural suitability, coffee yield, quality, or profitability. The machine learning metrics measure how well the model reproduces the scoring rule. This is a research prototype, not a farm-plot recommendation system.

## Contents

- [About the project](#about-the-project)
- [Application features](#application-features)
- [Dataset and environmental factors](#dataset-and-environmental-factors)
- [Methodology](#methodology)
- [Model evaluation](#model-evaluation)
- [Architecture and technology](#architecture-and-technology)
- [Quick start](#quick-start)
- [Reproducibility](#reproducibility)
- [Deployment](#deployment)
- [Research limitations](#research-limitations)
- [Project status and roadmap](#project-status-and-roadmap)
- [Documentation and references](#documentation-and-references)
- [Contributing and license](#contributing-and-license)

## About the project

LaoAgri is a GIS and machine learning research platform for exploring environmental conditions associated with Arabica coffee cultivation in Lao PDR. It combines national-scale climate, terrain, and soil data with an interpretable suitability index, spatial model evaluation, and an interactive web application.

**Research question:** How can environmental geospatial data be combined into a transparent regional screening index and represented by a spatially evaluated machine learning surrogate?

The project aims to support exploratory analysis, research communication, and prioritization of sites for further investigation. It does not replace local agronomic expertise or field assessment.

| Study area | Dataset | Spatial resolution | Model |
|---|---|---|---|
| Lao PDR | 287,066 grid cells | 30 arc-seconds (~928 m nominal) | XGBoost V3 |

**Keywords:** GIS · remote sensing-derived data · precision agriculture · Arabica coffee · land suitability · machine learning · spatial cross-validation · Lao PDR

## Application features

The [public demo](https://laoagri.streamlit.app) runs on Streamlit Community Cloud and features a modular **Dark Geo Intelligence** interface with Lao/English navigation and partial localization of technical content.

| Workspace | Functionality |
|---|---|
| **Overview** | National KPIs, suitability distribution, geographic overview, held-out metrics, model benchmark |
| **Suitability Map** | Class and score filters, map sampling, real grid coordinates, hover details, filtered CSV export |
| **Site Simulator** | Nine environmental inputs and an aspect-defined flag; rule score, ML estimate, difference, component scores |
| **Model & Methods** | Spatial CV comparison, held-out evaluation, VIF, permutation importance, scoring weights and assumptions |
| **Data & Downloads** | National prediction preview, compressed CSV and available diagnostic artifacts |

Maps show sampled prediction cells for responsiveness; national summary statistics and filtered exports are based on the underlying data, not mockup markers.

## Dataset and environmental factors

Dataset V2 contains **287,066** cells within a Lao PDR area of interest derived from FAO GAUL 2024. The approximate grid resolution is 30 arc-seconds; physical cell dimensions vary by latitude.

| Source | Variables / role |
|---|---|
| [FAO GAUL 2024](https://www.fao.org/agroinformatics/training-and-resources/data-sets/data-set-detail/global-gaul-new-2024-release/en) | Study-area boundary |
| [WorldClim 2.1](https://www.worldclim.org/data/worldclim21.html) | BIO1 temperature, BIO12 annual rainfall, BIO14 driest-month precipitation, BIO15 precipitation seasonality; 1970–2000 normals |
| [Copernicus DEM GLO-30 2024_1](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_DEM_GLO30_2024_1) | Elevation, slope, aspect; digital surface model |
| [SoilGrids 2.0](https://docs.isric.org/globaldata/soilgrids/) | Soil pH and soil organic carbon (SOC); native 250 m predictions before aggregation |

Nine original environmental factors are represented by eleven model inputs after aspect encoding (sine, cosine and defined flag). See [data sources](DATA_SOURCES.md) and [model metadata](outputs/model_metadata.json).

## Methodology

```mermaid
flowchart TD
    A[Climate, terrain and soil data] --> C[Dataset V2: national grid]
    B[FAO GAUL 2024 boundary] --> C
    C --> D[Environmental component scores]
    D --> E[V3 weighted geometric index]
    C --> F[Spatial model benchmarking]
    E --> F
    F --> G[XGBoost surrogate]
    G --> H[National prediction layer]
    H --> I[Streamlit explorer]
    E --> J[Site rule score]
    G --> K[Site ML estimate]
    J --> I
    K --> I
```

### V3 environmental scoring

| Factor | Weight |
|---|---:|
| Temperature | 28% |
| Annual rainfall | 20% |
| Soil pH | 15% |
| Elevation | 12% |
| Slope | 12% |
| BIO14 — driest-month rainfall | 5% |
| Soil organic carbon | 5% |
| Aspect | 3% |
| BIO15 — rainfall seasonality | 0% |
| **Total** | **100%** |

BIO15 is retained as a model predictor/diagnostic but is excluded from the active target. SOC uses a within-Laos percentile. Temperature and elevation have a combined weight of 40%, which limits their combined influence on the target but does not eliminate predictor collinearity.

The target is calculated as a weighted geometric mean:

$$
S = 100\exp\left(\sum_i \frac{w_i}{100}\ln\left(\frac{\max(s_i,1)}{100}\right)\right)
$$

Here, $s_i$ denotes a component score and $w_i$ its percentage weight. The one-point floor and weighting scheme are documented project assumptions, not independently established agronomic laws.

### Suitability classes

| Class | V3 index interval |
|---|---|
| Low | [0, 50) |
| Fair | [50, 70) |
| Good | [70, 85) |
| Very Good | [85, 100] |

Good + Very Good corresponds to an index of **70 or above**. These project-defined bands are not FAO S1/S2/S3/N classes and are not probabilities.

### Spatial validation

- Five-fold GroupKFold cross-validation using 0.5° × 0.5° spatial blocks.
- Up to 8,000 sampled training cells per CV fold.
- Model selection by lowest mean spatial CV RMSE.
- Held-out benchmark fit using 30,000 training cells.
- Final deployment fit using a group-aware 50,000-cell sample.
- Random seed: 42.

## Model evaluation

### Five-model spatial CV benchmark

| Model | Mean RMSE ↓ | RMSE SD | Mean MAE ↓ | Mean R² ↑ |
|---|---:|---:|---:|---:|
| **XGBoost** | **1.093** | 0.287 | 0.643 | **0.9951** |
| HistGradientBoosting | 1.106 | 0.320 | **0.613** | 0.9949 |
| RandomForest | 1.598 | 0.410 | 0.976 | 0.9895 |
| Ridge | 8.999 | 0.681 | 6.999 | 0.6830 |
| DummyMean | 16.803 | 1.244 | 15.215 | -0.0788 |

XGBoost was selected by the predefined RMSE criterion. HistGradientBoosting is a close competitor and has a lower mean MAE; the selection is not decisive evidence of universal superiority.

### Held-out spatial test — XGBoost

| MAE (index points) | RMSE (index points) | R² | Test cells | Held-out blocks |
|---:|---:|---:|---:|---:|
| 0.483 | 0.812 | 0.9971 | 54,294 | 25 |

These results belong to the held-out benchmark, not an independent field trial or a separate evaluation of the final refitted deployment model. High R² reflects emulation of a target computed from the predictors themselves.

See [model metadata](outputs/model_metadata.json) and [model card](docs/MODEL_CARD.md) for full results and interpretation.

## Architecture and technology

```mermaid
flowchart LR
    U[Browser] --> A[Streamlit app.py]
    A --> V[Five views]
    A --> C[Shared UI components]
    V --> S[Data and model services]
    S --> D[Prediction data and diagnostics]
    S --> M[XGBoost model bundle]
    S --> R[Existing V3 scoring code]
```

| Layer | Technology |
|---|---|
| Application | Python, Streamlit |
| Visualization | Plotly |
| Data processing | Pandas, NumPy |
| Machine learning | XGBoost, scikit-learn, Joblib |
| Styling | Streamlit theme, CSS, SVG |
| Hosting | Streamlit Community Cloud |
| Version control | Git, GitHub |

### Repository structure

```text
LaoAgri/
├── app.py                       # Application entry point
├── .streamlit/config.toml         # Dark theme
├── assets/                      # Logo and CSS
├── components/                  # Sidebar, header, cards, charts
├── views/                       # Five application workspaces
│   ├── overview.py
│   ├── suitability_map.py
│   ├── site_simulator.py
│   ├── model_methods.py
│   └── data_downloads.py
├── services/                    # Data loading and inference
├── src/
│   ├── scoring.py                # V3 scoring methodology
│   ├── train.py                  # Spatial benchmarking/training
│   └── finalize_selected_model.py
├── models/                      # Pre-trained model bundle
├── data/
│   ├── raw/                      # Local training data (Git-ignored)
│   └── processed/                # National prediction layer
├── outputs/                     # Metrics and diagnostics
├── docs/                        # Notebook and model card
├── requirements.txt
├── requirements-dev.txt
├── DESIGN.md
├── DATA_SOURCES.md
├── LaoAgri_MASTER_HANDOFF.md
└── LICENSE
```

The UI is separated from data loading and model inference. The dark-theme redesign preserves the V3 scoring methodology and uses actual dataset coordinates and statistics.

## Quick start

No retraining is necessary to explore the bundled model and predictions.

**Prerequisites:** Git and Python 3.11 or 3.12 (3.12 recommended for matching the deployment setup).

```bash
git clone https://github.com/DragonA86/LaoAgri_suitability_Arabica_predictive-model.git
cd LaoAgri_suitability_Arabica_predictive-model
```

### Windows (PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

### macOS / Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL shown in the terminal (normally http://localhost:8501). Keep the pinned ML package versions to maintain compatibility with serialized model artifacts.

## Reproducibility

The application uses these bundled artifacts:

- [Pre-trained XGBoost model](models/laoagri_best_model_v3.joblib)
- [National prediction layer](data/processed/LaoAgri_Arabica_Suitability_Predictions_V3.csv.gz)
- [Model metadata](outputs/model_metadata.json)
- [Spatial CV results](outputs/model_comparison_spatial_cv.csv)

### Retrain the model

Restore the original Dataset V2 CSV to:

`data/raw/LaoAgri_Arabica_Environmental_Features_V2.csv`

The raw training CSV is excluded from Git and is required for reproducing training. A fresh clone alone is not sufficient for full retraining.

```bash
python src/train.py --cv-train-rows 8000 --test-train-rows 30000 --final-train-rows 50000
```

The quick option is intended for software smoke testing, not reproduction of the reported five-fold benchmark:

```bash
python src/train.py --quick --cv-train-rows 8000 --test-train-rows 30000 --final-train-rows 50000
```

### Tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest
```

See the [training notebook](docs/LaoAgri_V3_Training_Notebook.ipynb) for methodological details. Only load trusted serialized model files. Training commands can overwrite generated artifacts; use a separate branch or backup when experimenting.

## Deployment

**Demo:** [laoagri.streamlit.app](https://laoagri.streamlit.app)

| Setting | Value |
|---|---|
| Platform | Streamlit Community Cloud |
| Branch | main |
| Entry point | app.py |
| Recommended Python | 3.12 |

GitHub updates on the deployment branch can trigger application updates. Use a feature branch and pull request for changes, and validate all pages before merging. Free hosting can hibernate during inactivity; the demo is not a guaranteed always-on production service.

## Research limitations

- The ML target is a deterministic rule-derived index, not independent ground truth.
- No farm-level Arabica GPS or yield observations were used as labels for V3.
- The scoring weights and several curve anchors are project assumptions requiring further validation.
- FAO GAUL defines boundaries; it does not prescribe agronomic weights.
- WorldClim represents historical climate normals, not live weather.
- Copernicus DEM is a DSM; SoilGrids values are spatial predictions.
- Elevation and temperature are collinear; permutation importance does not establish causality.
- The grid supports regional screening, not farm-plot decisions; local land use, drainage, water access and other practical constraints require on-site checks.
- The ML surrogate has not been shown to outperform direct computation of the index in real agricultural decision-making.

## Project status and roadmap

- [x] National environmental Dataset V2
- [x] V3 weighted screening index and spatial ML benchmark
- [x] Interactive five-page research application
- [x] Modular dark-theme UI
- [x] Public cloud deployment (reported working by project owner)
- [x] Expert and farmer survey design documented
- [ ] Complete independent field and expert validation
- [ ] Sensitivity and uncertainty review for operational use
- [ ] Evaluate feasibility of an empirically informed V4 model

Future work is research-dependent. No independent agricultural validation or completed survey collection is claimed.

## Documentation and references

| Document | Purpose |
|---|---|
| [Model card](docs/MODEL_CARD.md) | Model scope, validation and limitations |
| [Data sources](DATA_SOURCES.md) | Dataset provenance and agronomic references |
| [Training notebook](docs/LaoAgri_V3_Training_Notebook.ipynb) | Scoring and training methodology |
| [Design specification](DESIGN.md) | Dark Geo Intelligence UI system |
| [Master handoff](LaoAgri_MASTER_HANDOFF.md) | Project history and continuation |
| [Lao README](README_Lao.md) | Lao-language setup and research notes |

Selected scientific references:

- FAO, *Arabica Coffee Manual for Lao PDR*: [site selection](https://www.fao.org/4/ae939e/ae939e03.htm) and [soil nutrients](https://www.fao.org/4/ae939e/ae939e06.htm).
- [FAO EcoCrop — Coffea arabica](https://ecocrop.apps.fao.org/ecocrop/srv/en/dataSheet?id=749).
- [Grüter et al. (2022), PLOS ONE](https://doi.org/10.1371/journal.pone.0261976).
- [Ovalle-Rivera et al. (2015), PLOS ONE](https://doi.org/10.1371/journal.pone.0124155).

## Contributing and license

Suggestions, reproducibility reports and methodological feedback are welcome through [GitHub Issues](https://github.com/DragonA86/LaoAgri_suitability_Arabica_predictive-model/issues). For code changes, use a separate branch and pull request. Scientific changes to scoring weights, targets or evaluation require documented evidence.

Project code is licensed under the [MIT License](LICENSE). Third-party data and derived datasets are not automatically covered by that license; consult their respective terms in [DATA_SOURCES.md](DATA_SOURCES.md).

---

<div align="center">

**LaoAgri-Suitability · Arabica Coffee · Lao PDR**

Research prototype | Dataset V2 | Model V3

[Launch demo](https://laoagri.streamlit.app) · [Report an issue](https://github.com/DragonA86/LaoAgri_suitability_Arabica_predictive-model/issues)

</div>

## Presentation
This is our presentation: [LaoAgri-Suitability Presentation](https://canva.link/monml0qud9vx80v)
