# Predicting Apartment Rental Prices in Buenos Aires

*[Leer en español](README.es.md)*

A regression system that estimates monthly rent for apartments in the **Buenos Aires Metropolitan Area (AMBA)** from ~275,000 Mercado Libre listings, built as the final project for *Machine Learning & Deep Learning* (BSc Artificial Intelligence Engineering, Universidad de San Andrés, 2024).

The central idea: instead of fitting one model over the whole metro area, **split AMBA into four regions and fit an independent model in each**, so that each model can learn the local price dynamics of its own market and be tuned separately. That change lifted test R² from **0.83 to 0.86**, and from **0.75** for the baseline.

---

## Results

Held-out test set (27,499 listings), R² on price in constant pesos:

| Model | Test R² | Notes |
|---|---|---|
| Decision tree (baseline) | 0.75 | Best of 42 preprocessing configurations |
| XGBoost, single global model | 0.83 | Tuned on the full metro area |
| **XGBoost, one model per region** | **0.86** | MAE ≈ 3,805 constant pesos |

Per-region breakdown for the winning model:

| Region | Test R² | Validation R² |
|---|---|---|
| Capital | 0.90 | 0.86 |
| Norte | 0.70 | 0.79 |
| Oeste | 0.52 | 0.58 |
| Sur | 0.73 | 0.30 |

Capital Federal — the densest and best-represented market — is where the regional approach pays off most. The outer zones are noticeably weaker and, in the case of Sur, unstable between validation and test: those regions carry far fewer listings, and the gap is a straightforward sample-size effect rather than a modelling one. It's the honest limitation of the approach.

---

## Approach

**1. Exploratory analysis** — [`notebooks/estudio_features.ipynb`](notebooks/estudio_features.ipynb)

Every one of the 45 columns was examined against price and kept, transformed, or dropped on the evidence. The dataset is messy in instructive ways: negative surface areas, apartment sizes above 100,000 m², an `Antiguedad` (age) column that mixes ages, construction years and free text, and binary flags encoded five different ways across rows. This notebook is the core of the project and where most of the decisions are justified.

**2. Preprocessing** — [`src/preprocessing.py`](src/preprocessing.py)

Rather than hardcoding one cleaning strategy, preprocessing is **parameterised** over how to treat out-of-range values (`Map` / `Mean` / `Median` / `Cut`) and missing values (`Mean` / `Median` / `Cut`). All statistics — ranges, means, medians, category encodings — are computed **on the training split only** and persisted to `data/preprocessing_data/`, then reloaded when transforming validation and test data.

City is handled with **mean encoding**; a city unseen in training is mapped to the geographically nearest known city by centroid distance, so the pipeline degrades gracefully instead of failing.

**3. Baseline** — [`notebooks/baseline.ipynb`](notebooks/baseline.ipynb)

A decision tree is swept across all 42 valid preprocessing combinations to answer an empirical question — *which cleaning strategy actually helps?* — before any model tuning. Filling both invalid and missing values with the training mean won.

**4. Global model** — [`notebooks/final_model.ipynb`](notebooks/final_model.ipynb)

XGBoost, chosen because the feature set is overwhelmingly categorical and tree ensembles handle that without heavy encoding. Reaches 0.83 test R².

**5. Regional extension** — [`extension/`](extension/)

The hypothesis that motivated the project. Three steps:

- [`define_polygons.ipynb`](extension/define_polygons.ipynb) draws four GeoJSON polygons over AMBA — Capital, Norte, Oeste, Sur — and [`assign_polygons.py`](extension/assign_polygons.py) assigns each listing to one, falling back to the nearest polygon for any point outside all four.
- [`trenes_subtes.ipynb`](extension/trenes_subtes.ipynb) adds public transport as a signal. [`preprocessing_ext.py`](extension/preprocessing_ext.py) computes **haversine distance to the nearest rail station** for every listing, plus **distance to the nearest subway station** in Capital, where the subway network exists.
- [`ext_final_model.ipynb`](extension/ext_final_model.ipynb) trains and independently tunes one XGBoost per region, then evaluates the concatenated predictions.

Because each region gets its own hyperparameters, they can differ sharply — Capital supports 400 deep trees, while sparse Sur is best served by 26 shallow ones with strong regularisation.

---

## Repository layout

```
├── src/preprocessing.py          # Parameterised cleaning + encoding pipeline
├── notebooks/
│   ├── data_split.ipynb          # Outlier removal, stratified train/val/test split
│   ├── estudio_features.ipynb    # Full EDA — 45 features vs. price
│   ├── baseline.ipynb            # Decision tree over 42 preprocessing configs
│   └── final_model.ipynb         # Tuned global XGBoost
├── extension/
│   ├── define_polygons.ipynb     # Region polygons over AMBA
│   ├── assign_polygons.py        # Point-in-polygon listing assignment
│   ├── trenes_subtes.ipynb       # Rail/subway station geodata
│   ├── preprocessing_ext.py      # Per-region pipeline + transport distances
│   └── ext_final_model.ipynb     # Four independently tuned regional models
├── data/
│   ├── sample/                   # Stratified sample, committed (see below)
│   └── preprocessing_data/       # Train-fitted statistics and encodings
├── data_extension/extra_data/    # Polygons, station coordinates, centroids
└── docs/
    ├── DATASET.md                # Data dictionary and provenance
    ├── Informe.pdf               # Full written report (Spanish)
    └── Poster.pdf                # Conference-style poster (Spanish)
```

---

## Data

The underlying dataset — Mercado Libre listings from 2021–2022, inflation-adjusted and anonymised to 200 m × 200 m grid centroids — was provided as coursework material and is **not redistributed here**.

What *is* committed is a **stratified sample** in [`data/sample/`](data/sample/) (~15k train / 4k validation / 2k test rows, 4.5 MB), drawn across price deciles and regions so it preserves the target and spatial distributions of the full data. It's enough to read the notebooks, inspect the pipeline and run it end to end; the metrics above come from the full dataset and won't reproduce exactly from the sample.

Full details in [`docs/DATASET.md`](docs/DATASET.md).

---

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

Notebooks resolve paths relative to their own directory, so run them from where they live. Order: `data_split` → `estudio_features` → `baseline` → `final_model`, then the `extension/` notebooks.

Trained model artifacts (`final_model.joblib`, `extension/models.joblib`) aren't versioned — running the notebooks regenerates them.

---

## Authors

**Teo Manuel Kaucher** and **Lucio Luque Materazzi**
BSc Artificial Intelligence Engineering, Universidad de San Andrés — Spring 2024

The full report ([`docs/Informe.pdf`](docs/Informe.pdf)) and poster ([`docs/Poster.pdf`](docs/Poster.pdf)) are in Spanish, as is the narration inside the notebooks.
