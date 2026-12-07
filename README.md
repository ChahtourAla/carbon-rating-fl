# Carbon Credit Ratings – Data Pipeline & Modeling

> Repository ownership and safe experiment-output rules are documented in
> [docs/REPOSITORY_CONVENTION.md](docs/REPOSITORY_CONVENTION.md). New
> experiment runs must use versioned, non-overwriting output directories.
>
> Dataset fingerprints are documented in
> [docs/DATASET_MANIFEST.md](docs/DATASET_MANIFEST.md).
>
> The locked experimental contract is documented in
> [docs/EXPERIMENTAL_PROTOCOL.md](docs/EXPERIMENTAL_PROTOCOL.md).
>
> Agency rating mappings are documented in
> [docs/LABEL_HARMONIZATION.md](docs/LABEL_HARMONIZATION.md).
>
> The current project matcher is audited in
> [docs/PROJECT_MATCHING_AUDIT.md](docs/PROJECT_MATCHING_AUDIT.md).
>
> The safer versioned matcher is documented in
> [docs/PROJECT_MATCHING_V2.md](docs/PROJECT_MATCHING_V2.md).
>
> Conflicting agency-rating policies are compared in
> [docs/CONFLICTING_RATING_RESOLUTION.md](docs/CONFLICTING_RATING_RESOLUTION.md).

The clean, provenance-preserving human-only dataset build is documented in
[docs/HUMAN_ONLY_PROJECT_DATASET.md](docs/HUMAN_ONLY_PROJECT_DATASET.md).

The exploratory diagnostic suite for the saved five-seed study is documented in
[docs/DIAGNOSTICS_RUN_GUIDE.md](docs/DIAGNOSTICS_RUN_GUIDE.md), with an implementation
and verification checklist in [docs/DIAGNOSTIC_IMPLEMENTATION.md](docs/DIAGNOSTIC_IMPLEMENTATION.md).

The deterministic project-group split implementation and its currently blocked
scientific dependency are documented in
[docs/PROJECT_GROUP_SPLITS.md](docs/PROJECT_GROUP_SPLITS.md).

Strict split overlap and contamination checks are documented in
[docs/SPLIT_INTEGRITY.md](docs/SPLIT_INTEGRITY.md).

The validation-only development workflow and frozen-configuration final-test gate
are documented in [docs/FINAL_TEST_GATE.md](docs/FINAL_TEST_GATE.md).

Predictive-feature leakage enforcement is documented in
[docs/LEAKAGE_DETECTOR.md](docs/LEAKAGE_DETECTOR.md).

The positive project-metadata feature allowlist is documented in
[docs/FEATURE_SCHEMA.md](docs/FEATURE_SCHEMA.md).

The single train-only preprocessing policy is documented in
[docs/PREPROCESSING.md](docs/PREPROCESSING.md).

The reproducible field-to-encoded-feature report is documented in
[docs/FEATURE_REPORT.md](docs/FEATURE_REPORT.md).

The common fixed-order multiclass evaluation function is documented in
[docs/EVALUATION.md](docs/EVALUATION.md).

The validated, non-overwriting experiment-result contract is documented in
[docs/EXPERIMENT_RESULTS.md](docs/EXPERIMENT_RESULTS.md).

The validation-only centralized baseline framework and smoke configuration are documented in
[docs/CENTRALIZED_BASELINES.md](docs/CENTRALIZED_BASELINES.md).

The three leakage-safe agency-local XGBoost baselines are documented in
[docs/LOCAL_XGBOOST_BASELINES.md](docs/LOCAL_XGBOOST_BASELINES.md).

Scenario A, the fully federated human-only three-agency experiment, is documented in
[docs/SCENARIO_A_FEDERATED_HUMAN_ONLY.md](docs/SCENARIO_A_FEDERATED_HUMAN_ONLY.md).

The custom multiclass XGBoost aggregation invariants and executable validation are documented in
[docs/MULTICLASS_XGBOOST_AGGREGATION.md](docs/MULTICLASS_XGBOOST_AGGREGATION.md).

Validation-only federated early stopping, best-round preservation, and freezing are documented in
[docs/FEDERATED_MODEL_SELECTION.md](docs/FEDERATED_MODEL_SELECTION.md).

The frozen Scenario A global model to CADT pseudo-label pipeline is documented in
[docs/CADT_FEDERATED_TEACHER.md](docs/CADT_FEDERATED_TEACHER.md).

This repository contains all the work for my **carbon credit rating** project:

- scraping public data from several rating agencies and registries,
- cleaning and merging these datasets into a single modeling table,
- training and comparing multiple machine-learning models (LogReg, Random Forest, XGBoost, LightGBM, RankNet),
- and running hyperparameter optimization with **Optuna**.

The goal is to build a **transparent, reproducible pipeline** from raw public data to **carbon project quality ratings (Tier 1 / Tier 2 / Tier 3)**.

---

## Repository structure

### `BEZERO/`

Scrapers and intermediate files for **BeZero** projects and ratings.

- `SCRAPE/`
  - `scrape_bezero.py` – scrapes the main BeZero project list (public information).
  - `scrape_bezero_details.py` – scrapes additional fields / details per project.
- Output CSV files (scraped results) are stored here and later used in the merge step.

---

### `CALYX/`

Scraper and data for **Calyx Global** projects.

- `scrape_calyx_projects.py` – script to fetch Calyx project information.
- `calyx_projects.csv` – cleaned list of Calyx projects used in the merge step.

---

### `CADT/`

Scripts to download and process data from **CADT** (public carbon project database).

Main scripts (high-level pipeline):

- `build_training_view_from_cadt.py` – builds a **clean “training view”** of CADT projects, with one row per project and useful features.
- Other helper scripts handle:
  - downloading raw JSON dumps,
  - extracting project fields,
  - cleaning and deduplicating projects,
  - generating intermediate CSV files.

Output files (for example `cadt_training_view.csv`) are used later in the `MERGE/` step.

---

### `RENOSTER/`

Scripts to fetch data from **Renoster** (another rating / registry source).

- `renoster_fetch.py` – script to download or query Renoster project information.

---

### `MERGE/`

This folder contains all scripts used to **merge** the different data sources into a single, modeling-ready dataset.

Main subfolders and scripts:

- `BEZERO_BEZERO_RATINGS/`
  - `bezero_bezero_ratings.csv` – alignment between BeZero projects and their ratings.
- `BEZERO_AFTER_PROCESS/`
  - `projects_after_process_bezero_only.csv` – cleaned BeZero projects after processing.
- `BEZERO_CALYX_MERGE/`
  - `merge_bezero_calyx_projects.py` – merges BeZero and Calyx projects (matching by name, country, etc.).
- `CADT_VIEW/`
  - `cadt_training_view.csv` – cleaned CADT view used for enrichment.
- `CADT_BEZERO_CALYX_MERGE/`
  - `enrich_with_cadt.py` – enriches BeZero/Calyx projects with features from CADT (matching projects across data sources).
  - `clean_dataset_for_modeling.py` – final cleaning of the merged dataset (remove unusable columns, handle missing values, etc.).
  - `bz_percentile_tiers_fused.py` – defines **final rating tiers (Tier 1/2/3)** based on BeZero percentiles and possibly other rules.
  - `add_final_rating.py` – attaches the final rating tier to each project.
  - `enriched_projects_all_sources.csv` – **final merged dataset** used by the modeling notebook.

In short, `MERGE/` is where all separate sources (BeZero, Calyx, CADT, Renoster) are fused into **one table** that can be used for machine learning.

---

### `ANALYSIS/`

This is where the **notebook and analysis** live.

- `Carbon_Ratings_Analysis.ipynb` – main notebook for:

  - Exploratory Data Analysis (EDA)
  - Train/test split
  - Baseline models (LogReg, Random Forest, XGBoost, LightGBM)
  - Class imbalance handling with **RandomOverSampler** and **SMOTE**
  - RankNet experiment (learning-to-rank neural network)
  - Hyperparameter optimization with **Optuna**
  - Global comparison of all models and regimes (Normal / ROS / SMOTE, Baseline vs Optuna)

- `README_vscode_run.txt` – notes on how to run the notebook in VS Code.
- `img_*.png` – saved plots (correlation matrix, confusion matrices, comparison graphs, etc.).

---

## Data flow (high-level)

1. **Scraping / collection**

   - `BEZERO/SCRAPE/*.py` scrapes BeZero projects and ratings.
   - `CALYX/scrape_calyx_projects.py` scrapes Calyx projects.
   - `CADT/*.py` builds a clean view of CADT projects.
   - `RENOSTER/renoster_fetch.py` fetches Renoster data (when used).

2. **Merging & cleaning**

   - Scripts in `MERGE/` align projects across sources:
     - match projects by name, country, registry ID, etc.,
     - enrich BeZero/Calyx projects with CADT information,
     - create a **final modeling dataset** where each row is a project and:
       - features come from different sources,
       - target label is a **rating tier** (Tier 1 / Tier 2 / Tier 3).

3. **Modeling & evaluation**

   - The final dataset (e.g. `enriched_projects_all_sources.csv` or similar) is loaded inside `ANALYSIS/Carbon_Ratings_Analysis.ipynb`.
   - The notebook does:
     - EDA,
     - preprocessing (`ColumnTransformer`),
     - handling of class imbalance (Normal / ROS / SMOTE),
     - training of several models (LogReg, RandomForest, XGBoost, LightGBM, RankNet),
     - hyperparameter optimization with **Optuna**,
     - and visual comparison of all results.

---

## Main notebook: short description

Inside `ANALYSIS/Carbon_Ratings_Analysis.ipynb` you will find:

1. **EDA**

   - Class distribution for Tier 1 / 2 / 3  
   - Correlation matrix and boxplots for numeric features

2. **Preprocessing**

   - Numeric: imputation + scaling  
   - Categorical: imputation + one-hot encoding  
   - Everything is packed into a `ColumnTransformer` used in every model

3. **Models & regimes**

   - Models: Logistic Regression, Random Forest, XGBoost, LightGBM, RankNet  
   - Regimes:
     - Normal (no resampling)
     - RandomOverSampler (ROS)
     - SMOTE

4. **Hyperparameter optimization (Optuna)**

   - XGBoost & LightGBM: tuned in all three regimes (Normal, ROS, SMOTE)  
   - RankNet: tuned on hidden size, number of training pairs, batch size, epochs, learning rate  

5. **RankNet extras**

   - Pairwise training (RankNet loss)  
   - Spearman correlation between scores and tiers  
   - Mapping from continuous scores to tiers (threshold-based and reference-based)

6. **Global comparison**

   - Tables and bar charts comparing:
     - Baseline vs Optuna
     - XGBoost vs LightGBM vs RankNet
     - Normal vs ROS vs SMOTE

   Current conclusion:

   - **Best performing family**: gradient boosting models (**XGBoost** and **LightGBM**) with ROS/SMOTE.
   - **RankNet** is still weaker in accuracy/F1 but interesting as a research direction.

---

## How to run the notebook in VS Code

1. **Create and activate a virtual environment**

   **Windows (PowerShell)**

   ```powershell
   python -m venv .venv          # create virtual env in .venv folder
   .\.venv\Scripts\Activate.ps1  # activate the env
   ```

   **macOS / Linux**

   ```bash
   python3 -m venv .venv         # create virtual env
   source .venv/bin/activate     # activate the env
   ```

2. **Install Python dependencies**

   ```bash
   pip install --upgrade pip                # upgrade pip

   # Core scientific stack
   pip install pandas numpy scipy joblib    # dataframes, arrays, stats, caching

   # Visualization
   pip install matplotlib seaborn           # plots and heatmaps

   # Classical ML + imbalance handling
   pip install scikit-learn imbalanced-learn  # models + RandomOverSampler/SMOTE

   # Gradient boosting models
   pip install xgboost lightgbm             # tree-based boosting models

   # RankNet (PyTorch-based ranking experiment)
   pip install torch                        # neural network library

   # Hyperparameter optimization
   pip install optuna                       # automatic hyperparameter search
   ```

3. **Open the notebook**

   - Open the `ANALYSIS/` folder in **VS Code**.
   - Install the **Python** and **Jupyter** extensions if VS Code asks you.
   - In the top-right of the notebook, select the Python interpreter from `.venv`.

4. **Make sure the final dataset is available**

   - The modeling notebook expects the merged/enriched dataset  
     (for example `MERGE/CADT_BEZERO_CALYX_MERGE/enriched_projects_all_sources.csv`).  
   - If you change the filename or location, update the path at the top of the notebook.

5. **Run the notebook**

   - Run all cells from top to bottom.
   - This will:
     - load data,
     - do EDA,
     - train and evaluate all models,
     - run Optuna,
     - and show the summary plots.

## Conference-paper evidence

See [Paper evidence verification and packaging](docs/PAPER_EVIDENCE_GUIDE.md) for the feature dictionary, label mappings, per-seed evidence, tree-update details, model settings, and reproduction access requirements. Summary verification does not require retraining or access to provider records.
