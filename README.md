# 🏡 Enterprise Real Estate Price Prediction System

Production-quality machine learning system that predicts house sale prices using an
ensemble of 12 regression models, Bayesian hyperparameter optimization (Optuna), and
SHAP-based explainability — with a Streamlit dashboard for live inference.

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Status](https://img.shields.io/badge/status-portfolio--ready-brightgreen)

---

## 📖 Project Description

This project implements a full, end-to-end regression pipeline for real-estate price
prediction, built the way a production ML system would actually be structured:
modular source files, a config-driven pipeline, automated data-quality reporting,
reproducible cross-validation, Bayesian hyperparameter search, model ensembling,
explainable AI, and an interactive dashboard.

It runs **fully offline** by default: if no real dataset is present it generates a
realistic synthetic housing dataset (with genuine non-linear price structure, injected
missing values, duplicates, and outliers) so the entire pipeline — cleaning through
SHAP explanations — is demonstrably runnable out of the box. Point it at a real CSV
(e.g. the Kaggle "House Prices" or Ames Housing datasets) and it works exactly the same
way on real data.

## 🏗️ Architecture

```
Raw Data (CSV or synthetic generator)
        │
        ▼
 Data Cleaning ──────► Data Quality Report (JSON)
        │
        ▼
   EDA Figures  ──────► reports/figures/*.png
        │
        ▼
Feature Engineering (7 new engineered features)
        │
        ▼
Preprocessing (OneHot / Ordinal / Target Encoding, Standard/MinMax/Robust Scaling)
        │
        ▼
 Train/Test Split (leakage-safe: fit only on train)
        │
        ▼
┌───────────────────────────────────────────┐
│ 12-Model Zoo + Optuna Bayesian Tuning      │
│ (Linear family, Trees, Boosting, SVR, KNN) │
└───────────────────────────────────────────┘
        │
        ▼
Voting + Stacking Ensembles (top-K models)
        │
        ▼
Evaluation (9 metrics) ──► Leaderboard + Error Analysis Plots
        │
        ▼
SHAP Explainability ──► Global + Local Explanations
        │
        ▼
Best Model + Preprocessor persisted (models/*.joblib)
        │
        ▼
   Streamlit Dashboard (dashboard/app.py)
```

## 📊 Dataset

Two supported sources (auto-selected at runtime, see `src/data_loader.py`):

1. **Real data** — drop a CSV at `data/raw/housing.csv` with a numeric
   `sale_price` column (works well with the Kaggle "House Prices - Advanced
   Regression Techniques" or Ames Housing datasets after renaming the target
   column).
2. **Synthetic fallback** (default, offline) — a realistic housing dataset is
   generated on first run: ~6,000 rows with non-linear price relationships,
   correlated features, categorical neighborhoods, and intentionally injected
   missing values / duplicates / outliers so every cleaning and modeling step
   has real work to do.

## ⚙️ Installation

```bash
git clone <your-repo-url>
cd RealEstatePrediction
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 🚀 Usage

**Run the full pipeline** (cleaning → EDA → feature engineering → training →
Optuna tuning → ensembling → evaluation → SHAP):

```bash
python main.py
```

**Fast smoke-test run** (skips Optuna tuning, uses model defaults):

```bash
python main.py --quick
```

Other flags: `--no-shap` (skip explainability), `--no-eda` (skip EDA figures).

**Launch the interactive dashboard** (after `main.py` has produced
`models/best_model.joblib`):

```bash
streamlit run dashboard/app.py
```

**Run the test suite:**

```bash
pytest
```

## 🖥️ Dashboard

The Streamlit dashboard (`dashboard/app.py`) lets a user enter area, rooms,
bathrooms, garage, garden, pool, location, and age, and returns:

- Predicted price
- An approximate 95% confidence range (derived from ensemble-tree prediction
  spread)
- A SHAP waterfall explanation of that specific prediction
- Global SHAP feature importance for the underlying model

## 📈 Results

Example leaderboard from a representative run on the synthetic dataset
(`reports/metrics/model_leaderboard.csv` — your numbers will vary slightly
run to run):

| Model | RMSE | MAE | R² | MAPE |
|---|---|---|---|---|
| Stacking Ensemble | ~18,600 | ~11,450 | ~0.943 | ~6.7% |
| XGBoost (tuned) | ~19,060 | ~11,900 | ~0.940 | ~7.1% |
| Gradient Boosting | ~19,060 | ~12,280 | ~0.940 | ~7.3% |
| Voting Ensemble | ~19,870 | ~12,835 | ~0.935 | ~7.6% |
| Linear / Ridge / Lasso / ElasticNet | ~22,900-23,000 | ~15,700 | ~0.913 | ~9.7% |
| Random Forest / Extra Trees | ~23,500-23,600 | ~16,400-16,500 | ~0.909 | ~10.1% |

The Stacking Ensemble (meta-learner over the top-K individual models) was the
best performer, followed closely by tuned XGBoost and Gradient Boosting.

Full metrics for all 9 evaluation measures (MAE, MSE, RMSE, R², Adjusted R²,
MAPE, Median Absolute Error, Explained Variance, Max Error) are saved to
`reports/metrics/model_leaderboard.csv` and `reports/metrics/test_set_metrics.json`
after every run.

## 📁 Project Structure

```
RealEstatePrediction/
├── data/{raw,processed,external}/
├── notebooks/
├── src/
│   ├── config.py            # Central configuration
│   ├── utils.py              # Logging, IO helpers
│   ├── data_loader.py         # Real CSV + offline synthetic fallback
│   ├── preprocessing.py       # Cleaning, encoding, scaling
│   ├── feature_engineering.py # 7 engineered features
│   ├── train.py               # Model zoo, CV, Optuna, ensembles
│   ├── evaluate.py            # 9-metric evaluation suite
│   ├── visualization.py       # EDA + error-analysis figures
│   ├── explainability.py      # SHAP explanations
│   └── predict.py             # Inference-time scoring
├── models/                    # Persisted .joblib models
├── reports/{figures,metrics}/
├── dashboard/app.py           # Streamlit dashboard
├── tests/                     # pytest unit tests
├── main.py                    # Pipeline orchestrator
├── requirements.txt
└── README.md
```

## 🔬 Methodology Notes / Scope Decisions

Built for genuine runnability rather than a wish-list of every possible
technique. A few deliberate scope choices, so nothing here is a silent
placeholder:

- **12 models**, not 14 — LightGBM and CatBoost are omitted since they need
  extra native build dependencies that aren't guaranteed to install in every
  environment. The remaining 12 already span linear, regularized-linear,
  tree, ensemble, boosting, kernel, and instance-based families.
- **Optuna tuning** targets the three highest-impact models (Random Forest,
  Gradient Boosting, XGBoost) rather than every model, since linear/instance
  models have little to gain from Bayesian search relative to the runtime
  cost.
- **Figures** are saved as 300 DPI PNG by default; add `"svg"` / `"pdf"` to
  `FIGURE_FORMATS` in `config.py` for triple-format export.
- **SHAP** covers summary/beeswarm, bar importance, single-instance
  waterfall, and dependence plots — the highest-value static explanations;
  force/decision/interaction plots are JS-rendered and better suited to a
  notebook than a static report.

## 🔮 Future Work

- Add a FastAPI serving layer alongside the Streamlit dashboard
- Add LightGBM/CatBoost behind optional extras (`pip install -e .[boosting]`)
- MLflow experiment tracking for model versioning
- Dockerize the pipeline + dashboard
- CI pipeline (GitHub Actions) running `pytest` and a `--quick` smoke test

## 📄 License

MIT — see [LICENSE](LICENSE).
