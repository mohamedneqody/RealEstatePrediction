# models/

Trained model artifacts (`.joblib`) are saved here by `python main.py`.

Four of the individual model files (`random_forest`, `extra_trees`,
`decision_tree`, `adaboost`) are intentionally **not** shipped in the
zipped deliverable — they're large (up to ~60MB each with
`n_estimators=300`) and, unlike the shipped models, fully regenerable by
just running `python main.py` (or `python main.py --quick` to skip Optuna
tuning). Everything needed to reproduce them from scratch is in `src/`.

Shipped in this package:
- `best_model.joblib` — the overall best model (Stacking Ensemble in the
  reference run)
- `stacking_ensemble.joblib`, `voting_ensemble.joblib`
- `linear_regression.joblib`, `ridge.joblib`, `lasso.joblib`,
  `elastic_net.joblib`, `gradient_boosting.joblib`, `xgboost.joblib`,
  `svr.joblib`, `knn.joblib`
- `preprocessor.joblib` — the fitted `ColumnTransformer`, required to score
  new raw records (see `src/predict.py` / `dashboard/app.py`)
