"""Model training and prediction.

Refactored from notebooks/04_modeling_evaluation.ipynb. Trains the candidate
models (HistGradientBoosting, DecisionTree, LightGBM, SVR), compares them with
a shared evaluation row, and trains the final LightGBM to convergence, saving
model_lightgbm.joblib. Same hyperparameters and seeds as the original notebook.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from src.config import MODEL_METADATA_PATH, MODEL_PATH, RANDOM_STATE

RESULTS = []  # every model adds one row here; compare with results_table()


def evaluate(name, mdl, Xtr, ytr, Xte, yte, fit_seconds):
    """Score a model in log units and in dollars and append a result row."""
    p_te = mdl.predict(Xte)
    s = Xtr.sample(min(200_000, len(Xtr)), random_state=0)  # train score on a 200k sample (faster)
    p_tr = mdl.predict(s)
    true_p = np.expm1(yte.to_numpy())
    pred_p = np.expm1(p_te)
    ape = np.abs(pred_p - true_p) / true_p * 100
    land = Xte["is_land"].to_numpy() == 1
    row = {
        "model": name,
        "train_R2": round(r2_score(ytr.loc[s.index], p_tr), 3),
        "test_R2": round(r2_score(yte, p_te), 3),
        "test_log_RMSE": round(float(np.sqrt(mean_squared_error(yte, p_te))), 3),
        "test_MAE_$": int(round(mean_absolute_error(true_p, pred_p))),
        "median_%err": round(float(np.median(ape)), 1),
        "median_%err_house": round(float(np.median(ape[~land])), 1),
        "median_%err_land": round(float(np.median(ape[land])), 1),
        "fit_sec": round(fit_seconds),
    }
    RESULTS.append(row)
    return row


def results_table():
    """All evaluated models as a dataframe indexed by model name."""
    return pd.DataFrame(RESULTS).set_index("model")


def train_hist_gradient_boosting(X_train, y_train):
    """HistGradientBoosting baseline (early stopping on 10% of train)."""
    model = HistGradientBoostingRegressor(
        max_iter=500, learning_rate=0.1, max_leaf_nodes=63,
        early_stopping=True, validation_fraction=0.1, n_iter_no_change=20,
        random_state=RANDOM_STATE)
    t0 = time.time()
    model.fit(X_train, y_train)
    print(f"Trained in {time.time() - t0:.0f}s | iterations used: {model.n_iter_}")
    return model


def train_decision_tree(X_train, y_train):
    """Decision tree (depth and leaf size are picked, not tuned)."""
    dt = DecisionTreeRegressor(max_depth=18, min_samples_leaf=30,
                               random_state=RANDOM_STATE)
    t0 = time.time()
    dt.fit(X_train, y_train)
    print(f"DecisionTree trained in {time.time() - t0:.0f}s")
    return dt


def lightgbm_validation_split(X_train, tr_groups):
    """10% of train (grouped by street) held out only to decide when to stop."""
    gss = GroupShuffleSplit(n_splits=1, test_size=0.1, random_state=RANDOM_STATE)
    fit_pos, val_pos = next(gss.split(X_train, groups=tr_groups))
    return fit_pos, val_pos


def train_lightgbm(X_train, y_train, tr_groups, n_estimators=3000, early_stopping_rounds=50):
    """LightGBM with early stopping on the grouped validation split."""
    fit_pos, val_pos = lightgbm_validation_split(X_train, tr_groups)

    t0 = time.time()
    lgbm = lgb.LGBMRegressor(n_estimators=n_estimators, learning_rate=0.1, num_leaves=63,
                             random_state=RANDOM_STATE, n_jobs=-1, verbose=-1)
    lgbm.fit(X_train.iloc[fit_pos], y_train.iloc[fit_pos],
             eval_set=[(X_train.iloc[val_pos], y_train.iloc[val_pos])],
             eval_metric="rmse",
             callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)])
    print(f"LightGBM stopped at iteration {lgbm.best_iteration_} of {n_estimators}")
    return lgbm, fit_pos, val_pos


def train_svr(X_train_s, y_train, n_rows=30_000):
    """SVR on a 30,000-row sample of the scaled data (C and epsilon picked,
    not tuned). Training time grows roughly with the square of the row count."""
    fit_idx = X_train_s.sample(n_rows, random_state=0).index
    ys_fit = y_train.loc[fit_idx]

    t0 = time.time()
    svr = SVR(kernel="rbf", C=3, epsilon=0.1, gamma="scale", cache_size=2000)
    svr.fit(X_train_s.loc[fit_idx], ys_fit)
    print(f"SVR trained in {time.time() - t0:.0f}s | support vectors: {len(svr.support_)} of {n_rows}")
    return svr, fit_idx


def train_final_lightgbm(X_train, y_train, tr_groups, n_estimators=10000,
                         early_stopping_rounds=100, save_path=MODEL_PATH):
    """Final model: LightGBM trained to convergence, saved to models/."""
    fit_pos, val_pos = lightgbm_validation_split(X_train, tr_groups)

    t0 = time.time()
    lgbm2 = lgb.LGBMRegressor(n_estimators=n_estimators, learning_rate=0.1, num_leaves=63,
                              random_state=RANDOM_STATE, n_jobs=-1, verbose=-1)
    lgbm2.fit(X_train.iloc[fit_pos], y_train.iloc[fit_pos],
              eval_set=[(X_train.iloc[val_pos], y_train.iloc[val_pos])],
              eval_metric="rmse",
              callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)])
    print(f"LightGBM stopped at iteration {lgbm2.best_iteration_} of {n_estimators}")
    print(f"Trained in {time.time() - t0:.0f}s")

    save_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(lgbm2, save_path)
    print(f"Saved {save_path.name}")
    return lgbm2


def model_metadata(model, feature_order, holdout=None):
    """The record written next to the model: feature list, order, parameters.

    src/predictor.py and the app build their feature row from this file, so it
    has to be written by whatever trained the model.
    """
    return {
        "model": "LightGBM",
        "target": "log_price = np.log1p(price); invert predictions with np.expm1",
        "n_features": len(feature_order),
        "features": list(feature_order),
        "best_iteration": int(getattr(model, "best_iteration_", 0) or 0),
        "params": {
            "objective": "regression_l2",
            "learning_rate": model.get_params()["learning_rate"],
            "num_leaves": model.get_params()["num_leaves"],
            "n_estimators": model.get_params()["n_estimators"],
        },
        "holdout": holdout or {},
    }


def save_model_metadata(metadata, path=MODEL_METADATA_PATH):
    """Write models/model_metadata.json."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved {path.name} ({metadata['n_features']} features)")
    return path


def predict(model, X):
    """Predict prices in dollars from a feature table (target is log_price)."""
    return np.expm1(model.predict(X))


if __name__ == "__main__":
    from src.config import CLEAN_PARQUET, FEATURES_PARQUET
    from src.data import split_data
    from src.features import preprocess, save_processed

    df = pd.read_parquet(FEATURES_PARQUET)
    X_train, X_test, y_train, y_test, tr_groups, ppa_train, ppa_test = split_data(df)
    X_train, X_test, X_train_s, X_test_s, scaler = preprocess(X_train, X_test, y_train,
                                                              tr_groups, ppa_train)
    save_processed(X_train, X_test, X_train_s, X_test_s, y_train, y_test, scaler)

    histgb = train_hist_gradient_boosting(X_train, y_train)
    evaluate("HistGB", histgb, X_train, y_train, X_test, y_test, 100)

    dt = train_decision_tree(X_train, y_train)
    evaluate("DecisionTree", dt, X_train, y_train, X_test, y_test, 57)

    lgbm, _, _ = train_lightgbm(X_train, y_train, tr_groups)
    evaluate("LightGBM", lgbm, X_train, y_train, X_test, y_test, 150)

    final = train_final_lightgbm(X_train, y_train, tr_groups)
    evaluate("LightGBM (to convergence)", final, X_train, y_train, X_test, y_test, 558)
    print(results_table())
