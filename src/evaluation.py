"""Evaluation: metrics, error analysis and plots.

Refactored from the evaluation cells of notebooks/04_modeling_evaluation.ipynb.
Builds the test-set error table, prints the overall / per-band / per-segment
metrics and saves the evaluation figure (predicted vs actual, residuals, bias
by price band) to reports/figures/lgbm_evaluation.png.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.config import EVALUATION_FIGURE

PRICE_BINS = [0, 100_000, 200_000, 350_000, 600_000, 1_000_000, np.inf]
PRICE_BAND_LABELS = ["<100k", "100-200k", "200-350k", "350-600k", "600k-1M", "1M+"]


def build_error_table(model, X_test, y_test, df):
    """Predictions and per-row errors on the test set."""
    pred_log = model.predict(X_test)
    true_log = y_test.to_numpy()
    true_p, pred_p = np.expm1(true_log), np.expm1(pred_log)

    ev = pd.DataFrame({"true": true_p, "pred": pred_p}, index=X_test.index)
    ev["res_log"] = true_log - pred_log
    ev["pct_err"] = (ev["pred"] - ev["true"]) / ev["true"] * 100  # + means over-predicted
    ev["ape"] = ev["pct_err"].abs()
    ev["is_land"] = X_test["is_land"].astype(int)
    ev["status"] = (X_test[["status_for_sale", "status_ready_to_build", "status_sold"]]
                    .idxmax(axis=1).str.replace("status_", "", regex=False))
    ev["state"] = df.loc[X_test.index, "state"]
    ev["acre_lot"] = X_test["acre_lot"]
    ev["house_size"] = X_test["house_size"]
    return ev, true_log, pred_log


def print_overall_metrics(ev, true_log, pred_log):
    """Overall metrics in log units and in dollars."""
    true_p, pred_p = ev["true"], ev["pred"]
    print(f"=== Overall ({len(ev):,} test rows) ===")
    print(f"log-R2 {r2_score(true_log, pred_log):.3f} | log-RMSE {np.sqrt(mean_squared_error(true_log, pred_log)):.3f}"
          f" | log-MAE {mean_absolute_error(true_log, pred_log):.3f}")
    print(f"$ MAE {mean_absolute_error(true_p, pred_p):,.0f} | $ RMSE {np.sqrt(mean_squared_error(true_p, pred_p)):,.0f}"
          f" | $ R2 {r2_score(true_p, pred_p):.3f}")
    print(f"median % error {ev['ape'].median():.1f}%")
    for t in (10, 20, 30, 50):
        print(f"  within ±{t}%: {(ev['ape'] <= t).mean() * 100:.1f}% of listings")
    print(f"Bias: mean log residual {ev['res_log'].mean():+.4f} | "
          f"median signed % error {ev['pct_err'].median():+.1f}%\n")


def errors_by_price_band(ev):
    """Errors by actual price band."""
    ev["band"] = pd.cut(ev["true"], bins=PRICE_BINS, labels=PRICE_BAND_LABELS)
    band = (ev.groupby("band", observed=True)
              .agg(rows=("ape", "size"), median_ape=("ape", "median"),
                   median_signed=("pct_err", "median"))
              .round(1))
    print("=== By actual price band ===")
    print(band, "\n")
    return band


def errors_by_listing_type(ev):
    """Errors by land/house and listing status."""
    seg = (ev.groupby(["is_land", "status"])
             .agg(rows=("ape", "size"), median_ape=("ape", "median"),
                  within_20=("ape", lambda s: (s <= 20).mean() * 100),
                  median_signed=("pct_err", "median"))
             .round(1))
    print("=== By listing type ===")
    print(seg, "\n")
    return seg


def errors_by_state(ev, min_rows=3000):
    """Best and worst states by median % error (states with enough test rows)."""
    st = (ev.groupby("state").agg(rows=("ape", "size"), median_ape=("ape", "median"))
            .query("rows >= @min_rows").sort_values("median_ape").round(1))
    print("=== 5 best and 5 worst states (median % error) ===")
    print(st.head(5))
    print(st.tail(5), "\n")
    return st


def biggest_misses(ev, X_test, n=8):
    """The n biggest misses by absolute log residual."""
    idx = ev["res_log"].abs().sort_values(ascending=False).index[:n]
    worst = (ev.loc[idx, ["true", "pred", "status", "is_land"]]
               .join(X_test[["bed", "bath", "house_size", "acre_lot"]]))
    print(f"=== {n} biggest misses ===")
    print(worst.round(1), "\n")
    return worst


def plot_evaluation(true_log, pred_log, ev, band, save_path=EVALUATION_FIGURE):
    """Predicted vs actual, residuals, and bias by actual price band."""
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    ax[0].hexbin(true_log, pred_log, gridsize=60, bins="log", mincnt=1, cmap="viridis")
    lim = [true_log.min(), true_log.max()]
    ax[0].plot(lim, lim, "r--", lw=1)
    ax[0].set(xlabel="actual log_price", ylabel="predicted log_price", title="Predicted vs actual")
    ax[1].hist(ev["res_log"], bins=100, range=(-3, 3), color="steelblue")
    ax[1].axvline(0, color="r", ls="--")
    ax[1].set(xlabel="actual - predicted (log)", title="Residuals")
    ax[2].bar(band.index.astype(str), band["median_signed"], color="slateblue")
    ax[2].axhline(0, color="r", ls="--")
    ax[2].set(ylabel="median signed % error", title="Bias by actual price band")
    plt.setp(ax[2].get_xticklabels(), rotation=30)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=120)
    print(f"Saved {save_path.name}")
    return fig


def cheap_listing_analysis(ev):
    """How much do very cheap listings hurt the score? (Diagnosis only; the
    honest score stays the all-rows one.)"""
    tl, pl = np.log1p(ev["true"]), np.log1p(ev["pred"])

    cheap = ev["true"] < 5000
    print(f"Test rows priced under $5,000: {cheap.sum()} ({cheap.mean()*100:.2f}%)"
          f" | land: {int(ev.loc[cheap, 'is_land'].sum())}")
    odd = (ev["is_land"] == 0) & (ev["true"] < 10_000) & (ev["house_size"] >= 800)
    print("Houses (800+ sq ft) priced under $10,000:", int(odd.sum()), "(rough cutoffs)\n")

    for name, m in [("All test rows", ev["true"] > 0),
                    ("Excluding < $5,000", ev["true"] >= 5000),
                    ("Excluding both groups", (ev["true"] >= 5000) & ~odd)]:
        print(f"{name:<22} rows {m.sum():>7,} | log-R2 {r2_score(tl[m], pl[m]):.3f}"
              f" | median % error {ev.loc[m, 'ape'].median():.1f}%")

    # bias grouped by PREDICTED price (the fairer check)
    ev["pband"] = pd.cut(ev["pred"], bins=PRICE_BINS, labels=PRICE_BAND_LABELS)
    print("\nBy predicted price band:")
    print(ev.groupby("pband", observed=True)
            .agg(rows=("ape", "size"), median_ape=("ape", "median"),
                 median_signed=("pct_err", "median")).round(1))

    # land error by lot size
    land = ev[ev["is_land"] == 1].copy()
    land["lot_band"] = pd.cut(land["acre_lot"], [-0.01, 0.25, 1, 5, 50, np.inf],
                              labels=["<=0.25", "0.25-1", "1-5", "5-50", "50+"])
    print("\nLand rows by lot size (acres):")
    print(land.groupby("lot_band", observed=True)
              .agg(rows=("ape", "size"), median_ape=("ape", "median"),
                   median_signed=("pct_err", "median")).round(1))


def evaluate_model(model, X_test, y_test, df, save_path=EVALUATION_FIGURE):
    """Full evaluation: error table, metrics, segments and the figure."""
    ev, true_log, pred_log = build_error_table(model, X_test, y_test, df)
    print_overall_metrics(ev, true_log, pred_log)
    band = errors_by_price_band(ev)
    errors_by_listing_type(ev)
    errors_by_state(ev)
    biggest_misses(ev, X_test)
    plot_evaluation(true_log, pred_log, ev, band, save_path)
    cheap_listing_analysis(ev)
    return ev


if __name__ == "__main__":
    import joblib

    from src.config import (
        FEATURES_PARQUET,
        MODEL_PATH,
        X_TEST_PARQUET,
        Y_TEST_PARQUET,
    )

    model = joblib.load(MODEL_PATH)
    X_test = pd.read_parquet(X_TEST_PARQUET)
    y_test = pd.read_parquet(Y_TEST_PARQUET)["log_price"]
    df = pd.read_parquet(FEATURES_PARQUET)
    evaluate_model(model, X_test, y_test, df)
