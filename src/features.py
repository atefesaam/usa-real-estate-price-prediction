"""Feature engineering and preprocessing.

Refactored from notebooks/02_cleaning_feature_engineering.ipynb (feature
engineering cells) and notebooks/03_preprocessing.ipynb (median fills, target
encoding, one-hot encoding and scaling). Same column names, thresholds, seeds
and file names as the original notebook.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from src.config import (
    FEATURES_CSV,
    FEATURES_PARQUET,
    MAX_VALID_PREV_SOLD_DATE,
    REF_DATE,
    SCALER_PATH,
    TE_FOLDS,
    TE_SMOOTHING_M,
    X_TEST_PARQUET,
    X_TEST_SCALED_PARQUET,
    X_TRAIN_PARQUET,
    X_TRAIN_SCALED_PARQUET,
    Y_TEST_PARQUET,
    Y_TRAIN_PARQUET,
)

# US Census region from state
REGION_GROUPS = {
    "Northeast": ["Connecticut", "Maine", "Massachusetts", "New Hampshire", "Rhode Island",
                  "Vermont", "New Jersey", "New York", "Pennsylvania"],
    "Midwest":   ["Illinois", "Indiana", "Michigan", "Ohio", "Wisconsin", "Iowa", "Kansas",
                  "Minnesota", "Missouri", "Nebraska", "North Dakota", "South Dakota"],
    "South":     ["Delaware", "District of Columbia", "Florida", "Georgia", "Maryland",
                  "North Carolina", "South Carolina", "Virginia", "West Virginia", "Alabama",
                  "Kentucky", "Mississippi", "Tennessee", "Arkansas", "Louisiana", "Oklahoma", "Texas"],
    "West":      ["Arizona", "Colorado", "Idaho", "Montana", "Nevada", "New Mexico", "Utah",
                  "Wyoming", "Alaska", "California", "Hawaii", "Oregon", "Washington"],
    "Territory": ["Puerto Rico", "Virgin Islands", "Guam"],
}

HOUSE_COLS = ["bed", "bath", "house_size", "log_house_size",
              "total_rooms", "bed_bath_ratio", "sqft_per_bed"]
OTHER_NUM = ["acre_lot", "lot_sqft", "log_lot_sqft", "prev_sale_year",
             "prev_sale_month", "years_since_prev_sale",
             "city_listing_count", "zip_listing_count"]
FILL_COLS = HOUSE_COLS + OTHER_NUM

TE_COLS = ["state", "zip3", "zip_code", "city_state", "brokered_by"]


def add_log_and_ratio_features(df):
    """Log transforms, lot size in sq ft, ratios and totals."""
    df["log_price"] = np.log1p(df["price"])
    df["log_house_size"] = np.log1p(df["house_size"])

    # lot size in square feet (1 acre = 43,560 sq ft) and its log
    df["lot_sqft"] = df["acre_lot"] * 43560
    df["log_lot_sqft"] = np.log1p(df["lot_sqft"])

    # ratios and totals (NaN where an input is missing)
    df["price_per_sqft"] = df["price"] / df["house_size"]
    df["total_rooms"] = df["bed"] + df["bath"]
    df["bed_bath_ratio"] = df["bed"] / df["bath"]
    df["sqft_per_bed"] = df["house_size"] / df["bed"]

    # safety: no infinite values
    new_cols = ["log_price", "log_house_size", "lot_sqft", "log_lot_sqft",
                "price_per_sqft", "total_rooms", "bed_bath_ratio", "sqft_per_bed"]
    df[new_cols] = df[new_cols].replace([np.inf, -np.inf], np.nan)
    return df


def add_date_features(df):
    """Date features with a fixed reference date; bad dates become missing."""
    # dates after 2023 are treated as errors -> missing
    late_mask = df["prev_sold_date"] > MAX_VALID_PREV_SOLD_DATE
    df.loc[late_mask, "prev_sold_date"] = pd.NaT

    df["has_prev_sale"] = df["prev_sold_date"].notna().astype("int8")
    df["prev_sale_year"] = df["prev_sold_date"].dt.year.astype("Int64")
    df["prev_sale_month"] = df["prev_sold_date"].dt.month.astype("Int64")
    df["prev_sale_after_ref"] = (df["prev_sold_date"] >= REF_DATE).astype("int8")
    df["years_since_prev_sale"] = (((REF_DATE - df["prev_sold_date"]).dt.days / 365.25)
                                   .clip(lower=0).round(2))

    # clip price_per_sqft at its 0.1% and 99.9% values
    lo, hi = df["price_per_sqft"].quantile([0.001, 0.999])
    df["price_per_sqft"] = df["price_per_sqft"].clip(lo, hi).round(2)
    return df


def add_location_features(df):
    """Census region, 3-digit zip, and listing counts per area."""
    region_map = {s: r for r, states in REGION_GROUPS.items() for s in states}
    df["region"] = df["state"].map(region_map).fillna("Unknown")
    df["is_territory"] = (df["region"] == "Territory").astype("int8")

    # first 3 digits of the zip code (a coarser area than the full zip)
    df["zip3"] = df["zip_code"].str[:3]

    # how many listings each area has in this dataset
    df["state_listing_count"] = df.groupby("state")["state"].transform("size")
    df["city_listing_count"] = df.groupby(["city", "state"])["city"].transform("size")
    df.loc[df["city"] == "Unknown", "city_listing_count"] = np.nan
    df["zip_listing_count"] = df["zip_code"].map(df["zip_code"].value_counts())
    return df


def add_area_price_features(df):
    """Typical price per area and how each listing compares to it."""
    df["state_median_price"] = df.groupby("state")["price"].transform("median")
    df["zip3_median_price"] = df.groupby("zip3")["price"].transform("median")

    g = df.groupby(["city", "state"])["price"]
    df["city_median_price"] = g.transform("median").where(g.transform("count") >= 5)
    df.loc[df["city"] == "Unknown", "city_median_price"] = np.nan

    # 1.0 = typical for the area
    df["price_vs_state"] = (df["price"] / df["state_median_price"]).round(3)
    df["price_vs_zip3"] = (df["price"] / df["zip3_median_price"]).round(3)
    return df


def engineer_features(df):
    """Run the full feature-engineering pipeline on the cleaned dataframe."""
    df = add_log_and_ratio_features(df)
    df = add_date_features(df)
    df = add_location_features(df)
    df = add_area_price_features(df)
    print("Feature table shape:", df.shape)
    return df


def save_features(df):
    """Save the feature table (same file names as the notebook)."""
    FEATURES_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(FEATURES_CSV, index=False)
    print(f"Saved {FEATURES_CSV.name}")
    try:
        df.to_parquet(FEATURES_PARQUET, index=False)
        print(f"Saved {FEATURES_PARQUET.name}")
    except Exception as e:
        print("Parquet not saved:", type(e).__name__)


def fill_missing(X_train, X_test):
    """Fill remaining gaps: land rows get 0 house details, the rest get the
    TRAIN medians. Also adds the no_house_info flag and casts bools to 0/1."""
    # nullable ints -> plain floats (so a median like 5.5 can be stored)
    for X in (X_train, X_test):
        X[["prev_sale_year", "prev_sale_month"]] = \
            X[["prev_sale_year", "prev_sale_month"]].astype("float64")

    # medians from TRAIN rows only (known values only)
    medians = X_train[FILL_COLS].median()

    # flag houses (not land) that still have no house details
    for X in (X_train, X_test):
        X["no_house_info"] = (~X["is_land"] & X["house_size"].isna()).astype("int8")

    # land rows: 0 beds / 0 baths / 0 sq ft; everything else missing: train median
    for X in (X_train, X_test):
        X.loc[X["is_land"], HOUSE_COLS] = 0
        X[FILL_COLS] = X[FILL_COLS].fillna(medians)

    # booleans -> 0/1 integers
    bool_cols = X_train.select_dtypes("bool").columns.tolist()
    X_train[bool_cols] = X_train[bool_cols].astype("int8")
    X_test[bool_cols] = X_test[bool_cols].astype("int8")
    return X_train, X_test


def _smooth_mean(cat_fit, y_fit, cat_apply, prior, m=TE_SMOOTHING_M):
    """Smoothed-mean target encoding: (sum + m * prior) / (n + m)."""
    stats = y_fit.groupby(cat_fit).agg(["sum", "count"])
    s = cat_apply.map(stats["sum"]).fillna(0)
    n = cat_apply.map(stats["count"]).fillna(0)
    return ((s + m * prior) / (n + m)).to_numpy()


def encode_categories(X_train, X_test, y_train, tr_groups):
    """Target encoding (out-of-fold for train, full train for test) plus
    one-hot for the small categories."""
    # clean the category columns (missing -> "Unknown", city+state combined)
    for X in (X_train, X_test):
        X["city_state"] = X["city"].astype("string") + ", " + X["state"].astype("string")
        X["brokered_by"] = X["brokered_by"].astype("string").fillna("Unknown")
        for c in ["zip_code", "zip3"]:
            X[c] = X[c].fillna("Unknown")

    gkf = GroupKFold(n_splits=TE_FOLDS)
    for c in TE_COLS:
        col_tr = X_train[c].astype(object)
        oof = np.full(len(X_train), np.nan)
        for fit_pos, val_pos in gkf.split(X_train, groups=tr_groups):
            y_fit = y_train.iloc[fit_pos]
            oof[val_pos] = _smooth_mean(col_tr.iloc[fit_pos], y_fit,
                                        col_tr.iloc[val_pos], y_fit.mean())
        X_train[c + "_te"] = oof
        X_test[c + "_te"] = _smooth_mean(col_tr, y_train, X_test[c].astype(object),
                                         y_train.mean())
        print("encoded:", c)

    # one-hot for the small categories, then drop the original text columns
    X_train = pd.get_dummies(X_train, columns=["status", "region"], dtype="int8")
    X_test = pd.get_dummies(X_test, columns=["status", "region"], dtype="int8")
    X_train = X_train.drop(columns=TE_COLS + ["city"])
    X_test = X_test.drop(columns=TE_COLS + ["city"])
    X_test = X_test.reindex(columns=X_train.columns, fill_value=0)  # same columns/order
    return X_train, X_test


def scale_features(X_train, X_test):
    """Standardize the non-binary columns (scaler fit on TRAIN only)."""
    bin_cols = [c for c in X_train.columns if X_train[c].nunique() <= 2]
    scale_cols = [c for c in X_train.columns if c not in bin_cols]

    scaler = StandardScaler().fit(X_train[scale_cols])
    X_train_s = X_train.copy()
    X_test_s = X_test.copy()
    X_train_s[scale_cols] = scaler.transform(X_train[scale_cols]).astype("float32")
    X_test_s[scale_cols] = scaler.transform(X_test[scale_cols]).astype("float32")
    return X_train_s, X_test_s, scaler


def preprocess(X_train, X_test, y_train, tr_groups):
    """Full preprocessing: fills, encodings and scaling.

    Returns X_train, X_test, X_train_s, X_test_s, scaler.
    """
    X_train, X_test = fill_missing(X_train, X_test)
    X_train, X_test = encode_categories(X_train, X_test, y_train, tr_groups)
    X_train_s, X_test_s, scaler = scale_features(X_train, X_test)
    print("\nShapes:", X_train.shape, X_test.shape)
    return X_train, X_test, X_train_s, X_test_s, scaler


def save_processed(X_train, X_test, X_train_s, X_test_s, y_train, y_test, scaler):
    """Save the model-ready tables and the scaler (same names as the notebook)."""
    X_TRAIN_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    X_train.to_parquet(X_TRAIN_PARQUET)
    X_test.to_parquet(X_TEST_PARQUET)
    X_train_s.to_parquet(X_TRAIN_SCALED_PARQUET)
    X_test_s.to_parquet(X_TEST_SCALED_PARQUET)
    y_train.to_frame("log_price").to_parquet(Y_TRAIN_PARQUET)
    y_test.to_frame("log_price").to_parquet(Y_TEST_PARQUET)
    joblib.dump(scaler, SCALER_PATH)
    print("Saved 6 parquet files + scaler.joblib")


if __name__ == "__main__":
    from src.config import CLEAN_PARQUET as CLEAN_PATH

    cleaned = pd.read_parquet(CLEAN_PATH)
    featured = engineer_features(cleaned)
    save_features(featured)
