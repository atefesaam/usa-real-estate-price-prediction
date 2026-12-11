"""Load the raw realtor data, clean it, and produce the X/y train/test split.

Refactored from the cleaning cells of notebooks/02_cleaning_feature_engineering.ipynb
and the split cell of notebooks/03_preprocessing.ipynb. Same column names,
thresholds, seeds and file names as the original notebook.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src.config import (
    BATH_MAX,
    BED_MAX,
    CAP_QUANTILE,
    CLEAN_CSV,
    CLEAN_PARQUET,
    HIER_MIN_N,
    HOUSE_SIZE_MAX,
    HOUSE_SIZE_MIN,
    PRICE_MAX,
    PRICE_MIN,
    RANDOM_STATE,
    RAW_CSV,
    TEST_SIZE,
    TARGET,
)

CORE_HOUSE_COLS = ["bed", "bath", "house_size"]
NUM_COLS = ["price", "bed", "bath", "acre_lot", "house_size"]
CAP_COLS = ["price", "bed", "bath", "house_size", "acre_lot"]

# Columns built from price. They are excluded from the model inputs; the area
# benchmarks get rebuilt from train rows later (see src/features.py).
LEAK_COLS = [
    "price",
    "log_price",
    "price_per_sqft",
    "price_vs_state",
    "price_vs_zip3",
    "state_median_price",
    "zip3_median_price",
    "city_median_price",
]


def load_raw_data(path=RAW_CSV):
    """Load the raw Kaggle CSV (realtor-data.csv)."""
    df = pd.read_csv(path)
    print("Shape:", df.shape)
    return df


def fix_dtypes(df):
    """Fix column types: nullable int IDs, 5-digit zip text, dates, tidy text."""
    for col in ["brokered_by", "street"]:
        df[col] = df[col].round().astype("Int64")

    # zip code: 5-digit text with leading zeros
    df["zip_code"] = df["zip_code"].round().astype("Int64").astype("string").str.zfill(5)

    # previous sold date: text -> datetime (unparseable values become NaT)
    df["prev_sold_date"] = pd.to_datetime(df["prev_sold_date"], errors="coerce")

    # text columns: strip spaces and collapse repeated spaces
    for col in ["status", "city", "state"]:
        df[col] = (df[col].astype("string")
                          .str.strip()
                          .str.replace(r"\s+", " ", regex=True))
    df["status"] = df["status"].str.lower()
    return df


def fix_states(df):
    """Fix the mislabeled Cedartown row and fill missing states from zip code."""
    # the Cedartown row (zip 30125 is in Georgia)
    mask = (df["state"] == "New Brunswick") & (df["city"] == "Cedartown")
    df.loc[mask, "state"] = "Georgia"

    # zip -> state map using only zips that belong to exactly one state
    known = df.dropna(subset=["state", "zip_code"])
    pairs = known[["zip_code", "state"]].drop_duplicates()
    pairs = pairs[~pairs["zip_code"].duplicated(keep=False)]
    zip_map = pairs.set_index("zip_code")["state"]

    miss = df["state"].isna() & df["zip_code"].notna()
    df.loc[miss, "state"] = df.loc[miss, "zip_code"].map(zip_map)
    return df


def flag_invalid_values(df):
    """Impossible values become missing (they get filled or stay missing later)."""
    df.loc[df["price"] < PRICE_MIN, "price"] = np.nan
    df.loc[df["price"] > PRICE_MAX, "price"] = np.nan
    df.loc[df["bed"] > BED_MAX, "bed"] = np.nan
    df.loc[df["bath"] > BATH_MAX, "bath"] = np.nan
    df.loc[df["house_size"] < HOUSE_SIZE_MIN, "house_size"] = np.nan
    df.loc[df["house_size"] > HOUSE_SIZE_MAX, "house_size"] = np.nan
    return df


def flag_land(df):
    """Flag likely vacant land: no house details but a lot size."""
    all_missing = df[CORE_HOUSE_COLS].isna().all(axis=1)
    df["is_land"] = all_missing & (df["acre_lot"] > 0)
    return df


def hier_fill(data, col, levels, min_n=HIER_MIN_N):
    """Fill missing values with group medians, from fine to coarse groups.

    Medians come only from the original known values; a group is used only
    when it has at least ``min_n`` known values.
    """
    known = data[col]
    out = known.copy()
    for keys in levels:
        grp = [data[k] for k in keys]
        med = known.groupby(grp).transform("median")
        cnt = known.groupby(grp).transform("count")
        use = out.isna() & (cnt >= min_n)
        out[use] = med[use]
    return out


def fill_house_columns(df):
    """Hierarchical median fills for bed / bath / house_size on house rows."""
    core = CORE_HOUSE_COLS
    mask = ~df["is_land"] & df[core].notna().any(axis=1)

    sub = df.loc[mask, ["zip_code", "city", "state"] + core].copy()

    # flags: which values are about to be filled
    for col in core:
        df[col + "_imputed"] = False
        df.loc[mask, col + "_imputed"] = sub[col].isna()

    # bed first (whole numbers)
    sub["bed"] = hier_fill(sub, "bed", [["zip_code"], ["city", "state"], ["state"]]).round()

    # bath and house_size use bed as an extra grouping key
    levels = [["zip_code", "bed"], ["zip_code"], ["city", "state"], ["state"]]
    sub["bath"] = (hier_fill(sub, "bath", levels) * 2).round() / 2  # nearest 0.5
    sub["house_size"] = hier_fill(sub, "house_size", levels).round()

    df.loc[mask, core] = sub[core]
    return df


def fill_acre_lot(df):
    """Hierarchical median fill for acre_lot on house (non-land) rows."""
    house_idx = ~df["is_land"]
    sub = df.loc[house_idx, ["zip_code", "city", "state", "acre_lot"]].copy()

    df["acre_lot_imputed"] = False
    df.loc[house_idx, "acre_lot_imputed"] = sub["acre_lot"].isna()

    sub["acre_lot"] = hier_fill(sub, "acre_lot",
                                [["zip_code"], ["city", "state"], ["state"]]).round(2)
    df.loc[house_idx, "acre_lot"] = sub["acre_lot"]
    return df


def label_unknown_locations(df):
    """Label missing location text as 'Unknown' (no rows removed)."""
    for col in ["state", "city"]:
        df[col] = df[col].fillna("Unknown")
    return df


def cap_outliers(df, quantile=CAP_QUANTILE):
    """Cap the numeric columns at their upper quantile value."""
    for col in CAP_COLS:
        cap = df[col].quantile(quantile)
        if col == "bed":
            cap = round(cap)               # whole bedrooms
        elif col == "bath":
            cap = round(cap * 2) / 2       # nearest half bath
        df[col] = df[col].clip(upper=cap)
    return df


def drop_duplicates(df):
    """Drop exact duplicate rows (keeps the first copy of each)."""
    return df.drop_duplicates().reset_index(drop=True)


def clean_data(df):
    """Run the full cleaning pipeline and return the cleaned dataframe."""
    df = fix_dtypes(df)
    df = fix_states(df)
    df = flag_invalid_values(df)
    df = flag_land(df)
    df = fill_house_columns(df)
    df = fill_acre_lot(df)
    df = label_unknown_locations(df)
    df = cap_outliers(df)
    df["house_size"] = df["house_size"].round()  # tidy: whole square feet
    df = drop_duplicates(df)
    print("Cleaned shape:", df.shape)
    return df


def save_clean(df):
    """Save the cleaned data (same file names as the notebook)."""
    CLEAN_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEAN_CSV, index=False)
    print(f"Saved {CLEAN_CSV.name}")
    try:
        df.to_parquet(CLEAN_PARQUET, index=False)
        print(f"Saved {CLEAN_PARQUET.name}")
    except Exception as e:
        print("Parquet not saved (install pyarrow to enable):", type(e).__name__)


def log_price_per_acre(df):
    """log1p(price / acre_lot) per row.

    The target of the zip-level price-per-acre encoding (the 40th feature). It
    is price-derived, so it never becomes a model input: it is only the value
    the encoding averages, and that average is built out-of-fold exactly like
    the other target encodings. Infinite values (acre_lot of 0) become missing.
    """
    ppa = np.log1p(df["price"] / df["acre_lot"])
    return ppa.replace([np.inf, -np.inf], np.nan)


def split_data(df):
    """80/20 train/test split that keeps each street on one side only.

    Returns X_train, X_test, y_train, y_test, tr_groups (street group id per
    train row, reused by the target encoding and the LightGBM early-stopping
    split), ppa_train and ppa_test (log price per acre per row, the target the
    zip-level encoding is built from).
    """
    # modeling table: only rows with a known price (df itself is untouched)
    model_df = df[df["price"].notna()].copy()
    print("Rows with price:", len(model_df), "| excluded:", len(df) - len(model_df))

    # group id = street; a row with no street is its own group
    groups = model_df["street"].to_numpy(dtype="float64", na_value=np.nan)
    na = np.isnan(groups)
    groups[na] = -np.arange(1, na.sum() + 1)

    gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    tr_pos, te_pos = next(gss.split(model_df, groups=groups))
    train_idx, test_idx = model_df.index[tr_pos], model_df.index[te_pos]

    X_train = model_df.loc[train_idx].drop(columns=LEAK_COLS)
    X_test = model_df.loc[test_idx].drop(columns=LEAK_COLS)
    y_train = model_df.loc[train_idx, TARGET]
    y_test = model_df.loc[test_idx, TARGET]

    # street groups for the train rows (street is dropped from X below)
    tr_groups = model_df.loc[train_idx, "street"].to_numpy(dtype="float64", na_value=np.nan)
    na = np.isnan(tr_groups)
    tr_groups[na] = -np.arange(1, na.sum() + 1)

    # log price per acre, before street and the raw date are dropped
    ppa = log_price_per_acre(model_df)
    ppa_train, ppa_test = ppa.loc[train_idx], ppa.loc[test_idx]

    # drop street (an ID) and the raw date (we already have date features)
    X_train = X_train.drop(columns=["street", "prev_sold_date"])
    X_test = X_test.drop(columns=["street", "prev_sold_date"])

    print("\nX_train:", X_train.shape, "| X_test:", X_test.shape)
    print("y_train:", y_train.shape, "| y_test:", y_test.shape)
    print("log price per acre: mean", round(ppa_train.mean(), 3),
          "| known on", int(ppa_train.notna().sum()), "of", len(ppa_train), "train rows")
    return X_train, X_test, y_train, y_test, tr_groups, ppa_train, ppa_test


if __name__ == "__main__":
    raw = load_raw_data()
    clean = clean_data(raw)
    save_clean(clean)
