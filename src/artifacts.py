"""Rebuild the inference artifact bundle the app loads.

`src/predictor.py` and the Streamlit app do not read the training data: they
load `ml_artifacts/inference_artifacts.joblib` (the encoding tables, medians,
caps and constants extracted from the training data) and
`ml_artifacts/inference_metadata.json` (the same facts in readable form).

This module regenerates both from the tables the pipeline already produces, so
the bundle always matches the shipped model - including `zip_ppa_te`, the
40th feature. Nothing here touches the raw CSV: it needs the cleaned table, the
pre-fill training matrix, the train target and the train log price per acre.

Run it after `src.data.split_data` / `src.features.preprocess`, or from the
export cell of `notebooks/final_modeling_evaluation.ipynb`, or standalone:

    python -m src.artifacts
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import (
    ARTIFACTS_PATH,
    BATH_MAX,
    BED_MAX,
    CAP_QUANTILE,
    HIER_MIN_N,
    HOUSE_SIZE_MAX,
    HOUSE_SIZE_MIN,
    MAX_VALID_PREV_SOLD_DATE,
    METADATA_PATH,
    MODEL_METADATA_PATH,
    REF_DATE,
    TE_SMOOTHING_M,
    ZIP_PPA_FEATURE,
    ZIP_PPA_KEY,
)
from src.features import FILL_COLS, HOUSE_COLS, OTHER_NUM, REGION_GROUPS, TE_COLS

SQFT_PER_ACRE = 43560
ROUNDING = {"bed": "int", "bath": "half", "house_size": "int", "acre_lot": "2dp"}


# --------------------------------------------------------------------------- #
# tables
# --------------------------------------------------------------------------- #
def _encoding_table(keys: pd.Series, values: pd.Series, prior: float,
                    m: float = TE_SMOOTHING_M) -> dict:
    """Smoothed mean of ``values`` per key: (sum + m * prior) / (n + m)."""
    stats = values.groupby(keys).agg(["sum", "count"])
    enc = (stats["sum"] + m * prior) / (stats["count"] + m)
    return enc.to_dict()


def encoding_keys(X: pd.DataFrame) -> dict[str, pd.Series]:
    """The six key columns, normalised exactly the way preprocessing does it."""
    return {
        "state": X["state"].astype("string").fillna("Unknown").astype(object),
        "zip3": X["zip3"].astype("string").fillna("Unknown").astype(object),
        "zip_code": X["zip_code"].astype("string").fillna("Unknown").astype(object),
        "city_state": (X["city"].astype("string") + ", " + X["state"].astype("string")).astype(object),
        "brokered_by": X["brokered_by"].astype("string").fillna("Unknown").astype(object),
    }


def build_target_encodings(X_train: pd.DataFrame, y_train: pd.Series,
                           ppa_train: pd.Series) -> tuple[dict, float, float]:
    """The six full-train encoding tables (the five categories plus zip_ppa)."""
    prior = float(y_train.mean())
    keys = encoding_keys(X_train)
    tables = {c: _encoding_table(keys[c], y_train, prior) for c in TE_COLS}

    ppa = ppa_train.astype("float64")
    ppa_prior = float(ppa.mean())
    tables["zip_ppa"] = _encoding_table(keys[ZIP_PPA_KEY], ppa, ppa_prior)
    return tables, prior, ppa_prior


def build_listing_counts(X_train: pd.DataFrame) -> dict:
    """How many listings each area has, taken from the pre-split feature table."""
    state = X_train.groupby("state")["state_listing_count"].first()
    city = (X_train.dropna(subset=["city_listing_count"])
                  .groupby(["city", "state"])["city_listing_count"].first())
    zip_code = (X_train.dropna(subset=["zip_listing_count"])
                      .groupby(ZIP_PPA_KEY)["zip_listing_count"].first())
    return {
        "state": {k: int(v) for k, v in state.items()},
        "city_state": {k: int(v) for k, v in city.items()},
        "zip_code": {k: int(v) for k, v in zip_code.items()},
    }


def _median_table(frame: pd.DataFrame, col: str, keys: list[str],
                  min_n: int = HIER_MIN_N) -> dict:
    sub = frame[[col] + keys].dropna(subset=[col])
    g = sub.groupby(keys)[col].agg(["median", "count"])
    g = g[g["count"] >= min_n]
    return g["median"].to_dict()


def build_hier_imputation(clean_df: pd.DataFrame) -> dict:
    """Group medians used to fill bed / bath / house_size / acre_lot.

    Built from the rows whose value was *known*, which in the cleaned table
    means the matching ``*_imputed`` flag is False. Grouping keys use the
    cleaned columns, so bath and house_size key on the already-filled bed, the
    same order the cleaning step fills them in.
    """
    house_rows = clean_df[~clean_df["is_land"]]
    spec = {
        "bed": ([["zip_code"], ["city", "state"], ["state"]], "bed_imputed"),
        "bath": ([["zip_code", "bed"], ["zip_code"], ["city", "state"], ["state"]], "bath_imputed"),
        "house_size": ([["zip_code", "bed"], ["zip_code"], ["city", "state"], ["state"]], "house_size_imputed"),
        "acre_lot": ([["zip_code"], ["city", "state"], ["state"]], "acre_lot_imputed"),
    }
    out = {}
    for col, (levels, flag) in spec.items():
        known = house_rows[~house_rows[flag].astype(bool)]
        tables = {"_".join(k): _median_table(known, col, k) for k in levels}
        out[col] = {"levels": levels, "tables": tables, "rounding": ROUNDING[col]}
    return out


def build_constants(clean_df: pd.DataFrame, caps: dict | None = None) -> dict:
    """The scalar facts inference needs: caps, rules, region map, vocabularies."""
    if caps is None:
        # the cleaned table is already capped at these values, so the 0.999
        # quantile of a capped column is the cap itself
        caps = {}
        for col in ["price", "bed", "bath", "house_size", "acre_lot"]:
            cap = float(clean_df[col].quantile(CAP_QUANTILE))
            if col == "bed":
                cap = round(cap)
            elif col == "bath":
                cap = round(cap * 2) / 2
            caps[col] = cap
    upper_caps = {
        "price": float(caps["price"]),
        "bed": float(caps["bed"]),
        "bath": float(caps["bath"]),
        "house_size_clip": float(caps["house_size"]),
        "house_size": float(round(caps["house_size"])),
        "acre_lot": float(caps["acre_lot"]),
    }

    region_map = {s: r for r, states in REGION_GROUPS.items() for s in states}
    states = clean_df["state"].dropna().astype(str)
    return {
        "ref_date": str(REF_DATE.date()),
        "max_valid_prev_sold_date": MAX_VALID_PREV_SOLD_DATE,
        "sqft_per_acre": SQFT_PER_ACRE,
        "upper_caps": upper_caps,
        "invalid_rules": {"bed_max": BED_MAX, "bath_max": BATH_MAX,
                          "house_size_min": HOUSE_SIZE_MIN,
                          "house_size_max": HOUSE_SIZE_MAX},
        "region_groups": REGION_GROUPS,
        "region_map": region_map,
        "status_values": sorted(clean_df["status"].dropna().astype(str).unique().tolist()),
        "region_values": sorted(set(REGION_GROUPS) | {"Unknown"}),
        "known_states": sorted(s for s in states.unique() if s != "Unknown"),
        "state_fix": {"bad_state": "New Brunswick", "city": "Cedartown",
                      "fixed_state": "Georgia"},
    }


# --------------------------------------------------------------------------- #
# bundle
# --------------------------------------------------------------------------- #
def _feature_order(X_train_prefill: pd.DataFrame,
                   feature_order: list[str] | None) -> list[str]:
    """The feature list the bundle records: the model's own, when it is known."""
    if feature_order is not None:
        return list(feature_order)
    path = Path(MODEL_METADATA_PATH)
    if path.is_file():
        order = json.loads(path.read_text(encoding="utf-8")).get("features")
        if order:
            return list(order)
    cols = list(X_train_prefill.columns)
    if ZIP_PPA_FEATURE not in cols:
        cols.append(ZIP_PPA_FEATURE)   # preprocessing always adds it
    return cols


def build_inference_artifacts(clean_df: pd.DataFrame, X_train_prefill: pd.DataFrame,
                              y_train: pd.Series, ppa_train: pd.Series,
                              feature_order: list[str] | None = None,
                              caps: dict | None = None) -> dict:
    """Assemble the whole bundle. X_train_prefill is the training matrix *before*
    the median fill, so the medians it records are the ones the fill used."""
    medians = X_train_prefill[FILL_COLS].copy()
    for c in ("prev_sale_year", "prev_sale_month"):
        medians[c] = medians[c].astype("float64")
    medians = medians.median()

    encodings, prior, ppa_prior = build_target_encodings(X_train_prefill, y_train, ppa_train)
    listing_counts = build_listing_counts(X_train_prefill)

    bundle = {
        "feature_order": _feature_order(X_train_prefill, feature_order),
        "house_cols": list(HOUSE_COLS),
        "other_num_cols": list(OTHER_NUM),
        "fill_cols": list(FILL_COLS),
        "global_prior": prior,
        "zip_ppa_prior": ppa_prior,
        "te_smoothing_m": TE_SMOOTHING_M,
        "target_encodings": encodings,
        "train_medians": {k: float(v) for k, v in medians.items()},
        "state_listing_median_fallback": float(np.median(list(listing_counts["state"].values()))),
        "listing_counts": listing_counts,
        "hier_imputation": build_hier_imputation(clean_df),
        "hier_min_n": HIER_MIN_N,
        "constants": build_constants(clean_df, caps),
    }
    return bundle


def _table_sizes(bundle: dict) -> dict:
    return {
        "target_encodings": {k: len(v) for k, v in bundle["target_encodings"].items()},
        "listing_counts": {k: len(v) for k, v in bundle["listing_counts"].items()},
        "hier_imputation": {c: {t: len(v) for t, v in info["tables"].items()}
                            for c, info in bundle["hier_imputation"].items()},
    }


def save_inference_artifacts(bundle: dict, artifacts_path=ARTIFACTS_PATH,
                             metadata_path=METADATA_PATH,
                             source_notebook: str = "final_modeling_evaluation.ipynb",
                             training_rows: int | None = None) -> tuple[Path, Path]:
    """Write the joblib bundle and the readable metadata JSON side by side."""
    artifacts_path, metadata_path = Path(artifacts_path), Path(metadata_path)
    artifacts_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, artifacts_path)

    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "artifact_file": f"{artifacts_path.parent.name}/{artifacts_path.name}",
        "artifact_size_bytes": artifacts_path.stat().st_size,
        "source_notebook": source_notebook,
        "model_file": "model_lightgbm.joblib",
        "uses_scaler_joblib": False,
        "target_variable": "log_price (np.log1p(price); invert predictions with np.expm1)",
        "n_features": len(bundle["feature_order"]),
        "feature_order": bundle["feature_order"],
        "training_rows": training_rows,
        "global_prior_log_price": bundle["global_prior"],
        "zip_ppa_prior_log_price_per_acre": bundle["zip_ppa_prior"],
        "te_smoothing_m": bundle["te_smoothing_m"],
        "hier_min_n": bundle["hier_min_n"],
        "ref_date": bundle["constants"]["ref_date"],
        "max_valid_prev_sold_date": bundle["constants"]["max_valid_prev_sold_date"],
        "upper_caps": bundle["constants"]["upper_caps"],
        "invalid_rules": bundle["constants"]["invalid_rules"],
        "train_medians": bundle["train_medians"],
        "table_sizes": _table_sizes(bundle),
        "provenance_notes": {
            "target_encodings_and_prior": "Fitted on X_train rows and y_train only, full-train table.",
            "zip_ppa": "Smoothed mean of log1p(price / acre_lot) per zip_code, fitted on X_train only.",
            "train_medians": "Computed on X_train rows before the is_land=0 / median fill.",
            "listing_counts": "Taken from the pre-split feature table; no target involved.",
            "hier_imputation": "Group medians of the known values on non-land rows of the cleaned table.",
        },
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved {artifacts_path.name} ({metadata['n_features']} features) "
          f"and {metadata_path.name}")
    return artifacts_path, metadata_path


def check_against_model(bundle: dict, model_metadata_path=MODEL_METADATA_PATH) -> None:
    """Fail loudly if the bundle and the shipped model disagree on the features."""
    path = Path(model_metadata_path)
    if not path.is_file():
        return
    order = json.loads(path.read_text(encoding="utf-8"))["features"]
    if list(bundle["feature_order"]) != order:
        raise ValueError(
            "Artifact feature order disagrees with models/model_metadata.json. "
            "The app builds its row from that file, so the two must match exactly."
        )
    if "zip_ppa" not in bundle["target_encodings"]:
        raise ValueError(f"{ZIP_PPA_FEATURE} is in the model but has no zip_ppa encoding table.")
    print(f"Bundle matches models/model_metadata.json ({len(order)} features)")


if __name__ == "__main__":
    from src.config import CLEAN_PARQUET, FEATURES_PARQUET, X_TRAIN_PARQUET, Y_TRAIN_PARQUET
    from src.data import log_price_per_acre

    clean = pd.read_parquet(CLEAN_PARQUET)
    features = pd.read_parquet(FEATURES_PARQUET)
    X_train = pd.read_parquet(X_TRAIN_PARQUET)
    y_train = pd.read_parquet(Y_TRAIN_PARQUET)["log_price"]

    ppa_train = log_price_per_acre(features.loc[X_train.index])
    bundle = build_inference_artifacts(clean, X_train, y_train, ppa_train)
    check_against_model(bundle)
    save_inference_artifacts(bundle, training_rows=len(X_train))
