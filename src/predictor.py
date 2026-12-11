"""
Standalone inference engine for the USA Real Estate LightGBM price predictor.

Loads the pre-trained LightGBM model and the extracted preprocessing artifacts
using paths resolved relative to the project root, transforms raw property
records into the exact 40 features the model was trained on - including
``zip_ppa_te``, the zip-level log price per acre - and returns USD price
predictions with diagnostics.

The feature list and its order come from ``models/model_metadata.json``, which
is written by the training notebook and is what the model itself expects. The
artifact bundle supplies the values (encoding tables, medians, caps); if an
older bundle has no ``zip_ppa`` table, that one feature falls back to its train
prior and the result says so, instead of failing.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import ZIP_PPA_FEATURE

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "model_lightgbm.joblib"
ARTIFACTS_PATH = PROJECT_ROOT / "ml_artifacts" / "inference_artifacts.joblib"
METADATA_PATH = PROJECT_ROOT / "ml_artifacts" / "inference_metadata.json"
MODEL_METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"

RAW_INPUT_COLUMNS = [
    "brokered_by",
    "status",
    "bed",
    "bath",
    "acre_lot",
    "city",
    "state",
    "zip_code",
    "house_size",
    "prev_sold_date",
]
REQUIRED_INPUT_COLUMNS = ("status", "state")
NON_NEGATIVE_NUMERIC_COLUMNS = ("bed", "bath", "acre_lot", "house_size")

_ZIP_PLUS_4_RE = re.compile(r"^\s*(\d{1,5})(?:-\d{4})?\s*$")


class PredictorError(Exception):
    """Base exception for inference loading, validation, and prediction errors."""


class ArtifactNotFoundError(PredictorError, FileNotFoundError):
    """Raised when a required model, artifact bundle, or metadata file is missing."""


class InputValidationError(PredictorError, ValueError):
    """Raised when raw property inputs fail structural or domain validation."""


def _resolve_path(path: Path | str | None, default_path: Path) -> Path:
    if path is None:
        return default_path
    p = Path(path)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def load_model(model_path: Path | str | None = None) -> Any:
    """Load the trained LightGBM regressor from disk using joblib."""
    resolved = _resolve_path(model_path, MODEL_PATH)
    if not resolved.is_file():
        raise ArtifactNotFoundError(f"Trained LightGBM model file not found: {resolved}")
    try:
        model = joblib.load(resolved)
    except Exception as exc:
        raise PredictorError(f"Failed to load LightGBM model from {resolved}: {exc}") from exc

    if not hasattr(model, "predict") or not hasattr(model, "booster_"):
        raise PredictorError(f"Loaded object from {resolved} is not a valid LightGBM model.")
    return model


def load_artifacts(artifacts_path: Path | str | None = None) -> dict[str, Any]:
    """Load the extracted preprocessing artifact dictionary from disk using joblib."""
    resolved = _resolve_path(artifacts_path, ARTIFACTS_PATH)
    if not resolved.is_file():
        raise ArtifactNotFoundError(f"Inference artifacts file not found: {resolved}")
    try:
        artifacts = joblib.load(resolved)
    except Exception as exc:
        raise PredictorError(f"Failed to load inference artifacts from {resolved}: {exc}") from exc

    required_keys = {
        "feature_order",
        "house_cols",
        "global_prior",
        "target_encodings",
        "train_medians",
        "state_listing_median_fallback",
        "listing_counts",
        "hier_imputation",
        "constants",
    }
    if not isinstance(artifacts, dict) or not required_keys.issubset(artifacts.keys()):
        missing = sorted(required_keys - set(artifacts.keys())) if isinstance(artifacts, dict) else ["<not a dict>"]
        raise PredictorError(f"Inference artifacts at {resolved} are invalid or missing keys: {missing}")

    # the zip_ppa table is optional: an older bundle predates the 40th feature
    if "zip_ppa" not in artifacts.get("target_encodings", {}):
        artifacts.setdefault("zip_ppa_prior", artifacts["global_prior"])
    return artifacts


def load_metadata(metadata_path: Path | str | None = None) -> dict[str, Any]:
    """Load the inference metadata JSON file."""
    resolved = _resolve_path(metadata_path, METADATA_PATH)
    if not resolved.is_file():
        raise ArtifactNotFoundError(f"Inference metadata file not found: {resolved}")
    try:
        with open(resolved, "r", encoding="utf-8") as f:
            metadata = json.load(f)
    except Exception as exc:
        raise PredictorError(f"Failed to load inference metadata from {resolved}: {exc}") from exc

    if not isinstance(metadata, dict):
        raise PredictorError(f"Inference metadata at {resolved} must be a JSON object.")
    return metadata


def load_feature_order(metadata_path: Path | str | None = None,
                       fallback: list[str] | None = None) -> list[str]:
    """The feature order the shipped model was trained on.

    ``models/model_metadata.json`` is written next to the model by the training
    notebook, so it is the authority. An older artifact bundle may still record
    the previous 39-feature list; that list is only used when the model's own
    record is missing.
    """
    resolved = _resolve_path(metadata_path, MODEL_METADATA_PATH)
    if resolved.is_file():
        try:
            features = json.loads(resolved.read_text(encoding="utf-8")).get("features")
        except Exception as exc:
            raise PredictorError(f"Failed to read feature list from {resolved}: {exc}") from exc
        if features:
            return list(features)
    if fallback:
        return list(fallback)
    raise ArtifactNotFoundError(
        f"Feature list not found: {resolved} is missing and the artifact bundle has none."
    )


def _hier_lookup(row_df: pd.DataFrame, col: str, info: dict) -> pd.Series:
    out = row_df[col].copy()
    tables = info["tables"]
    for keys in info["levels"]:
        tname = "_".join(keys)
        tbl = tables[tname]
        if len(keys) == 1:
            mapped = row_df[keys[0]].map(tbl)
        else:
            mi = pd.MultiIndex.from_frame(row_df[keys])
            mapped = pd.Series(mi.map(tbl).to_numpy(), index=row_df.index, dtype="float64")
        mask = out.isna() & mapped.notna()
        out.loc[mask] = mapped.loc[mask]

    rounding = info["rounding"]
    if rounding == "int":
        out = out.round()
    elif rounding == "half":
        out = (out * 2).round() / 2.0
    elif rounding == "2dp":
        out = out.round(2)
    return out


def transform_raw_properties(raw_df: pd.DataFrame, artifacts: dict,
                            feature_order: list[str] | None = None) -> pd.DataFrame:
    """
    Reproduce all 40 LightGBM features from raw property inputs using ONLY saved artifacts.

    Columns are returned in ``feature_order`` when given, otherwise in the order
    ``models/model_metadata.json`` records, otherwise in the bundle's own order.
    """
    df = raw_df.copy()
    const = artifacts["constants"]

    # Cell 2: type/text normalization
    df["brokered_by"] = pd.to_numeric(df["brokered_by"], errors="coerce").round().astype("Int64")
    zip_num = pd.to_numeric(df["zip_code"], errors="coerce")
    df["zip_code"] = zip_num.round().astype("Int64").astype("string").str.zfill(5)
    df["prev_sold_date"] = pd.to_datetime(df["prev_sold_date"], errors="coerce")

    for col in ["status", "city", "state"]:
        df[col] = (
            df[col].astype("string")
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
        )
    df["status"] = df["status"].str.lower()

    # Cell 6 & 14: state fix + fill missing location text
    fix = const["state_fix"]
    fix_mask = (df["state"] == fix["bad_state"]) & (df["city"] == fix["city"])
    df.loc[fix_mask, "state"] = fix["fixed_state"]
    df["state"] = df["state"].fillna("Unknown")
    df["city"] = df["city"].fillna("Unknown")

    # Cell 9: numeric cleaning
    rules = const["invalid_rules"]
    for c in ["bed", "bath", "acre_lot", "house_size"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
    df.loc[df["bed"] > rules["bed_max"], "bed"] = np.nan
    df.loc[df["bath"] > rules["bath_max"], "bath"] = np.nan
    df.loc[df["house_size"] < rules["house_size_min"], "house_size"] = np.nan
    df.loc[df["house_size"] > rules["house_size_max"], "house_size"] = np.nan

    # Cell 11: vacant land flag
    core = ["bed", "bath", "house_size"]
    all_missing = df[core].isna().all(axis=1)
    df["is_land"] = all_missing & (df["acre_lot"] > 0)

    # Cell 12: hierarchical imputation for bed, bath, house_size
    elig_mask = ~df["is_land"] & df[core].notna().any(axis=1)
    for col in core:
        df[col + "_imputed"] = False
        df.loc[elig_mask, col + "_imputed"] = df.loc[elig_mask, col].isna()

    if elig_mask.any():
        sub = df.loc[elig_mask, ["zip_code", "city", "state"] + core].copy()
        sub["bed"] = _hier_lookup(sub, "bed", artifacts["hier_imputation"]["bed"])
        sub["bath"] = _hier_lookup(sub, "bath", artifacts["hier_imputation"]["bath"])
        sub["house_size"] = _hier_lookup(sub, "house_size", artifacts["hier_imputation"]["house_size"])
        df.loc[elig_mask, core] = sub[core]

    # Cell 13: hierarchical imputation for acre_lot
    house_mask = ~df["is_land"]
    df["acre_lot_imputed"] = False
    df.loc[house_mask, "acre_lot_imputed"] = df.loc[house_mask, "acre_lot"].isna()
    if house_mask.any():
        sub_lot = df.loc[house_mask, ["zip_code", "city", "state", "acre_lot"]].copy()
        sub_lot["acre_lot"] = _hier_lookup(sub_lot, "acre_lot", artifacts["hier_imputation"]["acre_lot"])
        df.loc[house_mask, "acre_lot"] = sub_lot["acre_lot"]

    # Cell 15 & 16: upper capping + house_size rounding
    caps = const["upper_caps"]
    df["bed"] = df["bed"].clip(upper=caps["bed"])
    df["bath"] = df["bath"].clip(upper=caps["bath"])
    df["house_size"] = df["house_size"].clip(upper=caps["house_size_clip"]).round()
    df["acre_lot"] = df["acre_lot"].clip(upper=caps["acre_lot"])

    # Cell 18: size / ratio features
    df["log_house_size"] = np.log1p(df["house_size"])
    df["lot_sqft"] = df["acre_lot"] * const["sqft_per_acre"]
    df["log_lot_sqft"] = np.log1p(df["lot_sqft"])
    df["total_rooms"] = df["bed"] + df["bath"]
    df["bed_bath_ratio"] = df["bed"] / df["bath"]
    df["sqft_per_bed"] = df["house_size"] / df["bed"]

    eng_cols = ["log_house_size", "lot_sqft", "log_lot_sqft", "total_rooms", "bed_bath_ratio", "sqft_per_bed"]
    df[eng_cols] = df[eng_cols].replace([np.inf, -np.inf], np.nan)

    # Cell 21: date features
    df.loc[df["prev_sold_date"] > const["max_valid_prev_sold_date"], "prev_sold_date"] = pd.NaT
    ref_date = pd.Timestamp(const["ref_date"])
    df["has_prev_sale"] = df["prev_sold_date"].notna().astype("int8")
    df["prev_sale_year"] = df["prev_sold_date"].dt.year.astype("float64")
    df["prev_sale_month"] = df["prev_sold_date"].dt.month.astype("float64")
    df["prev_sale_after_ref"] = (df["prev_sold_date"] >= ref_date).astype("int8")
    df["years_since_prev_sale"] = (((ref_date - df["prev_sold_date"]).dt.days / 365.25).clip(lower=0).round(2))

    # Cell 22: region, zip3, listing counts
    df["region"] = df["state"].map(const["region_map"]).fillna("Unknown")
    df["is_territory"] = (df["region"] == "Territory").astype("int8")
    df["zip3"] = df["zip_code"].str[:3]

    lc = artifacts["listing_counts"]
    df["state_listing_count"] = (
        df["state"].astype(object).map(lc["state"])
        .fillna(artifacts["state_listing_median_fallback"])
        .astype("int64")
    )
    city_mi = pd.MultiIndex.from_frame(df[["city", "state"]].astype(object))
    df["city_listing_count"] = pd.Series(city_mi.map(lc["city_state"]).to_numpy(), index=df.index, dtype="float64")
    df.loc[df["city"] == "Unknown", "city_listing_count"] = np.nan
    df["zip_listing_count"] = df["zip_code"].astype(object).map(lc["zip_code"]).astype("float64")

    # Cell 25: no_house_info, is_land zeroing, train median fill, bool->int8
    df["no_house_info"] = (~df["is_land"] & df["house_size"].isna()).astype("int8")
    df.loc[df["is_land"], artifacts["house_cols"]] = 0.0
    for col, med_val in artifacts["train_medians"].items():
        df[col] = df[col].fillna(med_val)

    for bcol in ["is_land", "bed_imputed", "bath_imputed", "house_size_imputed", "acre_lot_imputed"]:
        df[bcol] = df[bcol].astype("int8")

    # Cell 26: target encodings & one-hot encodings
    df["city_state"] = df["city"].astype("string") + ", " + df["state"].astype("string")
    df["brokered_by_cat"] = df["brokered_by"].astype("string").fillna("Unknown")
    df["zip_code_cat"] = df["zip_code"].astype("string").fillna("Unknown")
    df["zip3_cat"] = df["zip3"].astype("string").fillna("Unknown")
    df["state_cat"] = df["state"].astype("string").fillna("Unknown")

    prior = artifacts["global_prior"]
    te = artifacts["target_encodings"]
    df["state_te"] = df["state_cat"].astype(object).map(te["state"]).fillna(prior).astype("float64")
    df["zip3_te"] = df["zip3_cat"].astype(object).map(te["zip3"]).fillna(prior).astype("float64")
    df["zip_code_te"] = df["zip_code_cat"].astype(object).map(te["zip_code"]).fillna(prior).astype("float64")
    df["city_state_te"] = df["city_state"].astype(object).map(te["city_state"]).fillna(prior).astype("float64")
    df["brokered_by_te"] = df["brokered_by_cat"].astype(object).map(te["brokered_by"]).fillna(prior).astype("float64")

    # Cell 27: zip-level log price per acre (the 40th feature). An older
    # artifact bundle predates it; that one feature then takes its train prior.
    ppa_table = te.get("zip_ppa")
    ppa_prior = float(artifacts.get("zip_ppa_prior", prior))
    if ppa_table:
        df[ZIP_PPA_FEATURE] = (df["zip_code_cat"].astype(object).map(ppa_table)
                               .fillna(ppa_prior).astype("float64"))
    else:
        df[ZIP_PPA_FEATURE] = ppa_prior

    for st in const["status_values"]:
        df[f"status_{st}"] = (df["status"] == st).astype("int8")
    for reg in const["region_values"]:
        df[f"region_{reg}"] = (df["region"] == reg).astype("int8")

    if feature_order is None:
        feature_order = load_feature_order(fallback=artifacts.get("feature_order"))
    return df[list(feature_order)].copy()


def _normalize_zip_value(val: Any) -> Any:
    """Extract 5-digit ZIP prefix from ZIP+4 strings (e.g. '90210-1234' -> '90210')."""
    if val is None or pd.isna(val):
        return np.nan
    if isinstance(val, str):
        stripped = val.strip()
        if not stripped:
            return np.nan
        match = _ZIP_PLUS_4_RE.match(stripped)
        if match:
            return match.group(1)
        return stripped
    return val


def _validate_and_prepare_raw_df(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Validate structure/domain of raw property inputs and fill omitted optional columns."""
    if not isinstance(raw_df, pd.DataFrame):
        raise InputValidationError(
            f"raw_df must be a pandas DataFrame, got {type(raw_df).__name__}."
        )
    if raw_df.empty:
        raise InputValidationError("raw_df must contain at least one property row.")

    df = raw_df.copy()

    missing_required = [col for col in REQUIRED_INPUT_COLUMNS if col not in df.columns]
    if missing_required:
        raise InputValidationError(
            f"Missing required input column(s): {missing_required}."
        )

    # Ensure all 10 raw columns exist (missing optional columns default to NaN)
    for col in RAW_INPUT_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan

    # Require non-empty status; state may be None/"Unknown" (handled by Cell 14 fallback)
    status_norm = df["status"].astype("string").str.strip()
    if status_norm.isna().any() or (status_norm == "").any():
        raise InputValidationError("Column 'status' cannot contain missing or empty values.")

    # Convert empty strings in optional text fields to NaN for consistent missing handling
    for txt_col in ("city", "state", "brokered_by", "prev_sold_date"):
        is_str = df[txt_col].apply(lambda v: isinstance(v, str))
        if is_str.any():
            blank_mask = is_str & (df[txt_col].astype("string").str.strip() == "")
            if blank_mask.any():
                df.loc[blank_mask, txt_col] = np.nan

    # Normalize ZIP+4 strings before numeric parsing in transform_raw_properties
    df["zip_code"] = df["zip_code"].apply(_normalize_zip_value)

    # Validate non-negative physical quantities when supplied
    for num_col in NON_NEGATIVE_NUMERIC_COLUMNS:
        non_null = df[num_col].dropna()
        if non_null.empty:
            continue
        parsed = pd.to_numeric(non_null, errors="coerce")
        if parsed.isna().any():
            bad_vals = non_null[parsed.isna()].tolist()
            raise InputValidationError(
                f"Column '{num_col}' contains non-numeric value(s): {bad_vals[:3]}"
            )
        if not np.isfinite(parsed).all():
            raise InputValidationError(f"Column '{num_col}' must contain finite numbers.")
        if (parsed < 0).any():
            raise InputValidationError(f"Column '{num_col}' cannot be negative.")

    return df


def _infer_region_name(row: pd.Series, region_values: list[str]) -> str:
    for reg in region_values:
        if int(row.get(f"region_{reg}", 0)) == 1:
            return reg
    return "Unknown"


def predict_price(
    raw_df: pd.DataFrame,
    model: Any | None = None,
    artifacts: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Transform raw property input(s) into the 40 unscaled features, verify schema order,
    predict log_price via LightGBM, and return USD prices plus diagnostics.
    """
    loaded_model = model if model is not None else load_model()
    loaded_artifacts = artifacts if artifacts is not None else load_artifacts()

    prepared_df = _validate_and_prepare_raw_df(raw_df)

    feature_order = load_feature_order(fallback=loaded_artifacts.get("feature_order"))
    try:
        features_df = transform_raw_properties(prepared_df, loaded_artifacts, feature_order)
    except Exception as exc:
        raise PredictorError(f"Feature transformation failed: {exc}") from exc

    expected_features = list(loaded_model.booster_.feature_name())
    if list(features_df.columns) != expected_features:
        raise PredictorError(
            "Transformed features do not match model_lightgbm.joblib: built "
            f"{len(features_df.columns)} columns, the model expects {len(expected_features)}. "
            "models/model_metadata.json and the model file must agree."
        )

    if features_df.isna().any().any():
        nan_cols = features_df.columns[features_df.isna().any()].tolist()
        raise PredictorError(f"Transformed features contain NaN values in columns: {nan_cols}")

    try:
        pred_log = np.asarray(loaded_model.predict(features_df), dtype="float64")
    except Exception as exc:
        raise PredictorError(f"LightGBM model prediction failed: {exc}") from exc

    pred_usd = np.expm1(pred_log)

    region_values = loaded_artifacts["constants"]["region_values"]
    status_values = loaded_artifacts["constants"]["status_values"]

    row_diagnostics: list[dict[str, Any]] = []
    for i in range(len(features_df)):
        feat_row = features_df.iloc[i]
        imp_flags = {
            "bed_imputed": bool(feat_row["bed_imputed"]),
            "bath_imputed": bool(feat_row["bath_imputed"]),
            "house_size_imputed": bool(feat_row["house_size_imputed"]),
            "acre_lot_imputed": bool(feat_row["acre_lot_imputed"]),
        }
        imputed_fields = [k.replace("_imputed", "") for k, v in imp_flags.items() if v]
        is_land = bool(feat_row["is_land"])
        no_house_info = bool(feat_row["no_house_info"])
        house_size_val = float(feat_row["house_size"])
        price_val = float(pred_usd[i])
        ppsf = (price_val / house_size_val) if (not is_land and house_size_val > 0) else None

        active_statuses = [st for st in status_values if int(feat_row[f"status_{st}"]) == 1]

        row_diagnostics.append(
            {
                "predicted_price_usd": price_val,
                "predicted_log_price": float(pred_log[i]),
                "is_land": is_land,
                "no_house_info": no_house_info,
                "imputation_flags": imp_flags,
                "imputed_fields": imputed_fields,
                "effective_values": {
                    "bed": float(feat_row["bed"]),
                    "bath": float(feat_row["bath"]),
                    "house_size": house_size_val,
                    "acre_lot": float(feat_row["acre_lot"]),
                    "total_rooms": float(feat_row["total_rooms"]),
                    "lot_sqft": float(feat_row["lot_sqft"]),
                },
                "price_per_sqft_usd": ppsf,
                "region": _infer_region_name(feat_row, region_values),
                "is_territory": bool(feat_row["is_territory"]),
                "status_encoded": active_statuses[0] if active_statuses else "unknown",
                "benchmarks_usd": {
                    "state_te": float(np.expm1(feat_row["state_te"])),
                    "zip3_te": float(np.expm1(feat_row["zip3_te"])),
                    "zip_code_te": float(np.expm1(feat_row["zip_code_te"])),
                    "city_state_te": float(np.expm1(feat_row["city_state_te"])),
                    "brokered_by_te": float(np.expm1(feat_row["brokered_by_te"])),
                },
                "zip_ppa_te_log_price_per_acre": float(feat_row[ZIP_PPA_FEATURE]),
                "listing_counts": {
                    "state_listing_count": int(feat_row["state_listing_count"]),
                    "city_listing_count": float(feat_row["city_listing_count"]),
                    "zip_listing_count": float(feat_row["zip_listing_count"]),
                },
            }
        )

    result: dict[str, Any] = {
        "n_properties": len(features_df),
        "zip_ppa_te_source": ("zip_ppa_table"
                              if "zip_ppa" in loaded_artifacts["target_encodings"]
                              else "prior_fallback"),
        "predicted_prices_usd": [float(x) for x in pred_usd],
        "predicted_log_prices": [float(x) for x in pred_log],
        "feature_order": list(features_df.columns),
        "transformed_features": features_df,
        "predictions": row_diagnostics,
    }
    if len(row_diagnostics) == 1:
        result["predicted_price_usd"] = row_diagnostics[0]["predicted_price_usd"]
        result["predicted_log_price"] = row_diagnostics[0]["predicted_log_price"]
    return result
