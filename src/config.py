"""Central configuration for the USA real estate price prediction project.

Paths, file names, constants, the target name and the random seed used by the
cleaning, feature engineering, preprocessing, modeling and evaluation scripts.
All file names match the original cleaning_and_preprocessing.ipynb notebook.
"""

from pathlib import Path

import pandas as pd

# --- paths -----------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"

# raw Kaggle CSV (not committed to git; see README)
RAW_CSV = RAW_DIR / "realtor-data.csv"

# cleaning outputs
CLEAN_CSV = INTERIM_DIR / "realtor_clean.csv"
CLEAN_PARQUET = INTERIM_DIR / "realtor_clean.parquet"

# feature-engineering outputs
FEATURES_CSV = PROCESSED_DIR / "realtor_features.csv"
FEATURES_PARQUET = PROCESSED_DIR / "realtor_features.parquet"

# preprocessing outputs (model-ready tables)
X_TRAIN_PARQUET = PROCESSED_DIR / "X_train.parquet"
X_TEST_PARQUET = PROCESSED_DIR / "X_test.parquet"
X_TRAIN_SCALED_PARQUET = PROCESSED_DIR / "X_train_scaled.parquet"
X_TEST_SCALED_PARQUET = PROCESSED_DIR / "X_test_scaled.parquet"
Y_TRAIN_PARQUET = PROCESSED_DIR / "y_train.parquet"
Y_TEST_PARQUET = PROCESSED_DIR / "y_test.parquet"
SCALER_PATH = PROCESSED_DIR / "scaler.joblib"

# model and reports
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "model_lightgbm.joblib"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
EVALUATION_FIGURE = FIGURES_DIR / "lgbm_evaluation.png"

# inference artifacts (used by src/predictor.py and the Streamlit app)
ML_ARTIFACTS_DIR = PROJECT_ROOT / "ml_artifacts"
ARTIFACTS_PATH = ML_ARTIFACTS_DIR / "inference_artifacts.joblib"
METADATA_PATH = ML_ARTIFACTS_DIR / "inference_metadata.json"

# --- modeling constants ------------------------------------------------------
TARGET = "log_price"  # np.log1p(price); invert predictions with np.expm1
RANDOM_STATE = 42
TEST_SIZE = 0.2

# --- cleaning rules (same thresholds as the notebook) ------------------------
PRICE_MIN = 1000          # prices below this are invalid -> missing
PRICE_MAX = 50_000_000    # prices above this are invalid -> missing
BED_MAX = 20              # beds above this are invalid -> missing
BATH_MAX = 20             # baths above this are invalid -> missing
HOUSE_SIZE_MIN = 300      # sq ft below this are invalid -> missing
HOUSE_SIZE_MAX = 50_000   # sq ft above this are invalid -> missing
CAP_QUANTILE = 0.999      # upper cap for price/bed/bath/house_size/acre_lot
HIER_MIN_N = 5            # min known values in a group for hierarchical median fills

# --- date rules ----------------------------------------------------------------
REF_DATE = pd.Timestamp("2022-05-01")            # fixed reference date (reproducible)
MAX_VALID_PREV_SOLD_DATE = "2023-12-31"          # later prev_sold_date -> missing

# --- target encoding ---------------------------------------------------------
TE_SMOOTHING_M = 20       # smoothing strength for the smoothed-mean encodings
TE_FOLDS = 5              # GroupKFold folds for out-of-fold train encodings
