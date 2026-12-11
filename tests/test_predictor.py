"""Smoke tests for the inference boundary: raw property input -> USD price.

They check the contract that broke before: the row the predictor builds must
match the shipped model's feature list exactly, all 40 columns, in order.

    python tests/test_predictor.py      # no pytest needed
    pytest tests/test_predictor.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.predictor import (  # noqa: E402
    RAW_INPUT_COLUMNS,
    load_artifacts,
    load_feature_order,
    load_model,
    predict_price,
)


def _row(**values):
    record = dict.fromkeys(RAW_INPUT_COLUMNS)
    record.update(values)
    return pd.DataFrame([record], columns=RAW_INPUT_COLUMNS)


HOUSE = _row(status="for_sale", state="Texas", city="Austin", zip_code="78701",
             bed=3, bath=2.0, house_size=1800, acre_lot=0.2,
             prev_sold_date="2015-06-01", brokered_by=100000)
LAND = _row(status="for_sale", state="Texas", city="Austin", zip_code="78701",
            acre_lot=5.0)
MINIMAL = _row(status="sold", state="California")


def test_feature_order_matches_the_model():
    artifacts = load_artifacts()
    order = load_feature_order(fallback=artifacts["feature_order"])
    assert order == list(load_model().booster_.feature_name()), "feature order drift"


def test_predictions_are_finite_and_positive():
    order = load_feature_order(fallback=load_artifacts()["feature_order"])
    for frame in (HOUSE, LAND, MINIMAL):
        result = predict_price(frame)
        assert result["feature_order"] == order
        assert len(result["feature_order"]) == 40
        assert np.isfinite(result["predicted_price_usd"])
        assert result["predicted_price_usd"] > 0
        assert result["zip_ppa_te_source"] in ("zip_ppa_table", "prior_fallback")


def test_land_and_house_are_told_apart():
    assert predict_price(LAND)["predictions"][0]["is_land"] is True
    assert predict_price(HOUSE)["predictions"][0]["is_land"] is False


def test_zip_plus_four_is_accepted():
    frame = _row(status="ready_to_build", state="Florida", city="Miami",
                 zip_code="33101-1234", bed=4, bath=3.0, house_size=2600,
                 acre_lot=0.3)
    result = predict_price(frame)
    assert np.isfinite(result["predicted_price_usd"])


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok  ", name)
