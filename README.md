# USA Real Estate Price Prediction

A regression model that estimates the price of a US residential listing from its
location, size, structure and history. Built end to end: cleaning, feature engineering,
preprocessing, model selection, evaluation, a Streamlit app for interactive valuations,
and a written record of what was tried and what did not work.

The target is `log_price = log1p(price)`, inverted with `expm1` at prediction time, so the
model minimises relative error rather than absolute dollars.

---

## What problem this solves

Property prices are not a single market. A vacant lot in rural Texas, a two-bedroom in
Ohio and a waterfront house in California are priced by different mechanisms, and a naive
model trained on all of them at once predicts the average and misses everywhere.

This project answers three practical questions:

1. **How accurately can a listing price be predicted from public listing data alone?**
   Median error is **16.6%** across all listings, **14.1%** for houses and **36.9%** for
   land.
2. **What actually drives the price?** Location dominates: the full 5-digit zip encoding
   accounts for **41%** of the model's gain, followed by house size (13%), bathrooms (12%)
   and lot size (10%).
3. **Where does the model fail, and why?** Land, the cheapest decile and the most
   expensive decile. Section *Known limitations* explains each with evidence rather than
   guesses.

---

## Results

Holdout: 444,306 rows (20% of streets, held out by group so no street appears on both
sides).

| Metric | Value |
| --- | --- |
| R2 (log price) | **0.8573** |
| log RMSE | 0.4296 |
| Median absolute % error | **16.6%** |
| Mean absolute error | $129,606 |
| Predictions within 10% of the true price | 33.3% |
| Predictions within 25% of the true price | 64.9% |

| Segment | Rows | MAE | Median % error | Within 25% |
| --- | --- | --- | --- | --- |
| All | 444,306 | $129,606 | 16.6% | 64.9% |
| Houses | 355,765 | $122,410 | 14.1% | 72.0% |
| Land | 88,541 | $158,518 | 36.9% | 36.3% |

The error is U-shaped across price deciles: 40.5% at the cheapest decile, 11.6% in the
middle, 20.5% at the top. R2 and log RMSE carry the same information
(`RMSE = sqrt((1 - R2) * var(y))`); the dollar RMSE ($446,023) is dominated by a handful of
expensive properties and is not a useful headline.

Full detail, including every rejected experiment, is in
[`models/model_report.md`](models/model_report.md).

---

## Dataset

[USA Real Estate Dataset](https://www.kaggle.com/datasets/ahmedshahriarsakib/usa-real-estate-dataset)
on Kaggle: 2,226,382 rows, 12 columns (`brokered_by`, `status`, `price`, `bed`, `bath`,
`acre_lot`, `street`, `city`, `state`, `zip_code`, `house_size`, `prev_sold_date`).

Place the CSV at `data/raw/realtor-data.csv`. It is not committed.

After cleaning: 2,226,369 rows, 17 columns. 2,896 rows have no usable price, leaving
2,223,473 rows for modelling. **20.0% of rows are vacant land**: no bed, no bath and no
house size, but a lot size.

---

## Pipeline

**Cleaning.** Type fixes (5-digit zips, dates), one mislabeled state corrected, missing
states inferred from unambiguous zip codes, impossible values nulled (price outside
1k-50M, bed/bath above 20, house size outside 300-50,000), a hierarchical median fill
using the finest group with at least 5 known values (zip, then city+state, then state),
caps at the 0.999 quantile, exact duplicates dropped.

**Features.** Log house size, lot size in square feet and its log, total rooms, bed/bath
ratio, sqft per bed, price per sqft, date features against a fixed reference date
(2022-05-01), census region, 3-digit zip, and listing counts per state, city and zip.

**Encoding.** Five categorical keys are target-encoded as smoothed means
(`(sum + 20 * prior) / (n + 20)`): `state`, `zip3`, `zip_code`, `city_state`,
`brokered_by`. Train values are out-of-fold inside `GroupKFold(5)` on street groups, so no
row contributes to its own encoding. A sixth encoding, `zip_ppa_te` (log price per acre per
zip), is added for land. `status` and `region` are one-hot encoded. **40 features**, no
missing values.

**Split.** 80/20 `GroupShuffleSplit` grouped by street, seed 42, verified 0.00% overlap.

**Model.** LightGBM, `learning_rate=0.1`, `num_leaves=63`, up to 10,000 trees, early
stopping after 100 rounds on a street-grouped 10% slice of the training data. Converges at
9,531 trees in about 5 minutes.

---

## Project structure

```
data/
  raw/          realtor-data.csv (not committed)
  interim/      realtor_clean.parquet
  processed/    realtor_features.parquet, X_train, X_test, y_train, y_test
notebooks/
  01_eda.ipynb
  02_cleaning_feature_engineering.ipynb
  03_preprocessing.ipynb
  final_modeling_evaluation.ipynb   the shipped model, end to end
  04_modeling_evaluation.ipynb      earlier model comparison (house/land split)
models/
  model_lightgbm.joblib     trained model
  model_metadata.json       feature order, parameters, holdout metrics
  model_report.md           full results and experiment log
ml_artifacts/               encoding tables and medians the app loads
  inference_artifacts.joblib
  inference_metadata.json
reports/
  figures/model_evaluation.png
src/                        refactored pipeline modules
  config.py data.py features.py models.py evaluation.py
  artifacts.py              rebuilds ml_artifacts/ from the pipeline tables
  predictor.py              raw property input -> 40 features -> USD price
app/app.py                  Streamlit valuation app
```

---

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. put the Kaggle CSV at data/raw/realtor-data.csv
# 2. run the notebooks in order: 01 -> 02 -> 03 -> final_modeling_evaluation
# 3. that last notebook writes models/model_lightgbm.joblib,
#    models/model_metadata.json and the ml_artifacts/ bundle the app loads

streamlit run app/app.py
```

Predict from Python:

```python
import joblib, json, numpy as np

model = joblib.load("models/model_lightgbm.joblib")
meta = json.load(open("models/model_metadata.json"))

# build one row with exactly meta["features"], in that order
price = np.expm1(model.predict(row)[0])
```

---

## What was tried

| Experiment | Result | Decision |
| --- | --- | --- |
| Separate house model and land model | Land median error 54.6%, worse than 36.9% from one combined model | Rejected, merged back into one model |
| Full 5-digit zip encoding instead of 3-digit | +0.13 R2 on houses, +0.11 on land | Kept |
| Price per acre as the training target | No gain (residual variance 1.05 vs 1.04) | Rejected as a target, kept as a feature |
| Zip-level log price per acre as a feature | R2 0.8557 to 0.8573, land error 37.6% to 36.9% | Kept |
| L1 objective instead of L2 | Median error 15.9% but R2 drops to 0.846 | Kept as an alternative, L2 shipped |
| LightGBM vs HistGB vs XGBoost vs RF vs Ridge | The three boosters are statistically tied; LightGBM is 2-2.5x cheaper | LightGBM shipped |

---

## Known limitations

These are measured, not suspected.

1. **Land cannot be predicted well from this data.** Once bed, bath and house size are
   zeroed for land, the only attributes left are lot size, location and listing status. The
   dataset has no zoning, buildability, road access, utilities, slope or coordinates. For
   land rows the standard deviation of `log(acre_lot)` is 1.89, larger than the standard
   deviation of `log(price)` itself (1.40), so lot size alone cannot explain the price.
2. **Asking prices, not sale prices.** The dataset records listing prices. The model
   predicts asking prices and cannot be compared with a model of realised transactions.
3. **No listing date.** There is no date the property went on the market, only the previous
   sale date. Market conditions at listing time cannot be modelled.
4. **20.6% of rows have no bed, bath or house size.** Their median lot size is 1.14 acres
   against 0.21 for houses, and their median price is $80,000 against $375,000. That is why
   the land flag exists, but it also means those rows carry far less information.
5. **The cheapest and most expensive deciles are the weakest.** 40.5% median error in the
   cheapest decile (median price $30,000) and 20.5% in the top (median $1.5M), against
   11.6% in the middle. Cheap listings are the least standardised part of the market and a
   percentage error explodes on a small denominator.
6. **Mild overfitting.** Train R2 on a 200,000-row sample is 0.9167 against 0.8557 on the
   holdout, a gap of 0.061. Normal for 9,531 trees with 63 leaves, but it means the
   reported figure is a generalisation estimate, never the training figure.
7. **Three preprocessing steps use all rows, not train only.** The hierarchical median
   fills, the 0.999 caps and the listing counts are computed before the split, so a small
   amount of test information enters preprocessing. None of them touches the target and
   they are aggregate statistics over 2.2 million rows, so the effect is negligible, but it
   is the honest description.
8. **What is now consistent, and what is still behind.** `src/` implements the shipped
   40-feature pipeline: `zip_ppa_te` is built in `src/features.py` alongside the other five
   encodings, `src/artifacts.py` regenerates `ml_artifacts/` from the pipeline tables, and
   `src/predictor.py` builds its feature row in the exact order
   `models/model_metadata.json` records - so the app and the model now agree on all 40
   columns, and the pipeline stops with an error if they ever drift apart. What is still
   behind is the committed `ml_artifacts/` bundle: it predates the rebuild and carries only
   the five older encodings, so `zip_ppa_te` falls back to its train prior and the app's
   estimates are close to, but not exactly, the numbers in this README. Regenerate it with
   `python -m src.artifacts` (or the export cell of `final_modeling_evaluation.ipynb`) and
   the app matches the shipped model. The deployed Streamlit app reads whichever
   `ml_artifacts/` is in the repository, so it catches up when the regenerated bundle is
   pushed.
9. **8 rows have an unknown state** and are labelled "Unknown"; they are negligible but
   present.

---

## Stack

Python, pandas, scikit-learn, LightGBM, matplotlib, Streamlit.
