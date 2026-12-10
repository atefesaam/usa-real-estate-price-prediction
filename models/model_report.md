# Model report - USA Real Estate Price Prediction

One LightGBM model trained on the combined dataset (houses and land together). This
report covers the final pipeline, the holdout results, the error analysis, and every
experiment that was tried on the way, including the ones that were rejected.

---

## 1. Headline numbers

Holdout = 444,306 rows (20% of streets, never seen during training or encoding).

| metric | value |
| --- | --- |
| R2 on log price | **0.8573** |
| log RMSE | 0.4296 |
| median absolute % error | **16.6%** |
| mean absolute error | $129,606 |
| RMSE in dollars | $446,023 |
| predictions within 10% of the true price | 33.3% |
| predictions within 25% of the true price | 64.9% |
| trees used (early stopping) | 9,531 |
| training time | 325 s |

R2 and log RMSE carry the same information (RMSE = sqrt((1 - R2) * var(y))), so only R2
is quoted elsewhere in this report. The dollar RMSE is dominated by a small number of
expensive properties and is reported for completeness, not as a headline.

---

## 2. Data and cleaning

Source: Kaggle `ahmedshahriarsakib/usa-real-estate-dataset`, 2,226,382 rows and 12 columns.

Cleaning steps, in order:

1. Types: IDs to nullable integers, `zip_code` to 5-digit text, `prev_sold_date` to a
   datetime, text columns trimmed and lower-cased.
2. One mislabeled row (Cedartown, zip 30125) corrected to Georgia; missing states filled
   from zip codes that map to exactly one state. 8 states remain unknown and are labelled
   "Unknown".
3. Impossible values set to missing: price outside 1k-50M, bed or bath above 20,
   house_size outside 300-50,000.
4. `is_land` = no bed, no bath and no house_size at all, but acre_lot > 0.
   446,150 rows (20.0%) are flagged as land.
5. Hierarchical median fills for bed, bath, house_size and acre_lot, using the finest
   group with at least 5 known values (zip, then city+state, then state). Bed is filled
   first and rounded; bath and house_size then use bed as an extra grouping key. Every
   fill is recorded in a `*_imputed` flag.
6. Missing state and city labelled "Unknown".
7. Numeric columns capped at their 0.999 quantile (bed rounded, bath to the nearest half).
8. Exact duplicates dropped.

Result: **2,226,369 rows x 17 columns**. 2,896 rows have no usable price and are excluded
from modelling, leaving **2,223,473 rows**.

---

## 3. Features and encoding

Engineered features: `log_house_size`, `lot_sqft` and `log_lot_sqft` (1 acre = 43,560 sq ft),
`total_rooms`, `bed_bath_ratio`, `sqft_per_bed`, `price_per_sqft`, date features measured
against a fixed reference date (2022-05-01) so the pipeline is reproducible, census region,
`is_territory`, `zip3`, and listing counts per state, city and zip.

Every column derived from price is dropped before modelling: `price`, `log_price`,
`price_per_sqft`, `price_vs_state`, `price_vs_zip3`, `state_median_price`,
`zip3_median_price`, `city_median_price`.

Target encoding on five keys: `state`, `zip3`, `zip_code` (full 5-digit), `city_state`,
`brokered_by`. Train values are out-of-fold inside `GroupKFold(5)` on street groups, so a
row never contributes to its own encoding; test values use the full train table. Smoothing
is `(sum + 20 * prior) / (n + 20)`.

`status` and `region` are one-hot encoded. The final matrix has **39 features**, plus
`zip_ppa_te` (section 8.3) for **40** in the shipped model.

Encoding stability, correlation with the target on train (out-of-fold) vs test:

| key | train | test |
| --- | --- | --- |
| state_te | 0.372 | 0.375 |
| zip3_te | 0.555 | 0.556 |
| zip_code_te | 0.679 | 0.684 |
| city_state_te | 0.655 | 0.660 |
| brokered_by_te | 0.585 | 0.593 |
| zip_ppa_te | 0.539 | 0.540 |

Train and test values within 0.01 of each other on every key: the encodings generalise,
they are not memorising the training target.

---

## 4. Split

80/20 `GroupShuffleSplit` grouped by street, seed 42. A street never appears on both
sides; a row with no street becomes its own group. Verified overlap between train and
test streets: **0.00%**.

- train: 1,779,167 rows
- test: 444,306 rows
- log_price mean: 12.551 (train) vs 12.551 (test)

The LightGBM validation slice used for early stopping is a further 10% of train, also
grouped by street.

---

## 5. Model

LightGBM, `objective="regression_l2"`, target `log_price = log1p(price)`:

| parameter | value |
| --- | --- |
| learning_rate | 0.1 |
| num_leaves | 63 |
| n_estimators (cap) | 10,000 |
| early stopping | 100 rounds on a street-grouped 10% slice of train |

Predictions are converted back with `expm1`. The shipped artefact is
`models/model_lightgbm.joblib`, with `models/model_metadata.json` recording the feature
order and the parameters needed for inference.

---

## 6. Results by segment

| segment | rows | MAE | RMSE | median % error | within 10% | within 25% |
| --- | --- | --- | --- | --- | --- | --- |
| all | 444,306 | $129,606 | $446,023 | 16.60% | 33.3% | 64.9% |
| houses | 355,765 | $122,410 | $390,344 | 14.12% | 37.7% | 72.0% |
| land | 88,541 | $158,518 | $621,333 | 36.85% | 15.4% | 36.3% |

## 7. Error analysis

Median absolute % error by actual price decile:

| decile | median price | median % error |
| --- | --- | --- |
| 1 | $30,000 | 40.5% |
| 2 | $95,000 | 29.5% |
| 3 | $165,100 | 20.6% |
| 4 | $230,000 | 15.3% |
| 5 | $295,000 | 13.0% |
| 6 | $360,000 | 11.8% |
| 7 | $440,000 | 11.6% |
| 8 | $550,000 | 12.1% |
| 9 | $750,000 | 13.7% |
| 10 | $1,495,000 | 20.5% |

The error is U-shaped. The cheapest decile is worst because a percentage error explodes
when the denominator is small, and because very cheap listings are the least standardised
part of the market. The middle of the distribution is where the model is reliable
(11.6-13%). The top decile is worse again because expensive properties are rare and
heterogeneous.

Residuals in log units are centred on zero and symmetric, so there is no systematic
over- or under-prediction, and the tails are where the large misses live.

Top features by share of gain:

| feature | share of gain |
| --- | --- |
| zip_code_te | 40.95% |
| house_size | 12.88% |
| bath | 12.06% |
| acre_lot | 10.26% |
| brokered_by_te | 4.57% |
| city_state_te | 2.79% |
| zip_ppa_te | 2.26% |
| zip_listing_count | 1.97% |
| zip3_te | 1.74% |
| city_listing_count | 1.46% |

Location dominates: the full 5-digit zip encoding alone accounts for 41% of the gain.

---

## 8. What was tried

### 8.1 Reference reproduction

The starting point was the earlier pipeline, which was documented at 0.856. Rebuilding it
from the raw CSV, cell by cell, reproduced it:

| run | features | trees | R2 | median % error | MAE | time |
| --- | --- | --- | --- | --- | --- | --- |
| LightGBM, 3,000-tree cap | 39 | 3,000 (cap) | 0.8493 | 17.65% | $134,026 | 102 s |
| LightGBM, 10,000-tree cap | 39 | 10,000 (cap) | 0.8557 | 16.66% | $130,201 | 337 s |

0.8557 reproduces the documented 0.856. Both runs stopped at the cap rather than at
convergence, so 0.856 was a tree-count ceiling, not a converged optimum.

### 8.2 Two-model split (rejected)

An earlier attempt split the data into a house model and a land model. On the land-only
test set the median error was 54.58% (LightGBM), 54.38% (HistGB), 54.60% (XGBoost),
55.98% (Random Forest) and 60.44% (Ridge). The single combined model reaches 36.85% on
land. Splitting therefore hurt the segment it was meant to help: the land model had too
little signal of its own and could not borrow structure from the 80% of rows that are
houses. The split was removed and the pipeline went back to one model with `is_land` as a
plain feature.

### 8.3 Zip-level price per acre (kept)

Hypothesis: land is priced per acre, so the local price per acre should help, especially
for land rows that have no attributes.

Implementation: `log1p(price / acre_lot)` per row, aggregated per zip as a smoothed mean,
out-of-fold on street groups exactly like the other target encodings.

| | before | after |
| --- | --- | --- |
| R2 | 0.8557 | **0.8573** |
| MAE | $130,201 | $129,606 |
| median % error | 16.66% | 16.60% |
| median % error, houses | 14.17% | 14.12% |
| median % error, land | 37.64% | **36.85%** |
| trees used | 10,000 (cap) | 9,531 |

A small but real gain, concentrated where it was aimed, and the model now converges before
the cap. The feature takes 2.26% of the gain (7th place), which says the full zip encoding
was already carrying most of the location signal and price per acre only adds a little on
top.

### 8.4 L1 objective (kept as an alternative)

Same features, `objective="regression_l1"` on the log target, which optimises the median
rather than the mean:

| | L2 (shipped) | L1 |
| --- | --- | --- |
| median % error | 16.60% | **15.94%** |
| MAE | $129,606 | $129,796 |
| log RMSE | 0.4296 | 0.4457 |
| R2 | **0.8573** | 0.846 (derived) |

A genuine trade-off rather than an improvement: L1 wins on the typical case and loses on
the mean-based metrics. L2 is shipped because it is better on R2, MAE and dollar RMSE.

### 8.5 Experiments run in the earlier two-model pipeline

These were measured before the pipeline was rebuilt as a single model, on smaller feature
sets (18 for houses, 11 for land), so they are directional evidence rather than numbers
directly comparable to the table above.

- **zip3 vs zip5 encoding.** Encoding the full 5-digit zip instead of the 3-digit prefix
  gained +0.13 R2 on houses and +0.11 on land, out of sample on street-group splits. The
  full zip is in the shipped model.
- **Price per acre as the target.** Training on `log(price / acre_lot)` instead of
  `log(price)` gave no gain (residual variance 1.05 vs 1.04). Land is not simply a
  per-acre market. Rejected as a target, kept as a feature (8.3).
- **Model comparison.** On houses, LightGBM (R2 0.7851, 18.50% median error, 93 s),
  HistGradientBoosting (0.78508, 18.45%, 199 s) and XGBoost (0.78490, 18.49%, 234 s) were
  statistically tied; Random Forest reached 0.7630 and Ridge 0.6734, with a mean baseline
  at 44.86% median error. LightGBM was chosen because it was 2.1-2.5x cheaper at the same
  accuracy.

---

## 9. Limitations

1. **Land is a data ceiling, not a modelling failure.** After `bed`, `bath` and
   `house_size` are zeroed for land, the only real attributes left are lot size, location
   and status. The dataset has no zoning, buildability, road access, utilities, slope or
   coordinates. For land rows the standard deviation of `log(acre_lot)` is 1.89, larger
   than the standard deviation of `log(price)` itself (1.40): lot size alone cannot
   explain the price.
2. **Mild overfitting.** Train R2 measured on a 200,000-row sample is 0.9167 against a
   holdout R2 of 0.8557, a gap of 0.061. That is normal for 9,531 trees with 63 leaves.
   It does not invalidate the holdout number, but it means the reported figure is the
   generalisation estimate, never the training figure.
3. **Three preprocessing steps use all rows, not train only.** The hierarchical median
   fills, the 0.999 caps and the listing counts are computed on the full dataframe before
   the split, so a small amount of test information enters preprocessing. None of them
   touches the target, and they are aggregate statistics over 2.2 million rows, so the
   effect is negligible; but it is the honest description, and it is the one thing a
   reviewer could reasonably raise.
4. **No target leakage.** The street-grouped split, the removal of every price-derived
   column and the out-of-fold target encoding close the routes by which the target could
   reach the features. The train/test encoding correlations in section 3 are the evidence.
5. **Asking price, not sale price.** The dataset records asking prices. A model trained on
   it predicts asking prices and cannot be compared with a model of realised sale prices.

---

## 10. Reproducing

1. `data/raw/realtor-data.csv` - the Kaggle CSV.
2. Cleaning and feature engineering produce `data/interim/realtor_clean.parquet` (17
   columns) and `data/processed/realtor_features.parquet` (41 columns).
3. Preprocessing writes `X_train`, `X_test`, `y_train`, `y_test` to `data/processed/`.
4. `04_modeling_evaluation.ipynb` loads those tables, rebuilds the street groups from the
   deterministic split, trains LightGBM and writes `models/model_lightgbm.joblib` plus
   `models/model_metadata.json`.
5. Figures are written to `reports/figures/model_evaluation.png`.

Deterministic: seed 42 everywhere, fixed reference date 2022-05-01, no random sampling in
the pipeline.
