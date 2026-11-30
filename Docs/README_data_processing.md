# Data Processing Report: Fuel Blend Property Prediction

## 1. Raw dataset (`00_raw_sheltrain.csv`, never modified)
- 2,000 rows x 65 columns, all numeric (float64).
- 5 component fractions (`Component{1-5}_fraction`), 50 component properties (`Component{i}_Property{k}`), 10 targets (`BlendProperty1..10`).
- The targets are already standardized (mean about 0, std about 1) in the file we received; we did not rescale them.

## 2. Data quality checks
| Check | Result | Action |
|---|---|---|
| Missing values | 0 | none |
| Duplicate rows | 0 | none |
| Constant columns | 0 | none |
| Outliers (abs z-score > 5), inputs and targets | none | none |
| Data types | all float64 | no encoding needed |
| Fractions of a row should sum to 1 | **5 rows do not** | **removed** (see section 3) |

## 3. Cleaning: 5 rows removed (`02_removed_rows.csv`)
Rows with component fractions that do not sum to 1 (0-based row index in the raw file; Excel row = index + 2):

| Row index | Fraction sum |
|---|---|
| 787 | 0.07 |
| 852 | 0.42 |
| 1370 | 0.50 |
| 1526 | 0.82 |
| 1532 | 0.43 |

Result: `01_cleaned_dataset.csv` with 1,995 rows x 65 columns.

Evidence for removing them (5-fold CV, 2 seeds, both variants scored on the same clean rows): LightGBM R2 0.9699 (kept) vs 0.9705 (removed); Kernel Ridge 0.9247 vs 0.9259. The gain is small but consistent. Normalizing their fractions to sum 1 instead made predictions worse, so we did not do that. At prediction time no test row is ever dropped.

## 4. Feature engineering
Rationale: a blend property is mostly a mixture of its components, so we give the models mixture-aware features.

**FE1 (`03_features_FE1.csv`, 95 inputs + 10 targets).** For each property k = 1..10: `wavg` (fraction-weighted average), `wvar` (weighted variance), `wmax` / `wmin` (max / min among components with fraction > 0). That is 40 new columns.

**FE2 (`04_features_FE2.csv`, 160 inputs + 10 targets).** FE1 plus 65 columns: 10 fraction pairs (`pairXY`), 5 squared fractions (`fsq`), 50 fraction x property terms (`prod`).

Evidence (5-fold CV): adding `wavg` raised Ridge from 0.829 to 0.857 and LightGBM from 0.949 to 0.963 mean R2. FE2 raised LightGBM on all 10 targets (mean R2 0.9704 to 0.9778 with fixed settings) and helped most on the weakest target, BlendProperty9 (0.9335 to 0.9536). Full column list and formulas: `05_feature_dictionary.csv`.

Scaling (StandardScaler) is applied inside the Ridge, Kernel Ridge and MLP model pipelines, so these CSV files are unscaled.

## 5. Which model uses which file
| Model | Input |
|---|---|
| Ridge, Kernel Ridge (1), MLP | FE1 |
| Kernel Ridge (2), LightGBM, CatBoost | FE2 |

Final prediction = per-target weighted blend of the six models (non-negative least squares on out-of-fold predictions).

## 6. Reproduce everything
`python data_preprocessing.py 00_raw_sheltrain.csv output_folder` regenerates files 01 to 05 from the raw data. The feature code is identical to the training notebook (verified: columns and values match).

## 7. Results (all scores from data the model did not train on)
| Evaluation | R2 | MAE | RMSE |
|---|---|---|---|
| 5-fold CV, 1,995 clean rows | 0.9887 | 0.0609 | 0.0937 |
| 5-fold CV, 1,800-row training set | 0.9891 | 0.0597 | 0.0893 |
| Held-out 200 rows (excluding 3 rows with fraction sum != 1) | 0.9841 | 0.0632 | 0.1182 |

Metrics are averages over the 10 targets, on the standardized target scale.
