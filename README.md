# Fuel Blend Property Prediction

## Overview

This is a college machine learning project that predicts **10 continuous fuel-blend properties** from the composition and properties of five blend components.

The project uses the Shell fuel-blend dataset and formulates the problem as a **multi-output regression** task:

## fuel_blend_pipeline_v2_final is the final model

- **Training rows:** 2,000
- **Input features:** 55
- **Prediction targets:** 10
- **Components:** 5
- **Component properties:** 10 per component

The final solution combines domain-inspired features with Ridge, Kernel Ridge, MLP, LightGBM, and CatBoost models. A separate non-negative least-squares ensemble is trained for each target.

## Dataset

`sheltrain.csv` contains 55 input columns and 10 target columns:

| Column group | Columns | Description |
|---|---|---|
| Component fractions | `Component1_fraction` to `Component5_fraction` | Volume share of each blend component |
| Component properties | `Component{i}_Property{k}` | Certificate-of-analysis property `k` for component `i` |
| Targets | `BlendProperty1` to `BlendProperty10` | Standardized fuel-blend properties to predict |

The target values are already standardized. The dataset contains no missing values, duplicate rows, constant columns, or extreme values with absolute z-score greater than 5.

Five rows have component fractions whose sum is below 1. These rows are excluded from model training but are never discarded during test prediction.

## Validation and Results

The main model was validated with **5-fold cross-validation** on 1,995 clean rows. Predictions for all held-out folds were combined into out-of-fold predictions, and metrics were averaged across the 10 targets.

| Metric | Recorded cross-validation result |
|---|---:|
| R² | 0.9887 |
| MAE | 0.0609 |
| MSE | 0.0112 |

The recorded per-target out-of-fold ensemble prediction is available in the pipeline notebook. Since the public and professor-provided test data are separate, cross-validation is used as the unbiased estimate of generalization performance.

## Method

### 1. Data cleaning

The five component fractions are checked using:

```text
Component1_fraction + ... + Component5_fraction >= 0.99
```

The five invalid rows are saved in `02_removed_rows.csv` and removed from the training data. Test rows are still predicted even if a fraction sum is unusual.

### 2. Feature engineering

For each blend property, four physical mixture features are generated:

- **`wavg{k}`:** fraction-weighted average of component property `k`
- **`wvar{k}`:** fraction-weighted variance of component property `k`
- **`wmax{k}`:** maximum property value among components with a positive fraction
- **`wmin{k}`:** minimum property value among components with a positive fraction

These operations add 40 FE1 features. FE2 additionally adds:

- 10 pairwise component-fraction interactions
- 5 squared fraction terms
- 50 fraction-times-component-property interactions

The final feature sets are described in `05_feature_dictionary.csv`.

| Feature set | Shape | Contents |
|---|---:|---|
| FE1 | 1995 x 105 | Original 55 inputs and 40 weighted-mixture features plus 10 targets |
| FE2 | 1995 x 170 | FE1 plus 65 fraction interaction features plus 10 targets |

### 3. Models

| Model | Purpose |
|---|---|
| Ridge | Regularized linear baseline |
| Kernel Ridge (FE1) | Smooth nonlinear relationship with scaling |
| Kernel Ridge (FE2) | Smooth nonlinear relationship using interaction features |
| MLP | Neural-network model, averaged over three seeds |
| LightGBM | Gradient-boosted decision trees, tuned with Optuna |
| CatBoost | Gradient-boosted decision trees |

### 4. Ensemble

The out-of-fold prediction from each model is combined using **non-negative least squares (NNLS)**. A separate weight vector is learned for each target, and the weights are normalized to sum to 1.

The target-wise ensemble is preferable to a simple average because each target responds differently to linear, nonlinear, and tree-based models.

## Repository Files

| File | Description |
|---|---|
| `sheltrain.csv` | Original training data |
| `shell test.csv` | Test data containing an `ID` column and 55 inputs |
| `data_preprocessing.py` | Cleans the dataset and generates FE1 and FE2 |
| `01_cleaned_dataset.csv` | Training data after removing invalid fraction rows |
| `02_removed_rows.csv` | Removed rows and their original indices |
| `03_features_FE1.csv` | Cleaned data with weighted-mixture features |
| `04_features_FE2.csv` | FE1 data with additional fraction interactions |
| `05_feature_dictionary.csv` | Feature names, groups, and formulas |
| `fuel_blend_pipeline_v2.ipynb` | Main cross-validation, tuning, training, and prediction pipeline |
| `fuel_blend_pipeline.ipynb` | Earlier pipeline implementation |
| `v3_forSmallDataset.ipynb` | Alternate smaller-dataset or experimental pipeline |
| `fuel_model.pkl` | Saved trained model package used for test prediction |
| `submission.csv` | Current 500-row submission with 10 predicted properties |
| `submissionV3.csv` | Alternate submission output |
| `PRD Fuel Blend Property Prediction Model.md` | Project requirements and model roadmap |
| `README_data_processing.md` | Detailed data-preprocessing report |

## Running the Project

### 1. Install dependencies

Create a Python environment and install the notebook dependencies:

```bash
pip install pandas numpy scipy scikit-learn lightgbm catboost optuna joblib
```

Jupyter or Google Colab is also required to open the notebooks:

```bash
pip install jupyter
jupyter notebook
```

### 2. Run preprocessing

```bash
python data_preprocessing.py sheltrain.csv .
```

This creates the cleaned datasets and feature dictionaries listed above.

### 3. Run the model

Open `fuel_blend_pipeline_v2.ipynb` in Jupyter or Google Colab and run all cells.

The notebook:

1. Cleans the raw training data.
2. Creates FE1 and FE2 features.
3. Tunes the LightGBM model for each target.
4. Generates five-fold out-of-fold predictions.
5. Builds target-wise NNLS ensemble weights.
6. Trains final models on all clean rows.
7. Saves the model package.
8. Predicts the test data and writes a submission file.

For shorter experiments, the notebook supports an environment variable for the number of Optuna trials:

```bash
N_TRIALS=20 jupyter notebook
```

## Test Prediction Format

The test file must contain the same 55 input columns used for training. The optional `ID` column is not used as a model feature.

The final submission should contain 10 columns:

```text
BlendProperty1,BlendProperty2,BlendProperty3,BlendProperty4,
BlendProperty5,BlendProperty6,BlendProperty7,BlendProperty8,
BlendProperty9,BlendProperty10
```

The submission must contain one prediction row for every test row and must not contain missing values.

## Project Structure

```text
.
|-- sheltrain.csv
|-- shell test.csv
|-- data_preprocessing.py
|-- 01_cleaned_dataset.csv
|-- 02_removed_rows.csv
|-- 03_features_FE1.csv
|-- 04_features_FE2.csv
|-- 05_feature_dictionary.csv
|-- fuel_blend_pipeline.ipynb
|-- fuel_blend_pipeline_v2.ipynb
|-- v3_forSmallDataset.ipynb
|-- fuel_model.pkl
|-- submission.csv
|-- submissionV3.csv
|-- PRD Fuel Blend Property Prediction Model.md
|-- README_data_processing.md
`-- README.md
```

## Course Project Notes

- All reported validation metrics must come from held-out or cross-validation predictions rather than training predictions.
- The five invalid training rows are removed only from model fitting.
- The test file is never filtered or dropped.
- All input feature engineering must be identical during training and test prediction.
- The target columns must not be used as inputs.
