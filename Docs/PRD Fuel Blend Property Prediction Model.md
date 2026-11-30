# PRD: Fuel Blend Property Prediction Model

# 

Nov 9, 2026 · @Chintan

# 

# 

# 

## 1. Overview

**Goal:** a multi-output regression model that predicts 10 fuel-blend properties and ranks first among seven groups on the professor's hidden test set. Ranking is by test-set accuracy (R², MAE, RMSE; exact metric to be confirmed). Each rank below first costs one mark, and the last rank may get zero.

**Approach in one line:** physics-based features, five diverse models, a per-target ensemble, and 5-fold cross-validation (CV) as the stand-in for the hidden test set.

**Status (v1):** ensemble CV R² 0.9811, MAE 0.0878, RMSE 0.1255, measured with only 3 Optuna trials. The v2 roadmap (section 9) targets higher.

**Out of scope:** reinforcement learning (no environment or reward; this is supervised learning), MAPE as a metric (targets sit near zero, so it is unstable).

## 2. Dataset and problem definition

The training file has 2,000 rows and 65 numeric columns; we predict 10 blend properties from 55 inputs.

| Item | Detail |
| --- | --- |
| File | `sheltrain.csv`, 2,000 rows × 65 columns, all float64 |
| Blend composition (5 columns) | `Component{1-5}_fraction`: volume share of each base component |
| Component properties (50 columns) | `Component{i}_Property{k}` (i = 1–5, k = 1–10): per-batch Certificate of Analysis values |
| Targets (10 columns) | `BlendProperty1` to `BlendProperty10`, already standardized (mean ≈ 0, std ≈ 1) |
| Problem type | Multi-output regression |
| Test set | Same inputs without targets (exact file name and format to be confirmed) |

Two facts shape the design. Component properties change from row to row (over 600 unique values per column), so they are real inputs, not constants. Property names are anonymized, so we cannot use a known fuel-blending formula and must learn the mixing rules from data.

## 3. Success metrics

We report all three metrics on out-of-fold (CV) predictions, averaged over the 10 targets. Selection rule: R² first, with MAE and RMSE as tie-breakers and guardrails.

| Metric | Meaning | Direction | v1 result (CV) | v2 target (proposed) |
| --- | --- | --- | --- | --- |
| R² | Share of variance explained | Higher is better | 0.9811 | ≥ 0.985 |
| MAE | Average absolute error (target scale, std ≈ 1) | Lower is better | 0.0878 | ≤ 0.080 |
| RMSE | Root of average squared error; punishes large misses | Lower is better | 0.1255 | ≤ 0.115 |

Acceptance criteria:

- Every reported score comes from CV or a holdout, never from training data.
- A change ships only if mean CV R² improves by at least 0.001 and neither MAE nor RMSE gets worse.
- Weakest target today is `BlendProperty9` (R² 0.9386); strongest is `BlendProperty6` (0.9963). Every other target is above 0.97.

## 4. Data validation and cleaning

The data was already clean; the only real finding is five rows whose component fractions do not sum to 1. We drop them from training.

| Check | Result | Action |
| --- | --- | --- |
| Missing values | 0 | None |
| Duplicate rows | 0 | None |
| Constant columns | 0 | None |
| Outliers (\|z\| > 5) in inputs and targets | None | None |
| Data types | All float64 | No encoding needed |
| Fraction sum ≠ 1 | 5 rows: index 787, 852, 1370, 1526, 1532 (sums 0.07, 0.42, 0.50, 0.82, 0.43) | **Dropped from training** (`DROP_ODD_ROWS = True`) |
| Scaling | Needed only by Ridge, Kernel Ridge, MLP | Done inside each model pipeline (`StandardScaler`); tree models need none |

**Keep vs drop test.** Both variants were scored on the same clean rows (5-fold CV, 2 seeds). Dropping helps slightly: LightGBM 0.9699 to 0.9705, Kernel Ridge 0.9247 to 0.9259. The gain is small (+0.0006 to +0.0012), so the decision is low-risk.

**At prediction time we never drop rows.** Every test row gets a prediction, including any odd ones.

## 5. Feature engineering

For each property k (1 to 10) we add four features built from the five components, giving 40 new columns on top of the 55 inputs (95 features in total).

- **wavg:** weighted average, the sum over components of fraction × property. This is the physical "mixing" signal.
- **wvar:** weighted variance, how far apart the mixed components are.
- **wmax / wmin:** highest and lowest property value among components actually used (fraction > 0).

**Why:** a blend property is mostly a mixture of its parts. Tree models struggle to rebuild a 5-term weighted sum from 50 raw columns, and linear models cannot build it at all. Handing them `wavg` directly raised Ridge from 0.829 to 0.857 R² and LightGBM from 0.949 to 0.963 in the first baseline.

**What we tested and rejected** (5-fold CV, mean R²): extra nonlinear terms (log-exp, squared, cubed and absolute-value mixes) did not help.

| Feature set | Columns | LightGBM | Ridge |
| --- | --- | --- | --- |
| Raw + wavg | 65 | 0.9675 | 0.9022 |
| + wvar, wmax, wmin (**used**) | 95 | 0.9667 | 0.9167 |
| + exp, squared, cubed, abs mixes | 135 | 0.9657 | 0.9121 |

The 95-column set is kept because the linear and kernel models in the ensemble gain from it while LightGBM loses almost nothing.

## 6. Modeling approach

We use five model families whose mistakes differ, so the ensemble can cancel them out.

- **Ridge** (linear): fast baseline, strong when blending is close to linear.
- **Kernel Ridge (RBF):** smooth nonlinear curves; wins the targets that mix smoothly.
- **MLP** (small neural net): a different learning style; earns little weight but costs little.
- **LightGBM:** boosted trees, best at sharp nonlinear patterns such as `BlendProperty5`.
- **CatBoost:** boosted trees with built-in regularization; the best single model on 2,000 rows.

**Why this mix:** boosted trees are the usual winner on tabular data, but here the physics is smooth, so kernel and linear models win several targets. A blend of both families beats either alone. Reinforcement learning does not apply (no environment, no rewards), and large deep networks need far more than 2,000 rows.

&#91;embedded content: v1 notebook run (3 Optuna trials), 5-fold CV, average of 10 targets\]

All models use the same features and folds. CatBoost alone reaches MAE 0.1033 and RMSE 0.1470; the ensemble reaches 0.0878 and 0.1255. XGBoost has not been tested yet (roadmap, section 9).

## 7. Validation strategy: 5-fold CV

The professor's test data is hidden, so CV is our only honest estimate of test accuracy. Scoring a model on rows it trained on would reward memorizing and hide overfitting.

1. Shuffle the 2,000 rows (seed 42) and split them into 5 folds of about 400 rows.
2. For each fold: train on the other four, predict the held-out fold.
3. Stack the five held-out predictions into one out-of-fold (OOF) prediction for every row.
4. Compute R², MAE and RMSE per target on the OOF predictions, then average over the 10 targets.

Some inner steps use 3-fold CV (Optuna and Kernel Ridge grid search) to keep tuning fast.

**Known bias:** hyperparameters and ensemble weights are chosen on the same data, so the 0.9811 is somewhat optimistic. We expect the true test score to be a little lower (our estimate: 0.001 to 0.005). v2 adds a 20% holdout that is never used for tuning, plus repeated CV (5 folds × 2 seeds) to measure this gap.

## 8. Tuning and ensembling

The ensemble beats every single model because the 10 targets behave differently, so no one model wins everywhere.

**Tuning (per target)**

- **LightGBM:** Optuna, 25 trials per target (3-fold CV objective). Search space: trees 200–800, learning rate 0.01–0.1, leaves 4–48, min child samples 5–40, subsample, column sample, L2 penalty.
- **Kernel Ridge:** grid over alpha (0.001, 0.01, 0.1, 1) and gamma (0.001, 0.003, 0.01).
- **CatBoost:** 800 iterations, depth 6, learning rate 0.05 (fixed in v1, tuned in v2).
- **MLP:** two layers (128, 64), three seeds averaged. **Ridge:** built-in alpha search.

**Ensemble (per target):** non-negative least squares (NNLS) on the out-of-fold predictions finds the best weight for each model, then the weights are scaled to sum to 1. Non-negative weights stop the blend from leaning on one model's noise.

**What the weights showed (v1):** Kernel Ridge leads on targets 1, 4, 6 and 10 (smooth, near-linear mixing). CatBoost leads on targets 2 and 8, where Kernel Ridge is a close second. LightGBM leads on targets 3, 5, 7 and 9 (nonlinear). CatBoost contributes 18% to 57% on every target. MLP and Ridge rarely get more than 10%.

**Why NNLS and not a plain average:** an equal average lets weak models drag down the strong ones on each target; per-target weights adapt to the target.

## 9. Roadmap to a higher score (v2)

Run these in order of expected gain per hour. Gains are our estimates and are untested; each experiment must pass the acceptance rule in section 3 (R² up by at least 0.001, MAE and RMSE not worse).

| # | Experiment | Why | Est. gain (R²) | Cost |
| --- | --- | --- | --- | --- |
| 1 | Tune CatBoost with Optuna (depth, learning rate, L2, iterations) | Best single model, still on near-default settings | +0.001 to +0.003 | Medium |
| 2 | Raise LightGBM trials from 25 to 60–100 | v1 numbers came from only 3 trials | +0.001 to +0.002 | Low |
| 3 | Targeted features for `BlendProperty9` (fraction pairs, fraction × property terms) | Weakest target at 0.9386 | +0.002 to +0.005 on that target | Medium |
| 4 | Average 3–5 seeds for LightGBM and CatBoost | Lowers variance | +0.0005 to +0.001 | Low |
| 5 | Add a Gaussian Process or SVR | Kernel Ridge leads four targets and is close behind on two more, so smooth models are valuable | +0.001 to +0.002 | Medium |
| 6 | Add XGBoost | Another tree flavor for diversity | ≤ +0.002 | Low |
| 7 | Ridge meta-model stacking instead of NNLS | May find better blends | ≤ +0.001 | Low |
| 8 | 20% holdout plus 5×2 repeated CV | Not a gain: gives the honest score and checks the optimism gap | n/a | Low |

**Do not:** add complex deep networks (MLP already earns a tiny weight on 2,000 rows), or keep tuning until CV stops moving. Too much tuning on 2,000 rows overfits the CV itself.

## 10. Execution runbook and deliverables

Run in Google Colab (free tier is enough). The notebook `fuel_blend_pipeline.ipynb` implements every step; `Runtime > Run all` does steps 1 to 8.

1. **Setup:** install `lightgbm`, `catboost`, `optuna`; seed 42, 5 folds, 25 Optuna trials per target.
2. **Load:** upload `sheltrain.csv`; print shape, missing values and duplicates.
3. **Clean:** drop the 5 rows whose fractions do not sum to 1.
4. **Features:** build the 95-column set (section 5).
5. **Tune:** Optuna for LightGBM and a grid for Kernel Ridge, per target.
6. **Cross-validate:** 5-fold out-of-fold predictions for Ridge, Kernel Ridge, MLP, LightGBM and CatBoost.
7. **Ensemble:** NNLS weights per target; review the R², MAE and RMSE tables.
8. **Final fit:** train every model on all clean rows and save `fuel_model.pkl`.
9. **Test day:** upload the test CSV and run `predict(test_csv)` to write `submission.csv` (10 `BlendProperty` columns, one row per test row).

**Runtime:** about 25 to 30 minutes at 25 trials on a 2-CPU Colab machine (our 3-trial test run took about 11 minutes). Run it fully once before test day.

**Deliverables:** `fuel_blend_pipeline.ipynb`, `fuel_model.pkl`, `submission.csv`.

**Test-day checklist**

- [ ] Confirm the metric (R², MAE or RMSE) and the submission format with the professor.
- [ ] Test columns match the training input columns (same names, same order not required).
- [ ] Compare test input ranges with train (min, max, fraction sums) before predicting.
- [ ] Output has no NaN, 10 target columns, and the same row count as the test file.
- [ ] Keep a copy of the notebook and `fuel_model.pkl` before any v2 changes.

## 11. Risks and open questions

| Risk | Impact | Mitigation |
| --- | --- | --- |
| CV score is optimistic (tuning and weights use the same data) | Test score a little below 0.9811 | 20% untouched holdout and 5×2 repeated CV in v2 |
| Test inputs differ from training (ranges, odd fraction sums) | Large errors on a few rows | Compare test and train min, max and fraction sums before predicting; never drop test rows |
| Test file has different column names | `predict()` fails | Check names first; `predict()` selects the saved feature list |
| Over-tuning on 2,000 rows | CV gains that do not carry to the test | Acceptance rule in section 3; stop when gains fall under 0.001 |
| Professor's metric is not R² | Optimizing the wrong thing | Report R², MAE and RMSE; the ensemble minimizes squared error, which favors R² and RMSE, so MAE is checked separately |
| Colab disconnects mid-run | Lost progress | Save `fuel_model.pkl` after the final fit; re-run in stages if needed |

**Open questions**

- [ ] Which metric ranks the groups: R², MAE or RMSE?
- [ ] What are the test file's name and format, and does it include all 55 input columns?
- [ ] Is there a deadline for the submission, and how long after the test file arrives?
