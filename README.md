# LoanLens · PS5 retail lending case study

LoanLens estimates the annual interest rate assigned by a lender and ranks applicants by the likelihood of a default within 12 months. These are educational models for a labeled case study. They are unsuitable for real loan decisions without additional validation.

## Judges and step proofs

[Step evidence](PROOFS.md) · [Demo slides](reports/LoanLens_Demo.pdf) · [Model card](MODEL_CARD.md) · [Prediction app](app.py)

Use Python 3.12. After installing dependencies, regenerate the training results, plots, slides and CSV with `python run.py`. Launch the demo with `python -m streamlit run app.py`. The included pipelines were fitted locally using only the case study training CSV. The challenger is a separate experiment and is not used by the app.

## Step 5 — Boosting with AdaBoost and XGBoost

[artifacts/tuning.csv](artifacts/tuning.csv) contains the five-fold grid search results.
[Model definitions](src/loanlens/modeling.py#L40-L71) · [Training and early stopping](scripts/train_all.py#L38-L71) · [Grid selection and refitting](scripts/train_all.py#L74-L126) · [Fixed-round comparison](artifacts/model_comparison.csv)

We trained AdaBoostRegressor and XGBRegressor for `interest_rate`, and AdaBoostClassifier and XGBClassifier for `default_12m`. Each candidate uses the same five development folds per task, stratified for classification. The preprocessing pipeline fits on each training fold. The 800-row holdout stays outside the search.

| Selected model | Target | Grid winner | Rounds | Search mean ± SD |
|---|---|---|---:|---|
| AdaBoostRegressor | interest_rate | learning rate 0.15 | 80 | R² 0.7664 ± 0.0097 |
| AdaBoostClassifier | default_12m | learning rate 0.15 | 103 | AUC 0.7662 ± 0.0174 |
| XGBRegressor | interest_rate | depth 3 | 497 | R² 0.9567 ± 0.0011 |
| XGBClassifier | default_12m | depth 3 | 61 | AUC 0.7823 ± 0.0194 |

**AdaBoost** tested learning rates 0.03 and 0.15 with up to 150 rounds. The initial fit builds the sequence of estimators. We evaluate staged predictions and stop searching after 20 rounds without improvement in the mean validation score. The final fit uses the selected number of estimators.

```python
# scripts/train_all.py — boost_search, AdaBoost branch
model.set_params(learning_rate=value)
model.fit(train, y.iloc[a])
preds = model.staged_predict_proba(valid) if classification else model.staged_predict(valid)
stages.append((y.iloc[b], preds))
```

**XGBoost** tested depths 2, 3 and 5 with up to 500 rounds. Each fold monitors validation RMSE or AUC and uses 30-round early stopping. We take the median best round count for refitting. The comparison table evaluates that fixed count, so its CV scores can differ from the fold-specific search scores above.

```python
# scripts/train_all.py — boost_search, XGBoost branch
model.set_params(max_depth=value, early_stopping_rounds=30)
model.fit(train, y.iloc[a], eval_set=[(valid, y.iloc[b])], verbose=False)
rounds.append(model.best_iteration + 1)
```

Run `python run.py` to regenerate the CSV. Filter the model column to AdaBoost or XGBoost and selected to True to find the four rows above.

## Hand-in files

| File | Use |
| --- | --- |
| [loanlens_submission.csv](submissions/loanlens_submission.csv) | Upload this file to the prediction leaderboard. It follows the sample template and contains continuous default scores. |
| [LoanLens.html](reports/LoanLens.html) | Open locally in a browser for the full analysis, results, charts, limitations and fairness review. No server or internet connection is needed. |
| [LoanLens_PS5.zip](submissions/LoanLens_PS5.zip) | Hand in this archive if source and documentation are requested. It includes the report, CSV, aggregate tables, tests and source. |
| [model_comparison.csv](artifacts/model_comparison.csv) | Inspect all 24 candidate results. |

Generated files are produced locally by the runner. The project ZIP omits the raw datasets and local environment. Extract the archive before running the code. A source checkout may need a full run to create the generated files.

## Reproduce on Windows

Use Python 3.12. Open PowerShell in the extracted folder containing `run.py`. For the original project location start with `Set-Location "$HOME\OneDrive\Desktop\LOANLENS"`.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py
```

On Linux or macOS replace `.\.venv\Scripts\python.exe` with `.venv/bin/python`. The runner uses the calling interpreter, runs the tests first and stops on errors. The pinned packages reflect the Python 3.12 environment used for the report. The neural networks use scikit-learn.

With an existing environment, just run the last command. For tests alone use `python -m unittest discover -s tests -v` in the environment. After the full run, `python scripts/predict.py` regenerates predictions using the two local model files. Load only trusted model files.

## Data and model design

The download script retrieves the public Saarthi360 PS5 data when files are absent. For offline use, save [train.csv](https://cdacmum.github.io/Saarthi360/datasets/hackml/loanlens/train.csv), [test.csv](https://cdacmum.github.io/Saarthi360/datasets/hackml/loanlens/test.csv) and [sample_submission.csv](https://cdacmum.github.io/Saarthi360/datasets/hackml/loanlens/sample_submission.csv) in `data/raw/`.

- **EDA** covers missingness, default imbalance, skew, IQR outliers and pricing by credit band and purpose. Outliers are retained. Blank credit scores form the new-to-credit group.
- **Features** exclude IDs and both labels. Loan-to-income uses annual income. Existing EMIs take values 0–5 and are assumed to be counts. Monthly payment amounts are unavailable. The proposed-loan EMI proxy uses a fixed 12% nominal annual scenario divided into monthly periods. Actual total fixed obligations to income (FOIR) cannot be recovered from counts. The compact logistic model uses principal-only monthly burden.
- **Validation** uses one stratified 80/20 split with seed 42 and five development folds. The pipeline fits imputation, scaling and encoding inside each fold. Regression uses R² and classification uses ROC-AUC. The top CV means select the final estimators. The holdout is excluded from the selection code. Development CV is used for both tuning and ranking, so it is not an independent test.
- **Model ladder** includes five linear families on raw and log rates, two logistic variants, tuned trees, bagging, forests, AdaBoost, XGBoost and early-stopped MLPs. AdaBoost uses staged validation with patience 20. XGBoost stops on fold validation with patience 30. The search records and diagnostic tables are in `artifacts/`.
- **Threshold policy** uses development out-of-fold predictions and illustrative costs of five units per missed default and one per rejected non-defaulter. The cost and group audit uses separate holdout predictions at the chosen cutoff. The upload keeps continuous scores.
- **Score** is 50 × max(0, R²) + 50 × max(0, 2 × ROC-AUC − 1). The supplied baseline is 74.5 and the target is 77.8. Local results are estimates. The organizer holds the test labels.
- **Refit** uses all 4,000 labeled rows after selection. Predictions are matched back to 1,500 template IDs. The packager checks the output schema, numeric ranges, model counts, embedded charts and ZIP integrity.

## Script order

`download_data.py` → `run_eda.py` → `train_all.py` → `predict.py` → `fairness_threshold.py` → `diagnostics.py` → `report.py` → `slides.py` → `package.py`. All scripts live in `scripts/`. The top-level runner executes this sequence.
