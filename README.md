# LoanLens — Retail Lending Intelligence

LoanLens learns a lender's historical pricing and estimates 12-month borrower default risk. It is an educational ML case study with two targets: regression (`interest_rate`) and binary classification (`default_12m`).

> Models are decision-support experiments, not credit decisions. Validate fairness, calibration, stability and applicable lending rules before real-world use.

## Dataset
The Saarthi360 CSVs are downloaded when needed. Put files in `data/raw/` or run `python scripts/download_data.py`. Expected: train.csv, test.csv, sample_submission.csv.

## Setup
Python 3.10+ recommended.
```bash
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_data.py
```

## Run
```bash
python scripts/run_eda.py
python scripts/train_all.py
python scripts/predict.py
```

## Structure
```
data/raw/                 # source CSVs (not committed)
artifacts/                # fitted pipelines + metrics (not committed)
reports/figures/          # EDA and evaluation plots
submissions/
src/loanlens/
  features.py             # feature engineering
  modeling.py             # preprocessing and model registry
  evaluation.py           # metrics, CV and plots
scripts/
  download_data.py
  run_eda.py
  train_all.py
  predict.py
tests/
```

## Workflow
1. EDA: types, missingness, skew, outliers, pricing patterns and default imbalance.
2. Features: FOIR, loan-to-income, credit-score bands and new-to-credit flag.
3. Pipelines: imputation, scaling and one-hot encoding fitted inside each CV fold.
4. Regression: Linear, Polynomial, Ridge, Lasso, Elastic Net, Tree, Bagging, Random Forest, AdaBoost, optional XGBoost and MLP.
5. Classification: Logistic Regression and corresponding tree, ensemble, boosting and MLP families.
6. Evaluation: 5-fold CV, holdout metrics, residuals, confusion matrix and ROC curve.
7. Threshold analysis: compare missed-default cost with rejected-good-borrower cost.
8. Fairness: compare selection rates, recall, false-positive rates and sample sizes by employment and city tier.

## Leaderboard metric
`Gini = max(0, 2 × ROC_AUC - 1)`

`Score = 50 × max(0, R²) + 50 × Gini`

Challenge baseline: 74.5; checkpoint target: 77.8. Evaluate on CV/holdout, never tune against hidden test labels.

## Important
- Default is imbalanced (~10% positives): ROC-AUC is primary, but inspect recall, precision and confusion matrix.
- Missing credit scores are preserved as `new_to_credit` before imputation.
- Do not use post-origination or target-derived predictors.
- The supplied test set has no labels. Use train holdout/CV for honest evaluation.
