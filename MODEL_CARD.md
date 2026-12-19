# LoanLens model card

## Scope and data

Team 12, Saarthi360 PS5. The models estimate historical annual pricing and rank 12-month default risk for educational use. Only the supplied 4,000 labeled applications were used to fit models. The 1,500 unlabeled applications were used for prediction. No external trained weights, AutoML or manually assigned labels were used.

The labeled set contains 390 defaults and 220 missing scores. Missing scores receive a new-to-credit indicator. Existing EMI amounts are unavailable, so the proposed-payment ratio is a proxy for total FOIR. IDs and both outcomes are excluded from predictors.

## Selection and results

A stratified 80/20 split with seed 42 reserved 800 rows. We selected the highest mean five-fold development score per task. The same folds informed tuning, so CV estimates can be optimistic. The saved pipelines were then refitted on all labeled rows.

| Task | Selected model | Development CV | Holdout |
|---|---|---|---|
| Annual rate | XGBoost | R² 0.9566 ± 0.0011 | R² 0.9600, RMSE 0.481 and MAE 0.387 percentage points |
| Default | Compact logistic regression | AUC 0.7902 ± 0.0375 | AUC 0.7807, accuracy 0.9138, precision 0.7368, recall 0.1795 and F1 0.2887 at 0.50 |

The logistic model uses credit score, missing score, past delinquencies, utilization, principal burden and home ownership. The leaderboard file retains continuous scores. The optional challenger experiment is separate from this app and the selected submission.

## Limits and fairness

At an illustrative cost of five units per missed default and one per false flag, development out-of-fold predictions selected 0.18. On holdout this missed 46 defaults and flagged 69 non-defaulters, costing 299 units versus 325 at 0.50. These costs are assumptions.

At 0.18, false-positive rates ranged from 4.38% for self-employed borrowers to 12.44% for salaried borrowers and from 8.26% to 10.28% across city tiers. These disparities warrant investigation. Small subgroup counts limit conclusions. Historical pricing may encode bias, validation is random rather than temporal, and risk calibration and stability need independent testing. Never use this demonstration for real approvals.

[Comparison](artifacts/model_comparison.csv) · [Employment](artifacts/fairness_employment.csv) · [City tier](artifacts/fairness_city_tier.csv) · [App](app.py)

Run `python run.py` after installing dependencies to regenerate the evidence. Launch with `python -m streamlit run app.py`. Only load model binaries from a trusted checkout.
