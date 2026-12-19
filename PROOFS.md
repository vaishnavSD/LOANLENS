# LoanLens | Team 12 evidence

[Demo slides](reports/LoanLens_Demo.pdf) · [Model card](MODEL_CARD.md) · [Streamlit app](app.py) · [All model metrics](artifacts/model_comparison.csv)

## 1. EDA and data quality
[Executed notebook](LoanLens_EDA.ipynb) contains distributions, imbalance, outliers, missingness, correlations and eight findings.

## 2. Pipeline
[Features](src/loanlens/features.py) exclude IDs and targets. The [pipeline](src/loanlens/modeling.py) fits encoding, imputation and scaling within [development folds](scripts/train_all.py).

## 3. Regression
[All models](artifacts/model_comparison.csv) compare raw and log targets for linear, polynomial, Ridge, Lasso and Elastic Net. Linear raw CV R² was 0.9540 versus 0.9430 after log transformation. One standard deviation higher credit score corresponds to about 0.65 percentage points lower Ridge pricing with other encoded inputs fixed. Logistic coefficients measure log odds.

[Ridge coefficients](artifacts/coef_regression.csv) · [Logistic coefficients](artifacts/coef_classification.csv) · [Implementation](src/loanlens/modeling.py)

## 4. Trees
[Depth search](artifacts/tuning.csv) selected depth 10 for pricing and 3 for default. Bagging and forest OOB scores were 0.9470 and 0.9473 for R², and 0.9116 and 0.9069 for accuracy. [Rate importance](artifacts/importance_regression.csv) and [risk importance](artifacts/importance_classification.csv) cover all three estimators.

![Pricing tree](reports/figures/tree_regression.png)
![Default tree](reports/figures/tree_classification.png)

## 5. Boosting
[Five-fold grid results](artifacts/tuning.csv) · [Search code](scripts/train_all.py)

AdaBoost evaluates staged predictions with 20-round patience and refits for 80 and 103 stages respectively. XGBoost uses per-fold validation with patience 30, then takes the median best round count (497 and 61).

## 6. Neural networks
[Scaled MLP models](src/loanlens/modeling.py) use hidden layers of 64 and 32 with early stopping. MLP CV R² was 0.9251 versus forest 0.9450. MLP CV AUC was 0.7549 versus forest 0.7584. Neither MLP led its task.

![Pricing curves](reports/figures/learning_regression.png)
![Risk curves](reports/figures/learning_classification.png)

## 7. Evaluation
[24-model comparison](artifacts/model_comparison.csv) · [Model selection and limitations](MODEL_CARD.md) · [Threshold search](artifacts/threshold_cost_analysis.csv) · [Holdout costs](artifacts/holdout_cost.csv)

XGBoost and compact logistic regression led development CV. The cutoff minimizes illustrative costs on development predictions. The uploaded scores remain continuous.

![Holdout ROC and confusion matrix](reports/figures/holdout.png)
![Pricing residuals](reports/figures/residuals.png)
![Fairness](reports/figures/fairness.png)

## Final demo
Run `python -m streamlit run app.py` with the repository dependencies installed. The [app](app.py) loads two pipelines fitted from scratch on the supplied training data. [Read the model card](MODEL_CARD.md) before interpreting the outputs.
