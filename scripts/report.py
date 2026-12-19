"""Assemble a self-contained, printable case study from run outputs."""
from pathlib import Path
import sys
import json
from base64 import b64encode
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from loanlens.audit import combined_score

A = ROOT / "artifacts"
R = ROOT / "reports"


def read(name):
    return pd.read_csv(A / (name + ".csv"))


def plot(name, alt):
    encoded = b64encode((R / "figures" / (name + ".png")).read_bytes()).decode()
    return f'<img alt="{alt}" src="data:image/png;base64,{encoded}">'


def table(df, decimals=3):
    return '<div class="scroll">' + df.round(decimals).to_html(index=False, border=0, na_rep="–") + '</div>'


def fairness(key):
    data = read("fairness_" + key)
    hi, lo = data.loc[data.FPR.idxmax()], data.loc[data.FPR.idxmin()]
    gap = 100*(hi.FPR-lo.FPR)
    for col in ["actual", "flagged", "approval", "recall", "FPR"]:
        data[col] = data[col].map(lambda v: f"{v:.1%}")
    return (table(data) + f"<p>The highest false-positive rate was in {str(hi.group).removesuffix('.0')} "
            f"({int(hi.FP)} of {int(hi.n-hi.defaults)} non-defaulters), {gap:.1f} percentage "
            f"points above {str(lo.group).removesuffix('.0')} ({int(lo.FP)} of {int(lo.n-lo.defaults)}).</p>")


def diagnostic(task):
    weights = read("importance_" + task).sort_values("RandomForest", ascending=False)
    label = "Rate" if task == "regression" else "Default"
    return f"""
    <h3>{label} models</h3>
    <p>The leading forest predictor was <b>{weights.feature.iloc[0]}</b>
    ({weights.RandomForest.iloc[0]:.1%} of impurity reduction). Continuous variables have more
    possible cut points, so these rankings can favor them.</p>
    {plot("tree_"+task, label+" decision tree")}
    <div class="pair">{plot("importance_"+task, label+" importance")}
    {plot("coef_"+task, label+" coefficients")}</div>
    {plot("learning_"+task, label+" MLP curves")}"""


models = read("model_comparison")
selected = json.loads((A / "selected.json").read_text())
reg, clf = [models[(models.task == task) & (models.model == selected[task])].iloc[0]
            for task in ("regression", "classification")]
score = combined_score(reg.R2, clf.ROC_AUC)
cv = combined_score(reg.CV_mean, clf.CV_mean)
raw = models[models.model == "Linear"].iloc[0]
log = models[models.model == "Linear_log"].iloc[0]
coef = read("coef_regression").set_index("feature").coefficient
odds = read("coef_classification").set_index("feature").coefficient
models["CV ± SD"] = [f"{m:.4f} ± {s:.4f}" for m, s in zip(models.CV_mean, models.CV_std)]
models = models[["task", "model", "CV ± SD", "OOB", "RMSE", "MAE", "R2",
                 "Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]]
models.columns = ["Task", "Model", "CV ± SD", "OOB", "RMSE", "MAE", "R²",
                  "Acc.", "Prec.", "Recall", "F1", "AUC"]
tuning = read("tuning")
cost = read("holdout_cost")
chosen, base = cost.iloc[0], cost.iloc[1]
bands = read("bands")
history = read("credit_history")
numeric = read("eda_numeric").rename(columns={"Unnamed: 0": "feature"})
data = pd.read_csv(ROOT / "data/raw/train.csv")
purpose = data.groupby("loan_purpose").interest_rate.mean().sort_values()
res = read("holdout_regression")
error = res.actual - res.prediction
submission = pd.read_csv(ROOT / "submissions/loanlens_submission.csv")

final_coefficients = ""
if selected["classification"].startswith("Logistic"):
    final_coefficients = ("<h3>Final classifier coefficients</h3><p>Log-odds changes for a one-standard-deviation "
                          "increase in each numeric input after refitting on all 4,000 rows. Positive values "
                          "increase modeled risk with the remaining inputs held fixed.</p>"
                          + table(read("selected_coefficients"), 4))

css = """
*{box-sizing:border-box}body{margin:auto;background:#eff4f6;color:#173456;font:16px/1.55 'Segoe UI',Arial,sans-serif}
main{max-width:1170px;margin:auto;background:white;padding:4%}header{border-top:6px solid #10877a;padding-top:22px}
h1{font-size:clamp(36px,6vw,70px);letter-spacing:-2px;line-height:1;margin:18px 0}
h2{margin-top:40px;border-top:1px solid #c2d6da;padding-top:24px}h3{color:#087e77}
small{letter-spacing:2px;font-weight:bold;color:#087e77}p{max-width:90ch}img{display:block;max-width:100%;margin:20px auto}
.stats,.pair{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}.pair{grid-template-columns:1fr 1fr}
.pair img{width:100%;align-self:center}.stats div{background:#e4f5f0;padding:16px}
strong{display:block;font-size:30px;color:#086b63}.scroll{overflow:auto}table{font:13px/1.5 'Segoe UI',Arial,sans-serif;
width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:6px}th{background:#173456;color:white}
td:first-child,th:first-child{text-align:left}tr:nth-child(even){background:#edf4f6}
aside{padding:16px;border-left:4px solid #d37349;background:#fdf4ee}
@media(max-width:650px){.stats,.pair{grid-template-columns:1fr}}
@media print{@page{size:A4 landscape;margin:12mm}body,main{background:white;padding:0;font-size:11pt}
table{font-size:8pt}img{max-height:145mm}h2,h3{break-after:avoid}img,tr,.pair,.stats{break-inside:avoid}
.scroll{overflow:visible}th{color:#173456;background:#eee}section{break-before:page}}
"""
html = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LoanLens | Retail lending case study</title><style>{css}</style>
<main><header><small>PS5 &nbsp; / &nbsp; RETAIL LENDING</small><h1>LoanLens</h1>
<h3>Learning historical pricing and estimating default risk over 12 months</h3></header>
<div class="stats"><div>Holdout R²<strong>{reg.R2:.4f}</strong>{reg.model}</div>
<div>Holdout ROC-AUC<strong>{clf.ROC_AUC:.4f}</strong>{clf.model}</div>
<div>Local combined score<strong>{score:.2f} / 100</strong>Checkpoint 77.8</div></div>
<p>The selected pricing model missed the historical rate by {reg.MAE:.3f} percentage points on
average in absolute terms. The classifier ranked a randomly chosen defaulter above a
non-defaulter in approximately {clf.ROC_AUC:.1%} of holdout pairs, counting ties as half.</p>
<p>The challenge awards 50 × max(0, R²) + 50 × max(0, 2 × AUC − 1).
The holdout estimate is {score-74.5:+.2f} points relative to the supplied 74.5 baseline and
{score-77.8:+.2f} relative to the checkpoint. Combining the development CV means gives {cv:.2f}.
Hidden labels are unavailable, so only the organizer can determine the leaderboard result.</p>
<aside>Educational analysis. Historical pricing may reflect existing biases. The scores and
illustrative policy require independent validation and calibration before any real credit use.</aside>

<h2>01 &nbsp; Borrower profile</h2>
<p>{len(data):,} labeled applications include {data.default_12m.sum()} defaults ({data.default_12m.mean():.2%}).
Always predicting repayment would yield {1-data.default_12m.mean():.2%} accuracy but zero default recall.
There are {data.duplicated().sum()} duplicate rows. All {data.isna().sum().sum()} missing cells are credit scores.
We treat a missing score as new to credit per the case study. That segment defaulted at
{history.defaults.iloc[1]:.2%} versus {history.defaults.iloc[0]:.2%} for borrowers with scores.</p>
{table(bands.rename(columns={"rate":"Mean annual rate (%)","defaults":"Default fraction"}))}
<p>{purpose.index[-1]} loans had the highest mean rate ({purpose.iloc[-1]:.2f}%) and
{purpose.index[0]} loans the lowest ({purpose.iloc[0]:.2f}%). These are descriptive differences.</p>
{plot("rate_by_band","Interest rate by credit band")}
<div class="pair">{plot("rate_by_purpose","Rate by purpose")}{plot("default_by_employment","Defaults by employment")}</div>
<h3>Skew and outlier review</h3>
{table(numeric[numeric.feature.isin(["loan_amount_lakh","income_lakh","credit_score","interest_rate"])])}
<p>Low and high are the quartiles extended by 1.5 times the interquartile range.
Flagged loans remain in the sample because size alone does not establish a recording error.
Log income and log(1 + payment burden) give linear models alternatives to raw skewed inputs.</p>
<div class="pair">{plot("dist_loan_amount_lakh","Loan size")}{plot("dist_income_lakh","Income")}</div>

<section><h2>02 &nbsp; Design and model selection</h2>
<p>We reserved a stratified 20% holdout (800 applicants, seed 42) for both tasks. On the other
3,200 rows we selected models by mean five-fold R² or stratified ROC-AUC. We reused development
folds for tuning, so CV results may be optimistic. Earlier project experiments also used this
dataset. Only the hidden test set provides a fresh external comparison.</p>
<p>Each pipeline drops IDs and both outcomes. Features include loan divided by annual income,
a missing-score indicator and credit bands. Training folds supply numeric medians, categorical
modes, one-hot categories and scaling parameters. Linear and neural models scale numeric inputs.
The polynomial model expands numeric predictors through degree two.</p>
<aside><b>FOIR limitation.</b> Existing EMIs range from 0 to 5 with no verified rupee amounts.
We treat them as counts and also divide the count by annual income in lakh. For the proposed
loan, we estimate monthly EMI as principal × 0.01 / (1 − 1.01<sup>−months</sup>) using a fixed
12% nominal annual scenario. Dividing by monthly income gives a proxy. True total FOIR needs
monthly amounts for existing obligations. The observed target rate never enters this calculation.</aside>
<p>The compact logistic alternative uses credit score, new-to-credit status, past delinquencies,
credit utilization, home ownership and principal divided by term and monthly income. The last
feature measures burden before interest. The full logistic comparator balances classes.</p>
<h3>Selected settings</h3>
{table(tuning[tuning.selected].drop(columns="selected"),4)}
<p>Tree depths tested were 2, 3, 4, 5, 7 and 10. AdaBoost tested rates 0.03 and 0.15 with up
to 150 stages. Validation scoring stopped after 20 stages without improvement and the final fit
used the best stage count. XGBoost tested depths 2, 3 and 5 with up to 500 trees. Each fold
stopped after 30 rounds without RMSE or AUC improvement. The median best round count was used
for fixed-budget CV and refitting. The search table reports fold-specific stopping results.</p></section>

<section><h2>03 &nbsp; All {len(models)} candidates</h2>
<p>CV shows mean ± population standard deviation. Out-of-bag (OOB) scores are R² for regression
and accuracy for classification. Other columns use holdout predictions, with a fixed 0.50
classification cutoff for comparison. RMSE and MAE are percentage points.</p>
{table(models,4)}
<p>Linear regression achieved CV R² {raw.CV_mean:.4f} on the raw target and {log.CV_mean:.4f}
when trained on log rates and exponentiated for prediction. The same comparison covers polynomial,
Ridge, Lasso and Elastic Net fits. All reported errors are on the original scale.</p></section>

<section><h2>04 &nbsp; Model interpretation</h2>
<p>With other encoded inputs fixed, one training standard deviation more in credit score
corresponds to {coef.credit_score:+.3f} percentage points in Ridge. A standard deviation more in
utilization corresponds to {coef.credit_utilisation_pct:+.3f} points. In the balanced logistic
model, the corresponding credit-score coefficient is {odds.credit_score:+.3f} in log odds.
Category coefficients compare with the omitted first level. Correlated terms such as score
and score band limit interpretation. These associations do not establish causation.</p>
<p>Each MLP has 64 and 32 hidden units. Training stops on an internal validation score plateau
or after 500 epochs. Validation accuracy can hide poor minority-class recall.</p>
{diagnostic("regression")}{diagnostic("classification")}{final_coefficients}</section>
<section><h2>05 &nbsp; Error analysis and approval simulation</h2>
<p>Mean signed residual was {error.mean():+.3f} percentage points. The 95th percentile of absolute
error was {error.abs().quantile(.95):.3f} points. Positive residuals indicate underprediction.</p>
{plot("residuals","Rate residuals against fitted values")}
<p>For this simulation approve scores below <b>{chosen.threshold:.2f}</b> and flag scores at
or above it. This threshold minimized development out-of-fold cost on a 0.01 grid with ties
resolved toward the lower threshold. We assume five units per missed default (FN) and one per
rejected good borrower (FP). The cost ratio is illustrative.</p>
{table(cost)}
<p>The selected rule missed {int(chosen.FN)} defaults and rejected {int(chosen.FP)} good
borrowers. Its holdout cost was {int(chosen.cost)} units versus {int(base.cost)} at 0.50.
The selected rule detected {chosen.TP/(chosen.TP+chosen.FN):.1%} of defaults.</p>
{plot("holdout","Holdout ROC and confusion matrix")}{plot("cost","Development cost by cutoff")}</section>
<section><h2>06 &nbsp; Fairness review</h2>
<p>All groups use the same {chosen.threshold:.2f} threshold. Actual and flagged are the observed
and predicted default rates. FPR measures the share of non-defaulters incorrectly flagged.</p>
<h3>Employment</h3>{fairness("employment")}
<h3>City tier</h3>{fairness("city_tier")}
{plot("fairness","Group default, flag and error rates")}
<p>Unequal false-positive rates show that the simulated rule burdens some groups more heavily.
This raises a fairness concern. A single split with few defaults in some groups cannot establish
unfair treatment or its cause. Check uncertainty, calibration and stability on a larger independent
sample before considering this policy.</p>
<h2>07 &nbsp; Submission</h2>
<p>After model selection we refit both pipelines on all labeled applications. The CSV contains
{submission.shape[0]:,} rows in template ID order with annual percentage rates and continuous
default scores for ROC-AUC. The simulated cutoff is used only for analysis.</p>
<p>Source: Saarthi360 PS5 LoanLens training, test and submission template files. The project
archive includes the download script, training code, tests and supporting tables.</p></section></main></html>"""
(R / "LoanLens.html").write_text(html, encoding="utf-8")
print(f"Holdout {score:.3f} | CV {cv:.3f} | reports/LoanLens.html")
