"""Compare challengers without changing the original submission or model files."""
from pathlib import Path
import sys
import json
import hashlib

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from loanlens.audit import combined_score
from predict import make_submission

OUT = ROOT / "submissions"
BASE = OUT / "public_81_5"
ART = ROOT / "artifacts"
DATA = ROOT / "data/raw"
SEEDS = (42, 73, 109, 161, 239)


def designs(d, task):
    """Fixed transforms only. Scaling and fitting happen inside each fold."""
    b = 12 * d.loan_amount_lakh / (d.income_lakh * d.tenure_months)
    gig = (d.employment == "Gig worker").astype(float)
    u = d.credit_utilisation_pct
    if task == "regression":
        # Step changes suggested by the development pricing residuals.
        frame = pd.DataFrame(dict(gig=gig, late=d.past_delinquencies,
                                  utilization=u, missing=d.credit_score.isna(),
                                  relationship=d.bank_relationship_yrs.clip(upper=10)))
        for cut in (650, 700, 750, 800):
            frame[f"above_{cut}"] = d.credit_score.ge(cut)
        for purpose in ("Car", "Education", "Gold", "Home", "Personal"):
            frame[purpose] = d.loan_purpose.eq(purpose)
        return {
            "bands": frame.assign(log_burden=np.log1p(b)),
            "capped": frame.assign(burden=b.clip(upper=2), high_util=(u-55).clip(lower=0)),
            "piecewise": frame.assign(burden=b.clip(upper=3), high_util=(u-60).clip(lower=0),
                                      excess=(b-.5).clip(lower=0, upper=1.5)),
        }

    core = pd.DataFrame(dict(credit=d.credit_score.fillna(740), missing=d.credit_score.isna(),
                             late=d.past_delinquencies, utilization=u, home=d.owns_house))
    family = core.assign(gig=gig, dependents=d.dependents)
    excess = (b-.5).clip(lower=0)
    return {
        "gig": core.assign(burden=b, gig=gig),
        "family": family.assign(burden=b),
        "excess": core.assign(burden=excess),
        "excess_gig": core.assign(burden=excess, gig=gig),
        "excess_family": family.assign(burden=excess),
        "high_util": family.assign(burden=excess, high_util=(u-60).clip(lower=0)),
        "no_home": family.drop(columns="home").assign(burden=excess),
        "credit_only": core.drop(columns="home").assign(burden=excess),
        "taper": family.assign(burden=excess.clip(upper=5), high_util=(u-65).clip(lower=0)),
    }


def predict(train, valid, task, baseline):
    regression = task == "regression"
    target = "interest_rate" if regression else "default_12m"
    y = train[target]
    inputs = designs(train, task)
    outputs = designs(valid, task)
    model = make_pipeline(StandardScaler(), Ridge(alpha=1) if regression else LogisticRegression())
    predictions = {}
    for key in inputs:
        model.fit(inputs[key], y)
        predictions[key] = (model.predict(outputs[key]) if regression
                            else model.predict_proba(outputs[key])[:, 1])
    if baseline is not None:
        features = train.drop(columns=["interest_rate", "default_12m"])
        other = valid.drop(columns=["interest_rate", "default_12m"], errors="ignore")
        fitted = clone(baseline).fit(features, y)
        predictions["original"] = (fitted.predict(other) if regression
                                   else fitted.predict_proba(other)[:, 1])
    frame = pd.DataFrame(predictions, index=valid.index)
    if regression:
        frame["blend"] = frame[["bands", "capped", "piecewise"]].mean(axis=1)
    else:
        frame["blend"] = frame[["original", "gig", "excess", "excess_family"]].mean(axis=1)
    return frame


def evaluate(dev, task, baseline):
    reg = task == "regression"
    target = "interest_rate" if reg else "default_12m"
    metric = r2_score if reg else roc_auc_score
    split = KFold if reg else StratifiedKFold
    rows = []
    for seed in SEEDS:
        folds = split(n_splits=5, shuffle=True, random_state=seed)
        for fold, (a, b) in enumerate(folds.split(dev, dev[target])):
            valid = dev.iloc[b]
            preds = predict(dev.iloc[a], valid, task, baseline)
            for name, values in preds.items():
                rows.append(dict(seed=seed, fold=fold, model=name, score=metric(valid[target], values)))
        print(task, seed, "done", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(ART / f"challenger_{task}.csv", index=False)
    by_seed = table.groupby(["seed", "model"]).score.mean().unstack()
    print(by_seed.mean().sort_values(ascending=False))
    print("Repeat wins over original", by_seed.gt(by_seed.original, axis=0).sum())
    return by_seed.mean().idxmax()


def main():
    data = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    template = pd.read_csv(DATA / "sample_submission.csv")
    # A fresh checkout can use the fitted pipelines and CSV produced by run.py.
    saved = BASE if BASE.is_dir() else OUT
    models = BASE if BASE.is_dir() else ART
    original = pd.read_csv(saved / "loanlens_submission.csv")
    if not test.id.equals(original.id):
        raise ValueError("Baseline ID order differs from test")
    dev, hold = train_test_split(data, test_size=.2, random_state=42, stratify=data.default_12m)
    winners, check, final = {}, {}, {}
    for task in ("regression", "classification"):
        baseline = joblib.load(models / f"best_{task}.joblib")
        winners[task] = evaluate(dev, task, baseline)
        check[task] = predict(dev, hold, task, baseline)
        final[task] = predict(data, test, task, baseline)
        col = "interest_rate" if task == "regression" else "default_12m"
        np.testing.assert_allclose(final[task].original, original[col], atol=1e-6)
    scores = {}
    for label in ("original", "challenger"):
        r, c = (("original", "original") if label == "original"
                else (winners["regression"], winners["classification"]))
        r2 = r2_score(hold.interest_rate, check["regression"][r])
        auc = roc_auc_score(hold.default_12m, check["classification"][c])
        scores[label] = dict(R2=r2, AUC=auc, combined=combined_score(r2, auc))
    print(winners, scores)
    out = make_submission(test, template, final["regression"][winners["regression"]].to_numpy(),
                          final["classification"][winners["classification"]].to_numpy())
    path = OUT / "loanlens_challenger.csv"
    out.to_csv(path, index=False)
    result = dict(winners=winners, holdout=scores, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (ART / "challenger.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        main()
