"""Tune using development folds only. Keep holdout predictions separate from full refits."""
from pathlib import Path
import sys
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from loanlens.modeling import model_registry, build_pipeline
from loanlens.evaluation import regression_metrics, classification_metrics

ART = ROOT / "artifacts"
ART.mkdir(exist_ok=True)


def predict(pipe, X, classification):
    return pipe.predict_proba(X)[:, 1] if classification else pipe.predict(X)


def validate(pipe, X, y, folds, classification):
    oof = np.empty(len(y))
    scores = []
    metric = roc_auc_score if classification else r2_score
    for a, b in folds:
        fitted = clone(pipe).fit(X.iloc[a], y.iloc[a])
        oof[b] = predict(fitted, X.iloc[b], classification)
        scores.append(metric(y.iloc[b], oof[b]))
    return np.mean(scores), np.std(scores), oof


def boost_search(pipe, name, X, y, folds, classification):
    """Select depth/rate and round budget from five validation folds."""
    metric = roc_auc_score if classification else r2_score
    for value in ([2, 3, 5] if name == "XGBoost" else [.03, .15]):
        stages, rounds, scores = [], [], []
        for a, b in folds:
            prep = clone(pipe[:-1])
            train = prep.fit_transform(X.iloc[a], y.iloc[a])
            valid = prep.transform(X.iloc[b])
            model = clone(pipe[-1])
            if name == "XGBoost":
                model.set_params(max_depth=value, early_stopping_rounds=30)
                model.fit(train, y.iloc[a], eval_set=[(valid, y.iloc[b])], verbose=False)
                rounds.append(model.best_iteration + 1)
                scores.append(metric(y.iloc[b], predict(model, valid, classification)))
            else:
                model.set_params(learning_rate=value)
                model.fit(train, y.iloc[a])
                preds = model.staged_predict_proba(valid) if classification else model.staged_predict(valid)
                stages.append((y.iloc[b], preds))
        if stages:
            # AdaBoost has no validation callback. Stop at the best mean stage
            # before 20 consecutive rounds without improvement.
            best, high = 0, -np.inf
            for i, outputs in enumerate(zip(*(p for _, p in stages))):
                points = [metric(target, p[:, 1] if classification else p)
                          for (target, _), p in zip(stages, outputs)]
                if np.mean(points) > high:
                    best, high, scores = i, np.mean(points), points
                if i - best >= 20:
                    break
            yield dict(learning_rate=value, n_estimators=best+1), scores
        else:
            yield dict(max_depth=value, n_estimators=int(np.median(rounds))), scores


def main():
    data = pd.read_csv(ROOT / "data/raw/train.csv")
    dev, hold = train_test_split(data, test_size=.2, stratify=data.default_12m, random_state=42)
    targets = ["interest_rate", "default_12m"]
    X, Xt = [frame.drop(columns=targets) for frame in (dev, hold)]
    rows, search, selected = [], [], {}
    for target, registry in zip(targets, model_registry()):
        classification = target == "default_12m"
        task = "classification" if classification else "regression"
        y, yt = dev[target], hold[target]
        splitter = StratifiedKFold if classification else KFold
        folds = list(splitter(5, shuffle=True, random_state=42).split(X, y))
        winner = -np.inf
        for name, (model, scale, poly) in registry.items():
            pipe = build_pipeline(model, X, scale, poly, compact=name == "Logistic_compact")
            candidates = []
            if name == "DecisionTree":
                for depth in [2, 3, 4, 5, 7, 10]:
                    mean, std, _ = validate(pipe.set_params(model__max_depth=depth), X, y, folds, classification)
                    candidates.append((dict(max_depth=depth), mean, std))
            if name in ("AdaBoost", "XGBoost"):
                for params, scores in boost_search(pipe, name, X, y, folds, classification):
                    candidates.append((params, np.mean(scores), np.std(scores)))
            if candidates:
                best = max(candidates, key=lambda item: item[1])
                pipe[-1].set_params(**best[0])
                for params, mean, std in candidates:
                    search.append(dict(task=task, model=name, parameters=json.dumps(params),
                                       mean=mean, std=std, selected=params == best[0]))
            mean, std, oof = validate(pipe, X, y, folds, classification)
            pipe.fit(X, y)
            pred = predict(pipe, Xt, classification)
            metrics = classification_metrics(yt, None, pred) if classification else regression_metrics(yt, pred)
            rows.append(dict(task=task, model=name, CV_mean=mean, CV_std=std,
                             OOB=getattr(pipe[-1], "oob_score_", None), **metrics))
            print(task, name, round(mean, 5), flush=True)
            if name in ("DecisionTree", "RandomForest", "Bagging", "MLP", "Ridge", "Logistic"):
                joblib.dump(pipe, ART / f"dev_{task}_{name}.joblib")
            if mean > winner:
                winner = mean
                selected[task] = name
                best_pipe, best_pred, best_oof = pipe, pred, oof
        pd.DataFrame(dict(id=hold.id, actual=yt, prediction=best_pred)).to_csv(
            ART / f"holdout_{task}.csv", index=False)
        if classification:
            pd.DataFrame(dict(id=dev.id, actual=y, prediction=best_oof)).to_csv(
                ART / "development_oof.csv", index=False)
        final = clone(best_pipe).fit(data.drop(columns=targets), data[target])
        joblib.dump(final, ART / f"best_{task}.joblib")
    table = pd.DataFrame(rows)
    table.to_csv(ART / "model_comparison.csv", index=False)
    table.to_json(ART / "model_comparison.json", orient="records", indent=2)
    pd.DataFrame(search).to_csv(ART / "tuning.csv", index=False)
    (ART / "selected.json").write_text(json.dumps(selected, indent=2))
    print("Full-data refits", selected)


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        main()
