"""Generate development-model diagnostics and holdout plots."""
from pathlib import Path
import sys
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import RocCurveDisplay, ConfusionMatrixDisplay
from sklearn.tree import plot_tree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
A = ROOT / "artifacts"
F = ROOT / "reports/figures"
F.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlepad": 12, "font.size": 10})
teal, navy, red = "#087e77", "#173456", "#c55235"
winners = json.loads((A / "selected.json").read_text())


def save(fig, name):
    fig.tight_layout(pad=1.5)
    fig.savefig(F / (name + ".png"), bbox_inches="tight", dpi=135)
    plt.close(fig)


def names(pipe):
    return [s.split("__", 1)[1] for s in pipe["preprocess"].get_feature_names_out()]


def bars(series, ax, title):
    top = series.loc[series.abs().nlargest(9).index].sort_values()
    ax.barh(top.index, top.values, color=np.where(top.values > 0, teal, red))
    ax.axvline(0, color=navy, linewidth=.7)
    ax.set_title(title)


for task in ["regression", "classification"]:
    def load(name):
        return joblib.load(A / f"dev_{task}_{name}.joblib")

    linear = "Ridge" if task == "regression" else "Logistic"
    pipe = load(linear)
    coef = pd.Series(pipe[-1].coef_.ravel(), index=names(pipe), name="coefficient")
    coef.to_csv(A / f"coef_{task}.csv", index_label="feature")
    fig, ax = plt.subplots(figsize=(8, 4))
    bars(coef, ax, linear + (" | rate points" if task == "regression" else " | log odds"))
    save(fig, f"coef_{task}")

    tree = load("DecisionTree")
    fig, ax = plt.subplots(figsize=(18, 7))
    plot_tree(tree[-1], max_depth=2, feature_names=names(tree), fontsize=9, filled=True,
              rounded=True, precision=2, proportion=True, ax=ax)
    ax.set_title("Top splits | " + task)
    save(fig, f"tree_{task}")

    imp = pd.DataFrame(index=names(tree))
    imp["Tree"] = tree[-1].feature_importances_
    forest = load("RandomForest")[-1]
    imp["RandomForest"] = forest.feature_importances_
    bag = load("Bagging")[-1]
    weights = np.zeros(len(imp))
    for features, estimator in zip(bag.estimators_features_, bag.estimators_):
        np.add.at(weights, features, estimator.feature_importances_)
    imp["Bagging"] = weights / len(bag.estimators_)
    imp.to_csv(A / f"importance_{task}.csv", index_label="feature")
    fig, ax = plt.subplots(figsize=(8, 4))
    bars(imp.RandomForest, ax, "Forest impurity importance | " + task)
    save(fig, f"importance_{task}")

    net = load("MLP")[-1]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    metric = "RÂ²" if task == "regression" else "accuracy"
    for ax, series, title in zip(axes, [net.loss_curve_, net.validation_scores_],
                                 ["Training loss", "Internal validation " + metric]):
        ax.plot(np.arange(1, len(series)+1), series, color=teal)
        ax.set(xlabel="Epoch", title=title)
    save(fig, f"learning_{task}")

final = joblib.load(A / "best_classification.joblib")
if hasattr(final[-1], "coef_"):
    pd.Series(final[-1].coef_.ravel(), index=names(final), name="log_odds").to_csv(
        A / "selected_coefficients.csv", index_label="feature")

reg = pd.read_csv(A / "holdout_regression.csv")
fig, ax = plt.subplots(figsize=(9, 4))
ax.scatter(reg.prediction, reg.actual-reg.prediction, alpha=.45, s=14, color=teal)
ax.axhline(0, color=red)
ax.set(title="Holdout residuals | " + winners["regression"], xlabel="Predicted rate (%)",
       ylabel="Actual minus predicted (pp)")
save(fig, "residuals")

clf = pd.read_csv(A / "holdout_classification.csv")
cost = pd.read_csv(A / "threshold_cost_analysis.csv")
threshold = pd.read_csv(A / "holdout_cost.csv").threshold.iloc[0]
fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
RocCurveDisplay.from_predictions(clf.actual, clf.prediction, ax=axes[0], name=winners["classification"])
axes[0].plot([0, 1], [0, 1], "--", color="grey")
ConfusionMatrixDisplay.from_predictions(clf.actual, clf.prediction >= threshold, ax=axes[1],
    display_labels=["Good", "Default"], colorbar=False, cmap="Blues")
axes[1].set_title(f"Holdout at {threshold:.2f}")
save(fig, "holdout")
fig, ax = plt.subplots(figsize=(8, 3.5))
ax.plot(cost.threshold, cost.cost, color=teal)
ax.axvline(threshold, color=red, linestyle="--")
ax.set(xlabel="Default score threshold", ylabel="5 Ã— FN + FP", title="Development fold predictions")
save(fig, "cost")
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, group in zip(axes, ["employment", "city_tier"]):
    frame = pd.read_csv(A / f"fairness_{group}.csv").set_index("group")
    (100*frame[["actual", "flagged", "FPR"]]).plot.bar(ax=ax, color=[navy, teal, red], rot=15)
    ax.set(xlabel=group.replace("_", " ").title(), ylabel="Percent", title="Holdout at %.2f" % threshold)
    ax.legend(fontsize=8)
save(fig, "fairness")
