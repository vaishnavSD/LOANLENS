from pathlib import Path
import sys, json, warnings
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, RocCurveDisplay
from sklearn.inspection import permutation_importance
from loanlens.modeling import model_registry, build_pipeline
from loanlens.evaluation import regression_metrics, classification_metrics, cv_summary

DATA = ROOT/"data/raw/train.csv"
ART = ROOT/"artifacts"; FIG = ROOT/"reports/figures"
ART.mkdir(exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(DATA)
targets = ["interest_rate", "default_12m"]
features = [c for c in df.columns if c not in targets]
X = df[features]
results, fitted = [], {"regression": {}, "classification": {}}

for task, target in [("regression", "interest_rate"), ("classification", "default_12m")]:
    y = df[target]
    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y, test_size=.2, random_state=42,
        stratify=y if task == "classification" else None)
    reg_models, clf_models = model_registry()
    registry = reg_models if task == "regression" else clf_models
    best_name, best_score = None, -np.inf
    for name, (estimator, scale, poly) in registry.items():
        pipe = build_pipeline(estimator, X_train, scale, poly)
        try:
            cv_mean, cv_std = cv_summary(pipe, X_train, y_train, task)
            pipe.fit(X_train, y_train)
            if task == "regression":
                pred = pipe.predict(X_valid)
                metrics = regression_metrics(y_valid, pred)
                score = metrics["R2"]
                row = {"task":task,"model":name,**metrics,"CV_mean":cv_mean,"CV_std":cv_std}
                if name == "RandomForest" or name == "XGBoost":
                    fig, ax = plt.subplots(figsize=(6,5))
                    ax.scatter(y_valid, pred, alpha=.6); ax.set_xlabel("Actual"); ax.set_ylabel("Predicted")
                    ax.set_title(f"{name} residual diagnostic: actual vs predicted")
                    fig.tight_layout(); fig.savefig(FIG/f"regression_{name.lower()}.png"); plt.close(fig)
            else:
                prob = pipe.predict_proba(X_valid)[:,1]
                metrics = classification_metrics(y_valid, None, prob)
                score = metrics["ROC_AUC"]
                row = {"task":task,"model":name,**metrics,"CV_mean":cv_mean,"CV_std":cv_std}
                if name == "RandomForest" or name == "XGBoost":
                    fig, ax = plt.subplots(figsize=(6,5))
                    RocCurveDisplay.from_predictions(y_valid, prob, ax=ax)
                    ax.set_title(f"{name} ROC curve"); fig.tight_layout()
                    fig.savefig(FIG/f"roc_{name.lower()}.png"); plt.close(fig)
                    cm = confusion_matrix(y_valid, (prob >= .5).astype(int))
                    disp = ConfusionMatrixDisplay(cm); disp.plot()
                    plt.tight_layout(); plt.savefig(FIG/f"confusion_{name.lower()}.png"); plt.close()
            results.append(row)
            fitted[task][name] = pipe
            if score > best_score: best_name, best_score = name, score
            print(task, name, "CV", round(cv_mean,4), "holdout", round(score,4))
        except Exception as exc:
            print(f"SKIPPED {task}/{name}: {exc}")
    if best_name:
        joblib.dump(fitted[task][best_name], ART/f"best_{task}.joblib")
        print(f"Best {task}: {best_name} ({best_score:.4f})")

pd.DataFrame(results).to_csv(ART/"model_comparison.csv", index=False)
with open(ART/"model_comparison.json","w") as f: json.dump(results,f,indent=2)
print("\nSaved comparison table and best pipelines.")
