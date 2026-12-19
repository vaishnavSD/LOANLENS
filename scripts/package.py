"""Validate the hand-in files and package only reproducible project materials."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from base64 import b64decode
import re
import json
import pandas as pd
import numpy as np

root = Path(__file__).resolve().parents[1]
out = root / "submissions"
csv = out / "loanlens_submission.csv"
report = root / "reports/LoanLens.html"
sample = pd.read_csv(root / "data/raw/sample_submission.csv")
test = pd.read_csv(root / "data/raw/test.csv")
result = pd.read_csv(csv)
if not (list(result) == list(sample) and len(result) == 1500 and result.id.is_unique
        and result.id.equals(sample.id) and set(result.id) == set(test.id)
        and np.isfinite(result).all().all() and result.default_12m.between(0, 1).all()
        and result.interest_rate.gt(0).all() and result.nunique().min() > 1):
    raise ValueError("Invalid or constant predictions")

a = root / "artifacts"
table = pd.read_csv(a / "model_comparison.csv")
chosen = json.loads((a / "selected.json").read_text())
for task, cols, n in [("regression", ["RMSE", "MAE", "R2"], 16),
                      ("classification", ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"], 8)]:
    block = table[table.task == task]
    if len(block) != n or not np.isfinite(block[cols + ["CV_mean", "CV_std"]]).all().all():
        raise ValueError(f"Incomplete {task} comparison")
    if block.loc[block.CV_mean.idxmax(), "model"] != chosen[task]:
        raise ValueError("Winner inconsistent with CV")
    if block.OOB.count() != 2:
        raise ValueError("OOB scores missing")
images = re.findall('src="data:image/png;base64,([^"]+)"', report.read_text(encoding="utf-8"))
if len(images) < 16 or any(not b64decode(img, validate=True).startswith(b"\x89PNG") for img in images):
    raise ValueError("Incomplete report graphics")
files = [root / s for s in ["README.md", "requirements.txt", "run.py"]]
files.extend([report, csv, a / "selected.json"])
for folder in ["src/loanlens", "scripts", "tests"]:
    files.extend(sorted((root / folder).glob("*.py")))
for name in ["bands", "credit_history", "eda_numeric", "model_comparison", "tuning",
             "threshold_cost_analysis", "holdout_cost", "fairness_employment", "fairness_city_tier",
             "coef_regression", "coef_classification", "importance_regression", "importance_classification"]:
    files.append(a / (name + ".csv"))
if chosen["classification"].startswith("Logistic"):
    files.append(a / "selected_coefficients.csv")
files.extend(root / name for name in ["app.py", "PROOFS.md", "MODEL_CARD.md", "LoanLens_EDA.ipynb",
                                     "reports/LoanLens_Demo.pdf", "artifacts/best_regression.joblib",
                                     "artifacts/best_classification.joblib"])
files.extend(root / path for path in re.findall(r"\((reports/figures/[^)]+\.png)\)",
                                              (root / "PROOFS.md").read_text(encoding="utf-8")))
archive = out / "LoanLens_PS5.zip"
with ZipFile(archive, "w", compression=ZIP_DEFLATED) as bundle:
    for file in files:
        bundle.write(file, file.relative_to(root).as_posix())
with ZipFile(archive) as bundle:
    if bundle.testzip() or bundle.read("submissions/" + csv.name) != csv.read_bytes():
        raise ValueError("Archive integrity failure")
print(f"Verified {len(result)} rows, {len(table)} models, {len(images)} figures, {len(files)} files in {archive}")
