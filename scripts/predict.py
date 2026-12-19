from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def make_submission(test, sample, rates, risks):
    if list(sample) != ["id", "interest_rate", "default_12m"]:
        raise ValueError("Unexpected template columns")
    for frame in (test, sample):
        if frame.id.isna().any() or not frame.id.is_unique:
            raise ValueError("Missing or duplicate ID")
    if set(test.id) != set(sample.id):
        raise ValueError("Template IDs differ from test IDs")
    output = pd.DataFrame(dict(id=test.id, interest_rate=rates, default_12m=risks))
    if not np.isfinite(output.iloc[:, 1:]).all().all() or not output.default_12m.between(0, 1).all():
        raise ValueError("Invalid predictions")
    return output.set_index("id").loc[sample.id].reset_index()


if __name__ == "__main__":
    test = pd.read_csv(ROOT / "data/raw/test.csv")
    sample = pd.read_csv(ROOT / "data/raw/sample_submission.csv")
    reg = joblib.load(ROOT / "artifacts/best_regression.joblib")
    clf = joblib.load(ROOT / "artifacts/best_classification.joblib")
    out = make_submission(test, sample, reg.predict(test), clf.predict_proba(test)[:, 1])
    path = ROOT / "submissions/loanlens_submission.csv"
    path.parent.mkdir(exist_ok=True)
    out.to_csv(path, index=False)
    print("Saved", len(out), "predictions to", path)
