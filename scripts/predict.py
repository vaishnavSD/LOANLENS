from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
import joblib
import pandas as pd

test_path = ROOT/"data/raw/test.csv"
sample_path = ROOT/"data/raw/sample_submission.csv"
test = pd.read_csv(test_path)
sample = pd.read_csv(sample_path)
reg = joblib.load(ROOT/"artifacts/best_regression.joblib")
clf = joblib.load(ROOT/"artifacts/best_classification.joblib")
pred_rate = reg.predict(test)
pred_default = clf.predict_proba(test)[:,1]
# Preserve the supplied sample format and row order; map target columns by name.
submission = sample.copy()
for col, values in [("interest_rate", pred_rate), ("default_12m", pred_default)]:
    if col in submission.columns:
        submission[col] = values
    else:
        submission[col] = values
out = ROOT/"submissions/loanlens_submission.csv"
out.parent.mkdir(exist_ok=True)
submission.to_csv(out, index=False)
print(f"Saved {out}")
