from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from loanlens.audit import costs, audit

ART = ROOT / "artifacts"
dev = pd.read_csv(ART / "development_oof.csv")
hold = pd.read_csv(ART / "holdout_classification.csv")
if set(dev.id) & set(hold.id):
    raise ValueError("Development and holdout overlap")
profile = pd.read_csv(ROOT / "data/raw/train.csv")[["id", "employment", "city_tier"]]
hold = hold.merge(profile, on="id", how="left", validate="one_to_one")
grid = costs(dev, np.arange(101)/100)
grid.to_csv(ART / "threshold_cost_analysis.csv", index=False)
threshold = grid.loc[grid.cost.idxmin(), "threshold"]
comparison = costs(hold, [threshold, .5])
comparison.to_csv(ART / "holdout_cost.csv", index=False)
print(comparison)
for col in ["employment", "city_tier"]:
    result = audit(hold, col, threshold)
    result.to_csv(ART / f"fairness_{col}.csv", index=False)
    print(result.to_string(index=False))
