from pathlib import Path
import sys
import unittest
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from loanlens.features import LoanFeatureEngineer, CompactRiskFeatures, NEW
from loanlens.audit import audit, costs, combined_score
from predict import make_submission


class Checks(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame(dict(id=[1, 2], credit_score=[700, None], income_lakh=[6, 0],
            existing_emis=[2, 0], loan_amount_lakh=[5, 3], tenure_months=[60, 0],
            past_delinquencies=[0, 1], credit_utilisation_pct=[20, 30], owns_house=[1, 0],
            interest_rate=[8, 12], default_12m=[1, 0]))

    def test_features(self):
        out = LoanFeatureEngineer().fit_transform(self.frame)
        self.assertEqual(out.new_to_credit.tolist(), [0, 1])
        self.assertEqual(out.credit_score_band.tolist(), ["651-700", NEW])
        self.assertAlmostEqual(out.loan_to_income[0], 5/6)
        self.assertAlmostEqual(out.foir_proxy[0], 5000 / (1 - 1.01**-60) / 50000)
        self.assertTrue(np.isnan(out.foir_proxy[1]))
        self.assertFalse({"id", "default_12m", "interest_rate"} & set(out))
        self.assertIn("id", self.frame)

    def test_compact(self):
        out = CompactRiskFeatures().fit_transform(self.frame)
        self.assertAlmostEqual(out.principal_burden[0], 1/6)
        self.assertEqual(len(out.columns), 6)

    def test_costs_and_fairness(self):
        frame = pd.DataFrame(dict(actual=[0, 1, 1], prediction=[.5, .45, .9], group=["A", "B", "B"]))
        self.assertEqual(costs(frame, [.5]).cost.iloc[0], 6)
        groups = audit(frame, "group", .5)
        self.assertEqual(groups.FPR.iloc[0], 1)
        self.assertTrue(np.isnan(groups.FPR.iloc[1]))
        self.assertEqual(groups.recall.iloc[1], .5)

    def test_score(self):
        self.assertEqual(combined_score(-2, .3), 0)
        self.assertAlmostEqual(combined_score(.96, .798), 77.8)

    def test_submission(self):
        sample = self.frame[["id", "interest_rate", "default_12m"]].iloc[::-1]
        out = make_submission(self.frame, sample, [5, 7], [.3, .2])
        self.assertEqual(out.id.tolist(), [2, 1])
        self.assertEqual(out.interest_rate.tolist(), [7, 5])
        for bad in ([.2, 1.2], [np.nan, .5]):
            with self.assertRaises(ValueError):
                make_submission(self.frame, sample, [5, 7], bad)
        with self.assertRaises(ValueError):
            make_submission(self.frame, sample.assign(id=1), [5, 7], [.3, .2])
