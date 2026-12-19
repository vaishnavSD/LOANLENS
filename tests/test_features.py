import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from loanlens.features import LoanFeatureEngineer

def test_engineered_features_and_missing_credit_flag():
    X=pd.DataFrame({"credit_score":[700,None],"income_lakh":[6,3],
        "existing_emis":[10000,5000],"loan_amount_lakh":[5,3],"tenure_months":[60,36]})
    out=LoanFeatureEngineer().fit_transform(X)
    assert out.loc[0,"new_to_credit"] == 0
    assert out.loc[1,"new_to_credit"] == 1
    assert out.loc[0,"foir"] == 0.2
    assert out.loc[0,"loan_to_income"] == 5/6
    assert "credit_score_band" in out.columns
