"""Application-time predictors. No fitted statistics or target columns."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

BANDS = ["<=580", "581-650", "651-700", "701-750", ">750"]
NEW = "New to credit"


class LoanFeatureEngineer(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.drop(columns=["id", "interest_rate", "default_12m"], errors="ignore").copy()
        if "credit_score" in X:
            X["new_to_credit"] = X.credit_score.isna().astype(int)
            band = pd.cut(X.credit_score, [-np.inf, 580, 650, 700, 750, np.inf], labels=BANDS)
            X["credit_score_band"] = band.cat.add_categories([NEW]).fillna(NEW).astype(object)
        if {"income_lakh", "loan_amount_lakh", "tenure_months"} <= set(X):
            income = X.income_lakh.where(X.income_lakh > 0)
            term = X.tenure_months.where(X.tenure_months > 0)
            X["loan_to_income"] = X.loan_amount_lakh / income
            # Fixed 12% annual reference scenario, independent of the pricing target.
            emi = X.loan_amount_lakh * 100000 * .01 / (1 - 1.01 ** (-term))
            X["foir_proxy"] = emi / (income * 100000 / 12)
            X["log_burden"] = np.log1p(X.foir_proxy)
            X["log_income"] = np.log(income)
            if "existing_emis" in X:
                X["emi_count_per_lakh"] = X.existing_emis / income
        return X


class CompactRiskFeatures(LoanFeatureEngineer):
    """A small candidate with principal-only payment burden and credit history."""
    def transform(self, X):
        data = super().transform(X)
        data["principal_burden"] = 12 * data.loan_to_income / data.tenure_months.where(data.tenure_months > 0)
        return data[["credit_score", "new_to_credit", "past_delinquencies",
                     "credit_utilisation_pct", "principal_burden", "owns_house"]]
