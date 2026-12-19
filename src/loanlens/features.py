from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

class LoanFeatureEngineer(BaseEstimator, TransformerMixin):
    """Create borrower affordability and credit-history features without target leakage."""
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        if "credit_score" in X.columns:
            X["new_to_credit"] = X["credit_score"].isna().astype(int)
            X["credit_score_band"] = pd.cut(
                X["credit_score"], bins=[-np.inf, 580, 650, 700, 750, np.inf],
                labels=["very_low", "low", "fair", "good", "excellent"]
            ).astype("object")
        if {"existing_emis", "income_lakh"}.issubset(X.columns):
            monthly_income = pd.to_numeric(X["income_lakh"], errors="coerce") * 100000 / 12
            emis = pd.to_numeric(X["existing_emis"], errors="coerce")
            X["foir"] = emis / monthly_income.replace(0, np.nan)
        if {"loan_amount_lakh", "income_lakh"}.issubset(X.columns):
            income = pd.to_numeric(X["income_lakh"], errors="coerce")
            X["loan_to_income"] = pd.to_numeric(X["loan_amount_lakh"], errors="coerce") / income.replace(0, np.nan)
        if {"loan_amount_lakh", "tenure_months"}.issubset(X.columns):
            X["loan_amount_per_month"] = (
                pd.to_numeric(X["loan_amount_lakh"], errors="coerce") * 100000 /
                pd.to_numeric(X["tenure_months"], errors="coerce").replace(0, np.nan)
            )
        return X
