from __future__ import annotations
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import (RandomForestRegressor, RandomForestClassifier,
    BaggingRegressor, BaggingClassifier, AdaBoostRegressor, AdaBoostClassifier)
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.base import clone
from .features import LoanFeatureEngineer

def make_preprocessor(X, scale=True, polynomial=False):
    numeric = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical = X.select_dtypes(exclude=["number", "bool"]).columns.tolist()
    num_steps = [("imputer", SimpleImputer(strategy="median", add_indicator=True))]
    if polynomial:
        num_steps.append(("poly", PolynomialFeatures(degree=2, include_bias=False)))
    if scale:
        num_steps.append(("scaler", StandardScaler()))
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    return ColumnTransformer([
        ("num", Pipeline(num_steps), numeric),
        ("cat", cat_pipe, categorical)
    ], remainder="drop")

def build_pipeline(estimator, X, scale=True, polynomial=False):
    return Pipeline([
        ("features", LoanFeatureEngineer()),
        ("preprocess", make_preprocessor(LoanFeatureEngineer().fit_transform(X), scale, polynomial)),
        ("model", estimator)
    ])

def model_registry():
    reg = {
        "Linear": (LinearRegression(), True, False),
        "Polynomial_Linear": (LinearRegression(), True, True),
        "Ridge": (Ridge(alpha=10), True, False),
        "Lasso": (Lasso(alpha=0.01, max_iter=20000), True, False),
        "ElasticNet": (ElasticNet(alpha=0.01, l1_ratio=.5, max_iter=20000), True, False),
        "DecisionTree": (DecisionTreeRegressor(max_depth=5, min_samples_leaf=8, random_state=42), False, False),
        "Bagging": (BaggingRegressor(n_estimators=100, random_state=42, n_jobs=-1), False, False),
        "RandomForest": (RandomForestRegressor(n_estimators=300, min_samples_leaf=3, max_features=.8, random_state=42, n_jobs=-1), False, False),
        "AdaBoost": (AdaBoostRegressor(n_estimators=150, learning_rate=.05, random_state=42), False, False),
        "MLP": (MLPRegressor(hidden_layer_sizes=(64,32), early_stopping=True, max_iter=500, random_state=42), True, False),
    }
    clf = {
        "Logistic": (LogisticRegression(max_iter=3000, class_weight="balanced"), True, False),
        "DecisionTree": (DecisionTreeClassifier(max_depth=5, min_samples_leaf=8, class_weight="balanced", random_state=42), False, False),
        "Bagging": (BaggingClassifier(n_estimators=100, random_state=42, n_jobs=-1), False, False),
        "RandomForest": (RandomForestClassifier(n_estimators=300, min_samples_leaf=3, max_features=.8, class_weight="balanced", random_state=42, n_jobs=-1), False, False),
        "AdaBoost": (AdaBoostClassifier(n_estimators=150, learning_rate=.05, random_state=42), False, False),
        "MLP": (MLPClassifier(hidden_layer_sizes=(64,32), early_stopping=True, max_iter=500, random_state=42), True, False),
    }
    try:
        from xgboost import XGBRegressor, XGBClassifier
        reg["XGBoost"] = (XGBRegressor(n_estimators=350, max_depth=3, learning_rate=.03, subsample=.85, colsample_bytree=.85, objective="reg:squarederror", random_state=42, n_jobs=-1), False, False)
        clf["XGBoost"] = (XGBClassifier(n_estimators=350, max_depth=3, learning_rate=.03, subsample=.85, colsample_bytree=.85, eval_metric="logloss", random_state=42, n_jobs=-1), False, False)
    except ImportError:
        pass
    return reg, clf
