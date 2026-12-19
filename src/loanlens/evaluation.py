from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.metrics import (r2_score, mean_absolute_error, mean_squared_error,
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score)

def regression_metrics(y, pred):
    return {"R2": r2_score(y, pred), "RMSE": mean_squared_error(y, pred)**.5,
            "MAE": mean_absolute_error(y, pred)}

def classification_metrics(y, pred, prob, threshold=.5):
    label = (np.asarray(prob) >= threshold).astype(int)
    return {"Accuracy": accuracy_score(y, label),
            "Precision": precision_score(y, label, zero_division=0),
            "Recall": recall_score(y, label, zero_division=0),
            "F1": f1_score(y, label, zero_division=0),
            "ROC_AUC": roc_auc_score(y, prob)}

def cv_summary(pipe, X, y, task):
    cv = (StratifiedKFold(5, shuffle=True, random_state=42) if task == "classification"
          else KFold(5, shuffle=True, random_state=42))
    scoring = "roc_auc" if task == "classification" else "r2"
    scores = cross_val_score(pipe, X, y, cv=cv, scoring=scoring, n_jobs=-1)
    return float(scores.mean()), float(scores.std())
