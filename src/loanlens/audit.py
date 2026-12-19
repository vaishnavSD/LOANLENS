import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix


def combined_score(r2, auc):
    return 50 * (max(0, r2) + max(0, 2 * auc - 1))


def costs(frame, thresholds):
    rows = []
    for t in thresholds:
        tn, fp, fn, tp = confusion_matrix(frame.actual, frame.prediction >= t, labels=[0, 1]).ravel()
        rows.append(dict(threshold=t, TN=tn, FP=fp, FN=fn, TP=tp, cost=5*fn+fp))
    return pd.DataFrame(rows)


def audit(frame, column, threshold):
    rows = []
    for group, part in frame.groupby(column, dropna=False):
        tn, fp, fn, tp = confusion_matrix(part.actual, part.prediction >= threshold, labels=[0, 1]).ravel()
        rows.append(dict(group=group, n=len(part), defaults=tp+fn, actual=part.actual.mean(),
                         flagged=(tp+fp)/len(part), approval=(tn+fn)/len(part),
                         recall=tp/(tp+fn) if tp+fn else np.nan,
                         FPR=fp/(fp+tn) if fp+tn else np.nan, FP=fp, FN=fn))
    return pd.DataFrame(rows)
