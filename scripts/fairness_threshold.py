from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, roc_auc_score
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
import joblib

df=pd.read_csv(ROOT/"data/raw/train.csv")
target="default_12m"
X=df.drop(columns=["interest_rate",target])
y=df[target]
Xtr,Xv,ytr,yv=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
model=joblib.load(ROOT/"artifacts/best_classification.joblib")
p=model.predict_proba(Xv)[:,1]
print("Holdout ROC-AUC:",round(roc_auc_score(yv,p),4))
# Illustrative asymmetric error costs: a missed default costs 5 units;
# rejecting a good borrower costs 1 unit. Choose threshold minimizing holdout cost.
rows=[]
for t in np.arange(.05,.96,.05):
    pred=(p>=t).astype(int)
    tn,fp,fn,tp=confusion_matrix(yv,pred,labels=[0,1]).ravel()
    cost=5*fn+fp
    rows.append({"threshold":round(float(t),2),"TN":tn,"FP":fp,"FN":fn,"TP":tp,"cost_units":cost,
                 "recall":tp/(tp+fn) if tp+fn else 0,"good_borrower_rejection_rate":fp/(fp+tn) if fp+tn else 0})
table=pd.DataFrame(rows)
print("\nTHRESHOLD COST ANALYSIS\n",table.to_string(index=False))
table.to_csv(ROOT/"artifacts/threshold_cost_analysis.csv",index=False)

# Group audit: descriptive error/selection metrics, with small groups clearly visible.
audit=Xv[["employment","city_tier"]].copy()
audit["actual"]=np.asarray(yv); audit["probability"]=p
for group in ["employment","city_tier"]:
    records=[]
    for name,g in audit.groupby(group,dropna=False):
        pred=(g.probability>=.5).astype(int)
        positives=g.actual==1; negatives=g.actual==0
        records.append({"group":str(name),"n":len(g),"predicted_default_rate":pred.mean(),
            "actual_default_rate":g.actual.mean(),
            "recall":((pred==1)&positives).sum()/positives.sum() if positives.sum() else np.nan,
            "false_positive_rate":((pred==1)&negatives).sum()/negatives.sum() if negatives.sum() else np.nan})
    result=pd.DataFrame(records)
    print(f"\nFAIRNESS AUDIT BY {group.upper()}\n",result.to_string(index=False))
    result.to_csv(ROOT/f"artifacts/fairness_{group}.csv",index=False)
print("\nInterpret group gaps with sample sizes and uncertainty; differences alone do not prove unfairness.")
