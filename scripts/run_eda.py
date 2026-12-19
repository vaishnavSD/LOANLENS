from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from loanlens.features import LoanFeatureEngineer, BANDS, NEW
sns.set_theme(style="whitegrid", palette="colorblind")

ROOT = Path(__file__).resolve().parents[1]
DATA, FIG = ROOT/"data/raw/train.csv", ROOT/"reports/figures"
FIG.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(DATA).drop(columns="id")
engineered = LoanFeatureEngineer().fit_transform(df)
bands = engineered.credit_score_band
art = ROOT / "artifacts"
art.mkdir(exist_ok=True)
numeric = df.select_dtypes("number")
q1, q3 = numeric.quantile(.25), numeric.quantile(.75)
margin = (q3 - q1) * 1.5
outside = numeric.lt(q1 - margin) | numeric.gt(q3 + margin)
pd.DataFrame(dict(missing=numeric.isna().sum(), skew=numeric.skew(),
                  low=q1-margin, high=q3+margin, flagged=outside.sum(),
                  maximum=numeric.max())).to_csv(art / "eda_numeric.csv")
df.groupby(bands).agg(n=("interest_rate", "size"), rate=("interest_rate", "mean"),
                      defaults=("default_12m", "mean")).reindex(BANDS + [NEW]).to_csv(art / "bands.csv")
df.groupby(engineered.new_to_credit).agg(n=("interest_rate", "size"),
    rate=("interest_rate", "mean"), defaults=("default_12m", "mean")).to_csv(art / "credit_history.csv")
print("\nSHAPE\n", df.shape)
print("\nDTYPES\n", df.dtypes)
print("\nMISSING\n", df.isna().sum().sort_values(ascending=False))
print("\nNUMERIC SUMMARY\n", df.describe().T)
print("\nDEFAULT BALANCE\n", df["default_12m"].value_counts(dropna=False))
print("\nSKEW\n", df.select_dtypes("number").skew().sort_values(ascending=False))
print("\nDUPLICATES\n", df.duplicated().sum())

for col in df.select_dtypes("number").columns:
    fig, ax = plt.subplots(figsize=(7,3))
    sns.histplot(df[col].dropna(), kde=True, ax=ax)
    ax.set_title(f"Distribution: {col}")
    fig.tight_layout(); fig.savefig(FIG/f"dist_{col}.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(10,4))
sns.boxplot(data=df, x=bands, order=BANDS + [NEW], y="interest_rate", color="#49b7aa", ax=ax)
ax.set_title("Interest rate by credit score band")
fig.tight_layout(); fig.savefig(FIG/"rate_by_band.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(9,4))
sns.boxplot(data=df, x="loan_purpose", y="interest_rate", ax=ax)
ax.tick_params(axis="x", rotation=25); ax.set_title("Interest rate by loan purpose")
fig.tight_layout(); fig.savefig(FIG/"rate_by_purpose.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(10,4))
sns.barplot(data=df, x="employment", y="default_12m", errorbar=None, ax=ax)
ax.set_title("Default rate by employment")
fig.tight_layout(); fig.savefig(FIG/"default_by_employment.png"); plt.close(fig)

num = df.select_dtypes("number")
fig, ax = plt.subplots(figsize=(11,8))
sns.heatmap(num.corr(), cmap="coolwarm", center=0, ax=ax)
fig.tight_layout(); fig.savefig(FIG/"correlation.png"); plt.close(fig)
print(f"EDA figures saved in {FIG}")
