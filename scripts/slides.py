"""Build the PDF presentation using the report figures."""
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from textwrap import fill

R = Path(__file__).resolve().parents[1] / "reports"
slides = [
    ("LoanLens", "Estimate historical loan pricing and rank default risk over 12 months. The analysis uses only the supplied PS5 data.", "rate_by_band", "Credit history and annual rates"),
    ("A minority outcome", "Only 390 of 4,000 borrowers defaulted. Accuracy alone rewards predicting repayment for everyone. We use stratified folds and ROC-AUC.", "default_by_employment", "Observed default rates"),
    ("Learning the rate", "XGBoost led on mean development R². On holdout, the average absolute error was 0.387 percentage points. Positive residuals indicate underprediction.", "residuals", "Holdout R²   0.9600"),
    ("Ranking risk", "Compact logistic regression led on mean development AUC. At a five-to-one error cost ratio, a 0.18 cutoff reduced holdout cost from 325 to 299 units.", "holdout", "Holdout AUC   0.7807"),
    ("Who gets flagged?", "False-positive rates vary by employment. Small groups and historical bias call for independent checks before any practical use.", "fairness", "Group results at the same cutoff"),
    ("Try one application", "Run the Streamlit app. Select Predict both targets, then check New to credit and predict again. Compare the annual rate and default score. These estimates are for demonstration only.", "importance_regression", "Predictors explored in the forest benchmark")]
with PdfPages(R / "LoanLens_Demo.pdf") as pdf:
    for i, (title, text, chart, caption) in enumerate(slides, 1):
        fig = plt.figure(figsize=(16, 9), facecolor="#f2f6f6")
        def label(x, y, s, size, color="#133356", weight="normal"):
            fig.text(x, y, s, fontsize=size, color=color, weight=weight, va="top", linespacing=1.5)
        label(.055, .93, "TEAM 12     /     PS5     /     RETAIL LENDING", 15, "#087e77", "bold")
        label(.055, .8, title, 39, weight="bold")
        label(.055, .62, fill(text, 34), 19)
        ax = fig.add_axes([.46,.24,.51,.55])
        ax.imshow(plt.imread(R / "figures" / (chart + ".png")))
        ax.axis("off")
        label(.46,.22,caption,16,"#087e77","bold")
        label(.055,.09,"LoanLens     /     Educational case study",13)
        label(.91,.09,f"{i:02} / 06",13)
        pdf.savefig(fig)
        plt.close(fig)
