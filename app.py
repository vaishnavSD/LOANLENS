"""Single-application demo for the LoanLens case study."""
from pathlib import Path
import sys
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
st.set_page_config(page_title="LoanLens", page_icon="🔎")
st.caption("LOANLENS   /   PS5 RETAIL LENDING")
st.title("Explore a loan application")
st.write("Use a sample borrower or adjust the fields. All amounts are in lakh rupees.")


@st.cache_resource
def load_models():
    return [joblib.load(ROOT / "artifacts" / f"best_{task}.joblib")
            for task in ("regression", "classification")]


with st.form("application"):
    a, b = st.columns(2)
    age = a.number_input("Age", 18, 100, 39)
    job = a.selectbox("Employment", ["Business", "Salaried", "Self-employed", "Gig worker"])
    income = a.number_input("Annual income", .01, 1000., 10.43)
    years = a.number_input("Work experience (years)", 0, 80, 14)
    score = a.number_input("Credit score", 300, 900, 699)
    missing = a.checkbox("New to credit (ignore score)")
    emis = a.number_input("Existing EMIs (count)", 0, 50, 1)
    late = a.number_input("Past delinquencies", 0, 50, 0)
    purpose = b.selectbox("Loan purpose", ["Car", "Home", "Personal", "Business", "Gold", "Education"])
    amount = b.number_input("Loan amount", .01, 1000., 3.77)
    term = b.selectbox("Term (months)", [12, 24, 36, 48, 60, 120, 180, 240])
    city = b.selectbox("City tier", [1, 2, 3])
    dependents = b.number_input("Dependents", 0, 20, 1)
    home = b.checkbox("Owns a house")
    util = b.slider("Credit utilization (%)", 0, 100, 9)
    bank = b.number_input("Bank relationship (years)", 0, 90, 0)
    submit = st.form_submit_button("Predict both targets", type="primary")

if submit:
    if years > age or bank > age:
        st.error("Experience and bank relationship cannot exceed age.")
        st.stop()
    row = pd.DataFrame([dict(age=age, employment=job, income_lakh=income,
        experience_yrs=years, credit_score=float("nan") if missing else score,
        existing_emis=emis, loan_purpose=purpose, loan_amount_lakh=amount,
        tenure_months=term, city_tier=city, dependents=dependents, owns_house=int(home),
        past_delinquencies=late, credit_utilisation_pct=util, bank_relationship_yrs=bank)])
    reg, clf = load_models()
    left, right = st.columns(2)
    left.metric("Estimated annual rate", f"{reg.predict(row)[0]:.2f}%")
    right.metric("12-month default score", f"{clf.predict_proba(row)[0,1]:.2%}")
st.caption("Educational simulation only. Scores have not been independently calibrated. Do not use for lending decisions.")
