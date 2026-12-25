"""Streamlit demo for the loan approval prediction model."""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.train import TARGET, build_candidates, load_data

MODEL_PATH = Path("models/model.joblib")
DATA_PATH = Path("data/loan_approval_dataset.csv")


@st.cache_resource
def get_model():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)

    df = load_data(DATA_PATH)
    x = df.drop(columns=[TARGET])
    y = df[TARGET]
    model = build_candidates()["random_forest"]
    model.fit(x, y)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    return model


st.set_page_config(page_title="Loan Approval Prediction", page_icon="🏦")
st.title("🏦 Loan Approval Prediction")
st.caption(
    "Predicts bank loan approval from applicant financial data. "
    "Random Forest classifier, test accuracy = 98.2%."
)

# Real rows from the training data — one clearly-approved and one
# clearly-rejected applicant — used as one-click realistic scenarios.
SCENARIOS = {
    "Custom": None,
    "Strong applicant (high CIBIL, graduate, salaried)": {
        "dependents": 2, "education": "Graduate", "self_employed": "No",
        "income": 9_600_000, "amount": 29_900_000, "term": 12, "cibil": 778,
        "residential": 2_400_000, "commercial": 17_600_000, "luxury": 22_700_000, "bank": 8_000_000,
    },
    "Weak applicant (low CIBIL, self-employed)": {
        "dependents": 0, "education": "Not Graduate", "self_employed": "Yes",
        "income": 4_100_000, "amount": 12_200_000, "term": 8, "cibil": 417,
        "residential": 2_700_000, "commercial": 2_200_000, "luxury": 8_800_000, "bank": 3_300_000,
    },
}

DEFAULTS = {
    "dependents": 2, "income": 9_600_000, "amount": 29_900_000, "term": 12, "cibil": 778,
    "residential": 2_400_000, "commercial": 17_600_000, "luxury": 22_700_000, "bank": 8_000_000,
}
for key, val in DEFAULTS.items():
    st.session_state.setdefault(f"loan_{key}", val)
st.session_state.setdefault("loan_education", "Graduate")
st.session_state.setdefault("loan_self_employed", "No")


def apply_scenario():
    preset = SCENARIOS[st.session_state["loan_scenario"]]
    if preset:
        st.session_state["loan_dependents"] = preset["dependents"]
        st.session_state["loan_education"] = preset["education"]
        st.session_state["loan_self_employed"] = preset["self_employed"]
        st.session_state["loan_income"] = preset["income"]
        st.session_state["loan_amount"] = preset["amount"]
        st.session_state["loan_term"] = preset["term"]
        st.session_state["loan_cibil"] = preset["cibil"]
        st.session_state["loan_residential"] = preset["residential"]
        st.session_state["loan_commercial"] = preset["commercial"]
        st.session_state["loan_luxury"] = preset["luxury"]
        st.session_state["loan_bank"] = preset["bank"]


model = get_model()

st.selectbox(
    "Try a scenario (real applicants from the training data)",
    list(SCENARIOS.keys()),
    key="loan_scenario",
    on_change=apply_scenario,
)

col1, col2 = st.columns(2)
with col1:
    no_of_dependents = st.number_input("Number of dependents", min_value=0, max_value=10, key="loan_dependents")
    education = st.selectbox("Education", ["Graduate", "Not Graduate"], key="loan_education")
    self_employed = st.selectbox("Self employed", ["No", "Yes"], key="loan_self_employed")
    income_annum = st.number_input("Annual income (₹)", min_value=0, step=100_000, key="loan_income")
    loan_amount = st.number_input("Loan amount (₹)", min_value=0, step=100_000, key="loan_amount")
    loan_term = st.number_input("Loan term (years)", min_value=1, max_value=30, key="loan_term")
with col2:
    cibil_score = st.number_input("CIBIL score", min_value=300, max_value=900, key="loan_cibil")
    residential_assets_value = st.number_input("Residential assets value (₹)", min_value=0, step=100_000, key="loan_residential")
    commercial_assets_value = st.number_input("Commercial assets value (₹)", min_value=0, step=100_000, key="loan_commercial")
    luxury_assets_value = st.number_input("Luxury assets value (₹)", min_value=0, step=100_000, key="loan_luxury")
    bank_asset_value = st.number_input("Bank assets value (₹)", min_value=0, step=100_000, key="loan_bank")

if st.button("Predict approval", type="primary"):
    row = pd.DataFrame(
        [
            {
                "no_of_dependents": no_of_dependents,
                "education": 1 if education == "Graduate" else 0,
                "self_employed": 1 if self_employed == "Yes" else 0,
                "income_annum": income_annum,
                "loan_amount": loan_amount,
                "loan_term": loan_term,
                "cibil_score": cibil_score,
                "movable_assets": bank_asset_value + luxury_assets_value,
                "immovable_assets": residential_assets_value + commercial_assets_value,
            }
        ]
    )
    prediction = int(model.predict(row)[0])
    if prediction == 1:
        st.success("Prediction: Approved ✅")
    else:
        st.error("Prediction: Rejected")

st.divider()
st.caption("Source: [GitHub repo](https://github.com/mukulkatewa/loan-approval-prediction)")
