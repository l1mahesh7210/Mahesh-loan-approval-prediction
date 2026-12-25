"""
Predict loan approval for a single applicant using a trained model.

Usage:
    python src/predict.py --model models/model.joblib --no-of-dependents 2 \
        --education Graduate --self-employed No --income-annum 9600000 \
        --loan-amount 29900000 --loan-term 12 --cibil-score 778 \
        --residential-assets-value 2400000 --commercial-assets-value 17600000 \
        --luxury-assets-value 22700000 --bank-asset-value 8000000
"""
import argparse

import joblib
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="models/model.joblib")
    parser.add_argument("--no-of-dependents", type=int, required=True)
    parser.add_argument("--education", choices=["Graduate", "Not Graduate"], required=True)
    parser.add_argument("--self-employed", choices=["Yes", "No"], required=True)
    parser.add_argument("--income-annum", type=float, required=True)
    parser.add_argument("--loan-amount", type=float, required=True)
    parser.add_argument("--loan-term", type=float, required=True)
    parser.add_argument("--cibil-score", type=int, required=True)
    parser.add_argument("--residential-assets-value", type=float, required=True)
    parser.add_argument("--commercial-assets-value", type=float, required=True)
    parser.add_argument("--luxury-assets-value", type=float, required=True)
    parser.add_argument("--bank-asset-value", type=float, required=True)
    args = parser.parse_args()

    model = joblib.load(args.model)
    row = pd.DataFrame(
        [
            {
                "no_of_dependents": args.no_of_dependents,
                "education": 1 if args.education == "Graduate" else 0,
                "self_employed": 1 if args.self_employed == "Yes" else 0,
                "income_annum": args.income_annum,
                "loan_amount": args.loan_amount,
                "loan_term": args.loan_term,
                "cibil_score": args.cibil_score,
                "movable_assets": args.bank_asset_value + args.luxury_assets_value,
                "immovable_assets": args.residential_assets_value + args.commercial_assets_value,
            }
        ]
    )
    prediction = int(model.predict(row)[0])
    label = "Approved" if prediction == 1 else "Rejected"
    print(f"Prediction: {label}")


if __name__ == "__main__":
    main()
