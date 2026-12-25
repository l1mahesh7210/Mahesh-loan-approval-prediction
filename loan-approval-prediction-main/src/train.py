"""
Train and evaluate classifiers for loan approval prediction.

Usage:
    python src/train.py --data data/loan_approval_dataset.csv --model-out models/model.joblib
"""
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

TARGET = "loan_status"
RANDOM_STATE = 42


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    df = df.drop(columns=["loan_id"])

    for col in ["education", "self_employed", TARGET]:
        df[col] = df[col].str.strip()

    df["education"] = df["education"].map({"Not Graduate": 0, "Graduate": 1})
    df["self_employed"] = df["self_employed"].map({"No": 0, "Yes": 1})
    df[TARGET] = df[TARGET].map({"Rejected": 0, "Approved": 1})

    df["movable_assets"] = df["bank_asset_value"] + df["luxury_assets_value"]
    df["immovable_assets"] = df["residential_assets_value"] + df["commercial_assets_value"]
    df = df.drop(
        columns=[
            "bank_asset_value",
            "luxury_assets_value",
            "residential_assets_value",
            "commercial_assets_value",
        ]
    )
    return df


def build_candidates() -> dict:
    return {
        "logistic_regression": Pipeline(
            [("scale", StandardScaler()), ("model", LogisticRegression(max_iter=1000))]
        ),
        "decision_tree": Pipeline(
            [("model", DecisionTreeClassifier(max_depth=6, random_state=RANDOM_STATE))]
        ),
        "random_forest": Pipeline(
            [
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=300, max_depth=10, random_state=RANDOM_STATE, n_jobs=-1
                    ),
                )
            ]
        ),
    }


def evaluate(model, x, y) -> dict:
    preds = model.predict(x)
    return {
        "accuracy": float(accuracy_score(y, preds)),
        "f1": float(f1_score(y, preds)),
        "report": classification_report(y, preds, output_dict=True),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/loan_approval_dataset.csv")
    parser.add_argument("--model-out", default="models/model.joblib")
    parser.add_argument("--metrics-out", default="models/metrics.json")
    parser.add_argument("--test-size", type=float, default=0.2)
    args = parser.parse_args()

    df = load_data(args.data)
    x = df.drop(columns=[TARGET])
    y = df[TARGET]

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=args.test_size, random_state=RANDOM_STATE, stratify=y
    )

    candidates = build_candidates()
    results = {}
    fitted = {}
    for name, pipeline in candidates.items():
        cv_scores = cross_val_score(pipeline, x_train, y_train, cv=5, scoring="f1")
        pipeline.fit(x_train, y_train)
        metrics = evaluate(pipeline, x_test, y_test)
        metrics["cv_f1_mean"] = float(cv_scores.mean())
        metrics["cv_f1_std"] = float(cv_scores.std())
        results[name] = metrics
        fitted[name] = pipeline
        print(f"[{name}] test_accuracy={metrics['accuracy']:.4f} test_f1={metrics['f1']:.4f} "
              f"cv_f1={metrics['cv_f1_mean']:.4f}+/-{metrics['cv_f1_std']:.4f}")

    best_name = max(results, key=lambda k: results[k]["f1"])
    best_model = fitted[best_name]
    print(f"\nBest model: {best_name} (test F1={results[best_name]['f1']:.4f})")

    Path(args.model_out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, args.model_out)

    Path(args.metrics_out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.metrics_out, "w") as f:
        json.dump({"best_model": best_name, "results": results}, f, indent=2)

    print(f"Saved best model to {args.model_out}")
    print(f"Saved metrics to {args.metrics_out}")


if __name__ == "__main__":
    main()
