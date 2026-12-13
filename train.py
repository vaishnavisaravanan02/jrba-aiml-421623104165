"""Task 2: Train, evaluate, and audit churn prediction models for Malligai Fibernet."""

import json
from pathlib import Path
import sys

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

import prep

NUMERIC = [
    "tenure_months",
    "monthly_fee",
    "avg_speed_mbps",
    "outages_last_3m",
    "support_calls_last_3m",
    "late_payments_last_6m",
]

CATEGORICAL = [
    "plan",
    "payment_mode",
]

FEATURES = NUMERIC + CATEGORICAL
TARGET = "churned"


def split_data(df, features=FEATURES):
    """Split df into stratified 75/25 train and test sets."""
    return train_test_split(
        df[features],
        df[TARGET],
        test_size=0.25,
        stratify=df[TARGET],
        random_state=42,
    )


# AI-assisted (Gemini), checked by me
def build_pipeline(model, numeric=NUMERIC, categorical=CATEGORICAL):
    """Build a leak-free preprocessing and classification Pipeline."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = OneHotEncoder(handle_unknown="ignore")

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, list(numeric)),
            ("cat", categorical_transformer, list(categorical)),
        ]
    )

    return Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", model),
        ]
    )


def evaluate(pipe, X_test, y_test):
    """Evaluate a fitted pipeline on test rows and return rounded metrics + confusion matrix."""
    y_pred = pipe.predict(X_test)
    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 3),
        "precision": round(float(precision_score(y_test, y_pred, pos_label=1, zero_division=0)), 3),
        "recall": round(float(recall_score(y_test, y_pred, pos_label=1, zero_division=0)), 3),
        "f1": round(float(f1_score(y_test, y_pred, pos_label=1, zero_division=0)), 3),
        "confusion": confusion_matrix(y_test, y_pred, labels=[0, 1]).tolist(),
    }


# AI-assisted (Gemini), checked by me
def group_report(y_true, y_pred, groups):
    """Compute per-group customer counts, actual/predicted churn %, and recall."""
    frame = pd.DataFrame(
        {
            "y_true": list(y_true),
            "y_pred": list(y_pred),
            "group": list(groups),
        }
    )

    rows = []
    for group_name in sorted(frame["group"].unique()):
        sub = frame[frame["group"] == group_name]
        customers = int(len(sub))
        actual_churn_pct = round(float(sub["y_true"].mean() * 100), 1)
        predicted_churn_pct = round(float(sub["y_pred"].mean() * 100), 1)
        actual_positives = int((sub["y_true"] == 1).sum())
        if actual_positives == 0:
            group_recall = 0.0
        else:
            true_positives = int(((sub["y_true"] == 1) & (sub["y_pred"] == 1)).sum())
            group_recall = round(true_positives / actual_positives, 3)

        rows.append(
            {
                "group": group_name,
                "customers": customers,
                "actual_churn_pct": actual_churn_pct,
                "predicted_churn_pct": predicted_churn_pct,
                "recall": group_recall,
            }
        )

    report = pd.DataFrame(rows).set_index("group")
    report.index.name = None
    return report


def _format_result_line(name, metrics):
    """Format one single-line summary for console output."""
    return (
        f"{name:<18} | acc={metrics['accuracy']:.3f} | "
        f"prec={metrics['precision']:.3f} | rec={metrics['recall']:.3f} | "
        f"f1={metrics['f1']:.3f} | cm={metrics['confusion']}"
    )


def main():
    """Train all churn models, run CV, leakage check, fairness audit, and save metrics."""
    df = prep.clean_customers(prep.load_raw("data/customers.csv"))
    X_train, X_test, y_train, y_test = split_data(df)

    models = {
        "baseline": DummyClassifier(strategy="most_frequent"),
        "logistic": LogisticRegression(max_iter=1000),
        "logistic_balanced": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "tree": DecisionTreeClassifier(max_depth=4, random_state=42),
    }

    all_metrics = {}
    fitted_pipes = {}

    print(f"Train rows: {len(X_train)} | Test rows: {len(X_test)} (test churners: {int(y_test.sum())})")
    for name, model in models.items():
        pipe = build_pipeline(model).fit(X_train, y_train)
        metrics = evaluate(pipe, X_test, y_test)
        all_metrics[name] = metrics
        fitted_pipes[name] = pipe
        print(_format_result_line(name, metrics))

    # 5-fold cross-validation F1 for logistic_balanced on training rows only.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_pipe = build_pipeline(LogisticRegression(max_iter=1000, class_weight="balanced"))
    cv_scores = cross_val_score(cv_pipe, X_train, y_train, cv=cv, scoring="f1")
    print(f"5-fold CV F1 (logistic_balanced, train only): {cv_scores.mean():.3f} +/- {cv_scores.std():.3f}")

    # Intentional data leakage experiment using final_bill_raised.
    leakage_features = FEATURES + ["final_bill_raised"]
    leakage_categorical = CATEGORICAL + ["final_bill_raised"]
    X_train_leak, X_test_leak, y_train_leak, y_test_leak = split_data(df, features=leakage_features)
    leak_pipe = build_pipeline(
        LogisticRegression(max_iter=1000),
        numeric=NUMERIC,
        categorical=leakage_categorical,
    ).fit(X_train_leak, y_train_leak)
    leak_metrics = evaluate(leak_pipe, X_test_leak, y_test_leak)
    all_metrics["leakage"] = leak_metrics
    print(_format_result_line("leakage (DO NOT USE)", leak_metrics))

    # Fairness report for logistic_balanced across area_type on the test set.
    bal_pred = fitted_pipes["logistic_balanced"].predict(X_test)
    fairness = group_report(y_test, bal_pred, df.loc[X_test.index, "area_type"])
    print("\nFairness report (logistic_balanced by area_type):")
    print(fairness.to_string())

    out_dir = Path("out")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2)

    return 0


if __name__ == "__main__":
    sys.exit(main())
