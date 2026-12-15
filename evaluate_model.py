
from pathlib import Path
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

BASE = Path(__file__).resolve().parent

DATA_PATH = BASE / "hotel_cleaned.csv"
MODELS_PATH = BASE / "tuned_models.joblib"
COMPARISON_PATH = BASE / "tuned_model_comparison.csv"

TARGET = "is_canceled"

FEATURES = [
    "hotel",
    "lead_time",
    "adults",
    "children",
    "previous_cancellations",
    "market_segment",
    "deposit_type",
    "adr",
    "total_of_special_requests"
]

RANDOM_STATE = 42


def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError("hotel_cleaned.csv was not found.")

    df = pd.read_csv(DATA_PATH)

    required = FEATURES + [TARGET]
    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df = df[required].dropna(subset=[TARGET]).copy()

    X = df[FEATURES]
    y = df[TARGET].astype(int)

    if not set(y.unique()).issubset({0, 1}):
        raise ValueError("Target must contain only 0 and 1.")

    return X, y


def split_data(X, y):
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=y
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=y_temp
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


def main():
    print("=" * 65)
    print("HOTEL RISK MANAGER")
    print("FINAL MODEL EVALUATION")
    print("=" * 65)

    if not MODELS_PATH.exists():
        raise FileNotFoundError(
            "tuned_models.joblib was not found. Run tune_models.py first."
        )

    if not COMPARISON_PATH.exists():
        raise FileNotFoundError(
            "tuned_model_comparison.csv was not found."
        )

    X, y = load_data()

    _, _, X_test, _, _, y_test = split_data(X, y)

    print(f"\nDataset records: {len(X):,}")
    print(f"Test records: {len(X_test):,}")

    print("\nLoading tuned models...")

    models = joblib.load(MODELS_PATH)
    comparison = pd.read_csv(COMPARISON_PATH)

    if not models:
        raise ValueError("No trained models were found.")

    best_row = comparison.sort_values(
        by="F1 Score",
        ascending=False
    ).iloc[0]

    best_model_name = best_row["Model"]

    if best_model_name not in models:
        raise ValueError(
            f"Best model '{best_model_name}' was not found in saved models."
        )

    best_model = models[best_model_name]

    print(f"\nSelected Model: {best_model_name}")
    print("Selection based on Validation F1 Score.")

    print("\nEvaluating on the untouched Test Dataset...")

    predictions = best_model.predict(X_test)
    probabilities = best_model.predict_proba(X_test)[:, 1]

    metrics = {
        "Model": best_model_name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "ROC AUC": roc_auc_score(y_test, probabilities)
    }

    print("\n" + "=" * 65)
    print("FINAL TEST RESULTS")
    print("=" * 65)

    for metric, value in metrics.items():
        if metric == "Model":
            print(f"{metric}: {value}")
        else:
            print(f"{metric}: {value:.4f} ({value * 100:.2f}%)")

    report = classification_report(
        y_test,
        predictions,
        target_names=["Not Canceled", "Canceled"],
        zero_division=0
    )

    print("\nCLASSIFICATION REPORT")
    print("=" * 65)
    print(report)

    report_path = BASE / "test_classification_report.txt"

    with open(report_path, "w", encoding="utf-8") as file:
        file.write("HOTEL RISK MANAGER\n")
        file.write("FINAL TEST CLASSIFICATION REPORT\n\n")
        file.write(f"Selected Model: {best_model_name}\n\n")
        file.write(report)

    matrix = confusion_matrix(y_test, predictions)

    fig, ax = plt.subplots(figsize=(8, 6))

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["Not Canceled", "Canceled"]
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format="d",
        colorbar=False
    )

    ax.set_title(f"Test Confusion Matrix - {best_model_name}")
    plt.tight_layout()

    matrix_path = BASE / "test_confusion_matrix.png"
    plt.savefig(matrix_path, dpi=300, bbox_inches="tight")
    plt.close()

    metrics_df = pd.DataFrame([metrics])
    metrics_df.to_csv(
        BASE / "final_test_metrics.csv",
        index=False
    )

    print("\nGenerated files:")
    print("- test_classification_report.txt")
    print("- test_confusion_matrix.png")
    print("- final_test_metrics.csv")

    print("\n" + "=" * 65)
    print("FINAL MODEL EVALUATION COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
