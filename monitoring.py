
from pathlib import Path
import argparse
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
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


def load_reference_data():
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


def split_reference_data(X, y):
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


def calculate_psi(reference, current, bins=10):
    reference = pd.to_numeric(
        pd.Series(reference), errors="coerce"
    ).dropna()

    current = pd.to_numeric(
        pd.Series(current), errors="coerce"
    ).dropna()

    if len(reference) == 0 or len(current) == 0:
        return np.nan

    edges = np.unique(
        np.quantile(reference, np.linspace(0, 1, bins + 1))
    )

    if len(edges) < 2:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts = np.histogram(reference, bins=edges)[0]
    cur_counts = np.histogram(current, bins=edges)[0]

    ref_dist = ref_counts / len(reference)
    cur_dist = cur_counts / len(current)

    epsilon = 0.0001

    ref_dist = np.clip(ref_dist, epsilon, None)
    cur_dist = np.clip(cur_dist, epsilon, None)

    psi = np.sum(
        (cur_dist - ref_dist) *
        np.log(cur_dist / ref_dist)
    )

    return float(psi)


def calculate_categorical_psi(reference, current):
    reference = pd.Series(reference).fillna("MISSING").astype(str)
    current = pd.Series(current).fillna("MISSING").astype(str)

    categories = set(reference.unique()) | set(current.unique())

    if not categories:
        return np.nan

    ref_dist = reference.value_counts(normalize=True)
    cur_dist = current.value_counts(normalize=True)

    epsilon = 0.0001
    psi = 0.0

    for category in categories:
        ref_value = max(ref_dist.get(category, 0), epsilon)
        cur_value = max(cur_dist.get(category, 0), epsilon)

        psi += (
            (cur_value - ref_value) *
            np.log(cur_value / ref_value)
        )

    return float(psi)


def drift_status(psi):
    if pd.isna(psi):
        return "Unavailable"

    if psi < 0.10:
        return "Low"

    if psi < 0.20:
        return "Moderate"

    return "High"


def calculate_drift(reference, current):
    rows = []

    for feature in FEATURES:
        if pd.api.types.is_numeric_dtype(reference[feature]):
            psi = calculate_psi(
                reference[feature],
                current[feature]
            )
        else:
            psi = calculate_categorical_psi(
                reference[feature],
                current[feature]
            )

        rows.append({
            "Feature": feature,
            "PSI": psi,
            "Drift Status": drift_status(psi),
            "Reference Missing %": (
                reference[feature].isna().mean() * 100
            ),
            "Current Missing %": (
                current[feature].isna().mean() * 100
            )
        })

    return pd.DataFrame(rows)


def evaluate_if_labels_available(model, current, target):
    if target not in current.columns:
        return None

    valid = current.dropna(subset=[target]).copy()

    if len(valid) == 0:
        return None

    y_true = valid[target].astype(int)

    if not set(y_true.unique()).issubset({0, 1}):
        raise ValueError("Target must contain only 0 and 1.")

    predictions = model.predict(valid[FEATURES])
    probabilities = model.predict_proba(valid[FEATURES])[:, 1]

    metrics = {
        "Accuracy": accuracy_score(y_true, predictions),
        "Precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_true, predictions, zero_division=0
        )
    }

    if y_true.nunique() == 2:
        metrics["ROC AUC"] = roc_auc_score(
            y_true, probabilities
        )
    else:
        metrics["ROC AUC"] = np.nan

    return metrics


def create_chart(drift_df, output_path):
    chart_df = drift_df.sort_values(
        "PSI",
        ascending=True
    ).copy()

    fig, ax = plt.subplots(figsize=(10, 6))

    values = chart_df["PSI"].fillna(0)

    ax.barh(chart_df["Feature"], values)

    ax.axvline(
        0.10,
        linestyle="--",
        label="Moderate Drift Threshold"
    )

    ax.axvline(
        0.20,
        linestyle=":",
        label="High Drift Threshold"
    )

    ax.set_title("Hotel Booking Data Drift Monitoring")
    ax.set_xlabel("Population Stability Index (PSI)")
    ax.set_ylabel("Feature")
    ax.legend()
    ax.grid(axis="x", alpha=0.25)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description="Hotel Risk Manager Monitoring"
    )

    parser.add_argument(
        "--new-data",
        type=str,
        default=None,
        help="Path to a CSV file containing new booking records."
    )

    args = parser.parse_args()

    print("=" * 65)
    print("HOTEL RISK MANAGER")
    print("MODEL MONITORING")
    print("=" * 65)

    if not MODELS_PATH.exists():
        raise FileNotFoundError(
            "tuned_models.joblib not found. Run tune_models.py first."
        )

    if not COMPARISON_PATH.exists():
        raise FileNotFoundError(
            "tuned_model_comparison.csv not found."
        )

    X, y = load_reference_data()

    X_train, X_val, _, _, _, _ = split_reference_data(X, y)

    # Default mode compares training data with validation data.
    # This is a demonstration, not a live production monitoring feed.
    if args.new_data:
        new_path = Path(args.new_data)

        if not new_path.is_absolute():
            new_path = BASE / new_path

        if not new_path.exists():
            raise FileNotFoundError(
                f"New data file not found: {new_path}"
            )

        current_df = pd.read_csv(new_path)

        missing = [
            feature for feature in FEATURES
            if feature not in current_df.columns
        ]

        if missing:
            raise ValueError(
                f"New data is missing required features: {missing}"
            )

        current = current_df[FEATURES].copy()
        mode = f"External data: {new_path.name}"

    else:
        current = X_val.copy()
        mode = "Demonstration: Validation sample"

    if len(current) == 0:
        raise ValueError("Monitoring dataset is empty.")

    models = joblib.load(MODELS_PATH)
    comparison = pd.read_csv(COMPARISON_PATH)

    best_name = comparison.sort_values(
        "F1 Score",
        ascending=False
    ).iloc[0]["Model"]

    model = models[best_name]

    print(f"\nSelected Model: {best_name}")
    print(f"Monitoring Mode: {mode}")
    print(f"Reference Records: {len(X_train):,}")
    print(f"Current Records: {len(current):,}")

    print("\nCalculating data drift...")

    drift_df = calculate_drift(X_train, current)

    drift_path = BASE / "monitoring_report.csv"
    drift_df.to_csv(drift_path, index=False)

    predictions = model.predict(current)
    probabilities = model.predict_proba(current)[:, 1]

    cancellation_rate = predictions.mean() * 100
    high_risk_rate = (probabilities >= 0.65).mean() * 100

    print("\nDATA DRIFT REPORT")
    print("=" * 65)
    print(drift_df.to_string(index=False))

    print("\nPREDICTION MONITORING")
    print("=" * 65)
    print(f"Predicted Cancellation Rate: {cancellation_rate:.2f}%")
    print(f"High Risk Booking Rate: {high_risk_rate:.2f}%")

    metrics = evaluate_if_labels_available(
        model,
        current_df if args.new_data else pd.DataFrame(),
        TARGET
    )

    if metrics is not None:
        print("\nPERFORMANCE METRICS")
        print("=" * 65)

        for name, value in metrics.items():
            if pd.notna(value):
                print(f"{name}: {value:.4f}")
            else:
                print(f"{name}: Not available")

    create_chart(
        drift_df,
        BASE / "monitoring_dashboard.png"
    )

    with open(
        BASE / "monitoring_summary.txt",
        "w",
        encoding="utf-8"
    ) as file:
        file.write("HOTEL RISK MANAGER\n")
        file.write("MODEL MONITORING SUMMARY\n")
        file.write("=" * 55 + "\n\n")
        file.write(f"Selected Model: {best_name}\n")
        file.write(f"Monitoring Mode: {mode}\n")
        file.write(f"Reference Records: {len(X_train)}\n")
        file.write(f"Current Records: {len(current)}\n\n")
        file.write(
            f"Predicted Cancellation Rate: {cancellation_rate:.2f}%\n"
        )
        file.write(
            f"High Risk Booking Rate: {high_risk_rate:.2f}%\n\n"
        )
        file.write("Data Drift:\n")
        file.write(drift_df.to_string(index=False))
        file.write("\n\n")
        if metrics is not None:
            file.write("Performance Metrics:\n")
            for name, value in metrics.items():
                file.write(f"{name}: {value}\n")

        file.write(
            "\nNote: PSI thresholds are indicative monitoring "
            "guidelines, not proof of model degradation.\n"
        )

    print("\nGenerated files:")
    print("- monitoring_report.csv")
    print("- monitoring_dashboard.png")
    print("- monitoring_summary.txt")

    print("\nMODEL MONITORING COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
