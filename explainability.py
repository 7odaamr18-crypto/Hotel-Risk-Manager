
from pathlib import Path
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance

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
    print("MODEL EXPLAINABILITY")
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

    _, X_val, _, _, y_val, _ = split_data(X, y)

    models = joblib.load(MODELS_PATH)
    comparison = pd.read_csv(COMPARISON_PATH)

    best_name = comparison.sort_values(
        by="F1 Score",
        ascending=False
    ).iloc[0]["Model"]

    if best_name not in models:
        raise ValueError(f"Model not found: {best_name}")

    model = models[best_name]

    print(f"\nSelected Model: {best_name}")
    print(f"Validation records: {len(X_val):,}")

    # Use a reproducible sample to keep the analysis efficient.
    sample_size = min(3000, len(X_val))

    X_sample = X_val.sample(
        n=sample_size,
        random_state=RANDOM_STATE
    )

    y_sample = y_val.loc[X_sample.index]

    print(f"Records used for explanation: {sample_size:,}")
    print("\nCalculating permutation importance...")

    result = permutation_importance(
        model,
        X_sample,
        y_sample,
        scoring="f1",
        n_repeats=5,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    importance_df = pd.DataFrame({
        "Feature": FEATURES,
        "Importance Mean": result.importances_mean,
        "Importance Std": result.importances_std
    })

    importance_df = importance_df.sort_values(
        by="Importance Mean",
        ascending=False
    ).reset_index(drop=True)

    importance_df.to_csv(
        BASE / "feature_importance.csv",
        index=False
    )

    print("\nFEATURE IMPORTANCE")
    print("=" * 65)
    print(importance_df.to_string(index=False))

    # Create feature importance chart.
    chart_df = importance_df.sort_values(
        by="Importance Mean",
        ascending=True
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.barh(
        chart_df["Feature"],
        chart_df["Importance Mean"],
        xerr=chart_df["Importance Std"],
        capsize=3
    )

    ax.set_title(
        f"Feature Importance - {best_name}",
        fontsize=14,
        fontweight="bold"
    )
    ax.set_xlabel("Mean decrease in F1 score")
    ax.set_ylabel("Feature")
    ax.grid(axis="x", alpha=0.25)

    plt.tight_layout()

    plt.savefig(
        BASE / "feature_importance.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # Generate a readable text report.
    report_path = BASE / "feature_importance_report.txt"

    with open(report_path, "w", encoding="utf-8") as file:
        file.write("HOTEL RISK MANAGER\n")
        file.write("MODEL EXPLAINABILITY REPORT\n")
        file.write("=" * 55 + "\n\n")
        file.write(f"Selected Model: {best_name}\n")
        file.write(f"Dataset: Validation sample ({sample_size} records)\n")
        file.write("Method: Permutation Importance\n")
        file.write("Scoring Metric: F1 Score\n\n")
        file.write(importance_df.to_string(index=False))
        file.write("\n\nInterpretation:\n")
        file.write(
            "Features with larger positive importance values "
            "had a greater impact on the model's F1 score "
            "when their values were shuffled.\n"
        )
        file.write(
            "Importance measures predictive contribution, "
            "not causation.\n"
        )

    print("\nGenerated files:")
    print("- feature_importance.csv")
    print("- feature_importance.png")
    print("- feature_importance_report.txt")

    print("\n" + "=" * 65)
    print("MODEL EXPLAINABILITY COMPLETED SUCCESSFULLY")
    print("=" * 65)


if __name__ == "__main__":
    main()
