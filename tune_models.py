
from pathlib import Path
import time
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

BASE = Path(__file__).resolve().parent
DATA_PATH = BASE / "hotel_cleaned.csv"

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
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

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
        X, y,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=y
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=y_temp
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


def build_pipeline(X):
    numeric_features = X.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    categorical_features = [
        col for col in FEATURES if col not in numeric_features
    ]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, numeric_features),
        ("cat", categorical_pipeline, categorical_features)
    ])

    return preprocessor


def evaluate_model(model, X, y):
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]

    return {
        "Accuracy": accuracy_score(y, predictions),
        "Precision": precision_score(
            y, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y, predictions, zero_division=0
        ),
        "ROC AUC": roc_auc_score(y, probabilities)
    }


def main():
    print("=" * 65)
    print("HOTEL RISK MANAGER")
    print("HYPERPARAMETER TUNING")
    print("=" * 65)

    X, y = load_data()

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)

    print(f"\nDataset records: {len(X):,}")
    print(f"Training records: {len(X_train):,}")
    print(f"Validation records: {len(X_val):,}")
    print(f"Test records: {len(X_test):,}")

    print("\nTest data will not be used during tuning.")

    preprocessor = build_pipeline(X_train)

    random_forest_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", RandomForestClassifier(
            random_state=RANDOM_STATE,
            n_jobs=-1,
            class_weight="balanced"
        ))
    ])

    logistic_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", LogisticRegression(
            max_iter=2000,
            random_state=RANDOM_STATE,
            class_weight="balanced"
        ))
    ])

    rf_parameters = {
        "model__n_estimators": [100, 150, 200, 300],
        "model__max_depth": [10, 15, 20, 25, None],
        "model__min_samples_split": [2, 5, 10],
        "model__min_samples_leaf": [1, 2, 4],
        "model__max_features": ["sqrt", "log2"],
    }

    lr_parameters = {
        "model__C": [0.01, 0.1, 1, 5, 10],
        "model__solver": ["lbfgs"],
    }

    cv = StratifiedKFold(
        n_splits=3,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    results = []
    tuned_models = {}

    searches = [
        (
            "Random Forest",
            random_forest_pipeline,
            rf_parameters,
            15
        ),
        (
            "Logistic Regression",
            logistic_pipeline,
            lr_parameters,
            5
        )
    ]

    for name, pipeline, parameters, iterations in searches:
        print("\n" + "=" * 65)
        print(f"Tuning {name}...")
        print("=" * 65)

        start = time.time()

        search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=parameters,
            n_iter=iterations,
            scoring="f1",
            cv=cv,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=1,
            refit=True
        )

        search.fit(X_train, y_train)

        elapsed = time.time() - start

        best_model = search.best_estimator_
        metrics = evaluate_model(best_model, X_val, y_val)

        tuned_models[name] = best_model

        row = {
            "Model": name,
            **metrics,
            "CV F1 Mean": search.best_score_,
            "Training Time": elapsed,
            "Best Parameters": str(search.best_params_)
        }

        results.append(row)

        print(f"\nBest CV F1: {search.best_score_:.4f}")
        print(f"Validation Accuracy: {metrics['Accuracy']:.4f}")
        print(f"Validation Precision: {metrics['Precision']:.4f}")
        print(f"Validation Recall: {metrics['Recall']:.4f}")
        print(f"Validation F1: {metrics['F1 Score']:.4f}")
        print(f"Validation ROC AUC: {metrics['ROC AUC']:.4f}")
        print(f"Time: {elapsed:.2f} seconds")
        print(f"Best Parameters: {search.best_params_}")

    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(
        by="F1 Score",
        ascending=False
    )

    output_csv = BASE / "tuned_model_comparison.csv"
    output_models = BASE / "tuned_models.joblib"

    results_df.to_csv(output_csv, index=False)

    joblib.dump(tuned_models, output_models, compress=3)

    print("\n" + "=" * 75)
    print("TUNED MODEL COMPARISON")
    print("=" * 75)

    display_columns = [
        "Model",
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC AUC",
        "CV F1 Mean",
        "Training Time"
    ]

    print(results_df[display_columns].to_string(index=False))

    print("\nSaved:")
    print("- tuned_model_comparison.csv")
    print("- tuned_models.joblib")

    print("\nTest dataset was not used.")
    print("\nHYPERPARAMETER TUNING COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
