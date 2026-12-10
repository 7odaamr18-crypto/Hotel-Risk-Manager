
import pandas as pd
import numpy as np
import time

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# 1. Load cleaned dataset
data = pd.read_csv("hotel_cleaned.csv")

# 2. Define features and target
features = [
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

X = data[features]
y = data["is_canceled"]

numeric_features = [
    "lead_time",
    "adults",
    "children",
    "previous_cancellations",
    "adr",
    "total_of_special_requests"
]

categorical_features = [
    "hotel",
    "market_segment",
    "deposit_type"
]

# 3. Split data: 70% train, 15% validation, 15% test
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("TRAINING:", X_train.shape)
print("VALIDATION:", X_val.shape)
print("TEST:", X_test.shape)

# 4. Preprocessing
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# 5. Define three different models
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42,
        class_weight="balanced"
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=150,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced"
    )
}

results = []
trained_models = {}

# 6. Train and evaluate on validation data
for name, model in models.items():

    pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("model", model)
    ])

    start = time.time()

    pipeline.fit(X_train, y_train)

    training_time = time.time() - start

    predictions = pipeline.predict(X_val)
    scores = pipeline.predict_proba(X_val)[:, 1]

    metrics = {
        "Model": name,
        "Accuracy": accuracy_score(y_val, predictions),
        "Precision": precision_score(
            y_val, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_val, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_val, predictions, zero_division=0
        ),
        "ROC AUC": roc_auc_score(y_val, scores),
        "Training Time": training_time
    }

    results.append(metrics)
    trained_models[name] = pipeline

    print("\n", name)
    for metric, value in metrics.items():
        if metric != "Model":
            print(f"{metric}: {value:.4f}")

# 7. Cross-validation on training data only
print("\n===== 5-FOLD CROSS VALIDATION =====")

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

for name, model in models.items():

    pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("model", model)
    ])

    cv_scores = cross_val_score(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring="f1",
        n_jobs=-1
    )

    print(
        name,
        "CV F1:",
        round(cv_scores.mean(), 4),
        "+/-",
        round(cv_scores.std(), 4)
    )

# 8. Save validation comparison
results_df = pd.DataFrame(results)
results_df = results_df.sort_values(
    by="F1 Score",
    ascending=False
)

results_df.to_csv(
    "baseline_model_comparison.csv",
    index=False
)

print("\n===== VALIDATION COMPARISON =====")
print(results_df.to_string(index=False))

print("\nBaseline training completed!")
print("Test data has NOT been used.")
