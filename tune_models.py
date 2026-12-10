
import pandas as pd
import time
import joblib

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    RandomizedSearchCV,
    GridSearchCV
)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# 1. Load data
data = pd.read_csv("hotel_cleaned.csv")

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

# 2. Split data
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

# 3. Preprocessing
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

# 4. Cross validation
cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

results = []

# 5. Tune Random Forest
print("\n===== RANDOM FOREST TUNING =====")

rf_pipeline = Pipeline([
    ("preprocessing", preprocessor),
    ("model", RandomForestClassifier(
        random_state=42,
        n_jobs=1
    ))
])

rf_params = {
    "model__n_estimators": [150, 250, 350],
    "model__max_depth": [None, 10, 20, 30],
    "model__min_samples_split": [2, 5, 10],
    "model__min_samples_leaf": [1, 2, 4],
    "model__max_features": ["sqrt", 0.8],
    "model__class_weight": ["balanced", "balanced_subsample"]
}

rf_search = RandomizedSearchCV(
    rf_pipeline,
    param_distributions=rf_params,
    n_iter=12,
    scoring="f1",
    cv=cv,
    random_state=42,
    n_jobs=-1,
    verbose=1
)

start = time.time()
rf_search.fit(X_train, y_train)
rf_time = time.time() - start

best_rf = rf_search.best_estimator_

print("\nBest Random Forest Parameters:")
print(rf_search.best_params_)
print("Best CV F1:", rf_search.best_score_)
print("Tuning Time:", round(rf_time, 2))

# 6. Tune Logistic Regression
print("\n===== LOGISTIC REGRESSION TUNING =====")

lr_pipeline = Pipeline([
    ("preprocessing", preprocessor),
    ("model", LogisticRegression(
        max_iter=1500,
        class_weight="balanced"
    ))
])

lr_params = {
    "model__C": [0.01, 0.1, 1, 5, 10, 20]
}

lr_search = GridSearchCV(
    lr_pipeline,
    param_grid=lr_params,
    scoring="f1",
    cv=cv,
    n_jobs=-1,
    verbose=1
)

start = time.time()
lr_search.fit(X_train, y_train)
lr_time = time.time() - start

best_lr = lr_search.best_estimator_

print("\nBest Logistic Regression Parameters:")
print(lr_search.best_params_)
print("Best CV F1:", lr_search.best_score_)
print("Tuning Time:", round(lr_time, 2))

# 7. Validation evaluation
print("\n===== VALIDATION RESULTS =====")

best_models = {
    "Tuned Random Forest": best_rf,
    "Tuned Logistic Regression": best_lr
}

for name, model in best_models.items():

    predictions = model.predict(X_val)
    probabilities = model.predict_proba(X_val)[:, 1]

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
        "ROC AUC": roc_auc_score(y_val, probabilities)
    }

    results.append(metrics)

    print("\n", name)
    for key, value in metrics.items():
        if key != "Model":
            print(f"{key}: {value:.4f}")

# 8. Save comparison
results_df = pd.DataFrame(results)

results_df.to_csv(
    "tuned_model_comparison.csv",
    index=False
)

# 9. Save tuned models
joblib.dump(best_rf, "tuned_random_forest.pkl")
joblib.dump(best_lr, "tuned_logistic_regression.pkl")

print("\n===== FINAL VALIDATION COMPARISON =====")
print(results_df.to_string(index=False))

print("\nTuning completed successfully!")
print("Test dataset has NOT been used.")
