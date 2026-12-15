
import pandas as pd
import joblib
import matplotlib.pyplot as plt\nfrom pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    ConfusionMatrixDisplay
)

BASE = Path(__file__).resolve().parent\nDATA_FILE = BASE / "hotel_cleaned.csv"
MODEL_FILE = BASE / "tuned_random_forest.pkl.gz"

df = pd.read_csv(DATA_FILE)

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

X = df[features]
y = df["is_canceled"]

# Recreate the same 70/15/15 split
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

# Load the tuned model
model = joblib.load(MODEL_FILE)

# Evaluate on the untouched test set
predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]

metrics = {
    "Accuracy": accuracy_score(y_test, predictions),
    "Precision": precision_score(y_test, predictions, zero_division=0),
    "Recall": recall_score(y_test, predictions, zero_division=0),
    "F1 Score": f1_score(y_test, predictions, zero_division=0),
    "ROC AUC": roc_auc_score(y_test, probabilities)
}

print("\n========== FINAL TEST RESULTS ==========")

for name, value in metrics.items():
    print(f"{name}: {value:.4f}")

# Classification report
report = classification_report(
    y_test,
    predictions,
    target_names=["Not Canceled", "Canceled"],
    zero_division=0
)

print("\n========== CLASSIFICATION REPORT ==========")
print(report)

with open(BASE / "test_classification_report.txt", "w") as file:
    file.write(report)

# Confusion Matrix
display = ConfusionMatrixDisplay.from_predictions(
    y_test,
    predictions,
    display_labels=["Not Canceled", "Canceled"],
    cmap="Blues"
)

plt.title("Tuned Random Forest - Test Confusion Matrix")
plt.tight_layout()
plt.savefig(BASE / "test_confusion_matrix.png", dpi=300)
plt.close()

# Save metrics
pd.DataFrame([metrics]).to_csv(
    BASE / "test_metrics.csv",
    index=False
)

print("\nEvaluation completed successfully!")
print("Saved: test_metrics.csv")
print("Saved: test_classification_report.txt")
print("Saved: test_confusion_matrix.png")
