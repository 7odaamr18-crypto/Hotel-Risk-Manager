
import pandas as pd
import joblib
import matplotlib.pyplot as plt\nfrom pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance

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

# Recreate the original data split
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

# Load the tuned model
model = joblib.load(MODEL_FILE)

# Calculate permutation importance on validation data
results = permutation_importance(
    model,
    X_val,
    y_val,
    scoring="f1",
    n_repeats=5,
    random_state=42,
    n_jobs=-1
)

importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": results.importances_mean,
    "Std": results.importances_std
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\n========== FEATURE IMPORTANCE ==========")
print(importance_df.to_string(index=False))

# Save results
importance_df.to_csv(
    BASE / "feature_importance.csv",
    index=False
)

# Plot feature importance
plt.figure(figsize=(10, 6))

plt.barh(
    importance_df["Feature"],
    importance_df["Importance"],
    xerr=importance_df["Std"]
)

plt.xlabel("Mean F1 Score Decrease")
plt.ylabel("Features")
plt.title("Feature Importance - Tuned Random Forest")
plt.gca().invert_yaxis()

plt.tight_layout()
plt.savefig(BASE / "feature_importance.png", dpi=300)
plt.close()

print("\nExplainability completed successfully!")
print("Saved: feature_importance.csv")
print("Saved: feature_importance.png")
