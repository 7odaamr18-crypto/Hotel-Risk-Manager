
import pandas as pd

print("Loading original dataset...")

df = pd.read_csv("hotel_bookings.csv")

original_rows = len(df)

print("\nOriginal shape:", df.shape)

# 1. Remove exact duplicate records
duplicates_before = df.duplicated().sum()
df = df.drop_duplicates().copy()

print("Exact duplicates removed:", duplicates_before)

# 2. Handle missing values
df["children"] = df["children"].fillna(0)

# 3. Remove invalid ADR values
invalid_adr = df["adr"] < 0
print("Negative ADR rows removed:", invalid_adr.sum())
df = df.loc[~invalid_adr].copy()

# 4. Remove bookings without adults
invalid_guests = df["adults"] == 0
print("Bookings with zero adults removed:", invalid_guests.sum())
df = df.loc[~invalid_guests].copy()

# 5. Select features available for the prediction
selected_features = [
    "hotel",
    "lead_time",
    "adults",
    "children",
    "previous_cancellations",
    "market_segment",
    "deposit_type",
    "adr",
    "booking_changes",
    "total_of_special_requests"
]

target = "is_canceled"

df = df[selected_features + [target]].copy()

# 6. Save cleaned dataset
df.to_csv("hotel_cleaned.csv", index=False)

# 7. Final report
print("\n" + "=" * 45)
print("FINAL CLEANING REPORT")
print("=" * 45)

print("Original rows:", original_rows)
print("Final rows:", len(df))
print("Removed rows:", original_rows - len(df))
print("Final columns:", len(df.columns))

print("\nMissing values:")
print(df.isnull().sum())

print("\nTarget distribution:")
print(df[target].value_counts())

print("\nTarget percentages:")
print((df[target].value_counts(normalize=True) * 100).round(2))

print("\nFinal dataset shape:", df.shape)

print("\nCleaned dataset saved as hotel_cleaned.csv")
print("Cleaning completed successfully!")
