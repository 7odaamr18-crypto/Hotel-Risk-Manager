
import pandas as pd

data = pd.read_csv("hotel_bookings.csv")

print("=" * 50)
print("HOTEL DATA QUALITY AUDIT")
print("=" * 50)

# 1. Dataset overview
print("\n1. DATASET OVERVIEW")
print("Rows:", data.shape[0])
print("Columns:", data.shape[1])
print("Exact duplicate rows:", data.duplicated().sum())

# 2. Missing values
print("\n2. MISSING VALUES")
missing = data.isnull().sum()
print(missing[missing > 0].sort_values(ascending=False))

# 3. Target validation
print("\n3. TARGET VALIDATION")
print(data["is_canceled"].value_counts(dropna=False))
print("\nCancellation percentages:")
print(data["is_canceled"].value_counts(normalize=True) * 100)

# 4. Check suspicious values
print("\n4. INVALID OR SUSPICIOUS VALUES")

checks = {
    "Negative lead_time": (data["lead_time"] < 0).sum(),
    "Negative ADR": (data["adr"] < 0).sum(),
    "Zero adults": (data["adults"] == 0).sum(),
    "Negative children": (data["children"] < 0).sum(),
    "Invalid target values": (~data["is_canceled"].isin([0, 1])).sum()
}

for name, count in checks.items():
    print(name + ":", count)

# 5. Cancellation rate by hotel
print("\n5. CANCELLATION RATE BY HOTEL")
hotel_analysis = data.groupby("hotel").agg(
    bookings=("is_canceled", "count"),
    cancellation_rate=("is_canceled", "mean")
)
hotel_analysis["cancellation_rate"] *= 100
print(hotel_analysis.round(2))

# 6. Cancellation rate by deposit type
print("\n6. CANCELLATION RATE BY DEPOSIT TYPE")
deposit_analysis = data.groupby("deposit_type").agg(
    bookings=("is_canceled", "count"),
    cancellation_rate=("is_canceled", "mean")
)
deposit_analysis["cancellation_rate"] *= 100
print(deposit_analysis.round(2))

# 7. Outlier inspection using IQR
print("\n7. OUTLIER INSPECTION")

numeric_columns = [
    "lead_time",
    "adr",
    "adults",
    "children",
    "booking_changes",
    "total_of_special_requests"
]

for column in numeric_columns:
    values = data[column].dropna()

    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    outliers = ((values < lower) | (values > upper)).sum()

    print(f"{column}: {outliers} possible outliers")

# 8. Save audit results
hotel_analysis.to_csv("hotel_cancellation_by_hotel.csv")
deposit_analysis.to_csv("hotel_cancellation_by_deposit.csv")

print("\nAudit completed successfully!")
