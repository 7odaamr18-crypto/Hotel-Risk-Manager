
import pandas as pd

df = pd.read_csv("hotel_bookings.csv")

print("\n===== DUPLICATE INVESTIGATION =====")

duplicates = df[df.duplicated(keep=False)]

print("Rows involved in duplicates:", len(duplicates))
print("\nSample duplicate records:")
print(duplicates.head(10).to_string(index=False))

print("\n===== NEGATIVE ADR INVESTIGATION =====")

negative_adr = df[df["adr"] < 0]
print(negative_adr.to_string(index=False))

print("\n===== ZERO ADULTS INVESTIGATION =====")

zero_adults = df[df["adults"] == 0]

print("Number of bookings with zero adults:", len(zero_adults))
print(
    zero_adults[
        ["adults", "children", "babies", "is_canceled", "hotel"]
    ].head(20).to_string(index=False)
)

print("\n===== MISSING VALUES PERCENTAGE =====")

missing = df.isnull().mean() * 100
print(missing[missing > 0].round(2).sort_values(ascending=False))

print("\n===== LEAKAGE CHECK =====")

leakage_columns = [
    "reservation_status",
    "reservation_status_date"
]

for column in leakage_columns:
    print(column, "-> Exclude from model")

print("\nReview completed successfully!")
