
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

data = pd.read_csv("hotel_model_data.csv")

sns.set_theme(style="whitegrid")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

sns.countplot(
    data=data,
    x="is_canceled",
    ax=axes[0, 0]
)
axes[0, 0].set_title("Booking Cancellation Distribution")
axes[0, 0].set_xticks([0, 1], ["Not Canceled", "Canceled"])

sns.boxplot(
    data=data,
    x="is_canceled",
    y="lead_time",
    ax=axes[0, 1]
)
axes[0, 1].set_title("Lead Time vs Cancellation")

sns.countplot(
    data=data,
    x="hotel",
    hue="is_canceled",
    ax=axes[1, 0]
)
axes[1, 0].set_title("Cancellation by Hotel Type")

sns.countplot(
    data=data,
    x="deposit_type",
    hue="is_canceled",
    ax=axes[1, 1]
)
axes[1, 1].set_title("Cancellation by Deposit Type")

plt.tight_layout()
plt.savefig("eda_results.png", dpi=300)
plt.show()

print("EDA completed successfully!")
