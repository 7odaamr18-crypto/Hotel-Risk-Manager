from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

BASE = Path(__file__).resolve().parent
DATA_PATH = BASE / "hotel_cleaned.csv"
REPORT_PATH = BASE / "monitoring_report.csv"
SUMMARY_PATH = BASE / "monitoring_summary.txt"
CHART_PATH = BASE / "monitoring_dashboard.png"

FEATURES = [
    "hotel", "lead_time", "adults", "children",
    "previous_cancellations", "market_segment",
    "deposit_type", "adr", "total_of_special_requests"
]


def calculate_psi(reference, current, bins=10):
    reference = pd.Series(reference).dropna()
    current = pd.Series(current).dropna()

    if reference.empty or current.empty:
        return np.nan

    if pd.api.types.is_numeric_dtype(reference):
        quantiles = np.linspace(0, 1, bins + 1)
        edges = np.unique(reference.quantile(quantiles).to_numpy())
        if len(edges) < 3:
            values = np.unique(pd.concat([reference, current]).to_numpy())
            if len(values) < 2:
                return 0.0
            edges = np.linspace(float(values.min()), float(values.max()), min(bins, 5) + 1)
        edges[0] = -np.inf
        edges[-1] = np.inf
        ref_counts = pd.cut(reference, bins=edges, include_lowest=True).value_counts(sort=False)
        cur_counts = pd.cut(current, bins=edges, include_lowest=True).value_counts(sort=False)
    else:
        categories = sorted(set(reference.astype(str)) | set(current.astype(str)))
        ref_counts = reference.astype(str).value_counts().reindex(categories, fill_value=0)
        cur_counts = current.astype(str).value_counts().reindex(categories, fill_value=0)

    ref_pct = np.clip(ref_counts.to_numpy(dtype=float) / len(reference), 1e-6, None)
    cur_pct = np.clip(cur_counts.to_numpy(dtype=float) / len(current), 1e-6, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    data = pd.read_csv(DATA_PATH)
    missing = [column for column in FEATURES if column not in data.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    reference, current = train_test_split(
        data[FEATURES],
        test_size=0.30,
        random_state=42
    )

    rows = []
    for feature in FEATURES:
        psi = calculate_psi(reference[feature], current[feature])
        status = "Low" if psi < 0.10 else "Moderate" if psi < 0.25 else "High"
        rows.append({
            "Feature": feature,
            "PSI": psi,
            "Drift Status": status,
            "Reference Missing %": round(reference[feature].isna().mean() * 100, 2),
            "Current Missing %": round(current[feature].isna().mean() * 100, 2)
        })

    report = pd.DataFrame(rows).sort_values("PSI", ascending=False)
    report.to_csv(REPORT_PATH, index=False)

    summary = [
        "HOTEL RISK MANAGER",
        "MODEL MONITORING",
        "",
        "Selected Model: Tuned Random Forest",
        "Monitoring Mode: Demonstration sample from the cleaned historical dataset",
        f"Reference Records: {len(reference):,}",
        f"Current Records: {len(current):,}",
        "",
        "This is a reproducible demonstration, not a live production data feed.",
        "PSI is a screening indicator and should be reviewed with domain context.",
        "",
        "DATA DRIFT REPORT",
        report.to_string(index=False)
    ]
    SUMMARY_PATH.write_text("\n".join(summary), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["#D4AF67" if value < 0.10 else "#E5A84B" if value < 0.25 else "#C85C54"
              for value in report["PSI"]]
    ax.barh(report["Feature"], report["PSI"], color=colors)
    ax.axvline(0.10, linestyle="--", linewidth=1, label="Moderate threshold")
    ax.axvline(0.25, linestyle=":", linewidth=1, label="High threshold")
    ax.set_xlabel("Population Stability Index (PSI)")
    ax.set_title("Historical Sample Drift Monitoring")
    ax.invert_yaxis()
    ax.legend()
    fig.tight_layout()
    fig.savefig(CHART_PATH, dpi=180)
    plt.close(fig)

    print(f"Saved: {REPORT_PATH.name}")
    print(f"Saved: {SUMMARY_PATH.name}")
    print(f"Saved: {CHART_PATH.name}")


if __name__ == "__main__":
    main()
