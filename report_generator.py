
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image,
    PageBreak,
    KeepTogether
)

BASE = Path(__file__).resolve().parent
OUTPUT = BASE / "Hotel_Risk_Manager_Report.pdf"

FILES = {
    "baseline": BASE / "baseline_model_comparison.csv",
    "tuned": BASE / "tuned_model_comparison.csv",
    "final": BASE / "final_test_metrics.csv",
    "importance": BASE / "feature_importance.csv",
    "monitoring": BASE / "monitoring_report.csv",
    "confusion": BASE / "test_confusion_matrix.png",
    "features_chart": BASE / "feature_importance.png",
    "monitoring_chart": BASE / "monitoring_dashboard.png"
}

NAVY = colors.HexColor("#14243A")
GOLD = colors.HexColor("#C9A45C")
LIGHT = colors.HexColor("#F1F4F8")
DARK = colors.HexColor("#263445")
GREEN = colors.HexColor("#25845B")


def safe_read_csv(path):
    if not path.exists():
        return None

    try:
        return pd.read_csv(path)
    except Exception:
        return None


def add_table(data, widths=None):
    table = Table(
        data,
        colWidths=widths,
        repeatRows=1
    )

    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#D9DEE7")),
        ("BACKGROUND", (0, 1), (-1, -1), colors.white),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [
            colors.white, LIGHT
        ]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    ]))

    return table


def add_section(story, title, styles):
    story.append(Spacer(1, 12))
    story.append(Paragraph(title, styles["Section"]))
    story.append(Spacer(1, 6))


def add_chart(story, path, width=6.5 * inch):
    if not path.exists():
        story.append(
            Paragraph(
                f"Chart unavailable: {path.name}",
                getSampleStyleSheet()["Normal"]
            )
        )
        return

    img = Image(str(path))

    ratio = img.imageHeight / img.imageWidth
    img.drawWidth = width
    img.drawHeight = width * ratio

    max_height = 4.5 * inch

    if img.drawHeight > max_height:
        scale = max_height / img.drawHeight
        img.drawWidth *= scale
        img.drawHeight *= scale

    story.append(img)
    story.append(Spacer(1, 10))


def draw_page(canvas, document):
    canvas.saveState()

    width, height = A4

    canvas.setFillColor(NAVY)
    canvas.rect(0, height - 0.22 * inch, width, 0.22 * inch, fill=1)

    canvas.setStrokeColor(GOLD)
    canvas.setLineWidth(1)
    canvas.line(
        0.65 * inch,
        0.55 * inch,
        width - 0.65 * inch,
        0.55 * inch
    )

    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(DARK)

    canvas.drawString(
        0.65 * inch,
        0.35 * inch,
        "HOTEL RISK MANAGER | PROJECT REPORT"
    )

    canvas.drawRightString(
        width - 0.65 * inch,
        0.35 * inch,
        f"Page {document.page}"
    )

    canvas.restoreState()


def main():
    print("=" * 65)
    print("HOTEL RISK MANAGER")
    print("PDF REPORT GENERATOR")
    print("=" * 65)

    baseline = safe_read_csv(FILES["baseline"])
    tuned = safe_read_csv(FILES["tuned"])
    final = safe_read_csv(FILES["final"])
    importance = safe_read_csv(FILES["importance"])
    monitoring = safe_read_csv(FILES["monitoring"])

    if final is None or final.empty:
        raise FileNotFoundError(
            "final_test_metrics.csv not found. "
            "Run evaluate_model.py first."
        )

    if tuned is None or tuned.empty:
        raise FileNotFoundError(
            "tuned_model_comparison.csv not found. "
            "Run tune_models.py first."
        )

    final_row = final.iloc[0]

    styles = getSampleStyleSheet()

    styles.add(ParagraphStyle(
        name="CoverTitle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=27,
        leading=34,
        textColor=NAVY,
        alignment=TA_CENTER,
        spaceAfter=15
    ))

    styles.add(ParagraphStyle(
        name="Subtitle",
        parent=styles["Normal"],
        fontSize=12,
        leading=18,
        textColor=DARK,
        alignment=TA_CENTER
    ))

    styles.add(ParagraphStyle(
        name="Section",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=15,
        leading=20,
        textColor=NAVY,
        spaceBefore=8,
        spaceAfter=6
    ))

    styles.add(ParagraphStyle(
        name="BodyCustom",
        parent=styles["BodyText"],
        fontSize=9,
        leading=15,
        textColor=DARK,
        spaceAfter=7
    ))

    styles.add(ParagraphStyle(
        name="SmallCustom",
        parent=styles["BodyText"],
        fontSize=8,
        leading=12,
        textColor=DARK
    ))

    story = []

    # Cover page.
    story.append(Spacer(1, 1.4 * inch))

    story.append(Paragraph(
        "HOTEL RISK MANAGER",
        styles["CoverTitle"]
    ))

    story.append(Paragraph(
        "Machine Learning-Based Hotel Booking "
        "Cancellation Risk Prediction",
        styles["Subtitle"]
    ))

    story.append(Spacer(1, 0.45 * inch))

    cover_data = [
        ["PROJECT REPORT", "FINAL VERSION"],
        ["Dataset Records", "87,010"],
        ["Selected Model", str(final_row["Model"])],
        ["Test Accuracy", f"{final_row['Accuracy'] * 100:.2f}%"],
        ["Test F1 Score", f"{final_row['F1 Score'] * 100:.2f}%"]
    ]

    story.append(add_table(cover_data, [2.5 * inch, 2.5 * inch]))

    story.append(Spacer(1, 1.2 * inch))

    story.append(Paragraph(
        "Prepared as a machine learning project report.",
        styles["Subtitle"]
    ))

    story.append(PageBreak())

    # Project overview.
    add_section(story, "1. Project Overview", styles)

    story.append(Paragraph(
        "Hotel Risk Manager is a machine learning application "
        "designed to estimate the probability of hotel booking "
        "cancellation. It provides risk classification, "
        "explanations of important prediction features, "
        "monitoring reports, and practical recommendations.",
        styles["BodyCustom"]
    ))

    story.append(Paragraph(
        "<b>Project objective:</b> Support hotel management "
        "with data-driven insights that help prioritize "
        "booking follow-up and reservation review.",
        styles["BodyCustom"]
    ))

    add_section(story, "2. Dataset Information", styles)

    dataset_data = [
        ["Property", "Value"],
        ["Total records", "87,010"],
        ["Dataset columns", "10"],
        ["Training records", "60,907"],
        ["Validation records", "13,051"],
        ["Test records", "13,052"],
        ["Target variable", "is_canceled"]
    ]

    story.append(add_table(
        dataset_data,
        [2.5 * inch, 2.5 * inch]
    ))

    story.append(Paragraph(
        "The dataset was divided into training, validation, "
        "and test subsets using stratified splitting. "
        "The test subset was kept separate during model training "
        "and hyperparameter tuning.",
        styles["BodyCustom"]
    ))

    # Baseline results.
    if baseline is not None and not baseline.empty:
        add_section(story, "3. Baseline Model Comparison", styles)

        columns = [
            "Model", "Accuracy", "Precision", "Recall", "F1 Score"
        ]

        available = [
            col for col in columns if col in baseline.columns
        ]

        data = [available]

        for _, row in baseline.iterrows():
            values = []

            for col in available:
                value = row[col]

                if col == "Model":
                    values.append(str(value))
                elif pd.notna(value):
                    values.append(f"{float(value) * 100:.2f}%")
                else:
                    values.append("N/A")

            data.append(values)

        story.append(add_table(data))

    # Tuned results.
    add_section(story, "4. Hyperparameter Tuning", styles)

    columns = [
        "Model", "Accuracy", "Precision", "Recall", "F1 Score"
    ]

    available = [
        col for col in columns if col in tuned.columns
    ]

    tuned_data = [available]

    for _, row in tuned.iterrows():
        values = []

        for col in available:
            value = row[col]

            if col == "Model":
                values.append(str(value))
            elif pd.notna(value):
                values.append(f"{float(value) * 100:.2f}%")
            else:
                values.append("N/A")

        tuned_data.append(values)

    story.append(add_table(tuned_data))

    story.append(Paragraph(
        "Random Forest achieved the best validation F1 score "
        "among the evaluated tuned models and was selected "
        "for final testing.",
        styles["BodyCustom"]
    ))

    # Final evaluation.
    add_section(story, "5. Final Test Evaluation", styles)

    metric_data = [
        ["Metric", "Test Result"],
        ["Selected Model", str(final_row["Model"])],
        ["Accuracy", f"{final_row['Accuracy'] * 100:.2f}%"],
        ["Precision", f"{final_row['Precision'] * 100:.2f}%"],
        ["Recall", f"{final_row['Recall'] * 100:.2f}%"],
        ["F1 Score", f"{final_row['F1 Score'] * 100:.2f}%"],
        ["ROC AUC", f"{final_row['ROC AUC'] * 100:.2f}%"]
    ]

    story.append(add_table(
        metric_data,
        [2.5 * inch, 2.5 * inch]
    ))

    story.append(Paragraph(
        "The final test results provide an independent estimate "
        "of the selected model's performance on previously "
        "unseen records.",
        styles["BodyCustom"]
    ))

    add_section(story, "6. Confusion Matrix", styles)
    add_chart(story, FILES["confusion"])

    story.append(PageBreak())

    # Explainability.
    add_section(story, "7. Model Explainability", styles)

    if importance is not None and not importance.empty:
        display = importance.head(9)

        importance_data = [
            ["Feature", "Importance Mean"]
        ]

        for _, row in display.iterrows():
            importance_data.append([
                str(row["Feature"]),
                f"{row['Importance Mean']:.5f}"
            ])

        story.append(add_table(importance_data))

    story.append(Paragraph(
        "Permutation Importance was used to estimate how "
        "shuffling each feature affects the model's F1 score. "
        "Higher positive values indicate greater predictive "
        "importance in the evaluated sample. These values "
        "do not establish causation.",
        styles["BodyCustom"]
    ))

    add_chart(story, FILES["features_chart"])

    # Monitoring.
    add_section(story, "8. Model Monitoring", styles)

    if monitoring is not None and not monitoring.empty:
        monitoring_data = [
            ["Feature", "PSI", "Drift Status"]
        ]

        for _, row in monitoring.iterrows():
            psi = row["PSI"]

            monitoring_data.append([
                str(row["Feature"]),
                f"{float(psi):.5f}" if pd.notna(psi) else "N/A",
                str(row["Drift Status"])
            ])

        story.append(add_table(monitoring_data))

    add_chart(story, FILES["monitoring_chart"])

    story.append(Paragraph(
        "The available monitoring demonstration compared "
        "the training subset with the validation subset. "
        "It is an initial monitoring demonstration and "
        "not a live production monitoring result.",
        styles["BodyCustom"]
    ))

    # Recommendations.
    add_section(story, "9. Recommendation Engine", styles)

    recommendations = [
        "High risk: Manually review the booking and confirm "
        "arrival details with the guest.",
        "Medium risk: Send a confirmation message and monitor "
        "the reservation.",
        "Low risk: Continue with the standard booking process.",
        "Review previous cancellations and special requests "
        "when available."
    ]

    for item in recommendations:
        story.append(Paragraph(
            f"&bull; {item}",
            styles["BodyCustom"]
        ))

    # Conclusion.
    add_section(story, "10. Conclusion", styles)

    story.append(Paragraph(
        "The Hotel Risk Manager project demonstrates an "
        "end-to-end machine learning workflow, including "
        "data preparation, baseline training, hyperparameter "
        "tuning, independent testing, model explainability, "
        "recommendation generation, and monitoring.",
        styles["BodyCustom"]
    ))

    story.append(Paragraph(
        "The selected Random Forest model achieved a test "
        f"F1 score of {final_row['F1 Score'] * 100:.2f}% "
        f"and a test ROC AUC of {final_row['ROC AUC'] * 100:.2f}%. "
        "The application is intended as a decision-support "
        "tool. Predictions should be reviewed by hotel staff "
        "and should not be treated as guaranteed outcomes.",
        styles["BodyCustom"]
    ))

    # Generate PDF.
    document = SimpleDocTemplate(
        str(OUTPUT),
        pagesize=A4,
        rightMargin=0.65 * inch,
        leftMargin=0.65 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.75 * inch,
        title="Hotel Risk Manager Project Report",
        author="Hotel Risk Manager Project Team"
    )

    document.build(
        story,
        onFirstPage=draw_page,
        onLaterPages=draw_page
    )

    print("\nPDF report generated successfully.")
    print(f"Output: {OUTPUT}")
    print("\nIncluded sections:")
    print("- Project Overview")
    print("- Dataset Information")
    print("- Baseline Model Comparison")
    print("- Hyperparameter Tuning")
    print("- Final Test Evaluation")
    print("- Confusion Matrix")
    print("- Model Explainability")
    print("- Model Monitoring")
    print("- Recommendation Engine")
    print("- Conclusion")

    print("\nREPORT GENERATION COMPLETED")


if __name__ == "__main__":
    main()
