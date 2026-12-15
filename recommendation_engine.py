
from typing import Dict, List, Any


def classify_risk(probability: float) -> str:
    """
    Classify cancellation risk using the predicted probability.
    """

    probability = max(0.0, min(1.0, float(probability)))

    if probability >= 0.65:
        return "High"

    if probability >= 0.35:
        return "Medium"

    return "Low"


def generate_recommendations(
    booking_data: Dict[str, Any],
    probability: float,
    language: str = "en"
) -> Dict[str, Any]:
    """
    Generate practical recommendations based on the model prediction
    and booking information.

    Args:
        booking_data: Dictionary containing booking features.
        probability: Predicted cancellation probability (0 to 1).
        language: "en" for English or "ar" for Arabic.

    Returns:
        Dictionary containing risk level, probability and recommendations.
    """

    probability = max(0.0, min(1.0, float(probability)))

    risk_level = classify_risk(probability)

    is_arabic = language.lower().startswith("ar")

    recommendations: List[str] = []

    lead_time = float(booking_data.get("lead_time", 0) or 0)
    previous_cancellations = float(
        booking_data.get("previous_cancellations", 0) or 0
    )
    deposit_type = str(
        booking_data.get("deposit_type", "")
    ).strip().lower()

    special_requests = float(
        booking_data.get("total_of_special_requests", 0) or 0
    )

    # General recommendations based on predicted risk.
    if risk_level == "High":
        if is_arabic:
            recommendations.extend([
                "مراجعة الحجز يدويًا قبل اتخاذ أي قرار.",
                "التواصل مع العميل لتأكيد تفاصيل الحجز وموعد الوصول.",
                "متابعة الحجز قبل تاريخ الوصول.",
                "تطبيق سياسة ضمان الحجز المعتمدة في الفندق."
            ])
        else:
            recommendations.extend([
                "Manually review the booking before making a decision.",
                "Contact the guest to confirm booking and arrival details.",
                "Follow up on the reservation before the arrival date.",
                "Apply the hotel's approved booking guarantee policy."
            ])

    elif risk_level == "Medium":
        if is_arabic:
            recommendations.extend([
                "إرسال رسالة تأكيد للعميل.",
                "متابعة حالة الحجز قبل موعد الوصول.",
                "التأكد من وضوح شروط الإلغاء."
            ])
        else:
            recommendations.extend([
                "Send a booking confirmation message to the guest.",
                "Monitor the reservation before the arrival date.",
                "Make sure the cancellation policy is clearly communicated."
            ])

    else:
        if is_arabic:
            recommendations.extend([
                "الاستمرار في إجراءات الحجز المعتادة.",
                "إرسال تفاصيل الحجز وموعد الوصول للعميل."
            ])
        else:
            recommendations.extend([
                "Continue with the standard booking process.",
                "Send the guest their booking and arrival details."
            ])

    # Additional recommendations based on booking attributes.
    if previous_cancellations > 0:
        if is_arabic:
            recommendations.append(
                "توجد إلغاءات سابقة مسجلة؛ يُفضل مراجعة سجل الحجوزات."
            )
        else:
            recommendations.append(
                "Previous cancellations are recorded; review the booking history."
            )

    if lead_time >= 90:
        if is_arabic:
            recommendations.append(
                "الحجز تم قبل الوصول بفترة طويلة؛ يُفضل إرسال تذكير قبل الوصول."
            )
        else:
            recommendations.append(
                "The booking has a long lead time; send a reminder before arrival."
            )

    if deposit_type in ["no deposit", "no_deposit"]:
        if is_arabic:
            recommendations.append(
                "الحجز بدون عربون؛ راجع سياسة ضمان الحجز المتبعة في الفندق."
            )
        else:
            recommendations.append(
                "No deposit is recorded; review the hotel's booking guarantee policy."
            )

    if special_requests > 0:
        if is_arabic:
            recommendations.append(
                "راجع الطلبات الخاصة وتأكد من إمكانية تلبيتها."
            )
        else:
            recommendations.append(
                "Review the guest's special requests and confirm their availability."
            )

    # Remove duplicate recommendations while preserving order.
    recommendations = list(dict.fromkeys(recommendations))

    if is_arabic:
        risk_labels = {
            "Low": "منخفض",
            "Medium": "متوسط",
            "High": "مرتفع"
        }

        return {
            "risk_level": risk_level,
            "risk_label": risk_labels[risk_level],
            "cancellation_probability": round(probability * 100, 2),
            "recommendations": recommendations,
            "model": "Random Forest",
            "disclaimer": (
                "هذه التوصيات أداة مساعدة لاتخاذ القرار "
                "وليست ضمانًا لحدوث الإلغاء."
            )
        }

    return {
        "risk_level": risk_level,
        "risk_label": risk_level,
        "cancellation_probability": round(probability * 100, 2),
        "recommendations": recommendations,
        "model": "Random Forest",
        "disclaimer": (
            "These recommendations support decision-making "
            "and do not guarantee that a cancellation will occur."
        )
    }


if __name__ == "__main__":
    sample_booking = {
        "hotel": "Resort Hotel",
        "lead_time": 120,
        "adults": 2,
        "children": 0,
        "previous_cancellations": 1,
        "market_segment": "Online TA",
        "deposit_type": "No Deposit",
        "adr": 120.0,
        "total_of_special_requests": 1
    }

    sample_probability = 0.78

    result = generate_recommendations(
        sample_booking,
        sample_probability,
        language="en"
    )

    print("=" * 55)
    print("HOTEL RISK MANAGER")
    print("RECOMMENDATION ENGINE")
    print("=" * 55)

    print(f"\nRisk Level: {result['risk_label']}")
    print(
        "Cancellation Probability: "
        f"{result['cancellation_probability']}%"
    )

    print("\nRECOMMENDATIONS")
    print("-" * 55)

    for index, recommendation in enumerate(
        result["recommendations"], start=1
    ):
        print(f"{index}. {recommendation}")

    print("\n" + result["disclaimer"])
    print("\nRECOMMENDATION ENGINE COMPLETED SUCCESSFULLY")
