def generate_recommendations(booking, cancellation_probability, language="en"):
    """Return practical, rule-based booking actions in English or Arabic.

    cancellation_probability is expected as a fraction between 0 and 1.
    These are decision-support suggestions, not guarantees.
    """
    probability = float(cancellation_probability)
    probability = min(max(probability, 0.0), 1.0)
    is_ar = str(language).lower().startswith("ar")

    if probability < 0.35:
        risk = "مخاطر منخفضة" if is_ar else "Low"
    elif probability < 0.65:
        risk = "مخاطر متوسطة" if is_ar else "Medium"
    else:
        risk = "مخاطر مرتفعة" if is_ar else "High"

    recommendations = []

    deposit = str(booking.get("deposit_type", "")).strip().lower()
    lead_time = float(booking.get("lead_time", 0) or 0)
    previous_cancellations = int(booking.get("previous_cancellations", 0) or 0)
    special_requests = int(booking.get("total_of_special_requests", 0) or 0)
    market_segment = str(booking.get("market_segment", "")).strip().lower()

    if probability >= 0.65:
        recommendations.append(
            "تواصل مع الضيف لتأكيد نية الوصول وتفاصيل الحجز." if is_ar
            else "Contact the guest to reconfirm arrival intent and booking details."
        )
        recommendations.append(
            "راجع سياسة الضمان أو العربون بما يتوافق مع سياسة الفندق." if is_ar
            else "Review guarantee or deposit options in line with hotel policy."
        )
    elif probability >= 0.35:
        recommendations.append(
            "أرسل رسالة تذكير قبل موعد الوصول واطلب تأكيد الحجز." if is_ar
            else "Send a reminder before arrival and request booking confirmation."
        )
    else:
        recommendations.append(
            "حافظ على التواصل المعتاد مع الضيف وأرسل تفاصيل الوصول." if is_ar
            else "Maintain normal guest communication and share arrival details."
        )

    if lead_time >= 90:
        recommendations.append(
            "بما أن الحجز مبكر، أرسل تذكيراً إضافياً قبل الوصول." if is_ar
            else "Because the booking was made well in advance, schedule an additional pre-arrival reminder."
        )

    if previous_cancellations > 0:
        recommendations.append(
            "راجع سجل الإلغاءات السابقة عند تحديد مستوى المتابعة." if is_ar
            else "Consider the guest's previous cancellation history when prioritizing follow-up."
        )

    if "non refund" in deposit or "non_refund" in deposit:
        recommendations.append(
            "تأكد من وضوح شروط الحجز غير القابل للاسترداد للضيف." if is_ar
            else "Ensure the non-refundable booking terms are clearly communicated to the guest."
        )

    if special_requests > 0:
        recommendations.append(
            "أكد تلبية الطلبات الخاصة لتقليل أي أسباب محتملة لعدم الحضور." if is_ar
            else "Confirm the special requests to reduce avoidable guest dissatisfaction."
        )

    if "online" in market_segment:
        recommendations.append(
            "استخدم قناة الحجز الأصلية لإرسال التحديثات والتأكيدات." if is_ar
            else "Use the original online booking channel for updates and confirmations."
        )

    return {
        "risk_label": risk,
        "cancellation_probability": round(probability * 100, 2),
        "model": "Tuned Random Forest",
        "recommendations": recommendations,
        "disclaimer": (
            "التوصيات مساعدة لاتخاذ القرار ولا تمثل ضماناً لنتيجة الحجز."
            if is_ar else
            "Recommendations support staff decisions and do not guarantee a booking outcome."
        )
    }
