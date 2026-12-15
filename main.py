
import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from pathlib import Path
from html import escape
import uuid
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay

# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Hotel Risk Manager",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE = Path(__file__).resolve().parent
ASSETS = BASE

MODEL_PATH = BASE / "tuned_random_forest.pkl.gz"
METRICS_PATH = BASE / "test_metrics.csv"
IMPORTANCE_PATH = BASE / "feature_importance.csv"
CONFUSION_PATH = BASE / "test_confusion_matrix.png"
CLASSIFICATION_PATH = BASE / "test_classification_report.txt"

MONITORING_PATH = BASE / "monitoring_report.csv"
MONITORING_IMAGE = BASE / "monitoring_dashboard.png"
MONITORING_SUMMARY = BASE / "monitoring_summary.txt"

REPORT_PATHS = [
    BASE / "Hotel_Risk_Manager_Report.pdf",
    BASE / "hotel_risk_report.pdf",
    BASE / "Hotel_Risk_Report.pdf",
    BASE / "report.pdf"
]

FEATURES = [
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

# =========================================================
# 2. TRANSLATIONS
# =========================================================

T = {
    "English": {
        "brand": "HOTEL RISK MANAGER",
        "tagline": "INTELLIGENT HOTEL ANALYTICS",
        "menu": "WORKSPACE",
        "dashboard": "Dashboard",
        "predict": "Booking Prediction",
        "performance": "Model Performance",
        "monitoring": "Model Monitoring",
        "about": "About Project",
        "system": "SYSTEM STATUS",
        "online": "Model Online",
        "overview": "Business Overview",
        "records": "Cleaned Records",
        "accuracy": "Model Accuracy",
        "f1": "F1 Score",
        "active_model": "Active Model",
        "hero_title": "Hotel Risk Intelligence",
        "hero_subtitle": "Predict booking cancellations and make smarter business decisions.",
        "objective": "Project Objective",
        "objective_text": "An intelligent machine learning platform designed to estimate hotel booking cancellation risk using historical booking data.",
        "quick_actions": "Explore Your Workspace",
        "predict_desc": "Analyze an individual booking and estimate its cancellation probability.",
        "performance_desc": "Review final evaluation results and model explainability.",
        "monitoring_desc": "Monitor feature distribution changes and prediction behavior.",
        "booking_title": "Booking Risk Analysis",
        "booking_subtitle": "Enter guest and booking details to generate a cancellation risk assessment.",
        "guest_info": "GUEST INFORMATION",
        "booking_info": "BOOKING DETAILS",
        "guest_name": "Guest Name",
        "booking_id": "Booking ID",
        "email": "Email Address",
        "phone": "Phone Number",
        "booking_status": "Booking Status",
        "hotel": "Hotel Type",
        "lead": "Days Before Arrival",
        "adults": "Number of Adults",
        "children": "Number of Children",
        "previous": "Previous Cancellations",
        "rate": "Average Daily Rate",
        "segment": "Market Segment",
        "deposit": "Deposit Type",
        "requests": "Special Requests",
        "analyze": "ANALYZE BOOKING",
        "results": "Prediction Results",
        "cancel": "Cancellation Probability",
        "no_cancel": "No Cancellation Probability",
        "risk": "Risk Classification",
        "high": "High Risk",
        "medium": "Medium Risk",
        "low": "Low Risk",
        "high_message": "This booking has a high estimated cancellation risk.",
        "medium_message": "This booking requires additional attention.",
        "low_message": "This booking has a relatively low estimated cancellation risk.",
        "estimate": "Predictions are estimates and are not guarantees of future outcomes.",
        "summary": "Booking & Guest Summary",
        "recommendations": "Business Recommendations",
        "why": "Model Explainability",
        "importance": "Feature Importance",
        "performance_title": "Model Performance",
        "performance_subtitle": "Final tuned Random Forest evaluation on the held-out test set.",
        "precision": "Precision",
        "recall": "Recall",
        "roc": "ROC AUC",
        "matrix": "Confusion Matrix",
        "classification": "Classification Report",
        "monitoring_title": "Model Monitoring",
        "monitoring_subtitle": "Track changes in booking data and model behavior.",
        "drift": "Data Drift Report",
        "monitoring_mode": "Monitoring Summary",
        "monitoring_chart": "Monitoring Dashboard",
        "about_title": "About The Project",
        "about_subtitle": "A machine learning solution for intelligent hotel booking risk management.",
        "description": "Project Overview",
        "description_text": "Hotel Risk Manager analyzes booking information and estimates cancellation probability to support better operational decisions.",
        "workflow": "Project Workflow",
        "models": "Machine Learning Models",
        "technologies": "Technology Stack",
        "developers": "Meet The Developers",
        "developers_desc": "The team behind Hotel Risk Manager.",
        "mahmoud_bio": "Mahmoud Amr is a third-year Computer Science student at the Egyptian Chinese University, interested in software development and machine learning.",
        "tarek_bio": "Tarek Ahmed is a third-year Computer Science student at the Egyptian Chinese University, interested in technology and practical software solutions.",
        "mazen_bio": "Mazen Arafat is a third-year Computer Science student at the Egyptian Chinese University.",
        "download_report": "Download Project PDF Report",
        "report_caption": "Download the complete technical project report.",
        "no_report": "PDF report not found. Check that the generated report is in the project folder.",
        "no_data": "No data available.",
        "no_recommendations": "No recommendations available.",
        "drift_note": "Current monitoring uses a validation sample for demonstration. It is not a live production data feed.",
        "global_note": "Global feature importance describes the model overall. It does not independently explain an individual prediction.",
        "run_explainability": "Run explainability.py to generate feature importance.",
        "run_monitoring": "Run monitoring.py to generate monitoring reports.",
        "run_classification": "Classification report file was not found.",
        "run_confusion": "Confusion matrix image was not found.",
        "model_error": "Could not load the trained model.",
        "prediction_error": "Prediction failed. Check the model and input features.",
        "recommendation_error": "Recommendation engine is currently unavailable.",
        "risk_distribution": "Risk Level Guide",
        "hotel_options": ["Resort Hotel", "City Hotel"],
        "segments": ["Direct", "Corporate", "Online TA", "Offline TA/TO", "Complementary", "Groups", "Aviation", "Undefined"],
        "deposits": ["No Deposit", "Non Refund", "Refundable"],
        "statuses": ["Confirmed", "Pending", "Cancelled"],
        "final_model": "Tuned Random Forest"
    },

    "العربية": {
        "brand": "مدير مخاطر الفنادق",
        "tagline": "تحليلات الفنادق الذكية",
        "menu": "القائمة الرئيسية",
        "dashboard": "لوحة التحكم",
        "predict": "توقع الإلغاء",
        "performance": "أداء النموذج",
        "monitoring": "مراقبة النموذج",
        "about": "عن المشروع",
        "system": "حالة النظام",
        "online": "النموذج يعمل",
        "overview": "نظرة عامة على المشروع",
        "records": "السجلات بعد التنظيف",
        "accuracy": "دقة النموذج",
        "f1": "مقياس F1",
        "active_model": "النموذج الحالي",
        "hero_title": "ذكاء إدارة مخاطر الفنادق",
        "hero_subtitle": "توقع إلغاء الحجوزات واتخاذ قرارات إدارية أكثر ذكاءً.",
        "objective": "هدف المشروع",
        "objective_text": "منصة ذكية تعتمد على تعلم الآلة لتقدير مخاطر إلغاء حجوزات الفنادق باستخدام بيانات الحجوزات التاريخية.",
        "quick_actions": "استكشف النظام",
        "predict_desc": "تحليل الحجز وتقدير احتمالية إلغائه.",
        "performance_desc": "استعراض نتائج التقييم النهائي وتفسير النموذج.",
        "monitoring_desc": "متابعة تغير توزيع البيانات وسلوك التوقعات.",
        "booking_title": "تحليل مخاطر الحجز",
        "booking_subtitle": "أدخل بيانات الضيف والحجز للحصول على تقييم احتمالية الإلغاء.",
        "guest_info": "بيانات الضيف",
        "booking_info": "بيانات الحجز",
        "guest_name": "اسم الضيف",
        "booking_id": "رقم الحجز",
        "email": "البريد الإلكتروني",
        "phone": "رقم الهاتف",
        "booking_status": "حالة الحجز",
        "hotel": "نوع الفندق",
        "lead": "عدد الأيام قبل الوصول",
        "adults": "عدد البالغين",
        "children": "عدد الأطفال",
        "previous": "الإلغاءات السابقة",
        "rate": "متوسط سعر الليلة",
        "segment": "مصدر الحجز",
        "deposit": "نوع العربون",
        "requests": "الطلبات الخاصة",
        "analyze": "تحليل الحجز",
        "results": "نتائج التوقع",
        "cancel": "احتمالية إلغاء الحجز",
        "no_cancel": "احتمالية عدم الإلغاء",
        "risk": "تصنيف المخاطر",
        "high": "مخاطر مرتفعة",
        "medium": "مخاطر متوسطة",
        "low": "مخاطر منخفضة",
        "high_message": "هذا الحجز لديه احتمالية إلغاء مرتفعة وفقاً لتقدير النموذج.",
        "medium_message": "هذا الحجز يحتاج إلى متابعة إضافية.",
        "low_message": "هذا الحجز لديه احتمالية إلغاء منخفضة نسبياً.",
        "estimate": "نتائج النموذج تقديرية وليست ضماناً لما سيحدث مستقبلاً.",
        "summary": "ملخص بيانات الضيف والحجز",
        "recommendations": "التوصيات الإدارية",
        "why": "تفسير النموذج",
        "importance": "أهمية الخصائص",
        "performance_title": "أداء النموذج",
        "performance_subtitle": "نتائج التقييم النهائي لنموذج Random Forest على بيانات الاختبار.",
        "precision": "الدقة الإيجابية",
        "recall": "معدل اكتشاف الإلغاءات",
        "roc": "مساحة منحنى ROC",
        "matrix": "مصفوفة الأخطاء",
        "classification": "تقرير التصنيف",
        "monitoring_title": "مراقبة النموذج",
        "monitoring_subtitle": "متابعة التغيرات في بيانات الحجوزات وسلوك النموذج.",
        "drift": "تقرير تغير البيانات",
        "monitoring_mode": "ملخص المراقبة",
        "monitoring_chart": "لوحة المراقبة",
        "about_title": "عن المشروع",
        "about_subtitle": "حل يعتمد على تعلم الآلة لإدارة مخاطر حجوزات الفنادق بذكاء.",
        "description": "نظرة عامة على المشروع",
        "description_text": "يقوم نظام مدير مخاطر الفنادق بتحليل معلومات الحجز وتقدير احتمالية الإلغاء للمساعدة في اتخاذ قرارات تشغيلية أفضل.",
        "workflow": "مراحل تنفيذ المشروع",
        "models": "نماذج تعلم الآلة",
        "technologies": "التقنيات المستخدمة",
        "developers": "فريق تطوير المشروع",
        "developers_desc": "الطلاب القائمون على تطوير مدير مخاطر الفنادق.",
        "mahmoud_bio": "محمود عمرو طالب في السنة الثالثة بكلية علوم الحاسب بالجامعة المصرية الصينية، مهتم بتطوير البرمجيات وتعلم الآلة.",
        "tarek_bio": "طارق أحمد طالب في السنة الثالثة بكلية علوم الحاسب بالجامعة المصرية الصينية، مهتم بالتكنولوجيا وبناء حلول برمجية عملية.",
        "mazen_bio": "مازن عرفات طالب في السنة الثالثة بكلية علوم الحاسب بالجامعة المصرية الصينية.",
        "download_report": "تحميل تقرير المشروع PDF",
        "report_caption": "تحميل التقرير الفني الكامل للمشروع.",
        "no_report": "ملف PDF غير موجود. تأكد من وجود التقرير داخل مجلد المشروع.",
        "no_data": "لا توجد بيانات متاحة.",
        "no_recommendations": "لا توجد توصيات متاحة.",
        "drift_note": "تستخدم نتائج المراقبة الحالية عينة Validation لأغراض العرض، وليست بيانات مباشرة من نظام إنتاج حقيقي.",
        "global_note": "أهمية الخصائص توضح تأثيرها على النموذج بشكل عام، ولا تفسر وحدها توقع حجز فردي.",
        "run_explainability": "شغّل explainability.py لإنشاء تقرير أهمية الخصائص.",
        "run_monitoring": "شغّل monitoring.py لإنشاء تقارير المراقبة.",
        "run_classification": "ملف تقرير التصنيف غير موجود.",
        "run_confusion": "صورة مصفوفة الأخطاء غير موجودة.",
        "model_error": "تعذر تحميل النموذج المدرب.",
        "prediction_error": "فشل التوقع. تحقق من النموذج وبيانات الإدخال.",
        "recommendation_error": "محرك التوصيات غير متاح حالياً.",
        "risk_distribution": "دليل مستويات المخاطر",
        "hotel_options": ["فندق منتجع", "فندق مدينة"],
        "segments": ["مباشر", "شركات", "حجز إلكتروني", "وكالات تقليدية", "مجاني", "مجموعات", "طيران", "غير محدد"],
        "deposits": ["بدون عربون", "غير قابل للاسترداد", "قابل للاسترداد"],
        "statuses": ["مؤكد", "قيد الانتظار", "ملغي"],
        "final_model": "Random Forest بعد ضبط الإعدادات"
    }
}

# =========================================================
# 3. PREMIUM BLACK & CHAMPAGNE GOLD DESIGN
# =========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;500;600;700;800&family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #090909;
    --surface: #151515;
    --surface2: #202020;
    --border: rgba(212,175,103,.25);
    --gold: #D4AF67;
    --gold-light: #F0D9A5;
    --text: #F5F2EA;
    --muted: #AAA49A;
}

.stApp {
    background:
        radial-gradient(ellipse at 85% 0%, rgba(212,175,103,.10), transparent 35%),
        radial-gradient(ellipse at 0% 80%, rgba(212,175,103,.045), transparent 38%),
        var(--bg);
    color: var(--text);
    font-family: 'Inter','Cairo',sans-serif;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg,#111111,#080808);
    border-right: 1px solid var(--border);
}

[data-testid="stSidebar"] * {
    color: #EDE8DE;
}

.sidebar-brand {
    padding: 20px 5px 25px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 22px;
}

.sidebar-logo {
    font-size: 20px;
    font-weight: 800;
    color: var(--gold);
    letter-spacing: 1px;
}

.sidebar-caption {
    color: #8E887D;
    font-size: 9px;
    letter-spacing: 2.5px;
    margin-top: 7px;
}

.hero {
    background:
        linear-gradient(90deg,rgba(5,5,5,.97),rgba(10,10,10,.68)),
        url("https://images.unsplash.com/photo-1566073771259-6a8506099945?auto=format&fit=crop&w=1800&q=85");
    background-size: cover;
    background-position: center;
    border: 1px solid rgba(212,175,103,.42);
    border-radius: 22px;
    padding: 45px 40px;
    min-height: 270px;
    margin-bottom: 28px;
    box-shadow: 0 18px 50px rgba(0,0,0,.45);
}

.hero-kicker {
    color: var(--gold);
    font-size: 10px;
    letter-spacing: 4px;
    font-weight: 800;
    margin-bottom: 15px;
}

.hero-title {
    font-size: clamp(28px,4vw,43px);
    font-weight: 800;
    color: white;
    line-height: 1.3;
    margin-bottom: 12px;
}

.hero-subtitle {
    color: #D0CBC1;
    font-size: 14px;
    line-height: 1.9;
    max-width: 650px;
}

.page-heading {
    font-size: 30px;
    font-weight: 800;
    color: #F5F0E6;
    margin-bottom: 5px;
}

.page-description {
    color: var(--muted);
    font-size: 13px;
    margin-bottom: 25px;
}

.section-heading {
    color: #F2E8D5;
    font-size: 18px;
    font-weight: 800;
    margin: 22px 0 15px;
}

.metric-card {
    background: linear-gradient(145deg,rgba(35,35,35,.96),rgba(17,17,17,.96));
    border: 1px solid var(--border);
    border-radius: 17px;
    padding: 21px;
    min-height: 135px;
    box-shadow: 0 10px 28px rgba(0,0,0,.35);
    transition: .25s ease;
}

.metric-card:hover {
    border-color: rgba(240,217,165,.8);
    transform: translateY(-4px);
    box-shadow: 0 15px 35px rgba(212,175,103,.09);
}

.metric-label {
    color: #B8B1A5;
    font-size: 11px;
    font-weight: 600;
    margin-bottom: 14px;
}

.metric-value {
    color: var(--gold-light);
    font-size: 27px;
    font-weight: 800;
}

.metric-note {
    color: #B99A61;
    font-size: 10px;
    margin-top: 9px;
}

.panel {
    background: linear-gradient(145deg,rgba(31,31,31,.94),rgba(16,16,16,.96));
    border: 1px solid var(--border);
    border-radius: 17px;
    padding: 22px;
    margin: 10px 0;
    box-shadow: 0 10px 28px rgba(0,0,0,.22);
    backdrop-filter: blur(10px);
}

.panel-title {
    color: var(--gold-light);
    font-size: 16px;
    font-weight: 800;
    margin-bottom: 10px;
}

.panel-text {
    color: #C4BFB5;
    line-height: 1.9;
    font-size: 13px;
}

.gold-text {
    color: var(--gold-light);
}

.status-pill {
    display: inline-block;
    color: #75DDB5;
    background: rgba(76,196,154,.08);
    border: 1px solid rgba(76,196,154,.24);
    padding: 7px 12px;
    border-radius: 30px;
    font-size: 10px;
    font-weight: 800;
}

.dev-card {
    background: linear-gradient(145deg,#242424,#111111);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 18px;
    min-height: 155px;
    margin-top: 10px;
    transition: .2s ease;
}

.dev-card:hover {
    border-color: var(--gold);
    transform: translateY(-3px);
}

.dev-card h3 {
    color: var(--gold-light);
    font-size: 17px;
    margin-bottom: 9px;
}

.dev-card p {
    color: #C4BFB5;
    line-height: 1.8;
    font-size: 12px;
}

div.stButton > button,
div.stFormSubmitButton > button {
    background: linear-gradient(110deg,#A98242,#E4C783);
    color: #111111;
    border: 1px solid #D4AF67;
    border-radius: 10px;
    min-height: 44px;
    font-weight: 800;
    transition: .2s ease;
}

div.stButton > button:hover,
div.stFormSubmitButton > button:hover {
    background: #F0D9A5;
    border-color: #F0D9A5;
    color: #090909;
    transform: translateY(-2px);
    box-shadow: 0 5px 20px rgba(212,175,103,.18);
}

div[data-baseweb="select"] > div {
    background: #202020;
    border-color: #494033;
    border-radius: 9px;
}

.stNumberInput input,
.stTextInput input {
    background: #202020;
    color: white;
    border-color: #494033;
    border-radius: 9px;
}

.stTextArea textarea {
    background: #202020;
    color: white;
}

[data-testid="stMetric"] {
    background: #191919;
    border: 1px solid var(--border);
    border-radius: 13px;
    padding: 15px;
}

[data-testid="stMetricValue"] {
    color: var(--gold-light);
}

.stProgress > div > div > div > div {
    background: var(--gold);
}

.stTabs [data-baseweb="tab-list"] {
    gap: 12px;
    background: transparent;
}

.stTabs [data-baseweb="tab"] {
    color: #AAA49A;
}

.stTabs [aria-selected="true"] {
    color: var(--gold-light) !important;
}

[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: 12px;
}

[data-testid="stDataFrame"] * {
    color: #EDE8DE;
}

hr {
    border-color: var(--border);
}

footer,
#MainMenu {
    visibility: hidden;
}

.stAlert {
    border-radius: 12px;
}

@media(max-width:768px) {
    .hero {
        padding: 28px 21px;
        min-height: 220px;
    }

    .hero-title {
        font-size: 27px;
    }

    .page-heading {
        font-size: 24px;
    }
}
</style>
""", unsafe_allow_html=True)

# =========================================================
# 4. MODEL LOADER
# =========================================================

def find_random_forest(obj):

    if hasattr(obj, "predict") and hasattr(obj, "predict_proba"):
        return obj

    if isinstance(obj, dict):

        preferred = [
            "Random Forest",
            "random_forest",
            "random forest",
            "best_model",
            "model",
            "models"
        ]

        for key in preferred:
            if key in obj:
                found = find_random_forest(obj[key])
                if found is not None:
                    return found

        for key, value in obj.items():
            key_lower = str(key).lower()

            if "random" in key_lower and "forest" in key_lower:
                found = find_random_forest(value)

                if found is not None:
                    return found

        for value in obj.values():
            found = find_random_forest(value)

            if found is not None:
                return found

    if isinstance(obj, (list, tuple)):

        for value in obj:
            found = find_random_forest(value)

            if found is not None:
                return found

    return None


@st.cache_resource
def load_model():

    bundle = joblib.load(MODEL_PATH)
    selected_model = find_random_forest(bundle)

    if selected_model is None:
        raise ValueError(
            "Random Forest model was not found inside tuned_random_forest.pkl.gz."
        )

    return selected_model


if not MODEL_PATH.exists():
    st.error("Model file tuned_random_forest.pkl.gz was not found.")
    st.stop()

try:
    model = load_model()

except Exception as error:
    st.error("Could not load the trained model.")
    st.exception(error)
    st.stop()

# =========================================================
# 5. DATA LOADERS
# =========================================================

@st.cache_data(show_spinner=False)
def load_csv(path_string):

    path = Path(path_string)

    if not path.exists():
        return None

    return pd.read_csv(path)


def load_text_file(path):

    if path.exists():
        return path.read_text(
            encoding="utf-8",
            errors="replace"
        )

    return None


def get_metric_value(data, possible_names):

    if data is None or data.empty:
        return None

    normalized = {
        str(column).strip().lower().replace(" ", "_"): column
        for column in data.columns
    }

    for name in possible_names:

        key = name.strip().lower().replace(" ", "_")

        if key in normalized:

            value = data.iloc[0][normalized[key]]

            try:
                return float(value)

            except (TypeError, ValueError):
                continue

    if len(data.columns) >= 2:

        first_col, second_col = data.columns[:2]

        for _, row in data.iterrows():

            row_name = (
                str(row[first_col])
                .strip()
                .lower()
                .replace(" ", "_")
            )

            for name in possible_names:

                if row_name == name.strip().lower().replace(" ", "_"):

                    try:
                        return float(row[second_col])

                    except (TypeError, ValueError):
                        pass

    return None


def format_percentage(value, fallback):

    if value is None:
        return fallback

    if abs(value) <= 1:
        value *= 100

    return f"{value:.2f}%"


metrics_df = load_csv(str(METRICS_PATH))
importance_df = load_csv(str(IMPORTANCE_PATH))
monitoring_df = load_csv(str(MONITORING_PATH))


@st.cache_data(show_spinner="Preparing model performance charts...")
def build_test_artifacts():
    data_path = BASE / "hotel_cleaned.csv"
    if not data_path.exists():
        return None, None
    data = pd.read_csv(data_path)
    feature_names = [
        "hotel", "lead_time", "adults", "children",
        "previous_cancellations", "market_segment",
        "deposit_type", "adr", "total_of_special_requests"
    ]
    if "is_canceled" not in data.columns or any(x not in data.columns for x in feature_names):
        return None, None
    X, y = data[feature_names], data["is_canceled"]
    _, X_temp, _, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )
    _, X_test, _, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )
    predictions = model.predict(X_test)
    matrix = confusion_matrix(y_test, predictions)
    report = classification_report(
        y_test, predictions,
        target_names=["Not Canceled", "Canceled"],
        zero_division=0
    )
    return matrix.tolist(), report


def build_feature_importance():
    if importance_df is not None and not importance_df.empty:
        return importance_df.copy()
    try:
        preprocessor = model.named_steps.get("preprocessing")
        classifier = model.named_steps.get("model")
        if preprocessor is None or classifier is None or not hasattr(classifier, "feature_importances_"):
            return None
        names = preprocessor.get_feature_names_out()
        values = classifier.feature_importances_
        result = pd.DataFrame({"Feature": names, "Importance": values})
        return result.sort_values("Importance", ascending=False)
    except Exception:
        return None

accuracy_value = get_metric_value(
    metrics_df,
    ["accuracy", "test_accuracy"]
)

precision_value = get_metric_value(
    metrics_df,
    ["precision", "test_precision"]
)

recall_value = get_metric_value(
    metrics_df,
    ["recall", "test_recall"]
)

f1_value = get_metric_value(
    metrics_df,
    ["f1", "f1_score", "test_f1"]
)

auc_value = get_metric_value(
    metrics_df,
    ["roc_auc", "auc", "test_roc_auc"]
)

accuracy_display = format_percentage(accuracy_value, "74.46%")
precision_display = format_percentage(precision_value, "52.70%")
recall_display = format_percentage(recall_value, "69.27%")
f1_display = format_percentage(f1_value, "59.86%")
auc_display = format_percentage(auc_value, "80.56%")

# =========================================================
# 6. GENERAL UI HELPERS
# =========================================================

def page_header(title, subtitle):

    st.markdown(
        f'<div class="page-heading">{escape(str(title))}</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        f'<div class="page-description">{escape(str(subtitle))}</div>',
        unsafe_allow_html=True
    )


def section_title(title):

    st.markdown(
        f'<div class="section-heading">{escape(str(title))}</div>',
        unsafe_allow_html=True
    )


def metric_card(label, value, note=""):

    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{escape(str(label))}</div>
        <div class="metric-value">{escape(str(value))}</div>
        <div class="metric-note">{escape(str(note))}</div>
    </div>
    """, unsafe_allow_html=True)


def info_panel(title, description):

    st.markdown(f"""
    <div class="panel">
        <div class="panel-title">{title}</div>
        <div class="panel-text">{description}</div>
    </div>
    """, unsafe_allow_html=True)


def get_risk_level(probability):

    if probability < 0.35:
        return "Low"

    if probability < 0.65:
        return "Medium"

    return "High"


def get_class_probability(probabilities, classes, wanted_class):

    for index, class_value in enumerate(classes):

        try:
            if int(class_value) == wanted_class:
                return float(probabilities[index])

        except (TypeError, ValueError):
            continue

    return 0.0


def show_pdf_download(label, caption=None):

    report_file = next(
        (path for path in REPORT_PATHS if path.exists()),
        None
    )

    if report_file is None:
        st.info(
            "PDF report not found. Make sure the generated report "
            "is in the same folder as main.py."
        )
        return

    if caption:
        st.caption(caption)

    with open(report_file, "rb") as pdf_file:

        st.download_button(
            label=label,
            data=pdf_file.read(),
            file_name="Hotel_Risk_Manager_Report.pdf",
            mime="application/pdf",
            use_container_width=True
        )


def display_recommendations(
    result,
    t,
    is_ar,
    risk_level,
    cancel_probability
):

    if isinstance(result, dict):

        result_risk = result.get(
            "risk_label",
            result.get("risk_level", risk_level)
        )

        result_probability = result.get(
            "cancellation_probability",
            cancel_probability * 100
        )

        result_model = result.get("model", "Random Forest")

        recommendations = result.get("recommendations", [])
        disclaimer = result.get("disclaimer", "")

        try:
            result_probability = float(result_probability)

        except (TypeError, ValueError):
            result_probability = cancel_probability * 100

        summary_title = (
            "ملخص التوصيات"
            if is_ar
            else "Recommendation Summary"
        )

        risk_label = (
            "مستوى الخطورة:"
            if is_ar
            else "Risk Level:"
        )

        probability_label = (
            "احتمالية الإلغاء:"
            if is_ar
            else "Cancellation Probability:"
        )

        model_label = (
            "النموذج:"
            if is_ar
            else "Model:"
        )

        st.markdown(f"""
        <div class="panel">
            <div class="panel-title">{summary_title}</div>
            <div class="panel-text">
                <b>{risk_label}</b> {escape(str(result_risk))}<br>
                <b>{probability_label}</b> {result_probability:.2f}%<br>
                <b>{model_label}</b> {escape(str(result_model))}
            </div>
        </div>
        """, unsafe_allow_html=True)

        if recommendations:

            for index, recommendation in enumerate(
                recommendations,
                start=1
            ):

                st.markdown(f"""
                <div class="panel" style="padding:14px 18px;margin:8px 0;">
                    <span class="gold-text"><b>{index:02d}</b></span>
                    &nbsp;&nbsp;{escape(str(recommendation))}
                </div>
                """, unsafe_allow_html=True)

        else:
            st.info(t["no_recommendations"])

        if disclaimer:
            st.caption("ℹ️ " + str(disclaimer))

    elif isinstance(result, (list, tuple)):

        if result:

            for index, recommendation in enumerate(
                result,
                start=1
            ):
                st.markdown(
                    f"**{index}.** {escape(str(recommendation))}"
                )

        else:
            st.info(t["no_recommendations"])

    elif isinstance(result, str):
        st.info(result)

    else:
        st.warning(t["recommendation_error"])


# =========================================================
# 7. SIDEBAR AND LANGUAGE
# =========================================================

with st.sidebar:

    st.markdown("""
    <div class="sidebar-brand">
        <div class="sidebar-logo">🏨 HOTEL RISK</div>
        <div class="sidebar-caption">INTELLIGENT HOTEL ANALYTICS</div>
    </div>
    """, unsafe_allow_html=True)

    language = st.radio(
        "Language / اللغة",
        ["English", "العربية"],
        horizontal=True,
        key="app_language"
    )

    t = T[language]
    is_ar = language == "العربية"

    st.divider()
    st.caption(t["menu"])

    pages = [
        t["dashboard"],
        t["predict"],
        t["performance"],
        t["monitoring"],
        t["about"]
    ]

    page_icons = {
        t["dashboard"]: "▦",
        t["predict"]: "◈",
        t["performance"]: "▤",
        t["monitoring"]: "◉",
        t["about"]: "ⓘ"
    }

    page = st.radio(
        "Navigation",
        pages,
        format_func=lambda item: f"{page_icons[item]}   {item}",
        label_visibility="collapsed"
    )

    st.divider()
    st.caption(t["system"])

    st.markdown(
        f'<span class="status-pill">● {t["online"]}</span>',
        unsafe_allow_html=True
    )

    st.markdown("")
    st.caption("Random Forest • Machine Learning")


# =========================================================
# 8. RTL SUPPORT
# =========================================================

if is_ar:

    st.markdown("""
    <style>
    html, body, [class*="css"] {
        font-family: 'Cairo', sans-serif !important;
    }

    .page-heading,
    .page-description,
    .section-heading,
    .panel,
    .metric-card {
        direction: rtl;
        text-align: right;
    }

    [data-testid="stSidebar"] {
        direction: rtl;
        text-align: right;
    }

    [data-testid="stMarkdownContainer"] {
        direction: rtl;
    }
    </style>
    """, unsafe_allow_html=True)


# =========================================================
# 9. DASHBOARD
# =========================================================

if page == t["dashboard"]:

    st.markdown(f"""
    <div class="hero">
        <div class="hero-kicker">PREMIUM HOTEL INTELLIGENCE</div>
        <div class="hero-title">{t["hero_title"]}</div>
        <div class="hero-subtitle">{t["hero_subtitle"]}</div>
    </div>
    """, unsafe_allow_html=True)

    section_title(t["overview"])

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card(
            t["records"],
            "87,010",
            "Cleaned dataset"
        )

    with c2:
        metric_card(
            t["accuracy"],
            accuracy_display,
            "Final test evaluation"
        )

    with c3:
        metric_card(
            t["f1"],
            f1_display,
            "Final test score"
        )

    with c4:
        metric_card(
            t["active_model"],
            "Random Forest",
            "Tuned model"
        )

    left, right = st.columns([1.2, 1])

    with left:

        info_panel(
            "✦ " + t["objective"],
            t["objective_text"]
        )

        info_panel(
            "Machine Learning",
            "Data preprocessing • Model training • Evaluation • Prediction"
        )

    with right:

        st.image(
            "https://images.unsplash.com/photo-1571896349842-33c89424de2d?auto=format&fit=crop&w=1000&q=85",
            use_container_width=True
        )

    section_title(t["quick_actions"])

    action_cols = st.columns(3)

    action_data = [
        ("01", t["predict"], t["predict_desc"], "🔎"),
        ("02", t["performance"], t["performance_desc"], "📊"),
        ("03", t["monitoring"], t["monitoring_desc"], "📈")
    ]

    for col, (number, title, description, icon) in zip(
        action_cols,
        action_data
    ):

        with col:
            info_panel(
                f"{icon} {number} — {title}",
                description
            )

    st.markdown("---")

    show_pdf_download(
        t["download_report"],
        t["report_caption"]
    )


# =========================================================
# 10. BOOKING PREDICTION + GUEST INFORMATION
# =========================================================

elif page == t["predict"]:

    page_header(
        t["booking_title"],
        t["booking_subtitle"]
    )

    with st.form("booking_form"):

        section_title("👤 " + t["guest_info"])

        guest_col1, guest_col2 = st.columns(2)

        with guest_col1:

            guest_name = st.text_input(
                t["guest_name"],
                placeholder="Enter guest full name"
            )

            guest_email = st.text_input(
                t["email"],
                placeholder="guest@example.com"
            )

        with guest_col2:

            if "booking_id_value" not in st.session_state:
                st.session_state.booking_id_value = (
                    "HRM-" + uuid.uuid4().hex[:8].upper()
                )

            booking_id = st.text_input(
                t["booking_id"],
                value=st.session_state.booking_id_value
            )

            guest_phone = st.text_input(
                t["phone"],
                placeholder="+20 1XXXXXXXXX"
            )

        section_title("🏨 " + t["booking_info"])

        status_display = st.selectbox(
            t["booking_status"],
            t["statuses"]
        )

        col1, col2, col3 = st.columns(3)

        with col1:

            hotel_display = st.selectbox(
                t["hotel"],
                t["hotel_options"]
            )

            lead_time = st.number_input(
                t["lead"],
                min_value=0,
                max_value=1000,
                value=30
            )

            adults = st.number_input(
                t["adults"],
                min_value=0,
                max_value=20,
                value=2
            )

        with col2:

            children = st.number_input(
                t["children"],
                min_value=0,
                max_value=20,
                value=0
            )

            previous = st.number_input(
                t["previous"],
                min_value=0,
                max_value=50,
                value=0
            )

            adr = st.number_input(
                t["rate"],
                min_value=0.0,
                max_value=10000.0,
                value=100.0,
                step=10.0
            )

        with col3:

            segment_display = st.selectbox(
                t["segment"],
                t["segments"]
            )

            deposit_display = st.selectbox(
                t["deposit"],
                t["deposits"]
            )

            requests = st.number_input(
                t["requests"],
                min_value=0,
                max_value=20,
                value=0
            )

        submitted = st.form_submit_button(
            "✦ " + t["analyze"],
            use_container_width=True
        )

    if submitted:

        hotel_map = {
            "فندق منتجع": "Resort Hotel",
            "فندق مدينة": "City Hotel"
        }

        segment_map = dict(zip(
            T["العربية"]["segments"],
            T["English"]["segments"]
        ))

        deposit_map = dict(zip(
            T["العربية"]["deposits"],
            T["English"]["deposits"]
        ))

        status_map = dict(zip(
            T["العربية"]["statuses"],
            T["English"]["statuses"]
        ))

        hotel_value = hotel_map.get(
            hotel_display,
            hotel_display
        )

        segment_value = segment_map.get(
            segment_display,
            segment_display
        )

        deposit_value = deposit_map.get(
            deposit_display,
            deposit_display
        )

        status_value = status_map.get(
            status_display,
            status_display
        )

        input_data = pd.DataFrame(
            [{
                "hotel": hotel_value,
                "lead_time": lead_time,
                "adults": adults,
                "children": children,
                "previous_cancellations": previous,
                "market_segment": segment_value,
                "deposit_type": deposit_value,
                "adr": adr,
                "total_of_special_requests": requests
            }],
            columns=FEATURES
        )

        guest_data = {
            t["guest_name"]: guest_name or (
                "غير محدد" if is_ar else "Not provided"
            ),
            t["booking_id"]: booking_id,
            t["email"]: guest_email or (
                "غير محدد" if is_ar else "Not provided"
            ),
            t["phone"]: guest_phone or (
                "غير محدد" if is_ar else "Not provided"
            ),
            t["booking_status"]: status_display
        }

        try:

            probabilities = model.predict_proba(input_data)[0]
            classes = list(model.classes_)

            cancel_probability = get_class_probability(
                probabilities,
                classes,
                1
            )

            no_cancel_probability = get_class_probability(
                probabilities,
                classes,
                0
            )

            risk_level = get_risk_level(cancel_probability)

            st.markdown("---")
            section_title(t["results"])

            p1, p2 = st.columns(2)

            with p1:

                metric_card(
                    t["cancel"],
                    f"{cancel_probability * 100:.2f}%",
                    "Estimated cancellation probability"
                )

            with p2:

                metric_card(
                    t["no_cancel"],
                    f"{no_cancel_probability * 100:.2f}%",
                    "Estimated booking stability"
                )

            section_title(t["risk"])

            st.progress(float(cancel_probability))

            if risk_level == "High":

                st.error(
                    "🔴 " + t["high"] + " — " + t["high_message"]
                )

            elif risk_level == "Medium":

                st.warning(
                    "🟡 " + t["medium"] + " — " + t["medium_message"]
                )

            else:

                st.success(
                    "🟢 " + t["low"] + " — " + t["low_message"]
                )

            st.caption(t["estimate"])

            # RECOMMENDATION ENGINE

            st.markdown("---")

            section_title(
                "💡 " + t["recommendations"]
            )

            try:

                from recommendation_engine import generate_recommendations

                booking_dict = input_data.iloc[0].to_dict()

                result = generate_recommendations(
                    booking_dict,
                    cancel_probability,
                    language="ar" if is_ar else "en"
                )

                display_recommendations(
                    result,
                    t,
                    is_ar,
                    risk_level,
                    cancel_probability
                )

            except Exception as recommendation_error:

                st.warning(t["recommendation_error"])
                st.caption(str(recommendation_error))

            # GUEST AND BOOKING SUMMARY

            st.markdown("---")

            section_title("👤 " + t["summary"])

            guest_col, booking_col = st.columns(2)

            with guest_col:

                st.markdown(
                    f'<div class="panel"><div class="panel-title">'
                    f'{"Guest Profile" if not is_ar else "ملف الضيف"}'
                    f'</div></div>',
                    unsafe_allow_html=True
                )

                guest_df = pd.DataFrame(
                    list(guest_data.items()),
                    columns=[
                        "Field" if not is_ar else "البيان",
                        "Value" if not is_ar else "القيمة"
                    ]
                )

                st.dataframe(
                    guest_df,
                    use_container_width=True,
                    hide_index=True
                )

            with booking_col:

                st.markdown(
                    f'<div class="panel"><div class="panel-title">'
                    f'{"Prediction Input" if not is_ar else "بيانات التوقع"}'
                    f'</div></div>',
                    unsafe_allow_html=True
                )

                st.dataframe(
                    input_data,
                    use_container_width=True,
                    hide_index=True
                )

            st.caption(
                "Guest details are displayed for this analysis only. "
                "They are not used as model features or saved to a database."
                if not is_ar else
                "بيانات الضيف معروضة لعملية التحليل الحالية فقط، "
                "ولا تدخل في خصائص النموذج ولا تُحفظ في قاعدة بيانات."
            )

            # GLOBAL FEATURE IMPORTANCE

            st.markdown("---")

            section_title("🔍 " + t["why"])

            current_importance = build_feature_importance()
            if current_importance is not None and not current_importance.empty:
                st.caption(t["global_note"])
                st.dataframe(
                    current_importance.head(10),
                    use_container_width=True,
                    hide_index=True
                )
            else:
                st.info(t["run_explainability"])

        except Exception as error:

            st.error(t["prediction_error"])
            st.exception(error)

# =========================================================
# 11. PERFORMANCE PAGE
# =========================================================

elif page == t["performance"]:

    page_header(
        t["performance_title"],
        t["performance_subtitle"]
    )

    c1, c2, c3, c4, c5 = st.columns(5)

    with c1:
        metric_card(t["accuracy"], accuracy_display)

    with c2:
        metric_card(t["precision"], precision_display)

    with c3:
        metric_card(t["recall"], recall_display)

    with c4:
        metric_card(t["f1"], f1_display)

    with c5:
        metric_card(t["roc"], auc_display)

    st.caption(
        "Final metrics are loaded from the saved test evaluation. "
        "The test set is not re-evaluated on every page visit."
    )

    st.markdown("---")

    section_title("📊 " + t["matrix"])

    if CONFUSION_PATH.exists():
        st.image(str(CONFUSION_PATH), use_container_width=True)
    else:
        with st.spinner("Generating test confusion matrix..."):
            test_matrix, test_report = build_test_artifacts()
        if test_matrix is not None:
            fig, ax = plt.subplots(figsize=(7, 5))
            ConfusionMatrixDisplay(
                confusion_matrix=test_matrix,
                display_labels=["Not Canceled", "Canceled"]
            ).plot(ax=ax, cmap="Blues", colorbar=False)
            ax.set_title("Tuned Random Forest - Test Confusion Matrix")
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
        else:
            st.info(t["run_confusion"])

    st.markdown("---")

    section_title("✦ " + t["importance"])

    current_importance = build_feature_importance()

    if current_importance is not None and not current_importance.empty:

        st.dataframe(
            current_importance,
            use_container_width=True,
            hide_index=True
        )

        feature_column = next(
            (
                column for column in current_importance.columns
                if str(column).strip().lower()
                in ["feature", "features"]
            ),
            None
        )

        value_column = next(
            (
                column for column in importance_df.columns
                if str(column).strip().lower()
                in [
                    "importance",
                    "mean importance",
                    "mean_importance",
                    "importance_mean"
                ]
            ),
            None
        )

        if feature_column and value_column:

            chart_data = current_importance[
                [feature_column, value_column]
            ].copy()

            chart_data[value_column] = pd.to_numeric(
                chart_data[value_column],
                errors="coerce"
            )

            chart_data = chart_data.dropna()

            if not chart_data.empty:

                chart_data = chart_data.sort_values(
                    value_column,
                    ascending=True
                )

                fig, ax = plt.subplots(figsize=(10, 5))

                fig.patch.set_facecolor("#151515")
                ax.set_facecolor("#151515")

                ax.barh(
                    chart_data[feature_column],
                    chart_data[value_column],
                    color="#D4AF67",
                    edgecolor="#F0D9A5",
                    linewidth=0.7
                )

                ax.set_xlabel(
                    "Permutation Importance",
                    color="#D4AF67"
                )

                ax.set_title(
                    "Feature Importance",
                    color="#F0D9A5",
                    fontsize=14,
                    fontweight="bold"
                )

                ax.tick_params(colors="#D7D0C4")

                for spine in ax.spines.values():
                    spine.set_color("#494033")

                fig.tight_layout()

                st.pyplot(
                    fig,
                    use_container_width=True
                )

                plt.close(fig)

    else:
        st.info(t["run_explainability"])

    st.markdown("---")

    with st.expander(t["classification"]):

        classification_text = load_text_file(CLASSIFICATION_PATH)
        if not classification_text:
            _, classification_text = build_test_artifacts()
        if classification_text:
            st.code(classification_text, language="text")
        else:
            st.info(t["run_classification"])


# =========================================================
# 12. MODEL MONITORING
# =========================================================

elif page == t["monitoring"]:

    page_header(
        t["monitoring_title"],
        t["monitoring_subtitle"]
    )

    if monitoring_df is None or monitoring_df.empty:
        try:
            import monitoring as monitoring_module
            monitoring_module.main()
            monitoring_df = load_csv(str(MONITORING_PATH))
        except Exception as monitoring_error:
            st.warning(t["run_monitoring"])
            st.caption(str(monitoring_error))

    if monitoring_df is not None and not monitoring_df.empty:

        summary_text = load_text_file(
            MONITORING_SUMMARY
        )

        if summary_text:

            section_title(t["monitoring_mode"])

            st.code(
                summary_text,
                language="text"
            )

        st.markdown("---")

        section_title(t["drift"])

        st.dataframe(
            monitoring_df,
            use_container_width=True,
            hide_index=True
        )

        if "Drift Status" in monitoring_df.columns:

            section_title("Drift Status Distribution")

            status_counts = (
                monitoring_df["Drift Status"]
                .astype(str)
                .value_counts()
            )

            st.bar_chart(status_counts)

        if MONITORING_IMAGE.exists():

            st.markdown("---")

            section_title(t["monitoring_chart"])

            st.image(
                str(MONITORING_IMAGE),
                use_container_width=True
            )

        st.caption(t["drift_note"])


# =========================================================
# 13. ABOUT PROJECT
# =========================================================

elif page == t["about"]:

    page_header(
        t["about_title"],
        t["about_subtitle"]
    )

    st.image(
        "https://images.unsplash.com/photo-1566073771259-6a8506099945?auto=format&fit=crop&w=1600&q=85",
        use_container_width=True
    )

    info_panel(
        "🏨 " + t["description"],
        t["description_text"]
    )

    section_title("🧠 " + t["models"])

    model_cols = st.columns(4)

    model_names = [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "Tuned Random Forest"
    ]

    for col, model_name in zip(
        model_cols,
        model_names
    ):

        with col:
            info_panel(
                "ML MODEL",
                model_name
            )

    section_title("⚙️ " + t["workflow"])

    workflow = [
        "Data Inspection",
        "Data Cleaning",
        "Data Preprocessing",
        "Baseline Model Training",
        "Hyperparameter Tuning",
        "Final Model Evaluation",
        "Model Explainability",
        "Recommendation Engine",
        "Model Monitoring",
        "Interactive Prediction"
    ]

    for index in range(0, len(workflow), 2):

        col1, col2 = st.columns(2)

        with col1:

            st.markdown(
                f"**{index + 1:02d}.** {workflow[index]}"
            )

        if index + 1 < len(workflow):

            with col2:

                st.markdown(
                    f"**{index + 2:02d}.** {workflow[index + 1]}"
                )

    section_title("💻 " + t["technologies"])

    technologies = [
        "Python",
        "Pandas",
        "NumPy",
        "Scikit-learn",
        "Matplotlib",
        "Joblib",
        "Streamlit",
        "Machine Learning"
    ]

    tech_cols = st.columns(4)

    for index, tech in enumerate(technologies):

        with tech_cols[index % 4]:

            st.markdown(f"""
            <div class="panel" style="text-align:center;padding:15px;">
                <span class="gold-text"><b>{tech}</b></span>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")

    section_title("👨‍💻 " + t["developers"])

    st.caption(t["developers_desc"])

    developers = [
        (
            "Mahmoud Amr",
            t["mahmoud_bio"],
            BASE / "mahmoud.jpeg"
        ),
        (
            "Tarek Ahmed",
            t["tarek_bio"],
            BASE / "tarek.jpeg"
        ),
        (
            "Mazen Arafat",
            t["mazen_bio"],
            BASE / "mazen.jpeg"
        )
    ]

    dev_cols = st.columns(3)

    for col, (name, bio, photo) in zip(
        dev_cols,
        developers
    ):

        with col:

            if photo.exists():

                st.image(
                    str(photo),
                    use_container_width=True
                )

            else:

                st.warning(
                    f"{photo.name} was not found in the repository root. Please upload this image."
                )

            st.markdown(f"""
            <div class="dev-card">
                <h3>{escape(name)}</h3>
                <p>{escape(bio)}</p>
            </div>
            """, unsafe_allow_html=True)

    team_photo = BASE / "team.jpeg"
    if team_photo.exists():
        st.markdown("---")
        section_title("🤝 " + ("Our Team" if not is_ar else "فريق المشروع"))
        st.image(str(team_photo), use_container_width=True)

    st.markdown("---")

    section_title("📄 Project Documentation")

    show_pdf_download(
        t["download_report"],
        t["report_caption"]
    )


# =========================================================
# 14. FOOTER
# =========================================================

st.markdown("---")

st.markdown(
    f"""
    <div style="
        text-align:center;
        padding:20px 8px;
        color:#999184;
        font-size:10px;
        letter-spacing:1px;
    ">
        {escape(t["brand"])}
        <br>
        <span style="color:#D4AF67;">
            Intelligent Analytics • Random Forest
        </span>
        <br>
        <span style="color:#716A5E;font-size:9px;">
            Hotel Risk Manager © 2026
        </span>
    </div>
    """,
    unsafe_allow_html=True
)
