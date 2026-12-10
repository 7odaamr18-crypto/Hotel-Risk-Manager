import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# ==========================================
# PAGE SETTINGS
# ==========================================

st.set_page_config(
    page_title="Hotel Risk Manager",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE = Path(__file__).parent
MODEL_PATH = BASE / "tuned_random_forest.pkl.gz"

# ==========================================
# TRANSLATIONS
# ==========================================

T = {
    "English": {
        "menu": "MAIN MENU",
        "dashboard": "Dashboard",
        "predict": "Predict Cancellation",
        "performance": "Model Performance",
        "about": "About Project",
        "language": "Language / اللغة",
        "status": "SYSTEM STATUS",
        "ready": "AI Model Ready",
        "title": "HOTEL RISK MANAGER",
        "subtitle": "Intelligent Hotel Booking Cancellation Prediction",
        "overview": "Business Overview",
        "records": "Cleaned Records",
        "accuracy": "Model Accuracy",
        "f1": "F1 Score",
        "model": "Final Model",
        "welcome": "Welcome to your intelligent hotel management platform.",
        "objective": "Project Objective",
        "objective_text": "Predict hotel booking cancellations using machine learning and historical booking data.",
        "explore": "Explore the System",
        "predict_title": "Booking Risk Analysis",
        "predict_desc": "Enter booking information to estimate its cancellation risk.",
        "booking": "BOOKING INFORMATION",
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
        "results": "PREDICTION RESULTS",
        "cancel": "Cancellation Probability",
        "no_cancel": "No Cancellation Probability",
        "risk": "Risk Assessment",
        "high": "The model predicts that this booking may be canceled.",
        "low": "The model predicts that this booking may not be canceled.",
        "estimate": "These probabilities are estimates, not guarantees.",
        "summary": "Booking Summary",
        "performance_title": "Model Performance",
        "performance_desc": "Final tuned Random Forest evaluation results.",
        "precision": "Precision",
        "recall": "Recall",
        "matrix": "Confusion Matrix",
        "importance": "Feature Importance",
        "report": "Classification Report",
        "about_title": "About The Project",
        "about_desc": "An intelligent machine learning solution for hotel booking risk.",
        "description": "Project Description",
        "description_text": "This system analyzes booking details and predicts the probability of cancellation.",
        "workflow": "Project Workflow",
        "technologies": "Technologies Used",
        "models": "Machine Learning Models",
        "footer": "HOTEL RISK MANAGER | MACHINE LEARNING PROJECT",
        "not_found": "File not found.",
        "select_hotel": ["Resort Hotel", "City Hotel"],
        "segments": ["Direct", "Corporate", "Online TA", "Offline TA/TO", "Complementary", "Groups", "Aviation", "Undefined"],
        "deposits": ["No Deposit", "Non Refund", "Refundable"],
        "roc": "ROC AUC",
        "dataset": "Dataset",
        "features": "Input Features",
        "engine": "Prediction Engine",
        "developers": "Meet The Developers",
        "developers_desc": "The students behind Hotel Risk Manager.",
        "mahmoud_bio": "Mahmoud Amr is a third-year Computer Science student at the Egyptian Chinese University, interested in software development and machine learning.",
        "tarek_bio": "Tarek Ahmed is a third-year Computer Science student at the Egyptian Chinese University, interested in technology and building practical software solutions.",
        "team_title": "Our Team",
        "team_desc": "A collaborative student project combining data analysis, machine learning, and software development."
    },

    "العربية": {
        "menu": "القائمة الرئيسية",
        "dashboard": "لوحة التحكم",
        "predict": "توقع إلغاء الحجز",
        "performance": "أداء النموذج",
        "about": "عن المشروع",
        "language": "اللغة / Language",
        "status": "حالة النظام",
        "ready": "نموذج الذكاء الاصطناعي جاهز",
        "title": "مدير مخاطر الفنادق",
        "subtitle": "نظام ذكي للتنبؤ بإلغاء حجوزات الفنادق",
        "overview": "نظرة عامة على المشروع",
        "records": "السجلات بعد التنظيف",
        "accuracy": "دقة النموذج",
        "f1": "مقياس F1",
        "model": "النموذج النهائي",
        "welcome": "مرحباً بك في منصة إدارة حجوزات الفنادق الذكية.",
        "objective": "هدف المشروع",
        "objective_text": "التنبؤ باحتمالية إلغاء حجوزات الفنادق باستخدام الذكاء الاصطناعي وبيانات الحجوزات السابقة.",
        "explore": "استكشف النظام",
        "predict_title": "تحليل مخاطر الحجز",
        "predict_desc": "أدخل بيانات الحجز لمعرفة احتمالية إلغائه.",
        "booking": "بيانات الحجز",
        "hotel": "نوع الفندق",
        "lead": "عدد الأيام قبل الوصول",
        "adults": "عدد البالغين",
        "children": "عدد الأطفال",
        "previous": "عدد الإلغاءات السابقة",
        "rate": "متوسط سعر الليلة",
        "segment": "مصدر الحجز",
        "deposit": "نوع العربون",
        "requests": "الطلبات الخاصة",
        "analyze": "تحليل الحجز",
        "results": "نتائج التوقع",
        "cancel": "احتمالية إلغاء الحجز",
        "no_cancel": "احتمالية عدم الإلغاء",
        "risk": "تقييم المخاطر",
        "high": "يتوقع النموذج أن هذا الحجز قد يتم إلغاؤه.",
        "low": "يتوقع النموذج أن هذا الحجز قد لا يتم إلغاؤه.",
        "estimate": "هذه النسب تقديرات من النموذج وليست ضماناً للنتيجة.",
        "summary": "ملخص بيانات الحجز",
        "performance_title": "أداء النموذج",
        "performance_desc": "نتائج تقييم نموذج الغابة العشوائية بعد ضبط إعداداته.",
        "precision": "الدقة الإيجابية",
        "recall": "معدل اكتشاف الإلغاءات",
        "matrix": "مصفوفة الأخطاء",
        "importance": "أهمية الخصائص",
        "report": "تقرير التصنيف",
        "about_title": "عن المشروع",
        "about_desc": "حل ذكي باستخدام تعلم الآلة لتحليل مخاطر حجوزات الفنادق.",
        "description": "وصف المشروع",
        "description_text": "يقوم النظام بتحليل بيانات الحجز والتنبؤ باحتمالية إلغائه.",
        "workflow": "مراحل تنفيذ المشروع",
        "technologies": "التقنيات المستخدمة",
        "models": "نماذج تعلم الآلة",
        "footer": "مدير مخاطر الفنادق | مشروع تعلم الآلة",
        "not_found": "الملف غير موجود.",
        "select_hotel": ["فندق منتجع", "فندق مدينة"],
        "segments": ["مباشر", "شركات", "حجز إلكتروني", "وكالات تقليدية", "مجاني", "مجموعات", "طيران", "غير محدد"],
        "deposits": ["بدون عربون", "غير قابل للاسترداد", "قابل للاسترداد"],
        "roc": "مساحة منحنى ROC",
        "dataset": "مجموعة البيانات",
        "features": "خصائص الإدخال",
        "engine": "محرك التوقع",
        "developers": "تعرف على المطورين",
        "developers_desc": "الطلاب القائمون على تطوير مشروع مدير مخاطر الفنادق.",
        "mahmoud_bio": "محمود عمرو طالب في السنة الثالثة بكلية علوم الحاسب بالجامعة المصرية الصينية، مهتم بتطوير البرمجيات وتعلم الآلة.",
        "tarek_bio": "طارق أحمد طالب في السنة الثالثة بكلية علوم الحاسب بالجامعة المصرية الصينية، مهتم بالتكنولوجيا وبناء حلول برمجية عملية.",
        "team_title": "فريق العمل",
        "team_desc": "مشروع طلابي تعاوني يجمع بين تحليل البيانات وتعلم الآلة وتطوير البرمجيات."
    }
}

# ==========================================
# DESIGN
# ==========================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;500;600;700;800&family=Inter:wght@400;500;600;700;800&display=swap');

.stApp {
    background: #08111f;
    color: #f1f5f9;
}

html, body, [class*="css"] {
    font-family: 'Inter', 'Cairo', sans-serif;
}

[data-testid="stSidebar"] {
    background: #101c30;
    border-right: 1px solid #263750;
}

[data-testid="stSidebar"] * {
    color: #e5eaf2;
}

.hero {
    background: linear-gradient(90deg, rgba(5,15,30,.96), rgba(5,15,30,.55)),
    url("https://images.unsplash.com/photo-1566073771259-6a8506099945?auto=format&fit=crop&w=1800&q=85");
    background-size: cover;
    background-position: center;
    border: 1px solid #30435c;
    border-radius: 22px;
    padding: 48px 38px;
    min-height: 260px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 38px;
    font-weight: 800;
    margin-bottom: 8px;
}

.hero p {
    color: #d5e0ed;
    font-size: 16px;
}

.eyebrow {
    color: #d6b66d;
    font-weight: 700;
    letter-spacing: 3px;
    font-size: 12px;
}

.page-title {
    font-size: 32px;
    font-weight: 800;
    color: #f8fafc;
    margin-bottom: 5px;
}

.page-subtitle {
    color: #9aabc0;
    margin-bottom: 25px;
}

.metric {
    background: linear-gradient(145deg, #182943, #111d31);
    border: 1px solid #2a405d;
    border-radius: 17px;
    padding: 20px;
    min-height: 135px;
}

.metric-label {
    color: #9aabc0;
    font-size: 13px;
    font-weight: 600;
}

.metric-value {
    color: #f8fafc;
    font-size: 29px;
    font-weight: 800;
    margin-top: 12px;
}

.metric-note {
    color: #40c9b3;
    font-size: 12px;
    margin-top: 5px;
}

.panel {
    background: #111f34;
    border: 1px solid #2b405b;
    border-radius: 17px;
    padding: 23px;
    margin: 12px 0;
}

.panel h3 {
    color: #f8fafc;
}

.panel p {
    color: #b8c5d6;
    line-height: 1.8;
}

.gold {
    color: #dfbd72;
}

div.stButton > button, div.stFormSubmitButton > button {
    background: linear-gradient(90deg, #b58b43, #dfbd72);
    color: #101827;
    border: 0;
    border-radius: 11px;
    font-weight: 800;
    min-height: 46px;
}

div.stButton > button:hover, div.stFormSubmitButton > button:hover {
    color: #101827;
    border: 0;
    background: #efd18b;
}

div[data-baseweb="select"] > div {
    background: #182943;
    border-color: #344b68;
}

.stNumberInput input {
    background: #182943;
    color: white;
}

[data-testid="stMetric"] {
    background: #14243a;
    border: 1px solid #2a405d;
    border-radius: 14px;
    padding: 15px;
}

[data-testid="stMetricValue"] {
    color: #f8fafc;
}

.stProgress > div > div > div > div {
    background: #d5ae61;
}

hr {
    border-color: #293d57;
}

footer {
    visibility: hidden;
}

.dev-card {
    background: linear-gradient(145deg, #182943, #111d31);
    border: 1px solid #2a405d;
    border-radius: 17px;
    padding: 18px;
    min-height: 180px;
    margin-top: 10px;
}

.dev-card h3 {
    color: #dfbd72;
    margin-bottom: 8px;
}

.dev-card p {
    color: #b8c5d6;
    line-height: 1.8;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

if not MODEL_PATH.exists():
    st.error("Model file tuned_random_forest.pkl.gz was not found.")
    st.stop()

model = load_model()

# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:
    st.markdown("## 🏨 HOTEL RISK")
    st.caption("INTELLIGENT HOTEL ANALYTICS")
    st.divider()

    language = st.radio(
        "Language / اللغة",
        ["English", "العربية"],
        horizontal=True
    )

    t = T[language]
    is_ar = language == "العربية"

    st.divider()
    st.markdown(f"### {t['menu']}")

    page = st.radio(
        " ",
        [
            t["dashboard"],
            t["predict"],
            t["performance"],
            t["about"]
        ],
        label_visibility="collapsed"
    )

    st.divider()
    st.markdown(f"### {t['status']}")
    st.success(t["ready"])
    st.caption("Random Forest • Machine Learning")

# RTL support for Arabic
if is_ar:
    st.markdown("""
    <style>
    html, body, [class*="css"], p, label, h1, h2, h3, h4 {
        direction: rtl;
        text-align: right;
        font-family: 'Cairo', sans-serif !important;
    }
    </style>
    """, unsafe_allow_html=True)

# ==========================================
# HELPERS
# ==========================================

def header(title, subtitle):
    st.markdown(f'<div class="page-title">{title}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="page-subtitle">{subtitle}</div>', unsafe_allow_html=True)


def metric(label, value, note=""):
    st.markdown(f"""
    <div class="metric">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-note">{note}</div>
    </div>
    """, unsafe_allow_html=True)

# ==========================================
# DASHBOARD
# ==========================================

if page == t["dashboard"]:

    st.markdown(f"""
    <div class="hero">
        <div class="eyebrow">PREMIUM HOTEL INTELLIGENCE</div>
        <h1>{t['title']}</h1>
        <p>{t['subtitle']}</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"### {t['overview']}")

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric(t["records"], "87,010", "Cleaned dataset")

    with c2:
        metric(t["accuracy"], "74.46%", "Test evaluation")

    with c3:
        metric(t["f1"], "59.86%", "Final test score")

    with c4:
        metric(t["model"], "Random Forest", "Tuned model")

    st.markdown("---")
    left, right = st.columns([1.15, 1])

    with left:
        st.markdown(f"""
        <div class="panel">
            <h3>✦ {t['objective']}</h3>
            <p>{t['objective_text']}</p>
            <p class="gold">Booking risk analysis</p>
        </div>
        """, unsafe_allow_html=True)

    with right:
        st.image(
            "https://images.unsplash.com/photo-1571896349842-33c89424de2d?auto=format&fit=crop&w=1000&q=85",
            use_container_width=True
        )

    st.markdown(f"### {t['explore']}")

    a, b, c = st.columns(3)

    with a:
        st.image(
            "https://images.unsplash.com/photo-1542314831-068cd1dbfeeb?auto=format&fit=crop&w=700&q=80"
        )
        st.markdown(f"**{t['predict']}**")

    with b:
        st.image(
            "https://images.unsplash.com/photo-1564501049412-61c2a3083791?auto=format&fit=crop&w=700&q=80"
        )
        st.markdown(f"**{t['performance']}**")

    with c:
        st.image(
            "https://images.unsplash.com/photo-1582719508461-905c673771fd?auto=format&fit=crop&w=700&q=80"
        )
        st.markdown(f"**{t['about']}**")

# ==========================================
# PREDICTION
# ==========================================

elif page == t["predict"]:

    header(t["predict_title"], t["predict_desc"])

    st.markdown(f"### {t['booking']}")

    with st.form("booking_form"):

        col1, col2, col3 = st.columns(3)

        with col1:
            hotel_display = st.selectbox(t["hotel"], t["select_hotel"])
            lead_time = st.number_input(t["lead"], 0, 1000, 30)
            adults = st.number_input(t["adults"], 0, 20, 2)

        with col2:
            children = st.number_input(t["children"], 0, 20, 0)
            previous = st.number_input(t["previous"], 0, 50, 0)
            adr = st.number_input(t["rate"], 0.0, 10000.0, 100.0, step=10.0)

        with col3:
            segment_display = st.selectbox(t["segment"], t["segments"])
            deposit_display = st.selectbox(t["deposit"], t["deposits"])
            requests = st.number_input(t["requests"], 0, 20, 0)

        submitted = st.form_submit_button(
            f"✦ {t['analyze']}",
            use_container_width=True
        )

    if submitted:

        hotel_map = {
            "فندق منتجع": "Resort Hotel",
            "فندق مدينة": "City Hotel"
        }

        segment_map = dict(zip(T["العربية"]["segments"], T["English"]["segments"]))
        deposit_map = dict(zip(T["العربية"]["deposits"], T["English"]["deposits"]))

        hotel_value = hotel_map.get(hotel_display, hotel_display)
        segment_value = segment_map.get(segment_display, segment_display)
        deposit_value = deposit_map.get(deposit_display, deposit_display)

        input_data = pd.DataFrame([{
            "hotel": hotel_value,
            "lead_time": lead_time,
            "adults": adults,
            "children": children,
            "previous_cancellations": previous,
            "market_segment": segment_value,
            "deposit_type": deposit_value,
            "adr": adr,
            "total_of_special_requests": requests
        }])

        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]
        classes = list(model.classes_)

        cancel_probability = probabilities[classes.index(1)]
        no_cancel_probability = probabilities[classes.index(0)]

        st.markdown("---")
        st.markdown(f"### {t['results']}")

        r1, r2 = st.columns(2)

        with r1:
            metric(
                t["cancel"],
                f"{cancel_probability * 100:.2f}%",
                "Cancellation risk"
            )

        with r2:
            metric(
                t["no_cancel"],
                f"{no_cancel_probability * 100:.2f}%",
                "Booking stability"
            )

        st.markdown(f"#### {t['risk']}")
        st.progress(float(cancel_probability))

        if prediction == 1:
            st.warning(t["high"])
        else:
            st.success(t["low"])

        st.caption(t["estimate"])

        with st.expander(t["summary"]):
            st.dataframe(input_data, use_container_width=True)

# ==========================================
# PERFORMANCE
# ==========================================

elif page == t["performance"]:

    header(t["performance_title"], t["performance_desc"])

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric(t["accuracy"], "74.46%")

    with c2:
        metric(t["precision"], "52.70%")

    with c3:
        metric(t["recall"], "69.27%")

    with c4:
        metric(t["f1"], "59.86%")

    st.markdown("---")

    matrix_path = BASE / "test_confusion_matrix.png"
    importance_path = BASE / "feature_importance.png"
    report_path = BASE / "test_classification_report.txt"

    st.markdown(f"### {t['matrix']}")
    if matrix_path.exists():
        st.image(str(matrix_path), use_container_width=True)
    else:
        st.info(t["not_found"])

    st.markdown(f"### {t['importance']}")
    if importance_path.exists():
        st.image(str(importance_path), use_container_width=True)
    else:
        st.info(t["not_found"])

    if report_path.exists():
        with st.expander(t["report"]):
            st.text(report_path.read_text(encoding="utf-8"))

# ==========================================
# ABOUT
# ==========================================

elif page == t["about"]:

    header(t["about_title"], t["about_desc"])

    st.image(
        "https://images.unsplash.com/photo-1566073771259-6a8506099945?auto=format&fit=crop&w=1600&q=85",
        use_container_width=True
    )

    st.markdown(f"""
    <div class="panel">
        <h3>🏨 {t['description']}</h3>
        <p>{t['description_text']}</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"### 🧠 {t['models']}")
    st.markdown("""
    - Logistic Regression
    - Decision Tree
    - Random Forest
    - Tuned Random Forest (Final Model)
    """)

    st.markdown(f"### ⚙️ {t['workflow']}")
    st.markdown("""
    1. Data inspection
    2. Data cleaning
    3. Data preprocessing
    4. Model training
    5. Hyperparameter tuning
    6. Model evaluation
    7. Interactive prediction
    """)

    st.markdown(f"### 💻 {t['technologies']}")
    st.markdown("""
    Python • Pandas • NumPy • Scikit-learn • Matplotlib • Joblib • Streamlit
    """)

    # ==========================================
    # DEVELOPERS
    # ==========================================

    st.markdown("---")
    st.markdown(f"### 👨‍💻 {t['developers']}")
    st.markdown(t["developers_desc"])

    assets_path = BASE / "assets"

    mahmoud_photo = assets_path / "mahmoud.jpeg"
    tarek_photo = assets_path / "tarek.jpeg"
    team_photo = assets_path / "team.jpeg"

    dev1, dev2 = st.columns(2)

    with dev1:
        if mahmoud_photo.exists():
            st.image(str(mahmoud_photo), use_container_width=True)
        else:
            st.info("mahmoud.jpeg was not found in the assets folder.")

        st.markdown(f"""
        <div class="dev-card">
            <h3>Mahmoud Amr</h3>
            <p>{t["mahmoud_bio"]}</p>
        </div>
        """, unsafe_allow_html=True)

    with dev2:
        if tarek_photo.exists():
            st.image(str(tarek_photo), use_container_width=True)
        else:
            st.info("tarek.jpeg was not found in the assets folder.")

        st.markdown(f"""
        <div class="dev-card">
            <h3>Tarek Ahmed</h3>
            <p>{t["tarek_bio"]}</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(f"### 📸 {t['team_title']}")
    st.markdown(t["team_desc"])

    if team_photo.exists():
        st.image(str(team_photo), use_container_width=True)
    else:
        st.info("team.jpeg was not found in the assets folder.")

# ==========================================
# FOOTER
# ==========================================

st.markdown("---")
st.markdown(
    f"<center style='color:#8da0b8;padding:12px'>{t['footer']}</center>",
    unsafe_allow_html=True
)