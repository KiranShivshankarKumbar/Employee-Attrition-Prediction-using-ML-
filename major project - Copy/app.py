import streamlit as st
import numpy as np
import joblib
from pathlib import Path

# Page config
st.set_page_config(
    page_title="Employee Attrition Predictor", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    /* Main background and text */
    .main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 0;
    }
    
    /* Header styling */
    .header-container {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 30px 20px;
        border-radius: 10px;
        color: white;
        margin-bottom: 30px;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
    }
    
    .header-title {
        font-size: 2.8em;
        font-weight: 700;
        margin: 0;
        color: white;
    }
    
    .header-subtitle {
        font-size: 1.1em;
        color: rgba(255,255,255,0.9);
        margin-top: 5px;
    }
    
    /* Card styling */
    .input-card {
        background: white;
        padding: 25px;
        border-radius: 12px;
        box-shadow: 0 8px 25px rgba(0,0,0,0.1);
        margin-bottom: 20px;
        border-left: 5px solid #667eea;
    }
    
    .result-card {
        padding: 25px;
        border-radius: 12px;
        box-shadow: 0 8px 25px rgba(0,0,0,0.15);
        margin-top: 20px;
    }
    
    .result-card-stay {
        background: linear-gradient(135deg, #84fab0 0%, #8fd3f4 100%);
        color: #1a5f3e;
    }
    
    .result-card-leave {
        background: linear-gradient(135deg, #ff6b6b 0%, #ff8e72 100%);
        color: white;
    }
    
    /* Subheader styling */
    .section-header {
        font-size: 1.4em;
        font-weight: 600;
        color: #667eea;
        margin-top: 20px;
        margin-bottom: 15px;
        border-bottom: 2px solid #667eea;
        padding-bottom: 10px;
    }
    
    /* Button styling */
    .stButton > button {
        width: 100%;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
        color: white !important;
        font-size: 1.1em !important;
        font-weight: 600 !important;
        padding: 15px 30px !important;
        border-radius: 8px !important;
        border: none !important;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4) !important;
        transition: transform 0.2s, box-shadow 0.2s !important;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.6) !important;
    }
    
    /* Slider styling */
    .stSlider {
        padding: 10px 0;
    }
    
    .stMetric {
        background: white;
        padding: 15px;
        border-radius: 8px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.05);
    }
    </style>
""", unsafe_allow_html=True)

# Load model (resolve paths relative to this script)
_BASE_DIR = Path(__file__).resolve().parent
model = joblib.load(str(_BASE_DIR / "model.pkl"))
scaler = joblib.load(str(_BASE_DIR / "scaler.pkl"))

# Header
st.markdown("""
    <div class="header-container">
        <h1 class="header-title">💼 Employee Attrition Prediction</h1>
        <p class="header-subtitle">Advanced ML-powered Employee Retention Analytics</p>
    </div>
""", unsafe_allow_html=True)

# Sidebar
st.sidebar.title("📌 Dashboard Info")
st.sidebar.markdown("---")
st.sidebar.info(
    "🤖 **Smart Prediction System**\n\n"
    "This advanced ML application uses machine learning to predict employee attrition probability.\n\n"
    "👨‍💻 **Developers:** Kiran & Keshav\n\n"
    "📊 **Model:** Random Forest Classifier\n\n"
    "🎯 **Accuracy:** Trained on real employee data"
)
st.sidebar.markdown("---")

# Layout with improved structure
st.markdown("### 📋 Employee Information Form")
st.markdown("---")

col1, col2 = st.columns(2, gap="large")

with col1:
    st.markdown("""
        <div class="input-card">
            <h3 class="section-header">🧾 Performance Metrics</h3>
        </div>
    """, unsafe_allow_html=True)
    
    satisfaction = st.slider(
        "😊 Satisfaction Level",
        0.0, 1.0, 0.5,
        help="Employee's satisfaction with current job (0: Very Low, 1: Very High)"
    )
    
    evaluation = st.slider(
        "⭐ Last Evaluation Score",
        0.0, 1.0, 0.5,
        help="Performance evaluation score (0: Poor, 1: Excellent)"
    )
    
    projects = st.number_input(
        "📁 Number of Projects",
        min_value=1, max_value=10, value=3,
        help="Number of projects assigned to employee"
    )
    
    hours = st.number_input(
        "⏰ Average Monthly Hours",
        min_value=50, max_value=350, value=150,
        help="Average working hours per month"
    )

with col2:
    st.markdown("""
        <div class="input-card">
            <h3 class="section-header">📊 Employment Information</h3>
        </div>
    """, unsafe_allow_html=True)
    
    time = st.number_input(
        "📅 Years in Company",
        min_value=1, max_value=10, value=3,
        help="How long the employee has been with the company"
    )
    
    accident = st.selectbox(
        "🚨 Work Accident",
        ['No', 'Yes'],
        help="Has employee had any workplace accident?"
    )
    
    promotion = st.selectbox(
        "🏆 Promotion in Last 5 Years",
        [0, 1],
        format_func=lambda x: "Yes" if x == 1 else "No",
        help="Promoted in the last 5 years?"
    )
    
    dept = st.selectbox(
        "🏢 Department",
        ['sales', 'technical', 'support', 'IT', 'hr', 'product_mng', 'marketing', 'RandD', 'accounting'],
        help="Employee's department"
    )
    
    salary = st.selectbox(
        "💰 Salary Level",
        ['low', 'medium', 'high'],
        help="Employee's salary bracket"
    )

# Encoding
accident = 1 if accident == 'Yes' else 0

dept_dict = {'sales':0,'technical':1,'support':2,'IT':3,'hr':4,'product_mng':5,'marketing':6,'RandD':7,'accounting':8}
salary_dict = {'low':0,'medium':1,'high':2}

dept = dept_dict[dept]
salary = salary_dict[salary]

# Separator
st.markdown("---")

# Prediction section
col1, col2, col3 = st.columns([1, 2, 1])

with col2:
    if st.button("🔍 Predict Employee Attrition", use_container_width=True):
        input_data = np.array([[satisfaction, evaluation, projects, hours,
                                time, accident, promotion, dept, salary]])

        input_data = scaler.transform(input_data)
        prediction = model.predict(input_data)
        prediction_proba = model.predict_proba(input_data)

        st.markdown("---")
        
        # Result display with styling
        if prediction[0] == 1:
            # Employee likely to leave
            leave_prob = prediction_proba[0][1] * 100
            st.markdown(f"""
                <div class="result-card result-card-leave">
                    <h2 style="margin-top: 0; text-align: center;">🚨 ATTRITION RISK DETECTED</h2>
                    <p style="text-align: center; font-size: 1.3em; font-weight: 600;">
                        This employee is <strong>likely to LEAVE</strong>
                    </p>
                    <p style="text-align: center; font-size: 1.1em; margin-bottom: 0;">
                        Risk Probability: <strong>{leave_prob:.1f}%</strong>
                    </p>
                </div>
            """, unsafe_allow_html=True)
            
            st.warning("⚠️ **Recommended Actions:**\n- Schedule a meeting with the employee\n- Review compensation and benefits\n- Discuss career growth opportunities\n- Improve work-life balance initiatives")
            
        else:
            # Employee likely to stay
            stay_prob = prediction_proba[0][0] * 100
            st.markdown(f"""
                <div class="result-card result-card-stay">
                    <h2 style="margin-top: 0; text-align: center;">✅ EMPLOYEE RETENTION SECURED</h2>
                    <p style="text-align: center; font-size: 1.3em; font-weight: 600;">
                        This employee is <strong>likely to STAY</strong>
                    </p>
                    <p style="text-align: center; font-size: 1.1em; margin-bottom: 0;">
                        Retention Probability: <strong>{stay_prob:.1f}%</strong>
                    </p>
                </div>
            """, unsafe_allow_html=True)
            
            st.success("🎉 **Continue Engagement Strategies:**\n- Maintain current support levels\n- Recognize and reward performance\n- Provide growth opportunities\n- Foster team collaboration")

        st.markdown("---")
        
        # Input summary in expander
        with st.expander("📄 View Input Summary & Details", expanded=False):
            col_summary1, col_summary2 = st.columns(2)
            
            with col_summary1:
                st.write("**Performance Metrics:**")
                st.metric("Satisfaction Level", f"{satisfaction:.2f}")
                st.metric("Evaluation Score", f"{evaluation:.2f}")
                st.metric("Projects Count", int(projects))
                st.metric("Monthly Hours", int(hours))
            
            with col_summary2:
                st.write("**Employment Details:**")
                st.metric("Years in Company", int(time))
                st.metric("Work Accident", "Yes" if accident else "No")
                st.metric("Recent Promotion", "Yes" if promotion else "No")
                dept_reverse = {v:k for k,v in dept_dict.items()}
                salary_reverse = {v:k for k,v in salary_dict.items()}
                st.write(f"**Department:** {dept_reverse[dept]}")
                st.write(f"**Salary Level:** {salary_reverse[salary]}")
        
        st.markdown("---")


