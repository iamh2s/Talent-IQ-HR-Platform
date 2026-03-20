import streamlit as st
from modules.Home import render_home


st.set_page_config(
    page_title="T-IQ HR Intelligence Platform",
    layout="wide",
    initial_sidebar_state="expanded"
)

if "page" not in st.session_state:
    st.session_state.page = "Home"

st.sidebar.markdown('<p class="sidebar-title">T-IQ Platform</p>', unsafe_allow_html=True)

menu = {
    "Home": ["Home"],
    "HR Analytics": [
        "Attrition Prediction",
        "HR Analytics Dashboard",
        "Performance Prediction",
        "Employee Clustering"
    ],
    "Talent Intelligence": [
        "Upload Resume"
    ],
    "AI Tools": [
        "Chatbot",
        "Sentiment Analysis"
    ]
}

section = st.sidebar.selectbox(
    "Select Module Group",
    list(menu.keys()),
    index=list(menu.keys()).index("Home")
)

page = st.sidebar.radio(
    "Select Feature",
    menu[section],
    index=menu[section].index(st.session_state.page) if st.session_state.page in menu[section] else 0
)

st.session_state.page = page

if page == "Home":
    render_home()

elif page == "HR Analytics Dashboard":
    from modules.Hr_analysis_dashboard import render_hr_analysis_dashboard
    render_hr_analysis_dashboard()

elif page == "Attrition Prediction":
    from modules.Attrition import render_attrition
    render_attrition()

elif page == "Performance Prediction":
    from modules.Performance import render_performance_prediction
    render_performance_prediction()

elif page == "Employee Clustering":
    from modules.Employee_clustering import render_employee_cluster
    render_employee_cluster()

elif page == "Upload Resume":
    from modules.Resume import render_resume_phase
    render_resume_phase()

elif page == "Chatbot":
    from modules.Chatbot import render_hr_chatbot
    render_hr_chatbot()

elif page == "Sentiment Analysis":
    from modules.Sentiment_analysis import render_sentiment_analysis
    render_sentiment_analysis()