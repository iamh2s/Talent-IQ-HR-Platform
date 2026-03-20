import streamlit as st

def render_home():
    st.title("T-IQ HR Intelligence Platform")
    st.markdown("### Overview")

    st.write("""
    T-IQ is an intelligent HR analytics platform designed to help organizations
    make data-driven decisions about their workforce. The system integrates
    machine learning, natural language processing, and deep learning models
    to analyze employee data and recruitment information.
    """)

    st.write("""
    The platform helps HR teams predict employee attrition, analyze workforce
    performance, match resumes with job descriptions, and automate HR insights
    using artificial intelligence.
    """)

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Platform Capabilities")

        st.write("- Employee attrition prediction")
        st.write("- Workforce performance analytics")
        st.write("- Resume parsing and candidate matching")
        st.write("- Fraud detection in documents")

    with col2:
        st.markdown("### AI Modules")

        st.write("- Machine Learning Models")
        st.write("- Natural Language Processing")
        st.write("- Deep Learning Systems")
        st.write("- HR Conversational Assistant")

    st.divider()

    st.caption("T-IQ Workforce Intelligence Platform")