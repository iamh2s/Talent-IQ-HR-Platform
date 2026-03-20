# File: PAGES/Hr_analysis_dashboard.py

import streamlit as st
from modules.Attrition import render_eda_attrition
from modules.Performance import render_eda_performance


def render_hr_analysis_dashboard():
    st.title("HR Analysis Dashboard")

    st.subheader("Important Features of Attrition")
    render_eda_attrition()

    st.subheader("Important Features of Performance")
    render_eda_performance()
    
    

    st.subheader("Summary")
    st.write("This dashboard combines attrition and performance insights for HR decision-making.")

render_hr_analysis_dashboard()