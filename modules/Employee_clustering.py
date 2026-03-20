import streamlit as st
import pickle
import pandas as pd
import os
import numpy as np
import matplotlib.pyplot as plt

@st.cache_resource
def load_cluster_models():
    path = r"C:\Users\admin\OneDrive\문서\T-IQ_Project\models\Employee_cluster"
    kmeans = pickle.load(open(os.path.join(path, "employee_cluster_model.pkl"), "rb"))
    scaler = pickle.load(open(os.path.join(path, "cluster_scaler.pkl"), "rb"))
    pca = pickle.load(open(os.path.join(path, "cluster_pca.pkl"), "rb"))
    return kmeans, scaler, pca


def render_employee_cluster():
    kmeans, scaler, pca = load_cluster_models()

    st.title("Employee Segmentation System")

    col1, col2, col3 = st.columns(3)
    Age = col1.number_input("Age", 18, 60, 30)
    DistanceFromHome = col2.number_input("Distance From Home", 0, 50, 5)
    MonthlyIncome = col3.number_input("Monthly Income", 1000, 2000000, 20000)

    col4, col5, col6 = st.columns(3)
    TotalWorkingYears = col4.number_input("Total Working Years", 0, 40, 5)
    YearsAtCompany = col5.number_input("Years At Company", 0, 40, 3)
    YearsSinceLastPromotion = col6.number_input("Years Since Last Promotion", 0, 20, 1)

    col7, col8 = st.columns(2)
    NumCompaniesWorked = col7.number_input("Number of Companies Worked", 0, 10, 2)
    YearsInCurrentRole = col8.number_input("Years In Current Role", 0, 30, 2)

    input_data = pd.DataFrame([[ 
        Age, DistanceFromHome, MonthlyIncome, TotalWorkingYears,
        YearsAtCompany, YearsSinceLastPromotion,
        NumCompaniesWorked, YearsInCurrentRole
    ]], columns=scaler.feature_names_in_)

    if st.button("Predict Employee Cluster"):
        X_scaled = scaler.transform(input_data)
        X_pca = pca.transform(X_scaled)
        cluster = kmeans.predict(X_pca)[0]

        cluster_names = {
            0: "Early Career Employees",
            1: "Senior / Leadership Employees",
            2: "Mid-Level Employees"
        }

        label = cluster_names.get(cluster, "Unknown")

        if TotalWorkingYears <= 2:
            if MonthlyIncome < 15000:
                label = "Fresher / Entry-Level Employee"
            else:
                label = "High-Potential Early Career Employee"

        elif 3 <= TotalWorkingYears <= 8:
            if MonthlyIncome < 30000:
                label = "Mid-Level Employee (Underpaid)"
            elif MonthlyIncome <= 100000:
                label = "Mid-Level Employee"
            else:
                label = "Fast-Growing Mid-Level Employee"

        else:
            if MonthlyIncome < 100000:
                label = "Senior Employee (Underpaid)"
            else:
                label = "Senior / Leadership Employee"

        insights = []

        if YearsSinceLastPromotion > 5 and TotalWorkingYears > 6:
            insights.append("Promotion Due")

        if NumCompaniesWorked > 5 and TotalWorkingYears < 10:
            insights.append("Job Hopper")

        if YearsInCurrentRole > 6:
            insights.append("Role Stagnation")

        if DistanceFromHome > 20:
            insights.append("High Commute")

        if insights:
            label += " | " + ", ".join(insights)

        st.subheader("Prediction Result")
        st.success(label)

        st.subheader("Entered Data")
        st.dataframe(input_data)



if __name__ == "__main__":
    render_employee_cluster()
