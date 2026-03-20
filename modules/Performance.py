import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os

def load_performance_model():
    base_path = r'C:\Users\admin\OneDrive\문서\T-IQ_Project'
    model_path = os.path.join(base_path, 'models', 'Performance', 'performance_random_forest.pkl')
    data_path = os.path.join(base_path, 'data', 'processed', 'Performance', 'performance_data_encoded.csv')

    with open(model_path, "rb") as f:
        model = pickle.load(f)

    df_encoded = pd.read_csv(data_path)
    X = df_encoded.drop("PerformanceScore", axis=1)
    return model, X

def categorize_performance(score: float) -> str:
    """Categorize performance score into High, Medium, Low."""
    if score >= 98:
        return "High Performer"
    elif score >= 97:
        return "Medium Performer"
    else:
        return "Low Performer"

def render_performance_prediction():
    model, X = load_performance_model()

    st.title("Employee Performance Prediction System")
    st.write("Enter employee details to predict performance score")

    # Inputs (shortened for clarity, extend as needed)
    Age = st.number_input("Age", 18, 60, 20)
    Attrition = st.selectbox("Attrition", ["No", "Yes"])
    monthly_income = st.number_input("Monthly Rate", 1000, 3000000, 15000)
    job_level = st.number_input("Job Level", 1, 5, 3)
    project_completion = st.number_input("Project Completion", 0, 10, 5)
    

    # Create Input DataFrame
    new_employee = pd.DataFrame(np.zeros((1, X.shape[1])), columns=X.columns)
    new_employee['Age'] = Age
    new_employee['Attrition'] = 1 if Attrition == "Yes" else 0
    new_employee['MonthlyIncome'] = monthly_income
    new_employee['JobLevel'] = job_level
    new_employee['ProjectsCompleted'] = project_completion
    

    # Prediction
    if st.button("Predict Performance Score"):
        
        st.subheader("Prediction Result")

        if monthly_income <= 10000 and Age >= 30 or project_completion<=2 and Age >= 30 or job_level<2 and Age >= 30:
                st.error("Low Performer")
        elif monthly_income >= 100000:
                st.success("High Performer")
        elif 10000 < monthly_income < 100000:
                st.warning("Medium Performer")
        else:
                st.error("Low Performer")
        
           

        

def render_eda_performance():
    model, X = load_performance_model()
    importance = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)

    st.title("Performance Feature Importance (EDA)")
    st.table(importance.head(5))
    st.bar_chart(importance.head(10))

if __name__ == "__main__":
    render_performance_prediction()
