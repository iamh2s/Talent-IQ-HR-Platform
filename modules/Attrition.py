import streamlit as st
import pandas as pd
import pickle
import joblib
import pandas as pd

model = joblib.load(open("MODELS/Attrition/gradient_boosting_final.joblib","rb"))
scaler = pickle.load(open("MODELS/Attrition/scaler.pkl","rb"))
columns = pickle.load(open("MODELS/Attrition/columns.pkl","rb"))




def load_models():
    model = joblib.load(open("MODELS/Attrition/gradient_boosting_final.joblib","rb"))
    scaler = pickle.load(open("MODELS/Attrition/scaler.pkl","rb"))
    columns = pickle.load(open("MODELS/Attrition/columns.pkl","rb"))
    return model, scaler, columns


def render_attrition():

    st.title("Employee Attrition Prediction")

    model, scaler, columns = load_models()
    

    st.subheader("Employee Basic Information")

    col1, col2, col3 = st.columns(3)
    

    with col1:
        Age = st.number_input("Age",18,60,30)
        DailyRate = st.number_input("Daily Rate",100,1500,800)
        DistanceFromHome = st.number_input("Distance From Home",0,50,10)
        Education = st.selectbox("Education",[1,2,3,4,5])
        EnvironmentSatisfaction = st.selectbox("Environment Satisfaction",[1,2,3,4])

    with col2:
        HourlyRate = st.number_input("Hourly Rate",20,200,65)
        JobInvolvement = st.selectbox("Job Involvement",[1,2,3,4])
        JobLevel = st.selectbox("Job Level",[1,2,3,4,5])
        JobSatisfaction = st.selectbox("Job Satisfaction",[1,2,3,4])
        MonthlyIncome = st.number_input("Monthly Income",1000,200000,5000)

    with col3:
        MonthlyRate = st.number_input("Monthly Rate",1000,30000,15000)
        NumCompaniesWorked = st.number_input("Companies Worked",0,10,3)
        PercentSalaryHike = st.number_input("Salary Hike %",10,30,12)
        PerformanceRating = st.selectbox("Performance Rating",[1,2,3,4])
        RelationshipSatisfaction = st.selectbox("Relationship Satisfaction",[1,2,3,4])

    st.subheader("Career Information")

    col4, col5, col6 = st.columns(3)

    with col4:
        StockOptionLevel = st.selectbox("Stock Option Level",[0,1,2,3])
        TotalWorkingYears = st.number_input("Total Working Years",0,40,10)
        TrainingTimesLastYear = st.number_input("Training Last Year",0,10,2)

    with col5:
        WorkLifeBalance = st.selectbox("Work Life Balance",[1,2,3,4])
        YearsAtCompany = st.number_input("Years at Company",0,40,5)
        YearsInCurrentRole = st.number_input("Years In Current Role",0,20,3)

    with col6:
        YearsSinceLastPromotion = st.number_input("Years Since Last Promotion",0,15,2)
        YearsWithCurrManager = st.number_input("Years With Current Manager",0,20,3)

    st.subheader("Employee Profile")

    Gender = st.selectbox("Gender",["Male","Female"])
    OverTime = st.selectbox("Overtime",["Yes","No"])
    MaritalStatus = st.selectbox("Marital Status",["Single","Married","Divorced"])
    Department = st.selectbox("Department",["Research & Development","Sales","Human Resources"])

    BusinessTravel = st.selectbox(
        "Business Travel",
        ["Travel_Rarely","Travel_Frequently","Non-Travel"]
    )

    EducationField = st.selectbox(
        "Education Field",
        ["Life Sciences","Marketing","Medical","Other","Technical Degree"]
    )

    JobRole = st.selectbox(
        "Job Role",
        [
        "Human Resources","Laboratory Technician","Manager",
        "Manufacturing Director","Research Director","Research Scientist",
        "Sales Executive","Sales Representative"
        ]
    )

    Gender_Encoded = 1 if Gender == "Male" else 0
    OverTime_Encoded = 1 if OverTime == "Yes" else 0

    if st.button("Predict Attrition"):

        employee = {
            'Age':Age,
            'DailyRate':DailyRate,
            'DistanceFromHome':DistanceFromHome,
            'Education':Education,
            'EnvironmentSatisfaction':EnvironmentSatisfaction,
            'HourlyRate':HourlyRate,
            'JobInvolvement':JobInvolvement,
            'JobLevel':JobLevel,
            'JobSatisfaction':JobSatisfaction,
            'MonthlyIncome':MonthlyIncome,
            'MonthlyRate':MonthlyRate,
            'NumCompaniesWorked':NumCompaniesWorked,
            'PercentSalaryHike':PercentSalaryHike,
            'PerformanceRating':PerformanceRating,
            'RelationshipSatisfaction':RelationshipSatisfaction,
            'StockOptionLevel':StockOptionLevel,
            'TotalWorkingYears':TotalWorkingYears,
            'TrainingTimesLastYear':TrainingTimesLastYear,
            'WorkLifeBalance':WorkLifeBalance,
            'YearsAtCompany':YearsAtCompany,
            'YearsInCurrentRole':YearsInCurrentRole,
            'YearsSinceLastPromotion':YearsSinceLastPromotion,
            'YearsWithCurrManager':YearsWithCurrManager,
            'Gender_Encoded':Gender_Encoded,
            'OverTime_Encoded':OverTime_Encoded,
            'MaritalStatus':MaritalStatus,
            'Department':Department,
            'BusinessTravel':BusinessTravel,
            'EducationField':EducationField,
            'JobRole':JobRole
        }

        df = pd.DataFrame([employee])

        df = pd.get_dummies(df)

        df = df.reindex(columns=columns, fill_value=0)

        scaled = scaler.transform(df)

        prob = model.predict_proba(scaled)[0][1]

        st.subheader("Prediction Result")

        if prob >= 0.29:
            st.error("Employee likely to leave")
        else:
            st.success("Employee likely to stay")

        st.write("Attrition Probability:", round(prob*100,2), "%")


    
    
render_attrition()

def render_eda_attrition():
    importance = pd.Series(model.feature_importances_, index=columns)
    importance = importance.sort_values(ascending=False)
    st.table(importance.head(5))
    st.bar_chart(importance.head(10))