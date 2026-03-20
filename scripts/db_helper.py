import sqlite3
import pandas as pd
from datetime import datetime

class HRDatabase:
    def __init__(self, db_path=None):
        if db_path is None:
            self.db_path = r'C:\Users\admin\OneDrive\문서\T-IQ_Project\data\hr_database.db'
        else:
            self.db_path = db_path
        self.conn = None

    def connect(self):
        self.conn = sqlite3.connect(self.db_path)
        return self.conn

    def close(self):
        if self.conn:
            self.conn.close()

    def get_all_employees(self):
        query = "SELECT * FROM employees"
        return pd.read_sql_query(query, self.conn)

    def get_employees_for_modeling(self):
        query = """
        SELECT 
            EmployeeNumber,
            Age, MonthlyIncome, YearsAtCompany, JobSatisfaction,
            WorkLifeBalance, OverTime, Department, JobRole,
            Education, DistanceFromHome, PerformanceRating
        FROM employees
        """
        return pd.read_sql_query(query, self.conn)

    def get_performance_data(self):
        query = """
        SELECT 
            e.EmployeeNumber, e.Age, e.Department, e.JobRole,
            p.Quarter, p.PerformanceScore, p.ProjectsCompleted
        FROM employees e
        INNER JOIN performance_reviews p ON e.EmployeeNumber = p.EmployeeNumber
        """
        return pd.read_sql_query(query, self.conn)

    def get_department_stats(self):
        query = """
        SELECT 
            Department,
            COUNT(*) as EmployeeCount,
            ROUND(AVG(MonthlyIncome), 2) as AvgSalary,
            SUM(CASE WHEN Attrition = 'Yes' THEN 1 ELSE 0 END) as AttritionCount
        FROM employees
        GROUP BY Department
        """
        return pd.read_sql_query(query, self.conn)

    def save_attrition_predictions(self, predictions_df, model_version='v1.0'):
        predictions_df['PredictionDate'] = datetime.now().strftime('%Y-%m-%d')
        predictions_df['ModelVersion'] = model_version
        predictions_df.to_sql('attrition_predictions', self.conn, if_exists='append', index=False)
        print(f"Saved {len(predictions_df)} attrition predictions")

    def save_performance_predictions(self, predictions_df):
        predictions_df['PredictionDate'] = datetime.now().strftime('%Y-%m-%d')
        predictions_df.to_sql('performance_predictions', self.conn, if_exists='append', index=False)
        print(f"Saved {len(predictions_df)} performance predictions")

    def save_employee_clusters(self, clusters_df):
        clusters_df['ClusterDate'] = datetime.now().strftime('%Y-%m-%d')
        clusters_df.to_sql('employee_clusters', self.conn, if_exists='append', index=False)
        print(f"Saved {len(clusters_df)} employee cluster assignments")

    def get_high_risk_employees(self, threshold=0.5):
        query = f"""
        SELECT e.EmployeeNumber, e.Age, e.Department, e.JobRole, 
               e.MonthlyIncome, p.RiskProbability, p.RiskLevel
        FROM employees e
        INNER JOIN attrition_predictions p ON e.EmployeeNumber = p.EmployeeNumber
        WHERE p.RiskProbability >= {threshold}
          AND p.PredictionDate = (SELECT MAX(PredictionDate) FROM attrition_predictions)
        ORDER BY p.RiskProbability DESC
        """
        return pd.read_sql_query(query, self.conn)
