import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, classification_report
import joblib
import os

def train():
    # Load dataset
    df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')
    
    # 1. Data Cleaning
    # customerID is not needed for prediction
    df = df.drop('customerID', axis=1)
    
    # TotalCharges contains empty strings ' ' for new customers (tenure=0)
    # Convert ' ' to NaN and then to 0.0
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'] = df['TotalCharges'].fillna(0.0)
    
    # 2. Encoding Categorical Variables
    # We want to keep track of columns for the API
    target_col = 'Churn'
    
    # Encode target
    le = LabelEncoder()
    df[target_col] = le.fit_transform(df[target_col]) # No -> 0, Yes -> 1
    
    # One-hot encode features
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    # SeniorCitizen is already numeric (0/1)
    
    # Preprocessing with pd.get_dummies to simplify for a beginner-friendly project
    X = df.drop(target_col, axis=1)
    y = df[target_col]
    
    # List original categorical columns before dummies for the API reference
    # But for simplicity in the UI, we will manually handle some features.
    # In a real app, you'd use a ColumnTransformer.
    
    X = pd.get_dummies(X, drop_first=True)
    
    # 3. Scaling Numerical Variables
    num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
    scaler = StandardScaler()
    X[num_cols] = scaler.fit_transform(X[num_cols])
    
    # Split Data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 4. Model Training
    # Random Forest is robust and easy to explain
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # 5. Evaluation
    y_pred = model.predict(X_test)
    
    print("\nModel Evaluation:")
    print(f"Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision: {precision_score(y_test, y_pred):.4f}")
    print(f"Recall:    {recall_score(y_test, y_pred):.4f}")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nDetailed Report:")
    print(classification_report(y_test, y_pred))
    
    # 6. Save Artifacts for API
    artifacts = {
        'scaler': scaler,
        'features': X.columns.tolist(),
        'num_cols': num_cols,
        'cat_cols_encoded': [c for c in X.columns if c not in num_cols]
    }
    
    joblib.dump(model, 'model.joblib')
    joblib.dump(artifacts, 'preprocessing_artifacts.joblib')
    print("\nModel and artifacts saved successfully!")

if __name__ == "__main__":
    train()
