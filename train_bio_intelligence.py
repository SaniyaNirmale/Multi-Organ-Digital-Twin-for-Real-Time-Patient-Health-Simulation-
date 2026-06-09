import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor

def train_systemic_model():
    print("Initializing Bio-Intelligence Training...")
    
    # Load NHANES Cleaned Dataset
    data = pd.read_csv('nhanes_2017_2018_multi_organ_clean.csv')
    
    # Features: Age, Gender, ALT, AST, Creatinine, HbA1c, Glucose, CRP
    features = ['RIDAGEYR', 'RIAGENDR', 'LBXALT', 'LBXAST', 'LBXSCR', 'LBXGH', 'LBXGLU', 'LBXHSCRP']
    X = data[features].dropna()
    
    y = X.copy() 
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
    
    model = MultiOutputRegressor(RandomForestRegressor(n_estimators=100, random_state=42))
    model.fit(X_train, y_train)
    
    # Save artifacts
    joblib.dump(model, 'systemic_health_model.joblib')
    joblib.dump(scaler, 'systemic_scaler.joblib')
    joblib.dump(features, 'feature_names.joblib')
    
    print("Model Trained successfully using NHANES cohort.")
    print(f"Dataset Size: {len(X)} clinical records.")
    print("Artifacts saved: systemic_health_model.joblib, systemic_scaler.joblib")

if __name__ == "__main__":
    train_systemic_model()
