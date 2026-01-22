import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

st.title("Student Exam Predictor")

# Load and train model
@st.cache_resource
def train_model():
    df = pd.read_csv('student_performance.csv')
    
    X = df[['Study_Hours', 'Previous_Score', 'Extracurricular', 'Sleep_Hours']]
    y = df['Pass']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train_scaled, y_train)
    
    return model, scaler

model, scaler = train_model()

# Input fields
st.write("Enter Student Details:")

study_hours = st.slider("Study Hours per Day", 0, 12, 5)
previous_score = st.slider("Previous Score", 0, 100, 70)
extracurricular = st.radio("Extracurricular Activities", ["No", "Yes"])
sleep_hours = st.slider("Sleep Hours", 0, 12, 7)

# Convert extracurricular to number
extra_num = 1 if extracurricular == "Yes" else 0

# Predict
if st.button("Predict"):
    input_data = [[study_hours, previous_score, extra_num, sleep_hours]]
    input_scaled = scaler.transform(input_data)
    
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0]
    
    st.write("---")
    if prediction == 1:
        st.success(f"✅ Will PASS (Confidence: {probability[1]:.1%})")
    else:
        st.error(f"❌ Will FAIL (Confidence: {probability[0]:.1%})")