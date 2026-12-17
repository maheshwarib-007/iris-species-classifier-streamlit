import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# Page Config
st.set_page_config(page_title="Iris ML Capstone Project", layout="centered")

st.title("🌸 End-to-End ML Capstone Project")
st.write("Classification of Iris Flower Species using Logistic Regression and Random Forest[span_11](start_span)[span_11](end_span).")

# --- 1. DATA PREPROCESSING & MODEL TRAINING (Cached for performance) ---
@st.cache_resource
def train_models():
    # Load built-in data
    raw_data = load_iris(as_frame=True)
    df = raw_data.frame
    
    X = df.drop(columns=['target'])
    y = df['target']
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Feature Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train Logistic Regression (Baseline)[span_12](start_span)[span_12](end_span)
    lr = LogisticRegression(random_state=42)
    lr.fit(X_train_scaled, y_train)
    lr_pred = lr.predict(X_test_scaled)
    
    # Train Random Forest (Advanced Model)[span_13](start_span)[span_13](end_span)
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train_scaled, y_train)
    rf_pred = rf.predict(X_test_scaled)
    
    metrics = {
        "lr_acc": accuracy_score(y_test, lr_pred),
        "rf_acc": accuracy_score(y_test, rf_pred),
        "y_test": y_test,
        "rf_pred": rf_pred
    }
    
    return rf, scaler, metrics, raw_data.target_names

model, scaler, metrics, target_names = train_models()

# --- 2. SIDEBAR / MODEL EVALUATION METRICS ---
st.sidebar.header("📊 Model Comparison")
st.sidebar.write(f"**Logistic Regression Accuracy:** {metrics['lr_acc']:.2f}")
st.sidebar.write(f"**Random Forest Accuracy:** {metrics['rf_acc']:.2f}")
st.sidebar.success("Random Forest selected as final model.")

# --- 3. USER INTERFACE FOR PREDICTION ---
st.subheader("🔮 Make a Prediction")

with st.form("prediction_form"):
    col1, col2 = st.columns(2)
    with col1:
        sepal_length = st.number_input("Sepal Length (cm)", value=5.1)
        sepal_width = st.number_input("Sepal Width (cm)", value=3.5)
    with col2:
        petal_length = st.number_input("Petal Length (cm)", value=1.4)
        petal_width = st.number_input("Petal Width (cm)", value=0.2)
        
    submit_button = st.form_submit_button(label="Run Prediction")

if submit_button:
    # Preprocess user input
    input_data = scaler.transform([[sepal_length, sepal_width, petal_length, petal_width]])
    
    # Predict
    pred_class = model.predict(input_data)[0]
    pred_proba = model.predict_proba(input_data)[0]
    
    species = target_names[pred_class]
    
    st.markdown("---")
    st.subheader("Result:")
    st.success(f"✅ **Predicted Species:** {species.upper()} (Confidence: {pred_proba[pred_class]*100:.2f}%)")

# --- 4. MODEL EVALUATION VISUALIZATION ---
st.markdown("---")
st.subheader("📈 Evaluation: Confusion Matrix")
fig, ax = plt.subplots(figsize=(5, 3))
sns.heatmap(confusion_matrix(metrics['y_test'], metrics['rf_pred']), annot=True, fmt='d', cmap='Blues', ax=ax)
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
st.pyplot(fig)
