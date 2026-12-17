# 🌸 Iris Flower Species Classification System

An end-to-end Machine Learning web application built using Python, Scikit-Learn, and Streamlit. This project trains and compares baseline and advanced classification models to accurately predict the species of an Iris flower based on physical measurements.

---

## 📌 Problem Statement
Classifying plant species accurately is a fundamental task in botanical research and agricultural monitoring. Manual classification based on physical measurements (sepal and petal dimensions) can be time-consuming. This project automates the classification process using supervised machine learning algorithms.

---

## 🎯 Project Objective
- Build an end-to-end supervised machine learning pipeline.
- Train and compare two classification models: **Logistic Regression** (Baseline) vs. **Random Forest Classifier** (Advanced Ensemble Model).
- Evaluate models using multi-class metrics including Accuracy and Confusion Matrices.
- Deploy an interactive web-based dashboard using Streamlit for real-time predictions.

---

## 📊 Dataset Information
- **Dataset:** Scikit-Learn Built-in Iris Dataset
- **Samples:** 150 instances (50 per class)
- **Features:** 4 continuous numeric features (in cm):
  1. `Sepal Length`
  2. `Sepal Width`
  3. `Petal Length`
  4. `Petal Width`
- **Target Classes:** 3 species:
  - `0`: Setosa
  - `1`: Versicolor
  - `2`: Virginica

---

## 🛠️ Technologies Used
- **Programming Language:** Python 3.12
- **Machine Learning & Data Processing:** Scikit-Learn, Pandas, NumPy
- **Data Visualization:** Matplotlib, Seaborn
- **Web Interface:** Streamlit

---

## ⚙️ Methodology & Workflow
1. **Data Loading & Preprocessing:**
   - Loaded built-in dataset via `sklearn.datasets.load_iris`.
   - Stratified train-test split (80% training, 20% testing).
   - Standardized feature distributions using `StandardScaler`.
2. **Model Training & Comparison:**
   - **Logistic Regression:** Trained as a linear baseline classification model.
   - **Random Forest Classifier:** Trained with 100 decision trees to capture non-linear feature interactions.
3. **Model Evaluation:**
   - Evaluated accuracy scores and constructed Confusion Matrices for visual error analysis.
4. **Interactive Deployment:**
   - Developed a interactive Streamlit web dashboard for dynamic user input and live predictions.

---

## 📈 Results & Model Comparison
| Model | Training Strategy | Test Accuracy | Status |
| :--- | :--- | :--- | :--- |
| **Logistic Regression** | Baseline Model | ~93% | Evaluated |
| **Random Forest** | 100 Estimators | **~90-96%** | **Selected Final Model** |

---

## 🚀 How to Run the Project

### Prerequisites
Make sure you have Python 3.x installed on your system.

### 1. Clone the Repository
```bash
git clone [https://github.com/your-username/AIML-Final-Capstone.git](https://github.com/your-username/AIML-Final-Capstone.git)
cd AIML-Final-Capstone