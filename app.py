# app.py

import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from math import pi
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# --- Page Config ---
st.set_page_config(page_title="Diabetes Prediction App", page_icon="🩺", layout="wide")

# --- Dark Theme CSS ---
st.markdown(
    """
    <style>
    .stApp {background-color: #121212; color: #ffffff;}
    h1, h2, h3, h4, h5, h6 {color: #ffffff;}
    .stMetric {background-color: #1f1f1f; color: #ffffff; border-radius: 10px; padding: 10px;}
    .css-1d391kg {background-color: #1f1f1f;}  
    .css-1v3fvcr {color: #ffffff;}             
    .dataframe tbody tr th, .dataframe tbody tr td {color: #ffffff;}
    .dataframe thead tr th {color: #ffffff;}
    </style>
    """, unsafe_allow_html=True
)

# --- Sidebar ---
st.sidebar.title("🧠 About this App")
st.sidebar.info("""
**Diabetes Prediction Tool**

Predicts diabetes likelihood using the **Pima Indians Diabetes dataset**.
""")

st.sidebar.markdown("### 📘 Project Overview")
st.sidebar.write("""
The **Pima Indian Diabetes Prediction App** analyzes medical indicators
(such as glucose level, BMI, insulin, and more) of women aged 21 and above.
""")

st.sidebar.markdown("### 💡 Project Impact")
st.sidebar.write("""
Early identification of diabetes risk can significantly improve
health outcomes through timely intervention and preventive healthcare.
""")

st.sidebar.info("""
⚖️ **Disclaimer:** This tool is for educational purposes only
and should not replace professional medical advice or diagnosis.
""")

# --- Load dataset ---
@st.cache_data
def load_data():
    df = pd.read_csv("/Users/manisha/Downloads/Pima Indians Diabetes Prediction/diabetes.csv")
    return df

df = load_data()

X = df.drop("Outcome", axis=1)
y = df["Outcome"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- Train models ---
@st.cache_data
def train_models(X_train, y_train):
    lr = LogisticRegression(max_iter=200).fit(X_train, y_train)
    rf = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_train, y_train)
    svm = SVC(probability=True, random_state=42).fit(X_train, y_train)
    return {"Logistic Regression": lr, "Random Forest": rf, "SVM": svm,}

models = train_models(X_train, y_train)

# --- Model Selection ---
model_choice = st.selectbox("Select Model", list(models.keys()))
model = models[model_choice]

# --- Accuracy Metric ---
acc = accuracy_score(y_test, model.predict(X_test))
st.title("🩺 Diabetes Prediction & Interactive Dashboard")
st.markdown("**Author:** Manisha & Phoung")
st.metric(label=f"✅ {model_choice} Accuracy", value=f"{acc*100:.2f}%")

# --- Dataset Preview ---
st.subheader("📊 Dataset Preview")
st.dataframe(df)

# --- Feature Correlation Heatmap ---
st.subheader("📈 Feature Correlation Heatmap")
sns.set_style("darkgrid")
plt.rcParams['text.color'] = 'black'
plt.rcParams['axes.labelcolor'] = 'black'
plt.rcParams['xtick.color'] = 'black'
plt.rcParams['ytick.color'] = 'black'

fig_corr, ax_corr = plt.subplots(figsize=(10,7))
heatmap = sns.heatmap(df.corr(), annot=True, cmap="coolwarm", fmt=".2f", ax=ax_corr, square=True, cbar=True)

cbar = heatmap.collections[0].colorbar
if cbar is not None:
    cbar.ax.yaxis.set_tick_params(color='black')
    cbar.ax.yaxis.set_tick_params(labelcolor='black')

ax_corr.tick_params(colors='black', rotation=45)
ax_corr.xaxis.label.set_color('black')
ax_corr.yaxis.label.set_color('black')
for text in ax_corr.texts:
    text.set_color('black')

fig_corr.tight_layout()
st.pyplot(fig_corr)

st.write("---")

# --- Input Form ---
st.subheader("🔍 Enter Patient Details")
col1, col2, col3, col4 = st.columns(4)
with col1:
    Pregnancies = st.number_input("Pregnancies", 0, 20, 2)
    BloodPressure = st.number_input("Blood Pressure", 0, 200, 70)
with col2:
    Glucose = st.number_input("Glucose", 0, 300, 120)
    SkinThickness = st.number_input("Skin Thickness", 0, 100, 20)
with col3:
    Insulin = st.number_input("Insulin", 0, 900, 79)
    BMI = st.number_input("BMI", 0.0, 70.0, 25.0)
with col4:
    DiabetesPedigreeFunction = st.number_input("Diabetes Pedigree Function", 0.0, 3.0, 0.5)
    Age = st.number_input("Age", 1, 120, 33)

st.write("---")

# --- Predict & Visualize ---
if st.button("⚡ Predict Diabetes Risk"):
    input_data = np.array([[Pregnancies, Glucose, BloodPressure, SkinThickness,
                            Insulin, BMI, DiabetesPedigreeFunction, Age]])
    prediction = model.predict(input_data)[0]
    prob = model.predict_proba(input_data)[0][1]

    st.write(f"### 🧮 Probability of Diabetes: **{prob:.2f}**")
    if prediction == 1:
        st.error("⚠️ **High Risk:** Model predicts diabetes positive.\nConsult a doctor.")
    else:
        st.success("✅ **Low Risk:** Model predicts diabetes negative.\nMaintain a healthy lifestyle!")

    st.write("---")

    # --- High-Risk Feature Highlights ---
    st.subheader("⚠️ High-Risk Feature Check")
    features = ["Pregnancies","Glucose","BloodPressure","SkinThickness",
                "Insulin","BMI","DiabetesPedigreeFunction","Age"]
    user_values = [Pregnancies, Glucose, BloodPressure, SkinThickness,
                   Insulin, BMI, DiabetesPedigreeFunction, Age]

    for feature, value in zip(features, user_values):
        mean_val = df[feature].mean()
        if value > mean_val * 1.2:
            st.warning(f"{feature}: {value:.2f} (higher than average {mean_val:.2f})")
        elif value < mean_val * 0.8:
            st.info(f"{feature}: {value:.2f} (lower than average {mean_val:.2f})")

    st.write("---")

    # --- Radar Chart ---
    mean_pos = df[df["Outcome"]==1][features].mean().tolist()
    mean_neg = df[df["Outcome"]==0][features].mean().tolist()
    max_values = df[features].max()
    user_norm = [v/mv if mv!=0 else 0 for v,mv in zip(user_values,max_values)]
    pos_norm = [v/mv if mv!=0 else 0 for v,mv in zip(mean_pos,max_values)]
    neg_norm = [v/mv if mv!=0 else 0 for v,mv in zip(mean_neg,max_values)]
    user_norm += user_norm[:1]; pos_norm += pos_norm[:1]; neg_norm += neg_norm[:1]
    num_vars = len(features)
    angles = [n / float(num_vars) * 2 * pi for n in range(num_vars)]; angles += angles[:1]

    fig = plt.figure(figsize=(6,6))
    ax = fig.add_subplot(111, projection='polar')
    ax.plot(angles, user_norm, linewidth=2, linestyle='solid', label="Your Input", color='red')
    ax.fill(angles, user_norm, 'red', alpha=0.25)
    ax.plot(angles, pos_norm, linewidth=2, linestyle='dashed', label="Diabetic Avg", color='blue')
    ax.fill(angles, pos_norm, 'blue', alpha=0.15)
    ax.plot(angles, neg_norm, linewidth=2, linestyle='dashed', label="Non-Diabetic Avg", color='green')
    ax.fill(angles, neg_norm, 'green', alpha=0.15)
    plt.xticks(angles[:-1], features, color='white', size=10)
    ax.set_rlabel_position(30) # type: ignore
    plt.yticks([0.25,0.5,0.75,1.0], ["0.25","0.5","0.75","1.0"], color="white", size=8)
    plt.ylim(0,1)
    plt.title("Patient vs Diabetes Risk Group Feature Profile", size=14, y=1.1, color='white')
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    st.pyplot(fig)

    st.write("---")

     # --- Feature Histograms with Input Value Labels ---
    st.subheader("📊 Feature Distribution Comparison")
    for feature, value in zip(features, user_values):
        fig_hist, ax_hist = plt.subplots(figsize=(6,3))
        sns.histplot(df[feature], bins=30, kde=True, color="skyblue", ax=ax_hist) # type: ignore
        ax_hist.axvline(x=value, color='red', linestyle='--', linewidth=2, label="Your Input")
        ymax = ax_hist.get_ylim()[1]
        ax_hist.text(value, ymax*0.9, f'{value:.2f}', color='red', rotation=90, ha='center', va='top')
        ax_hist.set_title(f"{feature} Distribution", color='white')
        ax_hist.tick_params(colors='white')
        for label in ax_hist.get_xticklabels() + ax_hist.get_yticklabels():
            label.set_color('white')

        for spine in ax_hist.spines.values():
            spine.set_color('white')

        ax_hist.grid(True, color='gray', linestyle='--', linewidth=0.5, alpha=0.5)
        ax_hist.set_axisbelow(True)
        ax_hist.legend()
        st.pyplot(fig_hist)

    # --- Download Results ---
    user_df = pd.DataFrame([user_values], columns=features)
    user_df['Prediction'] = prediction
    user_df['Probability'] = prob
    st.download_button("📥 Download Result as CSV", user_df.to_csv(index=False), file_name="diabetes_prediction.csv")

# --- Footer ---
st.write("---")
st.caption(f"Built with ❤️ using Streamlit | {model_choice} | Dataset: Local CSV | Author: Manisha")
