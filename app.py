import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt

st.set_page_config(page_title="AI Intrusion Detection System", layout="wide")

st.title("AI-powered Intrusion Detection System")
st.markdown("Upload network traffic data and analyse threats using machine learning.")

# -------------------------
# SESSION STATE
# -------------------------
if "df" not in st.session_state:
    st.session_state.df = None

if "model" not in st.session_state:
    st.session_state.model = None

if "processed_df" not in st.session_state:
    st.session_state.processed_df = None    

# -------------------------
# UPLOAD DATA
# -------------------------
uploaded_file = st.file_uploader("Upload CSV Dataset", type=["csv"])

if uploaded_file:
    st.session_state.df = pd.read_csv(uploaded_file)
    st.subheader("Dataset Preview")
    st.write(st.session_state.df.head())
    st.write("Shape:", st.session_state.df.shape)

# -------------------------
# PREPROCESSING
# -------------------------
if st.session_state.df is not None:

    st.subheader("Preprocessing")

    if st.button("Run Preprocessing"):

        df = st.session_state.df.copy()
        df = df.dropna()

        # Encode categorical columns
        for col in df.columns:
            if df[col].dtype == "object":
                df[col] = pd.factorize(df[col])[0]

        st.session_state.processed_df = df 

        st.success("Data cleaned and encoded successfully!")
        st.write(df.head())

if st.session_state.processed_df is not None:
    st.subheader("Processed Dataset")
    st.write(st.session_state.processed_df.head())
# -------------------------
# TRAIN MODEL
# -------------------------
if st.session_state.df is not None:

    st.subheader("Model Training")

    if st.button("Train Model"):

        if st.session_state.processed_df is None:
            st.warning("Please run preprocessing first.")
            st.stop()
    
        df = st.session_state.processed_df.copy()

        # Encode safety (again)
        for col in df.columns:
            if df[col].dtype == "object":
                df[col] = pd.factorize(df[col])[0]

        X = df.iloc[:, :-1]
        y = df.iloc[:, -1]

        X = X.apply(pd.to_numeric, errors="coerce").fillna(0)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)

        st.success("Model trained successfully!")
        st.write(f"### Accuracy: {acc:.4f}")

        # -------------------------
        # CONFUSION MATRIX
        # -------------------------
        st.subheader("Confusion Matrix")

        cm = confusion_matrix(y_test, y_pred)

        fig, ax = plt.subplots(figsize=(6,4))
        sns.heatmap(
            cm, 
            annot=True, 
            fmt="d", 
            ax=ax,
            cmap="Blues",
            annot_kws={"size": 14},
            cbar=True
            )
        #Axis labels

        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("Actual Label")

        #Class labels
        ax.set_xticklabels(["Normal", "Malicious"])
        ax.set_yticklabels(["Normal", "Malicious"], rotation=0)
        
        ax.set_title("Confusion Matrix")

        st.pyplot(fig)

        # -------------------------
        # CLASSIFICATION REPORT
        # -------------------------
        st.subheader("Threat Analysis Report")

        report = classification_report(y_test, y_pred, output_dict=True)
        report_df = pd.DataFrame(report).transpose()

        st.dataframe(report_df)

        csv = report_df.to_csv().encode("utf-8")

        st.download_button(
            "Download Report",
            data=csv,
            file_name="threat_report.csv",
            mime="text/csv"
        )
