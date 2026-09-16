import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)
import seaborn as sns
import matplotlib.pyplot as plt


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AI Intrusion Detection System",
    layout="wide"
)

st.title("AI-Powered Intrusion Detection System")

st.markdown(
    """
    Upload a network traffic dataset, preprocess the data and train
    a machine-learning model to identify potentially malicious traffic.
    """
)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "df" not in st.session_state:
    st.session_state.df = None

if "processed_df" not in st.session_state:
    st.session_state.processed_df = None

if "model" not in st.session_state:
    st.session_state.model = None


# --------------------------------------------------
# DATASET UPLOAD
# --------------------------------------------------

st.header("1. Upload Dataset")

uploaded_file = st.file_uploader(
    "Upload a CSV network traffic dataset",
    type=["csv"]
)

if uploaded_file is not None:

    try:
        df = pd.read_csv(uploaded_file)

        if df.empty:
            st.error("The uploaded CSV file is empty.")
            st.stop()

        st.session_state.df = df

        st.success("Dataset uploaded successfully.")

        st.subheader("Dataset Preview")
        st.dataframe(df.head())

        col1, col2, col3 = st.columns(3)

        col1.metric("Rows", df.shape[0])
        col2.metric("Columns", df.shape[1])
        col3.metric("Missing Values", int(df.isnull().sum().sum()))

    except Exception as error:
        st.error(f"Unable to read the CSV file: {error}")
        st.stop()


# --------------------------------------------------
# TARGET SELECTION
# --------------------------------------------------

if st.session_state.df is not None:

    st.header("2. Select Target")

    df = st.session_state.df

    target_column = st.selectbox(
        "Select the column containing the traffic classification label:",
        options=df.columns,
        index=len(df.columns) - 1
    )

    st.info(f"Selected target column: {target_column}")


# --------------------------------------------------
# PREPROCESSING
# --------------------------------------------------

if st.session_state.df is not None:

    st.header("3. Preprocess Dataset")

    if st.button("Run Preprocessing"):

        df = st.session_state.df.copy()

        original_rows = len(df)

        # Remove rows containing missing values
        df = df.dropna()

        removed_rows = original_rows - len(df)

        # Encode categorical feature columns
        categorical_columns = df.select_dtypes(
            include=["object", "category"]
        ).columns.tolist()

        for column in categorical_columns:
            df[column] = pd.factorize(df[column])[0]

        st.session_state.processed_df = df

        st.success("Preprocessing completed successfully.")

        st.write(f"Rows removed due to missing values: {removed_rows}")

        if categorical_columns:
            st.write(
                "Encoded categorical columns:",
                ", ".join(categorical_columns)
            )
        else:
            st.write("No categorical columns required encoding.")

        st.subheader("Processed Dataset Preview")
        st.dataframe(df.head())


# --------------------------------------------------
# MODEL TRAINING
# --------------------------------------------------

if st.session_state.processed_df is not None:

    st.header("4. Train Intrusion Detection Model")

    if st.button("Train Random Forest Model"):

        df = st.session_state.processed_df.copy()

        if target_column not in df.columns:
            st.error("The selected target column is not available.")
            st.stop()

        X = df.drop(columns=[target_column])
        y = df[target_column]

        # Ensure feature values are numeric
        X = X.apply(
            pd.to_numeric,
            errors="coerce"
        ).fillna(0)

        # Validate target
        if y.nunique() < 2:
            st.error(
                "The target column must contain at least two classes."
            )
            st.stop()

        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=0.2,
                random_state=42,
                stratify=y
            )

        except ValueError as error:
            st.error(
                "The dataset could not be split using stratified "
                f"sampling: {error}"
            )
            st.stop()

        model = RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        )

        model.fit(X_train, y_train)

        st.session_state.model = model

        y_pred = model.predict(X_test)

        accuracy = accuracy_score(y_test, y_pred)

        st.success("Model trained successfully.")

        st.metric(
            "Test Accuracy",
            f"{accuracy:.2%}"
        )

        st.caption(
            "Accuracy should be interpreted alongside precision, "
            "recall, F1-score and the confusion matrix."
        )


        # --------------------------------------------------
        # CONFUSION MATRIX
        # --------------------------------------------------

        st.subheader("Confusion Matrix")

        labels = sorted(y_test.unique())

        cm = confusion_matrix(
            y_test,
            y_pred,
            labels=labels
        )

        fig, ax = plt.subplots(figsize=(6, 4))

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=labels,
            yticklabels=labels,
            ax=ax
        )

        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("Actual Label")
        ax.set_title("Confusion Matrix")

        st.pyplot(fig)

        plt.close(fig)


        # --------------------------------------------------
        # CLASSIFICATION REPORT
        # --------------------------------------------------

        st.subheader("Threat Classification Report")

        report = classification_report(
            y_test,
            y_pred,
            output_dict=True,
            zero_division=0
        )

        report_df = pd.DataFrame(report).transpose()

        st.dataframe(
            report_df.style.format(precision=4)
        )


        # --------------------------------------------------
        # DOWNLOAD REPORT
        # --------------------------------------------------

        csv = report_df.to_csv().encode("utf-8")

        st.download_button(
            label="Download Classification Report",
            data=csv,
            file_name="threat_classification_report.csv",
            mime="text/csv"
        )
