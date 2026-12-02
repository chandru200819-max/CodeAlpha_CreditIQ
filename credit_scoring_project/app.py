
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# Load saved files
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model = joblib.load(os.path.join(BASE_DIR, "credit_scoring_model.pkl"))
scaler = joblib.load(os.path.join(BASE_DIR, "credit_scaler.pkl"))
features = joblib.load(os.path.join(BASE_DIR, "credit_features.pkl"))

# Page configuration
st.set_page_config(
    page_title="CreditIQ Dashboard",
    page_icon="💳",
    layout="wide"
)

st.markdown("""
<style>

.stApp {
    background-color: #101827;
    color: #F8FAFC;
}

[data-testid="stSidebar"] {
    background-color: #172235;
}

h1, h2, h3 {
    color: #F8FAFC;
}

.stButton > button {
    background-color: #2563EB;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 10px 20px;
    font-weight: bold;
}

.stButton > button:hover {
    background-color: #1D4ED8;
    color: white;
}

[data-testid="stForm"] {
    background-color: #172235;
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 20px;
}

</style>
""", unsafe_allow_html=True)

st.title("💳 Credit Score Prediction System")
st.sidebar.title("💳 CREDITIQ")

st.sidebar.caption("AI-Powered Credit Risk Prediction")

st.sidebar.divider()

st.sidebar.subheader("Model Information")

st.sidebar.write("Model: Logistic Regression")
st.sidebar.write("Test Accuracy: 77.5%")
st.sidebar.write("Dataset: German Credit")

st.sidebar.divider()

st.sidebar.info(
    "This project is an educational ML demonstration."
)
st.markdown("## Credit Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Test Accuracy", "77.5%")

with col2:
    st.metric("Dataset Records", "1,000")

with col3:
    st.metric("Model", "Logistic Regression")

st.divider()
st.write("Machine Learning Based Credit Risk Assessment")

st.success("ML Model Loaded Successfully!")

st.divider()

st.header("Applicant Information")

# Create input form
with st.form("credit_form"):

    st.subheader("Personal and Financial Details")

    col1, col2 = st.columns(2)

    with col1:
        Attribute1 = st.selectbox(
            "Checking Account Status",
            ["A11", "A12", "A13", "A14"]
        )

        Attribute2 = st.number_input(
            "Credit Duration (Months)",
            min_value=1,
            value=12
        )

        Attribute3 = st.selectbox(
            "Credit History",
            ["A30", "A31", "A32", "A33", "A34"]
        )

        Attribute4 = st.selectbox(
            "Purpose of Credit",
            ["A40", "A41", "A42", "A43", "A44",
             "A45", "A46", "A48", "A49", "A410"]
        )

        Attribute5 = st.number_input(
            "Credit Amount",
            min_value=1,
            value=2000
        )

        Attribute6 = st.selectbox(
            "Savings Account Status",
            ["A61", "A62", "A63", "A64", "A65"]
        )

        Attribute7 = st.selectbox(
            "Employment Status",
            ["A71", "A72", "A73", "A74", "A75"]
        )

        Attribute8 = st.number_input(
            "Installment Rate",
            min_value=1,
            max_value=4,
            value=2
        )

        Attribute9 = st.selectbox(
            "Personal Status",
            ["A91", "A92", "A93", "A94"]
        )

        Attribute10 = st.selectbox(
            "Other Debtors",
            ["A101", "A102", "A103"]
        )

    with col2:
        Attribute11 = st.number_input(
            "Existing Credits",
            min_value=1,
            value=1
        )

        Attribute12 = st.selectbox(
            "Housing Status",
            ["A121", "A122", "A123", "A124"]
        )

        Attribute13 = st.number_input(
            "Age",
            min_value=18,
            value=25
        )

        Attribute14 = st.selectbox(
            "Other Installment Plans",
            ["A141", "A142", "A143"]
        )

        Attribute15 = st.selectbox(
            "Housing Type",
            ["A151", "A152", "A153"]
        )

        Attribute16 = st.number_input(
            "Existing Credits at This Bank",
            min_value=1,
            value=1
        )

        Attribute17 = st.selectbox(
            "Job Type",
            ["A171", "A172", "A173", "A174"]
        )

        Attribute18 = st.number_input(
            "Number of Dependents",
            min_value=1,
            value=1
        )

        Attribute19 = st.selectbox(
            "Telephone",
            ["A191", "A192"]
        )

        Attribute20 = st.selectbox(
            "Foreign Worker",
            ["A201", "A202"]
        )

    submit = st.form_submit_button(
        "Predict Credit Risk",
        use_container_width=True
    )

# Prediction
if submit:

    input_data = pd.DataFrame([{
        "Attribute1": Attribute1,
        "Attribute2": Attribute2,
        "Attribute3": Attribute3,
        "Attribute4": Attribute4,
        "Attribute5": Attribute5,
        "Attribute6": Attribute6,
        "Attribute7": Attribute7,
        "Attribute8": Attribute8,
        "Attribute9": Attribute9,
        "Attribute10": Attribute10,
        "Attribute11": Attribute11,
        "Attribute12": Attribute12,
        "Attribute13": Attribute13,
        "Attribute14": Attribute14,
        "Attribute15": Attribute15,
        "Attribute16": Attribute16,
        "Attribute17": Attribute17,
        "Attribute18": Attribute18,
        "Attribute19": Attribute19,
        "Attribute20": Attribute20
    }])

    # Convert categorical data into numerical features
    encoded_data = pd.get_dummies(input_data, dtype=int)

    # Match the exact training feature columns
    encoded_data = encoded_data.reindex(
        columns=features,
        fill_value=0
    )

    # Apply the saved scaler
    scaled_data = scaler.transform(encoded_data)

    # Predict credit risk
    prediction = model.predict(scaled_data)[0]

    probability = model.predict_proba(scaled_data)[0][1]

    st.divider()
    st.header("Prediction Result")

    if prediction == 0:
        st.success("Good Credit Risk")
    else:
        st.error("Bad Credit Risk")

    st.write(
        f"Model estimated bad-risk probability: {probability * 100:.2f}%"
    )

    st.caption(
        "Educational demonstration only. This prediction is not "
        "a real lending decision or a guarantee of creditworthiness."
    )
