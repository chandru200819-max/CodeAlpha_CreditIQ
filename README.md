# CreditIQ – AI-Powered Credit Risk Prediction

CreditIQ is a Machine Learning-based credit risk prediction application built using Python and Streamlit. It analyzes applicant information and predicts whether an applicant belongs to the Good Risk or Bad Risk category.

## Live Demo

**Live Website:** [Add your Streamlit website URL here]

## Project Overview

CreditIQ demonstrates how Machine Learning can support credit risk analysis by predicting credit risk based on applicant attributes.

The application includes an interactive dashboard where users can enter applicant details and view the prediction result with its probability.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Joblib
- Matplotlib
- Seaborn

## Machine Learning Model

- Algorithm: Logistic Regression
- Dataset: UCI Statlog German Credit Dataset
- Dataset size: 1,000 records
- Features: 20 original attributes
- Test accuracy: 77.5%

## Features

- Interactive Streamlit dashboard
- Credit risk prediction
- Good Risk / Bad Risk classification
- Prediction probability display
- Dark-themed user interface
- Pre-trained machine learning model

## Project Files

- `app.py` – Streamlit application
- `credit_scoring_model.pkl` – Trained ML model
- `credit_scaler.pkl` – Feature scaling object
- `credit_features.pkl` – Model feature information
- `requirements.txt` – Required Python libraries

## Run Locally

1. Clone the repository:

   `git clone https://github.com/chandru200819-max/CreditIQ.git`

2. Open the project folder:

   `cd CreditIQ`

3. Install dependencies:

   `pip install -r requirements.txt`

4. Run the application:

   `streamlit run app.py`

## Learning Outcomes

- Data preprocessing
- Feature encoding
- Machine Learning model training
- Model evaluation
- Model serialization using Joblib
- Building interactive dashboards using Streamlit
- Deploying ML applications

## Disclaimer

CreditIQ is an educational machine learning project. It is not a validated financial tool and should not be used to make actual lending or credit approval decisions. Its predictions are based on a benchmark dataset and have not undergone production or fairness validation.

## Author

AI & Machine Learning Engineering Student

**GitHub:** https://github.com/chandru200819-max
