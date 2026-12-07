# Credit Risk Assessment Using Machine Learning & SHAP

An explainable machine learning application that evaluates loan default risk using applicant financial information. The system uses an XGBoost-based classification pipeline, SHAP for model interpretability, and a FastAPI backend to generate real-time credit risk predictions through a web interface.

## Overview

Assessing credit risk is an important part of lending decisions. Traditional machine learning models can predict whether a borrower is likely to default, but understanding why a model makes a particular prediction is equally important.

This project aims to build a credit risk assessment system that:

- Predicts the probability of loan default based on applicant and loan-related information.
- Compares machine learning models for credit risk classification.
- Uses SHAP (SHapley Additive exPlanations) to understand feature contributions.
- Optimizes the classification threshold using model evaluation.
- Exposes the trained model through a FastAPI REST API.
- Provides a web interface for submitting loan applications and viewing risk predictions.

## Key Features

- **Credit Risk Prediction:** Estimates the probability of a loan applicant defaulting.
- **Machine Learning Pipeline:** Uses preprocessing and classification pipelines for structured financial data.
- **Model Evaluation:** Evaluates models using accuracy, precision, recall, F1-score, confusion matrices, and precision-recall curves.
- **SHAP Explainability:** Provides global and local explanations of model predictions.
- **Threshold Optimization:** Uses a classification threshold to convert predicted probabilities into risk categories.
- **REST API:** FastAPI-powered prediction endpoint.
- **Web Interface:** Allows users to enter applicant details and receive credit risk results.
- **Model Persistence:** Stores the trained model and optimized threshold using Joblib.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Analysis | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn, XGBoost |
| Model Explainability | SHAP |
| Backend | FastAPI |
| Data Validation | Pydantic |
| Model Serialization | Joblib |
| Server | Uvicorn |
| Deployment | Render |

## Dataset

The project uses a credit risk dataset containing **32,581 loan application records**.

The dataset includes applicant information, loan characteristics, and historical credit information.

### Input Features

| Feature | Description |
|---|---|
| `person_age` | Applicant's age |
| `person_income` | Applicant's annual income |
| `person_home_ownership` | Home ownership status |
| `person_emp_length` | Employment length in years |
| `loan_intent` | Purpose of the loan |
| `loan_grade` | Assigned loan grade |
| `loan_amnt` | Requested loan amount |
| `loan_int_rate` | Loan interest rate |
| `loan_percent_income` | Loan amount as a proportion of income |
| `cb_person_default_on_file` | Previous default history |
| `cb_person_cred_hist_length` | Length of credit history |

**Target Variable:** `loan_status`

- `0` – No loan default
- `1` – Loan default

## Machine Learning Workflow

The model development process follows these stages:

1. **Data Loading:** Import the credit risk dataset using Pandas.
2. **Exploratory Data Analysis:** Analyze distributions, missing values, target balance, and relationships between features.
3. **Data Preprocessing:** Handle missing values and prepare numerical and categorical features for machine learning.
4. **Model Development:** Develop and compare Logistic Regression and XGBoost classification models.
5. **Model Evaluation:** Evaluate performance using classification metrics, confusion matrices, and precision-recall analysis.
6. **Threshold Optimization:** Select a classification threshold based on F1-score optimization.
7. **Model Explainability:** Apply SHAP TreeExplainer to understand global feature importance and individual prediction contributions.
8. **Model Saving:** Serialize the trained model and classification threshold using Joblib.
9. **Deployment:** Integrate the saved model with FastAPI and serve predictions through a web application.

## Explainable AI with SHAP

One of the main objectives of this project is to make credit risk predictions more interpretable.

SHAP helps explain how individual features contribute to the model's output.

The project uses `shap.TreeExplainer` with the trained XGBoost classifier.

Two types of explanations are explored:

- **Global Explainability:** Understand which features have the greatest overall influence on model predictions using SHAP summary plots.
- **Local Explainability:** Understand how individual applicant features contribute to a particular prediction using SHAP values.

This helps make machine learning predictions easier to interpret instead of treating the model as a black box.

## Project Structure

```text
Credit-Risk-Assesment-using-SHAP/
│
├── static/                    # Frontend application files
│
├── Credit_Risk.ipynb          # Data analysis, training and SHAP
│
├── main.py                    # FastAPI application
│
├── credit_risk_dataset.csv    # Credit risk dataset
│
├── credit_risk_model.pkl      # Trained ML model
│
├── best_threshold.pkl         # Optimized classification threshold
│
├── requirements.txt           # Python dependencies
│
├── runtime.txt                # Python runtime configuration
│
├── render.yaml                # Render deployment configuration
│
└── .gitignore
```

## Getting Started

Follow these steps to run the project locally.

### 1. Clone the Repository

```bash
git clone https://github.com/Dhiraj182005/Credit-Risk-Assesment-using-SHAP.git
```

### 2. Navigate to the Project Directory

```bash
cd Credit-Risk-Assesment-using-SHAP
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows**

```bash
venv\Scripts\activate
```

**Linux / macOS**

```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Application

```bash
uvicorn main:app --reload
```

The application will be available at:

```text
http://127.0.0.1:8000
```

### 6. Access API Documentation

FastAPI automatically generates interactive API documentation.

```text
http://127.0.0.1:8000/docs
```

**Note:** The trained model and threshold files (`credit_risk_model.pkl` and `best_threshold.pkl`) must be present in the project directory before starting the backend.

## API Documentation

### Predict Credit Risk

**Endpoint:**

```http
POST /predict
```

**Request Body:**

```json
{
  "person_age": 25,
  "person_income": 60000,
  "person_home_ownership": "RENT",
  "person_emp_length": 3.0,
  "loan_intent": "EDUCATION",
  "loan_grade": "B",
  "loan_amnt": 10000,
  "loan_int_rate": 10.5,
  "loan_percent_income": 0.17,
  "cb_person_default_on_file": "N",
  "cb_person_cred_hist_length": 4
}
```

**Response:**

```json
{
  "default_probability": 0.12,
  "default_prediction": 0,
  "threshold": 0.35,
  "Result": "Low Risk"
}
```

*The response values above are illustrative, not actual model output.*

### Response Parameters

| Parameter | Description |
|---|---|
| `default_probability` | Predicted probability of loan default |
| `default_prediction` | Binary classification (0 or 1) |
| `threshold` | Classification threshold used |
| `Result` | Risk category: Low Risk or High Risk |

## Model Artifacts

The repository contains two serialized files:

- `credit_risk_model.pkl` – Stores the trained machine learning pipeline.
- `best_threshold.pkl` – Stores the selected classification threshold.

These files allow the API to load the trained model and generate predictions without retraining it every time the application starts.

## Deployment

The project includes a `render.yaml` configuration for deployment on Render.

The configured deployment uses:

- Python runtime
- Dependency installation through `requirements.txt`
- Uvicorn as the application server
- Automatic deployment from the connected GitHub repository

## Future Improvements

- Integrate SHAP-based individual prediction explanations directly into the web interface.
- Add more advanced model evaluation and hyperparameter optimization.
- Improve prediction transparency with feature contribution visualizations.
- Add applicant prediction history and downloadable assessment reports.
- Introduce additional fairness and bias evaluation across applicant groups.
- Improve input validation and model monitoring.

## Disclaimer

This project is developed for educational and demonstration purposes. Its predictions should not be treated as actual loan approval or rejection decisions.

Real-world credit risk systems require extensive validation, fairness testing, regulatory compliance, and assessment using representative financial data.

## Author

**Dhiraj Minche**

- GitHub: [@Dhiraj182005](https://github.com/Dhiraj182005)
- Portfolio: [dhirajminche.in](https://dhirajminche.in)
- LinkedIn: [Dhiraj Minche](https://www.linkedin.com/in/dhirajminche/)

---

If you find this project useful, consider giving the repository a ⭐ on GitHub.
