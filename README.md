<div align="center">

# 💳 Can I borrow.ai
### Intelligent Loan Underwriting & Default Risk Prediction Engine

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Flask](https://img.shields.io/badge/Flask-3.1+-000000?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.6+-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.7+-0288D1?style=for-the-badge&logo=apache-spark&logoColor=white)](https://lightgbm.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=for-the-badge)](LICENSE)

<p align="center">
  <b>A full-stack, real-time AI loan default risk platform featuring multi-model inference (Logistic Regression & LightGBM), interactive What-If sensitivity simulations, batch portfolio scoring, and explainable AI metrics.</b>
</p>

[Key Features](#-key-features) •
[Architecture](#-architecture) •
[Quick Start](#-quick-start) •
[API Reference](#-api-reference) •
[Dataset](#-dataset-overview) •
[Project Structure](#-project-structure)

---

</div>

## 🌟 Key Features

### 1. 🎯 Single Applicant Assessment & Underwriting
- **Comprehensive Risk Assessment**: Evaluates demographic, credit, and loan parameter vectors across 22 engineered features.
- **Dynamic Probability Gauge**: Visual default risk meter with risk tier classification (*Low Risk / Approved*, *Moderate Risk*, *Elevated Risk*, *Critical Risk / Declined*).
- **Financial Ratios & Metrics**: Real-time calculation of Estimated Monthly Payments, Payment-to-Income (PTI), Loan-to-Income (LTI), and Debt-to-Income (DTI).
- **Explainable AI (XAI)**: Highlights top positive financial buffers and negative risk drivers.
- **Archetype Presets & Sample Loader**: 1-click presets (*Prime Borrower*, *First-Time Homebuyer*, *Recent Graduate*, *High-Risk Subprime*) plus random record generation from the dataset.

### 2. ⚡ Real-Time "What-If" Sensitivity Simulator
- Live parametric sliders for **Income, Loan Amount, Interest Rate, Credit Score, DTI**, and **Co-Signer Guarantee**.
- Instant asynchronous delta recalculation showing exact probability shifts (e.g., `▼ 14.2% Risk Reduction`).
- Actionable underwriting guidance based on simulated risk thresholds.

### 3. 📂 Batch CSV Portfolio Scoring
- Score hundreds of loan applications concurrently via CSV drag-and-drop or 1-click dataset batches.
- Real-time portfolio summaries: Total Scored, Approved Count, Default Count, and Portfolio Default Rate.
- Filterable and searchable data table with status tags and detailed probability outputs.

### 4. 🧠 Multi-Model Architecture & Global Insights
- **Model Switcher**: Seamlessly toggle between **Logistic Regression (Standardized log-odds pipeline)** and **LightGBM (Gradient Boosted Decision Trees)**.
- **Interactive Feature Impact Chart**: Horizontal visualization of feature coefficients (odds multipliers) and split-based tree importances.
- **Dataset Context**: Training distribution metrics extracted from 255,000+ loan records.

---

## 🏗️ Architecture

```mermaid
graph TD
    User([Browser Client]) <-->|UI Interactions & Forms| Frontend[Can I borrow.ai SPA / HTML5 + CSS3 + Chart.js]
    Frontend <-->|REST API JSON / HTTP| Backend[Flask API Server - app.py]
    
    subgraph "Inference & Preprocessing Engine (predictor.py)"
        Backend --> Preprocessor[Feature Preprocessor]
        Preprocessor -->|22 Encoded Features| ModelSelector{Model Selector}
        ModelSelector -->|Default / Active| LR[Logistic Regression Pipeline]
        ModelSelector -->|Alternative| LGBM[LightGBM Classifier]
        LR --> Evaluator[Probabilities, Ratios & Drivers]
        LGBM --> Evaluator
    end
    
    Evaluator --> Backend
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.10, 3.11, or 3.12
- [uv](https://github.com/astral-sh/uv) (recommended) or standard `pip`

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/can-i-borrow-ai.git
cd can-i-borrow-ai
```

### 2. Set Up Virtual Environment & Dependencies

#### Using `uv` (Fastest):
```bash
# Create virtual environment
uv venv .venv --python 3.12

# Install dependencies
uv pip install --python .venv\Scripts\python.exe scikit-learn pandas numpy flask flask-cors lightgbm joblib
```

#### Using Standard `pip`:
```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Run the Application
```bash
python run_app.py
```
Or directly with Flask:
```bash
python app.py
```

Open your browser and navigate to:
👉 **[http://localhost:5000](http://localhost:5000)**

---

## 🧪 Running Automated Tests

Run the test suite to verify models and REST endpoints:
```bash
python -m unittest tests/test_api.py
```

---

## 📡 API Reference

### `GET /api/model-info`
Returns metadata and feature weights for the active model.
- **Query Parameter**: `model` (`logistic_regression` or `lightgbm`)
- **Sample Response**:
```json
{
  "status": "online",
  "active_model": "logistic_regression",
  "model_details": {
    "name": "Logistic Regression Classifier",
    "type": "LogisticRegression",
    "features_count": 22,
    "weights": {
      "Income": { "score": -0.8421, "impact": "Reduces Default Risk" },
      "InterestRate": { "score": 0.7312, "impact": "Increases Default Risk" }
    }
  }
}
```

### `POST /api/predict`
Calculates default probability, risk tier, and underwriting breakdown.
- **Payload**:
```json
{
  "model_type": "logistic_regression",
  "Age": 42,
  "Income": 85000,
  "LoanAmount": 35000,
  "CreditScore": 710,
  "MonthsEmployed": 64,
  "NumCreditLines": 3,
  "InterestRate": 8.5,
  "LoanTerm": 36,
  "DTIRatio": 0.28,
  "Education": "Bachelor's",
  "EmploymentType": "Full-time",
  "MaritalStatus": "Married",
  "HasMortgage": "No",
  "HasDependents": "No",
  "HasCoSigner": "No",
  "LoanPurpose": "Home"
}
```

### `POST /api/predict-batch`
Accepts a JSON array of applicants or a `.csv` multipart file upload.

### `GET /api/sample-records`
Retrieves representative records from `Loan_default.csv` for 1-click demos.

---

## 📊 Dataset Overview

The models are trained and evaluated on `Loan_default.csv` containing **255,347 loan applications**:

| Feature Name | Type | Description |
|---|---|---|
| `Age` | Numerical | Applicant age (18–75) |
| `Income` | Numerical | Annual income in USD |
| `LoanAmount` | Numerical | Requested loan principal |
| `CreditScore` | Numerical | FICO credit score (300–850) |
| `MonthsEmployed` | Numerical | Continuous employment duration |
| `NumCreditLines` | Numerical | Open revolving credit lines |
| `InterestRate` | Numerical | Annual loan interest percentage |
| `LoanTerm` | Numerical | Loan term in months (12, 24, 36, 48, 60) |
| `DTIRatio` | Numerical | Debt-to-Income ratio (0.05–0.95) |
| `Education` | Categorical | High School, Bachelor's, Master's, PhD |
| `EmploymentType` | Categorical | Full-time, Part-time, Self-employed, Unemployed |
| `MaritalStatus` | Categorical | Single, Married, Divorced |
| `HasMortgage` | Binary | Yes / No |
| `HasDependents` | Binary | Yes / No |
| `HasCoSigner` | Binary | Yes / No |
| `LoanPurpose` | Categorical | Auto, Business, Education, Home, Other |
| `Default` | Target (Binary) | 0 = Non-Default (Safe), 1 = Default (High Risk) |

---

## 📁 Project Structure

```
can-i-borrow-ai/
├── app.py                      # Flask Application Server & REST API
├── predictor.py                # ML Preprocessing, Multi-Model Inference & XAI
├── run_app.py                  # Standalone Launcher Script
├── requirements.txt            # Python Dependencies
├── feature_columns.json        # 22-Feature Sequence Definitions
├── encoding_info.json          # Ordinal & Binary Encoding Rules
├── loan_default_model.pkl      # Pre-trained LightGBM Classifier
├── logistic_regression_model.pkl# Trained Logistic Regression Pipeline
├── Loan_default.csv            # Training & Evaluation Dataset (255k rows)
├── templates/
│   └── index.html              # Modern Semantic Single-Page Application UI
├── static/
│   ├── css/
│   │   └── styles.css          # Design System, Breakpoints & Theme Tokens
│   └── js/
│       └── app.js              # State Controller, Chart.js & Sandbox Logic
└── tests/
    └── test_api.py             # Automated Test Suite (Unit & End-to-End)
```

---

## 📄 License

Distributed under the **MIT License**. See `LICENSE` for more information.

---

<div align="center">
  <sub>Built with ❤️ for AI-assisted financial underwriting.</sub>
</div>
