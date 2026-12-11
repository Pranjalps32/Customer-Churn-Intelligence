# Customer Churn Intelligence

An end-to-end Machine Learning project that predicts customer churn, analyses customer behaviour, and translates model findings into actionable business recommendations.

## Project Overview

Customer churn is a major challenge for subscription-based businesses. Identifying customers who are likely to leave can help organisations improve retention strategies and customer experience.

**Customer Churn Intelligence** uses machine learning to estimate customer churn probability and provides an interactive Streamlit dashboard for exploring predictions, understanding model performance, and identifying potential churn drivers.

## Key Features

- Exploratory Data Analysis (EDA)
- Data cleaning and preprocessing
- Logistic Regression and Random Forest model comparison
- Three-way training, validation, and testing strategy
- Validation-based prediction threshold selection
- Individual customer churn prediction
- Bulk prediction through CSV upload
- Downloadable prediction results
- Feature importance and coefficient analysis
- Business recommendations and customer risk categorisation
- Interactive Streamlit dashboard

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Analysis | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Visualisation | Matplotlib, Seaborn |
| Model Persistence | Joblib |
| Dashboard | Streamlit |

## Dataset

The project uses the IBM Telco Customer Churn dataset.

- Total records: 7,043
- Target variable: `Churn`
- Target classes: Yes and No
- Customer attributes include tenure, contract type, internet service, payment method and monthly charges.

Dataset source: [IBM Telco Customer Churn Dataset](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv)

## Machine Learning Workflow

1. Load and inspect the dataset.
2. Clean and transform numerical and categorical features.
3. Handle missing values using imputation.
4. Scale numerical features and encode categorical features.
5. Split the dataset into training (60%), validation (20%) and testing (20%) sets.
6. Train Logistic Regression and Random Forest classifiers.
7. Compare models using validation metrics.
8. Select the prediction threshold using validation data.
9. Evaluate the selected model on the untouched test set.
10. Save the trained model and evaluation results.

### Model Evaluation

The selected model is Logistic Regression.

| Metric | Test Performance |
|---|---:|
| Accuracy | 76.72% |
| Precision | 54.79% |
| Recall | 70.32% |
| F1 Score | 61.59% |
| ROC-AUC | 84.26% |

- Selected prediction threshold: 0.61
- Independent test records: 1,409

The threshold was selected using validation data, and final performance was measured on the separate test set.

### Understanding the Results

- **Accuracy:** 76.72% of test predictions were correct.
- **Precision:** 54.79% of customers predicted to churn actually churned.
- **Recall:** The model identified 70.32% of actual churners.
- **F1 Score:** 61.59%, balancing precision and recall.
- **ROC-AUC:** 84.26%, indicating good discrimination between churned and retained customers.

## Feature Analysis

The Logistic Regression model identified several influential features.

Features associated with higher predicted churn:
- Month-to-month contracts
- Fiber optic internet service
- Total charges
- Electronic check payment method

Features associated with lower predicted churn:
- Longer customer tenure
- Two-year contracts
- DSL internet service

These are model-derived associations, not proof of causation. Correlated features may influence coefficient values and interpretation.

## Business Recommendations

The dashboard translates model findings into practical retention ideas:

1. Early customer engagement programmes.
2. Retention incentives and contract options.
3. Investigation of fiber optic customer experience.
4. Review of payment experience and payment friction.
5. Pricing and perceived-value analysis.

These strategies should be tested and measured before being treated as proven interventions.

## Project Structure

```text
customer-churn-prediction/
│
├── data/
│   └── Telco-Customer-Churn.csv
│
├── screenshots/
│   ├── eda_overview.png
│   ├── feature_importance.png
│   ├── final_test_confusion_matrix.png
│   └── roc_curve.png
│
├── models/
│
├── app.py
├── main.py
├── final_model.py
├── model_analysis.py
├── feature_importance.py
│
├── best_churn_model.pkl
├── feature_importance.csv
├── model_comparison.csv
├── model_evaluation.json
├── test_evaluation.csv
├── validation_threshold_analysis.csv
│
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd customer-churn-prediction
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the dashboard

```bash
streamlit run app.py
```

The dashboard will open in your browser.

### Reproducing the Model

To retrain the model and regenerate evaluation files:

```bash
python final_model.py
```

To regenerate feature analysis:

```bash
python feature_importance.py
```

## Limitations

- The model is trained on a specific telecommunications dataset and may not generalise to other industries.
- Model associations do not establish causal relationships.
- The selected threshold reflects an F1-based validation objective, not a verified business cost optimisation.
- Predictions should support, not replace, business judgement.
- Retention strategies require further testing to establish their effectiveness.

## Future Improvements

- Hyperparameter tuning and cross-validation.
- Explainable AI using SHAP.
- More robust threshold selection based on business costs.
- Model monitoring and drift detection.
- Deployment through a cloud platform.
- Evaluation of retention interventions using controlled experiments.

## Author

**Pranjal Pardeshi**

MCA Student | Machine Learning and AI Enthusiast

---

*Built as an end-to-end Machine Learning portfolio project.*
