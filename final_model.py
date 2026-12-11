
import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    ConfusionMatrixDisplay,
    confusion_matrix
)

# --------------------------------------------------
# 1. CREATE OUTPUT DIRECTORIES
# --------------------------------------------------

os.makedirs("screenshots", exist_ok=True)
os.makedirs("models", exist_ok=True)

# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------

data = pd.read_csv("data/Telco-Customer-Churn.csv")

print("Dataset loaded:", data.shape)

# --------------------------------------------------
# 3. DATA CLEANING
# --------------------------------------------------

data["TotalCharges"] = pd.to_numeric(
    data["TotalCharges"],
    errors="coerce"
)

# Prepare features and target
X = data.drop(columns=["Churn", "customerID"])
y = data["Churn"].map({"No": 0, "Yes": 1})

# --------------------------------------------------
# 4. IDENTIFY FEATURE TYPES
# --------------------------------------------------

numeric_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "bool"]
).columns.tolist()

print("\nNumeric features:", numeric_features)
print("Categorical features:", categorical_features)

# --------------------------------------------------
# 5. PREPROCESSING PIPELINES
# --------------------------------------------------

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# --------------------------------------------------
# 6. THREE-WAY DATA SPLIT
# --------------------------------------------------

# First: reserve 20% for final testing
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Second: divide remaining 80% into 60% training and 20% validation
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val,
    y_train_val,
    test_size=0.25,
    random_state=42,
    stratify=y_train_val
)

print("\n========== DATA SPLIT ==========")
print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Testing records:", len(X_test))

# --------------------------------------------------
# 7. DEFINE MODELS
# --------------------------------------------------

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_split=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
}

trained_models = {}
validation_results = {}

# --------------------------------------------------
# 8. TRAIN AND COMPARE USING VALIDATION DATA
# --------------------------------------------------

for name, classifier in models.items():

    print(f"\nTraining {name}...")

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)

    val_predictions = pipeline.predict(X_val)
    val_probabilities = pipeline.predict_proba(X_val)[:, 1]

    metrics = {
        "Model": name,
        "Accuracy": accuracy_score(y_val, val_predictions),
        "Precision": precision_score(
            y_val, val_predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_val, val_predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_val, val_predictions, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_val, val_probabilities)
    }

    validation_results[name] = metrics
    trained_models[name] = pipeline

# --------------------------------------------------
# 9. MODEL COMPARISON
# --------------------------------------------------

comparison = pd.DataFrame(
    list(validation_results.values())
)

comparison = comparison.sort_values(
    by="F1 Score",
    ascending=False
)

print("\n========== VALIDATION MODEL COMPARISON ==========")
print(comparison.to_string(index=False))

comparison.to_csv(
    "model_comparison.csv",
    index=False
)

# Select the model with the highest validation F1
best_model_name = comparison.iloc[0]["Model"]
best_model = trained_models[best_model_name]

print("\nSelected model:", best_model_name)

# --------------------------------------------------
# 10. THRESHOLD TUNING USING VALIDATION DATA
# --------------------------------------------------

val_probabilities = best_model.predict_proba(X_val)[:, 1]

threshold_results = []

for threshold in np.arange(0.20, 0.81, 0.01):

    predictions = (
        val_probabilities >= threshold
    ).astype(int)

    threshold_results.append({
        "Threshold": round(float(threshold), 2),
        "Precision": precision_score(
            y_val, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_val, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_val, predictions, zero_division=0
        )
    })

threshold_df = pd.DataFrame(threshold_results)

threshold_df.to_csv(
    "validation_threshold_analysis.csv",
    index=False
)

best_threshold_row = threshold_df.loc[
    threshold_df["F1 Score"].idxmax()
]

best_threshold = float(
    best_threshold_row["Threshold"]
)

print("\n========== THRESHOLD SELECTION ==========")
print("Selected threshold:", best_threshold)
print("Validation F1:", round(
    float(best_threshold_row["F1 Score"]), 4
))

# --------------------------------------------------
# 11. FINAL EVALUATION ON UNSEEN TEST DATA
# --------------------------------------------------

test_probabilities = best_model.predict_proba(X_test)[:, 1]

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

test_metrics = {
    "Selected Model": best_model_name,
    "Selected Threshold": best_threshold,
    "Accuracy": accuracy_score(y_test, test_predictions),
    "Precision": precision_score(
        y_test, test_predictions, zero_division=0
    ),
    "Recall": recall_score(
        y_test, test_predictions, zero_division=0
    ),
    "F1 Score": f1_score(
        y_test, test_predictions, zero_division=0
    ),
    "ROC-AUC": roc_auc_score(y_test, test_probabilities)
}

print("\n========== FINAL TEST RESULTS ==========")

for metric, value in test_metrics.items():
    if isinstance(value, (float, np.floating)):
        print(f"{metric}: {value:.4f}")
    else:
        print(f"{metric}: {value}")

print("\nClassification Report:")
print(classification_report(
    y_test,
    test_predictions,
    target_names=["Retained", "Churned"],
    zero_division=0
))

# --------------------------------------------------
# 12. SAVE FINAL TEST METRICS
# --------------------------------------------------

with open("model_evaluation.json", "w") as file:
    json.dump(test_metrics, file, indent=4)

# --------------------------------------------------
# 13. SAVE TEST PREDICTIONS
# --------------------------------------------------

test_output = pd.DataFrame({
    "Actual_Churn": y_test.to_numpy(),
    "Churn_Probability": test_probabilities,
    "Predicted_Churn": test_predictions
})

test_output.to_csv(
    "test_evaluation.csv",
    index=False
)

# --------------------------------------------------
# 14. SAVE CONFUSION MATRIX
# --------------------------------------------------

ConfusionMatrixDisplay.from_predictions(
    y_test,
    test_predictions,
    display_labels=["Retained", "Churned"],
    cmap="Blues"
)

plt.title("Final Model - Test Confusion Matrix")
plt.tight_layout()

plt.savefig(
    "screenshots/final_test_confusion_matrix.png"
)

plt.close()

# --------------------------------------------------
# 15. SAVE BEST MODEL
# --------------------------------------------------

joblib.dump(
    best_model,
    "best_churn_model.pkl"
)

print("\nBest model saved: best_churn_model.pkl")
print("Model comparison saved: model_comparison.csv")
print("Threshold analysis saved: validation_threshold_analysis.csv")
print("Test metrics saved: model_evaluation.json")
print("Test predictions saved: test_evaluation.csv")

print("\n========== MODEL TRAINING COMPLETED ==========")
