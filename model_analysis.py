
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# ==========================================
# 1. LOAD DATA AND SAVED MODEL
# ==========================================

data = pd.read_csv("data/Telco-Customer-Churn.csv")

data["TotalCharges"] = pd.to_numeric(
    data["TotalCharges"], errors="coerce"
)

X = data.drop(columns=["Churn", "customerID"])
y = data["Churn"].map({"No": 0, "Yes": 1})

model = joblib.load("best_churn_model.pkl")

print("Model loaded successfully!")

# Recreate the same test split used during training
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# ==========================================
# 2. GET PREDICTION PROBABILITIES
# ==========================================

probabilities = model.predict_proba(X_test)[:, 1]

print("\nROC-AUC:", round(
    roc_auc_score(y_test, probabilities), 4
))

# ==========================================
# 3. FEATURE IMPORTANCE
# ==========================================

preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]

feature_names = preprocessor.get_feature_names_out()
importance_values = classifier.feature_importances_

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance_values
})

importance_df = importance_df.sort_values(
    by="Importance", ascending=False
)

print("\n========== TOP 15 IMPORTANT FEATURES ==========")
print(importance_df.head(15).to_string(index=False))

# Plot top 15 features
top_features = importance_df.head(15).sort_values(
    by="Importance"
)

plt.figure(figsize=(10, 7))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.title("Top 15 Features Influencing Churn Predictions")
plt.xlabel("Feature Importance")
plt.ylabel("Customer Features")
plt.tight_layout()

plt.savefig("screenshots/feature_importance.png")
plt.close()

print("\nFeature importance chart saved!")

# ==========================================
# 4. ROC CURVE
# ==========================================

fpr, tpr, thresholds = roc_curve(
    y_test, probabilities
)

auc_score = roc_auc_score(y_test, probabilities)

plt.figure(figsize=(8, 6))

plt.plot(
    fpr,
    tpr,
    label=f"Random Forest (AUC = {auc_score:.3f})"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random baseline"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Customer Churn Prediction")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig("screenshots/roc_curve.png")
plt.close()

print("ROC curve saved!")

# ==========================================
# 5. THRESHOLD ANALYSIS
# ==========================================

thresholds_to_test = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]

threshold_results = []

for threshold in thresholds_to_test:

    predictions = (
        probabilities >= threshold
    ).astype(int)

    threshold_results.append({
        "Threshold": threshold,
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, predictions, zero_division=0
        )
    })

threshold_df = pd.DataFrame(threshold_results)

print("\n========== THRESHOLD ANALYSIS ==========")
print(threshold_df.to_string(index=False))

threshold_df.to_csv(
    "threshold_analysis.csv", index=False
)

# ==========================================
# 6. CONFUSION MATRIX AT DEFAULT THRESHOLD
# ==========================================

default_predictions = (
    probabilities >= 0.50
).astype(int)

ConfusionMatrixDisplay.from_predictions(
    y_test,
    default_predictions,
    display_labels=["Retained", "Churned"],
    cmap="Blues"
)

plt.title("Churn Confusion Matrix - Threshold 0.50")
plt.tight_layout()

plt.savefig("screenshots/final_confusion_matrix.png")
plt.close()

# ==========================================
# 7. SAVE FEATURE IMPORTANCE
# ==========================================

importance_df.to_csv(
    "feature_importance.csv", index=False
)

print("\n================================")
print("MODEL ANALYSIS COMPLETED!")
print("================================")
