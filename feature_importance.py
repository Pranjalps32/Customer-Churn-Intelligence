
import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# --------------------------------------------------
# 1. CREATE OUTPUT DIRECTORY
# --------------------------------------------------

os.makedirs("screenshots", exist_ok=True)

# --------------------------------------------------
# 2. LOAD TRAINED MODEL
# --------------------------------------------------

print("Loading trained churn prediction model...")

model = joblib.load("best_churn_model.pkl")

preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]

# --------------------------------------------------
# 3. EXTRACT FEATURE NAMES
# --------------------------------------------------

feature_names = preprocessor.get_feature_names_out()

# --------------------------------------------------
# 4. EXTRACT MODEL COEFFICIENTS
# --------------------------------------------------

if hasattr(classifier, "coef_"):

    coefficients = classifier.coef_[0]

    importance_type = "Logistic Regression Coefficients"

else:

    raise ValueError(
        "The selected model does not contain Logistic Regression coefficients."
    )

# --------------------------------------------------
# 5. CREATE FEATURE IMPORTANCE DATAFRAME
# --------------------------------------------------

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Coefficient": coefficients,
    "Absolute Importance": np.abs(coefficients)
})

importance_df = importance_df.sort_values(
    by="Absolute Importance",
    ascending=False
)

# --------------------------------------------------
# 6. IDENTIFY CHURN DIRECTION
# --------------------------------------------------

importance_df["Churn Impact"] = np.where(
    importance_df["Coefficient"] > 0,
    "Associated with Higher Churn",
    "Associated with Lower Churn"
)

# --------------------------------------------------
# 7. SAVE COMPLETE FEATURE ANALYSIS
# --------------------------------------------------

importance_df.to_csv(
    "feature_importance.csv",
    index=False
)

# --------------------------------------------------
# 8. DISPLAY TOP 15 FEATURES
# --------------------------------------------------

print("\n========== TOP 15 IMPORTANT FEATURES ==========")

print(
    importance_df.head(15).to_string(index=False)
)

# --------------------------------------------------
# 9. TOP FEATURES ASSOCIATED WITH HIGHER CHURN
# --------------------------------------------------

higher_churn = importance_df[
    importance_df["Coefficient"] > 0
].sort_values(
    by="Coefficient",
    ascending=False
)

print("\n========== FEATURES ASSOCIATED WITH HIGHER CHURN ==========")

print(
    higher_churn.head(10)[
        ["Feature", "Coefficient"]
    ].to_string(index=False)
)

# --------------------------------------------------
# 10. TOP FEATURES ASSOCIATED WITH LOWER CHURN
# --------------------------------------------------

lower_churn = importance_df[
    importance_df["Coefficient"] < 0
].sort_values(
    by="Coefficient",
    ascending=True
)

print("\n========== FEATURES ASSOCIATED WITH LOWER CHURN ==========")

print(
    lower_churn.head(10)[
        ["Feature", "Coefficient"]
    ].to_string(index=False)
)

# --------------------------------------------------
# 11. VISUALIZE TOP 15 FEATURES
# --------------------------------------------------

top_features = importance_df.head(15).sort_values(
    by="Coefficient"
)

plt.figure(figsize=(11, 8))

bar_colors = [
    "tomato" if value > 0 else "steelblue"
    for value in top_features["Coefficient"]
]

plt.barh(
    top_features["Feature"],
    top_features["Coefficient"],
    color=bar_colors
)

plt.axvline(
    x=0,
    color="black",
    linewidth=0.8
)

plt.xlabel("Logistic Regression Coefficient")
plt.ylabel("Features")

plt.title(
    "Top 15 Features Associated with Customer Churn"
)

plt.tight_layout()

plt.savefig(
    "screenshots/feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# --------------------------------------------------
# 12. DISPLAY SUMMARY
# --------------------------------------------------

print("\n========== FEATURE ANALYSIS SUMMARY ==========")

print(
    "Features associated with higher churn:",
    len(higher_churn)
)

print(
    "Features associated with lower churn:",
    len(lower_churn)
)

print("\nSaved files:")
print("1. feature_importance.csv")
print("2. screenshots/feature_importance.png")

print("\nFEATURE IMPORTANCE ANALYSIS COMPLETED!")
