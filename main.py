
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# -------------------------------
# 1. LOAD DATASET
# -------------------------------

DATA_PATH = Path("data/Telco-Customer-Churn.csv")
OUTPUT_PATH = Path("screenshots")

OUTPUT_PATH.mkdir(exist_ok=True)

data = pd.read_csv(DATA_PATH)

print("\n========== CUSTOMER CHURN DATASET ==========")
print("Dataset shape:", data.shape)

print("\nFirst 5 records:")
print(data.head())

# -------------------------------
# 2. DATA INFORMATION
# -------------------------------

print("\n========== DATA INFORMATION ==========")
data.info()

print("\nMissing values:")
print(data.isnull().sum())

print("\nDuplicate records:", data.duplicated().sum())

# -------------------------------
# 3. DATA CLEANING CHECK
# -------------------------------

data["TotalCharges"] = pd.to_numeric(
    data["TotalCharges"], errors="coerce"
)

print("\nMissing TotalCharges after conversion:")
print(data["TotalCharges"].isnull().sum())

print("\nTotal customers:", len(data))

# -------------------------------
# 4. CHURN DISTRIBUTION
# -------------------------------

print("\n========== CHURN DISTRIBUTION ==========")

churn_counts = data["Churn"].value_counts()
print(churn_counts)

print("\nChurn percentage:")
print((data["Churn"].value_counts(normalize=True) * 100).round(2))

# -------------------------------
# 5. CUSTOMER BILLING ANALYSIS
# -------------------------------

print("\n========== BILLING ANALYSIS ==========")

print(
    data.groupby("Churn")[["MonthlyCharges", "TotalCharges"]]
    .mean()
    .round(2)
)

# -------------------------------
# 6. CONTRACT ANALYSIS
# -------------------------------

print("\n========== CHURN BY CONTRACT ==========")

contract_analysis = pd.crosstab(
    data["Contract"],
    data["Churn"],
    normalize="index"
) * 100

print(contract_analysis.round(2))

# -------------------------------
# 7. VISUALIZATION
# -------------------------------

sns.set_theme(style="whitegrid")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Churn distribution
sns.countplot(data=data, x="Churn", ax=axes[0, 0])
axes[0, 0].set_title("Customer Churn Distribution")

# Contract vs churn
sns.countplot(
    data=data,
    x="Contract",
    hue="Churn",
    ax=axes[0, 1]
)
axes[0, 1].set_title("Churn by Contract Type")
axes[0, 1].tick_params(axis="x", rotation=15)

# Monthly charges
sns.boxplot(
    data=data,
    x="Churn",
    y="MonthlyCharges",
    ax=axes[1, 0]
)
axes[1, 0].set_title("Monthly Charges vs Churn")

# Tenure
sns.boxplot(
    data=data,
    x="Churn",
    y="tenure",
    ax=axes[1, 1]
)
axes[1, 1].set_title("Customer Tenure vs Churn")

plt.tight_layout()
plt.savefig(
    OUTPUT_PATH / "eda_overview.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()

# -------------------------------
# 8. SAVE CLEANED DATA
# -------------------------------

data.to_csv("data/churn_eda_data.csv", index=False)

print("\nEDA COMPLETED SUCCESSFULLY!")
print("Chart saved in screenshots/eda_overview.png")
print("EDA data saved in data/churn_eda_data.csv")
