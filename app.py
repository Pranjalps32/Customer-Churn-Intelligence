
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import json

from pathlib import Path
from sklearn.metrics import confusion_matrix

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Customer Churn Intelligence",
    page_icon="📊",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "Telco-Customer-Churn.csv"
MODEL_PATH = BASE_DIR / "best_churn_model.pkl"
METRICS_PATH = BASE_DIR / "model_evaluation.json"
TEST_PATH = BASE_DIR / "test_evaluation.csv"
IMPORTANCE_PATH = BASE_DIR / "feature_importance.csv"


# --------------------------------------------------
# 2. LOAD PROJECT FILES
# --------------------------------------------------

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"], errors="coerce"
    )
    return df


@st.cache_data
def load_evaluation():
    with open(METRICS_PATH, "r") as file:
        metrics = json.load(file)

    test_results = pd.read_csv(TEST_PATH)

    return metrics, test_results


@st.cache_data
def load_feature_importance():
    return pd.read_csv(IMPORTANCE_PATH)


try:
    model = load_model()
    data = load_data()
    evaluation, test_results = load_evaluation()
    importance_df = load_feature_importance()

except Exception as e:
    st.error(f"Could not load project files: {e}")
    st.info(
        "Ensure all generated files are present and run "
        "python final_model.py and python feature_importance.py first."
    )
    st.stop()


# --------------------------------------------------
# 3. PREPARE DATA
# --------------------------------------------------

TARGET = "Churn"
ID_COLUMN = "customerID"

feature_columns = [
    col for col in data.columns
    if col not in [TARGET, ID_COLUMN]
]

X = data[feature_columns].copy()
y = data[TARGET].map({"No": 0, "Yes": 1})

# Population-level predictions
probabilities = model.predict_proba(X)[:, 1]

# Independent test-set results
test_actual = test_results["Actual_Churn"].to_numpy()
test_probabilities = test_results["Churn_Probability"].to_numpy()
test_predictions = test_results["Predicted_Churn"].to_numpy()

model_name = evaluation["Selected Model"]
default_threshold = float(evaluation["Selected Threshold"])


# --------------------------------------------------
# 4. SIDEBAR
# --------------------------------------------------

st.sidebar.title("⚙️ Dashboard Settings")

threshold = st.sidebar.slider(
    "Churn prediction threshold",
    min_value=0.10,
    max_value=0.90,
    value=default_threshold,
    step=0.01
)

st.sidebar.caption(
    "Customers with churn probability equal to or above "
    "this threshold are classified as likely to churn."
)

st.sidebar.divider()

st.sidebar.info(
    f"Model: {model_name}\n\n"
    "Dataset: IBM Telco Customer Churn"
)

st.sidebar.caption(
    f"Validation-selected threshold: {default_threshold:.2f}"
)


# --------------------------------------------------
# 5. DYNAMIC PREDICTIONS
# --------------------------------------------------

predictions = (
    probabilities >= threshold
).astype(int)

predicted_churn_count = int(predictions.sum())
predicted_retained_count = len(predictions) - predicted_churn_count

predicted_churn_rate = (
    predicted_churn_count / len(predictions)
) * 100


# --------------------------------------------------
# 6. HEADER
# --------------------------------------------------

st.title("📊 Customer Churn Intelligence")

st.subheader(
    "Understand customer behaviour. "
    "Identify churn risk. Make informed decisions."
)

st.caption(
    "An interactive machine learning dashboard "
    "for customer retention analysis."
)

st.divider()


# --------------------------------------------------
# 7. TOP METRICS
# --------------------------------------------------

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Customers",
    f"{len(data):,}"
)

col2.metric(
    "Predicted Churners",
    f"{predicted_churn_count:,}"
)

col3.metric(
    "Predicted Churn Rate",
    f"{predicted_churn_rate:.2f}%"
)

col4.metric(
    "Avg. Monthly Charges",
    f"{data['MonthlyCharges'].mean():.2f}"
)

st.caption(
    f"Current operational prediction threshold: {threshold:.2f}"
)

st.divider()


# --------------------------------------------------
# 8. DASHBOARD TABS
# --------------------------------------------------

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📈 Business Overview",
    "👤 Individual Prediction",
    "📂 Bulk Prediction",
    "🔍 Model Insights",
    "💡 Business Recommendations"
])


# ==================================================
# TAB 1: BUSINESS OVERVIEW
# ==================================================

with tab1:

    st.header("Customer Churn Overview")

    chart1, chart2 = st.columns(2)

    with chart1:

        st.subheader("Predicted Customer Distribution")

        distribution = pd.Series({
            "Likely to Stay": predicted_retained_count,
            "Likely to Churn": predicted_churn_count
        })

        fig, ax = plt.subplots()

        distribution.plot(
            kind="bar",
            ax=ax
        )

        ax.set_ylabel("Number of Customers")
        ax.set_xlabel("Prediction")
        ax.tick_params(axis="x", rotation=0)

        st.pyplot(fig)
        plt.close(fig)

    with chart2:

        st.subheader("Historical Churn by Contract")

        contract_data = data.copy()
        contract_data["ChurnNumeric"] = y.values

        contract_rates = (
            contract_data.groupby("Contract")["ChurnNumeric"].mean()
            * 100
        )

        fig, ax = plt.subplots()

        contract_rates.plot(
            kind="bar",
            ax=ax
        )

        ax.set_ylabel("Historical Churn Rate (%)")
        ax.set_xlabel("Contract Type")
        ax.tick_params(axis="x", rotation=0)

        st.pyplot(fig)
        plt.close(fig)

    st.caption(
        "Predicted distribution uses the current slider threshold. "
        "Contract churn rates use historical customer labels."
    )

    st.divider()

    st.subheader("Final Independent Test Performance")

    metric1, metric2, metric3, metric4, metric5 = st.columns(5)

    metric1.metric("Accuracy", f"{evaluation['Accuracy']:.2%}")
    metric2.metric("Precision", f"{evaluation['Precision']:.2%}")
    metric3.metric("Recall", f"{evaluation['Recall']:.2%}")
    metric4.metric("F1 Score", f"{evaluation['F1 Score']:.4f}")
    metric5.metric("ROC-AUC", f"{evaluation['ROC-AUC']:.4f}")

    st.caption(
        f"Fixed test-set metrics at the validation-selected "
        f"threshold of {default_threshold:.2f}."
    )

    st.divider()

    st.subheader("Final Test-Set Confusion Matrix")

    cm = confusion_matrix(
        test_actual,
        test_predictions,
        labels=[0, 1]
    )

    fig, ax = plt.subplots()

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Predicted Stay", "Predicted Churn"],
        yticklabels=["Actual Stay", "Actual Churn"],
        ax=ax
    )

    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    st.pyplot(fig)
    plt.close(fig)


# ==================================================
# TAB 2: INDIVIDUAL PREDICTION
# ==================================================

with tab2:

    st.header("Individual Customer Churn Prediction")

    st.write(
        "Enter customer information to estimate their churn risk."
    )

    with st.form("individual_prediction_form"):

        col1, col2, col3 = st.columns(3)

        with col1:

            gender = st.selectbox("Gender", ["Male", "Female"])
            senior = st.selectbox("Senior Citizen", [0, 1])
            partner = st.selectbox("Partner", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["Yes", "No"])

            tenure = st.number_input(
                "Tenure (months)",
                min_value=0,
                max_value=72,
                value=12
            )

            phone = st.selectbox("Phone Service", ["Yes", "No"])

            multiple_lines = st.selectbox(
                "Multiple Lines",
                ["Yes", "No", "No phone service"]
            )

        with col2:

            internet = st.selectbox(
                "Internet Service",
                ["DSL", "Fiber optic", "No"]
            )

            online_security = st.selectbox(
                "Online Security",
                ["Yes", "No", "No internet service"]
            )

            online_backup = st.selectbox(
                "Online Backup",
                ["Yes", "No", "No internet service"]
            )

            device_protection = st.selectbox(
                "Device Protection",
                ["Yes", "No", "No internet service"]
            )

            tech_support = st.selectbox(
                "Tech Support",
                ["Yes", "No", "No internet service"]
            )

            streaming_tv = st.selectbox(
                "Streaming TV",
                ["Yes", "No", "No internet service"]
            )

            streaming_movies = st.selectbox(
                "Streaming Movies",
                ["Yes", "No", "No internet service"]
            )

        with col3:

            contract = st.selectbox(
                "Contract",
                ["Month-to-month", "One year", "Two year"]
            )

            paperless = st.selectbox(
                "Paperless Billing", ["Yes", "No"]
            )

            payment = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)"
                ]
            )

            monthly = st.number_input(
                "Monthly Charges",
                min_value=0.0,
                max_value=200.0,
                value=70.0
            )

            total = st.number_input(
                "Total Charges",
                min_value=0.0,
                value=float(monthly * tenure)
            )

        submitted = st.form_submit_button(
            "Predict Churn Risk"
        )

    if submitted:

        customer = pd.DataFrame([{
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": multiple_lines,
            "InternetService": internet,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly,
            "TotalCharges": total
        }])

        customer = customer[feature_columns]

        customer_probability = model.predict_proba(
            customer
        )[0][1]

        st.divider()
        st.subheader("Prediction Result")

        st.metric(
            "Churn Probability",
            f"{customer_probability:.2%}"
        )

        st.progress(float(customer_probability))

        if customer_probability >= threshold:

            st.error(
                "⚠️ This customer is classified as likely to churn."
            )

            st.write(
                "Consider reviewing this customer's service "
                "experience and retention opportunities."
            )

        else:

            st.success(
                "✅ This customer is classified as likely to stay."
            )


# ==================================================
# TAB 3: BULK PREDICTION
# ==================================================

with tab3:

    st.header("Bulk Customer Prediction")

    st.write(
        "Upload a CSV containing customer records with "
        "the same input columns as the training dataset."
    )

    uploaded_file = st.file_uploader(
        "Upload customer CSV",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            bulk_data = pd.read_csv(uploaded_file)

            if TARGET in bulk_data.columns:
                bulk_data = bulk_data.drop(columns=[TARGET])

            if ID_COLUMN in bulk_data.columns:

                customer_ids = bulk_data[ID_COLUMN].copy()

                bulk_data = bulk_data.drop(
                    columns=[ID_COLUMN]
                )

            else:

                customer_ids = pd.Series(
                    range(1, len(bulk_data) + 1),
                    name="Customer"
                )

            missing_columns = [
                col for col in feature_columns
                if col not in bulk_data.columns
            ]

            if missing_columns:

                st.error(
                    "Missing required columns: "
                    + ", ".join(missing_columns)
                )

            else:

                bulk_data = bulk_data[feature_columns].copy()

                bulk_data["TotalCharges"] = pd.to_numeric(
                    bulk_data["TotalCharges"],
                    errors="coerce"
                )

                bulk_probabilities = model.predict_proba(
                    bulk_data
                )[:, 1]

                bulk_predictions = (
                    bulk_probabilities >= threshold
                ).astype(int)

                results = pd.DataFrame({
                    "CustomerID": customer_ids,
                    "Churn Probability": bulk_probabilities,
                    "Prediction": [
                        "Likely to Churn" if p == 1
                        else "Likely to Stay"
                        for p in bulk_predictions
                    ]
                })

                st.success("Predictions completed!")

                col1, col2 = st.columns(2)

                col1.metric(
                    "Customers Analysed",
                    f"{len(results):,}"
                )

                col2.metric(
                    "Likely Churners",
                    f"{int(bulk_predictions.sum()):,}"
                )

                st.dataframe(
                    results,
                    use_container_width=True
                )

                csv = results.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    "Download Predictions",
                    data=csv,
                    file_name="churn_predictions.csv",
                    mime="text/csv"
                )

        except Exception as e:

            st.error(f"Bulk prediction failed: {e}")


# ==================================================
# TAB 4: MODEL INSIGHTS
# ==================================================

with tab4:

    st.header("Model Insights")

    st.subheader("Model Information")

    st.write(f"**Algorithm:** {model_name}")
    st.write("**Dataset:** IBM Telco Customer Churn")
    st.write(f"**Total Records:** {len(data):,}")
    st.write(
        f"**Validation-selected threshold:** {default_threshold:.2f}"
    )

    st.divider()

    st.subheader("Final Model Evaluation")

    evaluation_table = pd.DataFrame({
        "Metric": [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
            "ROC-AUC"
        ],
        "Value": [
            evaluation["Accuracy"],
            evaluation["Precision"],
            evaluation["Recall"],
            evaluation["F1 Score"],
            evaluation["ROC-AUC"]
        ]
    })

    st.dataframe(
        evaluation_table,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Metrics are calculated on the independent test set."
    )

    st.divider()

    st.subheader("Customer Churn Probability Distribution")

    fig, ax = plt.subplots()

    ax.hist(
        probabilities,
        bins=30
    )

    ax.axvline(
        threshold,
        linestyle="--",
        label=f"Current threshold = {threshold:.2f}"
    )

    ax.set_xlabel("Churn Probability")
    ax.set_ylabel("Number of Customers")
    ax.legend()

    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    st.subheader("Current Prediction Threshold")

    st.write(f"Threshold: **{threshold:.2f}**")
    st.write(f"Predicted churners: **{predicted_churn_count:,}**")
    st.write(
        f"Predicted retained customers: **{predicted_retained_count:,}**"
    )
    st.write(f"Predicted churn rate: **{predicted_churn_rate:.2f}%**")

    st.info(
        "Lower thresholds generally identify more potential churners "
        "but may increase false positives. Choose a threshold "
        "according to business costs."
    )


# ==================================================
# TAB 5: BUSINESS RECOMMENDATIONS
# ==================================================

with tab5:

    st.header("Business Recommendations")

    st.write(
        "Translate model findings into practical customer "
        "retention strategies."
    )

    st.caption(
        "Recommendations are based on associations identified "
        "by the fitted Logistic Regression model. They are "
        "business hypotheses, not proven causal effects."
    )

    st.divider()

    # ----------------------------------------------
    # A. FEATURE IMPORTANCE OVERVIEW
    # ----------------------------------------------

    st.subheader("Key Churn Drivers")

    required_columns = {
        "Feature",
        "Coefficient",
        "Absolute Importance"
    }

    if not required_columns.issubset(importance_df.columns):

        st.error(
            "Feature importance CSV has an unexpected format. "
            "Run python feature_importance.py again."
        )

    else:

        positive_features = importance_df[
            importance_df["Coefficient"] > 0
        ].sort_values(
            by="Coefficient",
            ascending=False
        )

        negative_features = importance_df[
            importance_df["Coefficient"] < 0
        ].sort_values(
            by="Coefficient",
            ascending=True
        )

        col1, col2 = st.columns(2)

        with col1:

            st.markdown("#### Associated with Higher Churn")

            if not positive_features.empty:

                st.dataframe(
                    positive_features[
                        ["Feature", "Coefficient"]
                    ].head(10),
                    use_container_width=True,
                    hide_index=True
                )

        with col2:

            st.markdown("#### Associated with Lower Churn")

            if not negative_features.empty:

                st.dataframe(
                    negative_features[
                        ["Feature", "Coefficient"]
                    ].head(10),
                    use_container_width=True,
                    hide_index=True
                )

        st.divider()

        # ------------------------------------------
        # B. COEFFICIENT VISUALIZATION
        # ------------------------------------------

        st.subheader("Feature Impact Visualization")

        top_features = importance_df.nlargest(
            15,
            "Absolute Importance"
        ).sort_values(
            by="Coefficient"
        )

        fig, ax = plt.subplots(figsize=(11, 7))

        colors = [
            "tomato" if value > 0 else "steelblue"
            for value in top_features["Coefficient"]
        ]

        ax.barh(
            top_features["Feature"],
            top_features["Coefficient"],
            color=colors
        )

        ax.axvline(
            0,
            color="black",
            linewidth=0.8
        )

        ax.set_xlabel("Logistic Regression Coefficient")
        ax.set_title("Top 15 Churn-Related Features")

        st.pyplot(fig)
        plt.close(fig)

        st.caption(
            "Positive values indicate higher predicted churn odds; "
            "negative values indicate lower predicted churn odds. "
            "Coefficient magnitude is not a percentage."
        )

    st.divider()

    # ----------------------------------------------
    # C. BUSINESS RECOMMENDATIONS
    # ----------------------------------------------

    st.subheader("Recommended Retention Strategies")

    recommendations = [
        {
            "title": "1. Early Customer Engagement",
            "finding": (
                "Customer tenure has a strong negative coefficient, "
                "indicating that longer tenure is associated with "
                "lower churn odds."
            ),
            "action": (
                "Introduce onboarding check-ins, early service "
                "support and engagement campaigns for newer customers."
            ),
            "measure": (
                "Compare early-life churn rates before and after "
                "the intervention."
            )
        },
        {
            "title": "2. Contract Retention Programme",
            "finding": (
                "Month-to-month contracts have a positive coefficient, "
                "while two-year contracts have a negative coefficient."
            ),
            "action": (
                "Test loyalty benefits and suitable longer-term "
                "contract options for eligible month-to-month customers."
            ),
            "measure": (
                "Measure conversion, retention and incentive costs "
                "against a comparison group."
            )
        },
        {
            "title": "3. Fiber Optic Customer Experience",
            "finding": (
                "Fiber optic internet has a positive coefficient "
                "in the fitted model."
            ),
            "action": (
                "Investigate service complaints, connection reliability "
                "and support experience among fiber optic customers."
            ),
            "measure": (
                "Track complaints, service quality indicators "
                "and subsequent churn."
            )
        },
        {
            "title": "4. Payment Experience Improvement",
            "finding": (
                "Electronic check payment is positively associated "
                "with predicted churn in this model."
            ),
            "action": (
                "Explore whether customers experience payment friction "
                "and test optional automatic payment methods."
            ),
            "measure": (
                "Compare payment failures, customer satisfaction "
                "and churn across payment methods."
            )
        },
        {
            "title": "5. Pricing and Value Review",
            "finding": (
                "Total charges are positively associated with churn, "
                "while monthly charges have a negative coefficient "
                "in this fitted model."
            ),
            "action": (
                "Review customer bills and investigate whether "
                "perceived value, tenure or service combinations "
                "explain the observed patterns."
            ),
            "measure": (
                "Compare churn and satisfaction across comparable "
                "customer groups and pricing plans."
            )
        }
    ]

    for recommendation in recommendations:

        with st.expander(recommendation["title"]):

            st.markdown("**Model finding**")

            st.write(recommendation["finding"])

            st.markdown("**Suggested business action**")

            st.write(recommendation["action"])

            st.markdown("**How to measure success**")

            st.write(recommendation["measure"])

    st.divider()

    # ------------------------------------------
    # D. CUSTOMER PRIORITIZATION
    # ------------------------------------------

    st.subheader("Customer Prioritization")

    st.write(
        "Use predicted churn probabilities to organise "
        "customers into operational risk groups."
    )

    risk_groups = pd.DataFrame({
        "Risk Category": [
            "High Risk",
            "Medium Risk",
            "Low Risk"
        ],
        "Condition": [
            "Probability >= 0.70",
            "0.40 <= Probability < 0.70",
            "Probability < 0.40"
        ],
        "Suggested Action": [
            "Prioritise individual review and retention outreach.",
            "Monitor customer experience and investigate issues.",
            "Continue normal engagement and service monitoring."
        ]
    })

    risk_groups["Customer Count"] = [
        int((probabilities >= 0.70).sum()),
        int(
            (
                (probabilities >= 0.40)
                & (probabilities < 0.70)
            ).sum()
        ),
        int((probabilities < 0.40).sum())
    ]

    st.dataframe(
        risk_groups,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "These are illustrative operational risk bands, not "
        "validated business thresholds. They are separate from "
        "the model's adjustable classification threshold."
    )

    st.divider()

    # ------------------------------------------
    # E. BUSINESS TAKEAWAY
    # ------------------------------------------

    st.subheader("Key Business Takeaway")

    st.write(
        """
        Customer churn is associated with multiple factors,
        including customer tenure, contract type, internet service
        and payment method.

        A business can use churn predictions to prioritise customer
        reviews, investigate service issues and test targeted
        retention strategies.

        The impact of each intervention should be measured through
        controlled experiments before treating it as an effective
        retention solution.
        """
    )


# --------------------------------------------------
# 9. FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Customer Churn Intelligence | Machine Learning Portfolio Project"
)
