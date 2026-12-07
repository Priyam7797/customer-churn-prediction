from pathlib import Path
import json
import os
import pandas as pd
import streamlit as st
import joblib

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "Telco-Customer-Churn.csv"
MODEL_PATH = ROOT / "models" / "churn_model.joblib"
METRICS_PATH = ROOT / "outputs" / "metrics.json"

st.set_page_config(page_title="Customer Churn Prediction", page_icon="📊", layout="wide")
st.title("📊 Customer Churn Prediction & Analysis System")
st.caption("MCA Machine Learning Project | Python, Scikit-learn, MySQL and Streamlit")

if not MODEL_PATH.exists():
    st.error("Model not found. First run: python train_model.py")
    st.stop()

model = joblib.load(MODEL_PATH)

tab1, tab2, tab3 = st.tabs(["Dashboard", "Predict Customer Churn", "About Project"])

with tab1:
    st.subheader("Dataset Overview")
    if DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH)
        total = len(df)
        churned = int((df["Churn"] == "Yes").sum())
        retained = total - churned
        churn_rate = (churned / total * 100) if total else 0
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Customers", f"{total:,}")
        c2.metric("Churned Customers", f"{churned:,}")
        c3.metric("Retained Customers", f"{retained:,}")
        c4.metric("Churn Rate", f"{churn_rate:.2f}%")
        st.write("Churn distribution")
        st.bar_chart(df["Churn"].value_counts())
        st.write("Sample customer records")
        st.dataframe(df.head(10), use_container_width=True)
    else:
        st.warning("Dataset not found. Run python train_model.py to download it.")

    if METRICS_PATH.exists():
        metrics = json.loads(METRICS_PATH.read_text())
        st.subheader("Held-out test-set model performance")
        cols = st.columns(5)
        for col, key, label in zip(cols, ["accuracy","precision","recall","f1_score","roc_auc"],
                                   ["Accuracy","Precision","Recall","F1-score","ROC-AUC"]):
            col.metric(label, f"{metrics[key]*100:.1f}%")
        st.caption("These metrics are calculated from the project's stratified 20% test split.")

with tab2:
    st.subheader("Enter customer details")
    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        with col1:
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
            partner = st.selectbox("Has Partner?", ["Yes", "No"])
            dependents = st.selectbox("Has Dependents?", ["Yes", "No"])
            tenure = st.slider("Tenure (months)", 0, 72, 12)
            phone = st.selectbox("Phone Service", ["Yes", "No"])
            multiple = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
            internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
            online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
        with col2:
            online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
            device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
            tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
            streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
            streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
            payment = st.selectbox("Payment Method", [
                "Electronic check", "Mailed check",
                "Bank transfer (automatic)", "Credit card (automatic)"
            ])
            monthly = st.number_input("Monthly Charges", min_value=0.0, max_value=500.0, value=70.0)
            total_charges = st.number_input("Total Charges", min_value=0.0, max_value=50000.0,
                                            value=float(monthly * tenure))
        submitted = st.form_submit_button("Predict Churn", type="primary")

    if submitted:
        row = pd.DataFrame([{
            "gender": gender, "SeniorCitizen": senior, "Partner": partner,
            "Dependents": dependents, "tenure": tenure, "PhoneService": phone,
            "MultipleLines": multiple, "InternetService": internet,
            "OnlineSecurity": online_security, "OnlineBackup": online_backup,
            "DeviceProtection": device_protection, "TechSupport": tech_support,
            "StreamingTV": streaming_tv, "StreamingMovies": streaming_movies,
            "Contract": contract, "PaperlessBilling": paperless,
            "PaymentMethod": payment, "MonthlyCharges": monthly,
            "TotalCharges": total_charges
        }])
        probability = float(model.predict_proba(row)[0][1])
        prediction = int(probability >= 0.5)
        if prediction:
            st.error(f"Prediction: Customer is at risk of churn. Estimated model probability: {probability:.1%}")
        else:
            st.success(f"Prediction: Customer is likely to be retained. Estimated model probability of churn: {probability:.1%}")
        st.progress(probability)
        st.caption("This is a statistical estimate from a model trained on historical sample data, not a guarantee.")

        # Optional MySQL prediction logging. Configure environment variables before launch.
        try:
            import mysql.connector
            host = os.getenv("MYSQL_HOST")
            user = os.getenv("MYSQL_USER")
            password = os.getenv("MYSQL_PASSWORD")
            database = os.getenv("MYSQL_DATABASE", "customer_churn_db")
            if host and user and password:
                conn = mysql.connector.connect(host=host, user=user, password=password, database=database)
                cursor = conn.cursor()
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS prediction_log (
                        id INT AUTO_INCREMENT PRIMARY KEY,
                        churn_probability DECIMAL(8,6) NOT NULL,
                        predicted_churn TINYINT NOT NULL,
                        tenure INT,
                        monthly_charges DECIMAL(10,2),
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                """)
                cursor.execute(
                    "INSERT INTO prediction_log (churn_probability, predicted_churn, tenure, monthly_charges) VALUES (%s,%s,%s,%s)",
                    (probability, prediction, tenure, monthly)
                )
                conn.commit()
                cursor.close()
                conn.close()
                st.info("Prediction saved to MySQL prediction_log table.")
            else:
                st.caption("MySQL logging is optional. Configure MYSQL_HOST, MYSQL_USER and MYSQL_PASSWORD to enable it.")
        except Exception as exc:
            st.warning(f"MySQL logging was not completed: {exc}. Prediction itself is still available.")

with tab3:
    st.subheader("Project Objective")
    st.write(
        "The system analyses customer demographic, service, contract and billing information "
        "to estimate the probability that a customer belongs to the churn class."
    )
    st.markdown("""
    **Machine Learning approach:** Supervised learning – binary classification.

    **Algorithm:** Logistic Regression with a preprocessing pipeline.

    **Preprocessing:** Median imputation and scaling for numeric variables; most-frequent imputation
    and one-hot encoding for categorical variables.

    **Evaluation:** Accuracy, precision, recall, F1-score, ROC-AUC and confusion matrix.

    **Dataset:** IBM Telco Customer Churn sample dataset.
    """)
