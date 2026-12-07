CREATE DATABASE IF NOT EXISTS customer_churn_db;
USE customer_churn_db;

CREATE TABLE IF NOT EXISTS prediction_log (
    id INT AUTO_INCREMENT PRIMARY KEY,
    churn_probability DECIMAL(8,6) NOT NULL,
    predicted_churn TINYINT NOT NULL,
    tenure INT,
    monthly_charges DECIMAL(10,2),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- After launching the Streamlit app and configuring MySQL credentials,
-- each prediction can be stored in prediction_log.
SELECT * FROM prediction_log ORDER BY created_at DESC;
