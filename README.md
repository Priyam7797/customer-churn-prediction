# Customer Churn Prediction & Analysis System

MCA Machine Learning project using Python, Scikit-learn, MySQL and Streamlit.

## 1. Requirements
- Windows 10/11
- Python 3.10 or newer
- MySQL Community Server (optional for prediction logging)
- Internet connection for first-time dataset download

## 2. Setup (PowerShell)
Open this folder in VS Code and run:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## 3. Train the model
```powershell
python train_model.py
```
The script downloads the IBM sample CSV into `data/` if it is not present, cleans it,
performs a stratified 80:20 train/test split, trains a Logistic Regression pipeline,
evaluates it, and saves the model and results.

## 4. Run the application
```powershell
streamlit run app.py
```
A browser tab should open. If not, open the local URL printed in the terminal (normally
http://localhost:8501).

## 5. Optional MySQL integration
1. Open MySQL Workbench or the MySQL command line.
2. Run `schema.sql`.
3. In the same PowerShell terminal, set your credentials (replace the values):
```powershell
$env:MYSQL_HOST="localhost"
$env:MYSQL_USER="root"
$env:MYSQL_PASSWORD="YOUR_MYSQL_PASSWORD"
$env:MYSQL_DATABASE="customer_churn_db"
```
4. Start the app:
```powershell
streamlit run app.py
```
Predictions will be inserted into `prediction_log`. Never put your real database password in a public repository or report.

## 6. Outputs
- `models/churn_model.joblib` – trained preprocessing and Logistic Regression pipeline
- `outputs/metrics.json` – actual test-set metrics
- `outputs/confusion_matrix.png` – confusion matrix
- `outputs/churn_distribution.png` – churn distribution chart

## 7. Important notes
- The target is historical churn status (`Yes`/`No`), not an exact future departure date.
- Customer ID is excluded from model features.
- `TotalCharges` is converted to numeric; blank values are handled by the numeric imputer.
- Do not claim results until `train_model.py` has run successfully on your computer.
