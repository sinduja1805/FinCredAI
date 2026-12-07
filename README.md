# FinCred AI — AI-Powered Alternative Credit Assessment Platform

**FinCred AI** is a full-stack Python & Machine Learning web application built for B.Tech Computer Science demonstration and evaluation. It combines **transaction cash-flow analytics** (CSV/Excel ingestion, savings ratios, monthly trends, indicative financial health, and personalized recommendations) with a **separate supervised Machine Learning credit risk model** trained on a public labelled loan repayment dataset.

> **Important Disclaimer:** FinCred AI is an analytical and educational platform. It does **not** produce an official bank or bureau credit score, guarantee loan approval, or replace regulated credit underwriting.

---

## Key Features

- **Strict Transaction Ingestion (`CSV` & `Excel .xlsx`)**: Validates file extensions, required columns (`Date`, `Description`, `Type`, `Amount`), optional `Category` column, numeric amounts (`> 0`), date parsing, and allowed transaction types (`Income` / `Expense`) with row-level error reporting and pre-analysis preview.
- **Financial Behaviour Analytics**: Computes total income, expenses, net savings, savings ratio, income-to-expense ratio, monthly averages, spending concentration, and an **Indicative Financial Health Index (0–100)** with safe handling for zero-income and negative-savings datasets.
- **Interactive Dashboard (`Chart.js`)**: Dark-navy fintech UI displaying Income vs. Expense bar charts, Monthly Trend line charts, Savings Trend charts, Financial Health gauge, and Category Pie charts (when explicit `Category` data exists; otherwise explains dataset limitations transparently).
- **Supervised ML Credit Risk Prediction**: Compares Logistic Regression, Decision Tree, and Random Forest classifiers on the **Give Me Some Credit** dataset (OpenML ID `43978`, 16,714 labelled borrower records) using a leak-free `scikit-learn` pipeline persisted via `joblib`.
- **Explainable AI (XAI)**: Displays both global model feature importances and local per-feature directional probability shifts grouped into *Debt-related factors*, *Delinquency indicators*, *Income-related factors*, and *Repayment history & profile*.
- **Transaction-Based Recommendations & PDF Export**: Generates actionable recommendations grounded in observed cash-flow metrics and exports a downloadable PDF report (`fpdf2`).

---

## Project Structure

```text
FinAICred/
├── app.py                        # Flask application factory & routes
├── config.py                     # Configuration & runtime directory setup
├── database.py                   # SQLite persistence scoped by session
├── requirements.txt
├── sample_transactions.csv       # Sample CSV transaction dataset
├── models/
│   ├── preprocessing.py          # Feature schema & leak-free CreditDataCleaner
│   ├── train_model.py            # EDA, training, evaluation & model selection
│   ├── predict.py                # Inference & local XAI attribution
│   └── saved_model/              # Trained pipeline (.joblib) & metrics (.json)
├── utils/
│   ├── transaction_processor.py  # CSV/XLSX parser & strict validator
│   ├── financial_analyzer.py     # Financial metrics & health index
│   ├── recommendations.py        # Cash-flow based recommendations
│   └── report_generator.py       # PDF report builder
├── templates/                    # Jinja2 + Bootstrap 5 templates
├── static/                       # CSS & Chart.js dashboard logic
├── datasets/                     # Training dataset & sample Excel file
├── tests/                        # Unit & integration tests
└── docs/                         # B.Tech CSE project documentation
```

---

## Dataset Attribution & Model Training

- **ML Dataset**: *Give Me Some Credit* benchmark subset hosted on OpenML (`did=43978`, 16,714 records, 10 borrower features, binary target `SeriousDlqin2yrs`).
  - Original competition source: [Kaggle Give Me Some Credit](https://www.kaggle.com/competitions/GiveMeSomeCredit/overview)
- **Model Training Command** (retrains and saves `models/saved_model/credit_risk_pipeline.joblib` and `model_metadata.json`):

```powershell
.venv\Scripts\python.exe models\train_model.py
```

### Evaluated Test Set Performance (`random_state=42`, 80/20 stratified split)

| Model | Test ROC-AUC | F1-Score | Precision | Recall | Accuracy | 5-Fold CV AUC |
|---|---:|---:|---:|---:|---:|---:|
| **Random Forest Classifier (Selected)** | **0.8586** | **0.7763** | **0.7832** | **0.7696** | **0.7783** | **0.8529 ± 0.0058** |
| Logistic Regression | 0.8527 | 0.7652 | 0.7865 | 0.7451 | 0.7715 | 0.8470 ± 0.0052 |
| Decision Tree Classifier | 0.8425 | 0.7450 | 0.7959 | 0.7002 | 0.7604 | 0.8336 ± 0.0061 |

---

## Running Locally on Windows (VS Code / PowerShell)

1. Open `C:\FinAICred` in VS Code and open a PowerShell terminal.
2. Activate the virtual environment (or create one with `python -m venv .venv` and install `pip install -r requirements.txt`):

```powershell
.\.venv\Scripts\Activate.ps1
```

3. (Optional) Retrain the ML model pipeline:

```powershell
python models\train_model.py
```

4. Run the test suite:

```powershell
python -m unittest discover -s tests -v
```

5. Start the Flask web server:

```powershell
python app.py
```

6. Open `http://127.0.0.1:5000` in your browser.
