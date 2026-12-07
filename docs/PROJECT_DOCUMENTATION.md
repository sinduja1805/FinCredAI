# FinCred AI — B.Tech Computer Science Project Documentation

**Project Title:** FinCred AI – AI-Powered Alternative Credit Assessment Platform  
**Technology Stack:** Python 3.14, Flask, Pandas, NumPy, Scikit-learn, Joblib, SQLite, Bootstrap 5, Chart.js, FPDF2

---

## 1. Abstract

Traditional credit evaluation relies heavily on formal credit bureau histories, leaving thin-file borrowers and freelancers without accessible self-assessment tools. **FinCred AI** is a web-based analytical platform that bridges two complementary capabilities: (1) deterministic **personal financial behaviour analysis** from user-uploaded CSV/Excel transaction statements, and (2) **supervised Machine Learning credit repayment risk prediction** trained on a labelled public loan-repayment benchmark (*Give Me Some Credit*, OpenML ID 43978). Using leak-free `scikit-learn` preprocessing pipelines, model comparison across Logistic Regression, Decision Tree, and Random Forest classifiers, Explainable AI (XAI) factor attribution, and downloadable PDF reporting, FinCred AI empowers users to understand cash-flow discipline and key delinquency risk drivers while transparently maintaining strict analytical boundaries.

---

## 2. Introduction

Assessing creditworthiness requires understanding both day-to-day cash-flow behaviour and historical credit utilization patterns. Many prototype student dashboards conflate transaction sums with credit scores using hardcoded rules. FinCred AI separates these concerns cleanly:
- **Cash-Flow & Transaction Engine:** Parses validated `.csv` and `.xlsx` transaction files to quantify income, expenses, net savings, monthly trends, spending concentration, and an indicative financial health index.
- **Supervised Credit Risk Engine:** Predicts the statistical probability of serious delinquency (`SeriousDlqin2yrs`) using a trained Random Forest pipeline and explains each feature's contribution to the prediction.

---

## 3. Problem Statement

Individuals and early-stage borrowers often lack visibility into:
1. How their recurring spending and savings ratios affect financial resilience.
2. Which credit profile indicators (such as revolving credit utilization, debt-to-income ratio, or past-due delinquencies) drive statistical default risk.
3. Existing basic scripts lack strict input validation, Excel support, persistence, genuine ML training/evaluation, explainability, and exportable reporting.

---

## 4. Existing System

The initial baseline prototype (`app.py`, single-page `index.html`) exhibited several limitations:
- Accepted only `.csv` files via `pd.read_csv` without file type, column, missing-value, or amount validation.
- Relied on hardcoded rule-based credit scores (`500–900`) and static repayment probabilities (`95%`, `75%`, `45%`).
- Provided only a single static bar chart and hardcoded template suggestions.
- Lacked Excel support, database persistence, supervised ML training, Explainable AI, and PDF report generation.

---

## 5. Proposed System

FinCred AI upgrades the prototype into a modular, multi-page Flask application featuring:
- Two-stage **Validate & Preview -> Analyze** workflow for `.csv` and `.xlsx` statements.
- Session-isolated SQLite persistence (`database.py`) for transaction analyses and ML predictions.
- Multi-chart interactive dark-navy fintech dashboard (`Chart.js`).
- End-to-end supervised ML pipeline (`models/train_model.py`, `models/predict.py`) with cross-validation, held-out test metrics, and XAI attribution.
- Printable HTML and downloadable PDF assessment reports (`utils/report_generator.py`).

---

## 6. Objectives

1. Build a strict, fail-fast transaction ingestion pipeline supporting `.csv` and `.xlsx`.
2. Compute accurate cash-flow metrics, monthly trends, and an indicative health index (0–100) with zero-income and negative-savings safety.
3. Train, compare, and persist genuine supervised ML models on a labelled public credit dataset without data leakage.
4. Provide transparent Explainable AI outputs grounded strictly in model features.
5. Generate cash-flow recommendations and downloadable PDF reports.

---

## 7. System Requirements

### Hardware Requirements
- Processor: Dual-core x86_64 / ARM64 CPU (2.0 GHz+)
- RAM: 4 GB minimum (8 GB recommended for ML training)
- Storage: 500 MB free disk space

### Software Requirements
- Operating System: Windows 10/11 (tested on Windows with VS Code & PowerShell)
- Python: 3.10+ (verified on Python 3.14.2)
- Libraries: `Flask`, `pandas`, `numpy`, `scikit-learn`, `joblib`, `openpyxl`, `fpdf2`
- Browser: Modern Chromium, Firefox, or Edge supporting HTML5 & Chart.js

---

## 8. System Architecture Diagram

```mermaid
flowchart TB
    User["User Browser (Bootstrap 5 + Chart.js)"] -->|"HTTP / Multipart Upload / Forms"| Flask["Flask Application (app.py)"]
    Flask --> TP["Transaction Processor (CSV/XLSX Validator)"]
    TP --> FA["Financial Analyzer & Recommendations"]
    Flask --> ML["ML Prediction Engine (models/predict.py)"]
    ML --> Joblib["Saved Pipeline (.joblib) + Metadata"]
    FA --> DB["SQLite Database (instance/fincred.db)"]
    ML --> DB
    Flask --> PDF["PDF Report Generator (fpdf2)"]
    Train["Offline Trainer (models/train_model.py)"] -->|"Fits & Evaluates"| Joblib
    Dataset["OpenML Give Me Some Credit (CSV)"] --> Train
```

---

## 9. Data Flow Diagram (DFD)

```mermaid
flowchart LR
    U["User"] -->|"1. Upload CSV/XLSX"| V["Validate Schema & Rows"]
    V -->|"Valid Rows"| P["Preview Stage"]
    P -->|"2. Confirm Analysis"| A["Financial Analyzer"]
    A -->|"Metrics & Advice"| DB[("SQLite DB")]
    A -->|"JSON Payload"| D["Interactive Dashboard"]
    U -->|"3. Submit Borrower Features"| MP["ML Pipeline (Cleaner + Imputer + Scaler + RF)"]
    MP -->|"Risk Prob + XAI"| DB
    DB -->|"Combined Summary"| R["HTML / PDF Report"]
```

---

## 10. Use Case Diagram

```mermaid
flowchart LR
    Actor["Applicant / Evaluator"]
    Actor --> UC1["Upload & Preview Transactions"]
    Actor --> UC2["Inspect Financial Dashboard & Charts"]
    Actor --> UC3["Run ML Credit Risk Prediction"]
    Actor --> UC4["Inspect Explainable AI Drivers"]
    Actor --> UC5["Download PDF Assessment Report"]
```

---

## 11. Class / Module Diagram

```mermaid
classDiagram
    class CreditDataCleaner {
        +float upper_quantile
        +dict upper_bounds_
        +fit(X, y)
        +transform(X)
    }
    class TransactionValidationError {
        +str message
        +list errors
    }
    class PredictionInputError {
        +str message
        +list errors
    }
    class FinancialAnalyzer {
        +analyze_transactions(transactions, has_categories)
    }
    class MLInference {
        +load_model_bundle()
        +predict_credit_risk(raw_inputs)
    }
    MLInference --> CreditDataCleaner : uses via Pipeline
```

---

## 12. Database Design (SQLite)

Three normalized tables stored in `instance/fincred.db`:

1. **`analysis_sessions`**: `id` (PK), `session_token`, `filename`, `uploaded_at`, `row_count`, `total_income`, `total_expense`, `total_savings`, `savings_ratio`, `income_to_expense_ratio`, `financial_health`, `health_label`, `has_categories`, `analysis_json`.
2. **`transactions`**: `id` (PK), `analysis_id` (FK -> `analysis_sessions.id` ON DELETE CASCADE), `tx_date`, `description`, `tx_type`, `amount`, `category`.
3. **`ml_predictions`**: `id` (PK), `session_token`, `created_at`, `model_name`, `input_json`, `predicted_class`, `risk_label`, `probability`, `explanation_json`.

---

## 13. Algorithm & Financial Metric Explanation

### Indicative Financial Health Index (0–100)
- **Zero-income guard:** Returns `10.0` (if expenses > 0) or `15.0` labeled `Critical (Zero Income)`.
- **Savings Component (0–45 pts):** `min(45, (max(0, savings_ratio) / 35) * 45)`.
- **Coverage Component (0–35 pts):** `min(35, (income_to_expense_ratio / 2.0) * 35)`.
- **Stability Component (0–20 pts):** `+10` for positive net savings, `+10` for multiple income sources (`+5` for single source).

### Explainable AI (Local Baseline-Perturbation Attribution)
For each borrower feature $j$, the system computes:
$$\Delta_j = P(\text{default} \mid x) - P(\text{default} \mid x_{-j}, x_j = \text{median}_{\text{train}, j})$$
Positive $\Delta_j$ indicates the borrower's value pushes estimated risk upward relative to the training median; negative $\Delta_j$ indicates risk reduction.

---

## 14. Machine Learning Methodology & Results

- **Dataset:** *Give Me Some Credit* (OpenML ID `43978`, 16,714 rows, 10 numerical features, target `SeriousDlqin2yrs` balanced 8,357 / 8,357).
- **Data Cleaning & Leakage Prevention:**
  - Dropped 2 exact duplicate rows (leaving 16,712 records).
  - Stratified 80/20 split (`train_rows = 13,369`, `test_rows = 3,343`, `random_state = 42`).
  - `CreditDataCleaner` fitted strictly on training folds converts sentinel `>= 96` delinquency codes (89 rows) to `NaN` and clips extreme upper-tail ratios (`RevolvingUtilizationOfUnsecuredLines`, `DebtRatio`, `MonthlyIncome`) at the 99th training percentile.
  - `SimpleImputer(strategy="median")` and `StandardScaler()` follow inside the `Pipeline`.

### Model Comparison Results (Held-Out Test Set, `n = 3,343`)

| Classifier | ROC-AUC | F1-Score | Precision | Recall | Accuracy | 5-Fold CV AUC |
|---|---:|---:|---:|---:|---:|---:|
| **Random Forest Classifier** | **0.8586** | **0.7763** | **0.7832** | **0.7696** | **0.7783** | **0.8529 ± 0.0058** |
| Logistic Regression | 0.8527 | 0.7652 | 0.7865 | 0.7451 | 0.7715 | 0.8470 ± 0.0052 |
| Decision Tree Classifier | 0.8425 | 0.7450 | 0.7959 | 0.7002 | 0.7604 | 0.8336 ± 0.0061 |

- **Best Model Confusion Matrix (Random Forest):** `TN = 1316`, `FP = 356`, `FN = 385`, `TP = 1286` (verified from `model_metadata.json`).
- **Top Global Feature Importances:** Credit Utilization Ratio (`34.51%`), 30–59 Days Past Due Count (`17.52%`), 90+ Days Late Count (`16.94%`), 60–89 Days Past Due Count (`9.28%`), Debt-to-Income Ratio (`5.90%`).

---

## 15. Testing Results

Automated verification in `tests/test_fincred.py` executed via `python -m unittest discover -s tests -v`:
- Valid CSV upload, preview, analysis, and dashboard chart rendering
- Valid Excel (`.xlsx`) upload with `Category` column
- Empty file (0 bytes and headers-only) rejection
- Missing required columns rejection
- Invalid transaction type rejection
- Non-numeric and negative amount rejection
- Missing field value rejection
- Zero-income and negative-savings edge cases
- Unseen/extreme ML inputs and invalid ML range rejection
- End-to-end ML prediction route and downloadable PDF (`%PDF-`) verification
- Health check endpoint (`/api/health`)

---

## 16. Conclusion

FinCred AI demonstrates an end-to-end, cleanly architected financial analytics and supervised credit risk platform. By separating cash-flow analytics from a properly trained and evaluated Random Forest risk pipeline, the platform delivers transparent insights, Explainable AI attribution, and exportable PDF reporting without misleading claims or fabricated predictions.

---

## 17. Future Scope

- Integrating SHAP (TreeExplainer) visualizations alongside perturbation attribution.
- Supporting multi-currency normalization and automated bank statement PDF/OFX parsers.
- Incorporating temporal drift monitoring and calibrated probability curves (Platt scaling / isotonic calibration) when deployed on naturally imbalanced production portfolios.
