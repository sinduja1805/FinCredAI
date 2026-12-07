import io
import os
import tempfile
import unittest

import pandas as pd

from app import create_app
from models.predict import PredictionInputError, predict_credit_risk
from utils.financial_analyzer import analyze_transactions
from utils.recommendations import generate_financial_recommendations
from utils.transaction_processor import (
    TransactionValidationError,
    load_and_validate_transactions,
)


class FinCredTestSuite(unittest.TestCase):
    """Comprehensive verification suite covering validation, analytics, ML, and routes."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.temp_dir.name, "test_fincred.db")
        self.upload_dir = os.path.join(self.temp_dir.name, "uploads")
        self.report_dir = os.path.join(self.temp_dir.name, "reports")
        os.makedirs(self.upload_dir, exist_ok=True)
        os.makedirs(self.report_dir, exist_ok=True)

        self.app = create_app(
            {
                "TESTING": True,
                "DATABASE_PATH": self.db_path,
                "UPLOAD_FOLDER": self.upload_dir,
                "REPORTS_FOLDER": self.report_dir,
            }
        )
        self.client = self.app.test_client()

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _write_temp_csv(self, name: str, content: str) -> str:
        path = os.path.join(self.temp_dir.name, name)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(content)
        return path

    # 1. Valid CSV upload & Dashboard chart rendering
    def test_valid_csv_upload_preview_analyze_and_dashboard(self) -> None:
        sample_csv = os.path.join(
            os.path.dirname(os.path.dirname(__file__)), "sample_transactions.csv"
        )
        with open(sample_csv, "rb") as fh:
            resp = self.client.post(
                "/upload",
                data={"file": (fh, "sample_transactions.csv")},
                content_type="multipart/form-data",
                follow_redirects=True,
            )
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Transaction Preview", resp.data)
        self.assertIn(b"Confirm &amp; Run Financial Analysis", resp.data)

        analyze_resp = self.client.post("/analyze", follow_redirects=True)
        self.assertEqual(analyze_resp.status_code, 200)
        html = analyze_resp.data.decode("utf-8")
        self.assertIn("77,000.00", html)
        self.assertIn("28,000.00", html)
        self.assertIn("49,000.00", html)
        # Charts present and category limitation explicitly explained
        self.assertIn("incomeExpenseChart", html)
        self.assertIn("monthlyTrendChart", html)
        self.assertIn("savingsTrendChart", html)
        self.assertIn("healthGaugeChart", html)
        self.assertIn("does not include a &#39;Category&#39; column", html)

    # 2. Valid Excel (.xlsx) upload with categories
    def test_valid_excel_upload_with_categories(self) -> None:
        sample_xlsx = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "datasets",
            "sample_transactions.xlsx",
        )
        parsed = load_and_validate_transactions(sample_xlsx)
        self.assertTrue(parsed["has_categories"])
        self.assertEqual(parsed["row_count"], 11)

        with open(sample_xlsx, "rb") as fh:
            resp = self.client.post(
                "/upload",
                data={"file": (fh, "sample_transactions.xlsx")},
                content_type="multipart/form-data",
                follow_redirects=True,
            )
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Category data: Available", resp.data)

        dash = self.client.post("/analyze", follow_redirects=True)
        self.assertEqual(dash.status_code, 200)
        self.assertIn(b"categoryPieChart", dash.data)

    # 3. Empty file (0 bytes & headers only)
    def test_empty_file_rejected(self) -> None:
        empty_path = self._write_temp_csv("empty.csv", "")
        with self.assertRaises(TransactionValidationError):
            load_and_validate_transactions(empty_path)

        headers_only = self._write_temp_csv(
            "headers_only.csv", "Date,Description,Type,Amount\n"
        )
        with self.assertRaises(TransactionValidationError):
            load_and_validate_transactions(headers_only)

        resp = self.client.post(
            "/upload",
            data={"file": (io.BytesIO(b""), "empty.csv")},
            content_type="multipart/form-data",
            follow_redirects=True,
        )
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"empty (0 bytes)", resp.data)

    # 4. Missing columns
    def test_missing_columns_rejected(self) -> None:
        bad_csv = self._write_temp_csv(
            "missing_col.csv", "Date,Description,Type\n2026-01-01,Salary,Income\n"
        )
        with self.assertRaises(TransactionValidationError) as ctx:
            load_and_validate_transactions(bad_csv)
        self.assertIn("Missing required column", ctx.exception.message)

    # 5. Invalid transaction type
    def test_invalid_transaction_type_rejected(self) -> None:
        bad_type = self._write_temp_csv(
            "bad_type.csv",
            "Date,Description,Type,Amount\n2026-01-01,Wallet Move,Transfer,1000\n",
        )
        with self.assertRaises(TransactionValidationError) as ctx:
            load_and_validate_transactions(bad_type)
        self.assertTrue(any("Invalid Type" in e for e in ctx.exception.errors))

    # 6. Invalid amount (non-numeric and negative)
    def test_invalid_amount_rejected(self) -> None:
        non_numeric = self._write_temp_csv(
            "bad_amt.csv",
            "Date,Description,Type,Amount\n2026-01-01,Salary,Income,abc\n",
        )
        with self.assertRaises(TransactionValidationError):
            load_and_validate_transactions(non_numeric)

        negative_amt = self._write_temp_csv(
            "neg_amt.csv",
            "Date,Description,Type,Amount\n2026-01-01,Rent,Expense,-500\n",
        )
        with self.assertRaises(TransactionValidationError):
            load_and_validate_transactions(negative_amt)

    # 7. Missing transaction values
    def test_missing_transaction_values_rejected(self) -> None:
        missing_val = self._write_temp_csv(
            "missing_val.csv",
            "Date,Description,Type,Amount\n2026-01-01,,Expense,500\n",
        )
        with self.assertRaises(TransactionValidationError) as ctx:
            load_and_validate_transactions(missing_val)
        self.assertTrue(any("Missing Description" in e for e in ctx.exception.errors))

    # 8. Zero income handling
    def test_zero_income_analysis(self) -> None:
        txs = [
            {
                "Date": "2026-01-10",
                "Description": "Rent",
                "Type": "Expense",
                "Amount": 12000.0,
                "Category": None,
            }
        ]
        result = analyze_transactions(txs)
        self.assertEqual(result["total_income"], 0.0)
        self.assertEqual(result["total_expense"], 12000.0)
        self.assertEqual(result["total_savings"], -12000.0)
        self.assertTrue(result["zero_income"])
        self.assertTrue(result["negative_savings"])
        self.assertGreaterEqual(result["financial_health"], 0.0)
        self.assertLessEqual(result["financial_health"], 100.0)
        recs = generate_financial_recommendations(result)
        self.assertTrue(any("No income entries" in r["title"] for r in recs))

    # 9. Negative savings handling
    def test_negative_savings_analysis(self) -> None:
        txs = [
            {
                "Date": "2026-01-01",
                "Description": "Part-time",
                "Type": "Income",
                "Amount": 10000.0,
                "Category": None,
            },
            {
                "Date": "2026-01-05",
                "Description": "Medical & Rent",
                "Type": "Expense",
                "Amount": 18000.0,
                "Category": None,
            },
        ]
        result = analyze_transactions(txs)
        self.assertEqual(result["total_savings"], -8000.0)
        self.assertTrue(result["negative_savings"])
        self.assertLess(result["savings_ratio"], 0.0)
        self.assertGreaterEqual(result["financial_health"], 0.0)
        self.assertLessEqual(result["financial_health"], 100.0)
        recs = generate_financial_recommendations(result)
        self.assertTrue(any("Expenses exceed recorded income" in r["title"] for r in recs))

    # 10. Unseen / extreme ML inputs handled gracefully + invalid rejected
    def test_ml_prediction_unseen_and_invalid_inputs(self) -> None:
        extreme_inputs = {
            "RevolvingUtilizationOfUnsecuredLines": 15.0,
            "age": 89,
            "NumberOfTime30-59DaysPastDueNotWorse": 5,
            "DebtRatio": 25.0,
            "MonthlyIncome": 0.0,
            "NumberOfOpenCreditLinesAndLoans": 18,
            "NumberOfTimes90DaysLate": 3,
            "NumberRealEstateLoansOrLines": 0,
            "NumberOfTime60-89DaysPastDueNotWorse": 2,
            "NumberOfDependents": 4,
        }
        pred = predict_credit_risk(extreme_inputs)
        self.assertIn(pred["predicted_class"], (0, 1))
        self.assertGreaterEqual(pred["default_probability"], 0.0)
        self.assertLessEqual(pred["default_probability"], 100.0)
        self.assertTrue(len(pred["explanation"]["top_drivers"]) > 0)

        bad_inputs = dict(extreme_inputs)
        bad_inputs["age"] = 12  # Below min age 18
        with self.assertRaises(PredictionInputError):
            predict_credit_risk(bad_inputs)

    # 11. Successful ML prediction route & Report generation (HTML + PDF)
    def test_ml_prediction_route_and_pdf_report_generation(self) -> None:
        # Run transaction analysis first
        sample_csv = os.path.join(
            os.path.dirname(os.path.dirname(__file__)), "sample_transactions.csv"
        )
        with open(sample_csv, "rb") as fh:
            self.client.post(
                "/upload",
                data={"file": (fh, "sample_transactions.csv")},
                content_type="multipart/form-data",
            )
        self.client.post("/analyze")

        # Run ML prediction
        ml_resp = self.client.post(
            "/prediction",
            data={
                "RevolvingUtilizationOfUnsecuredLines": "0.18",
                "age": "38",
                "NumberOfTime30-59DaysPastDueNotWorse": "0",
                "DebtRatio": "0.24",
                "MonthlyIncome": "7500",
                "NumberOfOpenCreditLinesAndLoans": "6",
                "NumberOfTimes90DaysLate": "0",
                "NumberRealEstateLoansOrLines": "1",
                "NumberOfTime60-89DaysPastDueNotWorse": "0",
                "NumberOfDependents": "1",
            },
            follow_redirects=True,
        )
        self.assertEqual(ml_resp.status_code, 200)
        self.assertIn(b"Explainable AI", ml_resp.data)
        self.assertIn(b"Random Forest Classifier", ml_resp.data)

        # Report HTML
        rep_html = self.client.get("/report")
        self.assertEqual(rep_html.status_code, 200)
        self.assertIn(b"Comprehensive Assessment Report", rep_html.data)

        # Report PDF download
        pdf_resp = self.client.get("/report/download")
        try:
            self.assertEqual(pdf_resp.status_code, 200)
            self.assertEqual(pdf_resp.mimetype, "application/pdf")
            self.assertTrue(pdf_resp.data.startswith(b"%PDF-"))
        finally:
            pdf_resp.close()

    # 12. Health check endpoint & sample loader
    def test_health_and_load_sample_endpoints(self) -> None:
        resp = self.client.get("/api/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["status"], "ok")
        self.assertTrue(data["ml_model_ready"])

        sample_resp = self.client.post("/load-sample", follow_redirects=True)
        self.assertEqual(sample_resp.status_code, 200)
        self.assertIn(b"Transaction Preview", sample_resp.data)


if __name__ == "__main__":
    unittest.main(verbosity=2)
