import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from fpdf import FPDF, XPos, YPos


def _pdf_safe(text: Any) -> str:
    """Sanitize strings so built-in PDF Helvetica font never fails on Unicode symbols."""
    raw = str(text)
    replacements = {
        "\u20b9": "INR ",
        "\u2014": "-",
        "\u2013": "-",
        "\u2019": "'",
        "\u2018": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2022": "*",
    }
    for src, dst in replacements.items():
        raw = raw.replace(src, dst)
    return raw.encode("latin-1", "replace").decode("latin-1")


class _FinCredPDF(FPDF):
    def header(self) -> None:
        self.set_fill_color(15, 23, 42)
        self.rect(0, 0, 210, 24, "F")
        self.set_text_color(255, 255, 255)
        self.set_font("Helvetica", "B", 15)
        self.set_xy(12, 6)
        self.cell(
            0,
            7,
            "FinCred AI - Alternative Credit Assessment Report",
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
        self.set_font("Helvetica", "", 9)
        self.set_x(12)
        self.set_text_color(148, 163, 184)
        self.cell(
            0,
            5,
            "Analytical Financial Behaviour & Machine Learning Risk Summary",
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
        self.ln(8)

    def footer(self) -> None:
        self.set_y(-14)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(100, 116, 139)
        self.cell(
            0,
            10,
            _pdf_safe(
                f"FinCred AI Analytical Report | Generated UTC {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M')} | Page {self.page_no()}"
            ),
            align="C",
        )


def generate_pdf_report(
    output_path: str,
    analysis: Optional[Dict[str, Any]] = None,
    recommendations: Optional[List[Dict[str, str]]] = None,
    prediction: Optional[Dict[str, Any]] = None,
) -> str:
    """Create a structured PDF report combining transaction analysis and ML prediction."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    pdf = _FinCredPDF()
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.add_page()
    pdf.set_text_color(15, 23, 42)

    def section_heading(title: str) -> None:
        pdf.ln(3)
        pdf.set_x(pdf.l_margin)
        pdf.set_fill_color(226, 232, 240)
        pdf.set_font("Helvetica", "B", 11)
        pdf.set_text_color(15, 23, 42)
        pdf.cell(
            pdf.epw,
            8,
            _pdf_safe(f"  {title}"),
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
            fill=True,
        )
        pdf.ln(2)

    def kv_row(label: str, value: str) -> None:
        label_w = 62.0
        val_w = pdf.epw - label_w
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "B", 10)
        pdf.set_text_color(51, 65, 85)
        pdf.cell(label_w, 6.5, _pdf_safe(label), border=0)
        pdf.set_font("Helvetica", "", 10)
        pdf.set_text_color(15, 23, 42)
        pdf.multi_cell(
            val_w,
            6.5,
            _pdf_safe(value),
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )

    if analysis:
        section_heading("1. Transaction Summary & Financial Analysis")
        kv_row("Source Dataset", str(analysis.get("filename", "Uploaded Dataset")))
        date_range = analysis.get("date_range") or {}
        kv_row(
            "Observation Period",
            f"{date_range.get('start', '-')} to {date_range.get('end', '-')} "
            f"({analysis.get('row_count', 0)} transactions across {analysis.get('num_months', 1)} month(s))",
        )
        kv_row("Total Income", f"INR {analysis.get('total_income', 0.0):,.2f}")
        kv_row("Total Expenses", f"INR {analysis.get('total_expense', 0.0):,.2f}")
        kv_row("Net Savings", f"INR {analysis.get('total_savings', 0.0):,.2f}")
        kv_row("Savings Ratio", f"{analysis.get('savings_ratio', 0.0):.2f}%")
        ie_ratio = analysis.get("income_to_expense_ratio")
        kv_row(
            "Income-to-Expense Ratio",
            f"{ie_ratio:.2f}x" if ie_ratio is not None else "N/A (No Expenses)",
        )
        kv_row(
            "Monthly Averages",
            f"Income: INR {analysis.get('monthly_income', 0.0):,.2f} | "
            f"Expense: INR {analysis.get('monthly_expense', 0.0):,.2f} | "
            f"Savings: INR {analysis.get('monthly_savings', 0.0):,.2f}",
        )
        kv_row(
            "Indicative Financial Health",
            f"{analysis.get('financial_health', 0.0)} / 100 ({analysis.get('health_label', 'N/A')})",
        )

        top_expenses = analysis.get("top_expenses") or []
        if top_expenses:
            pdf.ln(2)
            pdf.set_x(pdf.l_margin)
            pdf.set_font("Helvetica", "B", 10)
            pdf.cell(
                pdf.epw,
                6,
                "Top Expense Items:",
                new_x=XPos.LMARGIN,
                new_y=YPos.NEXT,
            )
            pdf.set_font("Helvetica", "", 9.5)
            for item in top_expenses[:5]:
                pdf.set_x(pdf.l_margin)
                pdf.cell(
                    pdf.epw,
                    6,
                    _pdf_safe(
                        f"  - {item['description']}: INR {item['amount']:,.2f} ({item['share_pct']:.1f}% of expenses)"
                    ),
                    new_x=XPos.LMARGIN,
                    new_y=YPos.NEXT,
                )

    if prediction:
        section_heading("2. Machine Learning Credit Risk Prediction")
        kv_row("Trained Model", str(prediction.get("model_name", "Random Forest Classifier")))
        kv_row(
            "Predicted Risk Category",
            f"{prediction.get('risk_category', 'N/A')} ({prediction.get('predicted_label', '')})",
        )
        kv_row(
            "Estimated Delinquency Prob.",
            f"{prediction.get('default_probability', 0.0):.2f}% (model estimate)",
        )
        kv_row(
            "Estimated Repayment Prob.",
            f"{prediction.get('repayment_probability', 0.0):.2f}% (model estimate)",
        )

        drivers = (prediction.get("explanation") or {}).get("top_drivers") or []
        if drivers:
            pdf.ln(2)
            pdf.set_x(pdf.l_margin)
            pdf.set_font("Helvetica", "B", 10)
            pdf.cell(
                pdf.epw,
                6,
                "Key Factors Influencing Model Prediction:",
                new_x=XPos.LMARGIN,
                new_y=YPos.NEXT,
            )
            pdf.set_font("Helvetica", "", 9.5)
            for drv in drivers[:5]:
                sign = "+" if drv["impact_pct"] > 0 else ""
                pdf.set_x(pdf.l_margin)
                pdf.multi_cell(
                    pdf.epw,
                    5.5,
                    _pdf_safe(
                        f"  - {drv['label']} [{drv['group']}]: value={drv['user_value']} | "
                        f"impact={sign}{drv['impact_pct']:.2f} pp ({drv['direction_label']})"
                    ),
                    new_x=XPos.LMARGIN,
                    new_y=YPos.NEXT,
                )

    if recommendations:
        section_heading("3. Transaction-Based Financial Recommendations")
        for rec in recommendations:
            pdf.set_x(pdf.l_margin)
            pdf.set_font("Helvetica", "B", 10)
            pdf.set_text_color(15, 23, 42)
            pdf.multi_cell(
                pdf.epw,
                6,
                _pdf_safe(f"[{rec.get('category', 'General')}] {rec.get('title', '')}"),
                new_x=XPos.LMARGIN,
                new_y=YPos.NEXT,
            )
            pdf.set_x(pdf.l_margin)
            pdf.set_font("Helvetica", "", 9.5)
            pdf.set_text_color(51, 65, 85)
            pdf.multi_cell(
                pdf.epw,
                5.5,
                _pdf_safe(f"  {rec.get('detail', '')}"),
                new_x=XPos.LMARGIN,
                new_y=YPos.NEXT,
            )
            pdf.ln(1)

    section_heading("4. Important Limitations & Disclaimers")
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(71, 85, 105)
    disclaimers = [
        "1. FinCred AI is an academic analytical platform and does NOT produce an official credit bureau score, guarantee loan approval, or replace regulated lending assessments.",
        "2. The Indicative Financial Health Index (0-100) reflects cash-flow patterns strictly within the uploaded transaction dataset.",
        "3. The Machine Learning credit risk model is trained separately on a public labelled loan-repayment benchmark (Give Me Some Credit, OpenML ID 43978) and outputs statistical probability estimates, not guaranteed repayment outcomes.",
        "4. Uploaded transaction records and ML credit risk features remain decoupled unless explicitly supported by the trained schema.",
    ]
    for line in disclaimers:
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(
            pdf.epw,
            5,
            _pdf_safe(line),
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
        pdf.ln(1)

    pdf.output(output_path)
    return output_path
