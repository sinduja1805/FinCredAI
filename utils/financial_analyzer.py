from typing import Any, Dict, List

import pandas as pd


def analyze_transactions(
    transactions: List[Dict[str, Any]], has_categories: bool = False
) -> Dict[str, Any]:
    """
    Compute comprehensive financial metrics from validated transactions.

    Handles zero-income, zero-expense, and negative-savings edge cases explicitly.
    """
    df = pd.DataFrame(transactions)
    df["Date_dt"] = pd.to_datetime(df["Date"])
    df["Amount"] = df["Amount"].astype(float)
    df["Month"] = df["Date_dt"].dt.to_period("M").astype(str)

    income_df = df[df["Type"] == "Income"]
    expense_df = df[df["Type"] == "Expense"]

    total_income = round(float(income_df["Amount"].sum()), 2)
    total_expense = round(float(expense_df["Amount"].sum()), 2)
    total_savings = round(total_income - total_expense, 2)

    income_count = int(len(income_df))
    expense_count = int(len(expense_df))

    # Savings ratio and income-to-expense ratio with safe zero handling
    zero_income = total_income == 0.0
    negative_savings = total_savings < 0.0

    if total_income > 0:
        savings_ratio = round((total_savings / total_income) * 100.0, 2)
        expense_to_income_ratio = round((total_expense / total_income) * 100.0, 2)
    else:
        savings_ratio = 0.0
        expense_to_income_ratio = None

    if total_expense > 0:
        income_to_expense_ratio = round(total_income / total_expense, 2)
    else:
        income_to_expense_ratio = None

    # Monthly aggregation sorted chronologically
    months_sorted = sorted(df["Month"].unique())
    num_months = max(1, len(months_sorted))

    monthly_income_avg = round(total_income / num_months, 2)
    monthly_expense_avg = round(total_expense / num_months, 2)
    monthly_savings_avg = round(total_savings / num_months, 2)

    monthly_breakdown: List[Dict[str, Any]] = []
    cumulative_savings = 0.0
    for month in months_sorted:
        m_df = df[df["Month"] == month]
        m_inc = round(float(m_df[m_df["Type"] == "Income"]["Amount"].sum()), 2)
        m_exp = round(float(m_df[m_df["Type"] == "Expense"]["Amount"].sum()), 2)
        m_sav = round(m_inc - m_exp, 2)
        cumulative_savings = round(cumulative_savings + m_sav, 2)
        label = pd.Period(month, freq="M").strftime("%b %Y")
        monthly_breakdown.append(
            {
                "month": month,
                "label": label,
                "income": m_inc,
                "expense": m_exp,
                "savings": m_sav,
                "cumulative_savings": cumulative_savings,
            }
        )

    # Spending patterns by description (top expense items)
    top_expenses: List[Dict[str, Any]] = []
    if not expense_df.empty:
        grouped_desc = (
            expense_df.groupby("Description", as_index=False)["Amount"]
            .sum()
            .sort_values("Amount", ascending=False)
            .head(6)
        )
        for _, row in grouped_desc.iterrows():
            amt = round(float(row["Amount"]), 2)
            share = round((amt / total_expense) * 100.0, 1) if total_expense > 0 else 0.0
            top_expenses.append(
                {
                    "description": str(row["Description"]),
                    "amount": amt,
                    "share_pct": share,
                }
            )

    # Explicit Category breakdown only when Category data exists in dataset
    category_breakdown: List[Dict[str, Any]] = []
    category_note = ""
    if has_categories and not expense_df.empty:
        cat_series = expense_df["Category"].fillna("Uncategorized")
        cat_df = (
            expense_df.assign(CategoryClean=cat_series)
            .groupby("CategoryClean", as_index=False)["Amount"]
            .sum()
            .sort_values("Amount", ascending=False)
        )
        for _, row in cat_df.iterrows():
            amt = round(float(row["Amount"]), 2)
            pct = round((amt / total_expense) * 100.0, 1) if total_expense > 0 else 0.0
            category_breakdown.append(
                {
                    "category": str(row["CategoryClean"]),
                    "amount": amt,
                    "share_pct": pct,
                }
            )
    else:
        if expense_df.empty:
            category_note = "No expense transactions were found in the uploaded dataset."
        else:
            category_note = (
                "Expense categorization is limited because the uploaded dataset does not "
                "include a 'Category' column. Top expense descriptions are shown instead, "
                "and no synthetic categories were inferred."
            )

    # Indicative Financial Health Index (0-100) - strictly analytical cashflow metric
    health_score, health_label, health_color, health_components = _compute_financial_health(
        total_income=total_income,
        total_expense=total_expense,
        total_savings=total_savings,
        savings_ratio=savings_ratio,
        income_to_expense_ratio=income_to_expense_ratio,
        income_count=income_count,
    )

    avg_expense = round(float(expense_df["Amount"].mean()), 2) if not expense_df.empty else 0.0
    max_expense = round(float(expense_df["Amount"].max()), 2) if not expense_df.empty else 0.0
    avg_income = round(float(income_df["Amount"].mean()), 2) if not income_df.empty else 0.0

    date_min = df["Date_dt"].min().strftime("%Y-%m-%d")
    date_max = df["Date_dt"].max().strftime("%Y-%m-%d")

    return {
        "total_income": total_income,
        "total_expense": total_expense,
        "total_savings": total_savings,
        "savings_ratio": savings_ratio,
        "expense_to_income_ratio": expense_to_income_ratio,
        "income_to_expense_ratio": income_to_expense_ratio,
        "monthly_income": monthly_income_avg,
        "monthly_expense": monthly_expense_avg,
        "monthly_savings": monthly_savings_avg,
        "num_months": num_months,
        "date_range": {"start": date_min, "end": date_max},
        "income_count": income_count,
        "expense_count": expense_count,
        "avg_income": avg_income,
        "avg_expense": avg_expense,
        "max_expense": max_expense,
        "zero_income": zero_income,
        "negative_savings": negative_savings,
        "financial_health": health_score,
        "health_label": health_label,
        "health_color": health_color,
        "health_components": health_components,
        "monthly_breakdown": monthly_breakdown,
        "top_expenses": top_expenses,
        "has_categories": bool(has_categories and len(category_breakdown) > 0),
        "category_breakdown": category_breakdown,
        "category_note": category_note,
    }


def _compute_financial_health(
    total_income: float,
    total_expense: float,
    total_savings: float,
    savings_ratio: float,
    income_to_expense_ratio: float | None,
    income_count: int,
) -> tuple[float, str, str, Dict[str, float]]:
    """
    Calculate an indicative analytical Financial Health Index in [0, 100].

    This is an exploratory cashflow indicator derived from uploaded transactions,
    not an official credit bureau score or regulated lending rating.
    """
    if total_income <= 0:
        # Zero income recorded in dataset
        score = 15.0 if total_expense == 0 else 10.0
        return (
            score,
            "Critical (Zero Income)",
            "danger",
            {
                "savings_component": 0.0,
                "coverage_component": 0.0,
                "stability_component": score,
            },
        )

    # 1. Savings rate component (0 to 45 points; 35%+ savings ratio -> full 45)
    clamped_sr = max(0.0, savings_ratio)
    savings_comp = round(min(45.0, (clamped_sr / 35.0) * 45.0), 2)

    # 2. Income-to-expense coverage component (0 to 35 points; ratio >= 2.0 -> full 35)
    if income_to_expense_ratio is None:
        coverage_comp = 35.0
    else:
        coverage_comp = round(min(35.0, (income_to_expense_ratio / 2.0) * 35.0), 2)

    # 3. Cashflow buffer & income diversity component (0 to 20 points)
    stability_comp = 0.0
    if total_savings > 0:
        stability_comp += 10.0
    if income_count >= 2:
        stability_comp += 10.0
    elif income_count == 1:
        stability_comp += 5.0

    health_score = round(
        max(0.0, min(100.0, savings_comp + coverage_comp + stability_comp)), 1
    )

    if health_score >= 75:
        label, color = "Strong", "success"
    elif health_score >= 55:
        label, color = "Moderate", "info"
    elif health_score >= 35:
        label, color = "Vulnerable", "warning"
    else:
        label, color = "High Stress", "danger"

    return (
        health_score,
        label,
        color,
        {
            "savings_component": savings_comp,
            "coverage_component": coverage_comp,
            "stability_component": stability_comp,
        },
    )
