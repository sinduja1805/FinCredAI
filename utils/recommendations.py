from typing import Any, Dict, List


def generate_financial_recommendations(analysis: Dict[str, Any]) -> List[Dict[str, str]]:
    """
    Generate actionable recommendations grounded strictly in observed transaction metrics.

    Each item returns:
        - category: short area label (e.g. 'Savings', 'Cash Flow', 'Spending Pattern')
        - priority: 'high' | 'medium' | 'positive'
        - title: concise headline
        - detail: explanation citing actual numbers from the user's dataset
    """
    recommendations: List[Dict[str, str]] = []

    total_income = float(analysis.get("total_income", 0.0))
    total_expense = float(analysis.get("total_expense", 0.0))
    total_savings = float(analysis.get("total_savings", 0.0))
    savings_ratio = float(analysis.get("savings_ratio", 0.0))
    zero_income = bool(analysis.get("zero_income", False))
    negative_savings = bool(analysis.get("negative_savings", False))
    top_expenses = analysis.get("top_expenses") or []
    monthly_breakdown = analysis.get("monthly_breakdown") or []
    income_count = int(analysis.get("income_count", 0))
    income_to_expense = analysis.get("income_to_expense_ratio")

    # 1. Zero income or negative savings checks
    if zero_income:
        recommendations.append(
            {
                "category": "Income Coverage",
                "priority": "high",
                "title": "No income entries detected in uploaded transactions",
                "detail": (
                    f"Your dataset records ₹{total_expense:,.2f} in expenses with ₹0.00 in income. "
                    "Verify whether income records were omitted or ensure active cash inflows are "
                    "tracked before evaluating repayment capacity."
                ),
            }
        )
    elif negative_savings:
        deficit = abs(total_savings)
        recommendations.append(
            {
                "category": "Cash Flow Deficit",
                "priority": "high",
                "title": "Expenses exceed recorded income",
                "detail": (
                    f"Total expenses (₹{total_expense:,.2f}) exceed total income "
                    f"(₹{total_income:,.2f}), creating a net deficit of ₹{deficit:,.2f}. "
                    "Prioritize reducing discretionary outflows to restore positive monthly cash flow."
                ),
            }
        )
    elif savings_ratio < 15.0:
        recommendations.append(
            {
                "category": "Savings Rate",
                "priority": "high",
                "title": "Increase monthly savings buffer",
                "detail": (
                    f"Your current savings ratio is {savings_ratio:.1f}% (₹{total_savings:,.2f} saved). "
                    "Aim to gradually build toward a 20%+ savings buffer and maintain at least "
                    "3 to 6 months of essential expenses in emergency reserves."
                ),
            }
        )
    elif savings_ratio < 30.0:
        recommendations.append(
            {
                "category": "Savings Rate",
                "priority": "medium",
                "title": "Solid savings baseline with room to optimize",
                "detail": (
                    f"Your savings ratio is {savings_ratio:.1f}% (₹{total_savings:,.2f} saved). "
                    "Automating a fixed transfer on income dates can help consistently push "
                    "your reserve rate above 30%."
                ),
            }
        )
    else:
        recommendations.append(
            {
                "category": "Savings Discipline",
                "priority": "positive",
                "title": "Strong net savings ratio observed",
                "detail": (
                    f"You retained {savings_ratio:.1f}% of income (₹{total_savings:,.2f} net savings). "
                    "Maintain an emergency reserve covering 3-6 months of expenses while allocating "
                    "surplus cash flow prudently."
                ),
            }
        )

    # 2. Income-to-expense ratio feedback
    if not zero_income and income_to_expense is not None:
        if income_to_expense < 1.1:
            recommendations.append(
                {
                    "category": "Expense Pressure",
                    "priority": "high",
                    "title": "Thin cash-flow margin above expenses",
                    "detail": (
                        f"Your income-to-expense ratio is {income_to_expense:.2f}x. "
                        "A small income disruption or unexpected bill could push cash flow negative."
                    ),
                }
            )
        elif income_to_expense >= 1.8:
            recommendations.append(
                {
                    "category": "Cash Flow Cushion",
                    "priority": "positive",
                    "title": "Healthy income-to-expense coverage",
                    "detail": (
                        f"Recorded income covers expenses by {income_to_expense:.2f}x, "
                        "indicating strong short-term liquidity headroom in this period."
                    ),
                }
            )

    # 3. Spending concentration / recurring top expense check
    if top_expenses and total_expense > 0:
        top = top_expenses[0]
        if top["share_pct"] >= 35.0:
            recommendations.append(
                {
                    "category": "Spending Concentration",
                    "priority": "medium",
                    "title": f"Monitor largest expense item: {top['description']}",
                    "detail": (
                        f"'{top['description']}' accounts for {top['share_pct']:.1f}% "
                        f"(₹{top['amount']:,.2f}) of total expenses. Track whether this is a fixed "
                        "commitment (such as rent) or a reducible recurring cost."
                    ),
                }
            )

        if len(top_expenses) >= 3:
            top3_share = sum(item["share_pct"] for item in top_expenses[:3])
            recommendations.append(
                {
                    "category": "Spending Pattern",
                    "priority": "medium" if top3_share > 75 else "positive",
                    "title": "Top-3 expense concentration summary",
                    "detail": (
                        f"Your top 3 expense items represent {top3_share:.1f}% of total spending "
                        f"({', '.join(item['description'] for item in top_expenses[:3])}). "
                        "Review recurring discretionary items regularly to prevent lifestyle creep."
                    ),
                }
            )

    # 4. Multi-month trend check (only when >1 month exists)
    if len(monthly_breakdown) >= 2:
        deficit_months = [m["label"] for m in monthly_breakdown if m["savings"] < 0]
        if deficit_months:
            recommendations.append(
                {
                    "category": "Monthly Consistency",
                    "priority": "high",
                    "title": "Negative cash flow in one or more months",
                    "detail": (
                        f"Net deficit occurred during: {', '.join(deficit_months)}. "
                        "Smoothing irregular expenses across months helps stabilize repayment capacity."
                    ),
                }
            )
        else:
            recommendations.append(
                {
                    "category": "Monthly Consistency",
                    "priority": "positive",
                    "title": "Consistent positive monthly savings",
                    "detail": (
                        f"All {len(monthly_breakdown)} observed months recorded positive net savings, "
                        "reflecting steady month-over-month cash flow discipline."
                    ),
                }
            )

    # 5. Income diversity observation
    if income_count == 1 and total_income > 0:
        recommendations.append(
            {
                "category": "Income Stability",
                "priority": "medium",
                "title": "Single income transaction observed",
                "detail": (
                    "Only one income entry is present in this dataset. Uploading multiple months "
                    "of transactions improves visibility into income regularity."
                ),
            }
        )

    return recommendations
