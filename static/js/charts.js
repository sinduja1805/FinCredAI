// Chart.js helpers for FinCred AI dark-navy dashboard and XAI visualizations

if (typeof Chart !== "undefined") {
    Chart.defaults.color = "#cbd5e1";
    Chart.defaults.borderColor = "rgba(148, 163, 184, 0.14)";
    Chart.defaults.font.family = "'Inter', 'Segoe UI', system-ui, sans-serif";
}

function formatINR(value) {
    const num = Number(value) || 0;
    return "₹" + num.toLocaleString("en-IN", { maximumFractionDigits: 2 });
}

function initDashboardCharts(analysisData) {
    if (!analysisData || typeof Chart === "undefined") return;

    // 1. Income vs Expense vs Savings Bar Chart
    const barCanvas = document.getElementById("incomeExpenseChart");
    if (barCanvas) {
        new Chart(barCanvas, {
            type: "bar",
            data: {
                labels: ["Total Income", "Total Expenses", "Net Savings"],
                datasets: [
                    {
                        label: "Amount (INR)",
                        data: [
                            analysisData.total_income,
                            analysisData.total_expense,
                            analysisData.total_savings,
                        ],
                        backgroundColor: [
                            "rgba(34, 197, 94, 0.78)",
                            "rgba(239, 68, 68, 0.78)",
                            analysisData.total_savings >= 0
                                ? "rgba(6, 182, 212, 0.78)"
                                : "rgba(245, 158, 11, 0.82)",
                        ],
                        borderColor: [
                            "#22c55e",
                            "#ef4444",
                            analysisData.total_savings >= 0 ? "#06b6d4" : "#f59e0b",
                        ],
                        borderWidth: 1.5,
                        borderRadius: 8,
                    },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { display: false },
                    tooltip: {
                        callbacks: {
                            label: (ctx) => " " + formatINR(ctx.parsed.y),
                        },
                    },
                },
                scales: {
                    y: {
                        ticks: {
                            callback: (v) => formatINR(v),
                        },
                    },
                },
            },
        });
    }

    const monthly = analysisData.monthly_breakdown || [];
    const monthLabels = monthly.map((m) => m.label);

    // 2. Monthly Financial Trend Line Chart
    const trendCanvas = document.getElementById("monthlyTrendChart");
    if (trendCanvas && monthly.length > 0) {
        new Chart(trendCanvas, {
            type: "line",
            data: {
                labels: monthLabels,
                datasets: [
                    {
                        label: "Income",
                        data: monthly.map((m) => m.income),
                        borderColor: "#22c55e",
                        backgroundColor: "rgba(34, 197, 94, 0.12)",
                        tension: 0.3,
                        fill: true,
                    },
                    {
                        label: "Expenses",
                        data: monthly.map((m) => m.expense),
                        borderColor: "#ef4444",
                        backgroundColor: "rgba(239, 68, 68, 0.12)",
                        tension: 0.3,
                        fill: true,
                    },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    tooltip: {
                        callbacks: {
                            label: (ctx) => ` ${ctx.dataset.label}: ${formatINR(ctx.parsed.y)}`,
                        },
                    },
                },
                scales: {
                    y: {
                        ticks: { callback: (v) => formatINR(v) },
                    },
                },
            },
        });
    }

    // 3. Expense Category Pie/Doughnut Chart (ONLY if category data exists in dataset)
    const catCanvas = document.getElementById("categoryPieChart");
    if (catCanvas && analysisData.has_categories && (analysisData.category_breakdown || []).length > 0) {
        const cats = analysisData.category_breakdown;
        const palette = [
            "#3b82f6",
            "#06b6d4",
            "#22c55e",
            "#f59e0b",
            "#a855f7",
            "#ef4444",
            "#ec4899",
            "#14b8a6",
        ];
        new Chart(catCanvas, {
            type: "doughnut",
            data: {
                labels: cats.map((c) => c.category),
                datasets: [
                    {
                        data: cats.map((c) => c.amount),
                        backgroundColor: cats.map((_, idx) => palette[idx % palette.length]),
                        borderColor: "#0f172a",
                        borderWidth: 2,
                    },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { position: "right" },
                    tooltip: {
                        callbacks: {
                            label: (ctx) => {
                                const item = cats[ctx.dataIndex];
                                return ` ${item.category}: ${formatINR(item.amount)} (${item.share_pct}%)`;
                            },
                        },
                    },
                },
            },
        });
    }

    // 4. Savings Trend Chart (Monthly & Cumulative Savings)
    const savingsCanvas = document.getElementById("savingsTrendChart");
    if (savingsCanvas && monthly.length > 0) {
        new Chart(savingsCanvas, {
            type: "bar",
            data: {
                labels: monthLabels,
                datasets: [
                    {
                        type: "bar",
                        label: "Monthly Net Savings",
                        data: monthly.map((m) => m.savings),
                        backgroundColor: monthly.map((m) =>
                            m.savings >= 0 ? "rgba(6, 182, 212, 0.72)" : "rgba(239, 68, 68, 0.72)"
                        ),
                        borderRadius: 6,
                    },
                    {
                        type: "line",
                        label: "Cumulative Savings",
                        data: monthly.map((m) => m.cumulative_savings),
                        borderColor: "#eab308",
                        backgroundColor: "rgba(234, 179, 8, 0.15)",
                        tension: 0.25,
                    },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    tooltip: {
                        callbacks: {
                            label: (ctx) => ` ${ctx.dataset.label}: ${formatINR(ctx.parsed.y)}`,
                        },
                    },
                },
                scales: {
                    y: {
                        ticks: { callback: (v) => formatINR(v) },
                    },
                },
            },
        });
    }

    // 5. Financial Health Gauge Visualization
    const healthCanvas = document.getElementById("healthGaugeChart");
    if (healthCanvas) {
        const score = Number(analysisData.financial_health) || 0;
        const remainder = Math.max(0, 100 - score);
        const gaugeColor =
            score >= 75 ? "#22c55e" : score >= 55 ? "#06b6d4" : score >= 35 ? "#f59e0b" : "#ef4444";

        new Chart(healthCanvas, {
            type: "doughnut",
            data: {
                labels: ["Indicative Health Score", "Remaining"],
                datasets: [
                    {
                        data: [score, remainder],
                        backgroundColor: [gaugeColor, "rgba(148, 163, 184, 0.16)"],
                        borderWidth: 0,
                    },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                cutout: "74%",
                rotation: -90,
                circumference: 180,
                plugins: {
                    legend: { display: false },
                    tooltip: { enabled: false },
                },
            },
        });
    }
}

function initPredictionCharts(globalImportance, localFactors) {
    if (typeof Chart === "undefined") return;

    const globalCanvas = document.getElementById("globalImportanceChart");
    if (globalCanvas && Array.isArray(globalImportance) && globalImportance.length > 0) {
        new Chart(globalCanvas, {
            type: "bar",
            data: {
                labels: globalImportance.map((i) => i.label),
                datasets: [
                    {
                        label: "Global Importance (%)",
                        data: globalImportance.map((i) => i.importance_pct),
                        backgroundColor: "rgba(59, 130, 246, 0.78)",
                        borderColor: "#60a5fa",
                        borderWidth: 1,
                        borderRadius: 6,
                    },
                ],
            },
            options: {
                indexAxis: "y",
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { display: false },
                    tooltip: {
                        callbacks: {
                            label: (ctx) => ` ${ctx.parsed.x}% model importance`,
                        },
                    },
                },
                scales: {
                    x: {
                        ticks: { callback: (v) => v + "%" },
                    },
                },
            },
        });
    }

    const localCanvas = document.getElementById("localDriversChart");
    if (localCanvas && Array.isArray(localFactors) && localFactors.length > 0) {
        const top = localFactors.slice(0, 6);
        new Chart(localCanvas, {
            type: "bar",
            data: {
                labels: top.map((f) => f.label),
                datasets: [
                    {
                        label: "Risk Shift vs. Baseline (percentage points)",
                        data: top.map((f) => f.impact_pct),
                        backgroundColor: top.map((f) =>
                            f.impact_pct > 0
                                ? "rgba(239, 68, 68, 0.78)"
                                : f.impact_pct < 0
                                ? "rgba(34, 197, 94, 0.78)"
                                : "rgba(148, 163, 184, 0.5)"
                        ),
                        borderRadius: 6,
                    },
                ],
            },
            options: {
                indexAxis: "y",
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { display: false },
                    tooltip: {
                        callbacks: {
                            label: (ctx) => {
                                const val = ctx.parsed.x;
                                return ` ${val > 0 ? "+" : ""}${val} pp impact on estimated risk`;
                            },
                        },
                    },
                },
                scales: {
                    x: {
                        ticks: { callback: (v) => (v > 0 ? "+" : "") + v + " pp" },
                    },
                },
            },
        });
    }
}
