from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


FEATURE_COLUMNS: List[str] = [
    "RevolvingUtilizationOfUnsecuredLines",
    "age",
    "NumberOfTime30-59DaysPastDueNotWorse",
    "DebtRatio",
    "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents",
]

TARGET_COLUMN = "SeriousDlqin2yrs"

DELINQUENCY_COLUMNS = [
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
]

CLIP_HIGH_COLUMNS = [
    "RevolvingUtilizationOfUnsecuredLines",
    "DebtRatio",
    "MonthlyIncome",
]

FEATURE_METADATA: Dict[str, Dict[str, object]] = {
    "RevolvingUtilizationOfUnsecuredLines": {
        "label": "Credit Utilization Ratio",
        "group": "Debt-related factors",
        "help": "Total balance on credit cards and personal lines divided by total credit limits (e.g., 0.25 = 25%).",
        "min": 0.0,
        "max": 10.0,
        "step": 0.01,
        "default": 0.28,
        "integer": False,
    },
    "age": {
        "label": "Applicant Age (Years)",
        "group": "Repayment history & profile",
        "help": "Age of the borrower in years (18 to 105).",
        "min": 18,
        "max": 105,
        "step": 1,
        "default": 36,
        "integer": True,
    },
    "MonthlyIncome": {
        "label": "Monthly Gross Income",
        "group": "Income-related factors",
        "help": "Gross monthly income in currency units (e.g., 5500).",
        "min": 0.0,
        "max": 1000000.0,
        "step": 100.0,
        "default": 5500.0,
        "integer": False,
    },
    "DebtRatio": {
        "label": "Debt-to-Income Ratio",
        "group": "Debt-related factors",
        "help": "Monthly debt payments and living obligations divided by monthly gross income (e.g., 0.30 = 30%).",
        "min": 0.0,
        "max": 20.0,
        "step": 0.01,
        "default": 0.30,
        "integer": False,
    },
    "NumberOfOpenCreditLinesAndLoans": {
        "label": "Open Credit Lines & Loans",
        "group": "Repayment history & profile",
        "help": "Total number of active loans and revolving credit lines.",
        "min": 0,
        "max": 60,
        "step": 1,
        "default": 6,
        "integer": True,
    },
    "NumberRealEstateLoansOrLines": {
        "label": "Real Estate / Mortgage Loans",
        "group": "Repayment history & profile",
        "help": "Number of mortgage and real estate credit lines.",
        "min": 0,
        "max": 30,
        "step": 1,
        "default": 1,
        "integer": True,
    },
    "NumberOfTime30-59DaysPastDueNotWorse": {
        "label": "30-59 Days Past Due Count",
        "group": "Delinquency indicators",
        "help": "Number of times 30-59 days past due in the last 2 years.",
        "min": 0,
        "max": 20,
        "step": 1,
        "default": 0,
        "integer": True,
    },
    "NumberOfTime60-89DaysPastDueNotWorse": {
        "label": "60-89 Days Past Due Count",
        "group": "Delinquency indicators",
        "help": "Number of times 60-89 days past due in the last 2 years.",
        "min": 0,
        "max": 20,
        "step": 1,
        "default": 0,
        "integer": True,
    },
    "NumberOfTimes90DaysLate": {
        "label": "90+ Days Late Count",
        "group": "Delinquency indicators",
        "help": "Number of times 90 days or more past due in the last 2 years.",
        "min": 0,
        "max": 20,
        "step": 1,
        "default": 0,
        "integer": True,
    },
    "NumberOfDependents": {
        "label": "Number of Dependents",
        "group": "Income-related factors",
        "help": "Number of dependents in household (excluding self).",
        "min": 0,
        "max": 20,
        "step": 1,
        "default": 1,
        "integer": True,
    },
}


class CreditDataCleaner(BaseEstimator, TransformerMixin):
    """
    Leak-free domain cleaner fitted strictly on training folds.

    - Converts sentinel delinquency codes (>= 96 in Give Me Some Credit) to NaN
      so downstream imputation uses training medians.
    - Clamps extreme upper-tail ratio/income outliers using training-fold quantiles.
    """

    def __init__(self, upper_quantile: float = 0.99) -> None:
        self.upper_quantile = upper_quantile
        self.upper_bounds_: Dict[str, float] = {}

    def fit(self, X: pd.DataFrame, y=None):  # noqa: N803
        df = self._to_frame(X)
        self.upper_bounds_ = {}
        for col in CLIP_HIGH_COLUMNS:
            if col in df.columns:
                series = pd.to_numeric(df[col], errors="coerce").dropna()
                if not series.empty:
                    self.upper_bounds_[col] = float(
                        series.quantile(self.upper_quantile)
                    )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:  # noqa: N803
        df = self._to_frame(X).copy()
        for col in FEATURE_COLUMNS:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        # Replace Give Me Some Credit sentinel codes (96, 98) with NaN for imputation
        for col in DELINQUENCY_COLUMNS:
            if col in df.columns:
                df.loc[df[col] >= 96, col] = np.nan
                df.loc[df[col] < 0, col] = np.nan

        if "age" in df.columns:
            df.loc[df["age"] < 18, "age"] = np.nan

        for col, bound in self.upper_bounds_.items():
            if col in df.columns:
                df[col] = df[col].clip(lower=0.0, upper=bound)

        return df[FEATURE_COLUMNS]

    @staticmethod
    def _to_frame(X) -> pd.DataFrame:  # noqa: N803
        if isinstance(X, pd.DataFrame):
            return X[FEATURE_COLUMNS]
        return pd.DataFrame(X, columns=FEATURE_COLUMNS)
