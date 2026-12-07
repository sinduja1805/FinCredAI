import os
from typing import Any, Dict, List, Tuple

import pandas as pd


REQUIRED_COLUMNS = ("Date", "Description", "Type", "Amount")
OPTIONAL_COLUMNS = ("Category",)
ALLOWED_TYPES = {"income": "Income", "expense": "Expense"}


class TransactionValidationError(Exception):
    """Raised when an uploaded transaction file fails structural or data validation."""

    def __init__(self, message: str, errors: List[str] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.errors = errors or [message]


def allowed_file(filename: str, allowed_extensions: set[str]) -> bool:
    """Return True if filename has an allowed extension."""
    if not filename or "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[1].lower()
    return ext in allowed_extensions


def _normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Match expected column names case-insensitively after stripping whitespace."""
    canonical_map = {col.lower(): col for col in (*REQUIRED_COLUMNS, *OPTIONAL_COLUMNS)}
    renamed = {}
    seen_targets: set[str] = set()
    for raw_col in df.columns:
        clean = str(raw_col).strip()
        key = clean.lower()
        if key in canonical_map:
            target = canonical_map[key]
            if target in seen_targets:
                raise TransactionValidationError(
                    f"Duplicate column detected for '{target}'."
                )
            seen_targets.add(target)
            renamed[raw_col] = target
        else:
            renamed[raw_col] = clean
    return df.rename(columns=renamed)


def load_and_validate_transactions(filepath: str) -> Dict[str, Any]:
    """
    Load a CSV or Excel (.xlsx) transaction file and strictly validate its contents.

    Returns a dictionary with:
        - transactions: list of cleaned transaction dicts
        - row_count: int
        - has_categories: bool
        - columns_detected: list of column names
    Raises TransactionValidationError on any invalid input.
    """
    if not os.path.exists(filepath):
        raise TransactionValidationError("Uploaded file could not be found on disk.")

    if os.path.getsize(filepath) == 0:
        raise TransactionValidationError("The uploaded file is empty (0 bytes).")

    ext = os.path.splitext(filepath)[1].lower()
    try:
        if ext == ".csv":
            df = pd.read_csv(filepath, dtype=str, keep_default_na=True)
        elif ext == ".xlsx":
            df = pd.read_excel(filepath, dtype=str, engine="openpyxl")
        else:
            raise TransactionValidationError(
                f"Unsupported file format '{ext}'. Please upload a .csv or .xlsx file."
            )
    except TransactionValidationError:
        raise
    except pd.errors.EmptyDataError as exc:
        raise TransactionValidationError(
            "The uploaded CSV file contains no data or headers."
        ) from exc
    except Exception as exc:
        raise TransactionValidationError(
            f"Unable to read file '{os.path.basename(filepath)}': {exc}"
        ) from exc

    if df.empty and len(df.columns) == 0:
        raise TransactionValidationError("The uploaded dataset is completely empty.")

    df = _normalize_column_names(df)

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise TransactionValidationError(
            f"Missing required column(s): {', '.join(missing_cols)}. "
            f"Expected columns: {', '.join(REQUIRED_COLUMNS)}."
        )

    # Drop rows that are completely blank across all required columns
    df_clean = df.dropna(how="all", subset=list(REQUIRED_COLUMNS)).copy()
    if df_clean.empty:
        raise TransactionValidationError(
            "The uploaded file has headers but contains zero transaction rows."
        )

    has_category_col = "Category" in df_clean.columns
    errors: List[str] = []
    validated_rows: List[Dict[str, Any]] = []
    non_empty_categories = 0

    for idx, row in df_clean.iterrows():
        row_num = int(idx) + 2  # Account for 1-based indexing + header row
        raw_date = row.get("Date")
        raw_desc = row.get("Description")
        raw_type = row.get("Type")
        raw_amount = row.get("Amount")

        # Validate Date
        if pd.isna(raw_date) or str(raw_date).strip() == "":
            errors.append(f"Row {row_num}: Missing Date value.")
            continue
        parsed_date = pd.to_datetime(str(raw_date).strip(), errors="coerce")
        if pd.isna(parsed_date):
            errors.append(
                f"Row {row_num}: Invalid Date '{str(raw_date).strip()}'."
            )
            continue

        # Validate Description
        if pd.isna(raw_desc) or str(raw_desc).strip() == "":
            errors.append(f"Row {row_num}: Missing Description value.")
            continue
        description = str(raw_desc).strip()

        # Validate Type
        if pd.isna(raw_type) or str(raw_type).strip() == "":
            errors.append(f"Row {row_num}: Missing Type value (must be Income or Expense).")
            continue
        type_key = str(raw_type).strip().lower()
        if type_key not in ALLOWED_TYPES:
            errors.append(
                f"Row {row_num}: Invalid Type '{str(raw_type).strip()}'. "
                "Allowed values are 'Income' or 'Expense'."
            )
            continue
        tx_type = ALLOWED_TYPES[type_key]

        # Validate Amount
        if pd.isna(raw_amount) or str(raw_amount).strip() == "":
            errors.append(f"Row {row_num}: Missing Amount value.")
            continue
        amount_str = str(raw_amount).strip().replace(",", "")
        try:
            amount = float(amount_str)
        except ValueError:
            errors.append(
                f"Row {row_num}: Invalid non-numeric Amount '{raw_amount}'."
            )
            continue

        if pd.isna(amount) or amount <= 0 or not pd.notna(amount):
            errors.append(
                f"Row {row_num}: Amount must be a positive number greater than 0 (got {amount_str})."
            )
            continue

        category_val = None
        if has_category_col:
            raw_cat = row.get("Category")
            if not pd.isna(raw_cat) and str(raw_cat).strip() != "":
                category_val = str(raw_cat).strip()
                non_empty_categories += 1

        validated_rows.append(
            {
                "Date": parsed_date.strftime("%Y-%m-%d"),
                "Description": description,
                "Type": tx_type,
                "Amount": round(amount, 2),
                "Category": category_val,
            }
        )

    if errors:
        preview_errors = errors[:8]
        extra = len(errors) - len(preview_errors)
        summary = f"Validation failed with {len(errors)} issue(s)."
        if extra > 0:
            preview_errors.append(f"...and {extra} more validation error(s).")
        raise TransactionValidationError(summary, errors=preview_errors)

    if not validated_rows:
        raise TransactionValidationError("No valid transactions could be parsed.")

    # Require at least one valid category if Category column is present, else mark False
    has_categories = has_category_col and non_empty_categories > 0

    return {
        "transactions": validated_rows,
        "row_count": len(validated_rows),
        "has_categories": has_categories,
        "columns_detected": [
            c for c in (*REQUIRED_COLUMNS, *OPTIONAL_COLUMNS) if c in df_clean.columns
        ],
    }
