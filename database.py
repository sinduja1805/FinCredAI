import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, Iterator, List, Optional


@contextmanager
def get_connection(db_path: str) -> Iterator[sqlite3.Connection]:
    """Open and reliably close a SQLite connection with row factory and FK checks."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def init_db(db_path: str) -> None:
    """Initialize SQLite schema for FinCred AI."""
    with get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS analysis_sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_token TEXT NOT NULL,
                filename TEXT NOT NULL,
                uploaded_at TEXT NOT NULL,
                row_count INTEGER NOT NULL,
                total_income REAL NOT NULL,
                total_expense REAL NOT NULL,
                total_savings REAL NOT NULL,
                savings_ratio REAL NOT NULL,
                income_to_expense_ratio REAL,
                financial_health REAL NOT NULL,
                health_label TEXT NOT NULL,
                has_categories INTEGER NOT NULL DEFAULT 0,
                analysis_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS transactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                analysis_id INTEGER NOT NULL,
                tx_date TEXT NOT NULL,
                description TEXT NOT NULL,
                tx_type TEXT NOT NULL,
                amount REAL NOT NULL,
                category TEXT,
                FOREIGN KEY (analysis_id) REFERENCES analysis_sessions(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS ml_predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_token TEXT NOT NULL,
                created_at TEXT NOT NULL,
                model_name TEXT NOT NULL,
                input_json TEXT NOT NULL,
                predicted_class INTEGER NOT NULL,
                risk_label TEXT NOT NULL,
                probability REAL NOT NULL,
                explanation_json TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_analysis_token
                ON analysis_sessions(session_token);
            CREATE INDEX IF NOT EXISTS idx_transactions_analysis
                ON transactions(analysis_id);
            CREATE INDEX IF NOT EXISTS idx_predictions_token
                ON ml_predictions(session_token);
            """
        )


def save_analysis(
    db_path: str,
    session_token: str,
    filename: str,
    analysis: Dict[str, Any],
    transactions: List[Dict[str, Any]],
) -> int:
    """Persist a transaction analysis summary and its validated rows."""
    now_iso = datetime.now(timezone.utc).isoformat()
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO analysis_sessions (
                session_token, filename, uploaded_at, row_count,
                total_income, total_expense, total_savings,
                savings_ratio, income_to_expense_ratio,
                financial_health, health_label, has_categories, analysis_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session_token,
                filename,
                now_iso,
                len(transactions),
                analysis["total_income"],
                analysis["total_expense"],
                analysis["total_savings"],
                analysis["savings_ratio"],
                analysis["income_to_expense_ratio"],
                analysis["financial_health"],
                analysis["health_label"],
                1 if analysis.get("has_categories") else 0,
                json.dumps(analysis),
            ),
        )
        analysis_id = int(cur.lastrowid)

        conn.executemany(
            """
            INSERT INTO transactions (
                analysis_id, tx_date, description, tx_type, amount, category
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    analysis_id,
                    row["Date"],
                    row["Description"],
                    row["Type"],
                    float(row["Amount"]),
                    row.get("Category"),
                )
                for row in transactions
            ],
        )
        return analysis_id


def get_analysis(
    db_path: str, analysis_id: int, session_token: str
) -> Optional[Dict[str, Any]]:
    """Retrieve a saved analysis owned by the given session token."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT * FROM analysis_sessions
            WHERE id = ? AND session_token = ?
            """,
            (analysis_id, session_token),
        ).fetchone()
        if row is None:
            return None

        tx_rows = conn.execute(
            """
            SELECT tx_date AS Date, description AS Description,
                   tx_type AS Type, amount AS Amount, category AS Category
            FROM transactions
            WHERE analysis_id = ?
            ORDER BY tx_date DESC, id DESC
            """,
            (analysis_id,),
        ).fetchall()

        payload = json.loads(row["analysis_json"])
        payload["analysis_id"] = row["id"]
        payload["filename"] = row["filename"]
        payload["uploaded_at"] = row["uploaded_at"]
        payload["row_count"] = row["row_count"]
        payload["transactions"] = [dict(tx) for tx in tx_rows]
        return payload


def list_session_analyses(
    db_path: str, session_token: str, limit: int = 10
) -> List[Dict[str, Any]]:
    """List recent analyses created in the current user session."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, filename, uploaded_at, row_count,
                   total_income, total_expense, total_savings,
                   financial_health, health_label
            FROM analysis_sessions
            WHERE session_token = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (session_token, limit),
        ).fetchall()
        return [dict(r) for r in rows]


def save_prediction(
    db_path: str,
    session_token: str,
    model_name: str,
    inputs: Dict[str, Any],
    predicted_class: int,
    risk_label: str,
    probability: float,
    explanation: Dict[str, Any],
) -> int:
    """Persist an ML credit risk prediction and its explanation."""
    now_iso = datetime.now(timezone.utc).isoformat()
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO ml_predictions (
                session_token, created_at, model_name, input_json,
                predicted_class, risk_label, probability, explanation_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session_token,
                now_iso,
                model_name,
                json.dumps(inputs),
                int(predicted_class),
                risk_label,
                float(probability),
                json.dumps(explanation),
            ),
        )
        return int(cur.lastrowid)


def get_prediction(
    db_path: str, prediction_id: int, session_token: str
) -> Optional[Dict[str, Any]]:
    """Retrieve a saved ML prediction owned by the given session token."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT * FROM ml_predictions
            WHERE id = ? AND session_token = ?
            """,
            (prediction_id, session_token),
        ).fetchone()
        if row is None:
            return None

        return {
            "id": row["id"],
            "created_at": row["created_at"],
            "model_name": row["model_name"],
            "inputs": json.loads(row["input_json"]),
            "predicted_class": row["predicted_class"],
            "risk_label": row["risk_label"],
            "probability": row["probability"],
            "explanation": json.loads(row["explanation_json"]),
        }
