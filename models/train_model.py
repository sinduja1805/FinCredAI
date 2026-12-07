import json
import os
import sys
from datetime import datetime, timezone
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

# Allow running directly via `python models/train_model.py`
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from models.preprocessing import (  # noqa: E402
    DELINQUENCY_COLUMNS,
    FEATURE_COLUMNS,
    FEATURE_METADATA,
    TARGET_COLUMN,
    CreditDataCleaner,
)


RANDOM_STATE = 42
DATASET_PATH = os.path.join(BASE_DIR, "datasets", "give_me_some_credit_openml.csv")
SAVED_MODEL_DIR = os.path.join(BASE_DIR, "models", "saved_model")
MODEL_BUNDLE_PATH = os.path.join(SAVED_MODEL_DIR, "credit_risk_pipeline.joblib")
METADATA_PATH = os.path.join(SAVED_MODEL_DIR, "model_metadata.json")


def compute_eda_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute genuine exploratory statistics on the raw dataset before splitting."""
    target_counts = df[TARGET_COLUMN].astype(int).value_counts().to_dict()
    sentinel_counts = {
        col: int((df[col] >= 96).sum()) for col in DELINQUENCY_COLUMNS if col in df.columns
    }
    missing_counts = {col: int(df[col].isna().sum()) for col in df.columns}

    return {
        "dataset_name": "Give Me Some Credit (OpenML ID 43978)",
        "source_attribution": (
            "Kaggle 'Give Me Some Credit' benchmark subset hosted on OpenML (did=43978)."
        ),
        "raw_rows": int(len(df)),
        "num_features": len(FEATURE_COLUMNS),
        "target_column": TARGET_COLUMN,
        "target_distribution": {
            "no_delinquency_0": int(target_counts.get(0, 0)),
            "serious_delinquency_1": int(target_counts.get(1, 0)),
        },
        "duplicate_rows_detected": int(df.duplicated().sum()),
        "sentinel_96_98_counts": sentinel_counts,
        "missing_values_raw": missing_counts,
    }


def _extract_feature_importance(
    pipeline: Pipeline, model_key: str
) -> List[Dict[str, Any]]:
    """Extract normalized feature importance directly from the trained model."""
    clf = pipeline.named_steps["classifier"]
    if hasattr(clf, "feature_importances_"):
        raw_scores = np.asarray(clf.feature_importances_, dtype=float)
    elif hasattr(clf, "coef_"):
        raw_scores = np.abs(np.asarray(clf.coef_[0], dtype=float))
    else:
        raw_scores = np.zeros(len(FEATURE_COLUMNS), dtype=float)

    total = float(raw_scores.sum())
    normalized = raw_scores / total if total > 0 else raw_scores

    items = []
    for col, score in zip(FEATURE_COLUMNS, normalized):
        meta = FEATURE_METADATA[col]
        items.append(
            {
                "feature": col,
                "label": meta["label"],
                "group": meta["group"],
                "importance": round(float(score), 4),
                "importance_pct": round(float(score) * 100.0, 2),
            }
        )
    items.sort(key=lambda x: x["importance"], reverse=True)
    return items


def train_and_evaluate(dataset_path: str = DATASET_PATH) -> Dict[str, Any]:
    """Train, compare, evaluate, and persist the credit risk ML pipeline."""
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(
            f"Dataset not found at '{dataset_path}'. "
            "Place the labelled CSV dataset in the datasets/ folder first."
        )

    os.makedirs(SAVED_MODEL_DIR, exist_ok=True)
    raw_df = pd.read_csv(dataset_path)
    eda = compute_eda_summary(raw_df)

    # Drop exact duplicate rows before splitting
    df = raw_df.drop_duplicates().copy()
    df = df.dropna(subset=[TARGET_COLUMN])
    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)

    eda["cleaned_rows"] = int(len(df))

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    # Compute training-only cleaned medians for baseline reference in XAI
    cleaner_ref = CreditDataCleaner(upper_quantile=0.99).fit(X_train)
    X_train_cleaned = cleaner_ref.transform(X_train)
    train_medians = {
        col: round(float(X_train_cleaned[col].median()), 4) for col in FEATURE_COLUMNS
    }

    candidates = {
        "logistic_regression": (
            "Logistic Regression",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
        ),
        "decision_tree": (
            "Decision Tree Classifier",
            DecisionTreeClassifier(
                max_depth=6,
                min_samples_leaf=25,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
        ),
        "random_forest": (
            "Random Forest Classifier",
            RandomForestClassifier(
                n_estimators=200,
                max_depth=10,
                min_samples_leaf=10,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    comparison: List[Dict[str, Any]] = []
    trained_pipelines: Dict[str, Pipeline] = {}

    for key, (display_name, estimator) in candidates.items():
        pipe = Pipeline(
            steps=[
                ("cleaner", CreditDataCleaner(upper_quantile=0.99)),
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("classifier", estimator),
            ]
        )

        cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
        pipe.fit(X_train, y_train)
        trained_pipelines[key] = pipe

        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]

        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
        metrics = {
            "key": key,
            "name": display_name,
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
            "cv_roc_auc_mean": round(float(cv_auc.mean()), 4),
            "cv_roc_auc_std": round(float(cv_auc.std()), 4),
            "confusion_matrix": {
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
            },
        }
        comparison.append(metrics)

    # Select best model primarily by Test ROC-AUC, then F1-score
    comparison.sort(key=lambda m: (m["roc_auc"], m["f1_score"]), reverse=True)
    best_metrics = comparison[0]
    best_key = best_metrics["key"]
    best_pipeline = trained_pipelines[best_key]

    feature_importance = _extract_feature_importance(best_pipeline, best_key)

    bundle = {
        "pipeline": best_pipeline,
        "model_key": best_key,
        "model_name": best_metrics["name"],
        "feature_columns": FEATURE_COLUMNS,
        "train_medians": train_medians,
        "feature_importance": feature_importance,
    }
    joblib.dump(bundle, MODEL_BUNDLE_PATH)

    metadata = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "random_state": RANDOM_STATE,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "selected_model": best_metrics,
        "model_comparison": comparison,
        "eda": eda,
        "feature_columns": FEATURE_COLUMNS,
        "train_medians": train_medians,
        "feature_importance": feature_importance,
    }
    with open(METADATA_PATH, "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    return metadata


if __name__ == "__main__":
    result = train_and_evaluate()
    print("=== FinCred AI ML Training Complete ===")
    print(f"Selected Best Model: {result['selected_model']['name']}")
    print(f"Train Rows: {result['train_rows']} | Test Rows: {result['test_rows']}")
    print("\nModel Comparison (Test Set):")
    for m in result["model_comparison"]:
        print(
            f"  - {m['name']:26s} | AUC={m['roc_auc']:.4f} | "
            f"F1={m['f1_score']:.4f} | Acc={m['accuracy']:.4f} | "
            f"Prec={m['precision']:.4f} | Rec={m['recall']:.4f} | "
            f"CV_AUC={m['cv_roc_auc_mean']:.4f}±{m['cv_roc_auc_std']:.4f}"
        )
    print("\nTop 5 Global Feature Importances:")
    for item in result["feature_importance"][:5]:
        print(f"  - {item['label']:32s} ({item['group']}): {item['importance_pct']:.2f}%")
