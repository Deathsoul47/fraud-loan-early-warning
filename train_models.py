"""Model training, imbalance handling, and plain-English evaluation.

Trains two models on the sample financial dataset:
1. A baseline Random Forest model (using balanced class weights).
2. A small Artificial Neural Network (scikit-learn MLPClassifier) trained on
   class-balanced training data.

Evaluates both models on the same untouched, realistic test set and prints
an easy-to-read comparison summary in plain English.
"""

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils import resample

from data_generator import (
    DEFAULT_DATA_PATH,
    FEATURE_COLUMNS,
    PROJECT_ROOT,
    TARGET_COLUMN,
    load_or_create_dataset,
)

MODELS_DIR = PROJECT_ROOT / "models"
BASELINE_MODEL_PATH = MODELS_DIR / "baseline_random_forest.joblib"
NEURAL_NET_MODEL_PATH = MODELS_DIR / "neural_network.joblib"
COMPARISON_PATH = MODELS_DIR / "model_comparison.json"


def _balance_training_data(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Balance the training set so the Neural Network learns risky cases well.

    In financial data, risky cases are much rarer than safe ones. If we do not
    balance the training data, a neural network can become lazy and predict
    'Safe' almost every time. We upsample risky rows ONLY in the training split
    so the test set remains realistic and untouched.
    """
    train_df = X_train.copy()
    train_df[TARGET_COLUMN] = y_train.values

    safe_rows = train_df[train_df[TARGET_COLUMN] == 0]
    risky_rows = train_df[train_df[TARGET_COLUMN] == 1]

    if len(risky_rows) == 0 or len(safe_rows) == 0:
        return X_train, y_train

    risky_upsampled = resample(
        risky_rows,
        replace=True,
        n_samples=len(safe_rows),
        random_state=random_state,
    )

    balanced_df = pd.concat([safe_rows, risky_upsampled], ignore_index=True)
    balanced_df = balanced_df.sample(frac=1.0, random_state=random_state).reset_index(
        drop=True
    )

    return balanced_df[FEATURE_COLUMNS], balanced_df[TARGET_COLUMN]


def _evaluate_model(
    model_name: str,
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> Dict[str, Any]:
    """Evaluate a trained classifier using clear, business-friendly metrics."""
    y_pred = model.predict(X_test)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()

    total_risky = int(tp + fn)
    total_safe = int(tn + fp)

    accuracy = float(accuracy_score(y_test, y_pred))
    balanced_acc = float(balanced_accuracy_score(y_test, y_pred))
    risky_caught_rate = float(recall_score(y_test, y_pred, zero_division=0))
    precision = float(precision_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    false_alarm_rate = float(fp / max(total_safe, 1))

    return {
        "model_name": model_name,
        "accuracy_pct": round(accuracy * 100.0, 1),
        "balanced_accuracy_pct": round(balanced_acc * 100.0, 1),
        "risky_caught_pct": round(risky_caught_rate * 100.0, 1),
        "precision_pct": round(precision * 100.0, 1),
        "false_alarm_pct": round(false_alarm_rate * 100.0, 1),
        "f1_score": round(f1, 3),
        "true_safe": int(tn),
        "false_alarms": int(fp),
        "missed_risks": int(fn),
        "caught_risks": int(tp),
        "total_risky_in_test": total_risky,
        "total_safe_in_test": total_safe,
    }


def _build_plain_english_summary(
    rf_metrics: Dict[str, Any],
    nn_metrics: Dict[str, Any],
    dataset_stats: Dict[str, Any],
) -> str:
    """Create a friendly, jargon-free explanation of how both models performed."""
    total_risky = rf_metrics["total_risky_in_test"]
    rf_caught = rf_metrics["caught_risks"]
    nn_caught = nn_metrics["caught_risks"]

    if nn_caught > rf_caught:
        winner_line = (
            f"The Neural Network caught more risky cases ({nn_caught} out of {total_risky}) "
            f"than the Random Forest baseline ({rf_caught} out of {total_risky})."
        )
    elif rf_caught > nn_caught:
        winner_line = (
            f"The Random Forest baseline caught more risky cases ({rf_caught} out of {total_risky}) "
            f"than the Neural Network ({nn_caught} out of {total_risky})."
        )
    else:
        winner_line = (
            f"Both models caught the exact same number of risky cases "
            f"({rf_caught} out of {total_risky})."
        )

    return (
        f"Out of {dataset_stats['total_records']:,} sample cases, only "
        f"{dataset_stats['risky_pct']:.1f}% were actually risky—just like in real banking. "
        f"Because risky cases are rare, we balanced the training examples so neither model "
        f"would ignore warning signs. When tested on {dataset_stats['test_records']:,} unseen cases, "
        f"the Random Forest was right {rf_metrics['accuracy_pct']}% of the time overall and "
        f"caught {rf_metrics['risky_caught_pct']}% of risky cases, while the Neural Network was right "
        f"{nn_metrics['accuracy_pct']}% of the time overall and caught {nn_metrics['risky_caught_pct']}% "
        f"of risky cases. {winner_line}"
    )


def train_and_save_models(
    data_path: Path = DEFAULT_DATA_PATH,
    force_regenerate_data: bool = False,
) -> Dict[str, Any]:
    """Load data, train both models safely, evaluate them, and save to disk."""
    df = load_or_create_dataset(
        filepath=data_path,
        force_regenerate=force_regenerate_data,
    )

    # Check and handle any missing values safely
    if df[FEATURE_COLUMNS].isna().any().any():
        df[FEATURE_COLUMNS] = df[FEATURE_COLUMNS].fillna(df[FEATURE_COLUMNS].median())
    df = df.dropna(subset=[TARGET_COLUMN]).reset_index(drop=True)

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN].astype(int)

    # Strict featurization ordering: split BEFORE any scaling or resampling
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        stratify=y,
        random_state=42,
    )

    # 1. Baseline Model: Random Forest with built-in balanced class weights
    baseline_rf = RandomForestClassifier(
        n_estimators=150,
        max_depth=8,
        min_samples_leaf=4,
        class_weight="balanced",
        random_state=42,
    )
    baseline_rf.fit(X_train, y_train)

    # 2. Small Artificial Neural Network: Pipeline(Scaler + MLPClassifier)
    #    trained on class-balanced training data (never touching X_test)
    X_train_bal, y_train_bal = _balance_training_data(X_train, y_train, random_state=42)

    neural_net = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=(32, 16),
                    activation="relu",
                    alpha=0.01,
                    max_iter=500,
                    early_stopping=True,
                    n_iter_no_change=15,
                    random_state=42,
                ),
            ),
        ]
    )
    neural_net.fit(X_train_bal, y_train_bal)

    # Evaluate both models on the exact same untouched, realistic test split
    rf_metrics = _evaluate_model("Random Forest (Baseline)", baseline_rf, X_test, y_test)
    nn_metrics = _evaluate_model("Neural Network (MLP)", neural_net, X_test, y_test)

    total_records = len(df)
    risky_records = int(y.sum())
    safe_records = total_records - risky_records

    dataset_stats = {
        "total_records": total_records,
        "safe_records": safe_records,
        "risky_records": risky_records,
        "risky_pct": round((risky_records / total_records) * 100.0, 1),
        "train_records": len(X_train),
        "balanced_train_records": len(X_train_bal),
        "test_records": len(X_test),
    }

    # Feature importance from Random Forest for friendly insight
    feature_importance = {
        col: round(float(imp) * 100.0, 1)
        for col, imp in zip(FEATURE_COLUMNS, baseline_rf.feature_importances_)
    }

    summary_text = _build_plain_english_summary(rf_metrics, nn_metrics, dataset_stats)

    report = {
        "dataset_stats": dataset_stats,
        "models": {
            "random_forest": rf_metrics,
            "neural_network": nn_metrics,
        },
        "feature_importance_pct": feature_importance,
        "plain_english_summary": summary_text,
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(baseline_rf, BASELINE_MODEL_PATH)
    joblib.dump(neural_net, NEURAL_NET_MODEL_PATH)
    COMPARISON_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def ensure_models_ready() -> Tuple[Any, Any, Dict[str, Any]]:
    """Load trained models and report, or train automatically on first run."""
    if (
        not BASELINE_MODEL_PATH.exists()
        or not NEURAL_NET_MODEL_PATH.exists()
        or not COMPARISON_PATH.exists()
    ):
        train_and_save_models()

    rf_model = joblib.load(BASELINE_MODEL_PATH)
    nn_model = joblib.load(NEURAL_NET_MODEL_PATH)
    report = json.loads(COMPARISON_PATH.read_text(encoding="utf-8"))
    return rf_model, nn_model, report


def print_plain_english_report(report: Dict[str, Any]) -> None:
    """Print an easy-to-read model comparison summary to the terminal."""
    stats = report["dataset_stats"]
    rf = report["models"]["random_forest"]
    nn = report["models"]["neural_network"]

    print("\n" + "=" * 62)
    print("  FRAUD & LOAN DEFAULT EARLY-WARNING ENGINE: TRAINING REPORT")
    print("=" * 62)
    print(
        f"Sample Data: {stats['total_records']:,} records "
        f"({stats['safe_records']:,} safe, {stats['risky_records']:,} risky / {stats['risky_pct']}%)"
    )
    print(
        f"Split: {stats['train_records']:,} for learning "
        f"(balanced to {stats['balanced_train_records']:,} for the Neural Network) | "
        f"{stats['test_records']:,} held out for testing"
    )
    print("-" * 62)

    for m in (rf, nn):
        print(f"\nModel: {m['model_name']}")
        print(f"  * Overall Accuracy:    {m['accuracy_pct']}% of all test cases predicted right")
        print(
            f"  * Risky Cases Caught:  {m['risky_caught_pct']}% "
            f"({m['caught_risks']} out of {m['total_risky_in_test']} truly risky cases spotted)"
        )
        print(
            f"  * False Alarms:        {m['false_alarm_pct']}% "
            f"({m['false_alarms']} safe cases flagged for review)"
        )

    print("\nPlain-English Summary:")
    print(f"  {report['plain_english_summary']}")
    print("=" * 62 + "\n")


if __name__ == "__main__":
    training_report = train_and_save_models()
    print_plain_english_report(training_report)
