"""Train, compare, evaluate, and save student performance and risk prediction models."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from src.config import (
    ALL_FEATURES,
    CLASSIFICATION_TARGET,
    CLASSIFIER_MODEL_PATH,
    METADATA_PATH,
    MODELS_DIR,
    RANDOM_STATE,
    RAW_DATA_PATH,
    REGRESSION_TARGET,
    REGRESSOR_MODEL_PATH,
    REPORTS_DIR,
    RISK_LABELS,
)
from src.data_generator import save_dataset
from src.preprocessing import build_preprocessor

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _regressor_candidates() -> dict[str, object]:
    return {
        "Ridge": Ridge(alpha=1.0),
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=200, max_depth=12, min_samples_leaf=3, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "GradientBoostingRegressor": GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.06, max_depth=3, random_state=RANDOM_STATE
        ),
    }


def _classifier_candidates() -> dict[str, object]:
    return {
        "LogisticRegression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "RandomForestClassifier": RandomForestClassifier(
            n_estimators=250, max_depth=12, min_samples_leaf=2, class_weight="balanced",
            random_state=RANDOM_STATE, n_jobs=-1,
        ),
        "GradientBoostingClassifier": GradientBoostingClassifier(
            n_estimators=180, learning_rate=0.06, max_depth=3, random_state=RANDOM_STATE
        ),
    }


def _select_and_fit_regressor(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[str, Pipeline, dict]:
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_results: dict[str, float] = {}
    best_name = ""
    best_rmse = float("inf")
    best_pipeline: Pipeline | None = None

    for name, estimator in _regressor_candidates().items():
        pipe = Pipeline([("preprocessor", build_preprocessor()), ("model", estimator)])
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="neg_root_mean_squared_error")
        mean_rmse = float(-scores.mean())
        cv_results[name] = round(mean_rmse, 4)
        if mean_rmse < best_rmse:
            best_rmse = mean_rmse
            best_name = name
            best_pipeline = pipe

    assert best_pipeline is not None
    best_pipeline.fit(X_train, y_train)
    preds = best_pipeline.predict(X_test)

    perm = permutation_importance(
        best_pipeline, X_test, y_test, n_repeats=8, random_state=RANDOM_STATE, scoring="r2"
    )
    importance = {
        feat: round(float(val), 4)
        for feat, val in sorted(zip(ALL_FEATURES, perm.importances_mean), key=lambda x: x[1], reverse=True)
    }

    metrics = {
        "selected_model": best_name,
        "cv_rmse_comparison": cv_results,
        "test_rmse": round(float(root_mean_squared_error(y_test, preds)), 4),
        "test_mae": round(float(mean_absolute_error(y_test, preds)), 4),
        "test_r2": round(float(r2_score(y_test, preds)), 4),
        "feature_importance": importance,
    }
    return best_name, best_pipeline, metrics


def _select_and_fit_classifier(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[str, Pipeline, dict, np.ndarray]:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_results: dict[str, float] = {}
    best_name = ""
    best_f1 = -1.0
    best_pipeline: Pipeline | None = None

    for name, estimator in _classifier_candidates().items():
        pipe = Pipeline([("preprocessor", build_preprocessor()), ("model", estimator)])
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1_macro")
        mean_f1 = float(scores.mean())
        cv_results[name] = round(mean_f1, 4)
        if mean_f1 > best_f1:
            best_f1 = mean_f1
            best_name = name
            best_pipeline = pipe

    assert best_pipeline is not None
    best_pipeline.fit(X_train, y_train)
    preds = best_pipeline.predict(X_test)

    cm = confusion_matrix(y_test, preds, labels=RISK_LABELS)
    report = classification_report(y_test, preds, labels=RISK_LABELS, output_dict=True, zero_division=0)
    perm = permutation_importance(
        best_pipeline, X_test, y_test, n_repeats=8, random_state=RANDOM_STATE, scoring="f1_macro"
    )
    importance = {
        feat: round(float(val), 4)
        for feat, val in sorted(zip(ALL_FEATURES, perm.importances_mean), key=lambda x: x[1], reverse=True)
    }

    metrics = {
        "selected_model": best_name,
        "cv_f1_macro_comparison": cv_results,
        "test_accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "test_f1_macro": round(float(f1_score(y_test, preds, average="macro")), 4),
        "test_f1_weighted": round(float(f1_score(y_test, preds, average="weighted")), 4),
        "classification_report": report,
        "feature_importance": importance,
    }
    return best_name, best_pipeline, metrics, cm


def _save_evaluation_plots(
    y_reg_test: pd.Series,
    reg_preds: np.ndarray,
    cm: np.ndarray,
    reg_importance: dict[str, float],
    clf_importance: dict[str, float],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    fig.suptitle("Student Performance & Risk Predictor - Evaluation Summary", fontsize=14, fontweight="bold")

    # 1. Actual vs Predicted Score
    ax = axes[0, 0]
    ax.scatter(y_reg_test, reg_preds, alpha=0.45, color="#2563eb", edgecolors="none")
    lims = [min(float(y_reg_test.min()), float(reg_preds.min())), max(float(y_reg_test.max()), float(reg_preds.max()))]
    ax.plot(lims, lims, "r--", linewidth=1.5, label="Ideal Fit")
    ax.set_title("Performance Regression: Actual vs Predicted")
    ax.set_xlabel("Actual Final Score")
    ax.set_ylabel("Predicted Final Score")
    ax.legend()
    ax.grid(alpha=0.25)

    # 2. Confusion Matrix
    ax = axes[0, 1]
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=RISK_LABELS, yticklabels=RISK_LABELS, ax=ax)
    ax.set_title("Risk Classification: Confusion Matrix")
    ax.set_xlabel("Predicted Risk")
    ax.set_ylabel("Actual Risk")

    # 3. Top Regression Features
    ax = axes[1, 0]
    top_reg = list(reg_importance.items())[:8][::-1]
    ax.barh([k for k, _ in top_reg], [v for _, v in top_reg], color="#0ea5e9")
    ax.set_title("Top Features - Performance Score (Permutation R2 Drop)")
    ax.set_xlabel("Importance")
    ax.grid(axis="x", alpha=0.25)

    # 4. Top Classification Features
    ax = axes[1, 1]
    top_clf = list(clf_importance.items())[:8][::-1]
    ax.barh([k for k, _ in top_clf], [v for _, v in top_clf], color="#f97316")
    ax.set_title("Top Features - Risk Level (Permutation F1 Drop)")
    ax.set_xlabel("Importance")
    ax.grid(axis="x", alpha=0.25)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def train_and_evaluate(
    data_path: Path = RAW_DATA_PATH,
    models_dir: Path = MODELS_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> dict:
    """Run full training, model selection, evaluation, and artifact persistence."""
    if not data_path.exists():
        print(f"Dataset not found at {data_path}. Generating default dataset...")
        save_dataset(output_path=data_path)

    df = pd.read_csv(data_path)
    X = df[ALL_FEATURES]
    y_reg = df[REGRESSION_TARGET]
    y_clf = df[CLASSIFICATION_TARGET]

    X_train, X_test, y_reg_train, y_reg_test, y_clf_train, y_clf_test = train_test_split(
        X, y_reg, y_clf, test_size=0.2, random_state=RANDOM_STATE, stratify=y_clf
    )

    reg_name, reg_model, reg_metrics = _select_and_fit_regressor(X_train, y_reg_train, X_test, y_reg_test)
    clf_name, clf_model, clf_metrics, cm = _select_and_fit_classifier(X_train, y_clf_train, X_test, y_clf_test)

    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    regressor_path = models_dir / REGRESSOR_MODEL_PATH.name
    classifier_path = models_dir / CLASSIFIER_MODEL_PATH.name
    metadata_path = models_dir / METADATA_PATH.name

    joblib.dump(reg_model, regressor_path)
    joblib.dump(clf_model, classifier_path)

    reg_preds = reg_model.predict(X_test)
    plot_path = reports_dir / "evaluation_summary.png"
    _save_evaluation_plots(
        y_reg_test=y_reg_test,
        reg_preds=reg_preds,
        cm=cm,
        reg_importance=reg_metrics["feature_importance"],
        clf_importance=clf_metrics["feature_importance"],
        output_path=plot_path,
    )

    metadata = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_path": str(data_path),
        "n_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "features": ALL_FEATURES,
        "regression": reg_metrics,
        "classification": clf_metrics,
        "artifacts": {
            "regressor": str(regressor_path),
            "classifier": str(classifier_path),
            "evaluation_plot": str(plot_path),
        },
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"[Regression] Best: {reg_name} | RMSE={reg_metrics['test_rmse']} | MAE={reg_metrics['test_mae']} | R2={reg_metrics['test_r2']}")
    print(f"[Classification] Best: {clf_name} | Accuracy={clf_metrics['test_accuracy']} | Macro-F1={clf_metrics['test_f1_macro']}")
    print(f"Saved models to {models_dir} and evaluation plot to {plot_path}")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train student performance and risk prediction models.")
    parser.add_argument("--data", type=Path, default=RAW_DATA_PATH, help="Path to student dataset CSV.")
    args = parser.parse_args()
    train_and_evaluate(data_path=args.data)


if __name__ == "__main__":
    main()
