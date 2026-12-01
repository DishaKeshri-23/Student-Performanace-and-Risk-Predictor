"""Feature engineering and scikit-learn preprocessing pipeline."""

from __future__ import annotations

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import ALL_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES


class StudentFeatureEngineer(BaseEstimator, TransformerMixin):
    """Derive domain-specific academic engagement and stability features."""

    ENGINEERED_NUMERIC_FEATURES = [
        "engagement_index",
        "assessment_momentum",
        "deadline_discipline",
    ]

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X[ALL_FEATURES].copy()

        # Coerce numeric columns cleanly if passed from JSON/CLI
        for col in NUMERIC_FEATURES:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        attendance = df["attendance_rate"].fillna(80.0)
        study_hours = df["study_hours_per_week"].fillna(14.0)
        lms_logins = df["lms_logins_per_week"].fillna(9.0)
        midterm = df["midterm_score"].fillna(70.0)
        quiz = df["quiz_average"].fillna(70.0)
        assignments = df["assignment_completion_rate"].fillna(80.0)
        missed = df["missed_deadlines"].fillna(1.0)

        df["engagement_index"] = (
            0.45 * (attendance / 100.0)
            + 0.30 * (study_hours.clip(0, 40) / 40.0)
            + 0.25 * (lms_logins.clip(0, 30) / 30.0)
        )
        df["assessment_momentum"] = 0.60 * midterm + 0.40 * quiz
        df["deadline_discipline"] = (assignments / 100.0) / (1.0 + missed.clip(lower=0))
        return df


def build_preprocessor() -> Pipeline:
    """Build full preprocessing pipeline with feature engineering, imputation, scaling, and encoding."""
    numeric_cols = NUMERIC_FEATURES + StudentFeatureEngineer.ENGINEERED_NUMERIC_FEATURES

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_cols),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )

    return Pipeline(
        steps=[
            ("feature_engineer", StudentFeatureEngineer()),
            ("column_transformer", column_transformer),
        ]
    )
