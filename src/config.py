"""Central configuration for paths, features, and model settings."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "student_data.csv"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

REGRESSOR_MODEL_PATH = MODELS_DIR / "performance_regressor.joblib"
CLASSIFIER_MODEL_PATH = MODELS_DIR / "risk_classifier.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

NUMERIC_FEATURES = [
    "attendance_rate",
    "study_hours_per_week",
    "previous_gpa",
    "midterm_score",
    "assignment_completion_rate",
    "quiz_average",
    "lms_logins_per_week",
    "sleep_hours_per_night",
    "missed_deadlines",
]

CATEGORICAL_FEATURES = [
    "tutoring_support",
    "internet_access",
    "extracurricular_load",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

REGRESSION_TARGET = "final_score"
CLASSIFICATION_TARGET = "risk_level"
RISK_LABELS = ["Low", "Medium", "High"]

RANDOM_STATE = 42
DEFAULT_DATASET_SIZE = 2000

FEATURE_SPECS = {
    "attendance_rate": {"min": 0.0, "max": 100.0, "default": 82.0, "label": "Attendance Rate (%)"},
    "study_hours_per_week": {"min": 0.0, "max": 60.0, "default": 14.0, "label": "Study Hours / Week"},
    "previous_gpa": {"min": 0.0, "max": 4.0, "default": 3.0, "label": "Previous GPA (0-4)"},
    "midterm_score": {"min": 0.0, "max": 100.0, "default": 72.0, "label": "Midterm Score (%)"},
    "assignment_completion_rate": {"min": 0.0, "max": 100.0, "default": 85.0, "label": "Assignment Completion (%)"},
    "quiz_average": {"min": 0.0, "max": 100.0, "default": 74.0, "label": "Quiz Average (%)"},
    "lms_logins_per_week": {"min": 0, "max": 50, "default": 9, "label": "LMS Logins / Week"},
    "sleep_hours_per_night": {"min": 3.0, "max": 12.0, "default": 7.0, "label": "Sleep Hours / Night"},
    "missed_deadlines": {"min": 0, "max": 20, "default": 1, "label": "Missed Deadlines"},
    "tutoring_support": {"choices": ["Yes", "No"], "default": "No", "label": "Tutoring Support"},
    "internet_access": {"choices": ["Reliable", "Limited", "None"], "default": "Reliable", "label": "Internet Access"},
    "extracurricular_load": {"choices": ["Low", "Moderate", "High"], "default": "Moderate", "label": "Extracurricular Load"},
}
