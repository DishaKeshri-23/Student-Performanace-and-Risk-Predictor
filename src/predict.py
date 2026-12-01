"""Inference engine, risk factor diagnostics, and CLI for student predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import (
    ALL_FEATURES,
    CLASSIFIER_MODEL_PATH,
    FEATURE_SPECS,
    REGRESSOR_MODEL_PATH,
    RISK_LABELS,
)


def _score_to_grade(score: float) -> str:
    if score >= 90:
        return "A"
    if score >= 80:
        return "B"
    if score >= 70:
        return "C"
    if score >= 60:
        return "D"
    return "F"


def _analyze_student_factors(student: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Identify key risk drivers and actionable intervention recommendations."""
    drivers: list[str] = []
    recommendations: list[str] = []

    attendance = float(student.get("attendance_rate", 80.0))
    study_hours = float(student.get("study_hours_per_week", 14.0))
    midterm = float(student.get("midterm_score", 70.0))
    assignments = float(student.get("assignment_completion_rate", 80.0))
    quiz = float(student.get("quiz_average", 70.0))
    missed = int(float(student.get("missed_deadlines", 0)))
    sleep = float(student.get("sleep_hours_per_night", 7.0))
    internet = str(student.get("internet_access", "Reliable"))
    tutoring = str(student.get("tutoring_support", "No"))
    extracurricular = str(student.get("extracurricular_load", "Moderate"))

    if attendance < 75.0:
        drivers.append(f"Low class attendance ({attendance:.1f}%)")
        recommendations.append("Set up an attendance check-in plan to lift attendance above 85%.")
    if missed >= 3:
        drivers.append(f"Frequent missed deadlines ({missed} missed)")
        recommendations.append("Use weekly milestone reminders and break assignments into smaller chunks.")
    if assignments < 75.0:
        drivers.append(f"Incomplete coursework ({assignments:.1f}% completion)")
        recommendations.append("Prioritize pending assignments to recover consistent formative credit.")
    if midterm < 60.0 or quiz < 60.0:
        drivers.append(f"Weak exam/quiz mastery (Midterm {midterm:.1f}%, Quiz {quiz:.1f}%)")
        if tutoring == "No":
            recommendations.append("Enroll in peer tutoring or faculty office hours for core concept review.")
        else:
            recommendations.append("Switch tutoring sessions toward targeted practice tests and error review.")
    if study_hours < 8.0:
        drivers.append(f"Low weekly study time ({study_hours:.1f} hrs/week)")
        recommendations.append("Add structured study blocks to reach at least 10-12 focused hours per week.")
    if sleep < 6.0:
        drivers.append(f"Sleep deficit ({sleep:.1f} hrs/night)")
        recommendations.append("Stabilize sleep schedule toward 7+ hours/night to improve retention and exam focus.")
    if internet in ("Limited", "None"):
        drivers.append(f"Constrained internet access ({internet})")
        recommendations.append("Provide offline study packets or campus lab access for LMS resources.")
    if extracurricular == "High" and (midterm < 70.0 or study_hours < 12.0):
        drivers.append("High extracurricular load alongside academic pressure")
        recommendations.append("Temporarily scale back extracurricular commitments until grades stabilize.")

    if not drivers:
        drivers.append("Consistent attendance, coursework, and assessment performance")
    if not recommendations:
        recommendations.append("Maintain current study routine and continue periodic self-testing.")

    return drivers, recommendations


class StudentRiskPredictor:
    """Loads trained regression & classification pipelines and runs inference."""

    def __init__(
        self,
        regressor_path: Path = REGRESSOR_MODEL_PATH,
        classifier_path: Path = CLASSIFIER_MODEL_PATH,
    ) -> None:
        if not regressor_path.exists() or not classifier_path.exists():
            raise FileNotFoundError(
                "Trained models not found. Run `python main.py train` first to build model artifacts."
            )
        self.regressor = joblib.load(regressor_path)
        self.classifier = joblib.load(classifier_path)

    def predict_one(self, student: dict[str, Any]) -> dict[str, Any]:
        """Predict final score, risk level, class probabilities, and diagnostics for one student."""
        row = {feat: student.get(feat, FEATURE_SPECS[feat]["default"]) for feat in ALL_FEATURES}
        df = pd.DataFrame([row])

        pred_score = float(np.clip(self.regressor.predict(df)[0], 0.0, 100.0))
        pred_risk = str(self.classifier.predict(df)[0])

        classes = [str(c) for c in self.classifier.classes_]
        probs_raw = self.classifier.predict_proba(df)[0]
        prob_map = {label: 0.0 for label in RISK_LABELS}
        for cls_name, prob in zip(classes, probs_raw):
            prob_map[cls_name] = round(float(prob), 4)

        drivers, recommendations = _analyze_student_factors(row)

        return {
            "predicted_final_score": round(pred_score, 2),
            "predicted_grade": _score_to_grade(pred_score),
            "risk_level": pred_risk,
            "risk_probabilities": prob_map,
            "key_risk_factors": drivers,
            "recommendations": recommendations,
        }

    def predict_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        """Run predictions on a DataFrame containing student feature columns."""
        missing_cols = [col for col in ALL_FEATURES if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required feature columns: {missing_cols}")

        features_df = df[ALL_FEATURES].copy()
        scores = np.clip(self.regressor.predict(features_df), 0.0, 100.0)
        risks = self.classifier.predict(features_df)
        probs = self.classifier.predict_proba(features_df)
        classes = [str(c) for c in self.classifier.classes_]

        out = df.copy()
        out["predicted_final_score"] = np.round(scores, 2)
        out["predicted_grade"] = [_score_to_grade(float(s)) for s in scores]
        out["predicted_risk_level"] = risks
        for idx, cls_name in enumerate(classes):
            out[f"prob_{cls_name.lower()}_risk"] = np.round(probs[:, idx], 4)
        return out


def _prompt_interactive() -> dict[str, Any]:
    print("\nEnter student details (press Enter to accept the default shown in brackets):")
    student: dict[str, Any] = {}
    for feat in ALL_FEATURES:
        spec = FEATURE_SPECS[feat]
        default = spec["default"]
        if "choices" in spec:
            choices_str = "/".join(spec["choices"])
            raw = input(f"  {spec['label']} [{choices_str}] (default {default}): ").strip()
            student[feat] = raw if raw in spec["choices"] else default
        else:
            raw = input(f"  {spec['label']} [{spec['min']}-{spec['max']}] (default {default}): ").strip()
            if raw == "":
                student[feat] = default
            else:
                val = float(raw)
                student[feat] = max(float(spec["min"]), min(float(spec["max"]), val))
    return student


def run_cli(args: argparse.Namespace) -> None:
    predictor = StudentRiskPredictor()

    if args.input_csv:
        df = pd.read_csv(args.input_csv)
        result_df = predictor.predict_batch(df)
        out_path = Path(args.output_csv) if args.output_csv else Path(args.input_csv).with_name("predictions.csv")
        result_df.to_csv(out_path, index=False)
        print(f"Saved {len(result_df)} batch predictions to {out_path}")
        return

    if args.json:
        student = json.loads(args.json)
    elif args.interactive:
        student = _prompt_interactive()
    else:
        # Default sample profile for quick smoke test
        student = {feat: spec["default"] for feat, spec in FEATURE_SPECS.items()}

    result = predictor.predict_one(student)
    print(json.dumps(result, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict student performance and academic risk.")
    parser.add_argument("--interactive", action="store_true", help="Prompt for student features interactively.")
    parser.add_argument("--json", type=str, help="JSON string of student features.")
    parser.add_argument("--input-csv", type=str, help="CSV file for batch prediction.")
    parser.add_argument("--output-csv", type=str, help="Output CSV path for batch prediction.")
    args = parser.parse_args()
    run_cli(args)


if __name__ == "__main__":
    main()
