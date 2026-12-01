"""End-to-end unit tests for data generation, preprocessing, training, and prediction."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ALL_FEATURES, CLASSIFICATION_TARGET, REGRESSION_TARGET, RISK_LABELS
from src.data_generator import generate_student_dataset, save_dataset
from src.predict import StudentRiskPredictor
from src.preprocessing import build_preprocessor
from src.train import train_and_evaluate


class StudentPipelineTests(unittest.TestCase):
    def test_dataset_generation_schema(self) -> None:
        df = generate_student_dataset(n_samples=150, random_state=7)
        self.assertEqual(len(df), 150)
        for col in ALL_FEATURES + [REGRESSION_TARGET, CLASSIFICATION_TARGET]:
            self.assertIn(col, df.columns)
        self.assertTrue(((df[REGRESSION_TARGET] >= 0) & (df[REGRESSION_TARGET] <= 100)).all())
        self.assertTrue(set(df[CLASSIFICATION_TARGET].unique()).issubset(set(RISK_LABELS)))

    def test_preprocessor_handles_missing_values(self) -> None:
        df = generate_student_dataset(n_samples=50, random_state=11)[ALL_FEATURES]
        df.loc[0, "attendance_rate"] = np.nan
        df.loc[1, "internet_access"] = None
        pre = build_preprocessor()
        transformed = pre.fit_transform(df)
        self.assertEqual(transformed.shape[0], 50)
        self.assertFalse(np.isnan(transformed).any())

    def test_training_and_prediction_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            data_path = tmp_path / "students.csv"
            models_dir = tmp_path / "models"
            reports_dir = tmp_path / "reports"
            save_dataset(output_path=data_path, n_samples=240, random_state=42)
            meta = train_and_evaluate(
                data_path=data_path, models_dir=models_dir, reports_dir=reports_dir
            )

            self.assertGreater(meta["regression"]["test_r2"], 0.6)
            self.assertGreater(meta["classification"]["test_accuracy"], 0.65)

            predictor = StudentRiskPredictor(
                regressor_path=Path(meta["artifacts"]["regressor"]),
                classifier_path=Path(meta["artifacts"]["classifier"]),
            )
            at_risk_student = {
                "attendance_rate": 50.0,
                "study_hours_per_week": 4.0,
                "previous_gpa": 1.8,
                "midterm_score": 42.0,
                "assignment_completion_rate": 45.0,
                "quiz_average": 45.0,
                "lms_logins_per_week": 2,
                "sleep_hours_per_night": 5.0,
                "missed_deadlines": 6,
                "tutoring_support": "No",
                "internet_access": "None",
                "extracurricular_load": "High",
            }
            high_performing_student = {
                "attendance_rate": 96.0,
                "study_hours_per_week": 22.0,
                "previous_gpa": 3.8,
                "midterm_score": 92.0,
                "assignment_completion_rate": 98.0,
                "quiz_average": 90.0,
                "lms_logins_per_week": 16,
                "sleep_hours_per_night": 7.5,
                "missed_deadlines": 0,
                "tutoring_support": "Yes",
                "internet_access": "Reliable",
                "extracurricular_load": "Low",
            }

            res_risk = predictor.predict_one(at_risk_student)
            res_strong = predictor.predict_one(high_performing_student)

            self.assertLess(res_risk["predicted_final_score"], res_strong["predicted_final_score"])
            self.assertEqual(res_risk["risk_level"], "High")
            self.assertEqual(res_strong["risk_level"], "Low")
            self.assertAlmostEqual(sum(res_risk["risk_probabilities"].values()), 1.0, places=2)

            batch_df = pd.DataFrame([at_risk_student, high_performing_student])
            batch_out = predictor.predict_batch(batch_df)
            self.assertEqual(len(batch_out), 2)
            self.assertIn("predicted_final_score", batch_out.columns)
            self.assertIn("predicted_risk_level", batch_out.columns)


if __name__ == "__main__":
    unittest.main()
