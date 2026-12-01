"""Generate a realistic synthetic dataset of student academic performance and risk."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DEFAULT_DATASET_SIZE, RANDOM_STATE, RAW_DATA_PATH


def generate_student_dataset(
    n_samples: int = DEFAULT_DATASET_SIZE,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Create a synthetic student dataset with realistic correlations and risk labels."""
    rng = np.random.default_rng(random_state)

    # Underlying latent student traits to induce realistic feature correlations
    academic_motivation = rng.normal(loc=0.0, scale=1.0, size=n_samples)
    baseline_aptitude = rng.normal(loc=0.0, scale=1.0, size=n_samples)

    previous_gpa = np.clip(
        2.85 + 0.45 * baseline_aptitude + 0.25 * academic_motivation + rng.normal(0, 0.35, n_samples),
        1.0,
        4.0,
    )

    attendance_rate = np.clip(
        80.0 + 9.5 * academic_motivation + rng.normal(0, 8.0, n_samples),
        35.0,
        100.0,
    )

    study_hours_per_week = np.clip(
        13.5 + 4.8 * academic_motivation + 1.2 * baseline_aptitude + rng.normal(0, 3.8, n_samples),
        1.0,
        40.0,
    )

    assignment_completion_rate = np.clip(
        82.0 + 10.0 * academic_motivation + rng.normal(0, 9.5, n_samples),
        20.0,
        100.0,
    )

    quiz_average = np.clip(
        68.0
        + 8.5 * baseline_aptitude
        + 6.5 * academic_motivation
        + 0.12 * (attendance_rate - 80.0)
        + rng.normal(0, 7.5, n_samples),
        20.0,
        100.0,
    )

    midterm_score = np.clip(
        0.55 * quiz_average
        + 8.0 * (previous_gpa - 2.5)
        + 0.45 * study_hours_per_week
        + 18.0
        + rng.normal(0, 6.5, n_samples),
        15.0,
        100.0,
    )

    lms_logins_per_week = np.clip(
        np.round(8.5 + 3.5 * academic_motivation + 0.12 * study_hours_per_week + rng.normal(0, 2.5, n_samples)),
        0,
        30,
    ).astype(int)

    sleep_hours_per_night = np.clip(
        7.0 - 0.15 * np.maximum(study_hours_per_week - 25.0, 0) + rng.normal(0, 0.9, n_samples),
        4.0,
        9.5,
    )

    missed_deadlines = np.clip(
        np.round(2.2 - 1.25 * academic_motivation - 0.04 * (assignment_completion_rate - 80.0) + rng.normal(0, 1.1, n_samples)),
        0,
        10,
    ).astype(int)

    tutoring_support = rng.choice(["Yes", "No"], size=n_samples, p=[0.28, 0.72])
    internet_access = rng.choice(["Reliable", "Limited", "None"], size=n_samples, p=[0.74, 0.21, 0.05])
    extracurricular_load = rng.choice(["Low", "Moderate", "High"], size=n_samples, p=[0.35, 0.45, 0.20])

    # Categorical effect adjustments
    tutoring_boost = np.where(tutoring_support == "Yes", 3.2, 0.0)
    internet_effect = np.select(
        [internet_access == "Reliable", internet_access == "Limited", internet_access == "None"],
        [1.5, -2.5, -6.5],
    )
    extracurricular_effect = np.select(
        [extracurricular_load == "Low", extracurricular_load == "Moderate", extracurricular_load == "High"],
        [0.8, 0.0, -3.2],
    )
    # Optimal sleep around 7-8 hours; severe sleep deprivation hurts exam score
    sleep_penalty = np.where(sleep_hours_per_night < 6.0, -3.5 * (6.0 - sleep_hours_per_night), 0.0)

    raw_final_score = (
        0.34 * midterm_score
        + 0.18 * quiz_average
        + 0.14 * attendance_rate
        + 0.14 * assignment_completion_rate
        + 4.5 * previous_gpa
        + 0.35 * np.minimum(study_hours_per_week, 30.0)
        + 0.22 * lms_logins_per_week
        - 1.9 * missed_deadlines
        + tutoring_boost
        + internet_effect
        + extracurricular_effect
        + sleep_penalty
        - 9.5
        + rng.normal(0, 3.8, n_samples)
    )
    final_score = np.round(np.clip(raw_final_score, 0.0, 100.0), 2)

    # Behavioral & academic risk score (distinct from pure final_score cutoff)
    risk_score = (
        (100.0 - final_score) * 0.65
        + np.maximum(75.0 - attendance_rate, 0.0) * 0.55
        + missed_deadlines * 3.8
        + np.maximum(70.0 - assignment_completion_rate, 0.0) * 0.30
        + rng.normal(0, 2.0, n_samples)
    )

    risk_level = np.where(
        (risk_score >= 34.0) | (final_score < 55.0),
        "High",
        np.where((risk_score >= 19.0) | (final_score < 72.0), "Medium", "Low"),
    )

    df = pd.DataFrame(
        {
            "student_id": [f"STU{10001 + i}" for i in range(n_samples)],
            "attendance_rate": np.round(attendance_rate, 1),
            "study_hours_per_week": np.round(study_hours_per_week, 1),
            "previous_gpa": np.round(previous_gpa, 2),
            "midterm_score": np.round(midterm_score, 1),
            "assignment_completion_rate": np.round(assignment_completion_rate, 1),
            "quiz_average": np.round(quiz_average, 1),
            "lms_logins_per_week": lms_logins_per_week,
            "sleep_hours_per_night": np.round(sleep_hours_per_night, 1),
            "missed_deadlines": missed_deadlines,
            "tutoring_support": tutoring_support,
            "internet_access": internet_access,
            "extracurricular_load": extracurricular_load,
            "final_score": final_score,
            "risk_level": risk_level,
        }
    )
    return df


def save_dataset(
    output_path: Path = RAW_DATA_PATH,
    n_samples: int = DEFAULT_DATASET_SIZE,
    random_state: int = RANDOM_STATE,
) -> Path:
    """Generate and save the student dataset to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_student_dataset(n_samples=n_samples, random_state=random_state)
    df.to_csv(output_path, index=False)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic student performance dataset.")
    parser.add_argument("--samples", type=int, default=DEFAULT_DATASET_SIZE, help="Number of student rows.")
    parser.add_argument("--seed", type=int, default=RANDOM_STATE, help="Random seed.")
    parser.add_argument("--output", type=Path, default=RAW_DATA_PATH, help="Output CSV path.")
    args = parser.parse_args()

    path = save_dataset(output_path=args.output, n_samples=args.samples, random_state=args.seed)
    df = pd.read_csv(path)
    print(f"Saved {len(df)} student records to {path}")
    print("Risk distribution:")
    print(df["risk_level"].value_counts().to_string())


if __name__ == "__main__":
    main()
