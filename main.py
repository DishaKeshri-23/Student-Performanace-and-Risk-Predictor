"""Unified CLI entry point for Student Performance & Risk Predictor."""

from __future__ import annotations

import argparse
from pathlib import Path

from app import serve_dashboard
from src.config import DEFAULT_DATASET_SIZE, RANDOM_STATE, RAW_DATA_PATH
from src.data_generator import save_dataset
from src.predict import run_cli
from src.train import train_and_evaluate


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="student-predictor",
        description="Student Performance & Academic Risk Predictor CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", help="Generate synthetic student dataset CSV.")
    gen.add_argument("--samples", type=int, default=DEFAULT_DATASET_SIZE)
    gen.add_argument("--seed", type=int, default=RANDOM_STATE)
    gen.add_argument("--output", type=Path, default=RAW_DATA_PATH)

    trn = sub.add_parser("train", help="Train and evaluate performance & risk models.")
    trn.add_argument("--data", type=Path, default=RAW_DATA_PATH)

    prd = sub.add_parser("predict", help="Predict performance and risk for student(s).")
    prd.add_argument("--interactive", action="store_true")
    prd.add_argument("--json", type=str)
    prd.add_argument("--input-csv", type=str)
    prd.add_argument("--output-csv", type=str)

    srv = sub.add_parser("serve", help="Launch local interactive web dashboard.")
    srv.add_argument("--host", type=str, default="127.0.0.1")
    srv.add_argument("--port", type=int, default=8000)
    srv.add_argument("--no-browser", action="store_true")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "generate":
        out = save_dataset(output_path=args.output, n_samples=args.samples, random_state=args.seed)
        print(f"Dataset generated at {out}")
    elif args.command == "train":
        train_and_evaluate(data_path=args.data)
    elif args.command == "predict":
        run_cli(args)
    elif args.command == "serve":
        serve_dashboard(host=args.host, port=args.port, open_browser=not args.no_browser)


if __name__ == "__main__":
    main()
