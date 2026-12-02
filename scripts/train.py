"""Operator entry point for the training pipeline."""

from __future__ import annotations

import json

from dotenv import load_dotenv

load_dotenv()

from us_visa.pipeline.training_pipeline import TrainPipeline


def main() -> None:
    summary = TrainPipeline().run_pipeline()
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
