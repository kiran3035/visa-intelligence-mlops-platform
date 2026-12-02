"""Run the training pipeline. Kept as the original entry-point name."""

from dotenv import load_dotenv

load_dotenv()

from us_visa.pipeline.training_pipeline import TrainPipeline

if __name__ == "__main__":
    TrainPipeline().run_pipeline()
