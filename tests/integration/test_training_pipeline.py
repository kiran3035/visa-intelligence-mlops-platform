"""End-to-end training on synthetic rows. This does not measure EasyVisa accuracy."""

from __future__ import annotations

import numpy as np

from tests.synthetic_data import synthetic_visa_frame
from us_visa.pipeline.training_pipeline import TrainPipeline
from us_visa.utils.main_utils import load_numpy_array_data

TINY_MODEL = """
grid_search:
  class: GridSearchCV
  module: sklearn.model_selection
  params:
    cv: 2
    verbose: 0
    n_jobs: 1
model_selection:
  module_0:
    class: RandomForestClassifier
    module: sklearn.ensemble
    params:
      n_estimators: 8
      random_state: 42
    search_param_grid:
      max_depth: [3]
      n_estimators: [8]
"""


def test_synthetic_pipeline_trains_and_promotes(tmp_path, monkeypatch) -> None:
    dataset = tmp_path / "synthetic.csv"
    synthetic_visa_frame(240).to_csv(dataset, index=False)
    model_config = tmp_path / "model.yaml"
    model_config.write_text(TINY_MODEL, encoding="utf-8")
    monkeypatch.setenv("DATA_SOURCE", "csv")
    monkeypatch.setenv("DATASET_PATH", str(dataset))
    monkeypatch.setenv("MODEL_BUCKET_NAME", "")
    monkeypatch.setenv("MODEL_EXPECTED_SCORE", "0.0")
    monkeypatch.setenv("REFERENCE_YEAR", "2024")
    monkeypatch.setenv("RANDOM_STATE", "42")
    monkeypatch.setenv("FAIL_ON_DATA_DRIFT", "false")

    summary = TrainPipeline(
        artifact_dir=str(tmp_path / "artifact"),
        model_config_file_path=str(model_config),
    ).run_pipeline()

    assert summary["validation_status"] is True
    assert summary["model_accepted"] is True
    assert summary["model_name"] == "RandomForestClassifier"
    assert 0.0 <= summary["test_f1"] <= 1.0
    test_matrix = load_numpy_array_data(
        str(tmp_path / "artifact" / "data_transformation" / "transformed" / "test.npy")
    )
    assert test_matrix.shape[0] == int(round(240 * 0.2))
    assert np.isfinite(test_matrix).all()
