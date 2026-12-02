"""Model factory contract and artifact loading."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

from us_visa.constants import model_config_file_path
from us_visa.entity.estimator import USvisaModel
from us_visa.entity.model_resolver import load_model
from us_visa.exception import ModelNotReadyError, USvisaException
from us_visa.utils.main_utils import read_yaml_file, save_object
from us_visa.utils.model_factory import ModelFactory


def test_production_config_keeps_the_original_candidates() -> None:
    config = read_yaml_file(model_config_file_path())
    classes = [spec["class"] for spec in config["model_selection"].values()]
    assert classes == ["KNeighborsClassifier", "RandomForestClassifier"]
    assert config["grid_search"]["params"]["cv"] == 3


def test_model_factory_selects_a_seeded_forest(tmp_path) -> None:
    config_path = tmp_path / "model.yaml"
    config_path.write_text(
        """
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
      max_depth: [2, 3]
""".strip(),
        encoding="utf-8",
    )
    rng = np.random.default_rng(1)
    features = rng.normal(size=(80, 4))
    target = (features[:, 0] + features[:, 1] > 0).astype(int)
    detail = ModelFactory(str(config_path)).get_best_model(features, target, base_accuracy=0.5)
    assert detail.best_model_name == "RandomForestClassifier"
    assert detail.best_score >= 0.5
    assert isinstance(detail.best_model, RandomForestClassifier)


def test_model_factory_rejects_a_score_below_the_gate(tmp_path) -> None:
    config_path = tmp_path / "model.yaml"
    config_path.write_text(
        """
grid_search:
  params:
    cv: 2
    verbose: 0
    n_jobs: 1
model_selection:
  module_0:
    class: RandomForestClassifier
    module: sklearn.ensemble
    params:
      n_estimators: 2
      random_state: 0
    search_param_grid:
      max_depth: [1]
""".strip(),
        encoding="utf-8",
    )
    features = np.zeros((40, 2))
    target = np.array([0, 1] * 20)
    with pytest.raises(USvisaException):
        ModelFactory(str(config_path)).get_best_model(features, target, base_accuracy=0.99)


def test_corrupt_artifact_is_rejected(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "model.pkl"
    path.write_bytes(b"this is not a model")
    monkeypatch.setenv("LOCAL_MODEL_PATH", str(path))
    monkeypatch.setenv("MODEL_BUCKET_NAME", "")
    with pytest.raises(ModelNotReadyError):
        load_model()


def test_classifier_scores_the_local_artifact(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    from us_visa.entity.model_resolver import reset_model_cache
    from us_visa.pipeline.prediction_pipeline import USvisaClassifier, USvisaData

    class Identity:
        def transform(self, frame):
            return np.ones((len(frame), 1))

    forest = RandomForestClassifier(n_estimators=2, random_state=1).fit(
        np.ones((4, 1)), np.array([0, 1, 0, 1])
    )
    path = tmp_path / "served.pkl"
    save_object(str(path), USvisaModel(Identity(), forest))
    monkeypatch.setenv("LOCAL_MODEL_PATH", str(path))
    monkeypatch.setenv("MODEL_BUCKET_NAME", "")
    reset_model_cache()
    frame = USvisaData(
        continent="Asia",
        education_of_employee="Doctorate",
        has_job_experience="Y",
        requires_job_training="N",
        no_of_employees=20,
        region_of_employment="West",
        prevailing_wage=1000,
        unit_of_wage="Year",
        full_time_position="Y",
        company_age=10,
    ).get_usvisa_input_data_frame()
    predictions, probability = USvisaClassifier().predict_with_probability(frame)
    assert int(predictions[0]) in {0, 1}
    assert probability is None or 0.0 <= probability <= 1.0


def test_local_model_round_trip(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    scaler = StandardScaler().fit(np.array([[1.0], [2.0], [3.0]]))
    forest = RandomForestClassifier(n_estimators=2, random_state=1).fit(
        np.array([[0.0], [1.0], [2.0]]), np.array([0, 1, 1])
    )
    path = tmp_path / "model.pkl"
    save_object(str(path), USvisaModel(scaler, forest))
    monkeypatch.setenv("LOCAL_MODEL_PATH", str(path))
    model, source = load_model()
    assert source == "local"
    assert isinstance(model, USvisaModel)
    cached, _source = load_model()
    assert cached is model
