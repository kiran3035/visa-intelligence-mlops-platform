"""Fit the preprocessing column transformer and resample training rows only.

The column transformer still power-transforms ``no_of_employees`` and
``company_age`` and also standard-scales the numeric block, including those
same two columns. That overlap is the original feature space. Removing it
would change every subsequent model, so it is kept and documented.

``SMOTEENN`` is fit on the transformed training matrix only. The test matrix
is transformed with the training preprocessor and is not resampled.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from imblearn.combine import SMOTEENN
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, PowerTransformer, StandardScaler

from us_visa.constants import random_state, schema_file_path
from us_visa.entity.artifact_entity import (
    DataIngestionArtifact,
    DataTransformationArtifact,
    DataValidationArtifact,
)
from us_visa.entity.config_entity import DataTransformationConfig
from us_visa.exception import USvisaException
from us_visa.features import engineer_features
from us_visa.logger import logging
from us_visa.utils.main_utils import read_yaml_file, save_numpy_array_data, save_object


class DataTransformation:
    """Create the training and test matrices consumed by the model trainer."""

    def __init__(
        self,
        data_ingestion_artifact: DataIngestionArtifact,
        data_transformation_config: DataTransformationConfig,
        data_validation_artifact: DataValidationArtifact,
    ) -> None:
        self.data_ingestion_artifact = data_ingestion_artifact
        self.data_transformation_config = data_transformation_config
        self.data_validation_artifact = data_validation_artifact
        self._schema_config = read_yaml_file(file_path=schema_file_path())

    @staticmethod
    def read_data(file_path: str) -> pd.DataFrame:
        try:
            return pd.read_csv(file_path)
        except Exception as exc:
            raise USvisaException(exc, sys) from exc

    def get_data_transformer_object(self) -> ColumnTransformer:
        """Build the column transformer fit later on training features only."""
        try:
            numeric_transformer = StandardScaler()
            oh_transformer = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            ordinal_encoder = OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1,
            )
            transform_pipe = Pipeline(
                steps=[("transformer", PowerTransformer(method="yeo-johnson"))]
            )
            preprocessor = ColumnTransformer(
                transformers=[
                    ("OneHotEncoder", oh_transformer, self._schema_config["oh_columns"]),
                    ("Ordinal_Encoder", ordinal_encoder, self._schema_config["or_columns"]),
                    ("Transformer", transform_pipe, self._schema_config["transform_columns"]),
                    ("StandardScaler", numeric_transformer, self._schema_config["num_features"]),
                ],
                remainder="drop",
            )
            logging.info("Created preprocessor object from ColumnTransformer")
            return preprocessor
        except Exception as exc:
            raise USvisaException(exc, sys) from exc

    def initiate_data_transformation(self) -> DataTransformationArtifact:
        """Fit the preprocessor, resample training rows, and save both matrices."""
        try:
            if not self.data_validation_artifact.validation_status:
                raise RuntimeError(self.data_validation_artifact.message)

            preprocessor = self.get_data_transformer_object()
            train_df = self.read_data(self.data_ingestion_artifact.trained_file_path)
            test_df = self.read_data(self.data_ingestion_artifact.test_file_path)

            input_feature_train_df, target_feature_train_df = engineer_features(train_df)
            input_feature_test_df, target_feature_test_df = engineer_features(test_df)
            if target_feature_train_df is None or target_feature_test_df is None:
                raise RuntimeError("Training and test targets are required.")

            input_feature_train_arr = preprocessor.fit_transform(input_feature_train_df)
            input_feature_test_arr = preprocessor.transform(input_feature_test_df)

            sampler = SMOTEENN(sampling_strategy="minority", random_state=random_state())
            input_feature_train_final, target_feature_train_final = sampler.fit_resample(
                input_feature_train_arr, target_feature_train_df
            )
            logging.info(
                "SMOTEENN changed training rows from %s to %s. Test rows stay at %s.",
                len(target_feature_train_df),
                len(target_feature_train_final),
                len(target_feature_test_df),
            )

            train_arr = np.c_[input_feature_train_final, np.asarray(target_feature_train_final)]
            test_arr = np.c_[input_feature_test_arr, np.asarray(target_feature_test_df)]

            save_object(self.data_transformation_config.transformed_object_file_path, preprocessor)
            save_numpy_array_data(
                self.data_transformation_config.transformed_train_file_path, array=train_arr
            )
            save_numpy_array_data(
                self.data_transformation_config.transformed_test_file_path, array=test_arr
            )
            return DataTransformationArtifact(
                transformed_object_file_path=self.data_transformation_config.transformed_object_file_path,
                transformed_train_file_path=self.data_transformation_config.transformed_train_file_path,
                transformed_test_file_path=self.data_transformation_config.transformed_test_file_path,
                train_rows_before_resample=int(len(target_feature_train_df)),
                train_rows_after_resample=int(len(target_feature_train_final)),
                test_rows=int(len(target_feature_test_df)),
            )
        except Exception as exc:
            raise USvisaException(exc, sys) from exc
