"""Export the training table and write a reproducible train-test split."""

from __future__ import annotations

import sys

import pandas as pd
from pandas import DataFrame
from sklearn.model_selection import train_test_split

from us_visa.constants import (
    TARGET_COLUMN,
    data_source,
    database_name,
    dataset_path,
    random_state,
)
from us_visa.data_access.usvisa_data import USvisaData
from us_visa.entity.artifact_entity import DataIngestionArtifact
from us_visa.entity.config_entity import DataIngestionConfig, build_data_ingestion_config
from us_visa.exception import USvisaException
from us_visa.logger import logging
from us_visa.utils.main_utils import file_sha256


class DataIngestion:
    """Load EasyVisa rows and persist the train and test files."""

    def __init__(self, data_ingestion_config: DataIngestionConfig | None = None) -> None:
        self.data_ingestion_config = data_ingestion_config or build_data_ingestion_config()

    def export_data_into_feature_store(self) -> DataFrame:
        """Read MongoDB, or a local CSV when ``DATA_SOURCE=csv``."""
        try:
            source = data_source()
            if source == "csv":
                path = dataset_path()
                logging.info("Exporting data from CSV %s", path)
                if not path.is_file():
                    raise FileNotFoundError(f"Dataset file not found: {path}")
                dataframe = pd.read_csv(path)
            elif source == "mongodb":
                logging.info("Exporting data from MongoDB database %s", database_name())
                visa_data = USvisaData()
                dataframe = visa_data.export_collection_as_dataframe(
                    collection_name=self.data_ingestion_config.collection_name
                )
            else:
                raise ValueError("DATA_SOURCE must be 'mongodb' or 'csv'.")

            if dataframe.empty:
                raise RuntimeError("The ingested dataset has no rows.")
            if TARGET_COLUMN not in dataframe.columns:
                raise RuntimeError(f"The ingested dataset is missing {TARGET_COLUMN}.")

            feature_store = self.data_ingestion_config.feature_store_file_path
            pd_path_parent(feature_store)
            dataframe.to_csv(feature_store, index=False, header=True)
            logging.info("Saved feature store with shape %s", dataframe.shape)
            return dataframe
        except Exception as exc:
            raise USvisaException(exc, sys) from exc

    def split_data_as_train_test(self, dataframe: DataFrame) -> None:
        """Write a seeded, stratified split."""
        try:
            target = dataframe[TARGET_COLUMN]
            if target.nunique() < 2:
                raise RuntimeError("The dataset must contain both Certified and Denied rows.")
            test_size = self.data_ingestion_config.train_test_split_ratio
            train_set, test_set = train_test_split(
                dataframe,
                test_size=test_size,
                random_state=random_state(),
                stratify=target,
            )
            pd_path_parent(self.data_ingestion_config.training_file_path)
            train_set.to_csv(self.data_ingestion_config.training_file_path, index=False, header=True)
            test_set.to_csv(self.data_ingestion_config.testing_file_path, index=False, header=True)
            logging.info("Wrote train %s and test %s", train_set.shape, test_set.shape)
        except Exception as exc:
            raise USvisaException(exc, sys) from exc

    def initiate_data_ingestion(self) -> DataIngestionArtifact:
        """Run export and the train-test split."""
        try:
            dataframe = self.export_data_into_feature_store()
            self.split_data_as_train_test(dataframe)
            return DataIngestionArtifact(
                trained_file_path=self.data_ingestion_config.training_file_path,
                test_file_path=self.data_ingestion_config.testing_file_path,
                feature_store_file_path=self.data_ingestion_config.feature_store_file_path,
                record_count=int(len(dataframe)),
                dataset_sha256=file_sha256(self.data_ingestion_config.feature_store_file_path),
            )
        except Exception as exc:
            raise USvisaException(exc, sys) from exc


def pd_path_parent(file_path: str) -> None:
    from pathlib import Path

    Path(file_path).parent.mkdir(parents=True, exist_ok=True)
