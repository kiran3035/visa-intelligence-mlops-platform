"""Schema checks and Evidently data-drift report.

Column and domain failures stop the pipeline. Drift is recorded and stops the
pipeline only when ``FAIL_ON_DATA_DRIFT`` is true. That default preserves the
original behavior, where drift was reported and training continued.
"""

from __future__ import annotations

import sys
from typing import Any

import pandas as pd
from pandas import DataFrame

from us_visa.constants import TARGET_COLUMN, fail_on_data_drift, schema_file_path
from us_visa.entity.artifact_entity import DataIngestionArtifact, DataValidationArtifact
from us_visa.entity.config_entity import DataValidationConfig
from us_visa.exception import USvisaException
from us_visa.logger import logging
from us_visa.utils.main_utils import read_yaml_file, write_yaml_file


class DataValidation:
    """Validate the ingested train and test files and write a drift report."""

    def __init__(
        self,
        data_ingestion_artifact: DataIngestionArtifact,
        data_validation_config: DataValidationConfig,
    ) -> None:
        self.data_ingestion_artifact = data_ingestion_artifact
        self.data_validation_config = data_validation_config
        self._schema_config = read_yaml_file(file_path=schema_file_path())

    def validate_number_of_columns(self, dataframe: DataFrame) -> bool:
        """Return whether the frame has the schema's column count and names."""
        try:
            expected = _schema_column_names(self._schema_config)
            status = list(dataframe.columns) == expected or set(dataframe.columns) == set(expected)
            if len(dataframe.columns) != len(expected):
                status = False
            logging.info("Is required column present: [%s]", status)
            return bool(status) and set(dataframe.columns) == set(expected)
        except Exception as exc:
            raise USvisaException(exc, sys) from exc

    def is_column_exist(self, df: DataFrame) -> bool:
        """Return whether every numerical and categorical schema column exists."""
        try:
            missing_numerical = [
                column
                for column in self._schema_config["numerical_columns"]
                if column not in df.columns
            ]
            missing_categorical = [
                column
                for column in self._schema_config["categorical_columns"]
                if column not in df.columns
            ]
            if missing_numerical:
                logging.info("Missing numerical column: %s", missing_numerical)
            if missing_categorical:
                logging.info("Missing categorical column: %s", missing_categorical)
            return not missing_numerical and not missing_categorical
        except Exception as exc:
            raise USvisaException(exc, sys) from exc

    def column_quality(self, df: DataFrame) -> dict[str, Any]:
        """Summarize nulls, duplicate rows, duplicate ids, and unknown categories."""
        domain = self._schema_config.get("domain_values", {})
        unexpected: dict[str, list[str]] = {}
        for column, allowed in domain.items():
            if column not in df.columns:
                continue
            observed = {str(value) for value in df[column].dropna().unique()}
            extra = sorted(observed - {str(value) for value in allowed})
            if extra:
                unexpected[column] = extra
        duplicate_ids = 0
        if "case_id" in df.columns:
            duplicate_ids = int(df["case_id"].duplicated().sum())
        negative_employees = 0
        if "no_of_employees" in df.columns:
            negative_employees = int((pd.to_numeric(df["no_of_employees"], errors="coerce") < 0).sum())
        target_distribution: dict[str, int] = {}
        if TARGET_COLUMN in df.columns:
            target_distribution = {str(key): int(value) for key, value in df[TARGET_COLUMN].value_counts().items()}
        return {
            "missing_values": int(df.isna().sum().sum()),
            "duplicate_rows": int(df.duplicated().sum()),
            "duplicate_case_ids": duplicate_ids,
            "unexpected_categories": unexpected,
            "negative_employee_counts": negative_employees,
            "target_distribution": target_distribution,
        }

    @staticmethod
    def read_data(file_path: str) -> DataFrame:
        try:
            return pd.read_csv(file_path)
        except Exception as exc:
            raise USvisaException(exc, sys) from exc

    def detect_dataset_drift(self, reference_df: DataFrame, current_df: DataFrame) -> dict[str, Any]:
        """Run the Evidently data-drift preset and persist the report.

        ``case_id`` is excluded. It is unique per petition, so a drift test on
        it does not describe the features the model uses.
        """
        try:
            from us_visa.compat import ensure_evidently_importable

            ensure_evidently_importable()
            from evidently.metric_preset import DataDriftPreset
            from evidently.report import Report

            reference = _drift_frame(reference_df)
            current = _drift_frame(current_df)
            report = Report(metrics=[DataDriftPreset()])
            report.run(reference_data=reference, current_data=current)
            report_dict = _json_safe(report.as_dict())
            write_yaml_file(
                file_path=self.data_validation_config.drift_report_file_path,
                content=report_dict,
                replace=True,
            )
            summary = _extract_drift(report_dict)
            logging.info(
                "%s/%s features drifted. dataset_drift=%s",
                summary["n_drifted_features"],
                summary["n_features"],
                summary["dataset_drift"],
            )
            return summary
        except Exception as exc:
            raise USvisaException(exc, sys) from exc

    def initiate_data_validation(self) -> DataValidationArtifact:
        """Validate both splits, then write the drift and validation reports."""
        try:
            errors: list[str] = []
            train_df = self.read_data(self.data_ingestion_artifact.trained_file_path)
            test_df = self.read_data(self.data_ingestion_artifact.test_file_path)

            for name, frame in ("training", train_df), ("test", test_df):
                if not self.validate_number_of_columns(frame) or not self.is_column_exist(frame):
                    errors.append(f"Columns do not match the schema in the {name} dataframe.")

            train_quality = self.column_quality(train_df)
            test_quality = self.column_quality(test_df)
            for name, quality in ("training", train_quality), ("test", test_quality):
                if quality["missing_values"]:
                    errors.append(f"{name} dataframe contains missing values.")
                if quality["duplicate_case_ids"]:
                    errors.append(f"{name} dataframe contains duplicate case_id values.")
                if quality["unexpected_categories"]:
                    errors.append(
                        f"{name} dataframe contains unexpected categories: "
                        f"{quality['unexpected_categories']}"
                    )

            validation_status = not errors
            drift_summary: dict[str, Any] = {}
            if validation_status:
                drift_summary = self.detect_dataset_drift(train_df, test_df)
                if drift_summary.get("dataset_drift") and fail_on_data_drift():
                    errors.append("Data drift exceeded the configured policy.")
                    validation_status = False

            message = "Validation passed." if validation_status else " ".join(errors)
            if validation_status and drift_summary:
                drift_note = "Drift detected." if drift_summary.get("dataset_drift") else "Drift not detected."
                message = f"{message} {drift_note}"

            report = {
                "validation_status": validation_status,
                "message": message,
                "train_quality": train_quality,
                "test_quality": test_quality,
                "drift": drift_summary,
            }
            write_yaml_file(
                file_path=self.data_validation_config.validation_report_file_path,
                content=report,
                replace=True,
            )
            return DataValidationArtifact(
                validation_status=validation_status,
                message=message,
                drift_report_file_path=self.data_validation_config.drift_report_file_path,
                validation_report_file_path=self.data_validation_config.validation_report_file_path,
            )
        except Exception as exc:
            raise USvisaException(exc, sys) from exc


def _schema_column_names(schema: dict[str, Any]) -> list[str]:
    names: list[str] = []
    for item in schema.get("columns", []):
        if isinstance(item, dict):
            names.extend(str(key) for key in item)
        else:
            names.append(str(item))
    return names


def _drift_frame(dataframe: DataFrame) -> DataFrame:
    columns = [column for column in dataframe.columns if column != "case_id"]
    return dataframe[columns].copy()


def _json_safe(value: Any) -> Any:
    """Convert Evidently's report into types PyYAML can dump."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value)
    return str(value)


def _extract_drift(report_dict: dict[str, Any]) -> dict[str, Any]:
    for metric in report_dict.get("metrics", []):
        result = metric.get("result") or {}
        if "dataset_drift" in result:
            return {
                "dataset_drift": bool(result["dataset_drift"]),
                "n_features": int(result.get("number_of_columns") or 0),
                "n_drifted_features": int(result.get("number_of_drifted_columns") or 0),
            }
    raise RuntimeError("Evidently report did not include a dataset drift result.")
