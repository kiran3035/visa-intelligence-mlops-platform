"""Feature construction shared by training, evaluation, and inference.

Training rows contain ``yr_of_estab``. The form and the prediction API send
``company_age`` instead. Both paths leave the preprocessor with the same
columns, and the target is never left inside the feature frame.
"""

from __future__ import annotations

import sys

import pandas as pd

from us_visa.constants import TARGET_COLUMN, reference_year, schema_file_path
from us_visa.entity.estimator import TargetValueMapping
from us_visa.exception import USvisaException
from us_visa.utils.main_utils import read_yaml_file

NUMERIC_FEATURE_COLUMNS = ("no_of_employees", "prevailing_wage", "company_age")


def engineer_features(
    dataframe: pd.DataFrame,
    *,
    require_target: bool = True,
) -> tuple[pd.DataFrame, pd.Series | None]:
    """Return model features and, when present, the encoded target.

    ``company_age`` is computed only when the caller did not already supply it.
    ``case_id`` and ``yr_of_estab`` are removed after that derivation.
    """
    try:
        frame = dataframe.copy()
        schema = read_yaml_file(schema_file_path())
        target: pd.Series | None = None

        if TARGET_COLUMN in frame.columns:
            target = frame[TARGET_COLUMN].map(TargetValueMapping().as_dict())
            if target.isna().any():
                unknown = sorted(set(frame[TARGET_COLUMN].astype(str)) - {"Certified", "Denied"})
                raise ValueError(f"Target contains unsupported labels: {unknown}")
            target = target.astype(int)
            frame = frame.drop(columns=[TARGET_COLUMN])
        elif require_target:
            raise ValueError(f"Missing target column {TARGET_COLUMN}")

        for column in ("yr_of_estab", *NUMERIC_FEATURE_COLUMNS):
            if column in frame.columns:
                frame[column] = pd.to_numeric(frame[column], errors="coerce")

        if "company_age" not in frame.columns:
            if "yr_of_estab" not in frame.columns or frame["yr_of_estab"].isna().any():
                raise ValueError("company_age or a numeric yr_of_estab column is required")
            frame["company_age"] = reference_year() - frame["yr_of_estab"]

        if frame[list(NUMERIC_FEATURE_COLUMNS)].isna().any().any():
            raise ValueError("Numeric features contain values that are not numbers")

        drop_columns = [column for column in schema.get("drop_columns", []) if column in frame.columns]
        frame = frame.drop(columns=drop_columns)
        return frame, target
    except Exception as exc:
        raise USvisaException(exc, sys) from exc
