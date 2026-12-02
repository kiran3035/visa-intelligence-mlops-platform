"""File and serialization helpers used by the training pipeline."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import dill
import numpy as np
import yaml  # type: ignore[import-untyped]
from pandas import DataFrame

from us_visa.exception import USvisaException
from us_visa.logger import logging


def read_yaml_file(file_path: str) -> dict[str, Any]:
    """Read a YAML document into a dictionary."""
    try:
        with Path(file_path).open("r", encoding="utf-8") as yaml_file:
            loaded = yaml.safe_load(yaml_file) or {}
        if not isinstance(loaded, dict):
            raise ValueError(f"YAML root must be a mapping: {file_path}")
        return loaded
    except Exception as exc:
        raise USvisaException(exc, sys) from exc


def write_yaml_file(file_path: str, content: object, replace: bool = False) -> None:
    """Write a YAML document, creating parent directories as needed."""
    try:
        path = Path(file_path)
        if replace and path.exists():
            path.unlink()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as file_obj:
            yaml.safe_dump(content, file_obj, sort_keys=False)
    except Exception as exc:
        raise USvisaException(exc, sys) from exc


def load_object(file_path: str) -> object:
    """Load a dill artifact produced by this project.

    Dill uses the pickle protocol. Only files written by this training
    pipeline, or stored in the configured model location, should be loaded.
    """
    logging.info("Entered the load_object method of utils")
    try:
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(f"Artifact not found: {file_path}")
        with path.open("rb") as file_obj:
            obj = dill.load(file_obj)  # noqa: S301 - trusted training artifact
        logging.info("Exited the load_object method of utils")
        return obj
    except Exception as exc:
        raise USvisaException(exc, sys) from exc


def save_object(file_path: str, obj: object) -> None:
    """Serialize an object with dill."""
    logging.info("Entered the save_object method of utils")
    try:
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as file_obj:
            dill.dump(obj, file_obj)
        logging.info("Exited the save_object method of utils")
    except Exception as exc:
        raise USvisaException(exc, sys) from exc


def save_numpy_array_data(file_path: str, array: np.ndarray) -> None:
    """Save a NumPy array."""
    try:
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as file_obj:
            np.save(file_obj, array)
    except Exception as exc:
        raise USvisaException(exc, sys) from exc


def load_numpy_array_data(file_path: str) -> np.ndarray:
    """Load a NumPy array saved by :func:`save_numpy_array_data`."""
    try:
        with Path(file_path).open("rb") as file_obj:
            return np.load(file_obj, allow_pickle=False)
    except Exception as exc:
        raise USvisaException(exc, sys) from exc


def drop_columns(df: DataFrame, cols: list[str]) -> DataFrame:
    """Drop columns that are present. Missing names are ignored."""
    logging.info("Entered drop_columns method of utils")
    try:
        present = [column for column in cols if column in df.columns]
        result = df.drop(columns=present)
        logging.info("Exited the drop_columns method of utils")
        return result
    except Exception as exc:
        raise USvisaException(exc, sys) from exc


def file_sha256(file_path: str) -> str:
    """Return the SHA-256 hex digest of a file."""
    import hashlib

    digest = hashlib.sha256()
    with Path(file_path).open("rb") as file_obj:
        for chunk in iter(lambda: file_obj.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
