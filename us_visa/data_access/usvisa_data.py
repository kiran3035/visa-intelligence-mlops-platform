"""Read the visa collection from MongoDB."""

from __future__ import annotations

import sys

import pandas as pd

from us_visa.configuration.mongo_db_connection import MongoDBClient
from us_visa.constants import TARGET_COLUMN, database_name
from us_visa.exception import USvisaException
from us_visa.logger import logging


class USvisaData:
    """Export a MongoDB collection as a dataframe."""

    def __init__(self, database: str | None = None) -> None:
        try:
            self.mongo_client = MongoDBClient(database_name=database or database_name())
        except Exception as exc:
            raise USvisaException(exc, sys) from exc

    def export_collection_as_dataframe(
        self,
        collection_name: str,
        database_name: str | None = None,
    ) -> pd.DataFrame:
        """Return every document in ``collection_name`` with ``_id`` removed."""
        try:
            if database_name is None:
                collection = self.mongo_client.database[collection_name]
            else:
                client = self.mongo_client.client
                if client is None:
                    raise RuntimeError("MongoDB client is not connected.")
                collection = client[database_name][collection_name]

            records = list(collection.find())
            if not records:
                raise RuntimeError(
                    f"Collection '{collection_name}' is empty or does not exist."
                )
            dataframe = pd.DataFrame(records)
            if "_id" in dataframe.columns:
                dataframe = dataframe.drop(columns=["_id"])
            dataframe = dataframe.mask(dataframe.eq("na"))
            if TARGET_COLUMN not in dataframe.columns:
                raise RuntimeError(f"Exported data is missing {TARGET_COLUMN}.")
            logging.info("Exported %s rows from %s", len(dataframe), collection_name)
            return dataframe
        except Exception as exc:
            raise USvisaException(exc, sys) from exc
