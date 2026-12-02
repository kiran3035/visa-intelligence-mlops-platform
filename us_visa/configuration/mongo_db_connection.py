"""MongoDB client with a timeout and a short retry."""

from __future__ import annotations

import sys
import time

import certifi
from pymongo import MongoClient
from pymongo.database import Database

from us_visa.constants import (
    mongo_retry_attempts,
    mongo_retry_delay_seconds,
    mongo_timeout_ms,
    mongodb_url,
)
from us_visa.exception import USvisaException
from us_visa.logger import logging


class MongoDBClient:
    """Lazy MongoDB connection.

    The client is cached for the process. ``reset`` drops that cache so tests
    can change ``MONGODB_URL`` safely. TLS certificates are attached only for
    ``mongodb+srv`` URLs; a local ``mongodb://`` service does not need them.
    """

    client: MongoClient | None = None
    url: str | None = None

    def __init__(self, database_name: str, client_factory: type | None = None) -> None:
        try:
            url = mongodb_url()
            if not url:
                raise RuntimeError("Environment key: MONGODB_URL is not set.")
            if MongoDBClient.client is None or MongoDBClient.url != url:
                MongoDBClient.client = self._connect(url, client_factory or MongoClient)
                MongoDBClient.url = url
            self.client = MongoDBClient.client
            self.database: Database = self.client[database_name]
            self.database_name = database_name
            logging.info("MongoDB connection successful")
        except Exception as exc:
            raise USvisaException(exc, sys) from exc

    @staticmethod
    def _connect(url: str, client_factory: type) -> MongoClient:
        kwargs: dict[str, object] = {
            "serverSelectionTimeoutMS": mongo_timeout_ms(),
            "connectTimeoutMS": mongo_timeout_ms(),
        }
        if url.startswith("mongodb+srv"):
            kwargs["tlsCAFile"] = certifi.where()

        last_error: Exception | None = None
        attempts = mongo_retry_attempts()
        for attempt in range(1, attempts + 1):
            try:
                client = client_factory(url, **kwargs)
                client.admin.command("ping")
                return client
            except Exception as exc:
                last_error = exc
                logging.warning("MongoDB connection attempt %s/%s failed", attempt, attempts)
                if attempt < attempts:
                    time.sleep(mongo_retry_delay_seconds())
        raise RuntimeError(f"MongoDB connection failed after {attempts} attempts: {last_error}")

    @classmethod
    def reset(cls) -> None:
        """Close and forget the cached client."""
        if cls.client is not None:
            cls.client.close()
        cls.client = None
        cls.url = None
