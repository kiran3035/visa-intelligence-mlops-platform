"""Load the EasyVisa CSV into MongoDB.

Requires ``MONGODB_URL``. Reads ``DATASET_PATH`` or ``notebooks/Visadataset.csv``.
"""

from __future__ import annotations

import pandas as pd
from dotenv import load_dotenv

load_dotenv()

from us_visa.configuration.mongo_db_connection import MongoDBClient
from us_visa.constants import collection_name, database_name, dataset_path


def main() -> None:
    path = dataset_path()
    if not path.is_file():
        raise SystemExit(f"Dataset not found: {path}")
    frame = pd.read_csv(path)
    client = MongoDBClient(database_name=database_name())
    collection = client.database[collection_name()]
    collection.delete_many({})
    collection.insert_many(frame.to_dict(orient="records"))
    print(f"Loaded {len(frame)} rows into {database_name()}.{collection_name()}")


if __name__ == "__main__":
    main()
