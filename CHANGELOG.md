# Changelog

## 1.0.0

Maintainer: Kiran Kumar Reddy.

This version keeps the EasyVisa classification workflow from the upstream project and replaces the parts that were incorrect, unsafe, or tied to one developer's cloud account.

- The API and the form report class 0 as Certified and class 1 as Denied. The previous form treated class 1 as an approval.
- `SMOTEENN` runs on the training matrix only. Test metrics use the unresampled split.
- The new model and the production model are scored on the same engineered test frame. A production model is replaced only when F1 improves by the configured threshold.
- Candidate search still reads `config/model.yaml`. The `neuro_mf` package is no longer required.
- Evidently drift reports use the 0.4 Report API. `case_id` is left out of the drift frame.
- MongoDB connections time out and retry. A CSV source is available when no database is configured.
- S3 is optional. The bucket name comes from the environment. An empty value keeps the model on disk.
- The public training route is disabled unless `TRAINING_API_TOKEN` is set. The supported training command is `python scripts/train.py`.
- The interface is the Visa Intelligence prediction form, with a written limitation that the result is not an immigration decision.
- Tests, Ruff, a Python 3.11 image, and separate CI and manual CD workflows are included.
- Direct dependencies with published fixes were moved to pymongo 4.18.3, Jinja2 3.1.6, python-multipart 0.0.31, certifi 2026.10.18, and python-dotenv 1.2.2. FastAPI 0.115.6 still installs Starlette 0.41.3.

## 0.0.0

Upstream release by Bappy Ahmed.
Original repository: <https://github.com/entbappy/MLOPs-Production-Ready-Machine-Learning-Project>.
