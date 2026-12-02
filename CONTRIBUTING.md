# Contributing

This repository is a personal portfolio project. Small, specific pull requests are welcome.

## Setup

Python 3.11 is the version used in CI.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt -r requirements-dev.txt
pre-commit install
```

## Checks

```bash
ruff check .
pytest --cov=us_visa --cov=app --cov-report=term-missing
mypy us_visa
```

Tests must not require AWS or MongoDB. Use the CSV source or a fake client. Synthetic rows belong in `tests/synthetic_data.py` and should use `SYN` identifiers.

Do not commit `.env`, model artifacts, logs, or notebook outputs that contain a database URL. Do not add a live training endpoint without authentication.

## Scope

Keep the EasyVisa target and the current feature set. A change that alters class ids, the column transformer, or the candidate algorithms needs a note in `CHANGELOG.md` and `docs/model_card.md` explaining why the prediction behavior changes.

The original MIT notice stays in `LICENSE`.
