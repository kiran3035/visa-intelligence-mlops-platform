# Security

## Reporting

Report a vulnerability privately to the repository maintainer, Kiran Kumar Reddy, through the GitHub security advisory flow on your fork or mirror. Do not open a public issue that includes credentials or an exploit.

## What this application is allowed to do

The API scores one historical-style feature row. It is not an immigration system. Do not connect it to a real adjudication process.

The training route is disabled unless `TRAINING_API_TOKEN` is set. Leave it unset on any host that is reachable beyond your own machine. Prefer `python scripts/train.py` from a shell you control.

## Configuration

- Put secrets in `.env` or the host environment. `.env` is gitignored. `.env.example` contains placeholders only.
- `MODEL_BUCKET_NAME` defaults to empty so a training run cannot upload to a bucket that used to be named in source.
- AWS credentials are read from the environment or the default boto3 chain. They are not written into the image or into the CD `docker run` command.
- The upstream README contained a specific AWS account ID and a fixed bucket name. Those values were removed from the working tree. Treat them as public, because they were in Git history. Rotate any keys that were created for that account, and do not point this project at that infrastructure. This repository does not rewrite that history.

## Artifacts and logs

Model files are dill payloads. Dill deserializes pickle-compatible objects, and an untrusted file can execute code on load. Load only artifacts produced by this training pipeline. The API never deserializes a body uploaded by a caller.

`logs/predictions.jsonl` records the predicted label and, when available, the predicted-class probability. It does not record wage or employer size. The directory is gitignored. Application logs may still contain file paths. They are not returned in API error bodies.

## Dependencies

CI runs `pip-audit` against `requirements.txt` and does not fail the build on a transitive advisory. A local audit on 1 December 2026, after the direct-dependency bumps, reported seven advisories, all in Starlette 0.41.3. FastAPI 0.115.6 requires `starlette<0.42`, so those advisories remain until the web framework is upgraded and the form and API are retested. Pin upgrades in `requirements.txt` and `pyproject.toml` together.

## Network

CORS is limited to the origins in `CORS_ORIGINS`. The API does not use credentialed cross-origin cookies. Exception handlers return a short error code, not a stack trace.
