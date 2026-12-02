# Deployment

Nothing in this repository deploys itself. Continuous deployment runs only from a manual GitHub Actions dispatch, and only after the `production` environment and the listed secrets exist in your account.

Docker is not required to run the API locally. Python 3.11 and the requirements file are enough.

## Local API

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
python app.py
```

On macOS or Linux, activate `.venv/bin/activate` and use `cp` instead of `copy`. The form is at `http://127.0.0.1:8080/`. Interactive API docs are at `http://127.0.0.1:8080/docs`.

Leave `MODEL_BUCKET_NAME` empty until a model file exists at `LOCAL_MODEL_PATH`. Train with:

```bash
set DATA_SOURCE=csv
set DATASET_PATH=notebooks\Visadataset.csv
python scripts\train.py
```

`/health` answers before a model exists. `/ready` returns 503 until the artifact can be loaded.

## Docker Compose

Docker Desktop was not available in the workspace used to prepare this repository, so the image was not built here. The workflow in `.github/workflows/ci.yml` builds it on GitHub-hosted runners.

```bash
docker compose up --build
```

The compose file starts MongoDB and the API. Load the CSV after MongoDB is up:

```bash
set MONGODB_URL=mongodb://localhost:27017
python scripts\import_csv_to_mongo.py
```

The container reads `MONGODB_URL=mongodb://mongodb:27017` on the compose network. Do not put that URL in an image layer. Pass it at runtime.

The image runs as the unprivileged `app` user and checks `GET /health`.

## AWS

Create these resources in your own account. Do not reuse identifiers from the upstream README.

| Resource | Purpose |
| --- | --- |
| ECR repository | Stores the image built by the CD workflow. |
| EC2 instance | Optional host for the container. |
| IAM role for GitHub OIDC | Lets Actions push to ECR without a long-lived access key. |
| Instance profile | Lets EC2 pull from ECR. The container should not receive access keys. |
| S3 bucket | Optional model registry. Set `MODEL_BUCKET_NAME` only if you want the pusher to upload. |
| SSM | Used only when the CD input `deploy_to_ec2` is true. |

GitHub environment `production` should hold:

- `AWS_ROLE_ARN`
- `AWS_REGION`
- `ECR_REPOSITORY`
- `EC2_INSTANCE_ID` when EC2 restart is enabled

The OIDC role needs permission to push one ECR repository: `ecr:GetAuthorizationToken` on `*`, and `ecr:BatchCheckLayerAvailability`, `ecr:InitiateLayerUpload`, `ecr:UploadLayerPart`, `ecr:CompleteLayerUpload`, `ecr:PutImage` on that repository. Add `ssm:SendCommand` on the specific instance only if you enable the restart step. Avoid `AmazonEC2FullAccess` and `AmazonEC2ContainerRegistryFullAccess`.

Place runtime settings in `/opt/visa-intelligence/.env` on the instance. That file is not part of the image. The restart command refuses to inline access keys into `docker run`.

Dispatch `.github/workflows/cd.yml` from the Actions tab. Publishing the image does not restart EC2 unless `deploy_to_ec2` is checked.

## What CI does without cloud credentials

`.github/workflows/ci.yml` installs dependencies, runs Ruff, pytest, mypy, and `docker build`. `pip-audit` is reported and does not fail the job, because transitive advisories in the Evidently stack can change independently of this code. CI does not read AWS or MongoDB secrets.
