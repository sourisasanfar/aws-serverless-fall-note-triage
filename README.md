# Serverless Fall vs No-Fall Clinical-Note Classification API on AWS

A serverless NLP inference pipeline on AWS that classifies short, clinical-style text notes as **`fall`** or **`no_fall`**. A lightweight text classifier is trained locally, exported as a plain-JSON artifact, stored in Amazon S3, and served for real-time prediction through AWS Lambda behind an Amazon API Gateway HTTP endpoint — with least-privilege IAM permissions and CloudWatch logging.

> **Note on data & scope:** This is a portfolio/learning project. It uses a small **synthetic** dataset of invented, clinical-*style* sentences. It contains **no real patient data, no PHI, and no protected records**, and it is **not** a validated clinical tool.

## Motivation

My research focuses on healthcare NLP, including fall detection from clinical notes. I built this project to gain hands-on AWS deployment experience by taking a familiar ML task from my domain and standing it up as a real, reproducible serverless service — demonstrating the path from a trained model to a live, secured, monitored inference API.

## Architecture

client --POST /predict--> API Gateway (HTTP API) --> Lambda --> reads model from S3 --> returns JSON prediction. An IAM role grants the Lambda least-privilege read access (s3:GetObject) to only the model object. CloudWatch captures logs, metrics, and errors.

## AWS services used

- **Amazon S3** — stores the trained model artifact under the `model/` prefix.
- **AWS Lambda** — runs pure-Python inference; loads the model from S3.
- **Amazon API Gateway** — exposes the Lambda as a public `POST /predict` endpoint.
- **AWS IAM** — least-privilege role: read only the model object in S3.
- **Amazon CloudWatch** — logs, metrics, and debugging for the Lambda.
- **AWS SAM** — infrastructure-as-code for one-command reproducible deployment.

## Machine learning design

- Model: CountVectorizer (English stop words removed) + LogisticRegression, trained with scikit-learn.
- Artifact: exported as plain JSON (vocabulary, coefficients, intercept, classes) — no scikit-learn or numpy in the Lambda.
- Inference: re-implemented with the Python standard library only, so the Lambda package is tiny (no layers, no containers).
- Verification: a check asserts the pure-Python predictions match scikit-learn exactly, guaranteeing local/cloud parity.
- Explainability: each prediction returns the top contributing words.

On the small synthetic dataset the classifier separates the two classes easily; this reflects the clean, small demo data rather than a claim of clinical performance.

## Repository structure

    aws-serverless-fall-note-triage/
    - src/train_model.py          trains, exports JSON, verifies parity
    - src/model_utils.py          pure-Python tokenizer + predict()
    - src/online_inference/app.py Lambda handler
    - data/demo_notes.json        synthetic fall / no_fall notes
    - model_artifact/fall_note_model.json  exported model
    - infrastructure/template.yaml AWS SAM template
    - requirements-dev.txt, .gitignore, README.md

## Local setup (train the model)

    conda create -n fall-note python=3.12 -y
    conda activate fall-note
    pip install -r requirements-dev.txt
    cd src
    python train_model.py

## Deployment (AWS)

Prerequisites: an AWS account, AWS CLI configured (aws configure), and AWS SAM CLI installed.

    aws s3 mb s3://<your-bucket-name> --region us-east-2
    aws s3 cp model_artifact/fall_note_model.json s3://<your-bucket-name>/model/fall_note_model.json
    sam build -t infrastructure/template.yaml
    sam deploy --stack-name fall-note-triage --region us-east-2 --capabilities CAPABILITY_IAM --resolve-s3 --parameter-overrides "ModelBucket=<your-bucket-name> ModelKey=model/fall_note_model.json"

SAM prints an ApiUrl output — your public prediction endpoint.

## Example request / response

    curl -X POST <your-api-url>/predict -H "Content-Type: application/json" -d '{"text": "Patient found on the floor next to the bed, unable to recall the fall."}'

    {"label": "fall", "confidence": 0.8613, "top_words": ["floor", "fall", "unable"]}

    curl -X POST <your-api-url>/predict -H "Content-Type: application/json" -d '{"text": "Patient resting comfortably in bed, vital signs stable, no distress."}'

    {"label": "no_fall", "confidence": 0.77, "top_words": ["stable", "resting", "comfortably"]}

## Cost control

- Designed to run within the AWS Free Tier: S3, Lambda, and CloudWatch usage at this scale fall within always-free monthly allowances; API Gateway costs roughly \$1 per million requests (negligible for testing).
- No always-on or expensive resources: no EC2, RDS, NAT Gateway, SageMaker endpoints, or provisioned concurrency.
- A zero-spend AWS Budget and Cost Anomaly Detection were configured to alert on any unexpected charge.

## Security notes

- Root account protected with MFA; daily work done via a dedicated IAM admin user (also MFA-protected), not root.
- The Lambda execution role follows least privilege: only s3:GetObject on the single model object.
- No credentials committed: access-key files, .env, and samconfig.toml are excluded via .gitignore.
- Synthetic data only — no PHI or real clinical records.

## Cleanup

    sam delete --stack-name fall-note-triage --region us-east-2
    aws s3 rm s3://<your-bucket-name> --recursive
    aws s3 rb s3://<your-bucket-name>

## What I learned

- Deploying a trained ML model as a serverless inference API on AWS end to end.
- Writing infrastructure-as-code with AWS SAM for reproducible deploys.
- Designing a least-privilege IAM role and reasoning about blast radius.
- Reading CloudWatch logs to debug a live Lambda (diagnosed and fixed a misconfigured environment variable this way).
- Keeping ML dependencies out of Lambda by exporting a model to JSON and re-implementing inference in pure Python.

## Future improvements

- Batch inference: a second Lambda triggered by S3 uploads to incoming/ that writes predictions to predictions/.
- Larger / real dataset and cross-validation for a more meaningful accuracy estimate.
- GenAI extension: swap the local classifier for an Amazon Bedrock call on the same serverless scaffold.
- Temporary credentials / SSO instead of long-lived access keys.
- Input validation and rate limiting on the API endpoint.
