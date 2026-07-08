"""
Online inference Lambda handler.

Triggered via API Gateway. Expects a JSON body like:
    {"text": "Patient slipped and fell on the floor."}
Returns:
    {"label": "fall", "confidence": 0.91, "top_words": [...]}

The model artifact is loaded from S3 once per cold start and cached in memory
so subsequent invocations on the same container are fast.
"""

import json
import os

import boto3  # AWS SDK for Python; available in the Lambda runtime by default

import model_utils

# Read configuration from environment variables (set in the SAM template later).
MODEL_BUCKET = os.environ.get("MODEL_BUCKET")
MODEL_KEY = os.environ.get("MODEL_KEY", "model/fall_note_model.json")

# Module-level cache: loaded once per container, reused across invocations.
_model = None
_s3 = boto3.client("s3")


def _get_model():
    """Load and cache the model artifact from S3."""
    global _model
    if _model is None:
        response = _s3.get_object(Bucket=MODEL_BUCKET, Key=MODEL_KEY)
        _model = json.loads(response["Body"].read())
    return _model


def lambda_handler(event, context):
    """API Gateway entry point."""
    try:
        # API Gateway (HTTP API) delivers the POST body as a JSON string.
        body = event.get("body")
        if isinstance(body, str):
            body = json.loads(body) if body else {}
        elif body is None:
            body = {}

        text = body.get("text")
        if not text:
            return _response(400, {"error": "Missing 'text' in request body."})

        model = _get_model()
        result = model_utils.predict(text, model)
        return _response(200, result)

    except Exception as e:
        # Log the real error to CloudWatch; return a generic message to caller.
        print(f"ERROR: {e}")
        return _response(500, {"error": "Internal error during prediction."})


def _response(status_code, body_dict):
    """Build an API Gateway-compatible HTTP response."""
    return {
        "statusCode": status_code,
        "headers": {"Content-Type": "application/json"},
        "body": json.dumps(body_dict),
    }