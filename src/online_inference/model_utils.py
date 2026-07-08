"""
Shared model utilities for the fall / no-fall text classifier.

The model is trained with scikit-learn (see train_model.py) but exported as a
plain JSON artifact. The prediction functions here use ONLY the Python standard
library, so they can run inside AWS Lambda with no scikit-learn / numpy
dependency. This keeps the Lambda deployment tiny and simple.
"""

import json
import math
import re


# --- Text tokenizer -------------------------------------------------------
# This MUST match scikit-learn's default CountVectorizer token pattern so that
# local (sklearn) predictions and pure-Python predictions agree exactly.
# scikit-learn's default keeps tokens of 2+ alphanumeric characters, lowercased.
_TOKEN_PATTERN = re.compile(r"(?u)\b\w\w+\b")


def tokenize(text):
    """Lowercase the text and split it into tokens (words of 2+ chars)."""
    return _TOKEN_PATTERN.findall(text.lower())


# --- Prediction (pure Python) ---------------------------------------------
def predict(text, model):
    """
    Predict the label for a single piece of text.

    `model` is the dict loaded from the JSON artifact. It contains:
      - vocabulary: {token: column_index}
      - coef:       list of logistic-regression weights, one per vocab column
      - intercept:  the bias term
      - classes:    [negative_label, positive_label]  (index 0 and 1)

    Returns a dict: {"label": str, "confidence": float, "top_words": [...]}
    """
    vocabulary = model["vocabulary"]
    coef = model["coef"]
    intercept = model["intercept"]
    classes = model["classes"]

    # 1. Turn the text into counts per known vocabulary word (bag of words).
    counts = {}
    for token in tokenize(text):
        if token in vocabulary:
            counts[token] = counts.get(token, 0) + 1

    # 2. Compute the logistic-regression score: intercept + sum(weight * count).
    #    Also track each word's contribution so we can explain the prediction.
    score = intercept
    contributions = []
    for token, count in counts.items():
        col = vocabulary[token]
        weight = coef[col]
        contribution = weight * count
        score += contribution
        contributions.append((token, contribution))

    # 3. Sigmoid turns the score into a probability for the positive class.
    prob_positive = 1.0 / (1.0 + math.exp(-score))

    # 4. Pick the label and report confidence in the chosen label.
    if prob_positive >= 0.5:
        label = classes[1]
        confidence = prob_positive
        # words pushing TOWARD the positive class (largest positive contribution)
        contributions.sort(key=lambda x: x[1], reverse=True)
    else:
        label = classes[0]
        confidence = 1.0 - prob_positive
        # words pushing TOWARD the negative class (most negative contribution)
        contributions.sort(key=lambda x: x[1])

    top_words = [w for w, c in contributions[:3]]

    return {
        "label": label,
        "confidence": round(confidence, 4),
        "top_words": top_words,
    }


def load_model(path):
    """Load a JSON model artifact from a local file path."""
    with open(path, "r") as f:
        return json.load(f)