"""
Train the fall / no-fall text classifier and export it as a JSON artifact.

Pipeline: CountVectorizer (bag of words) + Logistic Regression.
We use raw counts (not TF-IDF) so the pure-Python inference in model_utils.py
can reproduce scikit-learn's predictions exactly.
"""

import json
import os

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

import model_utils  # our shared pure-Python prediction code

HERE = os.path.dirname(__file__)
DATA_PATH = os.path.join(HERE, "..", "data", "demo_notes.json")
ARTIFACT_PATH = os.path.join(HERE, "..", "model_artifact", "fall_note_model.json")


def load_data(path):
    with open(path, "r") as f:
        records = json.load(f)
    texts = [r["text"] for r in records]
    labels = [r["label"] for r in records]
    return texts, labels


def main():
    texts, labels = load_data(DATA_PATH)
    print(f"Loaded {len(texts)} notes.")

    # Hold out 25% so we can report honest accuracy on unseen notes.
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.25, random_state=42, stratify=labels
    )

    vectorizer = CountVectorizer(stop_words="english")  # drop filler words
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train_vec, y_train)

    # --- Simple evaluation ---
    preds = clf.predict(X_test_vec)
    acc = accuracy_score(y_test, preds)
    print(f"\nTest accuracy: {acc:.3f}\n")
    print(classification_report(y_test, preds))

    # --- Export the model as plain JSON (numbers only, no sklearn needed) ---
    model = {
        "vocabulary": {tok: int(i) for tok, i in vectorizer.vocabulary_.items()},
        "coef": clf.coef_[0].tolist(),
        "intercept": float(clf.intercept_[0]),
        "classes": clf.classes_.tolist(),
    }
    os.makedirs(os.path.dirname(ARTIFACT_PATH), exist_ok=True)
    with open(ARTIFACT_PATH, "w") as f:
        json.dump(model, f)
    print(f"Saved model artifact to {os.path.abspath(ARTIFACT_PATH)}")

    # --- Verify pure-Python inference matches scikit-learn exactly ---
    mismatches = 0
    for text, sklearn_pred in zip(X_test, preds):
        py_pred = model_utils.predict(text, model)["label"]
        if py_pred != sklearn_pred:
            mismatches += 1
            print(f"  MISMATCH: sklearn={sklearn_pred} python={py_pred} :: {text}")
    if mismatches == 0:
        print("\nVerification passed: pure-Python predictions match scikit-learn.")
    else:
        print(f"\nWARNING: {mismatches} mismatch(es) found.")


if __name__ == "__main__":
    main()