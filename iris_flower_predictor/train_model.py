"""
train_model.py
--------------
Train a Random Forest classifier on the Iris dataset
and save it to `model.pkl` for use by the Streamlit app.

Usage:
    python train_model.py
"""

import pickle

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

from dataset_loader import load_dataset, FEATURE_COLUMNS


MODEL_PATH = "model.pkl"


def train_and_save(model_path: str = MODEL_PATH):
    """Train a Random Forest model and pickle it to disk."""

    # 1) Load dataset
    df, features, target_names = load_dataset()
    X = df[FEATURE_COLUMNS]
    y = df["species"]

    # 2) Train / test split (stratified for balanced classes)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 3) Train Random Forest
    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)

    # 4) Evaluate
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"✅ Model trained — Accuracy: {accuracy * 100:.2f}%\n")
    print(classification_report(y_test, y_pred))

    # 5) Save model + metadata in one pickle file
    artifact = {
        "model": model,
        "feature_names": FEATURE_COLUMNS,
        "target_names": target_names,
        "accuracy": float(accuracy),
    }
    with open(model_path, "wb") as f:
        pickle.dump(artifact, f)

    print(f"💾 Saved model to {model_path}")
    return artifact


if __name__ == "__main__":
    train_and_save()
