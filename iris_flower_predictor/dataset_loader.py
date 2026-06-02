"""
dataset_loader.py
-----------------
Utility module to load the Iris dataset.

Tries to load from a local `Iris.csv` file first (Kaggle-style format).
Falls back to scikit-learn's built-in Iris dataset if the file is missing.

Returns a clean pandas DataFrame and feature/target metadata.
"""

import os
import pandas as pd
from sklearn.datasets import load_iris


# Standard column names used across the project
FEATURE_COLUMNS = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)",
]
TARGET_COLUMN = "species"
TARGET_NAMES = ["setosa", "versicolor", "virginica"]


def load_dataset(csv_path: str = "Iris.csv"):
    """
    Load the Iris dataset.

    Parameters
    ----------
    csv_path : str
        Path to a local Iris.csv file (Kaggle format).

    Returns
    -------
    df : pd.DataFrame
        DataFrame with 4 feature columns + 'species' target column.
    feature_names : list[str]
    target_names  : list[str]
    """
    # 1) Try local CSV (Kaggle format: Id, SepalLengthCm, ..., Species)
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)

        # Drop the Id column if present
        if "Id" in df.columns:
            df = df.drop(columns=["Id"])

        # Rename to standard column names
        rename_map = {
            "SepalLengthCm": "sepal length (cm)",
            "SepalWidthCm":  "sepal width (cm)",
            "PetalLengthCm": "petal length (cm)",
            "PetalWidthCm":  "petal width (cm)",
            "Species":       "species",
        }
        df = df.rename(columns=rename_map)

        # Normalize species labels: "Iris-setosa" -> "setosa"
        df["species"] = (
            df["species"].str.replace("Iris-", "", regex=False).str.lower()
        )
        return df, FEATURE_COLUMNS, TARGET_NAMES

    # 2) Fallback to scikit-learn built-in dataset
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=FEATURE_COLUMNS)
    df["species"] = [iris.target_names[i] for i in iris.target]
    return df, FEATURE_COLUMNS, TARGET_NAMES


if __name__ == "__main__":
    df, features, targets = load_dataset()
    print(f"Loaded {len(df)} rows")
    print(df.head())
    print("Species counts:")
    print(df["species"].value_counts())
