from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "default of credit card clients.xls"
)

EXCLUDED_COLUMNS = [
    "ID",
    "SEX",
    "AGE",
    "MARRIAGE",
    "EDUCATION"
]


def load_data():
    df = pd.read_excel(DATA_PATH, header=1)

    df = df.rename(columns={
        "default payment next month": "DEFAULT"
    })

    return df


def validate_data(df):
    if df.empty:
        raise ValueError("Dataset is empty")

    if df.isnull().sum().sum() > 0:
        raise ValueError("Dataset contains missing values")

    if df["ID"].duplicated().any():
        raise ValueError("Duplicate customer IDs detected")

    if set(df["DEFAULT"].unique()) != {0, 1}:
        raise ValueError("Invalid target values")

    print("Data validation passed")


def prepare_data(df):
    df_model = df.drop(columns=EXCLUDED_COLUMNS)

    X = df_model.drop(columns=["DEFAULT"])
    y = df_model["DEFAULT"]

    return X, y


def split_data(X, y):
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.40,
        random_state=42,
        stratify=y
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=42,
        stratify=y_temp
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


if __name__ == "__main__":
    df = load_data()

    validate_data(df)

    X, y = prepare_data(df)

    X_train, X_val, X_test, y_train, y_val, y_test = (
        split_data(X, y)
    )

    print("Training set:", X_train.shape)
    print("Validation set:", X_val.shape)
    print("Test set:", X_test.shape)