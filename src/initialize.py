import os
import shutil
import tempfile
import urllib.request
import zipfile

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src.data import DATA_PATH, load_data, validate_data
from src.pipeline import credit_risk_pipeline

DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/350/"
    "default+of+credit+card+clients.zip"
)


def initialize_dataset():
    if DATA_PATH.is_file() and DATA_PATH.stat().st_size > 0:
        print("Existing dataset preserved")
    else:
        print("Downloading credit risk dataset")

        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory() as directory:
            archive = os.path.join(directory, "dataset.zip")

            urllib.request.urlretrieve(DATASET_URL, archive)

            with (
                zipfile.ZipFile(archive) as dataset,
                dataset.open(DATA_PATH.name) as source,
                DATA_PATH.open("wb") as destination
            ):
                shutil.copyfileobj(source, destination)

        print("Dataset downloaded")

    validate_data(load_data())


def initialize_model():
    mlflow.set_tracking_uri(
        os.environ["MLFLOW_TRACKING_URI"]
    )

    client = MlflowClient()

    try:
        champion = client.get_model_version_by_alias(
            "credit-risk-model",
            "champion"
        )

        print(
            f"Existing champion preserved: "
            f"version {champion.version}"
        )

    except MlflowException as exc:
        if exc.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise

        print("No champion found. Running initial training.")

        credit_risk_pipeline(register_model=True)

        champion = client.get_model_version_by_alias(
            "credit-risk-model",
            "champion"
        )

        print(f"Champion initialized: version {champion.version}")


def initialize_platform():
    print("Initializing Credit Risk MLOps Platform")

    initialize_dataset()
    initialize_model()

    print("Platform initialization complete")


if __name__ == "__main__":
    initialize_platform()
