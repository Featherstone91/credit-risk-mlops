import os
import mlflow
import mlflow.sklearn

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score
)

from src.data import (
    load_data,
    validate_data,
    prepare_data,
    split_data
)

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5001")
EXPERIMENT_NAME = "Credit Risk Classification"
MODEL_NAME = "credit-risk-model"


def register_best_model(training_cycle_id):

    if not training_cycle_id:
        raise ValueError("Training cycle ID is required")

    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()

    experiment = client.get_experiment_by_name(
        EXPERIMENT_NAME
    )

    if experiment is None:
        raise ValueError("Experiment not found")

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=(
            "attributes.status = 'FINISHED' "
            f"AND tags.training_cycle_id = '{training_cycle_id}'"
        ),
        order_by=["metrics.roc_auc DESC"]
    )

    baseline_runs = [
        run for run in runs
        if run.info.run_name == "Dummy Classifier"
    ]

    if not baseline_runs:
        raise ValueError("Training cycle has no baseline")

    baseline = baseline_runs[0].data.metrics

    eligible_runs = [
        run for run in runs
        if run.data.metrics.get("roc_auc", 0)
        > baseline["roc_auc"]
        and run.data.metrics.get("accuracy", 0)
        > baseline["accuracy"]
    ]

    if not eligible_runs:
        raise ValueError("No model beats the baseline")

    best_run = eligible_runs[0]
    run_id = best_run.info.run_id

    print("Selected model:", best_run.info.run_name)
    print("Validation ROC-AUC:",
          best_run.data.metrics["roc_auc"])

    logged_models = client.search_logged_models(
        experiment_ids=[experiment.experiment_id],
        filter_string=f"source_run_id = '{run_id}'"
    )

    if not logged_models:
        raise ValueError("Saved model not found")

    model_uri = f"models:/{logged_models[0].model_id}"

    try:
        champion = client.get_model_version_by_alias(
            MODEL_NAME, "champion"
        )
    except MlflowException as exc:
        if exc.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
        champion = None

    if champion is None:
        print("Initial champion registration")
        model = mlflow.sklearn.load_model(model_uri)

        df = load_data()
        validate_data(df)

        X, y = prepare_data(df)

        _, _, X_test, _, _, y_test = split_data(X, y)

        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]

        test_metrics = {
            "test_accuracy": accuracy_score(
                y_test, predictions
            ),
            "test_roc_auc": roc_auc_score(
                y_test, probabilities
            ),
            "test_precision": precision_score(
                y_test, predictions, zero_division=0
            ),
            "test_recall": recall_score(
                y_test, predictions, zero_division=0
            ),
            "test_f1_score": f1_score(
                y_test, predictions, zero_division=0
            )
        }

        print("\nHeld-out test results:")

        for name, value in test_metrics.items():
            print(f"{name}: {value:.4f}")
            client.log_metric(run_id, name, value)

        baseline_accuracy = y_test.value_counts(
            normalize=True
        ).max()

        if (
            test_metrics["test_roc_auc"] <= 0.5
            or test_metrics["test_accuracy"] <= baseline_accuracy
        ):
            raise ValueError("Model failed acceptance criteria")


    else:
        print("Existing champion:", champion.version)
        print("Registering challenger using validation metrics")

    registered_model = mlflow.register_model(
        model_uri=model_uri,
        name=MODEL_NAME
    )

    if champion is None:
        client.set_registered_model_alias(
            name=MODEL_NAME,
            alias="champion",
            version=registered_model.version
        )
        print("Initial champion assigned")
    else:
        print("Existing champion preserved")

    print("\nModel registered successfully")
    print("Model name:", MODEL_NAME)
    print("Version:", registered_model.version)
    print(
        "Role:",
        "Champion" if champion is None else "Challenger"
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--training-cycle-id", required=True)
    args = parser.parse_args()

    register_best_model(args.training_cycle_id)
