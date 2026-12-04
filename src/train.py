from uuid import uuid4
import os
import mlflow
import mlflow.sklearn

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score
)

from mlflow.models import infer_signature

from src.data import (
    load_data,
    validate_data,
    prepare_data,
    split_data
)


def train_models():

    training_cycle_id = str(uuid4())
    print(f"Training cycle: {training_cycle_id}")

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5001"))
    mlflow.set_experiment("Credit Risk Classification")

    df = load_data()
    validate_data(df)

    X, y = prepare_data(df)

    X_train, X_val, X_test, y_train, y_val, y_test = (
        split_data(X, y)
    )

    models = {
        "Dummy Classifier": DummyClassifier(
            strategy="most_frequent"
        ),

        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                max_iter=1000,
                random_state=42
            ))
        ]),

        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_leaf=10,
            random_state=42,
            n_jobs=-1
        )
    }

    for name, model in models.items():

        with mlflow.start_run(run_name=name):

            mlflow.set_tag(
                "training_cycle_id",
                training_cycle_id
            )

            model.fit(X_train, y_train)

            predictions = model.predict(X_val)
            probabilities = model.predict_proba(X_val)[:, 1]

            metrics = {
                "accuracy": accuracy_score(
                    y_val, predictions
                ),
                "roc_auc": roc_auc_score(
                    y_val, probabilities
                ),
                "precision": precision_score(
                    y_val, predictions, zero_division=0
                ),
                "recall": recall_score(
                    y_val, predictions, zero_division=0
                ),
                "f1_score": f1_score(
                    y_val, predictions, zero_division=0
                )
            }

            mlflow.log_params(model.get_params())
            mlflow.log_metrics(metrics)

            mlflow.log_param(
                "training_rows", len(X_train)
            )

            mlflow.log_param(
                "number_of_features", X_train.shape[1]
            )

            signature = infer_signature(
                X_train,
                model.predict(X_train)
            )

            mlflow.sklearn.log_model(
                sk_model=model,
                name="model",
                signature=signature,
                input_example=X_train.head(5),
                skops_trusted_types=(
                    ["sklearn.tree._tree.Tree"]
                    if isinstance(model, RandomForestClassifier)
                    else None
                )
            )

            print(f"\n{name}")

            for metric, value in metrics.items():
                print(f"{metric}: {value:.4f}")


    return training_cycle_id


if __name__ == "__main__":
    train_models()
