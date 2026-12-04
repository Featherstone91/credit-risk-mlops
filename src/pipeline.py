from prefect import flow, task, get_run_logger

from src.data import load_data, validate_data
from src.train import train_models
from src.register import register_best_model


@task(name="Validate Dataset")
def data_validation_task():
    logger = get_run_logger()

    df = load_data()
    validate_data(df)

    logger.info(f"Validated {len(df)} observations")


@task(name="Train Candidate Models")
def training_task():
    logger = get_run_logger()

    logger.info("Starting model training")
    training_cycle_id = train_models()
    logger.info("Model training completed")
    logger.info(f"Training cycle: {training_cycle_id}")

    return training_cycle_id


@task(name="Evaluate and Register Model")
def registration_task(training_cycle_id):
    logger = get_run_logger()

    logger.info("Starting model selection")
    register_best_model(training_cycle_id)
    logger.info("Model registration completed")


@flow(name="Credit Risk Training Pipeline",
      log_prints=True)
def credit_risk_pipeline(register_model=False):

    data_validation_task()

    training_cycle_id = training_task()

    if register_model:
        registration_task(training_cycle_id)


if __name__ == "__main__":
    credit_risk_pipeline()
