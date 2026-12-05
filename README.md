# Credit Risk MLOps Platform

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Docker](https://img.shields.io/badge/Docker-Compose-blue)
![MLflow](https://img.shields.io/badge/MLflow-Experiment%20Tracking-blue)
![Tests](https://img.shields.io/badge/Tests-44%20Passed-brightgreen)
![CI](https://github.com/Featherstone91/credit-risk-mlops/actions/workflows/ci.yml/badge.svg)

An end-to-end machine learning operations platform for credit card
default prediction, integrating reproducible model training,
experiment tracking, model registration, containerized inference,
automated monitoring, drift detection, alerting and CI/CD.

Developed as a final project for INSY 684 at McGill University.

## 1. Project Overview

Credit risk assessment is a fundamental component of financial
decision-making. Financial institutions use predictive models to
estimate the likelihood that borrowers will fail to meet their
repayment obligations.

However, developing an accurate model is only one component of
a reliable machine learning system. Models must also be deployed,
versioned, monitored, tested and maintained as customer
characteristics and economic conditions evolve.

This project addresses these operational challenges through a
fully containerized credit risk classification platform.

### Project Objectives

- Automate data acquisition, validation and model training.
- Track reproducible experiments and model evaluation results.
- Maintain a versioned model registry.
- Deploy an interactive frontend and REST prediction API.
- Record predictions and observed outcomes in PostgreSQL.
- Monitor operational health, model performance and data drift.
- Automatically trigger alerts when significant drift occurs.
- Validate software and machine learning behavior through testing.
- Automate continuous integration and Docker image publication.
- Enable reproducible deployment through Docker Compose.

## 2. System Architecture

The architecture separates data preparation, model development,
model serving, monitoring and infrastructure automation into
distinct but interconnected components.

```mermaid
flowchart TD
    subgraph DATA["1. Data and Initialization"]
        UCI["UCI Credit Card Clients Dataset"]
        INIT["Platform Initializer"]
        PREP["Data Validation and Feature Preparation"]
        SPLIT["Stratified 60/20/20 Split"]
        UCI --> INIT
        INIT --> PREP
        PREP --> SPLIT
    end

    subgraph TRAIN["2. Training and Model Management"]
        PREF["Prefect Training Pipeline"]
        MODELS["Dummy Baseline / Logistic Regression / Random Forest"]
        MLF["MLflow Experiment Tracking"]
        SELECT["Validation-Based Model Selection"]
        EVAL["Held-Out Test Evaluation"]
        REG["MLflow Model Registry"]
        CHAMP["Champion Model"]
        CHALL["Challenger Models"]
        ART[("Model Artifacts")]
        META[("MLflow SQLite Metadata")]

        PREF --> MODELS
        MODELS -->|"Parameters, metrics and models"| MLF
        MLF --> SELECT
        SELECT -->|"Initial champion"| EVAL
        EVAL --> REG
        SELECT -->|"Subsequent candidates"| REG
        REG --> CHAMP
        REG --> CHALL
        MLF --> ART
        MLF --> META
    end

    subgraph SERVE["3. Model Serving and Traffic Simulation"]
        USER["End User"]
        UI["Streamlit Frontend"]
        API["FastAPI Prediction Service"]
        SIM["Normal and Drift Traffic Simulator"]
        DB[("PostgreSQL: Predictions, Outcomes and Monitoring Metrics")]

        USER <-->|"Customer inputs and risk results"| UI
        UI <-->|"HTTP / JSON"| API
        SIM <-->|"Prediction requests and responses"| API
        API -->|"Prediction records"| DB
        SIM -->|"Known outcomes for normal traffic"| DB
    end

    subgraph MON["4. Monitoring and Alerting"]
        EV["Evidently Automated Monitoring"]
        REPORTS["HTML and JSON Reports"]
        PROM["Prometheus"]
        GRAF["Grafana Dashboard"]
        ALERT["Automated Drift Alert"]

        EV --> REPORTS
        EV -->|"Drift and classification metrics"| PROM
        API -->|"Request count, latency and errors"| PROM
        PROM -->|"Live metrics"| GRAF
        GRAF -->|"Drift share at least 50 percent"| ALERT
    end

    subgraph CICD["5. Infrastructure and CI/CD"]
        GIT["GitHub Repository"]
        CI["GitHub Actions"]
        LINT["Ruff Linting"]
        TEST["Pytest Unit and Integration Tests"]
        BUILD["Docker Image Build"]
        GHCR["GitHub Container Registry"]
        COMPOSE["Docker Compose"]

        GIT --> CI
        CI --> LINT
        LINT --> TEST
        TEST -->|"Successful main branch validation"| BUILD
        BUILD --> GHCR
        CI -.->|"Integration test environment"| COMPOSE
    end

    SPLIT -->|"Training and validation data"| PREF
    SPLIT -->|"Held-out evaluation data"| EVAL
    SPLIT -->|"Held-out test observations"| SIM
    SPLIT -->|"Training reference distribution"| EV
    INIT -.->|"Train if no champion exists"| PREF

    CHAMP -->|"Load model at startup"| API
    DB -->|"Latest 500 prediction records"| EV
    EV -->|"Persist monitoring results"| DB
    DB -->|"Historical metrics"| GRAF

    COMPOSE -.-> INIT
    COMPOSE -.-> PREF
    COMPOSE -.-> MLF
    COMPOSE -.-> API
    COMPOSE -.-> UI
    COMPOSE -.-> DB
    COMPOSE -.-> EV
    COMPOSE -.-> PROM
    COMPOSE -.-> GRAF
```

For a standalone architecture diagram, see
[System Architecture](docs/architecture.md).

### Runtime Workflow

1. Docker Compose starts the infrastructure services.
2. The initializer downloads and validates the dataset if needed.
3. Prefect coordinates model training and registration when no
   champion model exists.
4. FastAPI loads the registered champion model from MLflow.
5. Users submit financial information through Streamlit or the API.
6. Predictions are returned and recorded in PostgreSQL.
7. The simulator generates normal and drifted prediction traffic.
8. Evidently evaluates recent predictions against the training
   reference distribution.
9. Monitoring results are persisted in PostgreSQL and exposed
   through Prometheus metrics.
10. Grafana displays operational and model monitoring results
    and evaluates the automated drift alert.

## 3. Technology Stack

| Technology | Responsibility |
|---|---|
| Python 3.11 | Application development and automation |
| pandas | Data preparation and validation |
| scikit-learn | Classification models and evaluation |
| Prefect | Training pipeline orchestration |
| MLflow | Experiment tracking and model registry |
| FastAPI | REST prediction service |
| Pydantic | API input validation |
| Streamlit | Interactive prediction frontend |
| PostgreSQL | Prediction, outcome and monitoring storage |
| Evidently | Data drift and classification performance monitoring |
| Prometheus | Operational and model monitoring metrics |
| Grafana | Dashboards, historical visualization and alerting |
| Docker | Reproducible application environments |
| Docker Compose | Multi-service deployment and orchestration |
| Pytest | Automated unit and integration testing |
| Ruff | Automated Python linting |
| GitHub Actions | Continuous integration and image publication |
| GitHub Container Registry | Published Docker images |

## 4. Dataset and Feature Engineering

The project uses the Default of Credit Card Clients dataset
from the UCI Machine Learning Repository.

**Source:** [UCI Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)

The dataset contains 30,000 credit card customer observations
from Taiwan, with historical repayment information, credit
limits, billing amounts and payment amounts.

The prediction target indicates whether a customer defaults
on their credit card payment in the following month.

### Input Features

The deployed model uses 19 financial features.

| Feature group | Number of features |
|---|---:|
| Credit limit | 1 |
| Historical repayment status | 6 |
| Historical billing amounts | 6 |
| Historical payment amounts | 6 |
| Total | 19 |

Customer identifiers and demographic variables are excluded
from the model inputs. This reduces reliance on personal
characteristics but does not establish model fairness.

### Data Validation

The data pipeline validates:

- Dataset availability and non-empty contents.
- Missing values.
- Duplicate customer identifiers.
- Binary target values.
- Required input structure.

### Data Partitioning

A reproducible stratified split is generated using random seed 42.

| Partition | Observations | Proportion | Purpose |
|---|---:|---:|---|
| Training | 18,000 | 60% | Model fitting and drift reference |
| Validation | 6,000 | 20% | Candidate model evaluation and selection |
| Test | 6,000 | 20% | Initial champion evaluation and traffic replay |

The test partition is excluded from model fitting and candidate
selection. It is subsequently reused for monitoring demonstrations.

## 5. Model Development and Evaluation

Three candidate classification models are evaluated:

- Dummy Classifier: majority-class benchmark.
- Logistic Regression: standardized linear classification model.
- Random Forest: nonlinear ensemble classification model.

### Validation Results

| Model | Accuracy | ROC AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Dummy Classifier | 0.7788 | 0.5000 | - | - | - |
| Logistic Regression | 0.8072 | 0.7055 | 0.6889 | 0.2336 | 0.3489 |
| Random Forest | 0.8140 | 0.7745 | 0.6596 | 0.3286 | 0.4386 |

Candidate models must outperform the dummy baseline in both
accuracy and ROC AUC. Among eligible models, the candidate
with the highest validation ROC AUC is selected.

The Random Forest was selected as the initial champion.

### Random Forest Configuration

| Hyperparameter | Value |
|---|---:|
| Number of estimators | 100 |
| Maximum tree depth | 10 |
| Minimum samples per leaf | 10 |
| Random seed | 42 |

### Held-Out Test Results

| Metric | Result |
|---|---:|
| Accuracy | 0.8220 |
| ROC AUC | 0.7815 |
| Precision | 0.6880 |
| Recall | 0.3572 |
| F1 score | 0.4702 |

The selected model demonstrates improved discrimination over
the majority-class baseline. Its relatively low recall remains
an important limitation for practical credit risk applications.

The primary objective of this project is the implementation of
a reliable MLOps lifecycle rather than extensive hyperparameter
optimization.

## 6. Installation and Deployment

### Prerequisites

- Git
- Docker Engine or Docker Desktop
- Docker Compose v2 or later
- Internet access for initial dataset acquisition and image builds

A local Python installation is not required to deploy the
containerized platform. Python 3.11 is recommended for local
development, traffic simulation and automated testing.

### Clone the Repository

```bash
git clone https://github.com/Featherstone91/credit-risk-mlops.git
cd credit-risk-mlops
```

### Start the Complete Platform

```bash
docker compose up -d --build --wait
```

The initial deployment automatically:

- Builds the application and monitoring images.
- Starts PostgreSQL, MLflow and Prefect.
- Downloads the dataset if it is unavailable locally.
- Validates the dataset.
- Trains and registers an initial champion if required.
- Starts the prediction API and frontend.
- Starts the monitoring service, Prometheus and Grafana.
- Provisions Grafana dashboards, data sources and alert rules.

The initial startup may take several minutes.

Alternatively, use the provided bootstrap script:

```bash
bash scripts/bootstrap.sh
```

### Verify Deployment

```bash
docker compose ps -a
curl http://127.0.0.1:8000/health
```

The initializer is a one-time service and should exit
successfully after completing initialization.

### Service Endpoints

| Service | Local URL |
|---|---|
| Streamlit frontend | http://127.0.0.1:8501 |
| FastAPI documentation | http://127.0.0.1:8000/docs |
| API health | http://127.0.0.1:8000/health |
| MLflow | http://127.0.0.1:5001 |
| Prefect | http://127.0.0.1:4200 |
| Grafana | http://127.0.0.1:3000 |
| Prometheus | http://127.0.0.1:9090 |
| Monitoring metrics | http://127.0.0.1:9101/metrics |
| PostgreSQL | 127.0.0.1:5432 |

Grafana uses the local development username and password
admin/admin by default. These credentials are intended only
for the isolated local demonstration environment.

## 7. Using the Prediction Platform

### Streamlit Frontend

Open http://127.0.0.1:8501.

The frontend provides an interactive interface for entering
customer financial characteristics and obtaining a credit
default prediction.

Users can select predefined customer profiles or provide
custom financial inputs.

### FastAPI Prediction Service

The API provides the following endpoints:

| Method | Endpoint | Purpose |
|---|---|---|
| GET | / | Service information |
| GET | /health | Service and model availability |
| POST | /predict | Credit default prediction |
| GET | /metrics | Prometheus metrics |
| GET | /docs | Interactive API documentation |

Example prediction request:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "LIMIT_BAL": 50000,
    "PAY_0": 3,
    "PAY_2": 3,
    "PAY_3": 2,
    "PAY_4": 2,
    "PAY_5": 2,
    "PAY_6": 2,
    "BILL_AMT1": 49000,
    "BILL_AMT2": 48000,
    "BILL_AMT3": 47000,
    "BILL_AMT4": 46000,
    "BILL_AMT5": 45000,
    "BILL_AMT6": 44000,
    "PAY_AMT1": 0,
    "PAY_AMT2": 500,
    "PAY_AMT3": 0,
    "PAY_AMT4": 500,
    "PAY_AMT5": 1000,
    "PAY_AMT6": 500
  }'
```

The response includes the predicted class, estimated default
probability, prediction identifier, model name, model version
and inference latency.

Every successful prediction is recorded in PostgreSQL.

## 8. Training and Model Lifecycle

### Prefect Orchestration

The training pipeline coordinates data validation, candidate
model training, evaluation and optional model registration.

Training flow execution can be inspected through the Prefect
interface at http://127.0.0.1:4200.

### MLflow Experiment Tracking

The Credit Risk Classification experiment records candidate
model parameters, validation metrics and model artifacts.

Training cycle identifiers ensure that model selection
compares candidates from the same training cycle.

### Model Registry

The registered model is named credit-risk-model.

The initial accepted model receives the champion alias.
FastAPI resolves this alias when loading the model at startup.

Subsequent training cycles can register challenger versions
without automatically replacing the existing champion.

### Run a New Training Cycle

To train and track candidate models without registration:

```bash
docker compose run --rm --no-deps trainer
```

To train candidates and register the selected model:

```bash
docker compose run --rm --no-deps trainer python -c "from src.pipeline import credit_risk_pipeline; credit_risk_pipeline(register_model=True)"
```

If a champion already exists, the registration pipeline
preserves it and registers the selected candidate as a
challenger.

The system deliberately separates model registration from
production promotion. A drift alert does not automatically
replace the deployed model.

## 9. Monitoring and Observability

The platform combines operational monitoring, statistical
data drift detection and classification performance monitoring.

### Operational Monitoring

FastAPI exposes Prometheus metrics for:

- HTTP request counts.
- Prediction throughput.
- HTTP request duration.
- Inference latency.
- HTTP error activity.
- Predicted default probabilities.
- Prediction counts by model version and classification.

Grafana visualizes these metrics through a provisioned
monitoring dashboard.

### Data Drift Detection

Evidently compares incoming financial features against the
18,000-observation training reference distribution.

| Monitoring parameter | Configuration |
|---|---|
| Reference dataset | Training partition |
| Monitoring window | Latest 500 predictions |
| Monitoring interval | 60 seconds between cycles |
| Monitored features | 19 |
| Dataset drift threshold | 50% of features |
| Alert evaluation interval | 20 seconds |
| Alert pending period | 30 seconds |

The monitoring service generates HTML and JSON reports,
exposes Prometheus metrics and stores historical monitoring
results in PostgreSQL.

### Monitoring Window Selection

An experimental reliability study compared monitoring
windows of 100, 250 and 500 observations across three
random seeds under normal and synthetically drifted traffic.

| Window | Normal false alerts | Drift correctly detected |
|---|---:|---:|
| 100 | 3/3 | 3/3 |
| 250 | 0/3 | 3/3 |
| 500 | 0/3 | 3/3 |

The 500-observation window provided the clearest separation
between normal and drifted traffic in the tested scenarios.

The original 50% alert threshold was retained.

A larger monitoring window reduces sensitivity to sampling
variability in these experiments but requires more incoming
predictions before a complete monitoring cycle can occur.

These results are experimental and do not establish a
universal false-alert rate.

### Classification Performance Monitoring

Evidently calculates the following metrics when sufficient
valid labeled predictions are available:

- Accuracy
- Precision
- Recall
- F1 score
- ROC AUC
- Log loss

Normal simulated traffic includes known outcomes from the
held-out test partition.

Synthetic drift modifies customer characteristics, making
the original outcomes unsuitable as ground-truth labels.
Consequently, classification performance is reported as
unavailable when valid outcomes are absent.

The monitoring service also reports label coverage,
labeled prediction counts and performance availability.

### Automated Alerting

Grafana evaluates the monitored drift share against the
50% threshold.

A sustained threshold breach activates the provisioned
Credit Risk Data Drift Detected alert.

When the drift condition clears, the alert automatically
returns to its normal state.

## 10. Reproducible Monitoring Demonstration

### Prepare the Local Python Environment

With the Docker platform running, create a Python 3.11
environment and install the application dependencies.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
```

Create a local environment file if one does not exist:

```bash
test -f .env || cp .env.example .env
set -a
source .env
set +a
```

If custom database credentials were used during deployment,
the local environment must contain the matching values.

### Scenario 1: Normal Traffic

```bash
python -m src.simulate --mode normal --count 500 --interval 0.1 --seed 42
```

Allow approximately two minutes for monitoring and alert
evaluation to update.

Normal traffic replays held-out financial observations and
records their known default outcomes.

![Operational monitoring](docs/screenshots/normal-monitoring.png)

![Normal data drift](docs/screenshots/normal-drift.png)

![Normal classification performance](docs/screenshots/normal-model-performance.png)

### Scenario 2: Synthetic Data Drift

```bash
python -m src.simulate --mode drift --count 500 --interval 0.1 --seed 42
```

The drift scenario modifies customer financial characteristics:

- Credit limits are reduced by 40%, subject to a minimum.
- Repayment delay status increases by two levels, subject to a cap.
- Historical payment amounts are reduced by 60%.

Allow approximately two minutes for monitoring and alert
evaluation to update.

![Detected feature drift](docs/screenshots/drift-monitoring.png)

![Grafana firing alert](docs/screenshots/drift-alert.png)

![Performance unavailable without labels](docs/screenshots/drift-model-performance.png)

### Scenario 3: Recovery

```bash
python -m src.simulate --mode normal --count 500 --interval 0.1 --seed 42
```

The monitoring window returns to normal observations.
The drift indicator clears and the alert returns to Normal.

![Monitoring recovery](docs/screenshots/recovery-monitoring.png)

![Recovered Grafana alert](docs/screenshots/recovery-alert.png)

### Demonstration Results

The following results were observed during live testing
of the deployed platform.

| Metric | Normal | Drift | Recovery |
|---|---:|---:|---:|
| Data drift share | 0.00% | 68.42% | 0.00% |
| Drifted features | 0/19 | 13/19 | 0/19 |
| Labeled predictions | 500 | 0 | 500 |
| Label coverage | 100% | 0% | 100% |
| Performance available | Yes | No | Yes |
| Grafana alert | Normal | Firing | Normal |
| Monitoring cycle | Success | Success | Success |

The normal monitoring window produced the following
classification performance results:

| Metric | Observed value |
|---|---:|
| Accuracy | 0.7800 |
| Precision | 0.6042 |
| Recall | 0.2417 |
| F1 score | 0.3452 |
| ROC AUC | 0.7525 |
| Log loss | 0.4796 |

These are monitoring-window results rather than the original
full held-out test evaluation.

### Historical Monitoring

PostgreSQL stores timestamped drift, classification performance
and label coverage measurements.

Grafana queries these records to visualize the complete
normal, drift and recovery sequence.

![Historical monitoring lifecycle](docs/screenshots/historical-monitoring.png)

Historical classification charts may visually connect available
observations across periods without labels. Such connections
do not represent measured performance during those periods.

### Inspect Monitoring Metrics

```bash
curl -s http://127.0.0.1:9101/metrics
```

### Generate Standalone Monitoring Reports

```bash
docker compose run --rm --no-deps monitor python -m src.monitor --name manual --limit 500
```

Generated monitoring reports are stored locally in reports/.

## 11. Automated Testing and Code Quality

The automated test suite contains 44 tests covering both
machine learning behavior and platform integration.

| Test category | Tests |
|---|---:|
| Data validation and preprocessing | 11 |
| Model validation | 5 |
| API integration | 12 |
| Drift detection | 6 |
| Monitoring service availability | 3 |
| Classification performance and persistence | 7 |
| Total | 44 |

Tests cover:

- Dataset validation and reproducible stratified partitions.
- Separation of training, validation and test observations.
- Baseline model comparison.
- Valid and deterministic model predictions.
- Expected prediction behavior across risk profiles.
- API input validation and error handling.
- Prediction persistence in PostgreSQL.
- Prometheus metric availability.
- Normal and drifted traffic across three random seeds.
- Classification performance with missing or insufficient labels.
- Model-version-aware performance evaluation.
- Historical monitoring metric persistence.

### Run Linting

```bash
python -m ruff check .
```

### Run Automated Tests

Start the Docker platform and activate the local Python
environment before executing the tests.

```bash
set -a
source .env
set +a
python -m pytest -v
```

The final local validation completed with 44 passing tests
and zero failures.

Two non-blocking warnings relate to future deprecation
of the Excel-reading engine.

## 12. Continuous Integration and Delivery

GitHub Actions automates platform validation and Docker
image publication.

The workflow is defined in
[.github/workflows/ci.yml](.github/workflows/ci.yml).

### Continuous Integration

The validation workflow runs on pull requests targeting
main, pushes to main and manual workflow execution.

The workflow:

1. Checks out the repository.
2. Configures Python 3.11.
3. Installs application and development dependencies.
4. Runs Ruff against source code and tests.
5. Validates the Docker Compose configuration.
6. Builds and starts the complete platform.
7. Verifies monitoring service availability.
8. Runs the automated test suite.
9. Uploads test results and coverage reports.
10. Collects diagnostic logs if validation fails.
11. Shuts down the infrastructure.

### Continuous Delivery

After successful validation on the main branch, a separate
job builds and publishes the application and monitoring
Docker images to GitHub Container Registry.

| Image | Registry |
|---|---|
| Application | ghcr.io/featherstone91/credit-risk-mlops/app |
| Monitoring | ghcr.io/featherstone91/credit-risk-mlops/monitor |

Each image is published with a latest tag and a
commit-SHA-specific tag.

GitHub Actions authenticates to the registry using its
automatically provided GITHUB_TOKEN.

The publication job rebuilds the images from the validated
repository revision. Local Docker Compose deployment builds
images directly from repository source.

## 13. Repository Structure

```text
credit-risk-mlops/
|-- .github/workflows/
|   `-- ci.yml
|-- docs/
|   |-- architecture.md
|   `-- screenshots/
|-- monitoring/
|   |-- grafana/
|   |   |-- dashboards/
|   |   `-- provisioning/
|   `-- prometheus/
|-- notebooks/
|   `-- 01_data_exploration.ipynb
|-- scripts/
|   `-- bootstrap.sh
|-- sql/
|   `-- init.sql
|-- src/
|   |-- api.py
|   |-- data.py
|   |-- database.py
|   |-- frontend.py
|   |-- initialize.py
|   |-- metrics.py
|   |-- monitor.py
|   |-- monitor_service.py
|   |-- performance.py
|   |-- pipeline.py
|   |-- register.py
|   |-- simulate.py
|   `-- train.py
|-- tests/
|   |-- test_data.py
|   |-- test_integration.py
|   |-- test_model.py
|   |-- test_monitoring.py
|   `-- test_performance.py
|-- Dockerfile
|-- Dockerfile.monitor
|-- docker-compose.yml
|-- requirements.txt
|-- requirements-monitor.txt
|-- requirements-dev.txt
|-- pytest.ini
|-- ruff.toml
|-- .env.example
|-- .gitignore
`-- README.md
```

## 14. Security and Configuration

Environment variables configure database connectivity
and service credentials.

The repository provides an example environment file
for local development.

Local environment files, database files, generated reports,
downloaded datasets and model artifacts are excluded
from version control.

Docker services expose their host ports through the
loopback interface to support local development.

The default database and Grafana credentials are public
development placeholders, not production secrets.

A production deployment would require secure credential
management, authentication, encrypted communications,
access controls and appropriate network isolation.

## 15. Limitations and Future Improvements

This platform is an educational MLOps implementation
and is not intended for production lending decisions.

Important limitations include:

- The historical dataset represents a specific geographic
  market and time period.
- The dataset may not generalize to contemporary borrowers
  or other financial markets.
- Default-class recall remains relatively low.
- Predicted probabilities have not undergone dedicated
  probability calibration.
- Excluding demographic variables does not guarantee fairness.
- Synthetic drift does not reproduce every form of
  real-world distribution or concept drift.
- Replayed test observations are not independent new
  production observations.
- Real-world performance monitoring would require reliable
  delayed outcome collection.
- The monitoring service reevaluates the latest window,
  including when no new predictions have arrived.
- The system implements automated drift alerting rather
  than automatic retraining or model promotion.
- The local infrastructure is not designed for high
  availability or distributed production workloads.
- CI coverage reports do not fully measure Python execution
  inside separate service containers.

Future improvements could include probability calibration,
cost-sensitive model selection, fairness evaluation,
delayed outcome ingestion, automated retraining workflows,
controlled champion promotion and production-grade security.

## 16. Shutdown and Persistence

Stop the platform using:

```bash
docker compose down
```

This removes the running service containers while retaining
named volumes and locally mounted data and artifact directories.

Restart the platform using:

```bash
docker compose up -d --build --wait
```

Avoid deleting persistent volumes unless a complete reset
is intentional. Removing volumes can delete stored
predictions, monitoring history, model registry metadata
and service configuration.

## 17. Acknowledgments

- UCI Machine Learning Repository for the credit card
  default dataset.
- The open-source communities supporting scikit-learn,
  MLflow, Prefect, FastAPI, Streamlit, Evidently,
  PostgreSQL, Prometheus, Grafana and Docker.

Developed by Jacob Featherstone as an individual
INSY 684 final project at McGill University.
