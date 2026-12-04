# System Architecture

An end-to-end credit risk MLOps platform covering data acquisition, model training, experiment tracking, model registration, containerized inference, automated monitoring, alerting and CI/CD.

## End-to-End Architecture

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
