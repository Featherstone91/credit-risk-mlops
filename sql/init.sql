CREATE TABLE IF NOT EXISTS predictions (
    prediction_id BIGSERIAL PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    model_name TEXT NOT NULL,
    model_version TEXT NOT NULL,
    input_features JSONB NOT NULL,
    prediction SMALLINT NOT NULL
        CHECK (prediction IN (0, 1)),
    default_probability DOUBLE PRECISION NOT NULL
        CHECK (default_probability BETWEEN 0 AND 1),
    latency_ms DOUBLE PRECISION NOT NULL
        CHECK (latency_ms >= 0)
);

CREATE INDEX IF NOT EXISTS idx_predictions_created_at
ON predictions (created_at);


ALTER TABLE predictions
ADD COLUMN IF NOT EXISTS actual_default SMALLINT
CHECK (actual_default IN (0, 1));

ALTER TABLE predictions
ADD COLUMN IF NOT EXISTS outcome_source TEXT;

CREATE TABLE IF NOT EXISTS monitoring_metrics (
    metric_id BIGSERIAL PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    report_type TEXT NOT NULL
        CHECK (report_type IN ('drift', 'performance')),
    model_version TEXT,
    sample_size INTEGER NOT NULL
        CHECK (sample_size > 0),
    metric_name TEXT NOT NULL,
    metric_value DOUBLE PRECISION NOT NULL,
    feature_name TEXT
);

CREATE INDEX IF NOT EXISTS idx_monitoring_metrics_created_at
ON monitoring_metrics (created_at);

CREATE INDEX IF NOT EXISTS idx_monitoring_metrics_name
ON monitoring_metrics (metric_name, created_at);


ALTER TABLE monitoring_metrics
ADD COLUMN IF NOT EXISTS window_start_id BIGINT;

ALTER TABLE monitoring_metrics
ADD COLUMN IF NOT EXISTS window_end_id BIGINT;
