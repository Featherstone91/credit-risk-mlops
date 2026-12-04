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
