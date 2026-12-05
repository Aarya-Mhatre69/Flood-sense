-- FloodSense - initial schema (final, secure state; idempotent, safe to re-run).
-- Run in the Supabase SQL editor. Fresh databases end up exactly in the state
-- migration 002 describes; 002 remains as an idempotent upgrade path for
-- projects that applied the earlier (world-writable) version of this file.
--
-- Access model:
--   * anon / authenticated : SELECT on `cities` only.
--   * predictions, flood_events : service_role only (bypasses RLS; backend key,
--                                  never shipped to a browser).
BEGIN;

-- cities ----------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS cities (
    id                  uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    name                text UNIQUE NOT NULL,
    display_name        text,
    center_lat          float8,
    center_lon          float8,
    node_count          int,
    edge_count          int,
    data_source         text,
    graph_storage_path  text,
    model_weights_path  text,
    created_at          timestamptz DEFAULT now(),
    updated_at          timestamptz DEFAULT now()
);

ALTER TABLE cities DROP CONSTRAINT IF EXISTS cities_data_source_check;
ALTER TABLE cities ADD CONSTRAINT cities_data_source_check
    CHECK (data_source IS NULL OR data_source IN ('swmm', 'osm', 'synthetic'));

CREATE INDEX IF NOT EXISTS idx_cities_name ON cities (name);

CREATE OR REPLACE FUNCTION update_updated_at()
RETURNS TRIGGER LANGUAGE plpgsql
SET search_path = ''
AS $$
BEGIN NEW.updated_at = now(); RETURN NEW; END;
$$;

DROP TRIGGER IF EXISTS cities_updated_at ON cities;
CREATE TRIGGER cities_updated_at
    BEFORE UPDATE ON cities
    FOR EACH ROW EXECUTE FUNCTION update_updated_at();

-- predictions (bounded summary rows; never per-node payloads) -----------------
CREATE TABLE IF NOT EXISTS predictions (
    id                  uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    city_id             uuid REFERENCES cities(id) ON DELETE CASCADE,
    requested_at        timestamptz DEFAULT now(),
    rainfall_mm_hr      float8,
    data_source         text,
    flooded_nodes       int,
    critical_nodes      int,
    max_flood_risk      float8,
    inference_time_ms   float8,
    node_count          int,
    payload             jsonb
);

ALTER TABLE predictions DROP CONSTRAINT IF EXISTS predictions_payload_small;
ALTER TABLE predictions ADD CONSTRAINT predictions_payload_small
    CHECK (payload IS NULL OR pg_column_size(payload) <= 16384);

ALTER TABLE predictions DROP CONSTRAINT IF EXISTS predictions_ranges;
ALTER TABLE predictions ADD CONSTRAINT predictions_ranges
    CHECK (
        (max_flood_risk IS NULL OR max_flood_risk BETWEEN 0 AND 1)
        AND (rainfall_mm_hr IS NULL OR rainfall_mm_hr >= 0)
        AND (flooded_nodes IS NULL OR flooded_nodes >= 0)
    );

CREATE INDEX IF NOT EXISTS idx_predictions_city_time
    ON predictions (city_id, requested_at DESC);

-- flood_events ----------------------------------------------------------------
CREATE TABLE IF NOT EXISTS flood_events (
    id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    city_id         uuid REFERENCES cities(id) ON DELETE CASCADE,
    detected_at     timestamptz DEFAULT now(),
    rainfall_mm_hr  float8,
    critical_nodes  int,
    max_risk        float8,
    resolved_at     timestamptz   -- NULL means ongoing
);

CREATE INDEX IF NOT EXISTS idx_flood_events_city ON flood_events (city_id);
CREATE INDEX IF NOT EXISTS idx_flood_events_open
    ON flood_events (city_id) WHERE resolved_at IS NULL;

-- Row Level Security ----------------------------------------------------------
ALTER TABLE cities       ENABLE ROW LEVEL SECURITY;
ALTER TABLE predictions  ENABLE ROW LEVEL SECURITY;
ALTER TABLE flood_events ENABLE ROW LEVEL SECURITY;

-- Remove any policy from earlier versions of this file (public write / public read).
DROP POLICY IF EXISTS cities_insert        ON cities;
DROP POLICY IF EXISTS predictions_insert   ON predictions;
DROP POLICY IF EXISTS flood_events_insert  ON flood_events;
DROP POLICY IF EXISTS flood_events_update  ON flood_events;
DROP POLICY IF EXISTS predictions_read     ON predictions;
DROP POLICY IF EXISTS flood_events_read    ON flood_events;

-- Public read of city summaries only. No policies on predictions/flood_events:
-- with RLS enabled and no policy, only service_role (bypasses RLS) can touch them.
DROP POLICY IF EXISTS cities_read ON cities;
CREATE POLICY cities_read ON cities FOR SELECT TO anon, authenticated USING (true);

-- Table privileges too, not only RLS.
REVOKE ALL ON cities, predictions, flood_events FROM anon, authenticated;
GRANT SELECT ON cities TO anon, authenticated;

-- No seed rows: cities are registered by scripts/ingest_city.py (service role).

COMMIT;
