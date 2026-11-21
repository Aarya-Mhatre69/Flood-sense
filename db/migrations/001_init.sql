-- FloodSense — initial schema migration
-- Run this in Supabase SQL editor: https://supabase.com/dashboard/project/_/sql

-- ── cities ────────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS cities (
    id                  uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    name                text UNIQUE NOT NULL,
    display_name        text,
    center_lat          float8,
    center_lon          float8,
    node_count          int,
    edge_count          int,
    data_source         text CHECK (data_source IN ('swmm', 'osm')),
    graph_storage_path  text,
    model_weights_path  text,
    created_at          timestamptz DEFAULT now(),
    updated_at          timestamptz DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_cities_name ON cities (name);

-- Auto-update updated_at
CREATE OR REPLACE FUNCTION update_updated_at()
RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN NEW.updated_at = now(); RETURN NEW; END;
$$;
CREATE TRIGGER cities_updated_at
    BEFORE UPDATE ON cities
    FOR EACH ROW EXECUTE FUNCTION update_updated_at();

-- ── predictions ───────────────────────────────────────────────────────────────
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

CREATE INDEX IF NOT EXISTS idx_predictions_city_time
    ON predictions (city_id, requested_at DESC);

-- ── flood_events ──────────────────────────────────────────────────────────────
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

-- ── Row Level Security ────────────────────────────────────────────────────────
ALTER TABLE cities      ENABLE ROW LEVEL SECURITY;
ALTER TABLE predictions ENABLE ROW LEVEL SECURITY;
ALTER TABLE flood_events ENABLE ROW LEVEL SECURITY;

-- Public read access (open API)
CREATE POLICY cities_read      ON cities      FOR SELECT USING (true);
CREATE POLICY predictions_read ON predictions FOR SELECT USING (true);
CREATE POLICY flood_events_read ON flood_events FOR SELECT USING (true);

-- Service role write access (API backend uses anon key for reads; use service_role for writes)
CREATE POLICY cities_insert      ON cities      FOR INSERT WITH CHECK (true);
CREATE POLICY predictions_insert ON predictions FOR INSERT WITH CHECK (true);
CREATE POLICY flood_events_insert ON flood_events FOR INSERT WITH CHECK (true);
CREATE POLICY flood_events_update ON flood_events FOR UPDATE USING (true);

-- Seed Mumbai (optional)
INSERT INTO cities (name, display_name, center_lat, center_lon, data_source)
VALUES ('mumbai', 'Mumbai, India', 19.076, 72.877, 'osm')
ON CONFLICT (name) DO NOTHING;
