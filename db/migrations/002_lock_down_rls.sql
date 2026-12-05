-- FloodSense - migration 002: lock down public access (idempotent upgrade path).
--
-- 001_init.sql now creates the final secure state directly. This migration exists
-- for projects that applied an EARLIER 001 (world-writable policies, public
-- predictions read) and is safe to run any number of times, before or after 001.
--
-- Final model:
--   * anon / authenticated : SELECT on `cities` only.
--   * predictions, flood_events : service_role only (bypasses RLS).
BEGIN;

DROP POLICY IF EXISTS cities_insert        ON cities;
DROP POLICY IF EXISTS predictions_insert   ON predictions;
DROP POLICY IF EXISTS flood_events_insert  ON flood_events;
DROP POLICY IF EXISTS flood_events_update  ON flood_events;
DROP POLICY IF EXISTS predictions_read     ON predictions;
DROP POLICY IF EXISTS flood_events_read    ON flood_events;

DROP POLICY IF EXISTS cities_read ON cities;
CREATE POLICY cities_read ON cities FOR SELECT TO anon, authenticated USING (true);

REVOKE ALL ON cities, predictions, flood_events FROM anon, authenticated;
GRANT SELECT ON cities TO anon, authenticated;

ALTER TABLE cities DROP CONSTRAINT IF EXISTS cities_data_source_check;
ALTER TABLE cities ADD CONSTRAINT cities_data_source_check
    CHECK (data_source IS NULL OR data_source IN ('swmm', 'osm', 'synthetic'));

-- NOT VALID: enforced for new rows without scanning legacy rows.
ALTER TABLE predictions DROP CONSTRAINT IF EXISTS predictions_payload_small;
ALTER TABLE predictions ADD CONSTRAINT predictions_payload_small
    CHECK (payload IS NULL OR pg_column_size(payload) <= 16384) NOT VALID;

ALTER TABLE predictions DROP CONSTRAINT IF EXISTS predictions_ranges;
ALTER TABLE predictions ADD CONSTRAINT predictions_ranges
    CHECK (
        (max_flood_risk IS NULL OR max_flood_risk BETWEEN 0 AND 1)
        AND (rainfall_mm_hr IS NULL OR rainfall_mm_hr >= 0)
        AND (flooded_nodes IS NULL OR flooded_nodes >= 0)
    ) NOT VALID;

-- Supabase linter: pin search_path on the trigger function.
ALTER FUNCTION update_updated_at() SET search_path = '';

COMMIT;
