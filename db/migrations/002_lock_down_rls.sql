-- FloodSense - migration 002: remove public write access, tighten data_source.
--
-- ASSUMPTION: 001_init.sql may already have been applied to a live project, so
-- 001 is left untouched and this migration is idempotent and non-destructive.
-- Fresh databases run 001 then 002 and end in the same final state.
--
-- Model after this migration:
--   * anon / authenticated : SELECT only on the public tables.
--   * service_role         : full access (it bypasses RLS). The backend and the
--                            ingest script use SUPABASE_SERVICE_ROLE_KEY for writes.

-- 1. Drop the permissive write policies from 001 (they allowed ANY anon client to write).
DROP POLICY IF EXISTS cities_insert       ON cities;
DROP POLICY IF EXISTS predictions_insert  ON predictions;
DROP POLICY IF EXISTS flood_events_insert ON flood_events;
DROP POLICY IF EXISTS flood_events_update ON flood_events;

-- 2. Belt and braces: table privileges too, not only RLS policies.
REVOKE INSERT, UPDATE, DELETE, TRUNCATE ON cities       FROM anon, authenticated;
REVOKE INSERT, UPDATE, DELETE, TRUNCATE ON predictions  FROM anon, authenticated;
REVOKE INSERT, UPDATE, DELETE, TRUNCATE ON flood_events FROM anon, authenticated;
GRANT  SELECT ON cities, predictions, flood_events TO anon, authenticated;

-- 3. Constrain cities.data_source (001 allowed only 'swmm','osm'; synthetic networks are now supported).
ALTER TABLE cities DROP CONSTRAINT IF EXISTS cities_data_source_check;
ALTER TABLE cities ADD CONSTRAINT cities_data_source_check
    CHECK (data_source IN ('swmm', 'osm', 'synthetic'));

-- 4. Never store per-node payloads: predictions keep a summary row; any payload
--    must be small. NOT VALID = enforced for new rows without scanning old ones.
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
