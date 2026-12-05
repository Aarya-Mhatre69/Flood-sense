-- 003: drop the predictions table. Nothing ever wrote to it (log_prediction was never called and
-- has been removed); prediction history lives in the API's in-memory ring buffer (app/api/history.py).
-- Safe to run more than once. Run after 001/002 (002 still references the table).
DROP TABLE IF EXISTS predictions;
