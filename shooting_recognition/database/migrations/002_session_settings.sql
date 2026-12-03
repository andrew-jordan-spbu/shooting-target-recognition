-- Settings a session was scored with: model, confidence threshold, scoring rule.
-- Idempotent, safe to run on every start.
ALTER TABLE sessions ADD COLUMN IF NOT EXISTS settings JSONB;
