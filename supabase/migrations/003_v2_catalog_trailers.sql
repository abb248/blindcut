-- Blindcut Algorithm v2 — Clean Narrative Catalog Metadata & Trailer Support
-- Idempotent migration extending `titles` for language-aware LCB quality,
-- 376D orthogonal CSLS anti-hubness, narrative eligibility, and in-app YouTube trailers.

ALTER TABLE titles
    ADD COLUMN IF NOT EXISTS original_language TEXT,
    ADD COLUMN IF NOT EXISTS trailer_youtube_key TEXT,
    ADD COLUMN IF NOT EXISTS r15_perp REAL NOT NULL DEFAULT 0.0,
    ADD COLUMN IF NOT EXISTS r_lcb REAL NOT NULL DEFAULT 6.9,
    ADD COLUMN IF NOT EXISTS is_narrative_eligible BOOLEAN NOT NULL DEFAULT true;

CREATE INDEX IF NOT EXISTS idx_titles_narrative_eligible
    ON titles (is_narrative_eligible, media_type, r_lcb DESC);
