-- Blindcut — Production Row Level Security (RLS) Hardening
-- All writes & session inference are mediated exclusively by the validated FastAPI backend.
-- Public anon clients may only read non-sensitive catalog metadata (categories, titles).

ALTER TABLE categories   ENABLE ROW LEVEL SECURITY;
ALTER TABLE prompts      ENABLE ROW LEVEL SECURITY;
ALTER TABLE titles       ENABLE ROW LEVEL SECURITY;
ALTER TABLE sessions     ENABLE ROW LEVEL SECURITY;
ALTER TABLE feedback     ENABLE ROW LEVEL SECURITY;
ALTER TABLE rooms        ENABLE ROW LEVEL SECURITY;
ALTER TABLE room_members ENABLE ROW LEVEL SECURITY;

-- Public read-only access for catalog discovery tables
DROP POLICY IF EXISTS "public_read_categories" ON categories;
CREATE POLICY "public_read_categories"
    ON categories FOR SELECT
    TO anon, authenticated
    USING (true);

DROP POLICY IF EXISTS "public_read_titles" ON titles;
CREATE POLICY "public_read_titles"
    ON titles FOR SELECT
    TO anon, authenticated
    USING (true);

-- Explicit deny-by-default for anon on prompts (keeps scoring vectors server-side),
-- sessions, feedback, rooms, and room_members (no anon policies => blocked via PostgREST,
-- while FastAPI using postgres/service_role retains full validated access).
