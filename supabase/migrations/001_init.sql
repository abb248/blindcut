-- Blindcut — Initial Database Schema (PostgreSQL 17 + pgvector)
-- Covers Phase 1 (categories, prompts, titles, sessions, feedback)
-- and Phase 2 (rooms, room_members for Realtime group mode).

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- 1. Hierarchical Psychological / Cinematic Categories (scales cleanly to 30+ categories)
CREATE TABLE IF NOT EXISTS categories (
    id          TEXT PRIMARY KEY,
    label_tr    TEXT NOT NULL,
    label_en    TEXT NOT NULL,
    description TEXT NOT NULL,
    axis_index  SMALLINT NOT NULL UNIQUE CHECK (axis_index >= 0),
    weight      REAL NOT NULL DEFAULT 1.0 CHECK (weight > 0),
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- 2. Data-Driven Interactive Prompt & Minigame Pool
CREATE TABLE IF NOT EXISTS prompts (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    slug        TEXT NOT NULL UNIQUE,
    category_id TEXT NOT NULL REFERENCES categories(id) ON DELETE CASCADE,
    prompt_type TEXT NOT NULL CHECK (prompt_type IN ('visual_quad', 'minigame', 'reflex_pair', 'fill_blank')),
    payload     JSONB NOT NULL,
    weight      REAL NOT NULL DEFAULT 1.0 CHECK (weight > 0),
    is_active   BOOLEAN NOT NULL DEFAULT true,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_prompts_lookup
    ON prompts (category_id, prompt_type, is_active);

-- 3. Enriched Movie & TV Catalog (TMDB + Poster Palette + TR Watch Providers + 384D Embedding)
CREATE TABLE IF NOT EXISTS titles (
    id                 BIGSERIAL PRIMARY KEY,
    tmdb_id            INTEGER NOT NULL,
    media_type         TEXT NOT NULL CHECK (media_type IN ('movie', 'tv')),
    title              TEXT NOT NULL,
    original_title     TEXT,
    release_year       SMALLINT,
    runtime_minutes    SMALLINT,
    overview           TEXT,
    genres             TEXT[] NOT NULL DEFAULT '{}',
    keywords           TEXT[] NOT NULL DEFAULT '{}',
    poster_path        TEXT,
    poster_palette     JSONB NOT NULL DEFAULT '{}'::jsonb,
    watch_providers_tr JSONB NOT NULL DEFAULT '[]'::jsonb,
    popularity         REAL NOT NULL DEFAULT 0,
    vote_average       REAL NOT NULL DEFAULT 0,
    vote_count         INTEGER NOT NULL DEFAULT 0,
    vibe_axes          JSONB NOT NULL DEFAULT '{}'::jsonb,
    embedding          vector(384),
    updated_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (tmdb_id, media_type)
);

CREATE INDEX IF NOT EXISTS idx_titles_embedding_hnsw
    ON titles USING hnsw (embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS idx_titles_filter
    ON titles (media_type, runtime_minutes, popularity DESC);

-- 4. Solo & Group Play Sessions (Behavioral Telemetry + Hierarchical Scores + XAI)
CREATE TABLE IF NOT EXISTS sessions (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    anon_user_id    TEXT NOT NULL,
    mode            TEXT NOT NULL DEFAULT 'standard' CHECK (mode IN ('quick', 'standard', 'deep')),
    local_hour      SMALLINT CHECK (local_hour BETWEEN 0 AND 23),
    filters         JSONB NOT NULL DEFAULT '{}'::jsonb,
    raw_signals     JSONB NOT NULL DEFAULT '[]'::jsonb,
    category_scores JSONB NOT NULL DEFAULT '{}'::jsonb,
    mood_embedding  vector(384),
    recommendations JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_sessions_user_recent
    ON sessions (anon_user_id, created_at DESC);

-- 5. User Feedback Loop (Calibration & Live Refinement)
CREATE TABLE IF NOT EXISTS feedback (
    id          BIGSERIAL PRIMARY KEY,
    session_id  UUID NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    title_id    BIGINT NOT NULL REFERENCES titles(id) ON DELETE CASCADE,
    window_type TEXT NOT NULL CHECK (window_type IN ('core_match', 'blindspot', 'hidden_gem', 'counter_mood', 'group_pick')),
    verdict     TEXT NOT NULL CHECK (verdict IN ('hit', 'miss', 'already_watched_liked', 'already_watched_disliked')),
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_feedback_session ON feedback (session_id);
CREATE INDEX IF NOT EXISTS idx_feedback_title_verdict ON feedback (title_id, verdict);

-- 6. Phase 2 — Friend Group Rooms (Supabase Realtime Ready)
CREATE TABLE IF NOT EXISTS rooms (
    code             CHAR(4) PRIMARY KEY,
    host_anon_id     TEXT NOT NULL,
    mode             TEXT NOT NULL DEFAULT 'standard' CHECK (mode IN ('quick', 'standard', 'deep')),
    status           TEXT NOT NULL DEFAULT 'lobby' CHECK (status IN ('lobby', 'playing', 'voting', 'finished')),
    prompt_ids       UUID[] NOT NULL DEFAULT '{}',
    candidates       JSONB NOT NULL DEFAULT '[]'::jsonb,
    winning_title_id BIGINT REFERENCES titles(id) ON DELETE SET NULL,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    expires_at       TIMESTAMPTZ NOT NULL DEFAULT (now() + INTERVAL '6 hours')
);

CREATE TABLE IF NOT EXISTS room_members (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    room_code       CHAR(4) NOT NULL REFERENCES rooms(code) ON DELETE CASCADE,
    anon_user_id    TEXT NOT NULL,
    display_name    TEXT NOT NULL,
    session_id      UUID REFERENCES sessions(id) ON DELETE SET NULL,
    mood_embedding  vector(384),
    category_scores JSONB NOT NULL DEFAULT '{}'::jsonb,
    votes           JSONB NOT NULL DEFAULT '{}'::jsonb,
    joined_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (room_code, anon_user_id)
);

CREATE INDEX IF NOT EXISTS idx_room_members_code ON room_members (room_code);

-- Seed: 8 Core Psychological & Cinematic Categories (Idempotent)
INSERT INTO categories (id, label_tr, label_en, description, axis_index) VALUES
    ('patience_pacing',   'Sabır ve Kurgu Hızı',        'Patience & Pacing',       'Slow-burn tolerance vs instant kinetic pacing',         0),
    ('tension_risk',      'Gerilim ve Risk',            'Tension & Risk',          'Adrenaline, suspense, and high-stakes threshold',       1),
    ('atmosphere_light',  'Atmosfer ve Işık',           'Atmosphere & Light',      'Noir/cold shadows vs warm/bright visual texture',       2),
    ('emotional_depth',   'Duygusal Ağırlık',           'Emotional Depth',         'Cathartic melancholy and intimacy vs breezy lightness', 3),
    ('cognitive_mystery', 'Zihinsel Yük ve Gizem',      'Cognitive Load & Mystery','Puzzles, ambiguity, and layered plots vs direct flow',  4),
    ('order_chaos',       'Düzen ve Kaos',              'Order vs Chaos',          'Structured symmetry vs surreal, absurd unpredictability',5),
    ('escapism_realism',  'Kaçış ve Gerçekçilik',       'Escapism vs Realism',     'World-building fantasy/sci-fi vs grounded realism',     6),
    ('social_warmth',     'Sosyal Enerji ve Sıcaklık',  'Social Warmth',           'Ensemble energy and humor vs solitary introspection',   7)
ON CONFLICT (id) DO NOTHING;
