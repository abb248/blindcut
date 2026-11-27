from typing import Any

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from app.config import get_settings


def get_connection() -> psycopg.Connection[dict[str, Any]]:
    settings = get_settings()
    if not settings.database_url:
        raise RuntimeError("DATABASE_URL is not configured")
    return psycopg.connect(settings.database_url, row_factory=dict_row, connect_timeout=8)


def fetch_db_health() -> dict[str, Any]:
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute("SELECT current_database() AS db_name")
        db_name = cur.fetchone()["db_name"]

        cur.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
        vec_row = cur.fetchone()

        cur.execute("SELECT COUNT(*)::int AS cnt FROM categories")
        categories_count = cur.fetchone()["cnt"]

        cur.execute("SELECT COUNT(*)::int AS cnt FROM titles")
        titles_count = cur.fetchone()["cnt"]

        cur.execute("SELECT COUNT(*)::int AS cnt FROM prompts WHERE is_active = true")
        prompts_count = cur.fetchone()["cnt"]

    return {
        "connected": True,
        "database": db_name,
        "pgvector": vec_row["extversion"] if vec_row else None,
        "categories_count": categories_count,
        "titles_count": titles_count,
        "prompts_count": prompts_count,
    }


def fetch_categories() -> list[dict[str, Any]]:
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, label_tr, label_en, description, axis_index, weight
            FROM categories
            ORDER BY axis_index ASC
            """
        )
        return list(cur.fetchall())


def fetch_sample_titles(limit: int = 8) -> list[dict[str, Any]]:
    safe_limit = max(1, min(limit, 50))
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, tmdb_id, media_type, title, release_year, runtime_minutes,
                   genres, poster_path, poster_palette, watch_providers_tr,
                   popularity, vote_average, vote_count, vibe_axes
            FROM titles
            WHERE embedding IS NOT NULL
            ORDER BY popularity DESC
            LIMIT %s
            """,
            (safe_limit,),
        )
        return list(cur.fetchall())


def fetch_active_prompts() -> list[dict[str, Any]]:
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT id::text AS id, slug, category_id, prompt_type, payload, weight
            FROM prompts
            WHERE is_active = true
            ORDER BY created_at ASC
            """
        )
        return list(cur.fetchall())


def _vec_literal(vec: Any) -> str:
    return "[" + ",".join(f"{float(x):.6f}" for x in vec) + "]"


def fetch_candidate_titles(
    mood_embedding: Any,
    limit: int = 220,
    max_runtime: int | None = None,
    media_type: str | None = None,
) -> list[dict[str, Any]]:
    """Retrieve diverse pgvector candidates: nearest semantic + overlooked gems + counter poles."""
    q_vec = _vec_literal(mood_embedding)
    where_clauses = [
        "embedding IS NOT NULL",
        "NOT ('Music' = ANY(genres) AND 'Documentary' = ANY(genres))",
    ]
    params_extra: list[Any] = []

    if max_runtime and max_runtime > 0:
        where_clauses.append("(runtime_minutes IS NULL OR runtime_minutes <= %s)")
        params_extra.append(int(max_runtime))
    if media_type in ("movie", "tv"):
        where_clauses.append("media_type = %s")
        params_extra.append(media_type)

    where_sql = " AND ".join(where_clauses)
    near_limit = max(60, int(limit * 0.65))
    gem_limit = max(30, int(limit * 0.20))
    far_limit = max(20, int(limit * 0.15))

    sql = f"""
        (
            SELECT id, tmdb_id, media_type, title, release_year, runtime_minutes, overview,
                   genres, poster_path, poster_palette, watch_providers_tr,
                   popularity, vote_average, vote_count, vibe_axes, embedding::text AS embedding
            FROM titles
            WHERE {where_sql}
            ORDER BY embedding <=> %s::vector
            LIMIT %s
        )
        UNION
        (
            SELECT id, tmdb_id, media_type, title, release_year, runtime_minutes, overview,
                   genres, poster_path, poster_palette, watch_providers_tr,
                   popularity, vote_average, vote_count, vibe_axes, embedding::text AS embedding
            FROM titles
            WHERE {where_sql} AND vote_average >= 6.8
            ORDER BY popularity ASC, embedding <=> %s::vector
            LIMIT %s
        )
        UNION
        (
            SELECT id, tmdb_id, media_type, title, release_year, runtime_minutes, overview,
                   genres, poster_path, poster_palette, watch_providers_tr,
                   popularity, vote_average, vote_count, vibe_axes, embedding::text AS embedding
            FROM titles
            WHERE {where_sql}
            ORDER BY embedding <=> %s::vector DESC
            LIMIT %s
        )
    """
    params = (
        params_extra
        + [q_vec, near_limit]
        + params_extra
        + [q_vec, gem_limit]
        + params_extra
        + [q_vec, far_limit]
    )
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(sql, params)
        return list(cur.fetchall())


def insert_session_signals(
    *,
    anon_user_id: str,
    mode: str,
    local_hour: int,
    filters: dict[str, Any],
    raw_signals: list[dict[str, Any]],
    category_scores: dict[str, Any],
    mood_embedding: Any | None = None,
    recommendations: list[dict[str, Any]] | None = None,
) -> str:
    emb_lit = _vec_literal(mood_embedding) if mood_embedding is not None else None
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO sessions (
                anon_user_id, mode, local_hour, filters, raw_signals,
                category_scores, mood_embedding, recommendations
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s::vector, %s)
            RETURNING id::text AS id
            """,
            (
                anon_user_id,
                mode,
                local_hour,
                Jsonb(filters),
                Jsonb(raw_signals),
                Jsonb(category_scores),
                emb_lit,
                Jsonb(recommendations or []),
            ),
        )
        session_id = cur.fetchone()["id"]
        conn.commit()
    return session_id


def fetch_session_by_id(session_id: str) -> dict[str, Any] | None:
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT id::text AS id, anon_user_id, mode, local_hour, filters,
                   raw_signals, category_scores, recommendations
            FROM sessions
            WHERE id = %s::uuid
            """,
            (session_id,),
        )
        return cur.fetchone()


def insert_feedback(
    *,
    session_id: str,
    title_id: int,
    window_type: str,
    verdict: str,
) -> int:
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO feedback (session_id, title_id, window_type, verdict)
            VALUES (%s::uuid, %s, %s, %s)
            RETURNING id
            """,
            (session_id, title_id, window_type, verdict),
        )
        fb_id = int(cur.fetchone()["id"])
        conn.commit()
    return fb_id
