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


def insert_session_signals(
    *,
    anon_user_id: str,
    mode: str,
    local_hour: int,
    filters: dict[str, Any],
    raw_signals: list[dict[str, Any]],
    category_scores: dict[str, Any],
) -> str:
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO sessions (
                anon_user_id, mode, local_hour, filters, raw_signals, category_scores
            )
            VALUES (%s, %s, %s, %s, %s, %s)
            RETURNING id::text AS id
            """,
            (
                anon_user_id,
                mode,
                local_hour,
                Jsonb(filters),
                Jsonb(raw_signals),
                Jsonb(category_scores),
            ),
        )
        session_id = cur.fetchone()["id"]
        conn.commit()
    return session_id
