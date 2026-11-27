from typing import Any

import psycopg
from psycopg.rows import dict_row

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

    return {
        "connected": True,
        "database": db_name,
        "pgvector": vec_row["extversion"] if vec_row else None,
        "categories_count": categories_count,
        "titles_count": titles_count,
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
