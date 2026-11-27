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
    provider_name: str | None = None,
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
    if provider_name and provider_name.strip():
        where_clauses.append(
            "EXISTS (SELECT 1 FROM jsonb_array_elements(watch_providers_tr) AS wp WHERE lower(wp->>'name') LIKE %s)"
        )
        params_extra.append(f"%{provider_name.strip().lower()}%")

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
        rows = list(cur.fetchall())

    # Graceful fallback: if strict TR platform/runtime filter yielded < 4 titles, relax provider filter
    if len(rows) < 4 and provider_name:
        return fetch_candidate_titles(
            mood_embedding,
            limit=limit,
            max_runtime=max_runtime,
            media_type=media_type,
            provider_name=None,
        )
    return rows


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


# ===================== PHASE 2: FRIEND ROOMS =====================


def create_room_record(
    *,
    code: str,
    host_anon_id: str,
    display_name: str,
    mode: str,
    prompt_ids: list[str],
) -> dict[str, Any]:
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO rooms (code, host_anon_id, mode, status, prompt_ids)
            VALUES (%s, %s, %s, 'lobby', %s::uuid[])
            RETURNING code, host_anon_id, mode, status
            """,
            (code, host_anon_id, mode, prompt_ids),
        )
        room = cur.fetchone()
        cur.execute(
            """
            INSERT INTO room_members (room_code, anon_user_id, display_name)
            VALUES (%s, %s, %s)
            ON CONFLICT (room_code, anon_user_id) DO UPDATE SET display_name = EXCLUDED.display_name
            """,
            (code, host_anon_id, display_name),
        )
        conn.commit()
    return dict(room)


def join_room_record(*, code: str, anon_user_id: str, display_name: str) -> None:
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO room_members (room_code, anon_user_id, display_name)
            VALUES (%s, %s, %s)
            ON CONFLICT (room_code, anon_user_id) DO UPDATE SET display_name = EXCLUDED.display_name
            """,
            (code, anon_user_id, display_name),
        )
        conn.commit()


def fetch_room_state(code: str) -> dict[str, Any] | None:
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT code, host_anon_id, mode, status, prompt_ids::text[] AS prompt_ids,
                   candidates, winning_title_id, created_at
            FROM rooms
            WHERE code = %s
            """,
            (code,),
        )
        room = cur.fetchone()
        if not room:
            return None

        cur.execute(
            """
            SELECT id::text AS id, anon_user_id, display_name, session_id::text AS session_id,
                   mood_embedding::text AS mood_embedding, category_scores, votes, joined_at
            FROM room_members
            WHERE room_code = %s
            ORDER BY joined_at ASC
            """,
            (code,),
        )
        members = list(cur.fetchall())

        prompts: list[dict[str, Any]] = []
        prompt_ids = room.get("prompt_ids") or []
        if prompt_ids:
            cur.execute(
                """
                SELECT id::text AS id, slug, category_id, prompt_type, payload, weight
                FROM prompts
                WHERE id = ANY(%s::uuid[])
                """,
                (prompt_ids,),
            )
            by_id = {r["id"]: r for r in cur.fetchall()}
            prompts = [by_id[pid] for pid in prompt_ids if pid in by_id]

    return {"room": dict(room), "members": members, "prompts": prompts}


def update_room_status(code: str, status: str) -> None:
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute("UPDATE rooms SET status = %s WHERE code = %s", (status, code))
        conn.commit()


def save_member_mood(
    *,
    code: str,
    anon_user_id: str,
    session_id: str,
    mood_embedding: Any,
    category_scores: dict[str, Any],
) -> None:
    emb_lit = _vec_literal(mood_embedding)
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            UPDATE room_members
            SET session_id = %s::uuid,
                mood_embedding = %s::vector,
                category_scores = %s
            WHERE room_code = %s AND anon_user_id = %s
            """,
            (session_id, emb_lit, Jsonb(category_scores), code, anon_user_id),
        )
        conn.commit()


def save_room_consensus(code: str, consensus_payload: dict[str, Any]) -> None:
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            UPDATE rooms
            SET status = 'voting', candidates = %s
            WHERE code = %s
            """,
            (Jsonb(consensus_payload), code),
        )
        conn.commit()


def save_member_votes(code: str, anon_user_id: str, votes: dict[str, str]) -> None:
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            UPDATE room_members
            SET votes = %s
            WHERE room_code = %s AND anon_user_id = %s
            """,
            (Jsonb(votes), code, anon_user_id),
        )
        conn.commit()


def finalize_room_winner(code: str, winning_title_id: int) -> None:
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            UPDATE rooms
            SET status = 'finished', winning_title_id = %s
            WHERE code = %s
            """,
            (winning_title_id, code),
        )
        conn.commit()


# ===================== PHASE 3: CALIBRATION & COLLECTIVE PULSE =====================


def fetch_feedback_with_signals(limit: int = 500) -> list[dict[str, Any]]:
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT f.verdict, s.raw_signals
            FROM feedback f
            JOIN sessions s ON s.id = f.session_id
            ORDER BY f.created_at DESC
            LIMIT %s
            """,
            (limit,),
        )
        return list(cur.fetchall())


def update_prompt_weights(weight_map: dict[str, float]) -> int:
    if not weight_map:
        return 0
    rows = [{"slug": slug, "weight": float(w)} for slug, w in weight_map.items()]
    with get_connection() as conn, conn.cursor() as cur:
        cur.executemany(
            "UPDATE prompts SET weight = %(weight)s WHERE slug = %(slug)s",
            rows,
        )
        conn.commit()
    return len(rows)


def fetch_collective_pulse(days: int = 7) -> dict[str, Any]:
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT category_scores, raw_signals
            FROM sessions
            WHERE created_at >= now() - (%s || ' days')::interval
              AND category_scores <> '{}'::jsonb
            ORDER BY created_at DESC
            LIMIT 300
            """,
            (days,),
        )
        rows = list(cur.fetchall())

    if not rows:
        return {
            "session_count": 0,
            "dominant_axis": "atmosphere_light",
            "dominant_pole": "negative",
            "dominant_share_percent": 0,
            "avg_latency_ms": 0,
        }

    axis_totals: dict[str, list[float]] = {}
    latencies: list[int] = []
    for r in rows:
        scores = r.get("category_scores") or {}
        for axis_id, payload in scores.items():
            mean_val = payload.get("mean") if isinstance(payload, dict) else payload
            if isinstance(mean_val, int | float):
                axis_totals.setdefault(axis_id, []).append(float(mean_val))
        for sig in r.get("raw_signals") or []:
            if isinstance(sig, dict) and isinstance(sig.get("latency_ms"), int | float):
                latencies.append(int(sig["latency_ms"]))

    if not axis_totals:
        return {
            "session_count": len(rows),
            "dominant_axis": "atmosphere_light",
            "dominant_pole": "negative",
            "dominant_share_percent": 50,
            "avg_latency_ms": round(sum(latencies) / len(latencies)) if latencies else 0,
        }

    dom_axis = max(axis_totals, key=lambda a: abs(sum(axis_totals[a]) / len(axis_totals[a])))
    vals = axis_totals[dom_axis]
    avg_v = sum(vals) / len(vals)
    pole = "positive" if avg_v >= 0 else "negative"
    aligned = sum(1 for v in vals if (v >= 0 if pole == "positive" else v < 0))
    share_pct = round((aligned / len(vals)) * 100)

    return {
        "session_count": len(rows),
        "dominant_axis": dom_axis,
        "dominant_pole": pole,
        "dominant_share_percent": share_pct,
        "avg_latency_ms": round(sum(latencies) / len(latencies)) if latencies else 0,
    }
