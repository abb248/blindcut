"""Reversible offline recalibration of existing Supabase narrative catalog titles.

Backs up existing `vibe_axes` to `backend/app/data/vibe_axes_backup.json`, then recomputes
genre-grounded Blom Rank-Gaussian axes + segmented recency-shrunk `r_lcb` + `v2_artifacts.npz`
without re-fetching TMDB.
"""

from __future__ import annotations

import json
from pathlib import Path

from psycopg.types.json import Jsonb

from app.db import get_connection, invalidate_catalog_cache
from pipeline.embedder import ARTIFACTS_DIR, fit_catalog_manifold_and_enrich

BACKUP_PATH = ARTIFACTS_DIR / "vibe_axes_backup.json"


def recalibrate_existing_catalog() -> dict:
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, tmdb_id, media_type, title, original_language, release_year,
                   runtime_minutes, overview, genres, keywords, poster_palette,
                   vote_average, vote_count, vibe_axes
            FROM titles
            WHERE is_narrative_eligible = true
            ORDER BY id ASC
            """
        )
        rows = [dict(r) for r in cur.fetchall()]

    # Save a local backup before updating vibe_axes in the database
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    backup = {str(r["id"]): r.get("vibe_axes") for r in rows}
    BACKUP_PATH.write_text(json.dumps(backup, indent=2), encoding="utf-8")

    meta = fit_catalog_manifold_and_enrich(rows)

    update_sql = """
        UPDATE titles
        SET embedding = %(embedding)s::vector,
            vibe_axes = %(vibe_axes)s,
            r_lcb = %(r_lcb)s,
            r15_perp = %(r15_perp)s
        WHERE id = %(id)s
    """
    payloads = [
        {
            "id": int(r["id"]),
            "embedding": "[" + ",".join(f"{float(x):.6f}" for x in r["embedding"]) + "]",
            "vibe_axes": Jsonb(r["vibe_axes"]),
            "r_lcb": float(r["r_lcb"]),
            "r15_perp": float(r["r15_perp"]),
        }
        for r in rows
    ]
    with get_connection() as conn, conn.cursor() as cur:
        cur.executemany(update_sql, payloads)
        conn.commit()

    invalidate_catalog_cache()
    return {"updated": len(rows), "backup": str(Path(BACKUP_PATH)), "meta": meta}


if __name__ == "__main__":
    res = recalibrate_existing_catalog()
    print(f"Recalibrated {res['updated']} titles. Meta: {res['meta']}")
