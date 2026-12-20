"""Algorithm v2 CLI Ingestion: TMDB Clean Narrative -> OKLab -> ABTT(k=2) -> Blom Rank-Gaussian -> Supabase."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from typing import Any

from psycopg.types.json import Jsonb

from app.config import get_settings
from app.db import get_connection
from pipeline.embedder import fit_catalog_manifold_and_enrich
from pipeline.tmdb_fetch import fetch_catalog


def _vector_literal(vec: Any) -> str:
    return "[" + ",".join(f"{float(x):.6f}" for x in vec) + "]"


def upsert_titles(records: list[dict[str, Any]], mark_stale_ineligible: bool = True) -> int:
    """Batch upsert clean narrative v2 titles and mark old unrefreshed/trap rows ineligible."""
    if not records:
        return 0

    sql = """
        INSERT INTO titles (
            tmdb_id, media_type, title, original_title, original_language,
            release_year, runtime_minutes, overview, genres, keywords,
            poster_path, poster_palette, trailer_youtube_key, watch_providers_tr,
            popularity, vote_average, vote_count, r_lcb, r15_perp,
            is_narrative_eligible, vibe_axes, embedding, updated_at
        ) VALUES (
            %(tmdb_id)s, %(media_type)s, %(title)s, %(original_title)s, %(original_language)s,
            %(release_year)s, %(runtime_minutes)s, %(overview)s, %(genres)s, %(keywords)s,
            %(poster_path)s, %(poster_palette)s, %(trailer_youtube_key)s, %(watch_providers_tr)s,
            %(popularity)s, %(vote_average)s, %(vote_count)s, %(r_lcb)s, %(r15_perp)s,
            true, %(vibe_axes)s, %(embedding)s::vector, now()
        )
        ON CONFLICT (tmdb_id, media_type) DO UPDATE SET
            title = EXCLUDED.title,
            original_title = EXCLUDED.original_title,
            original_language = EXCLUDED.original_language,
            release_year = EXCLUDED.release_year,
            runtime_minutes = EXCLUDED.runtime_minutes,
            overview = EXCLUDED.overview,
            genres = EXCLUDED.genres,
            keywords = EXCLUDED.keywords,
            poster_path = EXCLUDED.poster_path,
            poster_palette = EXCLUDED.poster_palette,
            trailer_youtube_key = EXCLUDED.trailer_youtube_key,
            watch_providers_tr = EXCLUDED.watch_providers_tr,
            popularity = EXCLUDED.popularity,
            vote_average = EXCLUDED.vote_average,
            vote_count = EXCLUDED.vote_count,
            r_lcb = EXCLUDED.r_lcb,
            r15_perp = EXCLUDED.r15_perp,
            is_narrative_eligible = true,
            vibe_axes = EXCLUDED.vibe_axes,
            embedding = EXCLUDED.embedding,
            updated_at = now()
    """

    rows = [
        {
            **rec,
            "poster_palette": Jsonb(rec["poster_palette"]),
            "watch_providers_tr": Jsonb(rec["watch_providers_tr"]),
            "vibe_axes": Jsonb(rec["vibe_axes"]),
            "embedding": _vector_literal(rec["embedding"]),
        }
        for rec in records
    ]

    with get_connection() as conn, conn.cursor() as cur:
        if mark_stale_ineligible:
            # Mark all pre-v2 rows ineligible first so legacy concert/doc/short traps never leak
            cur.execute("UPDATE titles SET is_narrative_eligible = false")
        cur.executemany(sql, rows)
        conn.commit()
    return len(rows)


def run_ingestion(movies: int = 900, tv: int = 250) -> dict[str, Any]:
    settings = get_settings()
    if not settings.tmdb_read_access_token:
        raise RuntimeError("TMDB_READ_ACCESS_TOKEN is not configured in backend/.env")

    t0 = time.perf_counter()
    print(f"[1/3] Fetching clean narrative TMDB catalog (target {movies} movies + {tv} TV) + trailers + OKLab...")
    records = asyncio.run(
        fetch_catalog(settings.tmdb_read_access_token, movies_count=movies, tv_count=tv)
    )
    print(f"      Eligible narrative titles fetched: {len(records)} in {time.perf_counter() - t0:.1f}s")

    t1 = time.perf_counter()
    print("[2/3] Fitting Algorithm v2 Manifold (ABTT k=2, Bilingual Poles, Blom Rank-Gaussian, CSLS, 12 Archetypes)...")
    meta = fit_catalog_manifold_and_enrich(records)
    print(
        f"      Calibrated {len(records)} titles in {time.perf_counter() - t1:.1f}s | "
        f"max_pole_cos={meta['max_pole_cosine']} | max_axis_corr={meta['max_axis_corr']}"
    )

    t2 = time.perf_counter()
    print("[3/3] Upserting calibrated v2 catalog into Supabase...")
    count = upsert_titles(records, mark_stale_ineligible=True)
    print(f"      Upserted {count} eligible titles in {time.perf_counter() - t2:.1f}s")

    summary = {
        "ingested": count,
        "movies": sum(1 for r in records if r["media_type"] == "movie"),
        "tv": sum(1 for r in records if r["media_type"] == "tv"),
        "with_trailers": sum(1 for r in records if r.get("trailer_youtube_key")),
        "with_tr_providers": sum(1 for r in records if r.get("watch_providers_tr")),
        "max_pole_cosine": meta["max_pole_cosine"],
        "max_axis_corr": meta["max_axis_corr"],
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
    }
    print("DONE:", json.dumps(summary))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Blindcut Algorithm v2 TMDB + Isotropic Manifold Ingestion")
    parser.add_argument("--movies", type=int, default=900, help="Target number of narrative movies")
    parser.add_argument("--tv", type=int, default=250, help="Target number of narrative TV shows")
    args = parser.parse_args()
    run_ingestion(movies=args.movies, tv=args.tv)


if __name__ == "__main__":
    main()
