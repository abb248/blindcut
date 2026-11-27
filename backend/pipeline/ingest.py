"""CLI entrypoint: Fetch TMDB -> Analyze Poster -> Embed 384D + 8D Vibe -> Upsert Supabase."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from typing import Any

from psycopg.types.json import Jsonb

from app.config import get_settings
from app.db import get_connection
from pipeline.embedder import (
    build_title_document,
    compute_vibe_axes,
    embed_texts,
    get_axis_anchor_vectors,
)
from pipeline.tmdb_fetch import fetch_catalog


def _vector_literal(vec: Any) -> str:
    return "[" + ",".join(f"{float(x):.6f}" for x in vec) + "]"


def upsert_titles(records: list[dict[str, Any]]) -> int:
    """Batch upsert enriched titles into Supabase pgvector table."""
    if not records:
        return 0

    sql = """
        INSERT INTO titles (
            tmdb_id, media_type, title, original_title, release_year,
            runtime_minutes, overview, genres, keywords, poster_path,
            poster_palette, watch_providers_tr, popularity, vote_average,
            vote_count, vibe_axes, embedding, updated_at
        ) VALUES (
            %(tmdb_id)s, %(media_type)s, %(title)s, %(original_title)s, %(release_year)s,
            %(runtime_minutes)s, %(overview)s, %(genres)s, %(keywords)s, %(poster_path)s,
            %(poster_palette)s, %(watch_providers_tr)s, %(popularity)s, %(vote_average)s,
            %(vote_count)s, %(vibe_axes)s, %(embedding)s::vector, now()
        )
        ON CONFLICT (tmdb_id, media_type) DO UPDATE SET
            title = EXCLUDED.title,
            original_title = EXCLUDED.original_title,
            release_year = EXCLUDED.release_year,
            runtime_minutes = EXCLUDED.runtime_minutes,
            overview = EXCLUDED.overview,
            genres = EXCLUDED.genres,
            keywords = EXCLUDED.keywords,
            poster_path = EXCLUDED.poster_path,
            poster_palette = EXCLUDED.poster_palette,
            watch_providers_tr = EXCLUDED.watch_providers_tr,
            popularity = EXCLUDED.popularity,
            vote_average = EXCLUDED.vote_average,
            vote_count = EXCLUDED.vote_count,
            vibe_axes = EXCLUDED.vibe_axes,
            embedding = EXCLUDED.embedding,
            updated_at = now()
    """

    rows = []
    for rec in records:
        rows.append(
            {
                **rec,
                "poster_palette": Jsonb(rec["poster_palette"]),
                "watch_providers_tr": Jsonb(rec["watch_providers_tr"]),
                "vibe_axes": Jsonb(rec["vibe_axes"]),
                "embedding": _vector_literal(rec["embedding"]),
            }
        )

    with get_connection() as conn, conn.cursor() as cur:
        cur.executemany(sql, rows)
        conn.commit()
    return len(rows)


def run_ingestion(movies: int = 240, tv: int = 80) -> dict[str, Any]:
    settings = get_settings()
    if not settings.tmdb_read_access_token:
        raise RuntimeError("TMDB_READ_ACCESS_TOKEN is not configured in backend/.env")

    t0 = time.perf_counter()
    print(f"[1/3] Fetching TMDB catalog ({movies} movies + {tv} TV) & analyzing poster palettes...")
    records = asyncio.run(
        fetch_catalog(settings.tmdb_read_access_token, movies_count=movies, tv_count=tv)
    )
    print(f"      Fetched & analyzed {len(records)} enriched titles in {time.perf_counter() - t0:.1f}s")

    t1 = time.perf_counter()
    print("[2/3] Generating 384D multilingual embeddings & 8-axis vibe projections...")
    docs = [build_title_document(r) for r in records]
    embeddings = embed_texts(docs)
    anchors = get_axis_anchor_vectors()

    for idx, rec in enumerate(records):
        emb = embeddings[idx]
        rec["embedding"] = emb
        rec["vibe_axes"] = compute_vibe_axes(
            emb,
            poster_palette=rec.get("poster_palette"),
            runtime_minutes=rec.get("runtime_minutes"),
            anchor_vectors=anchors,
        )
    print(f"      Computed {len(records)} embeddings in {time.perf_counter() - t1:.1f}s")

    t2 = time.perf_counter()
    print("[3/3] Upserting enriched catalog into Supabase pgvector...")
    count = upsert_titles(records)
    print(f"      Upserted {count} titles in {time.perf_counter() - t2:.1f}s")

    summary = {
        "ingested": count,
        "movies": sum(1 for r in records if r["media_type"] == "movie"),
        "tv": sum(1 for r in records if r["media_type"] == "tv"),
        "with_palette": sum(1 for r in records if r.get("poster_palette")),
        "with_tr_providers": sum(1 for r in records if r.get("watch_providers_tr")),
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
    }
    print("DONE:", json.dumps(summary))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Blindcut TMDB + pgvector ingestion pipeline")
    parser.add_argument("--movies", type=int, default=240, help="Target number of movies to ingest")
    parser.add_argument("--tv", type=int, default=80, help="Target number of TV shows to ingest")
    args = parser.parse_args()
    run_ingestion(movies=args.movies, tv=args.tv)


if __name__ == "__main__":
    main()
