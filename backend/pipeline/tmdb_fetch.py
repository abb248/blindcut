"""Async TMDB catalog fetcher with anti-popularity-bias buckets + TR watch providers."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx

from pipeline.color_analysis import analyze_image_bytes

TMDB_BASE = "https://api.themoviedb.org/3"
TMDB_POSTER_SMALL = "https://image.tmdb.org/t/p/w92"


def _auth_headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}", "accept": "application/json"}


async def _get_json(
    client: httpx.AsyncClient,
    url: str,
    params: dict[str, Any] | None = None,
    retries: int = 3,
) -> dict[str, Any]:
    for attempt in range(retries):
        resp = await client.get(url, params=params)
        if resp.status_code == 429:
            await asyncio.sleep(1.5 * (attempt + 1))
            continue
        resp.raise_for_status()
        return resp.json()
    raise RuntimeError(f"TMDB rate limit exceeded for {url}")


async def discover_diverse_ids(
    client: httpx.AsyncClient,
    media_type: str,
    target_count: int,
) -> list[int]:
    """Pull diverse IDs across mainstream quality, hidden gems, and top-rated cults."""
    if target_count <= 0:
        return []

    # Three deliberate discovery buckets to prevent popularity poisoning:
    # 1) Well-known acclaimed (45%)
    # 2) Hidden gems: lower vote count, high rating (35%)
    # 3) Recent & diverse atmospheric releases (20%)
    buckets: list[tuple[dict[str, Any], float]] = [
        (
            {
                "sort_by": "popularity.desc",
                "vote_count.gte": 400,
                "vote_average.gte": 6.4,
            },
            0.45,
        ),
        (
            {
                "sort_by": "vote_average.desc",
                "vote_count.gte": 65,
                "vote_count.lte": 450,
                "vote_average.gte": 7.1,
                "without_genres": "10402,99",
            },
            0.35,
        ),
        (
            {
                "sort_by": "vote_count.desc",
                "vote_count.gte": 150,
                "vote_average.gte": 7.0,
            },
            0.20,
        ),
    ]

    seen: set[int] = set()
    ordered_ids: list[int] = []

    for base_params, share in buckets:
        quota = max(10, int(target_count * share))
        collected = 0
        page = 1
        while collected < quota and len(ordered_ids) < target_count and page <= 25:
            params = {**base_params, "language": "en-US", "include_adult": "false", "page": page}
            data = await _get_json(client, f"{TMDB_BASE}/discover/{media_type}", params=params)
            results = data.get("results") or []
            if not results:
                break
            for item in results:
                tid = item.get("id")
                if tid and tid not in seen and item.get("overview"):
                    seen.add(tid)
                    ordered_ids.append(tid)
                    collected += 1
                    if collected >= quota or len(ordered_ids) >= target_count:
                        break
            page += 1

    return ordered_ids[:target_count]


async def _fetch_one_title(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    media_type: str,
    tmdb_id: int,
) -> dict[str, Any] | None:
    async with sem:
        try:
            detail = await _get_json(
                client,
                f"{TMDB_BASE}/{media_type}/{tmdb_id}",
                params={"language": "en-US", "append_to_response": "keywords,watch/providers"},
            )
        except (httpx.HTTPError, RuntimeError):
            return None

        title = detail.get("title") if media_type == "movie" else detail.get("name")
        original_title = (
            detail.get("original_title") if media_type == "movie" else detail.get("original_name")
        )
        overview = (detail.get("overview") or "").strip()
        if not title or not overview:
            return None

        date_str = (
            detail.get("release_date") if media_type == "movie" else detail.get("first_air_date")
        ) or ""
        release_year = int(date_str[:4]) if len(date_str) >= 4 and date_str[:4].isdigit() else None

        if media_type == "movie":
            runtime = detail.get("runtime")
        else:
            ep_runs = detail.get("episode_run_time") or []
            runtime = ep_runs[0] if ep_runs else None

        genres = [g["name"] for g in (detail.get("genres") or []) if g.get("name")]

        kw_block = detail.get("keywords") or {}
        kw_list = kw_block.get("keywords") if media_type == "movie" else kw_block.get("results")
        keywords = [k["name"] for k in (kw_list or []) if k.get("name")]

        tr_providers_block = (
            (detail.get("watch/providers") or {}).get("results", {}).get("TR", {})
        )
        flatrate = tr_providers_block.get("flatrate") or []
        watch_providers_tr = [
            {
                "id": p.get("provider_id"),
                "name": p.get("provider_name"),
                "logo_path": p.get("logo_path"),
            }
            for p in flatrate
            if p.get("provider_name")
        ]

        poster_path = detail.get("poster_path")
        poster_palette: dict[str, Any] = {}
        if poster_path:
            try:
                img_resp = await client.get(f"{TMDB_POSTER_SMALL}{poster_path}")
                if img_resp.status_code == 200 and img_resp.content:
                    poster_palette = analyze_image_bytes(img_resp.content)
            except (httpx.HTTPError, OSError, ValueError):
                poster_palette = {}

        return {
            "tmdb_id": tmdb_id,
            "media_type": media_type,
            "title": title,
            "original_title": original_title,
            "release_year": release_year,
            "runtime_minutes": int(runtime) if runtime else None,
            "overview": overview,
            "genres": genres,
            "keywords": keywords,
            "poster_path": poster_path,
            "poster_palette": poster_palette,
            "watch_providers_tr": watch_providers_tr,
            "popularity": float(detail.get("popularity") or 0.0),
            "vote_average": float(detail.get("vote_average") or 0.0),
            "vote_count": int(detail.get("vote_count") or 0),
        }


async def fetch_catalog(
    token: str,
    movies_count: int = 240,
    tv_count: int = 80,
    concurrency: int = 12,
) -> list[dict[str, Any]]:
    """Fetch and photometrically enrich movies + TV shows concurrently."""
    sem = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient(headers=_auth_headers(token), timeout=20.0) as client:
        movie_ids, tv_ids = await asyncio.gather(
            discover_diverse_ids(client, "movie", movies_count),
            discover_diverse_ids(client, "tv", tv_count),
        )
        tasks = [
            _fetch_one_title(client, sem, "movie", tid) for tid in movie_ids
        ] + [
            _fetch_one_title(client, sem, "tv", tid) for tid in tv_ids
        ]
        raw_results = await asyncio.gather(*tasks)

    return [r for r in raw_results if r is not None]
