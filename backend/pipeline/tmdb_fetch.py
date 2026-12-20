"""Algorithm v2 Async TMDB Fetcher: Strict Narrative Cinema Filter + YouTube Trailers + Diverse Buckets."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx

from pipeline.color_analysis import analyze_image_bytes

TMDB_BASE = "https://api.themoviedb.org/3"
TMDB_POSTER_SMALL = "https://image.tmdb.org/t/p/w92"

NARRATIVE_CO_GENRES = {"Drama", "Biography", "Comedy", "Romance", "History", "Crime", "Thriller"}
BLOCKLIST_SUBSTRINGS = (
    "concert",
    "live performance",
    "live in ",
    "live at ",
    "world tour",
    "on stage",
    "stand-up",
    "stand up",
    "comedy special",
    "making of",
    "behind the scenes",
    "short film",
    "ova",
    "recap",
    "music video",
    "unplugged",
    "symphony",
)


def is_narrative_eligible(record: dict[str, Any]) -> bool:
    """Hard Narrative Cinema/TV eligibility gate (G4): zero concert/short/doc/low-vote traps."""
    media_type = str(record.get("media_type") or "movie")
    genres = set(record.get("genres") or [])
    keywords = [str(k).lower() for k in (record.get("keywords") or [])]
    title_blob = f"{record.get('title') or ''} {record.get('original_title') or ''}".lower()
    overview = (record.get("overview") or "").strip()

    if len(overview) < 25:
        return False

    # Hard exclude documentaries by default
    if "Documentary" in genres:
        return False

    # Exclude standalone Music/concert films unless clearly narrative (e.g., Whiplash, La La Land)
    if "Music" in genres and not (genres & NARRATIVE_CO_GENRES):
        return False

    # Blocklist check on title and keywords
    for bad in BLOCKLIST_SUBSTRINGS:
        if bad in title_blob or any(bad in kw for kw in keywords):
            return False

    vote_count = int(record.get("vote_count") or 0)
    if "TV Movie" in genres and vote_count < 800:
        return False

    # Runtime / episode floor
    runtime = record.get("runtime_minutes")
    if media_type == "movie":
        if not runtime or int(runtime) < 70:
            return False
    else:
        num_eps = int(record.get("number_of_episodes") or 0)
        if num_eps < 4 and (not runtime or int(runtime) < 22):
            return False

    # Language-aware statistical support floor (protects Turkish & world arthouse cinema)
    orig_lang = str(record.get("original_language") or "en").lower()
    min_votes = 350 if (media_type == "movie" and orig_lang == "en") else 150
    return vote_count >= min_votes


def _extract_youtube_trailer(videos_block: dict[str, Any] | None) -> str | None:
    results = (videos_block or {}).get("results") or []
    yt = [v for v in results if str(v.get("site") or "").lower() == "youtube" and v.get("key")]
    if not yt:
        return None
    # Prefer official Trailer > Trailer > Teaser
    yt.sort(
        key=lambda v: (
            0 if v.get("type") == "Trailer" else (1 if v.get("type") == "Teaser" else 2),
            0 if v.get("official") else 1,
        )
    )
    return str(yt[0]["key"])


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
    """Pull diverse narrative cinema/TV IDs spanning mainstream, acclaimed indies, and world cinema."""
    if target_count <= 0:
        return []

    # Always exclude Documentary (99) & standalone Music (10402) at discovery
    base_clean = {"without_genres": "99,10402", "include_adult": "false", "language": "en-US"}

    if media_type == "movie":
        buckets: list[tuple[dict[str, Any], float]] = [
            # 1) Broad acclaimed cinema (high vote count)
            ({**base_clean, "sort_by": "vote_count.desc", "vote_count.gte": 1000, "vote_average.gte": 6.6}, 0.35),
            # 2) Hidden gems / indie sweet spot (350-2500 votes, high quality)
            ({**base_clean, "sort_by": "vote_average.desc", "vote_count.gte": 350, "vote_count.lte": 2500, "vote_average.gte": 7.1, "with_runtime.gte": 75}, 0.25),
            # 3) Popular recent & modern atmospheric cinema
            ({**base_clean, "sort_by": "popularity.desc", "vote_count.gte": 400, "vote_average.gte": 6.4, "with_runtime.gte": 75}, 0.20),
            # 4) World & Turkish cinema (non-English arthouse & acclaimed)
            ({**base_clean, "sort_by": "vote_average.desc", "vote_count.gte": 180, "vote_average.gte": 7.2, "with_original_language": "tr|fr|ko|ja|es|de|it", "with_runtime.gte": 75}, 0.10),
            # 5) Bright Comedy / Romance / Adventure balance (ensures full pole symmetry!)
            ({**base_clean, "sort_by": "vote_count.desc", "with_genres": "35|10749|12", "vote_count.gte": 500, "vote_average.gte": 6.7, "with_runtime.gte": 75}, 0.10),
        ]
    else:
        buckets = [
            ({**base_clean, "sort_by": "vote_count.desc", "vote_count.gte": 300, "vote_average.gte": 7.0}, 0.45),
            ({**base_clean, "sort_by": "vote_average.desc", "vote_count.gte": 160, "vote_count.lte": 1200, "vote_average.gte": 7.4}, 0.30),
            ({**base_clean, "sort_by": "popularity.desc", "vote_count.gte": 200, "vote_average.gte": 6.8}, 0.25),
        ]

    seen: set[int] = set()
    ordered_ids: list[int] = []

    for params_tpl, share in buckets:
        quota = max(15, int(target_count * share))
        collected = 0
        page = 1
        while collected < quota and len(ordered_ids) < target_count and page <= 35:
            data = await _get_json(client, f"{TMDB_BASE}/discover/{media_type}", params={**params_tpl, "page": page})
            results = data.get("results") or []
            if not results:
                break
            for item in results:
                tid = item.get("id")
                if tid and tid not in seen and item.get("overview") and item.get("poster_path"):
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
                params={"language": "en-US", "append_to_response": "keywords,watch/providers,videos"},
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
            num_episodes = 1
        else:
            ep_runs = detail.get("episode_run_time") or []
            runtime = ep_runs[0] if ep_runs else None
            num_episodes = int(detail.get("number_of_episodes") or 0)

        genres = [g["name"] for g in (detail.get("genres") or []) if g.get("name")]
        kw_block = detail.get("keywords") or {}
        kw_list = kw_block.get("keywords") if media_type == "movie" else kw_block.get("results")
        keywords = [k["name"] for k in (kw_list or []) if k.get("name")]

        candidate_rec: dict[str, Any] = {
            "tmdb_id": tmdb_id,
            "media_type": media_type,
            "title": title,
            "original_title": original_title,
            "original_language": str(detail.get("original_language") or "en").lower(),
            "release_year": release_year,
            "runtime_minutes": int(runtime) if runtime else None,
            "number_of_episodes": num_episodes,
            "overview": overview,
            "genres": genres,
            "keywords": keywords,
            "poster_path": detail.get("poster_path"),
            "trailer_youtube_key": _extract_youtube_trailer(detail.get("videos")),
            "popularity": float(detail.get("popularity") or 0.0),
            "vote_average": float(detail.get("vote_average") or 0.0),
            "vote_count": int(detail.get("vote_count") or 0),
        }

        if not is_narrative_eligible(candidate_rec):
            return None

        tr_providers_block = (detail.get("watch/providers") or {}).get("results", {}).get("TR", {})
        flatrate = tr_providers_block.get("flatrate") or []
        candidate_rec["watch_providers_tr"] = [
            {"id": p.get("provider_id"), "name": p.get("provider_name"), "logo_path": p.get("logo_path")}
            for p in flatrate
            if p.get("provider_name")
        ]

        poster_path = candidate_rec["poster_path"]
        poster_palette: dict[str, Any] = {}
        if poster_path:
            try:
                img_resp = await client.get(f"{TMDB_POSTER_SMALL}{poster_path}")
                if img_resp.status_code == 200 and img_resp.content:
                    poster_palette = analyze_image_bytes(img_resp.content)
            except (httpx.HTTPError, OSError, ValueError):
                poster_palette = {}
        candidate_rec["poster_palette"] = poster_palette
        candidate_rec["is_narrative_eligible"] = True
        return candidate_rec


async def fetch_catalog(
    token: str,
    movies_count: int = 900,
    tv_count: int = 250,
    concurrency: int = 16,
) -> list[dict[str, Any]]:
    """Fetch, strictly filter, and OKLab-enrich narrative movies + TV shows concurrently."""
    sem = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient(headers=_auth_headers(token), timeout=20.0) as client:
        # Oversample IDs by ~1.25x so after strict narrative filter we hit target cleanly
        movie_ids, tv_ids = await asyncio.gather(
            discover_diverse_ids(client, "movie", int(movies_count * 1.25)),
            discover_diverse_ids(client, "tv", int(tv_count * 1.25)),
        )
        tasks = [_fetch_one_title(client, sem, "movie", tid) for tid in movie_ids] + [
            _fetch_one_title(client, sem, "tv", tid) for tid in tv_ids
        ]
        raw_results = await asyncio.gather(*tasks)

    return [r for r in raw_results if r is not None]
