"""Precision-Weighted Mahalanobis + 384D Spherical Cosine Fusion, IPS Debiasing & MMR 3-Window Selector."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from app.engine.bayesian import AXIS_ORDER, MoodInferenceResult


def _title_axis_vector(vibe_axes: dict[str, Any] | None) -> np.ndarray:
    axes = vibe_axes or {}
    return np.array([float(axes.get(a, 0.0)) for a in AXIS_ORDER], dtype=np.float64)


def _parse_embedding(raw: Any) -> np.ndarray:
    if isinstance(raw, np.ndarray):
        vec = raw.astype(np.float32)
    elif isinstance(raw, list | tuple):
        vec = np.asarray(raw, dtype=np.float32)
    elif isinstance(raw, str):
        cleaned = raw.strip().lstrip("[").rstrip("]")
        vec = np.fromstring(cleaned, sep=",", dtype=np.float32)
    else:
        return np.zeros(384, dtype=np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / max(norm, 1e-8) if vec.size == 384 else np.zeros(384, dtype=np.float32)


def mahalanobis_similarity(
    item_axes: np.ndarray,
    user_mean: np.ndarray,
    user_variance: np.ndarray,
    scale_kappa: float = 10.0,
) -> tuple[float, float]:
    """Precision-weighted Mahalanobis distance d_M and Gaussian RBF similarity in (0, 1]."""
    diff = item_axes - user_mean
    # High-confidence axes (small variance) sharply penalize mismatches; uncertain axes relax naturally
    inv_var = 1.0 / np.maximum(user_variance, 0.06)
    d_sq = float(np.sum((diff * diff) * inv_var))
    d_m = math.sqrt(max(0.0, d_sq))
    sim = math.exp(-d_sq / (2.0 * scale_kappa))
    return d_m, sim


def ips_popularity_weight(popularity: float, gamma: float = 0.55) -> float:
    """Inverse Propensity Scoring (IPS) factor to debias mainstream popularity."""
    return float((1.0 / math.log(math.e + max(0.0, float(popularity)))) ** gamma)


def _quality_prior(vote_average: float, vote_count: int) -> float:
    """Gentle Bayesian-smoothed quality multiplier in [0.88, 1.05] (no popularity poisoning)."""
    prior_mean, m = 6.7, 80.0
    smoothed = (vote_count * vote_average + m * prior_mean) / (vote_count + m)
    return float(np.clip(0.88 + (smoothed - 5.5) * 0.055, 0.88, 1.05))


def _genre_jaccard(g1: set[str], g2: set[str]) -> float:
    if not g1 or not g2:
        return 0.0
    return len(g1 & g2) / len(g1 | g2)


def _score_candidate(
    cand: dict[str, Any],
    mean_vec: np.ndarray,
    var_vec: np.ndarray,
    mood_emb: np.ndarray,
) -> dict[str, Any]:
    item_axes = _title_axis_vector(cand.get("vibe_axes"))
    d_m, psych_sim = mahalanobis_similarity(item_axes, mean_vec, var_vec)

    item_emb = _parse_embedding(cand.get("embedding"))
    cos_raw = float(np.dot(item_emb, mood_emb)) if float(np.linalg.norm(item_emb)) > 0 else 0.0
    sem_sim = 0.5 * (cos_raw + 1.0)

    q_mult = _quality_prior(
        float(cand.get("vote_average") or 6.5),
        int(cand.get("vote_count") or 0),
    )
    relevance = float(np.clip((0.62 * psych_sim + 0.38 * sem_sim) * q_mult, 0.0, 1.0))

    return {
        "candidate": cand,
        "item_axes": item_axes,
        "item_emb": item_emb,
        "genres_set": set(cand.get("genres") or []),
        "mahalanobis_distance": round(d_m, 4),
        "psych_sim": round(psych_sim, 4),
        "semantic_sim": round(sem_sim, 4),
        "relevance": round(relevance, 4),
        "ips_weight": round(ips_popularity_weight(float(cand.get("popularity") or 0.0)), 4),
    }


def _mmr_redundancy(item_emb: np.ndarray, chosen_embs: list[np.ndarray]) -> float:
    if not chosen_embs or float(np.linalg.norm(item_emb)) == 0:
        return 0.0
    return float(max(0.0, max(float(np.dot(item_emb, c)) for c in chosen_embs)))


def recommend_windows(
    candidates: list[dict[str, Any]],
    mood: MoodInferenceResult,
    exclude_title_ids: set[int] | None = None,
) -> list[dict[str, Any]]:
    """Select 4 distinct strategic picks: core_match, blindspot, hidden_gem, and counter_mood."""
    excluded = exclude_title_ids or set()
    pool = [c for c in candidates if int(c["id"]) not in excluded]
    if not pool:
        return []

    scored = [
        _score_candidate(c, mood.mean_vector, mood.variance_vector, mood.mood_embedding)
        for c in pool
    ]

    picked: list[tuple[str, dict[str, Any], float]] = []
    used_ids: set[int] = set()
    chosen_embs: list[np.ndarray] = []

    # 1. CORE MATCH (Tam İsabet): highest fused Mahalanobis-Cosine relevance
    core = max(scored, key=lambda x: x["relevance"])
    picked.append(("core_match", core, core["relevance"]))
    used_ids.add(int(core["candidate"]["id"]))
    chosen_embs.append(core["item_emb"])
    core_genres = core["genres_set"]

    # 2. BLINDSPOT / WILDCARD (Bilinçaltı Sürprizi):
    # Strong latent psychometric match + maximum genre-manifold surprise from core_match + MMR
    remaining = [x for x in scored if int(x["candidate"]["id"]) not in used_ids]
    if remaining:
        def _blindspot_obj(x: dict[str, Any]) -> float:
            genre_surprise = 1.0 - _genre_jaccard(x["genres_set"], core_genres)
            redundancy = _mmr_redundancy(x["item_emb"], chosen_embs)
            return 0.58 * x["psych_sim"] + 0.27 * genre_surprise + 0.15 * (1.0 - redundancy)

        blindspot = max(remaining, key=_blindspot_obj)
        picked.append(("blindspot", blindspot, _blindspot_obj(blindspot)))
        used_ids.add(int(blindspot["candidate"]["id"]))
        chosen_embs.append(blindspot["item_emb"])

    # 3. HIDDEN GEM (Gizli Cevher):
    # IPS popularity debiasing * relevance * MMR diversity
    remaining = [x for x in scored if int(x["candidate"]["id"]) not in used_ids]
    if remaining:
        pops = sorted(float(x["candidate"].get("popularity") or 0.0) for x in remaining)
        median_pop = pops[len(pops) // 2]
        gem_pool = [
            x
            for x in remaining
            if float(x["candidate"].get("popularity") or 0.0) <= median_pop
            and float(x["candidate"].get("vote_average") or 0.0) >= 6.6
        ] or remaining

        def _gem_obj(x: dict[str, Any]) -> float:
            redundancy = _mmr_redundancy(x["item_emb"], chosen_embs)
            return x["relevance"] * x["ips_weight"] * (1.0 - 0.32 * redundancy)

        gem = max(gem_pool, key=_gem_obj)
        picked.append(("hidden_gem", gem, _gem_obj(gem)))
        used_ids.add(int(gem["candidate"]["id"]))
        chosen_embs.append(gem["item_emb"])

    # 4. COUNTER-MOOD (Zıt Terapi — "Beni Bu Moddan Çıkar"):
    # Softly reflect emotional/tension/light axes while preserving comfortable pacing/mystery
    remaining = [x for x in scored if int(x["candidate"]["id"]) not in used_ids]
    if remaining:
        counter_mean = mood.mean_vector.copy()
        for flip_axis in ("atmosphere_light", "tension_risk", "emotional_depth"):
            idx = AXIS_ORDER.index(flip_axis)
            counter_mean[idx] = float(np.clip(-0.85 * counter_mean[idx], -1.0, 1.0))

        def _counter_obj(x: dict[str, Any]) -> float:
            _, c_sim = mahalanobis_similarity(x["item_axes"], counter_mean, mood.variance_vector)
            redundancy = _mmr_redundancy(x["item_emb"], chosen_embs)
            return 0.78 * c_sim + 0.22 * (1.0 - redundancy)

        counter = max(remaining, key=_counter_obj)
        picked.append(("counter_mood", counter, _counter_obj(counter)))

    # Serialize clean API items
    results: list[dict[str, Any]] = []
    for window_type, item, window_score in picked:
        c = item["candidate"]
        results.append(
            {
                "window_type": window_type,
                "match_percent": round(float(np.clip(item["relevance"] * 100.0, 12.0, 99.0))),
                "window_score": round(float(window_score), 4),
                "metrics": {
                    "mahalanobis_distance": item["mahalanobis_distance"],
                    "psych_similarity": item["psych_sim"],
                    "semantic_similarity": item["semantic_sim"],
                    "ips_weight": item["ips_weight"],
                },
                "title": {
                    "id": int(c["id"]),
                    "tmdb_id": int(c["tmdb_id"]),
                    "media_type": c["media_type"],
                    "title": c["title"],
                    "release_year": c.get("release_year"),
                    "runtime_minutes": c.get("runtime_minutes"),
                    "overview": c.get("overview"),
                    "genres": c.get("genres") or [],
                    "poster_path": c.get("poster_path"),
                    "poster_palette": c.get("poster_palette") or {},
                    "watch_providers_tr": c.get("watch_providers_tr") or [],
                    "popularity": float(c.get("popularity") or 0.0),
                    "vote_average": float(c.get("vote_average") or 0.0),
                    "vibe_axes": c.get("vibe_axes") or {},
                },
            }
        )
    return results
