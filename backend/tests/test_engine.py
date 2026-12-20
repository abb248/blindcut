import numpy as np

from app.engine.bayesian import (
    AXIS_ORDER,
    compute_observation_precision,
    infer_latent_mood,
)
from app.engine.recommender import ips_popularity_weight, mahalanobis_similarity, recommend_windows
from app.engine.xai import (
    _is_axis_consistent_with_genres,
    build_archetype,
    explain_recommendation,
)


def _fake_anchors() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(123)
    anchors = {}
    for axis in AXIS_ORDER:
        p = rng.standard_normal(384).astype(np.float32)
        n = rng.standard_normal(384).astype(np.float32)
        anchors[axis] = (p / np.linalg.norm(p), n / np.linalg.norm(n))
    return anchors


def _fake_embed(texts: list[str]) -> np.ndarray:
    rng = np.random.default_rng(77)
    out = []
    for _ in texts:
        v = rng.standard_normal(384).astype(np.float32)
        out.append(v / np.linalg.norm(v))
    return np.vstack(out)


def test_drift_diffusion_precision_rewards_fast_decisive_answers():
    fast_clean = compute_observation_precision("visual_quad", latency_ms=1100, change_count=0)
    slow_hesitant = compute_observation_precision("visual_quad", latency_ms=7500, change_count=3)
    assert fast_clean > slow_hesitant * 2.0


def test_bayesian_conflict_inflates_variance_and_entropy():
    anchors = _fake_anchors()
    consistent = infer_latent_mood(
        [
            {
                "slug": "s1",
                "prompt_type": "visual_quad",
                "latency_ms": 1200,
                "change_count": 0,
                "axis_delta": {"atmosphere_light": -0.85},
            },
            {
                "slug": "s2",
                "prompt_type": "reflex_pair",
                "latency_ms": 1000,
                "change_count": 0,
                "axis_delta": {"atmosphere_light": -0.80},
            },
        ],
        local_hour=2,
        anchor_vectors=anchors,
        embed_fn=_fake_embed,
    )
    conflicted = infer_latent_mood(
        [
            {
                "slug": "s1",
                "prompt_type": "visual_quad",
                "latency_ms": 1200,
                "change_count": 0,
                "axis_delta": {"atmosphere_light": -0.90},
            },
            {
                "slug": "s2",
                "prompt_type": "reflex_pair",
                "latency_ms": 1000,
                "change_count": 0,
                "axis_delta": {"atmosphere_light": 0.90},
            },
        ],
        local_hour=2,
        anchor_vectors=anchors,
        embed_fn=_fake_embed,
    )

    c_axis = consistent.axes["atmosphere_light"]
    x_axis = conflicted.axes["atmosphere_light"]
    assert not c_axis.conflict_detected
    assert x_axis.conflict_detected
    assert x_axis.variance > c_axis.variance
    assert x_axis.entropy > c_axis.entropy


def test_mahalanobis_penalizes_mismatch_on_high_precision_axis_more():
    user_mean = np.zeros(8)
    # Axis 0 is very certain (low variance), axis 1 is uncertain (high variance)
    user_var = np.array([0.08, 0.80, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5])

    miss_certain = np.array([0.8, 0.0, 0, 0, 0, 0, 0, 0])
    miss_uncertain = np.array([0.0, 0.8, 0, 0, 0, 0, 0, 0])

    d_certain, sim_certain = mahalanobis_similarity(miss_certain, user_mean, user_var)
    d_uncertain, sim_uncertain = mahalanobis_similarity(miss_uncertain, user_mean, user_var)

    assert d_certain > d_uncertain
    assert sim_certain < sim_uncertain


def test_ips_and_three_window_selection_with_shapley_xai():
    anchors = _fake_anchors()
    mood = infer_latent_mood(
        [
            {
                "slug": "vq_midnight",
                "prompt_type": "visual_quad",
                "latency_ms": 1050,
                "change_count": 0,
                "axis_delta": {"atmosphere_light": -0.9, "tension_risk": 0.8},
                "raw_choice": {"label": "Wet Basalt"},
            },
            {
                "slug": "mg_patience_99",
                "prompt_type": "minigame",
                "latency_ms": 2100,
                "change_count": 1,
                "axis_delta": {"patience_pacing": 0.9, "tension_risk": 0.5},
                "raw_choice": {"game": "patience_99", "outcome": "broke_early"},
            },
            {
                "slug": "fb_train",
                "prompt_type": "fill_blank",
                "latency_ms": 4000,
                "change_count": 0,
                "axis_delta": {},
                "free_text": "rainy neon street",
            },
        ],
        local_hour=2,
        anchor_vectors=anchors,
        embed_fn=_fake_embed,
    )

    assert ips_popularity_weight(15.0) > ips_popularity_weight(500.0)

    emb = mood.mood_embedding.tolist()
    candidates = [
        {
            "id": 1,
            "tmdb_id": 101,
            "media_type": "movie",
            "title": "Mainstream Dark Thriller",
            "release_year": 2020,
            "runtime_minutes": 115,
            "overview": "Tense dark thriller",
            "genres": ["Thriller", "Crime"],
            "popularity": 420.0,
            "vote_average": 8.3,
            "vote_count": 8000,
            "vibe_axes": {"atmosphere_light": -0.88, "tension_risk": 0.85, "patience_pacing": 0.88},
            "embedding": emb,
        },
        {
            "id": 2,
            "tmdb_id": 102,
            "media_type": "movie",
            "title": "Overlooked Indie Gem",
            "release_year": 2018,
            "runtime_minutes": 98,
            "overview": "Hidden nocturnal chase",
            "genres": ["Thriller", "Mystery"],
            "popularity": 12.0,
            "vote_average": 8.1,
            "vote_count": 950,
            "vibe_axes": {"atmosphere_light": -0.80, "tension_risk": 0.78, "patience_pacing": 0.75},
            "embedding": emb,
        },
        {
            "id": 3,
            "tmdb_id": 103,
            "media_type": "movie",
            "title": "Cross-Genre Sci-Fi Animation",
            "release_year": 2022,
            "runtime_minutes": 104,
            "overview": "Kinetic neon animation",
            "genres": ["Animation", "Science Fiction"],
            "popularity": 95.0,
            "vote_average": 7.9,
            "vote_count": 1200,
            "vibe_axes": {"atmosphere_light": -0.82, "tension_risk": 0.75, "patience_pacing": 0.85},
            "embedding": emb,
        },
        {
            "id": 4,
            "tmdb_id": 104,
            "media_type": "movie",
            "title": "Warm Sunny Escape",
            "release_year": 2019,
            "runtime_minutes": 95,
            "overview": "Bright lighthearted road trip",
            "genres": ["Comedy", "Adventure"],
            "popularity": 80.0,
            "vote_average": 7.4,
            "vote_count": 900,
            "vibe_axes": {"atmosphere_light": 0.85, "tension_risk": -0.75, "emotional_depth": -0.5},
            "embedding": (-mood.mood_embedding).tolist(),
        },
    ]

    recs = recommend_windows(candidates, mood)
    by_window = {r["window_type"]: r for r in recs}

    assert set(by_window.keys()) == {"core_match", "blindspot", "hidden_gem", "counter_mood"}
    assert by_window["core_match"]["title"]["id"] == 1
    assert by_window["blindspot"]["title"]["id"] == 3  # different genre from Thriller/Crime!
    assert by_window["hidden_gem"]["title"]["id"] == 2  # low popularity promoted by IPS!
    assert by_window["counter_mood"]["title"]["id"] == 4  # opposite bright calm escape!

    xai = explain_recommendation(by_window["core_match"], mood)
    assert len(xai["top_attributions"]) >= 1
    assert xai["top_attributions"][0]["phi"] > 0
    assert "Wet Basalt" in xai["narrative"] or "patience" in xai["narrative"] or "slow-burn" in xai["narrative"]

    archetype = build_archetype(mood, local_hour=2)
    assert archetype["name"]
    assert 0.0 < archetype["mean_confidence"] <= 1.0


def test_xai_genre_consistency_guard():
    assert not _is_axis_consistent_with_genres("atmosphere_light", 0.5, ["Crime", "Thriller"])
    assert not _is_axis_consistent_with_genres("atmosphere_light", 0.5, ["Horror"])
    assert not _is_axis_consistent_with_genres("tension_risk", 0.6, ["Comedy"])
    assert not _is_axis_consistent_with_genres("escapism_realism", -0.6, ["Science Fiction", "Action"])
    assert _is_axis_consistent_with_genres("atmosphere_light", -0.5, ["Crime", "Thriller"])
    assert _is_axis_consistent_with_genres("tension_risk", 0.6, ["Thriller", "Action"])
    assert _is_axis_consistent_with_genres("tension_risk", 0.6, ["Comedy", "Thriller"])
    assert _is_axis_consistent_with_genres("escapism_realism", -0.6, ["Drama", "Documentary"])
