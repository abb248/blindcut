import numpy as np
from fastapi.testclient import TestClient

from app import main
from app.composer import MODE_RECIPES, compose_prompt_deck
from app.engine.bayesian import AXIS_ORDER, infer_latent_mood
from app.engine.recommender import build_catalog_matrix
from pipeline.seed_prompts import SEED_PROMPTS

client = TestClient(main.app)


def _fake_db_prompts():
    return [{**p, "id": f"uuid-{i}", "weight": 1.0} for i, p in enumerate(SEED_PROMPTS)]


def _fake_catalog(**kwargs):
    del kwargs
    emb = (np.ones(384, dtype=np.float32) / np.sqrt(384)).tolist()
    return build_catalog_matrix(
        [
            {
                "id": 10,
                "tmdb_id": 550,
                "media_type": "movie",
                "title": "Fight Club",
                "release_year": 1999,
                "runtime_minutes": 139,
                "overview": "Insomniac noir chaos",
                "genres": ["Drama", "Thriller"],
                "poster_path": "/pB8BM7pdSp6B6Ih7QZ4DrQ3PmJK.jpg",
                "poster_palette": {"dominant_hex": ["#111111", "#aa2233"]},
                "watch_providers_tr": [{"id": 8, "name": "Netflix", "logo_path": None}],
                "popularity": 120.0,
                "vote_average": 8.4,
                "vote_count": 26000,
                "vibe_axes": {"atmosphere_light": -0.8, "tension_risk": 0.7},
                "embedding": emb,
            },
            {
                "id": 11,
                "tmdb_id": 603,
                "media_type": "movie",
                "title": "Coherence",
                "release_year": 2013,
                "runtime_minutes": 89,
                "overview": "Low-budget mind-bending sci-fi mystery",
                "genres": ["Science Fiction", "Mystery"],
                "poster_path": "/abc.jpg",
                "poster_palette": {"dominant_hex": ["#0b132b", "#3a506b"]},
                "watch_providers_tr": [],
                "popularity": 18.0,
                "vote_average": 7.3,
                "vote_count": 2100,
                "vibe_axes": {"atmosphere_light": -0.75, "tension_risk": 0.65},
                "embedding": emb,
            },
        ]
    )


def test_seed_prompts_cover_all_8_categories_and_4_types():
    cats = {p["category_id"] for p in SEED_PROMPTS}
    types = {p["prompt_type"] for p in SEED_PROMPTS}
    slugs = [p["slug"] for p in SEED_PROMPTS]

    assert len(cats) == 8
    assert types == {"visual_quad", "minigame", "reflex_pair", "fill_blank"}
    assert len(slugs) == len(set(slugs))
    assert len(SEED_PROMPTS) >= 50


def test_compose_deck_respects_mode_counts_and_anti_repeat():
    all_prompts = _fake_db_prompts()
    for mode, recipe in MODE_RECIPES.items():
        deck = compose_prompt_deck(all_prompts, mode=mode, seed=7)
        assert len(deck) == sum(recipe.values())
        assert deck[-1]["prompt_type"] == "fill_blank"
        assert deck[0]["prompt_type"] != "minigame"

    first = compose_prompt_deck(all_prompts, mode="standard", seed=1)
    second = compose_prompt_deck(
        all_prompts,
        mode="standard",
        seen_slugs=[p["slug"] for p in first],
        seed=2,
    )
    overlap = {p["slug"] for p in first} & {p["slug"] for p in second}
    assert len(overlap) == 0


def test_compose_submit_and_feedback_endpoints(monkeypatch):
    rng = np.random.default_rng(7)
    fake_anchors = {
        a: (
            rng.standard_normal(384).astype(np.float32),
            rng.standard_normal(384).astype(np.float32),
        )
        for a in AXIS_ORDER
    }

    monkeypatch.setattr(main, "fetch_active_prompts", _fake_db_prompts)
    monkeypatch.setattr(main, "fetch_eligible_catalog_matrix", _fake_catalog)
    monkeypatch.setattr(main, "insert_session_signals", lambda **kwargs: "11111111-1111-1111-1111-111111111111")
    monkeypatch.setattr(main, "insert_feedback", lambda **kwargs: 99)
    monkeypatch.setattr(
        main,
        "infer_latent_mood",
        lambda sigs, local_hour=21: infer_latent_mood(
            sigs,
            local_hour=local_hour,
            anchor_vectors=fake_anchors,
            embed_fn=lambda texts: np.ones((len(texts), 384), dtype=np.float32),
        ),
    )

    comp_resp = client.post("/api/sessions/compose", json={"mode": "quick", "seen_slugs": []})
    assert comp_resp.status_code == 200
    assert comp_resp.json()["count"] == 6

    sub_resp = client.post(
        "/api/sessions/submit",
        json={
            "anon_user_id": "anon_test_user",
            "mode": "quick",
            "local_hour": 2,
            "filters": {},
            "signals": [
                {
                    "prompt_id": "uuid-0",
                    "slug": "vq_midnight_surface",
                    "category_id": "atmosphere_light",
                    "prompt_type": "visual_quad",
                    "latency_ms": 1420,
                    "change_count": 0,
                    "axis_delta": {"atmosphere_light": -0.85, "tension_risk": 0.45},
                    "raw_choice": {"option_id": "basalt", "label": "Islak Bazalt"},
                }
            ],
        },
    )
    assert sub_resp.status_code == 200
    body = sub_resp.json()
    assert body["session_id"] == "11111111-1111-1111-1111-111111111111"
    assert body["archetype"]["name"]
    assert "atmosphere_light" in body["posterior_axes"]
    assert len(body["recommendations"]) == 2
    assert body["recommendations"][0]["xai"]["narrative_tr"]

    fb_resp = client.post(
        "/api/feedback",
        json={
            "session_id": body["session_id"],
            "title_id": 10,
            "window_type": "core_match",
            "verdict": "hit",
        },
    )
    assert fb_resp.status_code == 200
    assert fb_resp.json() == {"id": 99, "saved": True}
