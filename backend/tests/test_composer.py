import numpy as np
from fastapi.testclient import TestClient

from app import main
from app.composer import MODE_RECIPES, _is_color_palette_prompt, compose_prompt_deck
from app.engine.bayesian import AXIS_ORDER, infer_latent_mood
from app.engine.recommender import build_catalog_matrix
from pipeline.seed_prompts import RETIRED_SLUGS, SEED_PROMPTS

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
    assert comp_resp.json()["count"] == sum(MODE_RECIPES["quick"].values())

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
    assert body["recommendations"][0]["xai"]["narrative"]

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


def test_v2_prompt_pool_retirements_and_palette_regression():
    slugs = {p["slug"] for p in SEED_PROMPTS}
    for retired in RETIRED_SLUGS:
        assert retired not in slugs, f"Retired slug {retired} should not be active in SEED_PROMPTS"

    # Expanded pool (>= 70 prompts) with balanced axis coverage
    assert len(SEED_PROMPTS) >= 70
    by_slug = {p["slug"]: p for p in SEED_PROMPTS}
    assert "mg_pulse_tempo_v2" in by_slug
    assert by_slug["mg_pulse_tempo_v2"]["payload"]["schema_v"] == 2

    # Every reflex pair must carry a clear contextual question stem + Shifted-Wald [4800, 7500] ms
    for p in SEED_PROMPTS:
        if p["prompt_type"] == "reflex_pair":
            dur = p["payload"]["duration_ms"]
            assert 4800 <= dur <= 7500, f"{p['slug']} duration_ms={dur} outside [4800, 7500]"
            assert p["payload"]["prompt_chars"] > 0
            assert len(str(p["payload"].get("prompt") or "").strip()) >= 12, f"{p['slug']} missing prompt stem"
        elif p["prompt_type"] == "visual_quad":
            for opt in p["payload"]["options"]:
                assert len(str(opt.get("tagline") or "").strip()) >= 8, f"{p['slug']}:{opt['id']} missing tagline"

    # Composer selects only pulse_tempo_v2 as active minigame and respects expanded mode counts (10/16/22)
    pool = _fake_db_prompts()
    assert sum(MODE_RECIPES["quick"].values()) == 10
    assert sum(MODE_RECIPES["standard"].values()) == 16
    assert sum(MODE_RECIPES["deep"].values()) == 22
    deck = compose_prompt_deck(pool, mode="deep", seed=11)
    mgs = [p for p in deck if p["prompt_type"] == "minigame"]
    assert len(mgs) == 1 and mgs[0]["payload"]["game"] == "pulse_tempo_v2"

    # Regression: _is_color_palette_prompt detects payload.prompt & is_palette, ignores vq_sound_visual
    assert _is_color_palette_prompt(by_slug["vq_sound_visual"]) is False
    assert _is_color_palette_prompt(
        {"slug": "vq_custom", "payload": {"prompt": "Choose tonight's color palette"}}
    ) is True

    # Max 1 color-palette card per composed run even with multiple palette prompts injected
    pal_a = {**by_slug["vq_room_light"], "id": "uuid-pal-1", "slug": "vq_pal_1", "weight": 5.0, "payload": {**by_slug["vq_room_light"]["payload"], "is_palette": True}}
    pal_b = {**by_slug["vq_room_light"], "id": "uuid-pal-2", "slug": "vq_pal_2", "weight": 5.0, "payload": {**by_slug["vq_room_light"]["payload"], "is_palette": True}}
    deck_pal = compose_prompt_deck(pool + [pal_a, pal_b], mode="deep", seed=11)
    assert sum(1 for p in deck_pal if _is_color_palette_prompt(p)) <= 1


def test_v2_schema_v2_and_legacy_submit_contract(monkeypatch):
    monkeypatch.setattr(main, "fetch_eligible_catalog_matrix", _fake_catalog)
    monkeypatch.setattr(main, "insert_session_signals", lambda **kwargs: "22222222-2222-2222-2222-222222222222")

    long_prompt_text = (
        "The one thing I want to control in my dream tonight is riding an old midnight train "
        "through rainy streets toward a quiet coastal town to talk for hours with an old friend "
    ) * 3  # ~510 chars (< 600)

    payload = {
        "anon_user_id": "anon_v2_contract",
        "mode": "standard",
        "local_hour": 22,
        "filters": {},
        "signals": [
            {
                "prompt_id": "uuid-vq",
                "slug": "vq_object_pocket",
                "category_id": "tension_risk",
                "prompt_type": "visual_quad",
                "latency_ms": 1850,
                "change_count": 1,
                "axis_delta": {"tension_risk": 0.8, "order_chaos": 0.65},
                "raw_choice": {
                    "option_id": "loaded_die",
                    "label": "Weighted Die",
                    "chosen_index": 1,
                    "all_options": [
                        {"escapism_realism": 0.65, "tension_risk": 0.30},
                        {"tension_risk": 0.80, "order_chaos": 0.65},
                        {"emotional_depth": 0.80, "escapism_realism": -0.50},
                        {"cognitive_mystery": 0.80, "tension_risk": 0.55},
                    ],
                },
            },
            {
                "prompt_id": "uuid-rp",
                "slug": "rp_safe_edge",
                "category_id": "tension_risk",
                "prompt_type": "reflex_pair",
                "latency_ms": 1400,
                "change_count": 0,
                "axis_delta": {"tension_risk": 0.90, "atmosphere_light": -0.35},
                "raw_choice": {
                    "option_id": "edge",
                    "label": "Edge of Seat",
                    "prompt_chars": 24,
                    "timed_out": False,
                },
            },
            {
                "prompt_id": "uuid-flappy",
                "slug": "mg_flappy_choice",
                "category_id": "tension_risk",
                "prompt_type": "minigame",
                "latency_ms": 14000,
                "change_count": 0,
                "axis_delta": {},
                "raw_choice": {
                    "game": "flappy_choice",
                    "schema_v": 2,
                    "calibration": {"sigma_y0": 0.08, "sigma_u0": 0.2, "f_hover": 2.4, "completed": True},
                    "gates": [
                        {
                            "gate_id": "fc_tension",
                            "axis_loadings": {"tension_risk": 1.0},
                            "upper_polarity": 1,
                            "label_pos": "High Tension",
                            "label_neg": "Huzurlu Liman",
                            "entry_y": 0.0,
                            "entry_vy": 0.0,
                            "cross_y": 0.52,
                            "taps": 3,
                            "reversals": 0,
                            "traj_10hz": [[0.1, 0.5], [0.25, 0.6], [0.42, 0.4], [0.52, 0.2]],
                        }
                    ],
                },
            },
            {
                "prompt_id": "uuid-drift",
                "slug": "mg_drift_choice",
                "category_id": "patience_pacing",
                "prompt_type": "minigame",
                "latency_ms": 12000,
                "change_count": 0,
                "axis_delta": {},
                "raw_choice": {
                    "game": "drift_choice",
                    "schema_v": 2,
                    "calibration": {"md0": 0.04, "ldlj0": -5.8, "completed": True},
                    "gates": [
                        {
                            "gate_id": "dc_pacing",
                            "axis_loadings": {"patience_pacing": 1.0},
                            "right_polarity": 1,
                            "label_pos": "Tam Gaz Tempo",
                            "label_neg": "Slow-Burn Drift",
                            "chosen_lane": 1,
                            "t_init_ms": 740,
                            "md": 0.06,
                            "ldlj": -6.0,
                            "reversals": 0,
                        }
                    ],
                },
            },
            {
                "prompt_id": "uuid-pulse",
                "slug": "mg_pulse_tempo_v2",
                "category_id": "patience_pacing",
                "prompt_type": "minigame",
                "latency_ms": 8200,
                "change_count": 0,
                "axis_delta": {},
                "raw_choice": {
                    "game": "pulse_tempo_v2",
                    "schema_v": 2,
                    "input_mode": "tap",
                    "tap_ts_ms": [0, 500, 1000, 1500, 2000, 2500],
                    "texture_choice": {
                        "label": "Keskin & Gergin Synth",
                        "choice": 1,
                        "axis_loadings": {"tension_risk": 0.75, "atmosphere_light": -0.45},
                    },
                },
            },
            {
                "prompt_id": "uuid-legacy",
                "slug": "mg_patience_99",
                "category_id": "patience_pacing",
                "prompt_type": "minigame",
                "latency_ms": 4200,
                "change_count": 1,
                "axis_delta": {"patience_pacing": 0.25},
                "raw_choice": {"game": "patience_99", "outcome": "broke_early", "wait_ms": 4200},
            },
            {
                "prompt_id": "uuid-fb",
                "slug": "fb_dream_door",
                "category_id": "escapism_realism",
                "prompt_type": "fill_blank",
                "latency_ms": 8800,
                "change_count": 2,
                "axis_delta": {},
                "raw_choice": {"text_length": len(long_prompt_text)},
                "free_text": long_prompt_text,
            },
        ],
    }
    resp = client.post("/api/sessions/submit", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["signal_count"] == 7
    assert len(body["recommendations"]) == 2
    assert body["archetype"]["name"]
