from fastapi.testclient import TestClient

from app import main
from app.composer import MODE_RECIPES, compose_prompt_deck
from pipeline.seed_prompts import SEED_PROMPTS

client = TestClient(main.app)


def _fake_db_prompts():
    return [{**p, "id": f"uuid-{i}", "weight": 1.0} for i, p in enumerate(SEED_PROMPTS)]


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

    # Second run passing first run's slugs should avoid repeating standard deck items
    first = compose_prompt_deck(all_prompts, mode="standard", seed=1)
    second = compose_prompt_deck(
        all_prompts,
        mode="standard",
        seen_slugs=[p["slug"] for p in first],
        seed=2,
    )
    overlap = {p["slug"] for p in first} & {p["slug"] for p in second}
    assert len(overlap) == 0


def test_compose_and_submit_endpoints(monkeypatch):
    monkeypatch.setattr(main, "fetch_active_prompts", _fake_db_prompts)
    monkeypatch.setattr(main, "insert_session_signals", lambda **kwargs: "sess-1234")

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
                    "raw_choice": {"option_id": "basalt"},
                }
            ],
        },
    )
    assert sub_resp.status_code == 200
    body = sub_resp.json()
    assert body["session_id"] == "sess-1234"
    assert body["avg_latency_ms"] == 1420
    assert body["provisional_axes"]["atmosphere_light"] == -0.85
