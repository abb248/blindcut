import numpy as np
from fastapi.testclient import TestClient

from app import main
from app.engine.calibration import (
    MAX_WEIGHT,
    MIN_WEIGHT,
    compute_calibrated_weights,
    sample_thompson_weight,
)

client = TestClient(main.app)


def test_beta_bernoulli_calibration_shifts_weights_correctly():
    rows = [
        {"verdict": "hit", "raw_signals": [{"slug": "good_prompt"}, {"slug": "mixed_prompt"}]},
        {"verdict": "hit", "raw_signals": [{"slug": "good_prompt"}]},
        {"verdict": "already_watched_liked", "raw_signals": [{"slug": "good_prompt"}]},
        {"verdict": "miss", "raw_signals": [{"slug": "bad_prompt"}, {"slug": "mixed_prompt"}]},
        {"verdict": "miss", "raw_signals": [{"slug": "bad_prompt"}]},
        {"verdict": "already_watched_disliked", "raw_signals": [{"slug": "bad_prompt"}]},
    ]
    cal = compute_calibrated_weights(rows)

    assert cal["good_prompt"]["weight"] > 1.0
    assert cal["bad_prompt"]["weight"] < 1.0
    assert abs(cal["mixed_prompt"]["weight"] - 1.0) < 0.02
    for item in cal.values():
        assert MIN_WEIGHT <= item["weight"] <= MAX_WEIGHT


def test_thompson_sampling_weight_stays_bounded():
    rng = np.random.default_rng(42)
    samples = [sample_thompson_weight(18.0, 4.0, rng=rng) for _ in range(50)]
    assert all(MIN_WEIGHT <= s <= MAX_WEIGHT for s in samples)
    assert float(np.mean(samples)) > 1.2


def test_collective_pulse_and_calibration_endpoints(monkeypatch):
    monkeypatch.setattr(
        main,
        "fetch_collective_pulse",
        lambda days=7: {
            "session_count": 24,
            "dominant_axis": "escapism_realism",
            "dominant_pole": "positive",
            "dominant_share_percent": 67,
            "avg_latency_ms": 1480,
        },
    )
    resp = client.get("/api/pulse/today")
    assert resp.status_code == 200
    body = resp.json()
    assert body["session_count"] == 24
    assert body["dominant_share_percent"] == 67
    assert "kaçış" in body["mood_phrase_tr"]

    monkeypatch.setattr(
        main,
        "fetch_feedback_with_signals",
        lambda limit=500: [{"verdict": "hit", "raw_signals": [{"slug": "vq_midnight_surface"}]}],
    )
    monkeypatch.setattr(main, "update_prompt_weights", lambda w: len(w))
    c_resp = client.post("/api/calibration/run")
    assert c_resp.status_code == 200
    assert c_resp.json()["prompts_updated"] == 1
