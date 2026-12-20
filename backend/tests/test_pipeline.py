from io import BytesIO

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app import main
from pipeline.color_analysis import analyze_image_bytes
from pipeline.embedder import AXIS_ANCHORS, build_title_document, compute_vibe_axes

client = TestClient(main.app)


def _make_solid_png(rgb: tuple[int, int, int]) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (64, 96), color=rgb).save(buf, format="PNG")
    return buf.getvalue()


def test_color_analysis_distinguishes_dark_cold_vs_bright_warm():
    dark_blue = analyze_image_bytes(_make_solid_png((12, 24, 68)))
    bright_amber = analyze_image_bytes(_make_solid_png((245, 180, 60)))

    assert dark_blue["brightness"] < 0.25
    assert dark_blue["warmth"] < 0.0
    assert bright_amber["brightness"] > 0.65
    assert bright_amber["warmth"] > 0.3
    assert len(dark_blue["dominant_hex"]) >= 1
    assert dark_blue["dominant_hex"][0].startswith("#")


def test_build_title_document_includes_multimodal_cues():
    doc = build_title_document(
        {
            "media_type": "movie",
            "title": "Blade Runner 2049",
            "overview": "A young blade runner unearths a long-buried secret.",
            "genres": ["Science Fiction", "Drama"],
            "keywords": ["dystopia", "neon", "android"],
            "poster_palette": {"lighting_cue": "dark noir shadowy, cold blue cyan"},
            "runtime_minutes": 164,
        }
    )
    assert "Blade Runner 2049" in doc
    assert "dystopia" in doc
    assert "Science Fiction" in doc
    # v2 strips poster/runtime boilerplate from text document to prevent double-counting
    assert "Visual mood:" not in doc
    assert "Runtime:" not in doc


def test_compute_vibe_axes_bounds_and_photometric_blend():
    rng = np.random.default_rng(42)
    fake_emb = rng.standard_normal(384).astype(np.float32)
    fake_emb /= np.linalg.norm(fake_emb)

    fake_anchors = {}
    for axis_id in AXIS_ANCHORS:
        p = rng.standard_normal(384).astype(np.float32)
        n = rng.standard_normal(384).astype(np.float32)
        fake_anchors[axis_id] = (p / np.linalg.norm(p), n / np.linalg.norm(n))

    dark_axes = compute_vibe_axes(
        fake_emb,
        poster_palette={"brightness": 0.1, "warmth": -0.5},
        runtime_minutes=165,
        anchor_vectors=fake_anchors,
    )
    bright_axes = compute_vibe_axes(
        fake_emb,
        poster_palette={"brightness": 0.9, "warmth": 0.6},
        runtime_minutes=88,
        anchor_vectors=fake_anchors,
    )

    assert set(dark_axes.keys()) == set(AXIS_ANCHORS.keys())
    for val in dark_axes.values():
        assert -1.0 <= val <= 1.0
    assert bright_axes["atmosphere_light"] > dark_axes["atmosphere_light"]
    assert bright_axes["patience_pacing"] > dark_axes["patience_pacing"]


def test_sample_titles_endpoint(monkeypatch):
    monkeypatch.setattr(
        main,
        "fetch_sample_titles",
        lambda limit=8: [
            {
                "id": 1,
                "tmdb_id": 335984,
                "media_type": "movie",
                "title": "Blade Runner 2049",
                "release_year": 2017,
                "runtime_minutes": 164,
                "genres": ["Science Fiction", "Drama"],
                "poster_path": "/gajva2L0rPYkEWjzgFlBXCAVBE5.jpg",
                "poster_palette": {"dominant_hex": ["#1a2b3c"]},
                "watch_providers_tr": [],
                "popularity": 85.2,
                "vote_average": 7.6,
                "vote_count": 13500,
                "vibe_axes": {"atmosphere_light": -0.62},
            }
        ],
    )
    resp = client.get("/api/titles/sample?limit=5")
    assert resp.status_code == 200
    assert resp.json()["count"] == 1
    assert resp.json()["titles"][0]["title"] == "Blade Runner 2049"
