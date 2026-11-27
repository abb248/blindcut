"""Multilingual 384D embedding + zero-shot 8-axis vibe projection (no live LLM API cost)."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
from fastembed import TextEmbedding

EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# Bipolar semantic anchors matching the 8 categories in 001_init.sql
# Positive pole (+1.0) vs Negative pole (-1.0)
AXIS_ANCHORS: dict[str, tuple[str, str]] = {
    "patience_pacing": (
        "fast-paced kinetic relentless action adrenaline quick cuts explosive chase momentum",
        "slow-burn meditative contemplative quiet long takes poetic lingering stillness",
    ),
    "tension_risk": (
        "high-stakes suspense paranoid thriller psychological dread survival danger twist",
        "gentle cozy comforting lighthearted relaxing low-stakes peaceful slice of life",
    ),
    "atmosphere_light": (
        "bright sunny colorful vibrant cheerful daytime warm summer glow",
        "dark noir rainy night neon shadows dystopian brooding gothic bleak",
    ),
    "emotional_depth": (
        "deeply moving cathartic tragic grief melancholy poignant bittersweet tearjerker intimacy",
        "breezy playful witty sarcastic fun escapist comedic entertainment",
    ),
    "cognitive_mystery": (
        "mind-bending puzzle labyrinth philosophical enigma nonlinear mystery twist detective",
        "straightforward visceral simple direct linear easy-going popcorn story",
    ),
    "order_chaos": (
        "surreal absurd chaotic anarchic bizarre weird dreamlike wild dark comedy madness",
        "structured symmetrical classic disciplined procedural orderly elegant controlled",
    ),
    "escapism_realism": (
        "epic sci-fi fantasy alternate universe space magic mythical world-building adventure",
        "grounded gritty documentary-style realistic everyday human drama biography historical",
    ),
    "social_warmth": (
        "ensemble friendship romance found family charismatic banter hilarious buddy warmth",
        "solitary isolated lonely alienated lone wolf existential introspection",
    ),
}


@lru_cache(maxsize=1)
def get_embedder() -> TextEmbedding:
    return TextEmbedding(model_name=EMBEDDING_MODEL_NAME)


def embed_texts(texts: list[str]) -> np.ndarray:
    """Return L2-normalized float32 embeddings of shape (N, 384)."""
    if not texts:
        return np.zeros((0, 384), dtype=np.float32)
    embedder = get_embedder()
    vectors = np.vstack([np.asarray(v, dtype=np.float32) for v in embedder.embed(texts)])
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, 1e-8)


@lru_cache(maxsize=1)
def get_axis_anchor_vectors() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    keys = list(AXIS_ANCHORS.keys())
    pos_texts = [AXIS_ANCHORS[k][0] for k in keys]
    neg_texts = [AXIS_ANCHORS[k][1] for k in keys]
    pos_vecs = embed_texts(pos_texts)
    neg_vecs = embed_texts(neg_texts)
    return {k: (pos_vecs[i], neg_vecs[i]) for i, k in enumerate(keys)}


def build_title_document(record: dict[str, Any]) -> str:
    """Build a rich multimodal text description combining narrative, tags, pacing, and lighting."""
    title = record.get("title") or ""
    overview = (record.get("overview") or "").strip()
    genres = ", ".join(record.get("genres") or [])
    keywords = ", ".join((record.get("keywords") or [])[:15])
    palette = record.get("poster_palette") or {}
    lighting = palette.get("lighting_cue") or ""
    runtime = record.get("runtime_minutes")
    media_type = "TV series" if record.get("media_type") == "tv" else "Film"

    parts = [f"{media_type}: {title}."]
    if overview:
        parts.append(overview)
    if genres:
        parts.append(f"Genres: {genres}.")
    if keywords:
        parts.append(f"Themes: {keywords}.")
    if lighting:
        parts.append(f"Visual mood: {lighting}.")
    if runtime:
        parts.append(f"Runtime: {runtime} minutes.")
    return " ".join(parts)


def compute_vibe_axes(
    embedding: np.ndarray,
    poster_palette: dict[str, Any] | None = None,
    runtime_minutes: int | None = None,
    anchor_vectors: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
) -> dict[str, float]:
    """Project a 384D title embedding + photometric cues onto the 8 interpretable axes [-1, 1]."""
    anchors = anchor_vectors or get_axis_anchor_vectors()
    axes: dict[str, float] = {}

    for axis_id, (pos_vec, neg_vec) in anchors.items():
        # Typical cosine difference between opposite semantic poles sits around [-0.25, +0.25];
        # scaling by 4.0 and tanh smoothly maps scores to interpretable [-1, 1].
        raw_diff = float(np.dot(embedding, pos_vec) - np.dot(embedding, neg_vec))
        score = float(np.tanh(raw_diff * 4.5))
        axes[axis_id] = score

    # Blend objective photometric signal into atmosphere_light
    if poster_palette and "brightness" in poster_palette:
        brightness_norm = (float(poster_palette["brightness"]) - 0.45) * 2.0
        warmth = float(poster_palette.get("warmth", 0.0))
        visual_light = float(np.clip(0.7 * brightness_norm + 0.3 * warmth, -1.0, 1.0))
        axes["atmosphere_light"] = float(
            np.clip(0.65 * axes["atmosphere_light"] + 0.35 * visual_light, -1.0, 1.0)
        )

    # Blend subtle runtime cue into patience_pacing (very long films lean slightly slower/epic)
    if runtime_minutes and runtime_minutes > 0:
        if runtime_minutes >= 145:
            axes["patience_pacing"] = float(np.clip(axes["patience_pacing"] - 0.15, -1.0, 1.0))
        elif runtime_minutes <= 95:
            axes["patience_pacing"] = float(np.clip(axes["patience_pacing"] + 0.10, -1.0, 1.0))

    return {k: round(v, 4) for k, v in axes.items()}
