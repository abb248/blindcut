"""Anti-repeat, category-balanced Session Composer for Blindcut."""

from __future__ import annotations

import random
from typing import Any

# Mode composition targets: (visual_quad, minigame, reflex_pair, fill_blank)
MODE_RECIPES: dict[str, dict[str, int]] = {
    "quick": {"visual_quad": 2, "minigame": 1, "reflex_pair": 2, "fill_blank": 1},
    "standard": {"visual_quad": 3, "minigame": 2, "reflex_pair": 4, "fill_blank": 1},
    "deep": {"visual_quad": 4, "minigame": 3, "reflex_pair": 6, "fill_blank": 2},
}


def compose_prompt_deck(
    all_prompts: list[dict[str, Any]],
    mode: str = "standard",
    seen_slugs: list[str] | None = None,
    seed: int | None = None,
) -> list[dict[str, Any]]:
    """Build a fresh, non-repeating, category-balanced deck in dramatic pacing order."""
    recipe = MODE_RECIPES.get(mode, MODE_RECIPES["standard"])
    seen_set = set(seen_slugs or [])
    rng = random.Random(seed)

    selected: list[dict[str, Any]] = []
    used_slugs: set[str] = set()
    category_counts: dict[str, int] = {}

    # Select type by type, preferring unseen prompts and least-covered categories
    for ptype in ("minigame", "fill_blank", "visual_quad", "reflex_pair"):
        needed = recipe[ptype]
        candidates = [
            p for p in all_prompts if p["prompt_type"] == ptype and p["slug"] not in used_slugs
        ]
        if not candidates:
            continue

        # Split unseen first, then fallback to seen if user exhausted the pool
        unseen = [p for p in candidates if p["slug"] not in seen_set]
        seen_fallback = [p for p in candidates if p["slug"] in seen_set]
        rng.shuffle(unseen)
        rng.shuffle(seen_fallback)
        ordered_pool = unseen + seen_fallback

        for _ in range(min(needed, len(ordered_pool))):
            # Pick candidate whose category is currently least represented
            best_idx = min(
                range(len(ordered_pool)),
                key=lambda i: (
                    1 if ordered_pool[i]["slug"] in seen_set else 0,
                    category_counts.get(ordered_pool[i]["category_id"], 0),
                ),
            )
            chosen = ordered_pool.pop(best_idx)
            selected.append(chosen)
            used_slugs.add(chosen["slug"])
            cat = chosen["category_id"]
            category_counts[cat] = category_counts.get(cat, 0) + 1

    return _arrange_dramatic_pacing(selected)


def _arrange_dramatic_pacing(prompts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Weave prompt types for rhythm: open tactile, interleave minigames, close with fill_blank."""
    visuals = [p for p in prompts if p["prompt_type"] == "visual_quad"]
    reflexes = [p for p in prompts if p["prompt_type"] == "reflex_pair"]
    minigames = [p for p in prompts if p["prompt_type"] == "minigame"]
    blanks = [p for p in prompts if p["prompt_type"] == "fill_blank"]

    core: list[dict[str, Any]] = []
    # Alternate visual and reflex for smooth tempo
    while visuals or reflexes:
        if visuals:
            core.append(visuals.pop(0))
        if reflexes:
            core.append(reflexes.pop(0))
        if reflexes and len(reflexes) > len(visuals):
            core.append(reflexes.pop(0))

    # Insert minigames evenly inside the deck (never as the very first card)
    if minigames:
        step = max(2, (len(core) + 1) // (len(minigames) + 1))
        for idx, mg in enumerate(minigames):
            pos = min(len(core), (idx + 1) * step + idx)
            core.insert(pos, mg)

    # End with open-ended surreal fill_blank(s) for lingering emotional resonance
    core.extend(blanks)
    return core
