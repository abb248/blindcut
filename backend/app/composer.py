"""Module 4.4: D-Optimal, UX-Constrained Session Composer for Blindcut (Algorithm v2).

Selects prompts greedily by D-optimal expected information gain Delta H(k) = 0.5 ln det(I + Sigma_u Lambda_k),
while enforcing:
  - Unseen-first anti-repeat preference
  - Max 1 color-palette card per run (fixes playtest P1-2)
  - Dramatic modality pacing (tactile opener, interleaved arcade minigames, lingering fill_blank closer)
"""

from __future__ import annotations

import math
import random
from typing import Any

import numpy as np

from pipeline.embedder import AXIS_ORDER

AXIS_INDEX: dict[str, int] = {a: i for i, a in enumerate(AXIS_ORDER)}

# Mode composition targets: (visual_quad, minigame, reflex_pair, fill_blank)
MODE_RECIPES: dict[str, dict[str, int]] = {
    "quick": {"visual_quad": 2, "minigame": 1, "reflex_pair": 2, "fill_blank": 1},
    "standard": {"visual_quad": 3, "minigame": 2, "reflex_pair": 4, "fill_blank": 1},
    "deep": {"visual_quad": 4, "minigame": 3, "reflex_pair": 6, "fill_blank": 2},
}


def _is_color_palette_prompt(prompt: dict[str, Any]) -> bool:
    slug = str(prompt.get("slug") or "").lower()
    payload = prompt.get("payload") or {}
    text = f"{slug} {payload.get('question_tr', '')} {payload.get('title_tr', '')}".lower()
    return any(tok in text for tok in ("palet", "palette", "renk", "color"))


def _expected_prompt_fisher(prompt: dict[str, Any]) -> np.ndarray:
    """Approximate expected 8x8 Fisher information matrix Lambda_exp,k for D-optimal gain."""
    d = len(AXIS_ORDER)
    mat = np.zeros((d, d), dtype=np.float64)
    w = float(prompt.get("weight") or 1.0)
    cat = str(prompt.get("category_id") or "")
    if cat in AXIS_INDEX:
        idx = AXIS_INDEX[cat]
        mat[idx, idx] += 0.40 * w

    payload = prompt.get("payload") or {}
    options = payload.get("options") or []
    if isinstance(options, list) and options:
        for opt in options:
            if not isinstance(opt, dict):
                continue
            delta = opt.get("axis_delta") or {}
            a = np.zeros(d, dtype=np.float64)
            for ax, val in delta.items():
                if ax in AXIS_INDEX:
                    a[AXIS_INDEX[ax]] = float(val)
            if float(np.linalg.norm(a)) > 1e-6:
                mat += (0.15 * w / len(options)) * np.outer(a, a)

    return mat


def _d_optimal_gain(sigma_u: np.ndarray, lam_k: np.ndarray) -> float:
    """Exact D-optimal expected information gain Delta H(k) = 0.5 ln det(I_8 + Sigma_u Lambda_k)."""
    d = sigma_u.shape[0]
    m = np.eye(d, dtype=np.float64) + (sigma_u @ lam_k)
    sign, logdet = np.linalg.slogdet(m)
    return float(0.5 * logdet) if sign > 0 and math.isfinite(logdet) else 0.0


def compose_prompt_deck(
    all_prompts: list[dict[str, Any]],
    mode: str = "standard",
    seen_slugs: list[str] | None = None,
    seed: int | None = None,
) -> list[dict[str, Any]]:
    """Build a fresh, D-optimal, non-repeating deck enforcing max 1 color-palette card per run."""
    recipe = MODE_RECIPES.get(mode, MODE_RECIPES["standard"])
    seen_set = set(seen_slugs or [])
    rng = random.Random(seed)

    selected: list[dict[str, Any]] = []
    used_slugs: set[str] = set()
    color_palette_used = 0

    d = len(AXIS_ORDER)
    precision_acc = np.eye(d, dtype=np.float64)

    for ptype in ("minigame", "fill_blank", "visual_quad", "reflex_pair"):
        needed = recipe[ptype]
        candidates = [
            p for p in all_prompts if p["prompt_type"] == ptype and p["slug"] not in used_slugs
        ]
        if not candidates:
            continue

        unseen = [p for p in candidates if p["slug"] not in seen_set]
        seen_fallback = [p for p in candidates if p["slug"] in seen_set]
        rng.shuffle(unseen)
        rng.shuffle(seen_fallback)
        ordered_pool = unseen + seen_fallback

        for _ in range(min(needed, len(ordered_pool))):
            sigma_u = np.linalg.inv(precision_acc)

            # Enforce max 1 color-palette card unless no non-palette options remain
            non_pal = [
                i for i, p in enumerate(ordered_pool)
                if not (color_palette_used >= 1 and _is_color_palette_prompt(p))
            ]
            eligible_indices = non_pal if non_pal else list(range(len(ordered_pool)))

            # Maximize D-optimal info gain (unseen strictly preferred over seen)
            best_idx = max(
                eligible_indices,
                key=lambda i: (
                    0 if ordered_pool[i]["slug"] in seen_set else 1,
                    _d_optimal_gain(sigma_u, _expected_prompt_fisher(ordered_pool[i])),
                ),
            )
            chosen = ordered_pool.pop(best_idx)
            selected.append(chosen)
            used_slugs.add(chosen["slug"])
            if _is_color_palette_prompt(chosen):
                color_palette_used += 1
            precision_acc += _expected_prompt_fisher(chosen)

    return _arrange_dramatic_pacing(selected)


def _arrange_dramatic_pacing(prompts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Weave prompt types for rhythm: open tactile, interleave minigames, close with fill_blank."""
    visuals = [p for p in prompts if p["prompt_type"] == "visual_quad"]
    reflexes = [p for p in prompts if p["prompt_type"] == "reflex_pair"]
    minigames = [p for p in prompts if p["prompt_type"] == "minigame"]
    blanks = [p for p in prompts if p["prompt_type"] == "fill_blank"]

    core: list[dict[str, Any]] = []
    while visuals or reflexes:
        if visuals:
            core.append(visuals.pop(0))
        if reflexes:
            core.append(reflexes.pop(0))
        if reflexes and len(reflexes) > len(visuals):
            core.append(reflexes.pop(0))

    if minigames:
        step = max(2, (len(core) + 1) // (len(minigames) + 1))
        for idx, mg in enumerate(minigames):
            pos = min(len(core), (idx + 1) * step + idx)
            core.insert(pos, mg)

    core.extend(blanks)
    return core
