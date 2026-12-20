"""D-Optimal, UX-Constrained Session Composer for Blindcut.

Selects prompts greedily by D-optimal expected information gain Delta H(k) = 0.5 ln det(I + Sigma_u Lambda_k),
while enforcing:
  - Unseen-first anti-repeat preference
  - Max 1 color-palette card per run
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
# Expanded question counts across all 3 modes (10 / 16 / 22) for richer mood inference.
MODE_RECIPES: dict[str, dict[str, int]] = {
    "quick": {"visual_quad": 3, "minigame": 1, "reflex_pair": 5, "fill_blank": 1},
    "standard": {"visual_quad": 5, "minigame": 1, "reflex_pair": 8, "fill_blank": 2},
    "deep": {"visual_quad": 7, "minigame": 1, "reflex_pair": 11, "fill_blank": 3},
}

# Feature config: only studio-grade rhythmic games enter active sessions (other arcade engines parked for future phase).
ACTIVE_MINIGAME_GAMES: frozenset[str] = frozenset({"pulse_tempo_v2"})


def _is_color_palette_prompt(prompt: dict[str, Any]) -> bool:
    slug = str(prompt.get("slug") or "").lower()
    payload = prompt.get("payload") or {}
    if payload.get("is_palette") is True:
        return True
    text = (
        f"{slug} {payload.get('prompt', '')} "
        f"{payload.get('question', '')} {payload.get('title', '')} "
        f"{payload.get('question_tr', '')} {payload.get('title_tr', '')}"
    ).lower()
    return any(tok in text for tok in ("palette", "color_palette", "color palette", "hue"))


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

    def _add_delta(delta: Any, scale: float) -> None:
        if not isinstance(delta, dict):
            return
        a = np.zeros(d, dtype=np.float64)
        for ax, val in delta.items():
            if ax in AXIS_INDEX:
                a[AXIS_INDEX[ax]] = float(val)
        if float(np.linalg.norm(a)) > 1e-6:
            mat[:] += scale * np.outer(a, a)

    options = payload.get("options") or []
    if isinstance(options, list) and options:
        for opt in options:
            if isinstance(opt, dict):
                _add_delta(opt.get("axis_delta"), 0.15 * w / len(options))

    # Reflex pair options
    for side in ("left", "right"):
        opt = payload.get(side)
        if isinstance(opt, dict):
            _add_delta(opt.get("axis_delta"), 0.12 * w)

    # Arcade V2 multi-gate Fisher contribution (Kish-damped)
    gates = payload.get("gates") or []
    if isinstance(gates, list) and gates:
        per_gate = 0.22 * w / max(1, len(gates) * 0.6)
        for g in gates:
            if isinstance(g, dict):
                _add_delta(g.get("axis_loadings"), per_gate)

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
    category_counts: dict[str, int] = {}
    color_palette_used = 0

    d = len(AXIS_ORDER)
    precision_acc = np.eye(d, dtype=np.float64)

    for ptype in ("minigame", "fill_blank", "visual_quad", "reflex_pair"):
        needed = recipe[ptype]
        candidates = [
            p for p in all_prompts if p["prompt_type"] == ptype and p["slug"] not in used_slugs
        ]
        if ptype == "minigame" and ACTIVE_MINIGAME_GAMES:
            enabled = [
                p for p in candidates if str((p.get("payload") or {}).get("game") or "") in ACTIVE_MINIGAME_GAMES
            ]
            if enabled:
                candidates = enabled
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

            # Soft cap: prefer categories with < 2 prompts in deck (fallback cleanly if pool is tight)
            max_per_cat = 2 if mode != "deep" else 3
            balanced = [
                i for i in eligible_indices
                if category_counts.get(str(ordered_pool[i].get("category_id") or ""), 0) < max_per_cat
            ]
            if balanced:
                eligible_indices = balanced

            # Maximize D-optimal info gain (small jitter breaks ties so opener rotates naturally)
            best_idx = max(
                eligible_indices,
                key=lambda i: (
                    0 if ordered_pool[i]["slug"] in seen_set else 1,
                    round(_d_optimal_gain(sigma_u, _expected_prompt_fisher(ordered_pool[i])), 3)
                    + rng.uniform(0.0, 0.015),
                ),
            )
            chosen = ordered_pool.pop(best_idx)
            selected.append(chosen)
            used_slugs.add(chosen["slug"])
            cat_id = str(chosen.get("category_id") or "")
            category_counts[cat_id] = category_counts.get(cat_id, 0) + 1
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
