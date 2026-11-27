"""Module 6.3: Safeguarded Shapley-Weighted Beta(10, 10) Online Prompt Weight Calibration (Algorithm v2).

Mathematical Formulation (ALGORITHM_V2_SPEC §6.3)
-------------------------------------------------
- Conservative prior Beta(10, 10) with exponential decay gamma_decay = 0.995 per step.
- Credit assignment is strictly proportional to positive Shapley attribution phi_p^+ scaled by
  causal responsibility c_causal in [0, 1], with per-session update cap eta_p <= 0.35 so no single
  session can hijack prompt weights.
- Posterior reliability maps safely onto weight multiplier w_p in [0.65, 1.35].
"""

from __future__ import annotations

from typing import Any

import numpy as np

PRIOR_ALPHA = 10.0
PRIOR_BETA = 10.0
DECAY_GAMMA = 0.995
ETA_CAP = 0.35
MIN_WEIGHT = 0.65
MAX_WEIGHT = 1.35

POSITIVE_VERDICTS = {"hit", "already_watched_liked"}
NEGATIVE_VERDICTS = {"miss", "already_watched_disliked"}


def _extract_shapley_credit(row: dict[str, Any]) -> dict[str, float]:
    """Compute bounded per-prompt credit eta_p in (0, 0.35] from Shapley attributions if available."""
    shap_map = row.get("shapley_attributions")
    if isinstance(shap_map, dict) and shap_map:
        pos_phis = {str(k): max(0.0, float(v)) for k, v in shap_map.items()}
        phi_sum = sum(pos_phis.values())
        margin_delta = float(row.get("margin_delta") or max(phi_sum, 0.05))
        c_causal = float(np.clip(phi_sum / max(margin_delta, 0.05), 0.0, 1.0))
        credits: dict[str, float] = {}
        for slug, p_val in pos_phis.items():
            if p_val <= 0.0:
                continue
            phi_tilde = p_val / (phi_sum + 0.05)
            eta = min(ETA_CAP, phi_tilde * c_causal)
            if eta > 1e-6:
                credits[slug] = eta
        return credits

    # Fallback for feedback rows without stored Shapley vector: uniform bounded credit <= 0.35
    raw_signals = row.get("raw_signals") or []
    unique_slugs: list[str] = []
    seen: set[str] = set()
    for sig in raw_signals:
        slug = sig.get("slug") if isinstance(sig, dict) else None
        if slug and slug not in seen:
            seen.add(slug)
            unique_slugs.append(str(slug))
    if not unique_slugs:
        return {}
    eta_u = min(ETA_CAP, 1.0 / len(unique_slugs))
    return {slug: eta_u for slug in unique_slugs}


def compute_calibrated_weights(
    feedback_rows: list[dict[str, Any]],
    prior_alpha: float = PRIOR_ALPHA,
    prior_beta: float = PRIOR_BETA,
) -> dict[str, dict[str, Any]]:
    """Compute safeguarded decayed Beta(10, 10) posterior weights per prompt slug in [0.65, 1.35]."""
    # Process oldest -> newest if ordered DESC in DB, applying gentle 0.995 decay per feedback event
    state: dict[str, list[float]] = {}  # slug -> [alpha_eff, beta_eff, hits, misses]

    for row in reversed(feedback_rows):
        verdict = str(row.get("verdict") or "")
        is_pos = verdict in POSITIVE_VERDICTS
        is_neg = verdict in NEGATIVE_VERDICTS
        if not (is_pos or is_neg):
            continue

        credits = _extract_shapley_credit(row)
        for slug, eta_p in credits.items():
            if slug not in state:
                state[slug] = [prior_alpha, prior_beta, 0.0, 0.0]
            a_cur, b_cur, hits, misses = state[slug]
            # Decay excess counts gently toward prior
            a_cur = prior_alpha + DECAY_GAMMA * (a_cur - prior_alpha)
            b_cur = prior_beta + DECAY_GAMMA * (b_cur - prior_beta)
            if is_pos:
                a_cur += eta_p
                hits += 1.0
            else:
                b_cur += eta_p
                misses += 1.0
            state[slug] = [a_cur, b_cur, hits, misses]

    calibrated: dict[str, dict[str, Any]] = {}
    for slug, (alpha, beta, hits, misses) in state.items():
        post_mean = alpha / (alpha + beta)
        weight = float(np.clip(2.0 * post_mean, MIN_WEIGHT, MAX_WEIGHT))
        calibrated[slug] = {
            "hits": round(hits),
            "misses": round(misses),
            "alpha": round(alpha, 3),
            "beta": round(beta, 3),
            "posterior_mean": round(post_mean, 4),
            "weight": round(weight, 4),
        }

    return calibrated


def sample_thompson_weight(alpha: float, beta: float, rng: np.random.Generator | None = None) -> float:
    """Thompson Sampling draw from Beta(alpha, beta) mapped safely to [MIN_WEIGHT, MAX_WEIGHT]."""
    gen = rng or np.random.default_rng()
    draw = float(gen.beta(max(1.0, alpha), max(1.0, beta)))
    return float(np.clip(2.0 * draw, MIN_WEIGHT, MAX_WEIGHT))
