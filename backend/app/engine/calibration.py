"""Bayesian Beta-Bernoulli & Thompson Sampling Prompt Weight Calibration.

Mathematical Formulation
------------------------
Each prompt p starts with a symmetric Beta prior Beta(alpha_0, beta_0) (alpha_0 = beta_0 = 4.0)
representing a neutral 0.50 reliability expectation with pseudo-count strength 8.
Feedback verdicts collected on sessions where prompt p participated update the conjugate posterior:

    hit / already_watched_liked        -> alpha_p <- alpha_p + 1
    miss / already_watched_disliked    -> beta_p  <- beta_p + 1

Posterior expected reliability is mapped cleanly onto prompt weight w_p in [0.40, 1.80]:

    w_p = clip(2.0 * alpha_p / (alpha_p + beta_p), 0.40, 1.80)
"""

from __future__ import annotations

from typing import Any

import numpy as np

PRIOR_ALPHA = 4.0
PRIOR_BETA = 4.0
MIN_WEIGHT = 0.40
MAX_WEIGHT = 1.80

POSITIVE_VERDICTS = {"hit", "already_watched_liked"}
NEGATIVE_VERDICTS = {"miss", "already_watched_disliked"}


def compute_calibrated_weights(
    feedback_rows: list[dict[str, Any]],
    prior_alpha: float = PRIOR_ALPHA,
    prior_beta: float = PRIOR_BETA,
) -> dict[str, dict[str, Any]]:
    """Compute Bayesian Beta-Bernoulli posterior weights per prompt slug."""
    counts: dict[str, list[int]] = {}  # slug -> [hits, misses]

    for row in feedback_rows:
        verdict = str(row.get("verdict") or "")
        is_pos = verdict in POSITIVE_VERDICTS
        is_neg = verdict in NEGATIVE_VERDICTS
        if not (is_pos or is_neg):
            continue

        raw_signals = row.get("raw_signals") or []
        seen_in_session: set[str] = set()
        for sig in raw_signals:
            slug = sig.get("slug")
            if not slug or slug in seen_in_session:
                continue
            seen_in_session.add(slug)
            if slug not in counts:
                counts[slug] = [0, 0]
            if is_pos:
                counts[slug][0] += 1
            else:
                counts[slug][1] += 1

    calibrated: dict[str, dict[str, Any]] = {}
    for slug, (hits, misses) in counts.items():
        alpha = prior_alpha + hits
        beta = prior_beta + misses
        post_mean = alpha / (alpha + beta)
        weight = float(np.clip(2.0 * post_mean, MIN_WEIGHT, MAX_WEIGHT))
        calibrated[slug] = {
            "hits": hits,
            "misses": misses,
            "alpha": round(alpha, 2),
            "beta": round(beta, 2),
            "posterior_mean": round(post_mean, 4),
            "weight": round(weight, 4),
        }

    return calibrated


def sample_thompson_weight(alpha: float, beta: float, rng: np.random.Generator | None = None) -> float:
    """Thompson Sampling draw from Beta(alpha, beta) mapped to [MIN_WEIGHT, MAX_WEIGHT]."""
    gen = rng or np.random.default_rng()
    draw = float(gen.beta(max(0.5, alpha), max(0.5, beta)))
    return float(np.clip(2.0 * draw, MIN_WEIGHT, MAX_WEIGHT))
