"""Non-Collapsing Catalog-Grounded Archetype Geometry (M=12 Spherical Prototypes + 13th Liminal).

- Uses M=12 Balanced Spherical k-Means prototypes on S^7 fitted directly on the Blom Rank-Gaussian catalog.
- Assigns each prototype deterministically to a unique English cinematic archetype name & tagline.
- 13th liminal archetype ("Liminal Explorer") triggers strictly via Wald origin gate (chi2_origin < tau_lim)
  OR ||mu_u||_{W_u} < 0.15 (2 AM 0/0 NaN guard), calibrated for <= 8% liminal rate.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from app.engine.bayesian import MoodInferenceResult
from pipeline.embedder import AXIS_ORDER, load_v2_artifacts

# 12 canonical semantic anchor archetypes (unique English names + taglines + semantic reference directions)
# Each of the 12 catalog-fitted spherical prototypes is matched 1-to-1 (greedy bipartite max-cosine)
# to these 12 distinct cinematic personas so every cluster gets its truest human name with 0 duplicates.
ARCHETYPE_CATALOG: list[dict[str, Any]] = [
    {
        "id": "midnight_labyrinth",
        "name": "Midnight Labyrinth Solver",
        "tagline": "You look past the obvious answer toward hidden clues tucked into the shadows.",
        "ref": {"atmosphere_light": -0.7, "cognitive_mystery": 0.8, "tension_risk": 0.4},
    },
    {
        "id": "knives_edge_kinetic",
        "name": "Knife's-Edge Kinetic",
        "tagline": "No patience for warm-ups — you want pulse and suspense rising from minute one.",
        "ref": {"patience_pacing": 0.8, "tension_risk": 0.8, "atmosphere_light": -0.3},
    },
    {
        "id": "slow_burn_melancholic",
        "name": "Slow-Burn Melancholic",
        "tagline": "You crave a quiet, lingering story that gets under your skin without raising its voice.",
        "ref": {"patience_pacing": -0.8, "emotional_depth": 0.8, "social_warmth": -0.4},
    },
    {
        "id": "surreal_escapist",
        "name": "Surreal Escape Artist",
        "tagline": "Ordinary molds feel too tight tonight; you need a weird, dreamlike, singular universe.",
        "ref": {"order_chaos": 0.8, "escapism_realism": 0.8, "cognitive_mystery": 0.3},
    },
    {
        "id": "warm_banter_hunter",
        "name": "Warm Banter Hunter",
        "tagline": "Sharp writing, lively chemistry, and ensemble energy that genuinely lifts the room.",
        "ref": {"social_warmth": 0.8, "atmosphere_light": 0.6, "emotional_depth": -0.6},
    },
    {
        "id": "cosmic_dreamer",
        "name": "Cosmic Dreamer",
        "tagline": "Your feet want off the ground tonight — vast worlds and grand cinematic discovery.",
        "ref": {"escapism_realism": 0.9, "atmosphere_light": 0.4, "patience_pacing": 0.4},
    },
    {
        "id": "truth_observer",
        "name": "Unvarnished Realist",
        "tagline": "No glossy filters — you want honest human stories and raw turning points.",
        "ref": {"escapism_realism": -0.8, "emotional_depth": 0.6, "order_chaos": -0.5},
    },
    {
        "id": "symmetry_architect",
        "name": "Symmetry Architect",
        "tagline": "Measured frames, disciplined craft, and clever storytelling where every detail clicks.",
        "ref": {"order_chaos": -0.8, "cognitive_mystery": 0.5, "patience_pacing": -0.3},
    },
    {
        "id": "daylight_adventurer",
        "name": "Daylight Adventurer",
        "tagline": "Breezy, kinetic, and free of heavy gloom — a brisk ride that pulls you straight in.",
        "ref": {"atmosphere_light": 0.8, "patience_pacing": 0.6, "tension_risk": -0.5},
    },
    {
        "id": "night_solitary",
        "name": "Midnight Solitary",
        "tagline": "Stepping away from the crowd to walk quietly inside one character's mind.",
        "ref": {"social_warmth": -0.8, "atmosphere_light": -0.6, "tension_risk": 0.3},
    },
    {
        "id": "chaos_ironist",
        "name": "Chaos Ironist",
        "tagline": "Offbeat, darkly funny, and delightfully unpredictable energy that breaks the rules.",
        "ref": {"order_chaos": 0.8, "emotional_depth": -0.6, "tension_risk": 0.3},
    },
    {
        "id": "quiet_sanctuary",
        "name": "Quiet Sanctuary",
        "tagline": "Leaving tension at the door for a warm, comforting film that lets you exhale.",
        "ref": {"tension_risk": -0.8, "social_warmth": 0.5, "patience_pacing": -0.5},
    },
]

LIMINAL_ARCHETYPE = {
    "id": "liminal_explorer",
    "name": "Liminal Explorer",
    "tagline": "Standing right between two moods with an open mind and zero rigid rules tonight.",
}

# Wald origin gate threshold calibrated empirically on 8D 4PL posterior (~4-6% liminal share <= 8%)
TAU_LIMINAL_CHI2 = 0.33
NORM_LIMINAL_FLOOR = 0.15


def _ref_matrix() -> np.ndarray:
    mat = np.zeros((len(ARCHETYPE_CATALOG), len(AXIS_ORDER)), dtype=np.float64)
    for r_idx, entry in enumerate(ARCHETYPE_CATALOG):
        for axis_id, val in entry["ref"].items():
            mat[r_idx, AXIS_ORDER.index(axis_id)] = float(val)
        nrm = float(np.linalg.norm(mat[r_idx]))
        if nrm > 1e-8:
            mat[r_idx] /= nrm
    return mat


def _match_centroids_to_personas(centroids: np.ndarray) -> list[tuple[np.ndarray, dict[str, Any]]]:
    """Deterministically assign 12 fitted catalog centroids 1-to-1 to the 12 unique English personas."""
    refs = _ref_matrix()
    k = centroids.shape[0]
    c_norm = centroids.astype(np.float64)
    c_norm = c_norm / np.maximum(np.linalg.norm(c_norm, axis=1, keepdims=True), 1e-8)

    sim_mat = c_norm @ refs.T  # (k, 12)
    used_c: set[int] = set()
    used_p: set[int] = set()
    pairs: list[tuple[int, int]] = []

    # Greedy max-similarity 1-to-1 matching
    flat_order = np.argsort(-sim_mat, axis=None)
    for flat_idx in flat_order:
        ci = int(flat_idx // refs.shape[0])
        pi = int(flat_idx % refs.shape[0])
        if ci in used_c or pi in used_p:
            continue
        used_c.add(ci)
        used_p.add(pi)
        pairs.append((ci, pi))
        if len(pairs) >= min(k, len(ARCHETYPE_CATALOG)):
            break

    pairs.sort(key=lambda x: x[0])
    return [(c_norm[ci], ARCHETYPE_CATALOG[pi]) for ci, pi in pairs]


def _get_archetype_prototypes(artifacts: dict[str, Any] | None = None) -> list[tuple[np.ndarray, dict[str, Any]]]:
    if artifacts is None:
        try:
            artifacts = load_v2_artifacts()
        except FileNotFoundError:
            artifacts = None

    if artifacts is not None and "archetype_centroids" in artifacts:
        centroids = np.asarray(artifacts["archetype_centroids"], dtype=np.float64)
        if centroids.ndim == 2 and centroids.shape[1] == len(AXIS_ORDER) and centroids.shape[0] >= 12:
            return _match_centroids_to_personas(centroids[:12])

    # Fallback: use the 12 canonical unit reference vectors directly
    refs = _ref_matrix()
    return [(refs[i], ARCHETYPE_CATALOG[i]) for i in range(len(ARCHETYPE_CATALOG))]


def build_archetype(
    mood: MoodInferenceResult,
    local_hour: int = 21,
    *,
    artifacts: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assign 1 of 12 catalog-grounded archetypes (or 13th liminal 'Liminal Explorer') via
    regularized reliability-weighted cosine + Wald origin chi2 gate."""
    del local_hour  # Circadian prior is already encoded inside mood.mean_vector
    mu = np.asarray(mood.mean_vector, dtype=np.float64)
    sigma_u = np.asarray(mood.cov_matrix, dtype=np.float64)
    sigma_0 = np.asarray(mood.prior_cov, dtype=np.float64)

    # Reliability weights d_{u,j} = max(0.15, 1 - Sigma_{u,jj} / Sigma_{0,jj})
    diag_u = np.maximum(np.diag(sigma_u), 1e-4)
    diag_0 = np.maximum(np.diag(sigma_0), 1e-4)
    d_u = np.maximum(0.15, 1.0 - (diag_u / diag_0))

    # Weighted norm ||mu_u||_{W_u}
    mu_w_norm_sq = float(np.sum(d_u * (mu ** 2)))
    mu_w_norm = math.sqrt(max(0.0, mu_w_norm_sq))

    # Wald chi2_origin = mu_u^T Sigma_u^{-1} mu_u
    try:
        chi2_origin = float(mu @ np.linalg.solve(sigma_u + 1e-6 * np.eye(len(AXIS_ORDER)), mu))
    except np.linalg.LinAlgError:
        chi2_origin = float(np.sum((mu ** 2) / diag_u))

    conflicts = [a for a in AXIS_ORDER if mood.axes[a].conflict_detected]

    # 13th liminal archetype guard (also eliminates 0/0 NaN at origin!)
    if (not math.isfinite(chi2_origin)) or chi2_origin < TAU_LIMINAL_CHI2 or mu_w_norm < NORM_LIMINAL_FLOOR:
        return {
            "id": LIMINAL_ARCHETYPE["id"],
            "name": LIMINAL_ARCHETYPE["name"],
            "tagline": LIMINAL_ARCHETYPE["tagline"],
            "is_liminal": True,
            "secondary_archetype": None,
            "chi2_origin": round(max(0.0, chi2_origin) if math.isfinite(chi2_origin) else 0.0, 4),
            "mean_confidence": mood.mean_confidence,
            "total_entropy": mood.total_entropy,
            "conflicted_axes": conflicts,
        }

    prototypes = _get_archetype_prototypes(artifacts)
    denom_mu = math.sqrt(mu_w_norm_sq + NORM_LIMINAL_FLOOR ** 2)

    scored: list[tuple[float, dict[str, Any]]] = []
    for c_vec, persona in prototypes:
        c_w_norm = math.sqrt(max(1e-12, float(np.sum(d_u * (c_vec ** 2)))))
        dot_w = float(np.sum(d_u * mu * c_vec))
        sim = dot_w / (denom_mu * c_w_norm)
        scored.append((sim, persona))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    top_sim, top_persona = scored[0]
    second_sim, second_persona = scored[1]
    secondary_badge = second_persona["name"] if (top_sim - second_sim) < 0.06 else None

    return {
        "id": top_persona["id"],
        "name": top_persona["name"],
        "tagline": top_persona["tagline"],
        "is_liminal": False,
        "secondary_archetype": secondary_badge,
        "prototype_similarity": round(float(top_sim), 4),
        "chi2_origin": round(float(chi2_origin), 4),
        "mean_confidence": mood.mean_confidence,
        "total_entropy": mood.total_entropy,
        "conflicted_axes": conflicts,
    }
