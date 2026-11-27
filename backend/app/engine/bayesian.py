"""Precision-Weighted Bayesian Latent Mood Inference with Drift-Diffusion Latency & Shannon Entropy.

Mathematical Formulation
------------------------
Each user's latent mood z in [-1, 1]^8 begins with a weak circadian Gaussian prior N(mu_0, diag(sigma_0^2)).
Each interaction k produces observation y_{k,j} with psychometric observation noise modulated by
response time (Drift-Diffusion approximation) and hesitation edits:

    sigma_k^2 = sigma_base^2 * (1 + beta_t * max(0, ln(t_k / t_ref)) + beta_c * c_k)
    tau_k     = w_k / sigma_k^2

Closed-form precision-weighted Bayesian update per axis j:

    Lambda_j = sigma_{0,j}^{-2} + sum_{k in O_j} tau_k
    mu_post,j = clip((sigma_{0,j}^{-2} * mu_{0,j} + sum_{k in O_j} tau_k * y_{k,j}) / Lambda_j, -1, 1)

Within-axis empirical conflict variance s_j^2 inflates posterior uncertainty:

    sigma_post,j^2 = Lambda_j^{-1} + lambda_conflict * s_j^2

Differential Shannon entropy per axis:

    H_j = 0.5 * ln(2 * pi * e * sigma_post,j^2)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

AXIS_ORDER: tuple[str, ...] = (
    "patience_pacing",
    "tension_risk",
    "atmosphere_light",
    "emotional_depth",
    "cognitive_mystery",
    "order_chaos",
    "escapism_realism",
    "social_warmth",
)

# Calibrated baseline response times (ms) per interaction modality
REFERENCE_LATENCY_MS: dict[str, float] = {
    "reflex_pair": 1200.0,
    "visual_quad": 2400.0,
    "minigame": 3600.0,
    "fill_blank": 6500.0,
}

# Base observation noise variance by modality (minigames & fill_blank carry richer implicit signal)
BASE_NOISE_VARIANCE: dict[str, float] = {
    "minigame": 0.20,
    "fill_blank": 0.24,
    "visual_quad": 0.28,
    "reflex_pair": 0.34,
}


@dataclass(frozen=True)
class AxisPosterior:
    axis_id: str
    mean: float
    variance: float
    precision: float
    entropy: float
    confidence: float
    conflict_variance: float
    conflict_detected: bool
    observation_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "mean": round(self.mean, 4),
            "variance": round(self.variance, 4),
            "precision": round(self.precision, 4),
            "entropy": round(self.entropy, 4),
            "confidence": round(self.confidence, 4),
            "conflict_variance": round(self.conflict_variance, 4),
            "conflict_detected": self.conflict_detected,
            "observation_count": self.observation_count,
        }


@dataclass(frozen=True)
class MoodInferenceResult:
    axes: dict[str, AxisPosterior]
    mean_vector: np.ndarray  # shape (8,)
    variance_vector: np.ndarray  # shape (8,)
    precision_vector: np.ndarray  # shape (8,)
    total_entropy: float
    mean_confidence: float
    mood_embedding: np.ndarray  # shape (384,), L2-normalized
    enriched_signals: list[dict[str, Any]]


def _circadian_prior(local_hour: int) -> tuple[np.ndarray, np.ndarray]:
    """Weak time-of-day informed prior N(mu_0, diag(sigma_0^2))."""
    mu0 = np.zeros(len(AXIS_ORDER), dtype=np.float64)
    var0 = np.full(len(AXIS_ORDER), 0.70, dtype=np.float64)

    if local_hour >= 22 or local_hour <= 4:
        # Late night gentle prior: slightly darker, more introspective
        mu0[AXIS_ORDER.index("atmosphere_light")] = -0.18
        mu0[AXIS_ORDER.index("social_warmth")] = -0.10
        mu0[AXIS_ORDER.index("patience_pacing")] = -0.08
    elif 9 <= local_hour <= 17:
        # Daytime gentle prior: slightly brighter, higher tempo
        mu0[AXIS_ORDER.index("atmosphere_light")] = 0.10
        mu0[AXIS_ORDER.index("patience_pacing")] = 0.08

    return mu0, var0


def compute_observation_precision(
    prompt_type: str,
    latency_ms: int,
    change_count: int = 0,
    prompt_weight: float = 1.0,
) -> float:
    """Drift-Diffusion psychometric precision tau_k = w_k / sigma_k^2."""
    sigma_base = BASE_NOISE_VARIANCE.get(prompt_type, 0.30)
    t_ref = REFERENCE_LATENCY_MS.get(prompt_type, 2500.0)
    t_safe = max(150.0, float(latency_ms))

    # Slow deliberation beyond reference time increases noise variance logarithmically;
    # ultra-fast accidental clicks (< 250ms) also carry a tiny impulsivity noise bump.
    slow_penalty = 0.55 * max(0.0, math.log(t_safe / t_ref))
    rush_penalty = 0.25 if t_safe < 220.0 else 0.0
    hesitation_penalty = 0.38 * max(0, int(change_count))

    sigma_sq = sigma_base * (1.0 + slow_penalty + rush_penalty + hesitation_penalty)
    return float(max(0.05, prompt_weight) / max(sigma_sq, 1e-4))


def _synthesize_manifold_embedding(
    mean_vec: np.ndarray,
    anchor_vectors: dict[str, tuple[np.ndarray, np.ndarray]],
    free_text_vectors: list[np.ndarray],
) -> np.ndarray:
    """Fuse 8D psychometric posterior onto the 384D semantic manifold with free-text anchors."""
    synthetic = np.zeros(384, dtype=np.float32)
    for idx, axis_id in enumerate(AXIS_ORDER):
        if axis_id in anchor_vectors:
            pos_v, neg_v = anchor_vectors[axis_id]
            w = float(mean_vec[idx])
            synthetic += w * (pos_v - neg_v)

    syn_norm = float(np.linalg.norm(synthetic))
    if syn_norm > 1e-8:
        synthetic /= syn_norm

    if free_text_vectors:
        ft_avg = np.mean(np.vstack(free_text_vectors), axis=0).astype(np.float32)
        ft_norm = float(np.linalg.norm(ft_avg))
        if ft_norm > 1e-8:
            ft_avg /= ft_norm
            blended = 0.55 * ft_avg + 0.45 * synthetic if syn_norm > 1e-8 else ft_avg
            b_norm = float(np.linalg.norm(blended))
            return blended / max(b_norm, 1e-8)

    if syn_norm > 1e-8:
        return synthetic
    # Degenerate fallback: unit vector along first anchor
    first_pos = next(iter(anchor_vectors.values()))[0]
    return first_pos / max(float(np.linalg.norm(first_pos)), 1e-8)


def infer_latent_mood(
    signals: list[dict[str, Any]],
    local_hour: int = 21,
    anchor_vectors: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    embed_fn: Any | None = None,
) -> MoodInferenceResult:
    """Run Precision-Weighted Bayesian Inference over raw behavioral signals + semantic text."""
    if anchor_vectors is None or embed_fn is None:
        from pipeline.embedder import embed_texts, get_axis_anchor_vectors

        anchor_vectors = anchor_vectors or get_axis_anchor_vectors()
        embed_fn = embed_fn or embed_texts

    mu0, var0 = _circadian_prior(local_hour)

    # First embed any non-empty open-ended free_text answers into 384D & project onto 8 axes
    free_texts: list[tuple[int, str]] = []
    for idx, sig in enumerate(signals):
        txt = (sig.get("free_text") or "").strip()
        if txt:
            free_texts.append((idx, txt))

    free_text_vecs: list[np.ndarray] = []
    text_axis_projections: dict[int, dict[str, float]] = {}
    if free_texts:
        vecs = embed_fn([t for _, t in free_texts])
        for row_idx, (sig_idx, _txt) in enumerate(free_texts):
            emb = np.asarray(vecs[row_idx], dtype=np.float32)
            emb /= max(float(np.linalg.norm(emb)), 1e-8)
            free_text_vecs.append(emb)
            proj: dict[str, float] = {}
            for axis_id, (pos_v, neg_v) in anchor_vectors.items():
                diff = float(np.dot(emb, pos_v) - np.dot(emb, neg_v))
                val = float(np.tanh(diff * 4.5))
                if abs(val) >= 0.12:
                    proj[axis_id] = round(val, 4)
            text_axis_projections[sig_idx] = proj

    # Collect per-axis observations: (value, precision)
    axis_obs: dict[str, list[tuple[float, float]]] = {a: [] for a in AXIS_ORDER}
    enriched_signals: list[dict[str, Any]] = []

    for idx, sig in enumerate(signals):
        ptype = str(sig.get("prompt_type", "visual_quad"))
        latency_ms = int(sig.get("latency_ms", 2500))
        change_count = int(sig.get("change_count", 0))
        weight = float(sig.get("weight", 1.0))

        tau = compute_observation_precision(ptype, latency_ms, change_count, weight)
        merged_delta: dict[str, float] = {}
        for axis_id, val in (sig.get("axis_delta") or {}).items():
            if axis_id in axis_obs:
                merged_delta[axis_id] = max(-1.0, min(1.0, float(val)))

        if idx in text_axis_projections:
            for axis_id, val in text_axis_projections[idx].items():
                if axis_id in merged_delta:
                    merged_delta[axis_id] = round(0.5 * merged_delta[axis_id] + 0.5 * val, 4)
                else:
                    merged_delta[axis_id] = val

        for axis_id, val in merged_delta.items():
            axis_obs[axis_id].append((val, tau))

        enriched_signals.append(
            {
                **sig,
                "axis_delta": merged_delta,
                "precision": round(tau, 4),
            }
        )

    # Closed-form Bayesian update + within-axis conflict dispersion + Shannon entropy
    axes_out: dict[str, AxisPosterior] = {}
    mean_arr = np.zeros(len(AXIS_ORDER), dtype=np.float64)
    var_arr = np.zeros(len(AXIS_ORDER), dtype=np.float64)
    prec_arr = np.zeros(len(AXIS_ORDER), dtype=np.float64)

    for i, axis_id in enumerate(AXIS_ORDER):
        prior_prec = 1.0 / var0[i]
        obs = axis_obs[axis_id]
        obs_prec_sum = sum(t for _, t in obs)
        obs_weighted_sum = sum(y * t for y, t in obs)

        total_prec = prior_prec + obs_prec_sum
        post_mean = float(np.clip((prior_prec * mu0[i] + obs_weighted_sum) / total_prec, -1.0, 1.0))
        base_post_var = 1.0 / total_prec

        # Measure hierarchical category/axis conflict variance across multiple observations
        conflict_var = 0.0
        if len(obs) >= 2 and obs_prec_sum > 0:
            obs_mean = obs_weighted_sum / obs_prec_sum
            conflict_var = sum(t * ((y - obs_mean) ** 2) for y, t in obs) / obs_prec_sum

        # Inflate posterior variance when user gave contradictory signals on this axis
        post_var = float(base_post_var + 0.45 * conflict_var)
        eff_prec = float(1.0 / max(post_var, 1e-4))
        entropy = float(0.5 * math.log(2.0 * math.pi * math.e * max(post_var, 1e-6)))
        # Normalized intuitive confidence in [0, 1] comparing posterior vs prior variance
        confidence = float(np.clip(1.0 - (post_var / (var0[i] + 0.15)), 0.05, 0.99))
        conflict_detected = bool(len(obs) >= 2 and conflict_var >= 0.32)

        axes_out[axis_id] = AxisPosterior(
            axis_id=axis_id,
            mean=post_mean,
            variance=post_var,
            precision=eff_prec,
            entropy=entropy,
            confidence=confidence,
            conflict_variance=conflict_var,
            conflict_detected=conflict_detected,
            observation_count=len(obs),
        )
        mean_arr[i] = post_mean
        var_arr[i] = post_var
        prec_arr[i] = eff_prec

    mood_embedding = _synthesize_manifold_embedding(mean_arr, anchor_vectors, free_text_vecs)
    total_entropy = float(sum(a.entropy for a in axes_out.values()))
    mean_confidence = float(np.mean([a.confidence for a in axes_out.values()]))

    return MoodInferenceResult(
        axes=axes_out,
        mean_vector=mean_arr,
        variance_vector=var_arr,
        precision_vector=prec_arr,
        total_entropy=round(total_entropy, 4),
        mean_confidence=round(mean_confidence, 4),
        mood_embedding=mood_embedding,
        enriched_signals=enriched_signals,
    )
