"""Module 5: Full-Catalog Vectorized Scoring, Strictly-PD Composite DPP & 4-Window Selector (Algorithm v2).

Implements ALGORITHM_V2_SPEC §5.1–§5.3:
- Exact vectorized full-catalog scoring (< 1 ms for N <= 5,000) via `CatalogMatrix`.
- Language-aware Empirical Bayes LCB + saturating quality Q~(i) = tanh((R_lcb - 6.80) / 0.55).
- Proper posterior LLR_psych (alpha_prior=1.0) with single anti-hubness lambda_hub=0.35.
- Purely additive U_core = (1/8) LLR_psych + gamma_sem * S_sem^perp + 0.16 * Q~(i).
- Strictly-PD composite DPP kernel K (Gaussian ABTT + Genre Cosine + Mahalanobis Z + Laplace Year)
  with O(1) Schur-complement marginal diversity gain.
- Smooth fixed-parameter softplus barriers frozen from full session for exact Shapley XAI.
- Band-Pass Hidden Gem (centered at ln 1200) and 2-Regime Counter-Mood with >=2 flipped axes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from app.engine.bayesian import AXIS_ORDER, MoodInferenceResult
from pipeline.embedder import compute_empirical_bayes_lcb, load_v2_artifacts

TAU_ORTH = 0.16
LAMBDA_HUB = 0.65
QUALITY_WEIGHT = 0.14
DPP_EPS = 1e-3
DPP_BETA = 0.35
BARRIER_SCALE = 1.2
BARRIER_TEMP = 0.08
HIDDEN_GEM_LOG_CENTER = math.log(1200.0)


def _softplus(x: np.ndarray | float) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    return np.where(arr > 30.0, arr, np.log1p(np.exp(np.clip(arr, -40.0, 30.0))))


def _title_axis_vector(vibe_axes: dict[str, Any] | None) -> np.ndarray:
    axes = vibe_axes or {}
    return np.array([float(axes.get(a, 0.0)) for a in AXIS_ORDER], dtype=np.float64)


def _parse_embedding(raw: Any) -> np.ndarray:
    if isinstance(raw, np.ndarray):
        vec = raw.astype(np.float32)
    elif isinstance(raw, list | tuple):
        vec = np.asarray(raw, dtype=np.float32)
    elif isinstance(raw, str):
        cleaned = raw.strip().lstrip("[").rstrip("]")
        vec = np.fromstring(cleaned, sep=",", dtype=np.float32)
    else:
        return np.zeros(384, dtype=np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / max(norm, 1e-8) if vec.size == 384 else np.zeros(384, dtype=np.float32)


def mahalanobis_similarity(
    item_axes: np.ndarray,
    user_mean: np.ndarray,
    user_variance: np.ndarray,
    scale_kappa: float = 10.0,
) -> tuple[float, float]:
    """Legacy-compatible precision-weighted Mahalanobis distance & RBF similarity."""
    diff = item_axes - user_mean
    inv_var = 1.0 / np.maximum(user_variance, 0.06)
    d_sq = float(np.sum((diff * diff) * inv_var))
    d_m = math.sqrt(max(0.0, d_sq))
    sim = math.exp(-d_sq / (2.0 * scale_kappa))
    return d_m, sim


def ips_popularity_weight(popularity: float, gamma: float = 0.55) -> float:
    """Legacy-compatible IPS utility (v2 Hidden Gem uses Log-Exposure Band-Pass instead)."""
    return float((1.0 / math.log(math.e + max(0.0, float(popularity)))) ** gamma)


@dataclass(frozen=True)
class CatalogMatrix:
    """Vectorized in-memory representation of eligible narrative catalog for <1 ms scoring."""

    ids: np.ndarray  # (N,) int64
    Z: np.ndarray  # (N, 8) float64 Blom Rank-Gaussian axes
    E_abtt: np.ndarray  # (N, 384) float32 L2-normalized ABTT embeddings
    E_perp: np.ndarray  # (N, 384) float32 L2-normalized 376D orthogonal residuals
    r15_perp: np.ndarray  # (N,) float64 CSLS mean top-15 neighbor cosine in V^perp
    r_lcb: np.ndarray  # (N,) float64 Empirical Bayes LCB quality
    q_tilde: np.ndarray  # (N,) float64 tanh((r_lcb - 6.80) / 0.55)
    log_votes: np.ndarray  # (N,) float64 ln(1 + vote_count)
    vote_counts: np.ndarray  # (N,) int64
    is_en_movie: np.ndarray  # (N,) bool
    years: np.ndarray  # (N,) float64
    genre_vecs: np.ndarray  # (N, G) float64 L2-normalized multi-hot for exact Otsuka-Ochiai kernel
    gem_bonus: np.ndarray  # (N,) float64 precomputed Band-Pass residual gem bonus
    raw_rows: tuple[dict[str, Any], ...]

    @property
    def size(self) -> int:
        return int(self.ids.size)


@dataclass(frozen=True)
class WindowScoringContext:
    """Frozen window objective parameters passed to exact Counterfactual Shapley XAI."""

    window_type: str
    picked_pos: int  # index inside CatalogMatrix
    peer_positions: tuple[int, ...]  # frozen A_{<w}
    shortlist_positions: np.ndarray  # top-100 shortlist indices inside CatalogMatrix
    rival_positions: np.ndarray  # top-10 rival indices inside CatalogMatrix (excluding picked_pos)
    tau_fixed: float  # frozen barrier threshold for this window
    counter_regime: str  # "" or "therapeutic_relief" / "energizing_contrast"
    flipped_axes: tuple[str, ...]
    core_pos: int  # i_1 position (for blindspot genre surprise & counter_mood opposition)
    lambda0: np.ndarray  # (8, 8) prior precision for DPP kernel


def build_catalog_matrix(
    candidates: list[dict[str, Any]],
    artifacts: dict[str, Any] | None = None,
) -> CatalogMatrix:
    """Pack candidate title dicts into vectorized contiguous NumPy arrays."""
    n = len(candidates)
    if artifacts is None:
        try:
            artifacts = load_v2_artifacts()
        except FileNotFoundError:
            artifacts = None

    ids = np.zeros(n, dtype=np.int64)
    Z = np.zeros((n, len(AXIS_ORDER)), dtype=np.float64)
    E_abtt = np.zeros((n, 384), dtype=np.float32)
    r15_perp = np.zeros(n, dtype=np.float64)
    r_lcb = np.zeros(n, dtype=np.float64)
    vote_counts = np.zeros(n, dtype=np.int64)
    is_en_movie = np.zeros(n, dtype=bool)
    years = np.zeros(n, dtype=np.float64)

    genre_vocab: dict[str, int] = {}
    row_genres: list[list[str]] = []

    for i, c in enumerate(candidates):
        ids[i] = int(c["id"])
        Z[i] = _title_axis_vector(c.get("vibe_axes"))
        E_abtt[i] = _parse_embedding(c.get("embedding"))
        r15_perp[i] = float(c.get("r15_perp") or 0.0)
        vc = max(0, int(c.get("vote_count") or 0))
        vote_counts[i] = vc
        orig_lang = str(c.get("original_language") or "en").lower()
        mtype = str(c.get("media_type") or "movie")
        is_en_movie[i] = mtype == "movie" and orig_lang == "en"

        if c.get("r_lcb") is not None:
            r_lcb[i] = float(c["r_lcb"])
        else:
            r_lcb[i] = compute_empirical_bayes_lcb(
                float(c.get("vote_average") or 6.9),
                vc,
                orig_lang,
                mtype,
            )

        years[i] = float(c.get("release_year") or 2010)
        g_list = [str(g) for g in (c.get("genres") or [])]
        row_genres.append(g_list)
        for g in g_list:
            if g not in genre_vocab:
                genre_vocab[g] = len(genre_vocab)

    # 376D orthogonal complement embeddings E_perp
    if artifacts is not None and "Q_V" in artifacts and n > 0:
        Q_V = np.asarray(artifacts["Q_V"], dtype=np.float32)
        E_perp = E_abtt - (E_abtt @ Q_V) @ Q_V.T
        norms = np.linalg.norm(E_perp, axis=1, keepdims=True)
        E_perp = np.where(norms > 1e-6, E_perp / np.maximum(norms, 1e-6), E_abtt)
    else:
        E_perp = E_abtt.copy()

    # L2-normalized genre multi-hot matrix for exact Otsuka-Ochiai kernel
    g_dim = max(1, len(genre_vocab))
    genre_vecs = np.zeros((n, g_dim), dtype=np.float64)
    for i, g_list in enumerate(row_genres):
        if g_list:
            inv_sqrt = 1.0 / math.sqrt(len(g_list))
            for g in g_list:
                genre_vecs[i, genre_vocab[g]] = inv_sqrt

    q_tilde = np.tanh((r_lcb - 6.80) / 0.55)
    log_votes = np.log1p(vote_counts.astype(np.float64))

    # OLS expected quality vs exposure for Band-Pass Hidden Gem
    ols = (artifacts or {}).get("ols_fits") or {
        "en_movie": {"slope": 0.14, "intercept": 6.10},
        "other": {"slope": 0.12, "intercept": 6.20},
    }
    en_s = float(ols.get("en_movie", {}).get("slope", 0.14))
    en_b = float(ols.get("en_movie", {}).get("intercept", 6.10))
    ot_s = float(ols.get("other", {}).get("slope", 0.12))
    ot_b = float(ols.get("other", {}).get("intercept", 6.20))

    expected_r = np.where(is_en_movie, en_s * log_votes + en_b, ot_s * log_votes + ot_b)
    b_gem = np.exp(-((log_votes - HIDDEN_GEM_LOG_CENTER) ** 2) / 1.62)
    gem_bonus = b_gem * np.maximum(0.0, r_lcb - expected_r)

    return CatalogMatrix(
        ids=ids,
        Z=Z,
        E_abtt=E_abtt,
        E_perp=E_perp,
        r15_perp=r15_perp,
        r_lcb=r_lcb,
        q_tilde=q_tilde,
        log_votes=log_votes,
        vote_counts=vote_counts,
        is_en_movie=is_en_movie,
        years=years,
        genre_vecs=genre_vecs,
        gem_bonus=gem_bonus,
        raw_rows=tuple(candidates),
    )


def compute_dpp_kernel_matrix(
    catalog: CatalogMatrix,
    indices: np.ndarray | list[int],
    lambda0: np.ndarray,
) -> np.ndarray:
    """Strictly Positive Definite Composite DPP Kernel K over selected indices (ALGORITHM_V2_SPEC §5.3)."""
    idx = np.asarray(indices, dtype=np.int64)
    E = catalog.E_abtt[idx].astype(np.float64)
    # ||e_i - e_j||^2 = 2 - 2 e_i . e_j for unit vectors (computed safely)
    e_sq = np.sum(E * E, axis=1, keepdims=True)
    dist_e_sq = np.maximum(0.0, e_sq + e_sq.T - 2.0 * (E @ E.T))
    k_sem = np.exp(-dist_e_sq / (2.0 * (0.75 ** 2)))

    G = catalog.genre_vecs[idx]
    k_gen = G @ G.T

    Z = catalog.Z[idx]
    ZL = Z @ lambda0
    z_quad = np.sum(ZL * Z, axis=1, keepdims=True)
    dist_z_sq = np.maximum(0.0, z_quad + z_quad.T - 2.0 * (ZL @ Z.T))
    k_psy = np.exp(-dist_z_sq / 8.0)

    Y = catalog.years[idx]
    k_year = np.exp(-np.abs(Y[:, None] - Y[None, :]) / 25.0)

    K = 0.45 * k_sem + 0.25 * k_gen + 0.20 * k_psy + 0.10 * k_year
    K = 0.5 * (K + K.T)
    np.fill_diagonal(K, 1.0)
    return K


def _dpp_kernel_to_peers(
    catalog: CatalogMatrix,
    cand_indices: np.ndarray,
    peer_positions: tuple[int, ...],
    lambda0: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute k_{cand, A} (M, |A|) and K_A (|A|, |A|) for exact O(1) Schur-complement DPP gain."""
    peers = np.asarray(peer_positions, dtype=np.int64)
    K_A = compute_dpp_kernel_matrix(catalog, peers, lambda0)

    E_c = catalog.E_abtt[cand_indices].astype(np.float64)
    E_a = catalog.E_abtt[peers].astype(np.float64)
    dist_e = np.maximum(
        0.0,
        np.sum(E_c * E_c, axis=1, keepdims=True)
        + np.sum(E_a * E_a, axis=1)[None, :]
        - 2.0 * (E_c @ E_a.T),
    )
    k_sem = np.exp(-dist_e / (2.0 * (0.75 ** 2)))

    k_gen = catalog.genre_vecs[cand_indices] @ catalog.genre_vecs[peers].T

    Z_c = catalog.Z[cand_indices]
    Z_a = catalog.Z[peers]
    ZL_c = Z_c @ lambda0
    ZL_a = Z_a @ lambda0
    dist_z = np.maximum(
        0.0,
        np.sum(ZL_c * Z_c, axis=1, keepdims=True)
        + np.sum(ZL_a * Z_a, axis=1)[None, :]
        - 2.0 * (ZL_c @ Z_a.T),
    )
    k_psy = np.exp(-dist_z / 8.0)

    k_year = np.exp(-np.abs(catalog.years[cand_indices][:, None] - catalog.years[peers][None, :]) / 25.0)

    k_ca = 0.45 * k_sem + 0.25 * k_gen + 0.20 * k_psy + 0.10 * k_year
    return k_ca, K_A


def dpp_marginal_gain(
    catalog: CatalogMatrix,
    cand_indices: np.ndarray,
    peer_positions: tuple[int, ...],
    lambda0: np.ndarray,
) -> np.ndarray:
    """Exact Schur-complement DPP gain: 0.5 * log(1 + eps - k_{i,A}^T (K_A + eps I)^{-1} k_{i,A})."""
    if not peer_positions:
        return np.zeros(len(cand_indices), dtype=np.float64)
    k_ca, K_A = _dpp_kernel_to_peers(catalog, cand_indices, peer_positions, lambda0)
    K_reg = K_A + DPP_EPS * np.eye(len(peer_positions), dtype=np.float64)
    K_inv = np.linalg.inv(K_reg)
    quad = np.sum((k_ca @ K_inv) * k_ca, axis=1)
    schur = np.maximum(1e-6, 1.0 + DPP_EPS - quad)
    return 0.5 * np.log(schur)


def compute_llr_psych_single(
    Z: np.ndarray,
    mu: np.ndarray,
    sigma_u: np.ndarray,
    prior_cov: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Single-user vectorized Log Bayes Factor LLR_psych(i | u) with correlated prior anti-hubness."""
    d = Z.shape[1]
    eye_d = np.eye(d, dtype=np.float64)
    sigma_pred = sigma_u + 0.25 * eye_d
    lambda_pred = np.linalg.inv(sigma_pred)
    lambda_pred = 0.5 * (lambda_pred + lambda_pred.T)

    diff = Z - mu[None, :]
    maha_sq = np.sum((diff @ lambda_pred) * diff, axis=1)
    d_m = np.sqrt(np.maximum(0.0, maha_sq))

    # Damped Log Bayes Factor prior cancellation: strictly negative-definite quadratic tail,
    # eliminates 8D Gaussian inner-ball hubness without amplifying outer-shell extremes.
    sigma0 = eye_d if prior_cov is None else prior_cov
    lam0_pred = np.linalg.inv(sigma0 + 0.25 * eye_d)
    lam0_pred = 0.5 * (lam0_pred + lam0_pred.T)
    z_cap = np.clip(Z, -2.0, 2.0)
    hub_bonus = 0.5 * LAMBDA_HUB * np.sum((z_cap @ lam0_pred) * z_cap, axis=1)
    llr = -0.5 * maha_sq + hub_bonus
    return llr, d_m


def compute_llr_psych_batch(
    Z: np.ndarray,
    means: np.ndarray,
    covs: np.ndarray,
    prior_cov: np.ndarray | None = None,
) -> np.ndarray:
    """Batched (B, M) Log Bayes Factor LLR_psych for B Shapley coalitions across M shortlist items."""
    _b_size, d = means.shape
    eye_d = np.eye(d, dtype=np.float64)
    lambda_pred = np.linalg.inv(covs + 0.25 * eye_d[None, :, :])  # (B, 8, 8)
    lambda_pred = 0.5 * (lambda_pred + np.swapaxes(lambda_pred, -1, -2))

    # diff: (B, M, 8)
    diff = Z[None, :, :] - means[:, None, :]
    maha_sq = np.einsum("bmi,bij,bmj->bm", diff, lambda_pred, diff)

    sigma0 = eye_d if prior_cov is None else prior_cov
    lam0_pred = np.linalg.inv(sigma0 + 0.25 * eye_d)
    lam0_pred = 0.5 * (lam0_pred + lam0_pred.T)
    z_cap = np.clip(Z, -2.0, 2.0)
    hub_bonus = 0.5 * LAMBDA_HUB * np.sum((z_cap @ lam0_pred) * z_cap, axis=1)  # (M,)
    return -0.5 * maha_sq + hub_bonus[None, :]


def compute_sem_orth_scores(
    catalog: CatalogMatrix,
    indices: np.ndarray | None,
    text_orth_vec: np.ndarray | None,
) -> np.ndarray:
    """376D orthogonal CSLS-centered residual score S_sem^perp in [-2, +2]."""
    n = catalog.size if indices is None else len(indices)
    if text_orth_vec is None:
        return np.zeros(n, dtype=np.float64)
    E_p = catalog.E_perp if indices is None else catalog.E_perp[indices]
    r15 = catalog.r15_perp if indices is None else catalog.r15_perp[indices]
    cos = (E_p @ text_orth_vec.astype(np.float32)).astype(np.float64)
    return np.clip((2.0 * cos - r15) / TAU_ORTH, -2.0, 2.0)


def compute_core_utility_single(
    catalog: CatalogMatrix,
    mu: np.ndarray,
    sigma_u: np.ndarray,
    text_orth_vec: np.ndarray | None = None,
    gamma_sem: float = 0.0,
    prior_cov: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (U_core, llr_psych, d_m, s_sem_perp) across the entire CatalogMatrix."""
    llr, d_m = compute_llr_psych_single(catalog.Z, mu, sigma_u, prior_cov=prior_cov)
    s_sem = compute_sem_orth_scores(catalog, None, text_orth_vec)
    u_core = (llr / 8.0) + (gamma_sem * s_sem) + (QUALITY_WEIGHT * catalog.q_tilde)
    return u_core, llr, d_m, s_sem


def _counter_mood_target(mu: np.ndarray) -> tuple[np.ndarray, str, tuple[str, ...]]:
    """2-Regime Counter-Mood reflection (therapeutic_relief vs energizing_contrast)."""
    idx_light = AXIS_ORDER.index("atmosphere_light")
    idx_tension = AXIS_ORDER.index("tension_risk")
    idx_depth = AXIS_ORDER.index("emotional_depth")

    neg_mood = (-mu[idx_light]) + mu[idx_tension] + mu[idx_depth]
    target = mu.copy()

    if neg_mood >= 0.35:
        regime = "therapeutic_relief"
        flipped = ("atmosphere_light", "tension_risk", "emotional_depth")
        for ax in flipped:
            j = AXIS_ORDER.index(ax)
            reflected = -0.85 * mu[j]
            # Guarantee meaningful relief direction even if user is near 0 on one of the 3 axes
            desired_sign = 1.0 if ax == "atmosphere_light" else -1.0
            if reflected * desired_sign < 0.45:
                reflected = desired_sign * max(0.55, abs(reflected))
            target[j] = float(np.clip(reflected, -2.8, 2.8))
    else:
        regime = "energizing_contrast"
        flipped = ("patience_pacing", "tension_risk", "order_chaos")
        for ax in flipped:
            j = AXIS_ORDER.index(ax)
            reflected = -0.85 * mu[j]
            if abs(reflected) < 0.55:
                # Contrast away from current mild sign
                sign = -1.0 if mu[j] >= 0 else 1.0
                reflected = sign * 0.65
            target[j] = float(np.clip(reflected, -2.8, 2.8))

    return target, regime, flipped


def counter_mood_target_batch(
    means: np.ndarray,
    regime: str,
    flipped_axes: tuple[str, ...],
) -> np.ndarray:
    """Apply fixed-regime counter-mood reflection across B coalition means (for exact Shapley)."""
    targets = means.copy()
    for ax in flipped_axes:
        j = AXIS_ORDER.index(ax)
        reflected = -0.85 * means[:, j]
        if regime == "therapeutic_relief":
            desired_sign = 1.0 if ax == "atmosphere_light" else -1.0
            too_weak = (reflected * desired_sign) < 0.45
            reflected = np.where(too_weak, desired_sign * np.maximum(0.55, np.abs(reflected)), reflected)
        else:
            too_weak = np.abs(reflected) < 0.55
            sign = np.where(means[:, j] >= 0.0, -1.0, 1.0)
            reflected = np.where(too_weak, sign * 0.65, reflected)
        targets[:, j] = np.clip(reflected, -2.8, 2.8)
    return targets


def evaluate_window_utility_batch(
    catalog: CatalogMatrix,
    ctx: WindowScoringContext,
    item_positions: np.ndarray,
    means: np.ndarray,
    covs: np.ndarray,
    sem_active: np.ndarray,
    text_orth_vec: np.ndarray | None,
    gamma_sem_full: float,
) -> np.ndarray:
    """Evaluate exact window objective U_w(item | coalition, frozen peers, frozen barriers) -> (B, M).

    Used verbatim by Counterfactual Shapley XAI so the attribution objective is 100% identical to
    the selection objective (zero surrogate mismatch).
    """
    Z_sub = catalog.Z[item_positions]  # (M, 8)
    q_sub = catalog.q_tilde[item_positions]  # (M,)
    r_lcb_sub = catalog.r_lcb[item_positions]  # (M,)

    dpp_sub = dpp_marginal_gain(catalog, item_positions, ctx.peer_positions, ctx.lambda0)  # (M,)
    s_sem_sub = compute_sem_orth_scores(catalog, item_positions, text_orth_vec)  # (M,)
    gamma_b = np.where(sem_active, gamma_sem_full, 0.0)[:, None]  # (B, 1)

    prior_cov = np.linalg.inv(ctx.lambda0)

    if ctx.window_type == "core_match":
        llr = compute_llr_psych_batch(Z_sub, means, covs, prior_cov=prior_cov)
        return (llr / 8.0) + (gamma_b * s_sem_sub[None, :]) + (QUALITY_WEIGHT * q_sub[None, :])

    if ctx.window_type == "blindspot":
        llr = compute_llr_psych_batch(Z_sub, means, covs, prior_cov=prior_cov)
        k_gen_core = catalog.genre_vecs[item_positions] @ catalog.genre_vecs[ctx.core_pos]
        genre_surprise = 1.0 - k_gen_core
        barrier = BARRIER_SCALE * _softplus((ctx.tau_fixed - r_lcb_sub) / BARRIER_TEMP)
        return (
            (llr / 8.0)
            + (QUALITY_WEIGHT * q_sub[None, :])
            + (0.35 * genre_surprise[None, :])
            + (DPP_BETA * dpp_sub[None, :])
            - barrier[None, :]
        )

    if ctx.window_type == "hidden_gem":
        llr = compute_llr_psych_batch(Z_sub, means, covs, prior_cov=prior_cov)
        u_core = (llr / 8.0) + (gamma_b * s_sem_sub[None, :]) + (QUALITY_WEIGHT * q_sub[None, :])
        gem_sub = catalog.gem_bonus[item_positions]
        barrier = BARRIER_SCALE * _softplus((ctx.tau_fixed - r_lcb_sub) / BARRIER_TEMP)
        return u_core + (0.55 * gem_sub[None, :]) + (DPP_BETA * dpp_sub[None, :]) - barrier[None, :]

    if ctx.window_type == "counter_mood":
        c_means = counter_mood_target_batch(means, ctx.counter_regime, ctx.flipped_axes)
        llr = compute_llr_psych_batch(Z_sub, c_means, covs, prior_cov=prior_cov)
        barrier = BARRIER_SCALE * _softplus((ctx.tau_fixed - r_lcb_sub) / BARRIER_TEMP)
        # Smooth opposition reward relative to core_match on flipped axes (gamma_sem = 0)
        core_z = catalog.Z[ctx.core_pos]
        opp_count = np.zeros(len(item_positions), dtype=np.float64)
        for ax in ctx.flipped_axes:
            j = AXIS_ORDER.index(ax)
            opp_count += (Z_sub[:, j] * core_z[j] < -0.05).astype(np.float64)
        opp_barrier = BARRIER_SCALE * _softplus((2.0 - opp_count) / 0.25)
        return (
            (llr / 8.0)
            + (QUALITY_WEIGHT * q_sub[None, :])
            + (DPP_BETA * dpp_sub[None, :])
            - barrier[None, :]
            - opp_barrier[None, :]
        )

    llr = compute_llr_psych_batch(Z_sub, means, covs, prior_cov=prior_cov)
    return (llr / 8.0) + (QUALITY_WEIGHT * q_sub[None, :])


def calibrated_match_percent(u_core_val: float) -> int:
    """Display-only calibrated match percentage in [45, 98] (ALGORITHM_V2_SPEC §5.2)."""
    x = float(np.clip((u_core_val + 0.85) / 0.38, -20.0, 20.0))
    sig = 1.0 / (1.0 + math.exp(-x))
    return round(float(np.clip(42.0 + 57.0 * sig, 45.0, 98.0)))


def recommend_windows(
    candidates: list[dict[str, Any]] | CatalogMatrix,
    mood: MoodInferenceResult,
    exclude_title_ids: set[int] | None = None,
    *,
    artifacts: dict[str, Any] | None = None,
    return_context: bool = False,
) -> list[dict[str, Any]] | tuple[list[dict[str, Any]], CatalogMatrix, dict[str, WindowScoringContext]]:
    """Select 4 distinct strategic picks (core_match, blindspot, hidden_gem, counter_mood)
    using exact full-catalog scoring + strictly-PD Conditional DPP."""
    if isinstance(candidates, CatalogMatrix):
        catalog = candidates
    else:
        if not candidates:
            return ([], build_catalog_matrix([]), {}) if return_context else []
        catalog = build_catalog_matrix(candidates, artifacts=artifacts)

    if catalog.size == 0:
        return ([], catalog, {}) if return_context else []

    excluded = exclude_title_ids or set()
    avail_mask = np.array([int(tid) not in excluded for tid in catalog.ids], dtype=bool)
    avail_idx = np.where(avail_mask)[0]
    if avail_idx.size == 0:
        return ([], catalog, {}) if return_context else []

    lambda0 = np.linalg.inv(mood.prior_cov)
    lambda0 = 0.5 * (lambda0 + lambda0.T)

    # Full-catalog core utility in < 1 ms
    u_core_all, llr_all, dm_all, s_sem_all = compute_core_utility_single(
        catalog,
        mood.mean_vector,
        mood.cov_matrix,
        text_orth_vec=mood.text_orth_vec,
        gamma_sem=mood.gamma_sem,
        prior_cov=mood.prior_cov,
    )

    picked: list[tuple[str, int, float]] = []
    contexts: dict[str, WindowScoringContext] = {}
    used_pos: set[int] = set()
    peer_list: list[int] = []

    def _make_shortlist_and_rivals(scores_on_avail: np.ndarray, pool_idx: np.ndarray, chosen_pos: int) -> tuple[np.ndarray, np.ndarray]:
        order = np.argsort(-scores_on_avail)
        top_sl = pool_idx[order[: min(100, len(order))]]
        if chosen_pos not in top_sl:
            top_sl = np.concatenate([[chosen_pos], top_sl[:99]])
        rivals = top_sl[top_sl != chosen_pos][:10]
        return top_sl, rivals

    # --- 1. CORE MATCH (i_1) ---
    core_scores = u_core_all[avail_idx]
    core_local = int(np.argmax(core_scores))
    core_pos = int(avail_idx[core_local])
    core_sl, core_rivals = _make_shortlist_and_rivals(core_scores, avail_idx, core_pos)

    picked.append(("core_match", core_pos, float(core_scores[core_local])))
    contexts["core_match"] = WindowScoringContext(
        window_type="core_match",
        picked_pos=core_pos,
        peer_positions=(),
        shortlist_positions=core_sl,
        rival_positions=core_rivals,
        tau_fixed=0.0,
        counter_regime="",
        flipped_axes=(),
        core_pos=core_pos,
        lambda0=lambda0,
    )
    used_pos.add(core_pos)
    peer_list.append(core_pos)

    # --- 2. BLINDSPOT (i_2, A={i_1}, R_lcb >= 6.9 smooth barrier) ---
    rem_idx = np.array([i for i in avail_idx if i not in used_pos], dtype=np.int64)
    if rem_idx.size > 0:
        tau_blind = 6.90 if float(np.max(catalog.r_lcb[rem_idx])) >= 6.90 else float(np.percentile(catalog.r_lcb[rem_idx], 40))
        dpp_2 = dpp_marginal_gain(catalog, rem_idx, tuple(peer_list), lambda0)
        k_gen_core = catalog.genre_vecs[rem_idx] @ catalog.genre_vecs[core_pos]
        barrier_2 = BARRIER_SCALE * _softplus((tau_blind - catalog.r_lcb[rem_idx]) / BARRIER_TEMP)
        u2 = (llr_all[rem_idx] / 8.0) + (QUALITY_WEIGHT * catalog.q_tilde[rem_idx]) + (0.35 * (1.0 - k_gen_core)) + (DPP_BETA * dpp_2) - barrier_2

        b_local = int(np.argmax(u2))
        b_pos = int(rem_idx[b_local])
        b_sl, b_rivals = _make_shortlist_and_rivals(u2, rem_idx, b_pos)

        picked.append(("blindspot", b_pos, float(u2[b_local])))
        contexts["blindspot"] = WindowScoringContext(
            window_type="blindspot",
            picked_pos=b_pos,
            peer_positions=tuple(peer_list),
            shortlist_positions=b_sl,
            rival_positions=b_rivals,
            tau_fixed=tau_blind,
            counter_regime="",
            flipped_axes=(),
            core_pos=core_pos,
            lambda0=lambda0,
        )
        used_pos.add(b_pos)
        peer_list.append(b_pos)

    # --- 3. HIDDEN GEM (i_3, A={i_1, i_2}, Band-Pass centered at ln 1200, R_lcb >= 7.1 barrier) ---
    rem_idx = np.array([i for i in avail_idx if i not in used_pos], dtype=np.int64)
    if rem_idx.size > 0:
        tau_gem = 7.10 if float(np.max(catalog.r_lcb[rem_idx])) >= 7.10 else float(np.percentile(catalog.r_lcb[rem_idx], 50))
        dpp_3 = dpp_marginal_gain(catalog, rem_idx, tuple(peer_list), lambda0)
        barrier_3 = BARRIER_SCALE * _softplus((tau_gem - catalog.r_lcb[rem_idx]) / BARRIER_TEMP)
        u3 = u_core_all[rem_idx] + (0.55 * catalog.gem_bonus[rem_idx]) + (DPP_BETA * dpp_3) - barrier_3

        g_local = int(np.argmax(u3))
        g_pos = int(rem_idx[g_local])
        g_sl, g_rivals = _make_shortlist_and_rivals(u3, rem_idx, g_pos)

        picked.append(("hidden_gem", g_pos, float(u3[g_local])))
        contexts["hidden_gem"] = WindowScoringContext(
            window_type="hidden_gem",
            picked_pos=g_pos,
            peer_positions=tuple(peer_list),
            shortlist_positions=g_sl,
            rival_positions=g_rivals,
            tau_fixed=tau_gem,
            counter_regime="",
            flipped_axes=(),
            core_pos=core_pos,
            lambda0=lambda0,
        )
        used_pos.add(g_pos)
        peer_list.append(g_pos)

    # --- 4. COUNTER-MOOD (i_4, A={i_1, i_2, i_3}, 2-regime reflection, gamma_sem=0, >=2 flipped axes) ---
    rem_idx = np.array([i for i in avail_idx if i not in used_pos], dtype=np.int64)
    if rem_idx.size > 0:
        c_target, regime, flipped = _counter_mood_target(mood.mean_vector)
        tau_cnt = 7.00 if float(np.max(catalog.r_lcb[rem_idx])) >= 7.00 else float(np.percentile(catalog.r_lcb[rem_idx], 45))
        llr_c, _ = compute_llr_psych_single(catalog.Z[rem_idx], c_target, mood.cov_matrix, prior_cov=mood.prior_cov)
        dpp_4 = dpp_marginal_gain(catalog, rem_idx, tuple(peer_list), lambda0)
        barrier_4 = BARRIER_SCALE * _softplus((tau_cnt - catalog.r_lcb[rem_idx]) / BARRIER_TEMP)

        core_z = catalog.Z[core_pos]
        opp_count = np.zeros(rem_idx.size, dtype=np.float64)
        for ax in flipped:
            j = AXIS_ORDER.index(ax)
            opp_count += (catalog.Z[rem_idx, j] * core_z[j] < -0.05).astype(np.float64)
        opp_barrier = BARRIER_SCALE * _softplus((2.0 - opp_count) / 0.25)

        u4 = (llr_c / 8.0) + (QUALITY_WEIGHT * catalog.q_tilde[rem_idx]) + (DPP_BETA * dpp_4) - barrier_4 - opp_barrier

        c_local = int(np.argmax(u4))
        c_pos = int(rem_idx[c_local])
        c_sl, c_rivals = _make_shortlist_and_rivals(u4, rem_idx, c_pos)

        picked.append(("counter_mood", c_pos, float(u4[c_local])))
        contexts["counter_mood"] = WindowScoringContext(
            window_type="counter_mood",
            picked_pos=c_pos,
            peer_positions=tuple(peer_list),
            shortlist_positions=c_sl,
            rival_positions=c_rivals,
            tau_fixed=tau_cnt,
            counter_regime=regime,
            flipped_axes=flipped,
            core_pos=core_pos,
            lambda0=lambda0,
        )

    # Serialize clean API items (backward-compatible + additive trailer_youtube_key & v2 metrics)
    results: list[dict[str, Any]] = []
    for window_type, pos, win_score in picked:
        c = catalog.raw_rows[pos]
        u_c = float(u_core_all[pos])
        psych_sim = float(math.exp(-float(dm_all[pos] ** 2) / 20.0))
        sem_norm = float(np.clip(0.5 + 0.25 * float(s_sem_all[pos]), 0.0, 1.0))

        results.append(
            {
                "window_type": window_type,
                "match_percent": calibrated_match_percent(u_c),
                "window_score": round(win_score, 4),
                "metrics": {
                    "mahalanobis_distance": round(float(dm_all[pos]), 4),
                    "psych_similarity": round(psych_sim, 4),
                    "semantic_similarity": round(sem_norm, 4),
                    "u_core": round(u_c, 4),
                    "r_lcb": round(float(catalog.r_lcb[pos]), 4),
                    "gem_bonus": round(float(catalog.gem_bonus[pos]), 4),
                    "ips_weight": round(ips_popularity_weight(float(c.get("popularity") or 0.0)), 4),
                },
                "title": {
                    "id": int(c["id"]),
                    "tmdb_id": int(c["tmdb_id"]),
                    "media_type": c["media_type"],
                    "title": c["title"],
                    "original_language": c.get("original_language"),
                    "release_year": c.get("release_year"),
                    "runtime_minutes": c.get("runtime_minutes"),
                    "overview": c.get("overview"),
                    "genres": c.get("genres") or [],
                    "poster_path": c.get("poster_path"),
                    "poster_palette": c.get("poster_palette") or {},
                    "trailer_youtube_key": c.get("trailer_youtube_key"),
                    "watch_providers_tr": c.get("watch_providers_tr") or [],
                    "popularity": float(c.get("popularity") or 0.0),
                    "vote_average": float(c.get("vote_average") or 0.0),
                    "vote_count": int(c.get("vote_count") or 0),
                    "vibe_axes": c.get("vibe_axes") or {},
                },
            }
        )

    if return_context:
        return results, catalog, contexts
    return results
