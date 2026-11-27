"""Module 4: Multivariate 4PL Expected-Fisher IRT Latent Mood Inference (Algorithm v2).

Mathematical Formulation (ALGORITHM_V2_SPEC §4.1–§4.2)
------------------------------------------------------
- Unified coordinate space: Blom Rank-Gaussian Z = R^8 (standard normal catalog marginals).
- Correlated Gaussian prior: z ~ N(mu_0(h), Sigma_0), where Sigma_0 = 0.65 * R_cat + 0.35 * I_8
  (condition number <= 4.0) and weak circadian offset ||mu_0(h)||_inf <= 0.15.
- Three unit-consistent observation likelihoods (skipping bitwise Null-Players with r=0 or eps=0.50):
    1. binary_4pl:      L(eta) = eps + (1 - 2*eps) * sigmoid(eta),  eta = c * (alpha * a^T z - b)
    2. multinomial_4pl: P_m(z) = eps/4 + (1 - eps) * softmax_m(alpha * A z)
    3. continuous_t:    Student-t (nu = 4) IRLS on a^T z with scale sigma^2
- 4-step damped Expected-Fisher (Gauss-Newton) IRLS solver guarantees strictly SPD Hessian H(z) > 0,
  proper Bayesian posterior (alpha_prior = 1.0, zero double de-shrinking), and supports batched
  (B, 8, 8) coalition solves for exact Antithetic Permutation Shapley XAI in ~1 ms.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from app.engine.telemetry import DecodedObservation, decode_session_signals
from pipeline.embedder import AXIS_ORDER, load_v2_artifacts

# Legacy constants retained for backward compatibility with existing unit tests
REFERENCE_LATENCY_MS: dict[str, float] = {
    "reflex_pair": 1200.0,
    "visual_quad": 2400.0,
    "minigame": 3600.0,
    "fill_blank": 6500.0,
}

BASE_NOISE_VARIANCE: dict[str, float] = {
    "minigame": 0.20,
    "fill_blank": 0.24,
    "visual_quad": 0.28,
    "reflex_pair": 0.34,
}

STUDENT_T_NU = 4.0
MAX_Z_CLIP = 3.2


@dataclass(frozen=True)
class AxisPosterior:
    axis_id: str
    mean: float  # unbounded Blom N(0,1) posterior mean (used by v2 math)
    variance: float
    precision: float
    entropy: float
    confidence: float
    conflict_variance: float
    conflict_detected: bool
    observation_count: int

    def to_dict(self) -> dict[str, Any]:
        # UI bars expect [-1, 1] display scale via tanh(z / 2); z_mean preserves exact Blom value
        return {
            "mean": round(math.tanh(self.mean / 2.0), 4),
            "z_mean": round(self.mean, 4),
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
    mean_vector: np.ndarray  # shape (8,) in Blom R^8
    variance_vector: np.ndarray  # shape (8,) diagonal of Sigma_u
    precision_vector: np.ndarray  # shape (8,)
    cov_matrix: np.ndarray  # shape (8, 8) SPD Sigma_u
    prior_cov: np.ndarray  # shape (8, 8) SPD Sigma_0
    prior_mean: np.ndarray  # shape (8,) mu_0(h)
    info_gain: float  # I_u = 0.5 * ln(det(Sigma_0) / det(Sigma_u))
    total_entropy: float
    mean_confidence: float
    mood_embedding: np.ndarray  # shape (384,) on-manifold ridge query (Tier-2 fallback & DB storage)
    enriched_signals: list[dict[str, Any]]
    observations: tuple[DecodedObservation, ...]
    text_orth_vec: np.ndarray | None  # 376D V^perp residual unit vector
    rho_text: float
    gamma_sem: float
    tau_text: float
    tau_struct: float


def compute_observation_precision(
    prompt_type: str,
    latency_ms: int,
    change_count: int = 0,
    prompt_weight: float = 1.0,
) -> float:
    """Drift-Diffusion psychometric precision tau_k = w_k / sigma_k^2 (kept for API compatibility)."""
    sigma_base = BASE_NOISE_VARIANCE.get(prompt_type, 0.30)
    t_ref = REFERENCE_LATENCY_MS.get(prompt_type, 2500.0)
    t_safe = max(150.0, float(latency_ms))
    slow_penalty = 0.55 * max(0.0, math.log(t_safe / t_ref))
    rush_penalty = 0.25 if t_safe < 220.0 else 0.0
    hesitation_penalty = 0.38 * max(0, int(change_count))
    sigma_sq = sigma_base * (1.0 + slow_penalty + rush_penalty + hesitation_penalty)
    return float(max(0.05, prompt_weight) / max(sigma_sq, 1e-4))


def build_correlated_prior(
    local_hour: int,
    r_cat: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (mu_0(h), Sigma_0, Lambda_0) with Sigma_0 = 0.65 * R_cat + 0.35 * I_8."""
    d = len(AXIS_ORDER)
    mu0 = np.zeros(d, dtype=np.float64)
    if local_hour >= 22 or local_hour <= 4:
        mu0[AXIS_ORDER.index("atmosphere_light")] = -0.14
        mu0[AXIS_ORDER.index("social_warmth")] = -0.08
        mu0[AXIS_ORDER.index("patience_pacing")] = -0.06
    elif 9 <= local_hour <= 17:
        mu0[AXIS_ORDER.index("atmosphere_light")] = 0.09
        mu0[AXIS_ORDER.index("patience_pacing")] = 0.07

    if r_cat is not None and r_cat.shape == (d, d):
        r_sym = 0.5 * (r_cat.astype(np.float64) + r_cat.astype(np.float64).T)
        np.fill_diagonal(r_sym, 1.0)
        sigma0 = 0.65 * r_sym + 0.35 * np.eye(d, dtype=np.float64)
        # Ensure condition number <= 4.0 via mild eigenvalue floor if needed
        eigvals, eigvecs = np.linalg.eigh(sigma0)
        max_eig = float(np.max(eigvals))
        min_floor = max(0.25, max_eig / 4.0)
        eigvals = np.maximum(eigvals, min_floor)
        sigma0 = (eigvecs * eigvals[None, :]) @ eigvecs.T
        sigma0 = 0.5 * (sigma0 + sigma0.T)
    else:
        sigma0 = np.eye(d, dtype=np.float64)

    lambda0 = np.linalg.inv(sigma0)
    lambda0 = 0.5 * (lambda0 + lambda0.T)
    return mu0, sigma0, lambda0


def _sigmoid_arr(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _softmax_batch(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    ex = np.exp(np.clip(shifted, -40.0, 40.0))
    return ex / np.maximum(np.sum(ex, axis=-1, keepdims=True), 1e-12)


def _compute_axis_conflict_variance(observations: tuple[DecodedObservation, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-axis empirical conflict variance & observation count across active observations."""
    d = len(AXIS_ORDER)
    obs_by_axis: list[list[tuple[float, float]]] = [[] for _ in range(d)]

    for obs in observations:
        if obs.is_null_player or obs.weight <= 0.0 or obs.epsilon >= 0.499:
            continue
        w = max(0.05, obs.weight * max(obs.reliability, 0.1))
        for axis_id, y_val in obs.axis_summary.items():
            idx = AXIS_ORDER.index(axis_id)
            obs_by_axis[idx].append((float(y_val), w))

    conflict_var = np.zeros(d, dtype=np.float64)
    counts = np.zeros(d, dtype=np.int32)
    for j in range(d):
        items = obs_by_axis[j]
        counts[j] = len(items)
        if len(items) >= 2:
            w_sum = sum(w for _, w in items)
            if w_sum > 0:
                mean_y = sum(y * w for y, w in items) / w_sum
                conflict_var[j] = sum(w * ((y - mean_y) ** 2) for y, w in items) / w_sum
    return conflict_var, counts


def solve_map_batched(
    observations: tuple[DecodedObservation, ...],
    coalition_mask: np.ndarray,
    mu0: np.ndarray,
    lambda0: np.ndarray,
    n_steps: int = 5,
    apply_conflict_inflation: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Batched (B, 8, 8) Damped Expected-Fisher IRLS MAP solver for Shapley coalitions & single runs.

    Parameters
    ----------
    observations : tuple[DecodedObservation, ...]
        Pre-frozen session observations (length M).
    coalition_mask : np.ndarray
        Boolean/float mask of shape (B, M) indicating which observations are active in each coalition.
    mu0 : np.ndarray, shape (8,)
    lambda0 : np.ndarray, shape (8, 8)

    Returns
    -------
    means : np.ndarray, shape (B, 8)
    covs  : np.ndarray, shape (B, 8, 8)  (strictly SPD)
    """
    mask = np.asarray(coalition_mask, dtype=np.float64)
    if mask.ndim == 1:
        mask = mask[None, :]
    b_size = mask.shape[0]
    d = len(AXIS_ORDER)

    # Filter out bitwise Null-Players once up front (exact 0 gradient, 0 Fisher)
    bin_obs: list[tuple[int, DecodedObservation]] = []
    mul_obs: list[tuple[int, DecodedObservation]] = []
    con_obs: list[tuple[int, DecodedObservation]] = []

    for m_idx, obs in enumerate(observations):
        if obs.is_null_player or obs.weight <= 0.0:
            continue
        if obs.obs_kind == "binary_4pl":
            if obs.epsilon >= 0.499999:
                continue
            bin_obs.append((m_idx, obs))
        elif obs.obs_kind == "multinomial_4pl":
            if obs.epsilon >= 0.999999:
                continue
            mul_obs.append((m_idx, obs))
        elif obs.obs_kind == "continuous_t":
            con_obs.append((m_idx, obs))

    # Pre-stack observation arrays for vectorized BLAS across B coalitions
    if bin_obs:
        bin_idx = np.array([i for i, _ in bin_obs], dtype=np.int32)
        bin_A = np.vstack([o.a for _, o in bin_obs])  # (Mb, 8)
        bin_c = np.array([o.choice for _, o in bin_obs], dtype=np.float64)
        bin_alpha = np.array([o.alpha for _, o in bin_obs], dtype=np.float64)
        bin_b = np.array([o.b for _, o in bin_obs], dtype=np.float64)
        bin_eps = np.array([o.epsilon for _, o in bin_obs], dtype=np.float64)
        bin_w = np.array([o.weight for _, o in bin_obs], dtype=np.float64)
        bin_mask = mask[:, bin_idx] * bin_w[None, :]  # (B, Mb)
        bin_ca = (bin_c * bin_alpha)[None, :]  # (1, Mb)
        bin_1m2e = (1.0 - 2.0 * bin_eps)[None, :]  # (1, Mb)
        bin_AA = bin_A[:, :, None] * bin_A[:, None, :]  # (Mb, 8, 8)

    if mul_obs:
        mul_idx = np.array([i for i, _ in mul_obs], dtype=np.int32)
        mul_A = np.stack([o.a for _, o in mul_obs], axis=0)  # (Mm, 4, 8)
        mul_c = np.array([o.choice for _, o in mul_obs], dtype=np.int32)
        mul_alpha = np.array([o.alpha for _, o in mul_obs], dtype=np.float64)
        mul_eps = np.array([o.epsilon for _, o in mul_obs], dtype=np.float64)
        mul_w = np.array([o.weight for _, o in mul_obs], dtype=np.float64)
        mul_mask = mask[:, mul_idx] * mul_w[None, :]  # (B, Mm)

    if con_obs:
        con_idx = np.array([i for i, _ in con_obs], dtype=np.int32)
        con_A = np.vstack([o.a for _, o in con_obs])  # (Mc, 8)
        con_y = np.array([o.y for _, o in con_obs], dtype=np.float64)
        con_sig2 = np.maximum(np.array([o.sigma_sq for _, o in con_obs], dtype=np.float64), 1e-4)
        con_w = np.array([o.weight for _, o in con_obs], dtype=np.float64)
        con_mask = mask[:, con_idx] * con_w[None, :]  # (B, Mc)
        con_AA = con_A[:, :, None] * con_A[:, None, :]  # (Mc, 8, 8)

    z = np.broadcast_to(mu0[None, :], (b_size, d)).copy()
    eye_d = np.eye(d, dtype=np.float64)[None, :, :]
    H = np.broadcast_to(lambda0[None, :, :], (b_size, d, d)).copy()

    for _step in range(n_steps):
        # Prior gradient & Expected-Fisher Hessian
        grad = -((z - mu0[None, :]) @ lambda0.T)  # (B, 8)
        H = np.broadcast_to(lambda0[None, :, :], (b_size, d, d)).copy()

        # 1. Binary 4PL observations
        if bin_obs:
            # eta: (B, Mb)
            eta = bin_c[None, :] * (bin_alpha[None, :] * (z @ bin_A.T) - bin_b[None, :])
            s = _sigmoid_arr(eta)
            s1ms = s * (1.0 - s)
            L = np.clip(bin_eps[None, :] + bin_1m2e * s, 1e-7, 1.0 - 1e-7)

            g_eta = bin_mask * bin_ca * (bin_1m2e * s1ms / L)  # (B, Mb)
            grad += g_eta @ bin_A

            info_eta = (bin_1m2e ** 2) * (s1ms ** 2) / (L * (1.0 - L))
            h_coeff = bin_mask * (bin_alpha[None, :] ** 2) * info_eta  # (B, Mb)
            H += np.einsum("bm,mij->bij", h_coeff, bin_AA)

        # 2. Multinomial 4PL observations (visual_quad with 4 option vectors)
        if mul_obs:
            for k_m in range(len(mul_obs)):
                wk = mul_mask[:, k_m]  # (B,)
                if not np.any(wk > 0.0):
                    continue
                Ak = mul_A[k_m]  # (4, 8)
                ak = mul_alpha[k_m]
                ek = mul_eps[k_m]
                ck = mul_c[k_m]
                logits = ak * (z @ Ak.T)  # (B, 4)
                q = _softmax_batch(logits)  # (B, 4)
                P = np.clip(0.25 * ek + (1.0 - ek) * q, 1e-7, 1.0)  # (B, 4)

                # Gradient wrt z: w * alpha * ((1-e)*q_c / P_c) * (a_c - sum_m q_m a_m)
                coeff_g = wk * ak * ((1.0 - ek) * q[:, ck] / P[:, ck])  # (B,)
                mean_a = q @ Ak  # (B, 8)
                grad += coeff_g[:, None] * (Ak[ck][None, :] - mean_a)

                # Expected Fisher: w * alpha^2 * (1-e)^2 * sum_m (q_m^2 / P_m) (a_m - mean_a)(a_m - mean_a)^T
                diff_a = Ak[None, :, :] - mean_a[:, None, :]  # (B, 4, 8)
                w_m = ((1.0 - ek) ** 2) * (q ** 2) / P  # (B, 4)
                coeff_h = (wk * (ak ** 2))[:, None] * w_m  # (B, 4)
                H += np.einsum("bm,bmi,bmj->bij", coeff_h, diff_a, diff_a)

        # 3. Continuous Student-t (nu=4) IRLS observations
        if con_obs:
            resid = con_y[None, :] - (z @ con_A.T)  # (B, Mc)
            wt = (STUDENT_T_NU + 1.0) / (STUDENT_T_NU + (resid ** 2) / con_sig2[None, :])
            eff_prec = con_mask * wt / con_sig2[None, :]  # (B, Mc)
            grad += (eff_prec * resid) @ con_A
            H += np.einsum("bm,mij->bij", eff_prec, con_AA)

        # Strictly SPD Levenberg damping
        H_reg = H + 1e-6 * eye_d
        delta = np.linalg.solve(H_reg, grad[:, :, None])[:, :, 0]

        # Trust-region step norm cap so damped Gauss-Newton never overshoots
        step_norms = np.linalg.norm(delta, axis=1, keepdims=True)
        scale = np.minimum(1.0, 1.25 / np.maximum(step_norms, 1e-8))
        z = np.clip(z + scale * delta, -MAX_Z_CLIP, MAX_Z_CLIP)

        if float(np.max(step_norms)) < 1e-5:
            break

    # Final Expected-Fisher Hessian at MAP estimate z
    H_final = np.broadcast_to(lambda0[None, :, :], (b_size, d, d)).copy()
    if bin_obs:
        eta = bin_c[None, :] * (bin_alpha[None, :] * (z @ bin_A.T) - bin_b[None, :])
        s = _sigmoid_arr(eta)
        s1ms = s * (1.0 - s)
        L = np.clip(bin_eps[None, :] + bin_1m2e * s, 1e-7, 1.0 - 1e-7)
        info_eta = (bin_1m2e ** 2) * (s1ms ** 2) / (L * (1.0 - L))
        h_coeff = bin_mask * (bin_alpha[None, :] ** 2) * info_eta
        H_final += np.einsum("bm,mij->bij", h_coeff, bin_AA)
    if mul_obs:
        for k_m in range(len(mul_obs)):
            wk = mul_mask[:, k_m]
            if not np.any(wk > 0.0):
                continue
            Ak = mul_A[k_m]
            ak = mul_alpha[k_m]
            ek = mul_eps[k_m]
            q = _softmax_batch(ak * (z @ Ak.T))
            P = np.clip(0.25 * ek + (1.0 - ek) * q, 1e-7, 1.0)
            mean_a = q @ Ak
            diff_a = Ak[None, :, :] - mean_a[:, None, :]
            coeff_h = (wk * (ak ** 2))[:, None] * (((1.0 - ek) ** 2) * (q ** 2) / P)
            H_final += np.einsum("bm,bmi,bmj->bij", coeff_h, diff_a, diff_a)
    if con_obs:
        resid = con_y[None, :] - (z @ con_A.T)
        wt = (STUDENT_T_NU + 1.0) / (STUDENT_T_NU + (resid ** 2) / con_sig2[None, :])
        eff_prec = con_mask * wt / con_sig2[None, :]
        H_final += np.einsum("bm,mij->bij", eff_prec, con_AA)

    H_final = 0.5 * (H_final + np.swapaxes(H_final, -1, -2)) + 1e-6 * eye_d
    covs = np.linalg.inv(H_final)
    covs = 0.5 * (covs + np.swapaxes(covs, -1, -2))

    if apply_conflict_inflation and b_size == 1:
        c_var, _ = _compute_axis_conflict_variance(observations)
        if np.any(c_var > 0.0):
            covs[0] += np.diag(0.35 * c_var)

    return z, covs


def _synthesize_ridge_embedding(
    mean_vec: np.ndarray,
    artifacts: dict[str, Any] | None,
    anchor_vectors: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
) -> np.ndarray:
    """On-manifold 384D ridge projection (for Tier-2 pgvector fallback & DB storage)."""
    if artifacts is not None and "W_ridge" in artifacts:
        W_ridge = np.asarray(artifacts["W_ridge"], dtype=np.float32)  # (384, 8)
        q = W_ridge @ mean_vec.astype(np.float32)
        nrm = float(np.linalg.norm(q))
        if nrm > 1e-8:
            return q / nrm
        # Near-origin fallback: first column of V_poles
        v0 = np.asarray(artifacts["V_poles"][:, 0], dtype=np.float32)
        return v0 / max(float(np.linalg.norm(v0)), 1e-8)

    if anchor_vectors:
        syn = np.zeros(384, dtype=np.float32)
        for idx, axis_id in enumerate(AXIS_ORDER):
            if axis_id in anchor_vectors:
                pos_v, neg_v = anchor_vectors[axis_id]
                syn += float(mean_vec[idx]) * (pos_v - neg_v)
        nrm = float(np.linalg.norm(syn))
        if nrm > 1e-8:
            return syn / nrm
        first_pos = next(iter(anchor_vectors.values()))[0]
        return first_pos / max(float(np.linalg.norm(first_pos)), 1e-8)

    vec = np.zeros(384, dtype=np.float32)
    vec[0] = 1.0
    return vec


def infer_latent_mood(
    signals: list[dict[str, Any]],
    local_hour: int = 21,
    anchor_vectors: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    embed_fn: Callable[[list[str]], np.ndarray] | None = None,
    artifacts: dict[str, Any] | None = None,
    check_tokenizer: bool = True,
) -> MoodInferenceResult:
    """Run Algorithm v2 Multivariate 4PL Expected-Fisher IRT Latent Mood Inference."""
    if artifacts is None:
        try:
            artifacts = load_v2_artifacts()
        except FileNotFoundError:
            artifacts = None

    r_cat = np.asarray(artifacts["R_cat"], dtype=np.float64) if (artifacts and "R_cat" in artifacts) else None
    mu0, sigma0, lambda0 = build_correlated_prior(local_hour, r_cat=r_cat)

    # Pre-freeze all signals into immutable DecodedObservation tuples
    observations, text_results = decode_session_signals(
        signals,
        artifacts=artifacts,
        embed_fn=embed_fn,
        check_tokenizer=check_tokenizer,
    )

    # Full-session MAP solve (B=1)
    full_mask = np.ones((1, len(observations)), dtype=np.float64)
    means, covs = solve_map_batched(
        observations,
        full_mask,
        mu0,
        lambda0,
        n_steps=5,
        apply_conflict_inflation=True,
    )
    mean_arr = means[0]
    cov_mat = covs[0]

    # Information gain I_u = 0.5 * ln(det(Sigma_0) / det(Sigma_u))
    _s0, logdet0 = np.linalg.slogdet(sigma0)
    _su, logdetu = np.linalg.slogdet(cov_mat)
    info_gain = max(0.0, float(0.5 * (logdet0 - logdetu)))

    conflict_vars, obs_counts = _compute_axis_conflict_variance(observations)

    # Aggregate 376D orthogonal text residual (if any non-abstained free_text passed FWER)
    active_text = [tr for tr in text_results if not tr.abstained and tr.residual_vec_orth is not None]
    if active_text:
        weighted = sum(tr.rho_text * tr.residual_vec_orth for tr in active_text)
        w_norm = float(np.linalg.norm(weighted))
        text_orth_vec = (weighted / w_norm).astype(np.float32) if w_norm > 1e-6 else None
        rho_text = float(np.clip(max(tr.rho_text for tr in active_text), 0.0, 1.0))
    else:
        text_orth_vec = None
        rho_text = 0.0

    # Precision budget split tau_text vs tau_struct for gamma_sem cap (ALGORITHM_V2_SPEC §5.2)
    tau_text = 0.0
    tau_struct = 0.0
    for obs in observations:
        if obs.is_null_player or obs.weight <= 0.0:
            continue
        if obs.prompt_type == "fill_blank" and obs.obs_kind == "continuous_t":
            tau_text += obs.weight / max(obs.sigma_sq, 1e-4)
        else:
            # Approximate Fisher contribution
            if obs.obs_kind == "continuous_t":
                tau_struct += obs.weight / max(obs.sigma_sq, 1e-4)
            else:
                tau_struct += obs.weight * max(0.0, 1.0 - 2.0 * obs.epsilon) ** 2 * 0.40

    if text_orth_vec is not None and rho_text > 0.0 and tau_text > 0.0:
        gamma_sem = float(min(0.18, 0.18 * rho_text, tau_text / max(tau_text + tau_struct, 1e-6)))
    else:
        gamma_sem = 0.0

    # Build per-axis posterior summary objects
    axes_out: dict[str, AxisPosterior] = {}
    var_arr = np.diag(cov_mat).astype(np.float64)
    prec_arr = 1.0 / np.maximum(var_arr, 1e-4)

    for i, axis_id in enumerate(AXIS_ORDER):
        post_var = float(max(var_arr[i], 1e-4))
        prior_v = float(max(sigma0[i, i], 1e-4))
        eff_prec = float(1.0 / post_var)
        entropy = float(0.5 * math.log(2.0 * math.pi * math.e * post_var))
        confidence = float(np.clip(1.0 - (post_var / (prior_v + 0.15)), 0.05, 0.99))
        c_var = float(conflict_vars[i])
        conflict_detected = bool(int(obs_counts[i]) >= 2 and c_var >= 0.32)

        axes_out[axis_id] = AxisPosterior(
            axis_id=axis_id,
            mean=float(mean_arr[i]),
            variance=post_var,
            precision=eff_prec,
            entropy=entropy,
            confidence=confidence,
            conflict_variance=c_var,
            conflict_detected=conflict_detected,
            observation_count=int(obs_counts[i]),
        )

    # Enriched signals list (backward compatible with v1 storage/debugging)
    enriched_signals: list[dict[str, Any]] = []
    for idx, sig in enumerate(signals):
        sig_obs = [o for o in observations if o.signal_index == idx]
        merged_delta: dict[str, float] = {}
        for o in sig_obs:
            if not o.is_null_player:
                for ax, v in o.axis_summary.items():
                    merged_delta[ax] = v
        avg_rel = float(np.mean([o.reliability for o in sig_obs])) if sig_obs else 0.0
        enriched_signals.append(
            {
                **sig,
                "axis_delta": merged_delta,
                "reliability": round(avg_rel, 4),
                "is_null_player": all(o.is_null_player for o in sig_obs) if sig_obs else True,
            }
        )

    mood_embedding = _synthesize_ridge_embedding(mean_arr, artifacts, anchor_vectors)
    total_entropy = float(sum(a.entropy for a in axes_out.values()))
    mean_confidence = float(np.mean([a.confidence for a in axes_out.values()]))

    return MoodInferenceResult(
        axes=axes_out,
        mean_vector=mean_arr,
        variance_vector=var_arr,
        precision_vector=prec_arr,
        cov_matrix=cov_mat,
        prior_cov=sigma0,
        prior_mean=mu0,
        info_gain=round(info_gain, 4),
        total_entropy=round(total_entropy, 4),
        mean_confidence=round(mean_confidence, 4),
        mood_embedding=mood_embedding,
        enriched_signals=enriched_signals,
        observations=observations,
        text_orth_vec=text_orth_vec,
        rho_text=round(rho_text, 4),
        gamma_sem=round(gamma_sem, 4),
        tau_text=round(tau_text, 4),
        tau_struct=round(tau_struct, 4),
    )
