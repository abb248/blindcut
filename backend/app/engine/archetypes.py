"""Module 4.3: Non-Collapsing Catalog-Grounded Archetype Geometry (M=12 Spherical Prototypes + 13th Liminal).

Fixes v1 P0-2 ("Dengeli Kaşif" collapse across 3/3 live runs):
- Uses M=12 Balanced Spherical k-Means prototypes on S^7 fitted directly on the Blom Rank-Gaussian catalog.
- Assigns each prototype deterministically to a unique Turkish cinematic archetype name & tagline.
- 13th liminal archetype ("Araftaki Kaşif") triggers strictly via Wald origin gate (chi2_origin < tau_lim)
  OR ||mu_u||_{W_u} < 0.15 (2 AM 0/0 NaN guard), calibrated for <= 8% liminal rate.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from app.engine.bayesian import MoodInferenceResult
from pipeline.embedder import AXIS_ORDER, load_v2_artifacts

# 12 canonical semantic anchor archetypes (unique Turkish names + taglines + semantic reference directions)
# Each of the 12 catalog-fitted spherical prototypes is matched 1-to-1 (greedy bipartite max-cosine)
# to these 12 distinct Turkish cinematic personas so every cluster gets its truest human name with 0 duplicates.
ARCHETYPE_CATALOG: list[dict[str, Any]] = [
    {
        "id": "gece_labirenti",
        "name": "Gece Labirenti Çözücüsü",
        "tagline": "Yüzeydeki cevaba değil, gölgedeki detaya ve gizli ipuçlarına bakıyorsun.",
        "ref": {"atmosphere_light": -0.7, "cognitive_mystery": 0.8, "tension_risk": 0.4},
    },
    {
        "id": "bicak_sirti_kinetigi",
        "name": "Bıçak Sırtı Kinetiği",
        "tagline": "Beklemeye tahammülün yok — ilk dakikadan nabız ve gerilim yükselsin istiyorsun.",
        "ref": {"patience_pacing": 0.8, "tension_risk": 0.8, "atmosphere_light": -0.3},
    },
    {
        "id": "agir_cekim_melankoli",
        "name": "Ağır Çekim Melankoli",
        "tagline": "Gürültüden uzak, içine işleyen, sessizliğiyle büyüleyen bir hikâye arıyorsun.",
        "ref": {"patience_pacing": -0.8, "emotional_depth": 0.8, "social_warmth": -0.4},
    },
    {
        "id": "surreal_kacis",
        "name": "Sürreal Kaçış Yolcusu",
        "tagline": "Klasik kalıplar bu gece dar geliyor; tuhaf, özgün ve gerçek dışı bir evren lazım.",
        "ref": {"order_chaos": 0.8, "escapism_realism": 0.8, "cognitive_mystery": 0.3},
    },
    {
        "id": "sicak_diyalog_avcisi",
        "name": "Sıcak Diyalog Avcısı",
        "tagline": "İyi yazılmış karakterler, zeki atışmalar ve yüz güldüren bir ekip enerjisi.",
        "ref": {"social_warmth": 0.8, "atmosphere_light": 0.6, "emotional_depth": -0.6},
    },
    {
        "id": "kozmik_hayalperest",
        "name": "Kozmik Hayalperest",
        "tagline": "Ayakların bu gece yerden kesilmek istiyor; büyük dünyalar ve görkemli keşifler.",
        "ref": {"escapism_realism": 0.9, "atmosphere_light": 0.4, "patience_pacing": 0.4},
    },
    {
        "id": "hakikat_gozlemcisi",
        "name": "Hakikat Gözlemcisi",
        "tagline": "Süssüz, abartısız, gerçek insanların gerçek kırılma anlarını izlemek istiyorsun.",
        "ref": {"escapism_realism": -0.8, "emotional_depth": 0.6, "order_chaos": -0.5},
    },
    {
        "id": "simetri_mimari",
        "name": "Simetri Mimarı",
        "tagline": "Her karesi ölçülü, disiplinli, zekice kurulmuş kusursuz bir anlatı peşindesin.",
        "ref": {"order_chaos": -0.8, "cognitive_mystery": 0.5, "patience_pacing": -0.3},
    },
    {
        "id": "gunisigi_seruvenci",
        "name": "Günışığı Serüvencisi",
        "tagline": "Ferah, hareketli, ağır kasvetten uzak ama seni hemen içine çeken bir yolculuk.",
        "ref": {"atmosphere_light": 0.8, "patience_pacing": 0.6, "tension_risk": -0.5},
    },
    {
        "id": "gece_yalnizi",
        "name": "Gece Yalnızı",
        "tagline": "Kalabalıktan sıyrılıp tek bir karakterin zihninde karanlık bir yürüyüşe çıkmak.",
        "ref": {"social_warmth": -0.8, "atmosphere_light": -0.6, "tension_risk": 0.3},
    },
    {
        "id": "kaos_ironisti",
        "name": "Kaos İronisti",
        "tagline": "Ciddiyeti kıran, aykırı, şaşırtıcı ve kara mizahla parlayan bir enerji.",
        "ref": {"order_chaos": 0.8, "emotional_depth": -0.6, "tension_risk": 0.3},
    },
    {
        "id": "dingin_siginak",
        "name": "Dingin Sığınak",
        "tagline": "Gerilimi kapıda bırakıp sıcak, güvenli ve nefes aldıran bir sinema anı.",
        "ref": {"tension_risk": -0.8, "social_warmth": 0.5, "patience_pacing": -0.5},
    },
]

LIMINAL_ARCHETYPE = {
    "id": "araftaki_kasif",
    "name": "Araftaki Kaşif",
    "tagline": "Tek bir kutba çekilmeden iki ayrı duygunun eşiğinde, açık fikirli bir keşif anındasın.",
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
    """Deterministically assign 12 fitted catalog centroids 1-to-1 to the 12 unique Turkish personas."""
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
    """Assign 1 of 12 catalog-grounded archetypes (or 13th liminal 'Araftaki Kaşif') via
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
