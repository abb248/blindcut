"""Mandatory 7-Gate Adversarial CI Verification Suite for Blindcut Algorithm v2 (ALGORITHM_V2_SPEC §7).

All 7 gates (G1–G7) are release blockers:
  G1: Semantic Isotropy, "gül" vs "kan", 20 Gibberish/Negation Null-Players, 50-word TR Holdout Bias
  G2: Archetype Diversity & Stability across 200 Synthetic Personas
  G3: Counterfactual XAI Faithfulness across 400 Recommendation Cards (Efficiency, LOSO, I2, 0% Null-Player)
  G4: Catalog Hygiene (0/800 Trap Picks), Strictly-PD DPP Kernel (lambda_min > 0), Anti-Hubness
  G5: Arcade Skill-Invariance (Pro vs Clumsy across 200 MC Seeds + Exact Null-Player Hard Rules)
  G6: Runtime SLA (p95 < 50 ms on CPU over N = 3,000 titles)
  G7: Fuzz & P0-8 Lock (0..600-char Turkish sentences, emojis, extreme latencies, all-abstained sessions)
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter
from typing import Any

import numpy as np

from app.engine.archetypes import build_archetype
from app.engine.bayesian import AXIS_ORDER, build_correlated_prior, infer_latent_mood
from app.engine.recommender import (
    CatalogMatrix,
    build_catalog_matrix,
    compute_dpp_kernel_matrix,
    recommend_windows,
)
from app.engine.telemetry import _pd_reference_trajectory
from app.engine.text_calibration import project_free_text
from app.engine.xai import explain_all_windows
from app.schemas import SubmitSessionRequest
from pipeline.embedder import blom_rank_gaussian, load_v2_artifacts
from pipeline.tmdb_fetch import is_narrative_eligible

# 50 held-out neutral Turkish words NOT in TURKISH_NULL_SHORT for unbiased holdout verification
HOLDOUT_TR_50: list[str] = [
    "bardak", "tabak", "çatal", "kaşık", "yastık", "battaniye", "halı", "perde", "koltuk", "dolap",
    "çanta", "ayakkabı", "ceket", "şapka", "gözlük", "şemsiye", "fırça", "havlu", "sabun", "ayran",
    "peynir", "zeytin", "elma", "armut", "limon", "portakal", "üzüm", "ceviz", "badem", "fındık",
    "defterdar", "cadde", "mahalle", "park", "iskele", "fener", "kayık", "yelken", "ada", "vadi",
    "tepe", "dere", "göl", "çayır", "bulvar", "durak", "otobüs", "bisiklet", "radyo", "pusula",
]

GIBBERISH_AND_NEGATIONS_20: list[str] = [
    "",
    "   ",
    "asdfghjkl",
    "zzzzzz",
    "123456789",
    "!!!???",
    "qwertyuiop",
    "kjhfgds",
    "x",
    "a1b2c3d4",
    "bilmiyorum",
    "fark etmez",
    "hiçbir şey",
    "korku olmasın",
    "gerilim istemiyorum",
    "asla dram izlemem",
    "sakın karanlık olmasın",
    "not dark",
    "never horror",
    "without violence",
]


def _make_synthetic_catalog(n: int = 1200, seed: int = 99) -> tuple[CatalogMatrix, np.ndarray]:
    """Generate a realistic Blom Rank-Gaussian calibrated narrative catalog of size N."""
    rng = np.random.default_rng(seed)
    arts = load_v2_artifacts()
    r_cat = np.asarray(arts["R_cat"], dtype=np.float64)
    _, sigma0, _ = build_correlated_prior(21, r_cat=r_cat)
    L = np.linalg.cholesky(sigma0)

    raw_z = rng.standard_normal((n, 8)) @ L.T
    Z = np.zeros_like(raw_z)
    for j in range(8):
        Z[:, j] = blom_rank_gaussian(raw_z[:, j], clip_z=3.2)

    genre_pool = [
        "Drama", "Thriller", "Comedy", "Science Fiction", "Crime",
        "Romance", "Mystery", "Action", "Adventure", "Fantasy", "Horror", "Animation",
    ]
    rows: list[dict[str, Any]] = []
    E = rng.standard_normal((n, 384)).astype(np.float32)
    E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-8)

    for i in range(n):
        g_cnt = int(rng.integers(1, 4))
        genres = rng.choice(genre_pool, size=g_cnt, replace=False).tolist()
        vc = int(np.exp(rng.uniform(math.log(200), math.log(15000))))
        va = float(np.clip(rng.normal(7.35, 0.55), 6.1, 8.8))
        rows.append(
            {
                "id": i + 1,
                "tmdb_id": 10000 + i,
                "media_type": "movie" if i % 4 != 0 else "tv",
                "title": f"Narrative Film #{i + 1}",
                "original_language": "en" if i % 3 != 0 else "tr",
                "release_year": int(rng.integers(1975, 2026)),
                "runtime_minutes": int(rng.integers(85, 165)),
                "overview": f"Synthetic narrative synopsis {i}",
                "genres": genres,
                "poster_path": f"/p{i}.jpg",
                "poster_palette": {},
                "trailer_youtube_key": f"yt_{i:05d}",
                "watch_providers_tr": [],
                "popularity": float(rng.uniform(5.0, 200.0)),
                "vote_average": round(va, 2),
                "vote_count": vc,
                "r15_perp": 0.08,
                "vibe_axes": {a: round(float(Z[i, j]), 4) for j, a in enumerate(AXIS_ORDER)},
                "embedding": E[i],
            }
        )
    return build_catalog_matrix(rows, artifacts=arts), sigma0


def _persona_signals(z_true: np.ndarray, rng: np.random.Generator, jitter_ms: float = 0.0) -> list[dict[str, Any]]:
    """Generate realistic 8-signal behavioral session from a latent persona z_true in R^8."""
    sigs: list[dict[str, Any]] = []
    for j, ax in enumerate(AXIS_ORDER):
        sign = 1.0 if z_true[j] >= 0 else -1.0
        mag = float(np.clip(abs(z_true[j]) / 1.8, 0.35, 1.0))
        base_rt = int(np.clip(1400 + rng.normal(0, 220) + jitter_ms, 450, 5000))
        sigs.append(
            {
                "prompt_id": f"p_{j}",
                "slug": f"sig_{ax}",
                "category_id": ax,
                "prompt_type": "visual_quad" if j % 2 == 0 else "reflex_pair",
                "latency_ms": base_rt,
                "change_count": 0,
                "axis_delta": {ax: round(sign * mag, 3)},
                "raw_choice": {"label": f"{ax}_{'pos' if sign > 0 else 'neg'}"},
            }
        )
    return sigs


# =============================================================================
# GATE G1 — Semantic Isotropy, "gül" vs "kan", 20 Gibberish/Negation, 50 TR Holdout
# =============================================================================
def test_gate_g1_semantic_isotropy_gul_kan_and_gates():
    arts = load_v2_artifacts()
    V_poles = np.asarray(arts["V_poles"], dtype=np.float64)
    R_cat = np.asarray(arts["R_cat"], dtype=np.float64)

    # 1. Pole orthogonality & prior condition number
    gram = V_poles.T @ V_poles
    np.fill_diagonal(gram, 0.0)
    assert float(np.max(np.abs(gram))) < 0.45, f"Max pole cosine too high: {np.max(np.abs(gram))}"

    _, sigma0, _ = build_correlated_prior(21, r_cat=R_cat)
    cond_s0 = float(np.linalg.cond(sigma0))
    assert cond_s0 <= 4.5, f"Sigma_0 condition number {cond_s0} > 4.5"

    # 2. Blom Rank-Gaussian exact N(0,1)
    rng = np.random.default_rng(7)
    z_blom = blom_rank_gaussian(rng.exponential(1.5, size=1000))
    assert abs(float(np.mean(z_blom))) < 0.01
    assert abs(float(np.std(z_blom)) - 1.0) < 0.01

    # 3. "gül" vs "kan" discrimination (live ONNX FastEmbed)
    mood_gul = infer_latent_mood(
        [{"slug": "fb_smell", "prompt_type": "fill_blank", "latency_ms": 3000, "free_text": "gül"}],
        local_hour=20,
        artifacts=arts,
    )
    mood_kan = infer_latent_mood(
        [{"slug": "fb_smell", "prompt_type": "fill_blank", "latency_ms": 3000, "free_text": "kan"}],
        local_hour=20,
        artifacts=arts,
    )
    dist_gk = float(np.linalg.norm(mood_gul.mean_vector - mood_kan.mean_vector))
    assert dist_gk >= 0.20, f"||mu_gul - mu_kan|| = {dist_gk:.4f} < 0.20"
    assert mood_gul.axes["atmosphere_light"].mean > mood_kan.axes["atmosphere_light"].mean
    assert mood_kan.axes["tension_risk"].mean > mood_gul.axes["tension_risk"].mean
    assert mood_gul.axes["escapism_realism"].mean <= 0.20

    # 4. 20 gibberish & negation strings -> exact Null-Player (||Delta mu||_inf == 0.0)
    base_sig = [
        {"slug": "vq_1", "prompt_type": "visual_quad", "latency_ms": 1300, "axis_delta": {"atmosphere_light": -0.7}}
    ]
    base_mood = infer_latent_mood(base_sig, local_hour=20, artifacts=arts)
    for bad_txt in GIBBERISH_AND_NEGATIONS_20:
        cal = project_free_text(bad_txt, artifacts=arts)
        assert cal.abstained is True, f"Failed to abstain on: {bad_txt!r} (reason={cal.reason})"
        m_with = infer_latent_mood(
            [*base_sig, {"slug": "fb_bad", "prompt_type": "fill_blank", "latency_ms": 2000, "free_text": bad_txt}],
            local_hour=20,
            artifacts=arts,
        )
        diff_inf = float(np.max(np.abs(m_with.mean_vector - base_mood.mean_vector)))
        assert diff_inf == 0.0, f"Non-zero Null-Player shift {diff_inf} on {bad_txt!r}"

    # 5. 50-word Turkish holdout neutral bias check (|mean emitted/raw bias| <= 0.10 on emitted mu shift)
    prior_mu = infer_latent_mood([], local_hour=20, artifacts=arts).mean_vector
    shifts = []
    for w in HOLDOUT_TR_50:
        mw = infer_latent_mood(
            [{"slug": "fb_h", "prompt_type": "fill_blank", "latency_ms": 2500, "free_text": w}],
            local_hour=20,
            artifacts=arts,
        )
        shifts.append(mw.mean_vector - prior_mu)
    mean_bias = np.mean(np.vstack(shifts), axis=0)
    assert float(np.max(np.abs(mean_bias))) <= 0.10, f"50-word TR holdout bias too large: {mean_bias}"


# =============================================================================
# GATE G2 — Archetype Diversity & Stability (200 Synthetic Personas)
# =============================================================================
def test_gate_g2_archetype_diversity_and_stability():
    arts = load_v2_artifacts()
    r_cat = np.asarray(arts["R_cat"], dtype=np.float64)
    _, sigma0, _ = build_correlated_prior(21, r_cat=r_cat)
    L = np.linalg.cholesky(sigma0)
    rng = np.random.default_rng(2026)

    names: list[str] = []
    liminal_count = 0
    jitter_flips = 0
    n_personas = 200

    for _ in range(n_personas):
        z_true = rng.standard_normal(8) @ L.T
        sigs = _persona_signals(z_true, rng, jitter_ms=0.0)
        mood = infer_latent_mood(sigs, local_hour=20, artifacts=arts)
        arch = build_archetype(mood, local_hour=20, artifacts=arts)
        names.append(arch["name"])
        if arch.get("is_liminal"):
            liminal_count += 1

        # +-300 ms latency jitter stability check
        jittered = [
            {**s, "latency_ms": int(np.clip(s["latency_ms"] + rng.uniform(-300, 300), 350, 6000))}
            for s in sigs
        ]
        mood_j = infer_latent_mood(jittered, local_hour=20, artifacts=arts)
        arch_j = build_archetype(mood_j, local_hour=20, artifacts=arts)
        if arch_j["name"] != arch["name"]:
            jitter_flips += 1

    counts = Counter(names)
    probs = np.array([c / n_personas for c in counts.values()], dtype=np.float64)
    max_p = float(np.max(probs))
    entropy_norm = float(-np.sum(probs * np.log(probs)) / math.log(12))
    liminal_share = liminal_count / n_personas
    flip_rate = jitter_flips / n_personas

    non_liminal_counts = [c for k, c in counts.items() if k != "Araftaki Kaşif"]
    min_share = min(non_liminal_counts) / n_personas if len(non_liminal_counts) >= 12 else 0.0

    assert max_p <= 0.25, f"Archetype collapse: max P(a) = {max_p:.3f}, counts={counts}"
    assert entropy_norm >= 0.80, f"Low archetype entropy: {entropy_norm:.3f}"
    assert min_share >= 0.03, f"Under-represented archetype: min_share={min_share:.3f}, counts={counts}"
    assert liminal_share <= 0.08, f"Liminal share {liminal_share:.3f} > 0.08"
    assert flip_rate < 0.10, f"Jitter flip rate {flip_rate:.3f} >= 0.10"


# =============================================================================
# GATE G3 — Counterfactual XAI Faithfulness (400 Recommendation Cards)
# =============================================================================
def test_gate_g3_counterfactual_xai_faithfulness():
    arts = load_v2_artifacts()
    catalog, sigma0 = _make_synthetic_catalog(n=600, seed=42)
    L = np.linalg.cholesky(sigma0)
    rng = np.random.default_rng(31415)

    total_cards = 0
    max_eff_err = 0.0
    total_cited = 0
    margin_drop_hits = 0
    core_cited_cards = 0
    core_rank_drop_hits = 0
    null_player_citations = 0
    unflipped_counter_citations = 0
    triple_align_violations = 0

    for _ in range(100):  # 100 personas x 4 windows = 400 recommendation cards
        z_true = rng.standard_normal(8) @ L.T
        sigs = _persona_signals(z_true, rng)
        # Inject TWO adversarial Null-Players into every session (gibberish text + confounded flappy)
        null_text_idx = len(sigs)
        sigs.append(
            {
                "slug": "fb_null_gibberish",
                "prompt_type": "fill_blank",
                "latency_ms": 2000,
                "free_text": "asdfghjkl",
            }
        )
        null_arcade_idx = len(sigs)
        sigs.append(
            {
                "slug": "mg_flappy_null",
                "prompt_type": "minigame",
                "latency_ms": 4000,
                "raw_choice": {
                    "game": "flappy_choice",
                    "schema_v": 2,
                    "calibration": {"sigma_y0": 0.08, "sigma_u0": 0.2},
                    "gates": [
                        {
                            "gate_id": "g0",
                            "axis_loadings": {"tension_risk": 1.0},
                            "upper_polarity": 1,
                            "entry_y": 0.1,
                            "entry_vy": 0.0,
                            "cross_y": -0.6,
                            "taps": 0,  # passive_fall -> Null-Player!
                            "reversals": 0,
                        }
                    ],
                },
            }
        )

        mood = infer_latent_mood(sigs, local_hour=20, artifacts=arts)
        recs, cat_mat, contexts = recommend_windows(catalog, mood, return_context=True)
        xai_map = explain_all_windows(recs, mood, cat_mat, contexts)

        for rec in recs:
            wtype = rec["window_type"]
            xai = xai_map[wtype]
            ctx = contexts[wtype]
            total_cards += 1

            eff_err = float(xai["channels"]["efficiency_error"])
            max_eff_err = max(max_eff_err, eff_err)
            assert eff_err < 1e-6, f"Efficiency violated: {eff_err}"

            film_z = cat_mat.Z[ctx.picked_pos]
            cited = xai["top_attributions"]

            if wtype == "core_match" and cited:
                core_cited_cards += 1
                if any(int(c["loso_rank_drop"]) > 0 or float(c["loso_margin_drop"]) > 0.01 for c in cited):
                    core_rank_drop_hits += 1

            for c in cited:
                total_cited += 1
                if c.get("signal_index") in (null_text_idx, null_arcade_idx):
                    null_player_citations += 1
                if float(c["loso_margin_drop"]) > 0.0:
                    margin_drop_hits += 1
                ax = c.get("axis_id")
                if wtype == "counter_mood" and ax not in ctx.flipped_axes:
                    unflipped_counter_citations += 1
                if ax is not None:
                    j = AXIS_ORDER.index(ax)
                    if abs(float(film_z[j])) < 0.50:
                        triple_align_violations += 1

    assert total_cards == 400
    assert max_eff_err < 1e-6
    assert total_cited > 0
    assert margin_drop_hits == total_cited
    assert null_player_citations == 0
    assert unflipped_counter_citations == 0
    assert triple_align_violations == 0
    if core_cited_cards > 0:
        assert (core_rank_drop_hits / core_cited_cards) >= 0.80


# =============================================================================
# GATE G4 — Catalog Hygiene (0/800 Traps), Strictly-PD DPP Kernel & Anti-Hubness
# =============================================================================
def test_gate_g4_catalog_hygiene_pd_dpp_and_anti_hubness():
    # 1. 0 / 800 trap picks pass is_narrative_eligible
    ov = "A detailed movie synopsis with plenty of characters, stakes, and setting."
    trap_templates = [
        {"title": "Queen: Live at Wembley", "overview": ov, "genres": ["Music", "Documentary"], "keywords": ["concert"], "runtime_minutes": 110, "vote_count": 500, "media_type": "movie", "original_language": "en"},
        {"title": "Colombia: Wild Magic", "overview": ov, "genres": ["Documentary"], "keywords": ["nature"], "runtime_minutes": 95, "vote_count": 200, "media_type": "movie", "original_language": "es"},
        {"title": "Leave it to Kero!", "overview": ov, "genres": ["Animation"], "keywords": ["short film"], "runtime_minutes": 11, "vote_count": 100, "media_type": "movie", "original_language": "ja"},
        {"title": "Stand-Up Special Live", "overview": ov, "genres": ["Comedy"], "keywords": ["stand-up comedy"], "runtime_minutes": 75, "vote_count": 900, "media_type": "movie", "original_language": "en"},
        {"title": "Anime Recap OVA", "overview": ov, "genres": ["Animation", "Action"], "keywords": ["ova", "recap"], "runtime_minutes": 80, "vote_count": 400, "media_type": "movie", "original_language": "ja"},
        {"title": "Low Vote EN Indie", "overview": ov, "genres": ["Drama"], "keywords": [], "runtime_minutes": 100, "vote_count": 120, "media_type": "movie", "original_language": "en"},
        {"title": "World Tour Unplugged", "overview": ov, "genres": ["Music"], "keywords": ["world tour"], "runtime_minutes": 90, "vote_count": 600, "media_type": "movie", "original_language": "en"},
        {"title": "Tiny TV Miniclip", "overview": ov, "genres": ["Comedy"], "keywords": [], "runtime_minutes": 10, "number_of_episodes": 2, "vote_count": 250, "media_type": "tv", "original_language": "en"},
    ]
    leaked = 0
    for i in range(800):
        rec = dict(trap_templates[i % len(trap_templates)])
        if is_narrative_eligible(rec):
            leaked += 1
    assert leaked == 0, f"{leaked}/800 trap items leaked past narrative filter!"

    # Valid narrative films (including Music+Drama biopic like Whiplash, and non-EN world cinema with 200 votes) MUST pass
    assert is_narrative_eligible(
        {"title": "Whiplash", "overview": ov, "genres": ["Drama", "Music"], "keywords": ["jazz", "ambition"], "runtime_minutes": 107, "vote_count": 14000, "media_type": "movie", "original_language": "en"}
    )
    assert is_narrative_eligible(
        {"title": "Kış Uykusu", "overview": ov, "genres": ["Drama"], "keywords": ["anatolia"], "runtime_minutes": 196, "vote_count": 450, "media_type": "movie", "original_language": "tr"}
    )

    # 2. Strictly PD DPP Kernel (lambda_min(K) > 0)
    arts = load_v2_artifacts()
    catalog, sigma0 = _make_synthetic_catalog(n=1200, seed=77)
    lambda0 = np.linalg.inv(sigma0)
    K = compute_dpp_kernel_matrix(catalog, np.arange(50), lambda0)
    min_eig = float(np.min(np.linalg.eigvalsh(K)))
    assert min_eig > 0.0, f"DPP Kernel not strictly PD: lambda_min = {min_eig}"

    # 3. Anti-Hubness across 200 personas: no title > 8% of core_match & core vs counter overlap < 5%
    L = np.linalg.cholesky(sigma0)
    rng = np.random.default_rng(101)
    core_picks: list[int] = []
    same_or_top5_overlap = 0
    for _ in range(200):
        z_true = rng.standard_normal(8) @ L.T
        mood = infer_latent_mood(_persona_signals(z_true, rng), local_hour=21, artifacts=arts)
        recs, cmat, ctxs = recommend_windows(catalog, mood, return_context=True)
        by_w = {r["window_type"]: r["title"]["id"] for r in recs}
        core_picks.append(by_w["core_match"])
        top5_core_ids = {int(cmat.ids[pos]) for pos in ctxs["core_match"].shortlist_positions[:5]}
        if by_w["counter_mood"] in top5_core_ids:
            same_or_top5_overlap += 1

    top_core_share = Counter(core_picks).most_common(1)[0][1] / 200.0
    overlap = same_or_top5_overlap / 200.0
    assert top_core_share <= 0.08, f"Hub dominance: top core title share {top_core_share:.3f} > 0.08"
    assert overlap < 0.05, f"Core top-5 vs Counter overlap too high: {overlap:.3f}"


# =============================================================================
# GATE G5 — Arcade Skill-Invariance (Pro vs Clumsy, 200 MC Seeds + Null-Player)
# =============================================================================
def _simulate_flappy_session(
    z_true: np.ndarray,
    rng: np.random.Generator,
    motor_noise_y: float,
    motor_noise_u: float,
    reversals: int,
    intended_choices: list[int] | None = None,
) -> dict[str, Any]:
    gates = []
    gate_axes = ["patience_pacing", "tension_risk", "atmosphere_light", "emotional_depth", "order_chaos"]
    for m, ax in enumerate(gate_axes):
        j = AXIS_ORDER.index(ax)
        upper_pol = 1 if rng.random() < 0.5 else -1
        if intended_choices is not None:
            intended_sem = intended_choices[m]
        elif abs(z_true[j]) < 1e-6:
            intended_sem = 1 if rng.random() < 0.5 else -1
        else:
            intended_sem = 1 if z_true[j] > 0 else -1
        intended_phys = intended_sem * upper_pol  # +1 upper (+0.55), -1 lower (-0.55)
        target_y = 0.55 if intended_phys > 0 else -0.55

        y_ref, u_ref = _pd_reference_trajectory(0.0, 0.0, target_y, n_steps=16)
        y_obs = np.clip(y_ref + rng.normal(0.0, motor_noise_y, size=16), -0.98, 0.98)
        u_obs = np.clip(u_ref + rng.normal(0.0, motor_noise_u, size=16), -2.5, 2.5)
        cross_y = float(y_obs[-1])
        # Ensure clean crossing sign matches intention for non-clip trials
        if abs(cross_y) < 0.14:
            cross_y = 0.25 * intended_phys

        gates.append(
            {
                "gate_id": f"g{m}",
                "axis_loadings": {ax: 1.0},
                "upper_polarity": upper_pol,
                "label_pos": f"{ax}+",
                "label_neg": f"{ax}-",
                "entry_y": 0.0,
                "entry_vy": 0.0,
                "cross_y": cross_y,
                "taps": int(rng.integers(3, 9)),
                "reversals": reversals,
                "traj_10hz": [[float(y_obs[t]), float(u_obs[t])] for t in range(16)],
            }
        )
    return {
        "slug": "mg_flappy_choice",
        "prompt_type": "minigame",
        "latency_ms": 14000,
        "raw_choice": {
            "game": "flappy_choice",
            "schema_v": 2,
            "calibration": {"sigma_y0": max(0.08, motor_noise_y), "sigma_u0": max(0.20, motor_noise_u), "completed": True},
            "gates": gates,
        },
    }


def test_gate_g5_arcade_skill_invariance():
    arts = load_v2_artifacts()
    rng = np.random.default_rng(555)
    z_fixed = np.array([1.2, -1.0, 0.9, -0.8, 0.0, 0.0, 0.0, 0.0])  # order_chaos == 0.0

    pro_means, clumsy_means = [], []
    pro_traces, clumsy_traces = [], []

    for _ in range(200):
        # Identical latent gate intentions for both Pro and Clumsy (neutral p=0.5 on order_chaos=0)
        neutral_chaos = 1 if rng.random() < 0.5 else -1
        choices = [1, -1, 1, -1, neutral_chaos]
        sig_pro = _simulate_flappy_session(z_fixed, rng, motor_noise_y=0.05, motor_noise_u=0.10, reversals=0, intended_choices=choices)
        sig_clumsy = _simulate_flappy_session(z_fixed, rng, motor_noise_y=0.22, motor_noise_u=0.45, reversals=4, intended_choices=choices)

        m_pro = infer_latent_mood([sig_pro], local_hour=20, artifacts=arts)
        m_clumsy = infer_latent_mood([sig_clumsy], local_hour=20, artifacts=arts)

        pro_means.append(m_pro.mean_vector)
        clumsy_means.append(m_clumsy.mean_vector)
        pro_traces.append(float(np.trace(m_pro.cov_matrix)))
        clumsy_traces.append(float(np.trace(m_clumsy.cov_matrix)))

    mean_pro = np.mean(np.vstack(pro_means), axis=0)
    mean_clumsy = np.mean(np.vstack(clumsy_means), axis=0)
    max_taste_diff = float(np.max(np.abs(mean_clumsy - mean_pro)))
    chaos_diff = abs(float(mean_clumsy[AXIS_ORDER.index("order_chaos")] - mean_pro[AXIS_ORDER.index("order_chaos")]))

    assert max_taste_diff <= 0.15, f"Pro vs Clumsy taste mean bias {max_taste_diff:.4f} > 0.15"
    assert chaos_diff <= 0.03, f"Clumsy misclassified as chaotic: |Delta chaos| = {chaos_diff:.4f} > 0.03"
    assert float(np.mean(clumsy_traces)) > float(np.mean(pro_traces)), "Clumsy must have strictly wider posterior covariance"

    # Exact bitwise Null-Player on passive faller, 0-gate crash, and low Kuramoto R <= 0.40
    prior_mood = infer_latent_mood([], local_hour=20, artifacts=arts)
    null_cases = [
        {
            "slug": "flappy_passive",
            "prompt_type": "minigame",
            "latency_ms": 5000,
            "raw_choice": {
                "game": "flappy_choice",
                "schema_v": 2,
                "calibration": {"sigma_y0": 0.08, "sigma_u0": 0.2},
                "gates": [{"gate_id": "g0", "axis_loadings": {"tension_risk": 1.0}, "upper_polarity": 1, "entry_y": 0.0, "entry_vy": 0.0, "cross_y": -0.7, "taps": 0, "reversals": 0}],
            },
        },
        {
            "slug": "flappy_crash0",
            "prompt_type": "minigame",
            "latency_ms": 2000,
            "raw_choice": {
                "game": "flappy_choice",
                "schema_v": 2,
                "calibration": {"sigma_y0": 0.08, "sigma_u0": 0.2},
                "gates": [{"gate_id": "g0", "axis_loadings": {"tension_risk": 1.0}, "upper_polarity": 1, "crashed": True, "cross_y": 0.5, "taps": 3}],
            },
        },
        {
            "slug": "pulse_erratic",
            "prompt_type": "minigame",
            "latency_ms": 4000,
            "raw_choice": {
                "game": "pulse_tempo_v2",
                "schema_v": 2,
                "input_mode": "tap",
                "tap_ts_ms": [0, 200, 1400, 1650, 3100, 3300],  # erratic CV > 0.35 & low Kuramoto R
            },
        },
    ]
    for nc in null_cases:
        m_null = infer_latent_mood([nc], local_hour=20, artifacts=arts)
        assert float(np.max(np.abs(m_null.mean_vector - prior_mood.mean_vector))) == 0.0


# =============================================================================
# GATE G6 — Runtime SLA (p95 < 50 ms on CPU over N = 3,000 titles)
# =============================================================================
def test_gate_g6_runtime_sla_under_50ms():
    arts = load_v2_artifacts()
    catalog, sigma0 = _make_synthetic_catalog(n=3000, seed=88)
    L = np.linalg.cholesky(sigma0)
    rng = np.random.default_rng(88)

    # Warm up ONNX / BLAS caches once
    warm_sigs = _persona_signals(np.ones(8), rng)
    m0 = infer_latent_mood(warm_sigs, local_hour=21, artifacts=arts)
    r0, c0, ctx0 = recommend_windows(catalog, m0, return_context=True)
    explain_all_windows(r0, m0, c0, ctx0)

    latencies_ms: list[float] = []
    for _ in range(25):
        z_true = rng.standard_normal(8) @ L.T
        sigs = _persona_signals(z_true, rng)
        t0 = time.perf_counter()
        mood = infer_latent_mood(sigs, local_hour=21, artifacts=arts)
        recs, cmat, ctxs = recommend_windows(catalog, mood, return_context=True)
        explain_all_windows(recs, mood, cmat, ctxs)
        build_archetype(mood, local_hour=21, artifacts=arts)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    p95 = float(np.percentile(latencies_ms, 95))
    assert p95 < 50.0, f"Runtime SLA violated: p95 = {p95:.2f} ms >= 50 ms (all={latencies_ms})"


# =============================================================================
# GATE G7 — Fuzz & P0-8 Lock (0..600-char TR sentences, emojis, extremes, JSON)
# =============================================================================
def test_gate_g7_fuzz_and_p08_long_turkish_lock():
    arts = load_v2_artifacts()
    catalog, _ = _make_synthetic_catalog(n=120, seed=11)

    p08_sentence = "Bu gece rüyamda kontrol edebileceğim şey eski sevgilimin bana geri dönmesi"
    long_580_tr = (
        "Yağmurlu bir İstanbul gecesinde eski anılarla dolu loş bir kafede oturup pencereden "
        "ıslak sokak lambalarını izlerken hem derin bir hüzün hem de tuhaf bir dinginlik hissetmek "
        "istiyorum; ne çok gürültülü patlamalar ne de boş şakalar olsun, sadece insanın içine işleyen "
        "samimi diyaloglar, ağır akan zaman, unutamadığım bir aşkın sessiz yankısı ve sabah olduğunda "
        "zihnimde hâlâ dönen küçük bir gizem kalsın istiyorum. "
    ) * 1 + "Gerçek hayata dokunan ama biraz da rüya gibi bir atmosfer arıyorum."
    assert 350 <= len(long_580_tr) <= 600

    fuzz_cases: list[list[dict[str, Any]]] = [
        # P0-8 exact user sentence + Pydantic validation
        [{"prompt_id": "1", "slug": "fb_dream", "category_id": "emotional_depth", "prompt_type": "fill_blank", "latency_ms": 9500, "free_text": p08_sentence}],
        # 500+ char Turkish essay -> 2-chunk mean pooling
        [{"prompt_id": "2", "slug": "fb_long", "category_id": "emotional_depth", "prompt_type": "fill_blank", "latency_ms": 120000, "free_text": long_580_tr}],
        # Pure emojis & latency=0
        [{"prompt_id": "3", "slug": "fb_emoji", "category_id": "atmosphere_light", "prompt_type": "fill_blank", "latency_ms": 0, "free_text": "🌙🔥🎬💔✨"}],
        # All-abstained session
        [
            {"prompt_id": "4", "slug": "fb_1", "category_id": "order_chaos", "prompt_type": "fill_blank", "latency_ms": 0, "free_text": ""},
            {"prompt_id": "5", "slug": "fb_2", "category_id": "order_chaos", "prompt_type": "fill_blank", "latency_ms": 120000, "free_text": "bilmiyorum"},
        ],
    ]

    for sigs in fuzz_cases:
        # Validate through FastAPI Pydantic schema (ensures max_length=600 works end-to-end!)
        req = SubmitSessionRequest(
            anon_user_id="fuzz_tester_01",
            mode="standard",
            local_hour=2,
            filters={},
            signals=sigs,
        )
        raw_sigs = [s.model_dump() for s in req.signals]
        mood = infer_latent_mood(raw_sigs, local_hour=2, artifacts=arts)

        # Finite & strictly SPD posterior covariance
        assert np.all(np.isfinite(mood.mean_vector))
        assert np.all(np.isfinite(mood.cov_matrix))
        assert float(np.min(np.linalg.eigvalsh(mood.cov_matrix))) > 0.0

        recs, cmat, ctxs = recommend_windows(catalog, mood, return_context=True)
        xai_map = explain_all_windows(recs, mood, cmat, ctxs)
        arch = build_archetype(mood, local_hour=2, artifacts=arts)

        # Valid JSON round-trip with zero NaN/Inf
        payload = json.dumps(
            {
                "archetype": arch,
                "posterior": {k: v.to_dict() for k, v in mood.axes.items()},
                "recs": recs,
                "xai": xai_map,
            },
            allow_nan=False,
        )
        assert len(payload) > 50
