"""Module 3: Skill-Invariant Arcade Telemetry & Shifted-Wald Reading-Time DDM Decoder.

Decodes raw session signals once into immutable pre-frozen `DecodedObservation` tuples so:
  1. Motor clumsiness in Flappy-Choice / Drift-Choice NEVER shifts taste axis means (only widens uncertainty).
  2. Confounded trials (passive fall, divider clip, ambiguous intent, low Kuramoto R, abstained free-text)
     become exact bitwise Null-Players (r=0, epsilon=0.50 -> gradient=0, Fisher=0, blocked from XAI).
  3. AR(1) Kish intra-game weighting caps per-game Fisher trace at B_max = 8.0 and per-axis <= 3.2.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from app.engine.text_calibration import TextCalibrationResult, project_free_text
from pipeline.embedder import AXIS_ORDER

AXIS_INDEX: dict[str, int] = {a: i for i, a in enumerate(AXIS_ORDER)}
ObsKind = Literal["binary_4pl", "multinomial_4pl", "continuous_t"]


@dataclass(frozen=True)
class DecodedObservation:
    signal_index: int
    slug: str
    prompt_type: str
    obs_kind: ObsKind
    a: np.ndarray  # shape (8,) for binary_4pl/continuous_t, or (4, 8) for multinomial_4pl
    choice: int  # +1/-1 for binary_4pl; 0..3 for multinomial_4pl; 0 for continuous_t
    y: float  # target scalar for continuous_t
    alpha: float  # 4PL discrimination (1.25)
    b: float  # 4PL threshold (0.0)
    epsilon: float  # 4PL lapse rate in [0.02, 0.50]
    sigma_sq: float  # continuous_t scale variance
    weight: float  # Kish cluster & prompt multiplier
    reliability: float  # r_k in [0, 1]
    is_null_player: bool
    axis_summary: dict[str, float]  # signed axis intent for XAI Triple Alignment (I2)
    label_tr: str
    game_name: str = ""


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


def shifted_wald_reading_floor_ms(char_count: int, num_options: int = 2) -> float:
    """T_{er,k} = 240 + 42 * C_k + 160 * N_opt ms (ALGORITHM_V2_SPEC §3.1)."""
    return 240.0 + 42.0 * max(0, char_count) + 160.0 * max(1, num_options)


def reflex_time_limit_ms(char_count: int, num_options: int = 2) -> int:
    """T_{limit,reflex} = clip(T_{er,k} + 2600, 4800, 7500) ms."""
    t_er = shifted_wald_reading_floor_ms(char_count, num_options)
    return round(float(np.clip(t_er + 2600.0, 4800.0, 7500.0)))


def _effective_decision_time_ms(rt_ms: float, t_er_ms: float) -> float:
    """Smooth shifted-Wald effective decision time t~_{u,k}."""
    x = (max(0.0, rt_ms) - t_er_ms) / 150.0
    if x > 40.0:
        sp = x
    elif x < -40.0:
        sp = 0.0
    else:
        sp = math.log1p(math.exp(x))
    return 150.0 * sp + 120.0


def ddm_reliability_weight(rt_ms: float, delta_z: float, change_count: int = 0) -> float:
    """g_RT(RT, Delta, c_k) in (0, 1] (ALGORITHM_V2_SPEC §3.1)."""
    impulsivity = _sigmoid((max(0.0, rt_ms) - 260.0) / 50.0)
    slow_term = 0.55 + 0.45 * math.exp(-0.22 * (max(0.0, delta_z) ** 2))
    edit_term = max(0.45, math.exp(-0.25 * max(0, int(change_count))))
    return float(np.clip(impulsivity * slow_term * edit_term, 0.05, 1.0))


def _dict_to_axis_vec(axis_map: dict[str, Any] | None) -> tuple[np.ndarray, dict[str, float]]:
    vec = np.zeros(len(AXIS_ORDER), dtype=np.float64)
    summary: dict[str, float] = {}
    for k, v in (axis_map or {}).items():
        if k in AXIS_INDEX:
            val = float(np.clip(float(v), -2.5, 2.5))
            if abs(val) > 1e-6:
                vec[AXIS_INDEX[k]] = val
                summary[k] = round(val, 4)
    return vec, summary


def _kish_ar1_weights(
    m_gates: int,
    rho: float = 0.25,
    base_weights: list[float] | None = None,
    axis_vecs: list[np.ndarray] | None = None,
    alpha: float = 1.25,
    b_max: float = 8.0,
    axis_max: float = 3.2,
) -> list[float]:
    """AR(1) Kish intra-game cluster weights with Fisher trace cap B_max=8.0 & per-axis <= 3.2."""
    if m_gates <= 0:
        return []
    raw_w = []
    for m in range(m_gates):
        corr_sum = 1.0 + sum(rho ** abs(m - n) for n in range(m_gates) if n != m)
        w = 1.0 / corr_sum
        if base_weights is not None:
            w *= base_weights[m]
        raw_w.append(w)

    if not axis_vecs:
        return raw_w

    # Upper bound on binary 4PL Fisher info per gate at eta=0 is 0.25 * alpha^2 * ||a||^2
    fisher_scale = 0.25 * (alpha ** 2)
    axis_fisher = np.zeros(len(AXIS_ORDER), dtype=np.float64)
    total_trace = 0.0
    for w, a in zip(raw_w, axis_vecs, strict=False):
        contrib = w * fisher_scale * (a ** 2)
        axis_fisher += contrib
        total_trace += float(np.sum(contrib))

    kappa = 1.0
    if total_trace > b_max:
        kappa = min(kappa, b_max / max(total_trace, 1e-8))
    max_axis_f = float(np.max(axis_fisher))
    if max_axis_f > axis_max:
        kappa = min(kappa, axis_max / max(max_axis_f, 1e-8))

    return [float(w * kappa) for w in raw_w]


def _pd_reference_trajectory(
    y0: float,
    vy0: float,
    target_y: float,
    n_steps: int,
    dt: float = 0.1,
    kp: float = 5.5,
    kd: float = 3.2,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic critically-damped PD reference trajectory (y_hat, u_hat) for Flappy-Choice."""
    y_hat = np.zeros(n_steps, dtype=np.float64)
    u_hat = np.zeros(n_steps, dtype=np.float64)
    y = float(y0)
    vy = float(vy0)
    for t in range(n_steps):
        u = float(np.clip(kp * (target_y - y) - kd * vy, -2.5, 2.5))
        u_hat[t] = u
        vy = float(np.clip(vy + u * dt, -3.0, 3.0))
        y = float(np.clip(y + vy * dt, -1.0, 1.0))
        y_hat[t] = y
    return y_hat, u_hat


def decode_flappy_choice(
    sig: dict[str, Any],
    sig_idx: int,
    prompt_weight: float = 1.0,
) -> list[DecodedObservation]:
    """Decode Flappy-Choice M<=5 gates using epsilon^2-canceling PD trajectory intent decoder."""
    raw = sig.get("raw_choice") or {}
    slug = str(sig.get("slug") or "mg_flappy_choice")
    cal = raw.get("calibration") or {}
    sigma_y0_sq = max(float(cal.get("sigma_y0", 0.08)) ** 2, 0.0064)
    sigma_u0_sq = max(float(cal.get("sigma_u0", 0.20)) ** 2, 0.04)
    gates = list(raw.get("gates") or [])
    if not gates:
        return []

    # Check 0-gate crash / incomplete calibration
    completed_gates = [g for g in gates if not g.get("crashed", False)]
    zero_gate_crash = len(completed_gates) == 0

    decoded_prelim: list[dict[str, Any]] = []
    for g_idx, g in enumerate(gates):
        axis_vec, axis_summary = _dict_to_axis_vec(g.get("axis_loadings"))
        if float(np.linalg.norm(axis_vec)) < 1e-8:
            continue

        upper_pol = 1 if int(g.get("upper_polarity", 1)) >= 0 else -1
        entry_y = float(g.get("entry_y", 0.0))
        entry_vy = float(g.get("entry_vy", 0.0))
        cross_y = float(g.get("cross_y", 0.0))
        taps = int(g.get("taps", 0))
        reversals = int(g.get("reversals", 0))
        traj = g.get("traj_10hz") or []
        label_pos = str(g.get("label_pos") or "üst kapı")
        label_neg = str(g.get("label_neg") or "alt kapı")

        # Crossed upper (+1) or lower (-1) geometric gate
        c_geom = 1 if cross_y >= 0.0 else -1
        divider_dist = abs(cross_y)

        # Compute PD reference costs J_{+1}, J_{-1} over 10Hz trajectory (max 25 samples)
        if len(traj) >= 2:
            arr = np.asarray(traj[:25], dtype=np.float64)
            n_t = arr.shape[0]
            y_obs = arr[:, 0]
            u_obs = arr[:, 1] if arr.shape[1] >= 2 else np.zeros(n_t, dtype=np.float64)

            t_idx = np.arange(1, n_t + 1, dtype=np.float64)
            w_t = (t_idx ** 2) / float(np.sum(t_idx ** 2))

            y_pos, u_pos = _pd_reference_trajectory(entry_y, entry_vy, target_y=0.55, n_steps=n_t)
            y_neg, u_neg = _pd_reference_trajectory(entry_y, entry_vy, target_y=-0.55, n_steps=n_t)

            j_pos = float(
                np.sum(
                    w_t
                    * (
                        ((y_obs - y_pos) ** 2) / sigma_y0_sq
                        + 0.5 * ((u_obs - u_pos) ** 2) / sigma_u0_sq
                    )
                )
            )
            j_neg = float(
                np.sum(
                    w_t
                    * (
                        ((y_obs - y_neg) ** 2) / sigma_y0_sq
                        + 0.5 * ((u_obs - u_neg) ** 2) / sigma_u0_sq
                    )
                )
            )
            d_m = j_neg - j_pos
            p_m = _sigmoid(d_m / 3.0)
        else:
            # Fallback if minimal payload only has cross_y
            p_m = _sigmoid(cross_y * 4.0)

        g_hat = 1 if p_m >= 0.5 else -1
        intent_conf = abs(2.0 * p_m - 1.0)  # in [0, 1]

        # Exact Null-Player Hard Rules (ALGORITHM_V2_SPEC §3.2.1)
        passive_fall = (taps == 0) and (entry_y > -0.20) and (c_geom == -1)
        divider_clip = divider_dist < 0.10
        ambiguous = intent_conf < 0.25
        explicit_confound = bool(g.get("skill_confound_flag", False) or g.get("crashed", False))

        skill_confound = zero_gate_crash or passive_fall or divider_clip or ambiguous or explicit_confound

        if skill_confound:
            eps_m = 0.50
            rel_m = 0.0
        else:
            # S_m: motor struggle score (reversals + boundary proximity)
            s_m = float(max(0, reversals - 1)) * 0.6 + max(0.0, 0.35 - divider_dist) * 1.5
            eps_m = float(np.clip(0.50 - 0.48 * intent_conf * math.exp(-0.15 * s_m), 0.02, 0.20))
            rel_m = float(np.clip(1.0 - 2.0 * eps_m, 0.0, 1.0))

        # Map physical gate intent (+1 upper / -1 lower) to semantic polarity
        semantic_choice = g_hat * upper_pol
        chosen_label = label_pos if semantic_choice > 0 else label_neg
        signed_summary = {
            ax: round(float(val * semantic_choice), 4) for ax, val in axis_summary.items()
        }

        decoded_prelim.append(
            {
                "gate_id": g.get("gate_id", f"g{g_idx}"),
                "a": axis_vec,
                "choice": semantic_choice,
                "epsilon": eps_m,
                "reliability": rel_m,
                "is_null": skill_confound,
                "summary": signed_summary,
                "label_tr": f"Flappy-Choice uçuşunda \"{chosen_label}\" kapısına yönelmen",
            }
        )

    active_vecs = [d["a"] for d in decoded_prelim if not d["is_null"]]
    kish_w = _kish_ar1_weights(
        len(active_vecs),
        rho=0.25,
        base_weights=[prompt_weight] * len(active_vecs),
        axis_vecs=active_vecs,
    )

    out: list[DecodedObservation] = []
    active_ptr = 0
    for d in decoded_prelim:
        if d["is_null"]:
            w_m = 0.0
        else:
            w_m = kish_w[active_ptr]
            active_ptr += 1

        out.append(
            DecodedObservation(
                signal_index=sig_idx,
                slug=slug,
                prompt_type="minigame",
                obs_kind="binary_4pl",
                a=d["a"],
                choice=d["choice"],
                y=0.0,
                alpha=1.25,
                b=0.0,
                epsilon=d["epsilon"],
                sigma_sq=1.0,
                weight=w_m,
                reliability=d["reliability"],
                is_null_player=d["is_null"],
                axis_summary=d["summary"],
                label_tr=d["label_tr"],
                game_name="flappy_choice",
            )
        )
    return out


def decode_drift_choice(
    sig: dict[str, Any],
    sig_idx: int,
    prompt_weight: float = 1.0,
) -> list[DecodedObservation]:
    """Decode Drift-Choice gates: zero throttle probe, baseline-corrected MD & LDLJ precision modulation."""
    raw = sig.get("raw_choice") or {}
    slug = str(sig.get("slug") or "mg_drift_choice")
    cal = raw.get("calibration") or {}
    md0 = max(0.0, float(cal.get("md0", 0.05)))
    ldlj0 = float(cal.get("ldlj0", -6.0))
    gates = list(raw.get("gates") or [])
    if not gates:
        return []

    # Within-game log RT median/MAD
    t_inits = [max(100.0, float(g.get("t_init_ms", 900.0))) for g in gates]
    log_ts = np.log(np.array(t_inits, dtype=np.float64))
    med_lt = float(np.median(log_ts))
    mad_lt = max(0.35, 1.4826 * float(np.median(np.abs(log_ts - med_lt))))

    decoded_prelim: list[dict[str, Any]] = []
    for g_idx, g in enumerate(gates):
        axis_vec, axis_summary = _dict_to_axis_vec(g.get("axis_loadings"))
        if float(np.linalg.norm(axis_vec)) < 1e-8:
            continue

        right_pol = 1 if int(g.get("right_polarity", 1)) >= 0 else -1
        chosen_lane = int(g.get("chosen_lane", 0))  # +1 right, -1 left, 0 center/divider clip
        md = max(0.0, float(g.get("md", 0.0)))
        ldlj = float(g.get("ldlj", ldlj0))
        reversals = max(0, int(g.get("reversals", 0)))
        divider_clip = bool(g.get("divider_clip", False)) or (chosen_lane == 0)
        explicit_confound = bool(g.get("skill_confound_flag", False))

        skill_confound = divider_clip or explicit_confound
        if skill_confound:
            r_m = 0.0
            eps_m = 0.50
        else:
            delta_z = (math.log(t_inits[g_idx]) - med_lt) / mad_lt
            g_rt = ddm_reliability_weight(t_inits[g_idx], delta_z, 0)
            md_tilde = max(0.0, md - 1.25 * md0)
            delta_j = max(0.0, ldlj0 - ldlj) + 0.4 * max(0, reversals - 1)
            r_m = float(np.clip(g_rt * max(0.10, 1.0 - 0.55 * md_tilde) / (1.0 + 0.25 * (delta_j ** 2)), 0.0, 1.0))
            eps_m = float(np.clip(0.50 - 0.48 * math.sqrt(max(0.0, r_m)), 0.02, 0.50))
            if eps_m >= 0.495:
                skill_confound = True
                r_m = 0.0
                eps_m = 0.50

        semantic_choice = (1 if chosen_lane >= 0 else -1) * right_pol
        label_pos = str(g.get("label_pos") or "sağ şerit")
        label_neg = str(g.get("label_neg") or "sol şerit")
        chosen_label = label_pos if semantic_choice > 0 else label_neg
        signed_summary = {
            ax: round(float(val * semantic_choice), 4) for ax, val in axis_summary.items()
        }

        decoded_prelim.append(
            {
                "a": axis_vec,
                "choice": semantic_choice,
                "epsilon": eps_m,
                "reliability": r_m,
                "is_null": skill_confound,
                "summary": signed_summary,
                "label_tr": f"Drift-Choice otoyolunda \"{chosen_label}\" şeridine kırıp geçmen",
            }
        )

    active_vecs = [d["a"] for d in decoded_prelim if not d["is_null"]]
    kish_w = _kish_ar1_weights(
        len(active_vecs),
        rho=0.25,
        base_weights=[prompt_weight] * len(active_vecs),
        axis_vecs=active_vecs,
    )

    out: list[DecodedObservation] = []
    active_ptr = 0
    for d in decoded_prelim:
        if d["is_null"]:
            w_m = 0.0
        else:
            w_m = kish_w[active_ptr]
            active_ptr += 1

        out.append(
            DecodedObservation(
                signal_index=sig_idx,
                slug=slug,
                prompt_type="minigame",
                obs_kind="binary_4pl",
                a=d["a"],
                choice=d["choice"],
                y=0.0,
                alpha=1.25,
                b=0.0,
                epsilon=d["epsilon"],
                sigma_sq=1.0,
                weight=w_m,
                reliability=d["reliability"],
                is_null_player=d["is_null"],
                axis_summary=d["summary"],
                label_tr=d["label_tr"],
                game_name="drift_choice",
            )
        )
    return out


def decode_pulse_tempo_v2(
    sig: dict[str, Any],
    sig_idx: int,
    prompt_weight: float = 1.0,
) -> list[DecodedObservation]:
    """Decode Pulse-Tempo V2: Dual-Anchor Weber-Fechner (112 tap / 83.1 dial) + Kuramoto R + Stage B."""
    raw = sig.get("raw_choice") or {}
    slug = str(sig.get("slug") or "mg_pulse_tempo_v2")
    input_mode = str(raw.get("input_mode") or "tap")
    out: list[DecodedObservation] = []

    a_pacing = np.zeros(len(AXIS_ORDER), dtype=np.float64)
    a_pacing[AXIS_INDEX["patience_pacing"]] = 1.0

    is_null = False
    r_pulse = 0.0
    bpm = 0.0
    bpm0 = 112.0 if input_mode == "tap" else 83.1

    if input_mode == "dial":
        bpm = float(raw.get("dial_bpm") or 0.0)
        hold_ms = float(raw.get("dial_hold_ms") or 0.0)
        if bpm < 30.0 or bpm > 220.0 or hold_ms < 1200.0:
            is_null = True
        else:
            r_pulse = 0.85
    else:
        taps = [float(t) for t in (raw.get("tap_ts_ms") or [])]
        taps.sort()
        if len(taps) < 4:
            is_null = True
        else:
            itis = np.diff(np.array(taps, dtype=np.float64))
            # Discard first transition Delta t_1 per §3.2.3
            valid_itis = itis[1:] if len(itis) >= 3 else itis
            valid_itis = valid_itis[(valid_itis >= 180.0) & (valid_itis <= 2500.0)]
            if len(valid_itis) < 2:
                is_null = True
            else:
                t_star = float(np.median(valid_itis))
                bpm = 60_000.0 / max(t_star, 1.0)
                cv_iti = float(np.std(valid_itis) / max(float(np.mean(valid_itis)), 1e-6))

                # Self-referenced Kuramoto order parameter R over t_2..t_K
                phases = 2.0 * math.pi * (np.array(taps[1:], dtype=np.float64) / max(t_star, 1.0))
                kuramoto_r = float(abs(np.mean(np.exp(1j * phases))))

                if kuramoto_r <= 0.40 or cv_iti > 0.35:
                    is_null = True
                else:
                    r_pulse = float(np.clip((kuramoto_r - 0.40) / 0.55, 0.0, 1.0) ** 2)

    if is_null or r_pulse <= 1e-6:
        out.append(
            DecodedObservation(
                signal_index=sig_idx,
                slug=slug,
                prompt_type="minigame",
                obs_kind="continuous_t",
                a=a_pacing,
                choice=0,
                y=0.0,
                alpha=1.0,
                b=0.0,
                epsilon=0.50,
                sigma_sq=10.0,
                weight=0.0,
                reliability=0.0,
                is_null_player=True,
                axis_summary={},
                label_tr="nabız ritminde tutarsız vuruş",
                game_name="pulse_tempo_v2",
            )
        )
    else:
        y_tempo = float(np.clip(math.log(max(bpm, 20.0) / bpm0) / 0.30, -1.8, 1.8))
        sigma_sq = 0.60 / max(r_pulse, 0.15)
        tempo_desc = "hızlı ve kinetik" if y_tempo >= 0.25 else ("dingin ve yavaş" if y_tempo <= -0.25 else "dengeli")
        out.append(
            DecodedObservation(
                signal_index=sig_idx,
                slug=slug,
                prompt_type="minigame",
                obs_kind="continuous_t",
                a=a_pacing,
                choice=0,
                y=round(y_tempo, 4),
                alpha=1.0,
                b=0.0,
                epsilon=0.0,
                sigma_sq=round(sigma_sq, 4),
                weight=float(prompt_weight),
                reliability=round(r_pulse, 4),
                is_null_player=False,
                axis_summary={"patience_pacing": round(y_tempo, 4)},
                label_tr=f"nabız ritmini {round(bpm)} BPM ({tempo_desc}) temposunda tutturman",
                game_name="pulse_tempo_v2",
            )
        )

    # Stage B: Texture Resonance 1-tap binary_4pl (optional)
    tex = raw.get("texture_choice")
    if isinstance(tex, dict) and tex.get("axis_loadings"):
        a_tex, sum_tex = _dict_to_axis_vec(tex.get("axis_loadings"))
        if float(np.linalg.norm(a_tex)) > 1e-8:
            c_tex = 1 if int(tex.get("choice", 1)) >= 0 else -1
            signed_tex = {ax: round(val * c_tex, 4) for ax, val in sum_tex.items()}
            lbl = str(tex.get("label") or "ses dokusu")
            out.append(
                DecodedObservation(
                    signal_index=sig_idx,
                    slug=slug,
                    prompt_type="minigame",
                    obs_kind="binary_4pl",
                    a=a_tex,
                    choice=c_tex,
                    y=0.0,
                    alpha=1.25,
                    b=0.0,
                    epsilon=0.03,
                    sigma_sq=1.0,
                    weight=float(prompt_weight),
                    reliability=0.94,
                    is_null_player=False,
                    axis_summary=signed_tex,
                    label_tr=f"nabız dokusunda \"{lbl}\" tınısını seçmen",
                    game_name="pulse_tempo_v2",
                )
            )
    return out


def _describe_standard_signal_tr(sig: dict[str, Any]) -> str:
    ptype = sig.get("prompt_type")
    raw = sig.get("raw_choice") or {}
    latency = int(sig.get("latency_ms") or 0)
    speed_note = "tereddütsüz" if latency < 1400 else ("düşünerek" if latency > 3800 else "net")

    if ptype == "fill_blank" and sig.get("free_text"):
        snippet = str(sig["free_text"]).strip()
        if len(snippet) > 48:
            snippet = snippet[:45].rstrip() + "..."
        return f"Boşluğa \"{snippet}\" yazman"
    if ptype == "minigame":
        game = raw.get("game")
        if game == "patience_99":
            return (
                "sabır testinde %99'u beklemeden kırman"
                if raw.get("outcome") == "broke_early"
                else "sabır testinde %99'a rağmen sakin beklemen"
            )
        if game == "pulse_tempo":
            return (
                "hızlı nabız ritmini seçmen"
                if raw.get("choice") == "fast_132bpm"
                else "derin ve yavaş nabzı seçmen"
            )
        if game == "dark_lantern":
            return f"karanlıkta fenerle {raw.get('found_count', 0)}/3 iz araman"
        if game == "chaos_symmetry":
            return (
                "yamuk çerçeveleri tek tek simetrik hale getirmen"
                if int(raw.get("aligned_count") or 0) >= 2
                else "yamuk çerçeveleri kaotik haliyle bırakıp geçmen"
            )
    if ptype in ("visual_quad", "reflex_pair") and raw.get("label"):
        return f"\"{raw['label']}\" seçimini {speed_note} ({latency} ms) işaretlemen"
    return f"{sig.get('slug', 'sinyal')} etkileşimin"


def decode_session_signals(
    signals: list[dict[str, Any]],
    *,
    artifacts: dict[str, Any] | None = None,
    embed_fn: Callable[[list[str]], np.ndarray] | None = None,
    check_tokenizer: bool = True,
) -> tuple[tuple[DecodedObservation, ...], list[TextCalibrationResult]]:
    """Pre-freeze an entire session's raw signals into immutable DecodedObservation tuples.

    Running this once on the full session before inference/Shapley guarantees exact bitwise
    Null-Player invariance and eliminates within-coalition latency re-standardization drift.
    """
    if not signals:
        return (), []

    # 1. Compute within-player shifted-Wald log-decision-time median & MAD across non-arcade cards
    eff_log_times: list[float] = []
    per_sig_eff_t: list[float] = []
    for sig in signals:
        rt = max(0.0, float(sig.get("latency_ms", 2000)))
        ptype = str(sig.get("prompt_type", "visual_quad"))
        raw = sig.get("raw_choice") or {}
        char_count = int(raw.get("prompt_chars") or (28 if ptype == "reflex_pair" else 42))
        n_opt = 4 if ptype == "visual_quad" else 2
        t_er = shifted_wald_reading_floor_ms(char_count, n_opt)
        t_eff = _effective_decision_time_ms(rt, t_er)
        per_sig_eff_t.append(t_eff)
        if ptype in ("visual_quad", "reflex_pair"):
            eff_log_times.append(math.log(t_eff))

    if eff_log_times:
        arr_lt = np.array(eff_log_times, dtype=np.float64)
        mu_lt = float(np.median(arr_lt))
        mad_lt = max(0.35, 1.4826 * float(np.median(np.abs(arr_lt - mu_lt))))
    else:
        mu_lt = math.log(1500.0)
        mad_lt = 0.50

    observations: list[DecodedObservation] = []
    text_results: list[TextCalibrationResult] = []

    for idx, sig in enumerate(signals):
        ptype = str(sig.get("prompt_type", "visual_quad"))
        slug = str(sig.get("slug") or f"sig_{idx}")
        raw = sig.get("raw_choice") or {}
        rt_ms = max(0.0, float(sig.get("latency_ms", 2000)))
        change_count = max(0, int(sig.get("change_count", 0)))
        prompt_w = float(np.clip(float(sig.get("weight", 1.0)), 0.40, 1.80))

        # --- Arcade V2 Minigames ---
        if ptype == "minigame":
            game = str(raw.get("game") or "")
            if game == "flappy_choice":
                observations.extend(decode_flappy_choice(sig, idx, prompt_w))
                continue
            if game == "drift_choice":
                observations.extend(decode_drift_choice(sig, idx, prompt_w))
                continue
            if game == "pulse_tempo_v2":
                observations.extend(decode_pulse_tempo_v2(sig, idx, prompt_w))
                continue
            # Retired confounded games (balloon_risk / old dodge_confront) -> Null-Player if flagged
            if game in ("balloon_risk", "dodge_confront") and raw.get("skill_confound_flag"):
                continue

        # --- Free-Text Fill-Blank ---
        if ptype == "fill_blank":
            free_text = (sig.get("free_text") or "").strip()
            cal_res = project_free_text(
                free_text,
                artifacts=artifacts,
                embed_fn=embed_fn,
                check_tokenizer=check_tokenizer,
            )
            text_results.append(cal_res)
            lbl = _describe_standard_signal_tr(sig)
            if cal_res.abstained or not cal_res.emitted_axes:
                observations.append(
                    DecodedObservation(
                        signal_index=idx,
                        slug=slug,
                        prompt_type="fill_blank",
                        obs_kind="continuous_t",
                        a=np.zeros(len(AXIS_ORDER), dtype=np.float64),
                        choice=0,
                        y=0.0,
                        alpha=1.0,
                        b=0.0,
                        epsilon=0.50,
                        sigma_sq=10.0,
                        weight=0.0,
                        reliability=0.0,
                        is_null_player=True,
                        axis_summary={},
                        label_tr=lbl,
                    )
                )
            else:
                for axis_id, (y_val, sigma_sq) in cal_res.emitted_axes.items():
                    a_unit = np.zeros(len(AXIS_ORDER), dtype=np.float64)
                    a_unit[AXIS_INDEX[axis_id]] = 1.0
                    observations.append(
                        DecodedObservation(
                            signal_index=idx,
                            slug=slug,
                            prompt_type="fill_blank",
                            obs_kind="continuous_t",
                            a=a_unit,
                            choice=0,
                            y=y_val,
                            alpha=1.0,
                            b=0.0,
                            epsilon=0.0,
                            sigma_sq=sigma_sq,
                            weight=prompt_w,
                            reliability=cal_res.rho_text,
                            is_null_player=False,
                            axis_summary={axis_id: y_val},
                            label_tr=lbl,
                        )
                    )
            continue

        # --- Standard visual_quad / reflex_pair / legacy minigame ---
        delta_z = (math.log(per_sig_eff_t[idx]) - mu_lt) / mad_lt
        r_k = ddm_reliability_weight(rt_ms, delta_z, change_count)
        lbl = _describe_standard_signal_tr(sig)

        # True 4-option Multinomial 4PL when all 4 option loading vectors are supplied
        all_opts = raw.get("all_options")
        chosen_opt = raw.get("chosen_index")
        if (
            ptype == "visual_quad"
            and isinstance(all_opts, list)
            and len(all_opts) == 4
            and isinstance(chosen_opt, int)
            and 0 <= chosen_opt < 4
        ):
            mat = np.zeros((4, len(AXIS_ORDER)), dtype=np.float64)
            chosen_sum: dict[str, float] = {}
            for m_idx, opt_delta in enumerate(all_opts):
                vec, summ = _dict_to_axis_vec(opt_delta if isinstance(opt_delta, dict) else {})
                mat[m_idx] = vec
                if m_idx == chosen_opt:
                    chosen_sum = summ
            eps_m = float(np.clip(1.0 - r_k, 0.03, 0.45))
            observations.append(
                DecodedObservation(
                    signal_index=idx,
                    slug=slug,
                    prompt_type=ptype,
                    obs_kind="multinomial_4pl",
                    a=mat,
                    choice=chosen_opt,
                    y=0.0,
                    alpha=1.25,
                    b=0.0,
                    epsilon=eps_m,
                    sigma_sq=1.0,
                    weight=prompt_w,
                    reliability=round(r_k, 4),
                    is_null_player=False,
                    axis_summary=chosen_sum,
                    label_tr=lbl,
                )
            )
            continue

        # Binary 4PL for reflex_pair, visual_quad (chosen delta only), and legacy minigames
        axis_vec, axis_summary = _dict_to_axis_vec(sig.get("axis_delta"))
        norm_a = float(np.linalg.norm(axis_vec))
        if norm_a < 1e-8:
            continue

        # Scale loading direction gently so multi-axis cards match unit Blom scale
        eps_k = float(np.clip(0.50 - 0.46 * r_k, 0.03, 0.45))
        observations.append(
            DecodedObservation(
                signal_index=idx,
                slug=slug,
                prompt_type=ptype,
                obs_kind="binary_4pl",
                a=axis_vec,
                choice=1,  # axis_vec already carries signed chosen direction
                y=0.0,
                alpha=1.25,
                b=0.0,
                epsilon=eps_k,
                sigma_sq=1.0,
                weight=prompt_w,
                reliability=round(r_k, 4),
                is_null_player=False,
                axis_summary=axis_summary,
                label_tr=lbl,
            )
        )

    return tuple(observations), text_results
