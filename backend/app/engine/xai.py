"""Shapley-Style Additive Signal Attribution (XAI) & Turkish Cinematic Archetype Generator."""

from __future__ import annotations

from typing import Any

from app.engine.bayesian import AXIS_ORDER, MoodInferenceResult

AXIS_PHRASES_TR: dict[str, tuple[str, str]] = {
    "patience_pacing": ("hızlı ve kinetik tempo", "yavaş açılan derin kurgu (slow-burn)"),
    "tension_risk": ("bıçak sırtı gerilim ve yüksek risk", "dingin ve güvenli atmosfer"),
    "atmosphere_light": ("aydınlık ve sıcak görsel doku", "karanlık, gölgeli ve noir atmosfer"),
    "emotional_depth": ("katartik ve içine işleyen duygusal ağırlık", "hafif, zeki ve nefes aldıran ton"),
    "cognitive_mystery": ("katmanlı gizem ve zihinsel labirent", "doğrudan akan yalın anlatı"),
    "order_chaos": ("sürreal, öngörülemez kaos", "simetrik ve kontrollü estetik"),
    "escapism_realism": ("başka bir evrene kaçış", "ayakları yere basan gerçekçilik"),
    "social_warmth": ("sıcak ekip enerjisi ve diyalog", "yalnız ve içe dönük odak"),
}

WINDOW_INTROS_TR: dict[str, str] = {
    "core_match": "Bilinçaltı vektörünle en sıkı hizalanan tam isabet:",
    "blindspot": "Normalde ilk tıklayacağın tür olmayabilir ama gizli sinyallerin buraya çıktı:",
    "hidden_gem": "Popülerlik filtresini kırıp sadece ruh haline göre çıkardığımız gizli cevher:",
    "counter_mood": "Mevcut yoğunluğundan çıkıp nefes alman için hesaplanan zıt terapi:",
}


def _describe_signal_tr(sig: dict[str, Any]) -> str:
    ptype = sig.get("prompt_type")
    raw = sig.get("raw_choice") or {}
    latency = int(sig.get("latency_ms") or 0)
    speed_note = "tereddütsüz" if latency < 1400 else ("düşünerek" if latency > 3800 else "net")

    if ptype == "fill_blank" and sig.get("free_text"):
        return f"Boşluğa \"{sig['free_text']}\" yazman"
    if ptype == "minigame":
        game = raw.get("game")
        if game == "patience_99":
            return (
                "sabır testinde %99'u beklemeden kırman"
                if raw.get("outcome") == "broke_early"
                else "sabır testinde %99'a rağmen sakin beklemen"
            )
        if game == "balloon_risk":
            return (
                "balonu patlayana kadar zorlaman"
                if raw.get("popped")
                else f"balonu %{raw.get('inflation', 50)} seviyesinde bırakman"
            )
        if game == "pulse_tempo":
            return (
                "hızlı nabız ritmini seçmen"
                if raw.get("choice") == "fast_132bpm"
                else "derin ve yavaş nabzı seçmen"
            )
        if game == "dodge_confront":
            return (
                "yaklaşan engele kafa tutup parçalaman"
                if raw.get("action") == "confront"
                else "yaklaşan engelden yana kayıp kaçınman"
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


def explain_recommendation(
    rec_item: dict[str, Any],
    mood: MoodInferenceResult,
) -> dict[str, Any]:
    """Compute exact precision-weighted additive (Shapley-style) signal attributions phi_k.

    Because the posterior mean is a precision-weighted linear combination of signals, each signal k's
    exact marginal alignment with the recommended title vector x_i along every observed axis j is:

        phi_k(i) = sum_j (tau_k / Lambda_j) * (y_{k,j} * x_{i,j})

    By linearity, sum_k phi_k(i) + phi_prior(i) equals the exact dot-alignment <mu_post, x_i>.
    """
    title_axes = rec_item["title"].get("vibe_axes") or {}
    x_vec = {a: float(title_axes.get(a, 0.0)) for a in AXIS_ORDER}

    # For counter_mood we evaluate alignment against the reflected therapy target
    window_type = rec_item["window_type"]
    flip_set = {"atmosphere_light", "tension_risk", "emotional_depth"} if window_type == "counter_mood" else set()

    attributions: list[dict[str, Any]] = []
    for sig in mood.enriched_signals:
        tau = float(sig.get("precision", 1.0))
        delta = sig.get("axis_delta") or {}
        if not delta:
            continue

        phi_total = 0.0
        best_axis = None
        best_axis_contrib = -999.0

        for axis_id, y_val in delta.items():
            if axis_id not in mood.axes:
                continue
            post_prec = max(mood.axes[axis_id].precision, 1e-4)
            target_x = -x_vec[axis_id] if axis_id in flip_set else x_vec[axis_id]
            contrib = (tau / post_prec) * float(y_val) * target_x
            phi_total += contrib
            if contrib > best_axis_contrib:
                best_axis_contrib = contrib
                best_axis = axis_id

        if best_axis is not None:
            attributions.append(
                {
                    "slug": sig.get("slug"),
                    "prompt_type": sig.get("prompt_type"),
                    "axis_id": best_axis,
                    "phi": round(phi_total, 4),
                    "signal_tr": _describe_signal_tr(sig),
                }
            )

    attributions.sort(key=lambda a: a["phi"], reverse=True)
    top_drivers = attributions[:3]

    # Pick strongest aligned axis phrase weighted by normalized confidence
    dom_axis = max(
        AXIS_ORDER,
        key=lambda a: abs(mood.axes[a].mean) * mood.axes[a].confidence,
    )
    dom_val = mood.axes[dom_axis].mean
    pos_phrase, neg_phrase = AXIS_PHRASES_TR[dom_axis]
    craving = pos_phrase if dom_val >= 0 else neg_phrase

    intro = WINDOW_INTROS_TR.get(window_type, "Sinyallerine göre seçildi:")
    if top_drivers:
        reasons = ", ".join(d["signal_tr"] for d in top_drivers[:2])
        narrative_tr = f"{intro} {reasons} şu an özellikle {craving} aradığını gösterdi."
    else:
        narrative_tr = f"{intro} Şu anki profilin {craving} eksenine çekiliyor."

    return {
        "narrative_tr": narrative_tr,
        "top_attributions": top_drivers,
        "dominant_axis": dom_axis,
    }


def build_archetype(mood: MoodInferenceResult, local_hour: int) -> dict[str, Any]:
    """Generate a memorable Turkish nocturnal/cinematic mood archetype + summary metrics."""
    m = {a: mood.axes[a].mean for a in AXIS_ORDER}
    conflicts = [a for a in AXIS_ORDER if mood.axes[a].conflict_detected]

    if m["atmosphere_light"] < -0.25 and m["cognitive_mystery"] > 0.2:
        name = "Gece Labirenti Çözücüsü"
        tagline = "Yüzeydeki cevaba değil, gölgedeki detaya bakıyorsun."
    elif m["tension_risk"] > 0.35 and m["patience_pacing"] > 0.2:
        name = "Bıçak Sırtı Kinetiği"
        tagline = "Beklemeye tahammülün yok — ilk dakikadan nabız yükselsin istiyorsun."
    elif m["patience_pacing"] < -0.25 and m["emotional_depth"] > 0.2:
        name = "Ağır Çekim Melankoli"
        tagline = "Gürültüden uzak, içine işleyen ve acele etmeyen bir hikâye arıyorsun."
    elif m["order_chaos"] > 0.3 and m["escapism_realism"] > 0.15:
        name = "Sürreal Kaçış Yolcusu"
        tagline = "Klasik kalıplar bu gece dar geliyor; tuhaf ve özgün bir evren lazım."
    elif m["social_warmth"] > 0.3 and m["atmosphere_light"] > 0.1:
        name = "Sıcak Diyalog Avcısı"
        tagline = "İyi yazılmış karakterler, zeki atışmalar ve nefes aldıran bir enerji."
    elif local_hour >= 23 or local_hour <= 4:
        name = f"Saat {local_hour:02d}:00 Gözlemcisi"
        tagline = "Gece sessizliğinde katmanlı, atmosferi güçlü bir sinema anı."
    else:
        name = "Dengeli Kaşif"
        tagline = "Ne fazla ağır ne fazla yüzeysel — tam kararında bir keşif eşiğindesin."

    return {
        "name": name,
        "tagline": tagline,
        "mean_confidence": mood.mean_confidence,
        "total_entropy": mood.total_entropy,
        "conflicted_axes": conflicts,
    }
