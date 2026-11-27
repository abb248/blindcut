"""Module 2: Online Free-Text Calibration (3-Stage Anti-Bias, OOD, Negation & 376D Orthogonal Residual).

Fixes v1 P0-3 ("gül"/"kan" cone bias & escapism hallucination) and P0-8 (long Turkish sentence crash).
Zero live LLM API calls; runs in ~10 ms on CPU via ONNX FastEmbed + offline ABTT/Null-Bank artifacts.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from pipeline.embedder import AXIS_ORDER, load_v2_artifacts

# Explicit TR / EN refusal, indifference, or negation regex (ALGORITHM_V2_SPEC §2.1)
REFUSAL_NEGATION_RE = re.compile(
    r"\b(bilmiyorum|bilmem|fark etmez|farketmez|hiçbir şey|hicbir sey|değil|degil|yok|"
    r"olmasın|olmasin|olmayan|istemiyorum|istemem|asla|sakın|sakin|hariç|haric|"
    r"not|never|without|nothing|idk|none)\b|hiç\s+\S+.*m[ae](s[ıi]n|y[ıi]m)?",
    flags=re.IGNORECASE | re.UNICODE,
)

TURKISH_VOWELS = frozenset("aeıioöuü")
TURKISH_ALPHA_EXTRA = frozenset("çğıöşüâîû")

SHORT_CLOZE_TEMPLATE = "Şu anki ruh halim ve atmosferim: {x}."
PHRASE_CLOZE_TEMPLATE = "Bu gece izlemek istediğim his ve hikâye: {x}."
SHORT_STEM_WORDS = frozenset({"şu", "anki", "ruh", "halim", "ve", "atmosferim"})


@dataclass(frozen=True)
class TextCalibrationResult:
    abstained: bool
    reason: str
    emitted_axes: dict[str, tuple[float, float]]  # axis_id -> (y_val, sigma_sq)
    residual_vec_orth: np.ndarray | None  # shape (384,), unit vector in V^perp
    rho_text: float
    z_scores: dict[str, float]
    bucket: str
    n_content: int
    raw_text: str


def _tr_lower(text: str) -> str:
    """Turkish-aware lowercasing so 'İ' -> 'i' and 'I' -> 'ı'."""
    return text.replace("İ", "i").replace("I", "ı").lower()


def _is_alpha_char(ch: str) -> bool:
    return ch.isalpha() or ch in TURKISH_ALPHA_EXTRA


def _check_lexical_and_gibberish(text: str) -> tuple[bool, str, list[str]]:
    """Stage 1 lexical, gibberish, and negation/refusal gate."""
    cleaned = unicodedata.normalize("NFC", text or "").strip()
    if not cleaned:
        return False, "empty", []

    lowered = _tr_lower(cleaned)
    if REFUSAL_NEGATION_RE.search(lowered):
        return False, "negation_or_refusal", []

    non_ws = [c for c in lowered if not c.isspace()]
    if not non_ws:
        return False, "empty", []

    alpha_chars = [c for c in non_ws if _is_alpha_char(c)]
    if len(alpha_chars) < 2:
        return False, "too_few_alpha", []

    alpha_ratio = len(alpha_chars) / len(non_ws)
    if alpha_ratio < 0.65:
        return False, "low_alpha_ratio", []

    # Character repetition > 3 (e.g. "aaaa", "hhhhh")
    if re.search(r"(.)\1{3,}", lowered):
        return False, "char_repeat", []

    words = re.findall(r"[a-zçğıöşüâîû]+", lowered)
    if not words:
        return False, "no_words", []

    # Consonant run > 4 in any word (e.g., "asdfghj", "kjhfgd")
    for w in words:
        cons_run = 0
        for ch in w:
            if ch in TURKISH_VOWELS:
                cons_run = 0
            else:
                cons_run += 1
                if cons_run > 4:
                    return False, "consonant_run", []

    # Vowel ratio check for texts with >= 4 alphabetic chars
    if len(alpha_chars) >= 4:
        vowel_count = sum(1 for c in alpha_chars if c in TURKISH_VOWELS)
        vowel_ratio = vowel_count / len(alpha_chars)
        if vowel_ratio < 0.15 or vowel_ratio > 0.85:
            return False, "abnormal_vowel_ratio", []

    return True, "ok", words


def _count_sentencepiece_tokens(text: str) -> int | None:
    """Count SentencePiece subword tokens using FastEmbed's loaded tokenizer if available."""
    try:
        from pipeline.embedder import get_embedder

        embedder = get_embedder()
        model = getattr(embedder, "model", None)
        tokenizer = getattr(model, "tokenizer", None)
        if tokenizer is not None:
            enc = tokenizer.encode(text)
            return len(enc.ids)
    except (ImportError, AttributeError, RuntimeError, ValueError):
        return None
    return None


def _embed_with_chunk_pooling(
    wrapped_text: str,
    raw_words: list[str],
    embed_fn: Callable[[list[str]], np.ndarray],
    token_count: int | None,
) -> np.ndarray:
    """Embed text; apply 2-chunk mean pooling if > 100 SentencePiece tokens (P0-8 lock)."""
    need_chunking = (token_count is not None and token_count > 100) or len(raw_words) > 65
    if need_chunking and len(raw_words) >= 8:
        mid = len(raw_words) // 2
        part_a = " ".join(raw_words[:mid])
        part_b = " ".join(raw_words[mid:])
        chunks = [
            PHRASE_CLOZE_TEMPLATE.format(x=part_a),
            PHRASE_CLOZE_TEMPLATE.format(x=part_b),
        ]
        vecs = np.asarray(embed_fn(chunks), dtype=np.float32)
        pooled = np.mean(vecs, axis=0)
        return pooled / max(float(np.linalg.norm(pooled)), 1e-8)

    vec = np.asarray(embed_fn([wrapped_text])[0], dtype=np.float32)
    return vec / max(float(np.linalg.norm(vec)), 1e-8)


def _abstain(reason: str, raw_text: str = "", bucket: str = "short") -> TextCalibrationResult:
    return TextCalibrationResult(
        abstained=True,
        reason=reason,
        emitted_axes={},
        residual_vec_orth=None,
        rho_text=0.0,
        z_scores={a: 0.0 for a in AXIS_ORDER},
        bucket=bucket,
        n_content=0,
        raw_text=raw_text,
    )


def project_free_text(
    text: str | None,
    *,
    artifacts: dict[str, Any] | None = None,
    embed_fn: Callable[[list[str]], np.ndarray] | None = None,
    check_tokenizer: bool = True,
) -> TextCalibrationResult:
    """3-stage online free-text calibration into `continuous_t` axes + 376D V^perp residual."""
    raw = (text or "").strip()
    if not raw:
        return _abstain("empty", raw)

    # Cap safety guard matching schema max_length=600
    raw = raw[:600]

    # Stage 1: Lexical / Gibberish / Negation Gate
    passed, reason, words = _check_lexical_and_gibberish(raw)
    if not passed:
        return _abstain(reason, raw)

    # SentencePiece fragmentation gate (tokens_per_word > 4.0 catches mashed keyboard gibberish)
    token_count: int | None = None
    if check_tokenizer and embed_fn is None:
        token_count = _count_sentencepiece_tokens(raw)
        if token_count is not None:
            # Subtract 2 special tokens ([CLS], [SEP])
            effective_tokens = max(1, token_count - 2)
            if (effective_tokens / max(1, len(words))) > 4.0:
                return _abstain("high_subword_fragmentation", raw)

    # Resolve artifacts & embedder
    if artifacts is None:
        try:
            artifacts = load_v2_artifacts()
        except FileNotFoundError:
            return _abstain("missing_v2_artifacts", raw)

    if embed_fn is None:
        from pipeline.embedder import embed_texts

        embed_fn = embed_texts

    # Stage 2: Grammar-Safe Cloze Wrapping & Length-Stratified Control-Variate Delta
    stem_overlap = sum(1 for w in words if w in SHORT_STEM_WORDS)
    if len(words) <= 4 and stem_overlap < 2:
        bucket = "short"
        wrapped = SHORT_CLOZE_TEMPLATE.format(x=raw)
    else:
        bucket = "phrase"
        wrapped = PHRASE_CLOZE_TEMPLATE.format(x=raw)

    e_wrapped = _embed_with_chunk_pooling(wrapped, words, embed_fn, token_count)

    U2 = np.asarray(artifacts["U2"], dtype=np.float32)  # (384, 2)
    V_poles = np.asarray(artifacts["V_poles"], dtype=np.float32)  # (384, 8)
    Q_V = np.asarray(artifacts["Q_V"], dtype=np.float32)  # (384, 8)

    bank_mean = np.asarray(artifacts[f"{bucket}_bank_mean"], dtype=np.float32)
    bank_raw = np.asarray(artifacts[f"{bucket}_bank_raw"], dtype=np.float32)
    med_norm = float(artifacts[f"{bucket}_median_norm"])
    tau_ood = float(artifacts[f"{bucket}_tau_ood"])
    mu_null = np.asarray(artifacts[f"{bucket}_mu_null"], dtype=np.float64)
    std_null = np.asarray(artifacts[f"{bucket}_std_null"], dtype=np.float64)
    cov_null_inv = np.asarray(artifacts[f"{bucket}_cov_null_inv"], dtype=np.float64)

    # Post-embedding OOD check against null bank
    max_bank_cos = float(np.max(bank_raw @ e_wrapped))
    if max_bank_cos < tau_ood:
        return _abstain("ood_embedding", raw, bucket)

    # Unnormalized ABTT delta relative to length-stratified bank mean
    diff = e_wrapped - bank_mean
    delta_e = diff - (diff @ U2) @ U2.T
    delta_norm = float(np.linalg.norm(delta_e))
    if delta_norm < 1e-6:
        return _abstain("zero_delta", raw, bucket)

    rho_e = delta_norm / max(med_norm, 1e-4)

    # Subspace coherence gate: ||Q_V^T delta_e|| / (||delta_e|| + 1e-8) >= 0.22
    subspace_proj = Q_V.T @ delta_e
    subspace_ratio = float(np.linalg.norm(subspace_proj)) / (delta_norm + 1e-8)
    if subspace_ratio < 0.22:
        return _abstain("low_subspace_coherence", raw, bucket)

    # Stage 3: FWER Joint Gate, Soft-Thresholded continuous_t Emission & 376D Orthogonal Residual
    raw_proj = (delta_e @ V_poles).astype(np.float64)
    z = (raw_proj - mu_null) / np.maximum(std_null, 1e-4)
    z_scores = {axis_id: round(float(z[i]), 4) for i, axis_id in enumerate(AXIS_ORDER)}

    abs_z = np.abs(z)
    z_max = float(np.max(abs_z))
    mahal_q = float(z @ cov_null_inv @ z)

    passes_fwer = (z_max >= 1.85) or (z_max >= 1.50 and mahal_q >= 13.4)
    if not passes_fwer:
        return TextCalibrationResult(
            abstained=True,
            reason="low_snr_null",
            emitted_axes={},
            residual_vec_orth=None,
            rho_text=0.0,
            z_scores=z_scores,
            bucket=bucket,
            n_content=len(words),
            raw_text=raw,
        )

    # Emit top-2 (max 3) axes with |z_j| >= 1.50
    n_content = max(1, len(words))
    ranked_indices = np.argsort(-abs_z)
    emitted: dict[str, tuple[float, float]] = {}

    for idx in ranked_indices:
        if len(emitted) >= 3:
            break
        zi = float(z[idx])
        if abs(zi) < 1.50:
            break
        # Soft-thresholded magnitude
        y_val = float(np.clip(math.copysign(max(0.0, abs(zi) - 1.25), zi), -2.0, 2.0))
        if abs(y_val) < 1e-4:
            continue
        sigma_sq = (
            0.65
            * (1.0 + 1.2 / n_content)
            * (1.0 + 1.0 / (rho_e * rho_e + 0.1))
            * (1.0 + 1.0 / (y_val * y_val + 0.25))
        )
        emitted[AXIS_ORDER[int(idx)]] = (round(y_val, 4), round(float(sigma_sq), 4))

    if not emitted:
        return _abstain("below_soft_threshold", raw, bucket)

    # 376D orthogonal complement residual (zero double-counting with 8D psychometric axes)
    orth = delta_e - Q_V @ (Q_V.T @ delta_e)
    orth_norm = float(np.linalg.norm(orth))
    residual_orth = (orth / orth_norm).astype(np.float32) if orth_norm > 1e-6 else None

    sig_z = 1.0 / (1.0 + math.exp(-1.8 * (z_max - 1.75)))
    rho_text = float((1.0 - math.exp(-n_content / 2.5)) * sig_z * min(1.0, rho_e))
    rho_text = float(np.clip(rho_text, 0.0, 1.0))

    return TextCalibrationResult(
        abstained=False,
        reason="ok",
        emitted_axes=emitted,
        residual_vec_orth=residual_orth,
        rho_text=round(rho_text, 4),
        z_scores=z_scores,
        bucket=bucket,
        n_content=n_content,
        raw_text=raw,
    )
