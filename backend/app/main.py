import secrets
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.composer import compose_prompt_deck
from app.config import get_settings
from app.db import (
    create_room_record,
    fetch_active_prompts,
    fetch_candidate_titles,
    fetch_categories,
    fetch_collective_pulse,
    fetch_db_health,
    fetch_feedback_with_signals,
    fetch_room_state,
    fetch_sample_titles,
    fetch_session_by_id,
    finalize_room_winner,
    insert_feedback,
    insert_session_signals,
    join_room_record,
    save_member_mood,
    save_member_votes,
    save_room_consensus,
    update_prompt_weights,
    update_room_status,
)
from app.engine import (
    build_archetype,
    explain_recommendation,
    infer_latent_mood,
    recommend_windows,
)
from app.engine.calibration import compute_calibrated_weights
from app.engine.group import compute_group_consensus, resolve_room_votes
from app.engine.recommender import _parse_embedding
from app.schemas import (
    ComposeSessionRequest,
    CreateRoomRequest,
    FeedbackRequest,
    JoinRoomRequest,
    RefineSessionRequest,
    StartRoomRequest,
    SubmitRoomSignalsRequest,
    SubmitSessionRequest,
    VoteRoomRequest,
)

settings = get_settings()

app = FastAPI(
    title="Blindcut API",
    version="0.2.0",
    description="Subconscious movie & TV discovery engine powered by Bayesian-Mahalanobis inference, IPS/MMR, and Shapley XAI.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[settings.frontend_origin],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    try:
        db_status = fetch_db_health()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Database unavailable: {exc}") from exc

    return {
        "status": "ok",
        "service": "blindcut-api",
        "env": settings.app_env,
        "database": db_status,
    }


@app.get("/api/categories")
def list_categories() -> dict[str, Any]:
    try:
        categories = fetch_categories()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Failed to load categories: {exc}") from exc

    return {"categories": categories}


@app.get("/api/titles/sample")
def sample_titles(limit: int = 8) -> dict[str, Any]:
    try:
        titles = fetch_sample_titles(limit=limit)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Failed to load titles: {exc}") from exc

    return {"count": len(titles), "titles": titles}


@app.post("/api/sessions/compose")
def compose_session(req: ComposeSessionRequest) -> dict[str, Any]:
    try:
        all_prompts = fetch_active_prompts()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Failed to load prompts: {exc}") from exc

    deck = compose_prompt_deck(all_prompts, mode=req.mode, seen_slugs=req.seen_slugs)
    return {"mode": req.mode, "count": len(deck), "prompts": deck}


def _run_recommendation_pipeline(
    *,
    raw_signals: list[dict[str, Any]],
    local_hour: int,
    filters: dict[str, Any],
    exclude_title_ids: set[int] | None = None,
) -> tuple[Any, dict[str, Any], list[dict[str, Any]]]:
    mood = infer_latent_mood(raw_signals, local_hour=local_hour)
    max_runtime = filters.get("max_runtime")
    media_type = filters.get("media_type")
    provider_name = filters.get("provider_name")

    candidates = fetch_candidate_titles(
        mood.mood_embedding,
        limit=220,
        max_runtime=int(max_runtime) if max_runtime else None,
        media_type=str(media_type) if media_type else None,
        provider_name=str(provider_name) if provider_name else None,
    )
    recs = recommend_windows(candidates, mood, exclude_title_ids=exclude_title_ids)
    for rec in recs:
        rec["xai"] = explain_recommendation(rec, mood)

    archetype = build_archetype(mood, local_hour=local_hour)
    return mood, archetype, recs


@app.post("/api/sessions/submit")
def submit_session(req: SubmitSessionRequest) -> dict[str, Any]:
    raw_signals = [s.model_dump() for s in req.signals]
    avg_latency_ms = round(sum(s.latency_ms for s in req.signals) / len(req.signals))
    total_changes = sum(s.change_count for s in req.signals)

    try:
        mood, archetype, recs = _run_recommendation_pipeline(
            raw_signals=raw_signals,
            local_hour=req.local_hour,
            filters=req.filters,
        )
        posterior_axes = {k: v.to_dict() for k, v in mood.axes.items()}
        session_id = insert_session_signals(
            anon_user_id=req.anon_user_id,
            mode=req.mode,
            local_hour=req.local_hour,
            filters=req.filters,
            raw_signals=raw_signals,
            category_scores=posterior_axes,
            mood_embedding=mood.mood_embedding,
            recommendations=recs,
        )
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Inference pipeline failed: {exc}") from exc

    return {
        "session_id": session_id,
        "mode": req.mode,
        "signal_count": len(req.signals),
        "avg_latency_ms": avg_latency_ms,
        "total_changes": total_changes,
        "archetype": archetype,
        "posterior_axes": posterior_axes,
        "recommendations": recs,
    }


@app.post("/api/sessions/{session_id}/refine")
def refine_session(session_id: str, req: RefineSessionRequest) -> dict[str, Any]:
    try:
        sess = fetch_session_by_id(session_id)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Failed to load session: {exc}") from exc

    if not sess:
        raise HTTPException(status_code=404, detail="Session not found")

    try:
        mood, archetype, recs = _run_recommendation_pipeline(
            raw_signals=list(sess.get("raw_signals") or []),
            local_hour=int(sess.get("local_hour") or 21),
            filters=dict(sess.get("filters") or {}),
            exclude_title_ids=set(req.exclude_title_ids),
        )
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Refinement failed: {exc}") from exc

    return {
        "session_id": session_id,
        "archetype": archetype,
        "posterior_axes": {k: v.to_dict() for k, v in mood.axes.items()},
        "recommendations": recs,
    }


@app.post("/api/feedback")
def submit_feedback(req: FeedbackRequest) -> dict[str, Any]:
    try:
        fb_id = insert_feedback(
            session_id=req.session_id,
            title_id=req.title_id,
            window_type=req.window_type,
            verdict=req.verdict,
        )
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Failed to save feedback: {exc}") from exc

    return {"id": fb_id, "saved": True}


# ===================== PHASE 2: MULTIPLAYER FRIEND ROOMS =====================

ROOM_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"


def _generate_room_code() -> str:
    return "".join(secrets.choice(ROOM_ALPHABET) for _ in range(4))


def _serialize_room_response(state: dict[str, Any]) -> dict[str, Any]:
    room = state["room"]
    members = state["members"]
    consensus_blob = room.get("candidates")
    if isinstance(consensus_blob, dict):
        candidates = consensus_blob.get("candidates") or []
        compatibility = consensus_blob.get("compatibility")
        vibe_map_2d = consensus_blob.get("vibe_map_2d")
    else:
        candidates = []
        compatibility = None
        vibe_map_2d = None

    vote_summary = resolve_room_votes(members, candidates) if candidates else {"tally": {}}

    return {
        "code": room["code"].strip(),
        "host_anon_id": room["host_anon_id"],
        "mode": room["mode"],
        "status": room["status"],
        "winning_title_id": room.get("winning_title_id"),
        "members": [
            {
                "anon_user_id": m["anon_user_id"],
                "display_name": m["display_name"],
                "submitted": m.get("mood_embedding") is not None,
                "voted": bool(m.get("votes")),
            }
            for m in members
        ],
        "prompts": state["prompts"] if room["status"] == "playing" else [],
        "candidates": candidates,
        "compatibility": compatibility,
        "vibe_map_2d": vibe_map_2d,
        "vote_tally": vote_summary.get("tally", {}),
    }


@app.post("/api/rooms")
def create_room(req: CreateRoomRequest) -> dict[str, Any]:
    try:
        all_prompts = fetch_active_prompts()
        deck = compose_prompt_deck(all_prompts, mode=req.mode)
        prompt_ids = [p["id"] for p in deck]
        code = _generate_room_code()
        create_room_record(
            code=code,
            host_anon_id=req.host_anon_id,
            display_name=req.display_name.strip(),
            mode=req.mode,
            prompt_ids=prompt_ids,
        )
        state = fetch_room_state(code)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Failed to create room: {exc}") from exc

    return _serialize_room_response(state)


@app.post("/api/rooms/{code}/join")
def join_room(code: str, req: JoinRoomRequest) -> dict[str, Any]:
    clean_code = code.strip().upper()
    state = fetch_room_state(clean_code)
    if not state:
        raise HTTPException(status_code=404, detail="Room not found")
    if state["room"]["status"] not in ("lobby", "playing"):
        raise HTTPException(status_code=409, detail="Room already finished")

    join_room_record(
        code=clean_code,
        anon_user_id=req.anon_user_id,
        display_name=req.display_name.strip(),
    )
    updated = fetch_room_state(clean_code)
    return _serialize_room_response(updated)


@app.get("/api/rooms/{code}")
def get_room(code: str) -> dict[str, Any]:
    clean_code = code.strip().upper()
    state = fetch_room_state(clean_code)
    if not state:
        raise HTTPException(status_code=404, detail="Room not found")
    return _serialize_room_response(state)


@app.post("/api/rooms/{code}/start")
def start_room(code: str, req: StartRoomRequest) -> dict[str, Any]:
    clean_code = code.strip().upper()
    state = fetch_room_state(clean_code)
    if not state:
        raise HTTPException(status_code=404, detail="Room not found")
    if state["room"]["host_anon_id"] != req.host_anon_id:
        raise HTTPException(status_code=403, detail="Only the host can start the room")

    update_room_status(clean_code, "playing")
    updated = fetch_room_state(clean_code)
    return _serialize_room_response(updated)


@app.post("/api/rooms/{code}/submit")
def submit_room_signals(code: str, req: SubmitRoomSignalsRequest) -> dict[str, Any]:
    clean_code = code.strip().upper()
    state = fetch_room_state(clean_code)
    if not state:
        raise HTTPException(status_code=404, detail="Room not found")

    raw_signals = [s.model_dump() for s in req.signals]
    mood = infer_latent_mood(raw_signals, local_hour=req.local_hour)
    posterior_axes = {k: v.to_dict() for k, v in mood.axes.items()}

    session_id = insert_session_signals(
        anon_user_id=req.anon_user_id,
        mode=state["room"]["mode"],
        local_hour=req.local_hour,
        filters={"room_code": clean_code},
        raw_signals=raw_signals,
        category_scores=posterior_axes,
        mood_embedding=mood.mood_embedding,
        recommendations=[],
    )
    save_member_mood(
        code=clean_code,
        anon_user_id=req.anon_user_id,
        session_id=session_id,
        mood_embedding=mood.mood_embedding,
        category_scores=posterior_axes,
    )

    refreshed = fetch_room_state(clean_code)
    members = refreshed["members"]
    all_submitted = len(members) >= 1 and all(m.get("mood_embedding") is not None for m in members)

    if all_submitted:
        # Compute centroid embedding strictly for pgvector candidate recall, then run
        # exact Pareto + Rawlsian Least Misery + Nash Social Welfare over individual utilities.
        member_embs = [_parse_embedding(m["mood_embedding"]) for m in members]
        centroid = np.mean(np.vstack(member_embs), axis=0)
        centroid /= max(float(np.linalg.norm(centroid)), 1e-8)

        cand_pool = fetch_candidate_titles(centroid, limit=200)
        consensus = compute_group_consensus(members, cand_pool, top_k=5)
        save_room_consensus(clean_code, consensus)
        refreshed = fetch_room_state(clean_code)

    return _serialize_room_response(refreshed)


@app.post("/api/rooms/{code}/vote")
def vote_room(code: str, req: VoteRoomRequest) -> dict[str, Any]:
    clean_code = code.strip().upper()
    state = fetch_room_state(clean_code)
    if not state:
        raise HTTPException(status_code=404, detail="Room not found")

    super_vetoes = sum(1 for v in req.votes.values() if v == "super_veto")
    if super_vetoes > 1:
        raise HTTPException(status_code=400, detail="Only 1 super_veto allowed per member")

    save_member_votes(clean_code, req.anon_user_id, dict(req.votes))
    refreshed = fetch_room_state(clean_code)

    blob = refreshed["room"].get("candidates")
    candidates = blob.get("candidates", []) if isinstance(blob, dict) else []
    outcome = resolve_room_votes(refreshed["members"], candidates)
    if outcome["finished"] and outcome["winning_title_id"] is not None:
        finalize_room_winner(clean_code, int(outcome["winning_title_id"]))
        refreshed = fetch_room_state(clean_code)

    return _serialize_room_response(refreshed)


# ===================== PHASE 3: COLLECTIVE PULSE & CALIBRATION =====================

PULSE_PHRASES_TR: dict[str, tuple[str, str]] = {
    "patience_pacing": ("hızlı ve kinetik tempo", "yavaş açılan derin kurgu"),
    "tension_risk": ("yüksek gerilim ve adrenalin", "dingin ve güvenli atmosfer"),
    "atmosphere_light": ("aydınlık ve sıcak tonlar", "karanlık noir atmosfer"),
    "emotional_depth": ("derin duygusal katarsis", "hafif ve zeki mizah"),
    "cognitive_mystery": ("gizem ve zihinsel labirent", "akıcı yalın hikâye"),
    "order_chaos": ("sürreal kaos ve absürtlük", "simetrik ve düzenli estetik"),
    "escapism_realism": ("başka bir evrene kaçış", "gerçekçi insan hikâyeleri"),
    "social_warmth": ("sıcak ekip enerjisi", "yalnız gece gözlemi"),
}


@app.get("/api/pulse/today")
def collective_pulse() -> dict[str, Any]:
    try:
        stats = fetch_collective_pulse(days=7)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Failed to compute pulse: {exc}") from exc

    pos_tr, neg_tr = PULSE_PHRASES_TR.get(
        stats["dominant_axis"], ("keşif modu", "gece dinginliği")
    )
    mood_phrase = pos_tr if stats["dominant_pole"] == "positive" else neg_tr
    return {
        **stats,
        "mood_phrase_tr": mood_phrase,
    }


@app.post("/api/calibration/run")
def run_weight_calibration() -> dict[str, Any]:
    try:
        rows = fetch_feedback_with_signals(limit=500)
        calibrated = compute_calibrated_weights(rows)
        updated = update_prompt_weights({slug: v["weight"] for slug, v in calibrated.items()})
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Calibration failed: {exc}") from exc

    return {
        "feedback_analyzed": len(rows),
        "prompts_updated": updated,
        "details": calibrated,
    }
