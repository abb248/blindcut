from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.composer import compose_prompt_deck
from app.config import get_settings
from app.db import (
    fetch_active_prompts,
    fetch_candidate_titles,
    fetch_categories,
    fetch_db_health,
    fetch_sample_titles,
    fetch_session_by_id,
    insert_feedback,
    insert_session_signals,
)
from app.engine import (
    build_archetype,
    explain_recommendation,
    infer_latent_mood,
    recommend_windows,
)
from app.schemas import (
    ComposeSessionRequest,
    FeedbackRequest,
    RefineSessionRequest,
    SubmitSessionRequest,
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

    candidates = fetch_candidate_titles(
        mood.mood_embedding,
        limit=220,
        max_runtime=int(max_runtime) if max_runtime else None,
        media_type=str(media_type) if media_type else None,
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
