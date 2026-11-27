from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.composer import compose_prompt_deck
from app.config import get_settings
from app.db import (
    fetch_active_prompts,
    fetch_categories,
    fetch_db_health,
    fetch_sample_titles,
    insert_session_signals,
)
from app.schemas import ComposeSessionRequest, SubmitSessionRequest

settings = get_settings()

app = FastAPI(
    title="Blindcut API",
    version="0.1.0",
    description="Subconscious movie & TV discovery engine powered by behavioral signals and pgvector.",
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


@app.post("/api/sessions/submit")
def submit_session(req: SubmitSessionRequest) -> dict[str, Any]:
    # Provisional per-axis signal aggregation (Basamak 5 replaces this with full
    # Bayesian-Mahalanobis + IPS/MMR + Shapley XAI engine using the exact same payload).
    axis_sums: dict[str, float] = {}
    axis_counts: dict[str, int] = {}
    for sig in req.signals:
        for axis_id, delta in sig.axis_delta.items():
            clamped = max(-1.0, min(1.0, float(delta)))
            axis_sums[axis_id] = axis_sums.get(axis_id, 0.0) + clamped
            axis_counts[axis_id] = axis_counts.get(axis_id, 0) + 1

    provisional_scores = {
        axis_id: round(axis_sums[axis_id] / axis_counts[axis_id], 3)
        for axis_id in axis_sums
    }
    avg_latency_ms = round(sum(s.latency_ms for s in req.signals) / len(req.signals))
    total_changes = sum(s.change_count for s in req.signals)

    try:
        session_id = insert_session_signals(
            anon_user_id=req.anon_user_id,
            mode=req.mode,
            local_hour=req.local_hour,
            filters=req.filters,
            raw_signals=[s.model_dump() for s in req.signals],
            category_scores=provisional_scores,
        )
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Failed to save session: {exc}") from exc

    return {
        "session_id": session_id,
        "mode": req.mode,
        "signal_count": len(req.signals),
        "avg_latency_ms": avg_latency_ms,
        "total_changes": total_changes,
        "provisional_axes": provisional_scores,
    }
