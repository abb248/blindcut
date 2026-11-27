from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.db import fetch_categories, fetch_db_health, fetch_sample_titles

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
