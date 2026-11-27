"""Blindcut Algorithm v2 Mathematical Inference & Explainable Recommendation Engine."""

from app.engine.archetypes import build_archetype
from app.engine.bayesian import AXIS_ORDER, infer_latent_mood
from app.engine.recommender import build_catalog_matrix, recommend_windows
from app.engine.text_calibration import project_free_text
from app.engine.xai import explain_all_windows, explain_recommendation

__all__ = [
    "AXIS_ORDER",
    "build_archetype",
    "build_catalog_matrix",
    "explain_all_windows",
    "explain_recommendation",
    "infer_latent_mood",
    "project_free_text",
    "recommend_windows",
]
