"""Pydantic request/response schemas for Blindcut API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

PlayMode = Literal["quick", "standard", "deep"]
PromptType = Literal["visual_quad", "minigame", "reflex_pair", "fill_blank"]
WindowType = Literal["core_match", "blindspot", "hidden_gem", "counter_mood", "group_pick"]
FeedbackVerdict = Literal["hit", "miss", "already_watched_liked", "already_watched_disliked"]


class ComposeSessionRequest(BaseModel):
    mode: PlayMode = "standard"
    seen_slugs: list[str] = Field(default_factory=list, max_length=200)


class SignalItem(BaseModel):
    prompt_id: str
    slug: str
    category_id: str
    prompt_type: PromptType
    latency_ms: int = Field(ge=0, le=120_000)
    change_count: int = Field(default=0, ge=0, le=100)
    axis_delta: dict[str, float] = Field(default_factory=dict)
    raw_choice: dict[str, Any] = Field(default_factory=dict)
    free_text: str | None = Field(default=None, max_length=200)


class SubmitSessionRequest(BaseModel):
    anon_user_id: str = Field(min_length=4, max_length=80)
    mode: PlayMode = "standard"
    local_hour: int = Field(ge=0, le=23)
    filters: dict[str, Any] = Field(default_factory=dict)
    signals: list[SignalItem] = Field(min_length=1, max_length=30)


class FeedbackRequest(BaseModel):
    session_id: str = Field(min_length=8, max_length=80)
    title_id: int = Field(ge=1)
    window_type: WindowType
    verdict: FeedbackVerdict


class RefineSessionRequest(BaseModel):
    exclude_title_ids: list[int] = Field(default_factory=list, max_length=100)


VoteChoice = Literal["up", "down", "super_veto"]


class CreateRoomRequest(BaseModel):
    host_anon_id: str = Field(min_length=4, max_length=80)
    display_name: str = Field(min_length=1, max_length=32)
    mode: PlayMode = "quick"


class JoinRoomRequest(BaseModel):
    anon_user_id: str = Field(min_length=4, max_length=80)
    display_name: str = Field(min_length=1, max_length=32)


class StartRoomRequest(BaseModel):
    host_anon_id: str = Field(min_length=4, max_length=80)


class SubmitRoomSignalsRequest(BaseModel):
    anon_user_id: str = Field(min_length=4, max_length=80)
    local_hour: int = Field(ge=0, le=23)
    signals: list[SignalItem] = Field(min_length=1, max_length=30)


class VoteRoomRequest(BaseModel):
    anon_user_id: str = Field(min_length=4, max_length=80)
    votes: dict[str, VoteChoice] = Field(min_length=1, max_length=10)
