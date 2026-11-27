import numpy as np

from app.engine.bayesian import AXIS_ORDER
from app.engine.group import (
    compute_group_consensus,
    compute_pareto_frontier,
    hybrid_nash_least_misery,
    project_2d_svd,
    resolve_room_votes,
)


def _member(name: str, mood_dict: dict[str, float], emb: list[float]) -> dict:
    return {
        "anon_user_id": f"u_{name.lower()}",
        "display_name": name,
        "mood_embedding": emb,
        "category_scores": {
            a: {"mean": mood_dict.get(a, 0.0), "variance": 0.15} for a in AXIS_ORDER
        },
        "votes": {},
    }


def test_pareto_frontier_filters_strictly_dominated_candidates():
    # Candidate 0: (0.9, 0.2), Candidate 1: (0.6, 0.6), Candidate 2: (0.5, 0.5) [dominated by 1]
    u = np.array([[0.9, 0.2], [0.6, 0.6], [0.5, 0.5]])
    frontier = compute_pareto_frontier(u)
    assert set(frontier) == {0, 1}


def test_nash_least_misery_prefers_fair_bridge_over_polarizing_pick():
    polarizing = np.array([0.98, 0.12])  # avg = 0.55, but friend B hates it!
    fair_bridge = np.array([0.72, 0.70])  # balanced bridge

    u_pol, lm_pol, nash_pol = hybrid_nash_least_misery(polarizing)
    u_bridge, lm_bridge, nash_bridge = hybrid_nash_least_misery(fair_bridge)

    assert u_bridge > u_pol
    assert lm_bridge > lm_pol
    assert nash_bridge > nash_pol


def test_group_consensus_picks_bridge_and_produces_2d_svd_map():
    emb = (np.ones(384, dtype=np.float32) / np.sqrt(384)).tolist()
    alice = _member("Ahmet", {"atmosphere_light": -0.9, "tension_risk": 0.9}, emb)
    bob = _member("Ece", {"atmosphere_light": 0.9, "tension_risk": -0.9}, emb)

    candidates = [
        {
            "id": 1,
            "tmdb_id": 101,
            "media_type": "movie",
            "title": "Pure Horror",
            "release_year": 2020,
            "runtime_minutes": 100,
            "genres": ["Horror"],
            "vote_average": 7.5,
            "vote_count": 1000,
            "vibe_axes": {"atmosphere_light": -0.95, "tension_risk": 0.95},
            "embedding": emb,
        },
        {
            "id": 2,
            "tmdb_id": 102,
            "media_type": "movie",
            "title": "Dark Comedy Bridge",
            "release_year": 2021,
            "runtime_minutes": 112,
            "genres": ["Comedy", "Thriller"],
            "vote_average": 7.8,
            "vote_count": 2000,
            "vibe_axes": {"atmosphere_light": 0.0, "tension_risk": 0.05},
            "embedding": emb,
        },
        {
            "id": 3,
            "tmdb_id": 103,
            "media_type": "movie",
            "title": "Pure RomCom",
            "release_year": 2019,
            "runtime_minutes": 95,
            "genres": ["Romance", "Comedy"],
            "vote_average": 7.5,
            "vote_count": 1000,
            "vibe_axes": {"atmosphere_light": 0.95, "tension_risk": -0.95},
            "embedding": emb,
        },
    ]

    result = compute_group_consensus([alice, bob], candidates, top_k=3)
    assert result["candidates"][0]["title_id"] == 2  # Dark Comedy Bridge beats polarizing extremes!
    assert result["compatibility"]["most_opposite"]["compatibility_percent"] < 20

    vmap = result["vibe_map_2d"]
    assert len(vmap["members"]) == 2
    assert len(vmap["candidates"]) == 3
    for pt in vmap["members"] + vmap["candidates"]:
        assert -1.0 <= pt["x"] <= 1.0
        assert -1.0 <= pt["y"] <= 1.0

    # Direct SVD check
    m_pts, c_pts = project_2d_svd([np.array([1.0] * 8), np.array([-1.0] * 8)], [np.zeros(8)])
    assert len(m_pts) == 2 and len(c_pts) == 1


def test_secret_veto_disqualifies_and_unanimous_wins():
    cands = [
        {"title_id": 10, "group_match_percent": 90},
        {"title_id": 20, "group_match_percent": 82},
    ]
    members_veto = [
        {"anon_user_id": "a", "votes": {"10": "up", "20": "up"}},
        {"anon_user_id": "b", "votes": {"10": "super_veto", "20": "up"}},
    ]
    res = resolve_room_votes(members_veto, cands)
    assert res["finished"] is True
    assert res["winning_title_id"] == 20
    assert res["tally"]["10"]["vetoed"] is True
    assert res["reason"] == "unanimous"
