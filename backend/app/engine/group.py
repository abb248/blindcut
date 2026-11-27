"""Module 5.4: Game-Theoretic Group Consensus Engine (Algorithm v2).

Implements ALGORITHM_V2_SPEC §5.4:
1. Exact full-catalog |G| x N utility matrix (zero polarized-centroid recall blindness).
2. Outlier- & Noise-Proof [P10, P95] Kalai-Smorodinsky normalization + Information-Gain
   weighted CES / Atkinson Social Welfare (rho = -1.5).
3. NSGA-II non-dominated fronts + Strictly-PD Conditional DPP Top-5 slate.
4. Budgeted Secret Ballot (max 1 super_veto per member) & Member-Anchored 2D SVD Map.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from app.engine.bayesian import AXIS_ORDER, build_correlated_prior
from app.engine.recommender import (
    CatalogMatrix,
    build_catalog_matrix,
    compute_core_utility_single,
    dpp_marginal_gain,
)
from pipeline.embedder import load_v2_artifacts

CES_RHO = -1.5
GROUP_DPP_BETA = 0.18


def _member_profile(member: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, float]:
    """Extract (mu_u (8,), Sigma_u (8,8), info_gain_w) from a room member record."""
    scores = member.get("category_scores") or {}
    mean = np.array(
        [
            float(
                (scores.get(a) or {}).get(
                    "z_mean",
                    (scores.get(a) or {}).get("mean", 0.0),
                )
            )
            for a in AXIS_ORDER
        ],
        dtype=np.float64,
    )
    var = np.array(
        [max(0.05, float((scores.get(a) or {}).get("variance", 0.50))) for a in AXIS_ORDER],
        dtype=np.float64,
    )
    sigma_u = np.diag(var)
    # Approximate information gain from diagonal posterior variance reduction vs unit prior
    info_gain = max(0.0, float(0.5 * np.sum(np.maximum(0.0, -np.log(np.minimum(var, 1.0))))))
    w_u = float(np.clip(info_gain / 1.5, 0.35, 1.0))
    return mean, sigma_u, w_u


def compute_pareto_frontier(utility_matrix: np.ndarray) -> list[int]:
    """Return indices of Pareto-efficient candidates (front F_0)."""
    n = utility_matrix.shape[0]
    if n == 0:
        return []

    is_efficient = np.ones(n, dtype=bool)
    for i in range(n):
        if not is_efficient[i]:
            continue
        ge_all = np.all(utility_matrix >= utility_matrix[i], axis=1)
        gt_any = np.any(utility_matrix > utility_matrix[i], axis=1)
        if np.any(ge_all & gt_any):
            is_efficient[i] = False
    return [int(i) for i in np.where(is_efficient)[0]]


def _nsga2_front_ranks(utility_matrix: np.ndarray, max_fronts: int = 5) -> np.ndarray:
    """Assign NSGA-II non-dominated front ranks (0 = Pareto frontier, 1 = second front, ...)."""
    n = utility_matrix.shape[0]
    ranks = np.full(n, max_fronts, dtype=np.int32)
    remaining = np.arange(n, dtype=np.int64)

    for front in range(max_fronts):
        if remaining.size == 0:
            break
        sub = utility_matrix[remaining]
        front_local = compute_pareto_frontier(sub)
        if not front_local:
            break
        front_global = remaining[front_local]
        ranks[front_global] = front
        keep = np.ones(remaining.size, dtype=bool)
        keep[front_local] = False
        remaining = remaining[keep]

    return ranks


def ces_atkinson_welfare(
    norm_utilities: np.ndarray,
    weights: np.ndarray | None = None,
    rho: float = CES_RHO,
) -> float:
    """Info-gain weighted CES / Atkinson social welfare W_rho = (sum w_u u_u^rho / sum w_u)^(1/rho)."""
    u = np.clip(np.asarray(norm_utilities, dtype=np.float64), 0.05, 1.0)
    w = np.ones_like(u) if weights is None else np.asarray(weights, dtype=np.float64)
    w_sum = max(float(np.sum(w)), 1e-8)
    if abs(rho) < 1e-6:
        return float(math.exp(float(np.sum(w * np.log(u))) / w_sum))
    powered = float(np.sum(w * (u ** rho)) / w_sum)
    return float(max(powered, 1e-12) ** (1.0 / rho))


def hybrid_nash_least_misery(utilities: np.ndarray, alpha: float = 0.45) -> tuple[float, float, float]:
    """Compute (ces_welfare, least_misery, nash_welfare) (backward-compatible signature)."""
    del alpha
    clipped = np.clip(np.asarray(utilities, dtype=np.float64), 0.05, 1.0)
    least_misery = float(np.min(clipped))
    nash_welfare = float(math.exp(float(np.mean(np.log(clipped)))))
    ces = ces_atkinson_welfare(clipped, rho=CES_RHO)
    return ces, least_misery, nash_welfare


def compute_pairwise_compatibility(members: list[dict[str, Any]]) -> dict[str, Any]:
    """Pairwise cosine compatibility in 8D Blom mood space + most aligned & most opposite pairs."""
    if len(members) < 2:
        return {"pairs": [], "most_aligned": None, "most_opposite": None}

    vecs = []
    for m in members:
        mean, _, _ = _member_profile(m)
        norm = float(np.linalg.norm(mean))
        vecs.append(mean / norm if norm > 1e-8 else np.zeros(len(AXIS_ORDER)))

    pairs: list[dict[str, Any]] = []
    for i in range(len(members)):
        for j in range(i + 1, len(members)):
            cos = float(np.dot(vecs[i], vecs[j]))
            compat_pct = round(float(np.clip((cos + 1.0) * 50.0, 0.0, 100.0)))
            pairs.append(
                {
                    "member_a": members[i]["display_name"],
                    "member_b": members[j]["display_name"],
                    "compatibility_percent": compat_pct,
                }
            )

    pairs.sort(key=lambda p: p["compatibility_percent"], reverse=True)
    return {
        "pairs": pairs,
        "most_aligned": pairs[0] if pairs else None,
        "most_opposite": pairs[-1] if pairs else None,
    }


def project_2d_svd(
    member_means: list[np.ndarray],
    candidate_axes: list[np.ndarray],
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Member-anchored 2D SVD projection: fit basis on members (augmented if <3) and project candidates."""
    n_m = len(member_means)
    n_c = len(candidate_axes)
    if n_m + n_c == 0:
        return [], []

    M = np.vstack(member_means).astype(np.float64) if n_m > 0 else np.zeros((0, len(AXIS_ORDER)))
    C = np.vstack(candidate_axes).astype(np.float64) if n_c > 0 else np.zeros((0, len(AXIS_ORDER)))
    X = np.vstack([M, C]) if (n_m > 0 and n_c > 0) else (M if n_m > 0 else C)

    anchor = M if n_m >= 3 else X
    center = np.mean(anchor, axis=0, keepdims=True)
    anchor_c = anchor - center
    X_c = X - center

    if anchor_c.shape[0] < 2 or float(np.linalg.norm(anchor_c)) < 1e-9:
        zeros = [(0.0, 0.0)] * (n_m + n_c)
        return zeros[:n_m], zeros[n_m:]

    _U, _S, Vt = np.linalg.svd(anchor_c, full_matrices=False)
    k = min(2, Vt.shape[0])
    coords = np.zeros((X_c.shape[0], 2), dtype=np.float64)
    coords[:, :k] = X_c @ Vt[:k].T

    max_abs = float(np.max(np.abs(coords)))
    if max_abs > 1e-8:
        coords = coords / max_abs

    pts = [(round(float(x), 3), round(float(y), 3)) for x, y in coords]
    return pts[:n_m], pts[n_m:]


def compute_group_consensus(
    members: list[dict[str, Any]],
    candidates: list[dict[str, Any]] | CatalogMatrix,
    top_k: int = 5,
    alpha: float = 0.45,
    *,
    artifacts: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Full-catalog |G|xN Kalai-Smorodinsky + CES/Atkinson Welfare + NSGA-II + Conditional DPP."""
    del alpha
    if not members:
        return {
            "candidates": [],
            "compatibility": {"pairs": [], "most_aligned": None, "most_opposite": None},
            "vibe_map_2d": {"members": [], "candidates": []},
        }

    if isinstance(candidates, CatalogMatrix):
        catalog = candidates
    else:
        if not candidates:
            return {
                "candidates": [],
                "compatibility": compute_pairwise_compatibility(members),
                "vibe_map_2d": {"members": [], "candidates": []},
            }
        catalog = build_catalog_matrix(candidates, artifacts=artifacts)

    if catalog.size == 0:
        return {
            "candidates": [],
            "compatibility": compute_pairwise_compatibility(members),
            "vibe_map_2d": {"members": [], "candidates": []},
        }

    if artifacts is None:
        try:
            artifacts = load_v2_artifacts()
        except FileNotFoundError:
            artifacts = None
    r_cat = np.asarray(artifacts["R_cat"], dtype=np.float64) if (artifacts and "R_cat" in artifacts) else None
    _, _, lambda0 = build_correlated_prior(21, r_cat=r_cat)

    parsed = [_member_profile(m) for m in members]
    member_means = [p[0] for p in parsed]
    weights = np.array([p[2] for p in parsed], dtype=np.float64)
    n_mem = len(members)
    n_cat = catalog.size

    # 1. Exact full-catalog |G| x N raw core utility matrix
    raw_u = np.zeros((n_cat, n_mem), dtype=np.float64)
    for mi, (mu_u, sig_u, _wu) in enumerate(parsed):
        u_core, _, _, _ = compute_core_utility_single(catalog, mu_u, sig_u)
        raw_u[:, mi] = u_core

    # 2. Outlier- & Noise-Proof [P10, P95] Kalai-Smorodinsky normalization per member
    norm_u = np.zeros_like(raw_u)
    for mi in range(n_mem):
        col = raw_u[:, mi]
        p10 = float(np.percentile(col, 10)) if n_cat >= 4 else float(np.min(col))
        p95 = float(np.percentile(col, 95)) if n_cat >= 4 else float(np.max(col))
        denom = max(p95 - p10, 0.15)
        norm_u[:, mi] = np.clip((col - p10) / denom, 0.05, 1.0)

    # 3. Info-gain weighted CES/Atkinson welfare (rho = -1.5)
    w_sum = max(float(np.sum(weights)), 1e-8)
    ces_scores = np.power(
        np.maximum(np.sum((norm_u ** CES_RHO) * weights[None, :], axis=1) / w_sum, 1e-12),
        1.0 / CES_RHO,
    )
    least_misery_arr = np.min(norm_u, axis=1)
    nash_arr = np.exp(np.mean(np.log(norm_u), axis=1))

    # 4. Pre-shortlist top 120 by CES for fast NSGA-II front ranking + Conditional DPP slate
    short_k = min(120, n_cat)
    short_idx = np.argsort(-ces_scores)[:short_k]
    front_ranks = _nsga2_front_ranks(norm_u[short_idx], max_fronts=5)

    # Greedy NSGA-II front-priority + Conditional DPP top_k selection
    chosen_global: list[int] = []
    chosen_pareto: list[bool] = []
    used_local: set[int] = set()

    while len(chosen_global) < min(top_k, short_k):
        avail_local = [li for li in range(short_k) if li not in used_local]
        if not avail_local:
            break
        min_front = int(min(front_ranks[li] for li in avail_local))
        pool_local = [li for li in avail_local if int(front_ranks[li]) == min_front]
        pool_global = short_idx[pool_local]

        dpp_gain = dpp_marginal_gain(catalog, pool_global, tuple(chosen_global), lambda0)
        obj = ces_scores[pool_global] + GROUP_DPP_BETA * dpp_gain
        best_pos = int(np.argmax(obj))
        best_local = pool_local[best_pos]
        best_global = int(pool_global[best_pos])

        chosen_global.append(best_global)
        chosen_pareto.append(min_front == 0)
        used_local.add(best_local)

    # 5. Member-anchored 2D SVD map
    mem_pts, cand_pts = project_2d_svd(member_means, [catalog.Z[gi] for gi in chosen_global])

    serialized_candidates = []
    map_candidates = []
    for pos, gi in enumerate(chosen_global):
        c = catalog.raw_rows[gi]
        g_pct = round(float(np.clip(ces_scores[gi] * 100.0, 10.0, 99.0)))
        serialized_candidates.append(
            {
                "title_id": int(c["id"]),
                "tmdb_id": int(c["tmdb_id"]),
                "media_type": c["media_type"],
                "title": c["title"],
                "release_year": c.get("release_year"),
                "runtime_minutes": c.get("runtime_minutes"),
                "genres": c.get("genres") or [],
                "poster_path": c.get("poster_path"),
                "poster_palette": c.get("poster_palette") or {},
                "trailer_youtube_key": c.get("trailer_youtube_key"),
                "watch_providers_tr": c.get("watch_providers_tr") or [],
                "vote_average": float(c.get("vote_average") or 0.0),
                "group_match_percent": g_pct,
                "least_misery_percent": round(float(least_misery_arr[gi] * 100.0)),
                "nash_welfare_percent": round(float(nash_arr[gi] * 100.0)),
                "is_pareto_optimal": chosen_pareto[pos],
                "member_scores": {
                    members[mi]["display_name"]: round(float(norm_u[gi, mi] * 100.0))
                    for mi in range(n_mem)
                },
            }
        )
        map_candidates.append(
            {
                "title_id": int(c["id"]),
                "title": c["title"],
                "x": cand_pts[pos][0],
                "y": cand_pts[pos][1],
                "group_match_percent": g_pct,
            }
        )

    map_members = [
        {
            "anon_user_id": members[i]["anon_user_id"],
            "display_name": members[i]["display_name"],
            "x": mem_pts[i][0],
            "y": mem_pts[i][1],
        }
        for i in range(n_mem)
    ]

    return {
        "candidates": serialized_candidates,
        "compatibility": compute_pairwise_compatibility(members),
        "vibe_map_2d": {
            "members": map_members,
            "candidates": map_candidates,
        },
    }


def resolve_room_votes(
    members: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate budgeted secret ballots (max 1 super_veto/member) for unanimous or consensus win."""
    if not members or not candidates:
        return {"finished": False, "winning_title_id": None, "tally": {}}

    n_mem = len(members)
    tally: dict[str, dict[str, Any]] = {}
    voted_members = sum(1 for m in members if m.get("votes"))

    for cand in candidates:
        tid = str(cand["title_id"])
        ups = 0
        downs = 0
        vetoed = False
        for m in members:
            v = (m.get("votes") or {}).get(tid)
            if v == "up":
                ups += 1
            elif v == "down":
                downs += 1
            elif v == "super_veto":
                vetoed = True
        tally[tid] = {
            "up": ups,
            "down": downs,
            "vetoed": vetoed,
            "net": ups - downs,
            "group_match_percent": cand.get("group_match_percent", 0),
        }

    unanimous = [int(tid) for tid, t in tally.items() if not t["vetoed"] and t["up"] == n_mem]
    if unanimous:
        best_id = max(unanimous, key=lambda x: tally[str(x)]["group_match_percent"])
        return {"finished": True, "winning_title_id": best_id, "reason": "unanimous", "tally": tally}

    if voted_members >= n_mem:
        non_vetoed = [int(tid) for tid, t in tally.items() if not t["vetoed"]]
        pool = non_vetoed if non_vetoed else [int(c["title_id"]) for c in candidates]
        best_id = max(
            pool,
            key=lambda x: (tally[str(x)]["net"], tally[str(x)]["group_match_percent"]),
        )
        return {
            "finished": True,
            "winning_title_id": best_id,
            "reason": "consensus" if non_vetoed else "fallback_after_all_vetoed",
            "tally": tally,
        }

    return {"finished": False, "winning_title_id": None, "reason": "waiting", "tally": tally}
