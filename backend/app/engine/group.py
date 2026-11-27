"""Group Recommender Engine: Pareto Frontier, Rawlsian Least Misery + Nash Social Welfare,
2D SVD/PCA Latent Vibe Projection, Pairwise Compatibility, and Secret Veto Resolution.

Mathematical Formulation
------------------------
Given group G and candidate catalog M, individual utility s_u(m) in (0, 1] combines
precision-weighted Mahalanobis psychometric similarity and 384D spherical cosine similarity.

1. Pareto Frontier P(M):
   m' is dominated iff exists m in M: (forall u in G, s_u(m) >= s_u(m')) and (exists v, s_v(m) > s_v(m')).

2. Hybrid Rawlsian Maximin (Least Misery) + Nash Social Welfare:
   U_group(m) = alpha * min_{u in G} s_u(m) + (1 - alpha) * (prod_{u in G} max(eps, s_u(m)))^(1/|G|)

3. 2D Latent Vibe Map via Exact Centered SVD:
   X_c = U * Sigma * V^T  -->  2D coords = (U[:, :2] * Sigma[:2]), normalized to [-1, 1]^2.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from app.engine.bayesian import AXIS_ORDER
from app.engine.recommender import (
    _parse_embedding,
    _quality_prior,
    _title_axis_vector,
    mahalanobis_similarity,
)


def _member_arrays(member: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    scores = member.get("category_scores") or {}
    mean = np.array(
        [float((scores.get(a) or {}).get("mean", 0.0)) for a in AXIS_ORDER],
        dtype=np.float64,
    )
    var = np.array(
        [float((scores.get(a) or {}).get("variance", 0.50)) for a in AXIS_ORDER],
        dtype=np.float64,
    )
    emb = _parse_embedding(member.get("mood_embedding"))
    return mean, var, emb


def compute_pareto_frontier(utility_matrix: np.ndarray) -> list[int]:
    """Return indices of Pareto-efficient candidates (not dominated by any other candidate).

    utility_matrix has shape (num_candidates, num_members).
    """
    n = utility_matrix.shape[0]
    if n == 0:
        return []

    is_efficient = np.ones(n, dtype=bool)
    for i in range(n):
        if not is_efficient[i]:
            continue
        # Candidate j dominates i if all utilities >= and at least one >
        ge_all = np.all(utility_matrix >= utility_matrix[i], axis=1)
        gt_any = np.any(utility_matrix > utility_matrix[i], axis=1)
        if np.any(ge_all & gt_any):
            is_efficient[i] = False
    return [int(i) for i in np.where(is_efficient)[0]]


def hybrid_nash_least_misery(utilities: np.ndarray, alpha: float = 0.45) -> tuple[float, float, float]:
    """Compute (combined_score, least_misery, nash_welfare) for a candidate's member utilities."""
    clipped = np.clip(utilities, 1e-4, 1.0)
    least_misery = float(np.min(clipped))
    nash_welfare = float(math.exp(float(np.mean(np.log(clipped)))))
    combined = alpha * least_misery + (1.0 - alpha) * nash_welfare
    return combined, least_misery, nash_welfare


def compute_pairwise_compatibility(members: list[dict[str, Any]]) -> dict[str, Any]:
    """Pairwise cosine compatibility in 8D mood space + most aligned & most opposite pairs."""
    if len(members) < 2:
        return {"pairs": [], "most_aligned": None, "most_opposite": None}

    vecs = []
    for m in members:
        mean, _, _ = _member_arrays(m)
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
    """Project members and bridge candidates into shared 2D latent vibe coordinates via exact SVD."""
    n_m = len(member_means)
    n_c = len(candidate_axes)
    if n_m + n_c == 0:
        return [], []

    X = np.vstack(member_means + candidate_axes).astype(np.float64)
    X_centered = X - np.mean(X, axis=0, keepdims=True)

    if X_centered.shape[0] < 2 or float(np.linalg.norm(X_centered)) < 1e-9:
        zeros = [(0.0, 0.0)] * (n_m + n_c)
        return zeros[:n_m], zeros[n_m:]

    U, S, _Vt = np.linalg.svd(X_centered, full_matrices=False)
    coords = np.zeros((X_centered.shape[0], 2), dtype=np.float64)
    k = min(2, U.shape[1])
    coords[:, :k] = U[:, :k] * S[:k]

    max_abs = float(np.max(np.abs(coords)))
    if max_abs > 1e-8:
        coords = coords / max_abs

    pts = [(round(float(x), 3), round(float(y), 3)) for x, y in coords]
    return pts[:n_m], pts[n_m:]


def compute_group_consensus(
    members: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    top_k: int = 5,
    alpha: float = 0.45,
) -> dict[str, Any]:
    """Run Pareto + Rawlsian Least Misery + Nash Social Welfare + MMR + 2D SVD Map."""
    if not members or not candidates:
        return {
            "candidates": [],
            "compatibility": {"pairs": [], "most_aligned": None, "most_opposite": None},
            "vibe_map_2d": {"members": [], "candidates": []},
        }

    parsed_members = [_member_arrays(m) for m in members]
    member_means = [pm[0] for pm in parsed_members]

    n_cand = len(candidates)
    n_mem = len(members)
    util_matrix = np.zeros((n_cand, n_mem), dtype=np.float64)
    cand_embs: list[np.ndarray] = []
    cand_axes: list[np.ndarray] = []

    for ci, c in enumerate(candidates):
        item_axes = _title_axis_vector(c.get("vibe_axes"))
        item_emb = _parse_embedding(c.get("embedding"))
        q_mult = _quality_prior(float(c.get("vote_average") or 6.5), int(c.get("vote_count") or 0))
        cand_axes.append(item_axes)
        cand_embs.append(item_emb)

        for mi, (u_mean, u_var, u_emb) in enumerate(parsed_members):
            _, p_sim = mahalanobis_similarity(item_axes, u_mean, u_var)
            cos = float(np.dot(item_emb, u_emb)) if float(np.linalg.norm(item_emb)) > 0 else 0.0
            s_sim = 0.5 * (cos + 1.0)
            util_matrix[ci, mi] = float(np.clip((0.62 * p_sim + 0.38 * s_sim) * q_mult, 0.01, 0.99))

    pareto_set = set(compute_pareto_frontier(util_matrix))

    # Score every candidate under Hybrid Rawlsian + Nash Social Welfare
    scored_rows: list[dict[str, Any]] = []
    for ci, c in enumerate(candidates):
        u_row = util_matrix[ci]
        group_u, least_misery, nash = hybrid_nash_least_misery(u_row, alpha=alpha)
        is_pareto = ci in pareto_set
        scored_rows.append(
            {
                "idx": ci,
                "candidate": c,
                "item_axes": cand_axes[ci],
                "item_emb": cand_embs[ci],
                "is_pareto": is_pareto,
                "group_score": group_u,
                "least_misery": least_misery,
                "nash_welfare": nash,
                "member_scores": {
                    members[mi]["display_name"]: round(float(u_row[mi]) * 100)
                    for mi in range(n_mem)
                },
            }
        )

    # Greedy MMR selection prioritizing Pareto-optimal frontier first
    chosen: list[dict[str, Any]] = []
    chosen_embs: list[np.ndarray] = []
    remaining = list(scored_rows)

    while remaining and len(chosen) < top_k:
        pareto_pool = [r for r in remaining if r["is_pareto"]]
        active_pool = pareto_pool if pareto_pool else remaining

        def _mmr(r: dict[str, Any]) -> float:
            if not chosen_embs or float(np.linalg.norm(r["item_emb"])) == 0:
                return r["group_score"]
            redundancy = max(0.0, max(float(np.dot(r["item_emb"], ce)) for ce in chosen_embs))
            return 0.80 * r["group_score"] + 0.20 * (1.0 - redundancy)

        best = max(active_pool, key=_mmr)
        chosen.append(best)
        chosen_embs.append(best["item_emb"])
        remaining = [r for r in remaining if r["idx"] != best["idx"]]

    # Project members + chosen bridge titles into 2D SVD space
    mem_pts, cand_pts = project_2d_svd(member_means, [r["item_axes"] for r in chosen])

    serialized_candidates = []
    map_candidates = []
    for pos, r in enumerate(chosen):
        c = r["candidate"]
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
                "watch_providers_tr": c.get("watch_providers_tr") or [],
                "vote_average": float(c.get("vote_average") or 0.0),
                "group_match_percent": round(float(np.clip(r["group_score"] * 100.0, 10.0, 99.0))),
                "least_misery_percent": round(float(r["least_misery"] * 100.0)),
                "nash_welfare_percent": round(float(r["nash_welfare"] * 100.0)),
                "is_pareto_optimal": r["is_pareto"],
                "member_scores": r["member_scores"],
            }
        )
        map_candidates.append(
            {
                "title_id": int(c["id"]),
                "title": c["title"],
                "x": cand_pts[pos][0],
                "y": cand_pts[pos][1],
                "group_match_percent": round(float(np.clip(r["group_score"] * 100.0, 10.0, 99.0))),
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
    """Evaluate secret 👍/👎/super_veto ballots and check unanimous or final consensus."""
    if not members or not candidates:
        return {"finished": False, "winning_title_id": None, "tally": {}}

    n_mem = len(members)
    tally: dict[str, dict[str, Any]] = {}
    voted_members = 0

    for m in members:
        if m.get("votes"):
            voted_members += 1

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

    # Instant win: unanimous 👍 on any non-vetoed candidate
    unanimous = [
        int(tid)
        for tid, t in tally.items()
        if not t["vetoed"] and t["up"] == n_mem
    ]
    if unanimous:
        best_id = max(unanimous, key=lambda x: tally[str(x)]["group_match_percent"])
        return {"finished": True, "winning_title_id": best_id, "reason": "unanimous", "tally": tally}

    # All members voted: pick best non-vetoed net approval (fallback to top group score if all vetoed)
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
