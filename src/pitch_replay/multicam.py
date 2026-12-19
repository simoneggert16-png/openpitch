"""Single- and Dual-Camera spatial-temporal tracking fusion onto one 105x68m pitch.

Supports two practical multi-camera setups:
1. Split-pitch coverage (e.g. Left-Half cam + Right-Half cam with midfield overlap)
   for near-100% 22-player tactical coverage without expensive stadium rigs.
2. Dual-angle overlapping coverage (e.g. Main Sideline + Opposite/High Tactical cam)
   for occlusion recovery, lower far-side homography error, and continuous ball tracking.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from .tracking import Clip, FRAME_COLUMNS, MatchMeta, Segment, TeamMeta, save_clip


@dataclass(frozen=True)
class FusionReport:
    camera_mode: str
    offset_s: float
    auto_synced: bool
    swapped_cam2_roles: bool
    overlap_frames: int
    matched_player_pairs: int
    cross_camera_rmse_m: float | None
    cam1_coverage_pct: float
    cam2_coverage_pct: float
    union_coverage_pct: float
    mean_visible_players: float


def _hex_to_rgb(colour: str) -> np.ndarray:
    c = colour.lstrip("#")
    return np.array([int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)], dtype=float)


def _inside_convex(polygon: np.ndarray | None, pts: np.ndarray) -> np.ndarray:
    if polygon is None or len(polygon) < 3 or len(pts) == 0:
        return np.zeros(len(pts), dtype=bool)
    pos = np.ones(len(pts), dtype=bool)
    neg = np.ones(len(pts), dtype=bool)
    for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
        cross = (b[0] - a[0]) * (pts[:, 1] - a[1]) - (b[1] - a[1]) * (pts[:, 0] - a[0])
        pos &= cross >= -1e-5
        neg &= cross <= 1e-5
    return pos | neg


def _convex_hull(points: np.ndarray) -> np.ndarray:
    pts = sorted({(round(float(x), 4), round(float(y), 4)) for x, y in points})
    if len(pts) < 3:
        return np.empty((0, 2), dtype=np.float32)

    def half(seq):
        hull = []
        for p in seq:
            while len(hull) >= 2:
                a, b = hull[-2], hull[-1]
                if (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) > 1e-7:
                    break
                hull.pop()
            hull.append(p)
        return hull

    res = half(pts)[:-1] + half(reversed(pts))[:-1]
    if len(res) < 3:
        return np.empty((0, 2), dtype=np.float32)
    arr = np.asarray(res, dtype=np.float32)
    # Tracking contract requires 3..8 vertices for view.parquet; simplify if > 8.
    while len(arr) > 8:
        n = len(arr)
        areas = []
        for i in range(n):
            prev_pt = arr[(i - 1) % n]
            cur_pt = arr[i]
            next_pt = arr[(i + 1) % n]
            tri_area = abs(
                (cur_pt[0] - prev_pt[0]) * (next_pt[1] - prev_pt[1])
                - (cur_pt[1] - prev_pt[1]) * (next_pt[0] - prev_pt[0])
            )
            areas.append(tri_area)
        arr = np.delete(arr, int(np.argmin(areas)), axis=0)
    return arr


def _resample_clip_to_timeline(
    clip: Clip, target_times: np.ndarray, offset_s: float
) -> tuple[dict[int, pd.DataFrame], dict[int, np.ndarray | None]]:
    """Sample clip tracks at `t_cam2 = t_master - offset_s` via linear interpolation."""
    fps2 = clip.meta.fps
    df = clip.frames.loc[clip.frames.observed].sort_values(["track_id", "frame"])
    per_track = {}
    for tid, grp in df.groupby("track_id", sort=False):
        frames = grp.frame.to_numpy(dtype=int)
        usable = np.array([clip.usable(int(f)) for f in frames], dtype=bool)
        grp_u = grp.loc[usable]
        if grp_u.empty:
            continue
        per_track[int(tid)] = (
            str(grp_u.role.iloc[0]),
            grp_u.t.to_numpy(dtype=float),
            grp_u.x.to_numpy(dtype=float),
            grp_u.y.to_numpy(dtype=float),
            grp_u.confidence.to_numpy(dtype=float),
        )

    max_gap_s = max(2.5 / fps2, 0.12)
    by_frame: dict[int, pd.DataFrame] = {}
    polys: dict[int, np.ndarray | None] = {}

    for m_frame, t_master in enumerate(target_times):
        t2 = float(t_master - offset_s)
        f2_nearest = int(round(t2 * fps2))
        if not (0 <= f2_nearest < clip.meta.n_frames) or not clip.usable(f2_nearest):
            polys[m_frame] = None
            continue
        polys[m_frame] = clip.visible_polygon(f2_nearest)
        rows = []
        for tid, (role, ts, xs, ys, cs) in per_track.items():
            if t2 < ts[0] - 1e-6 or t2 > ts[-1] + 1e-6:
                continue
            idx = int(np.searchsorted(ts, t2))
            if idx < len(ts) and abs(ts[idx] - t2) <= 1e-6:
                rows.append((tid, role, float(xs[idx]), float(ys[idx]), float(cs[idx])))
            elif 0 < idx < len(ts):
                dt = ts[idx] - ts[idx - 1]
                if dt <= max_gap_s:
                    alpha = (t2 - ts[idx - 1]) / dt
                    x = (1 - alpha) * xs[idx - 1] + alpha * xs[idx]
                    y = (1 - alpha) * ys[idx - 1] + alpha * ys[idx]
                    c = (1 - alpha) * cs[idx - 1] + alpha * cs[idx]
                    rows.append((tid, role, float(x), float(y), float(c)))
        if rows:
            by_frame[m_frame] = pd.DataFrame(
                rows, columns=["track_id", "role", "x", "y", "confidence"]
            )
    return by_frame, polys


def estimate_time_offset_s(
    cam1: Clip,
    cam2: Clip,
    max_offset_s: float = 5.0,
    coarse_step_s: float = 0.2,
    fine_step_s: float = 0.04,
) -> float:
    """Estimate `offset_s` (t_cam1 - t_cam2) by cross-camera ball & player agreement."""
    if max_offset_s <= 0:
        return 0.0
    fps1 = cam1.meta.fps
    sample_stride = max(1, int(round(fps1 / 5.0)))
    sample_frames = np.arange(0, cam1.meta.n_frames, sample_stride, dtype=int)
    sample_frames = np.array([f for f in sample_frames if cam1.usable(int(f))], dtype=int)
    if len(sample_frames) == 0:
        return 0.0
    sample_times = sample_frames / fps1

    c1_balls = {}
    c1_players = {}
    for f in sample_frames:
        sub = cam1.at(int(f))
        sub = sub.loc[sub.observed]
        b = sub.loc[sub.role == "ball"]
        if not b.empty:
            c1_balls[int(f)] = b[["x", "y"]].to_numpy(dtype=float)[0]
        p = sub.loc[sub.role.isin(["home", "away"])]
        if not p.empty:
            c1_players[int(f)] = p[["x", "y"]].to_numpy(dtype=float)

    def score_offset(offset: float) -> float:
        by_idx, _ = _resample_clip_to_timeline(cam2, sample_times, offset)
        if not by_idx:
            return float("inf")
        losses = []
        matches = 0
        for idx, f in enumerate(sample_frames):
            df2 = by_idx.get(idx)
            if df2 is None or df2.empty:
                continue
            if int(f) in c1_balls:
                b2 = df2.loc[df2.role == "ball"]
                if not b2.empty:
                    d_ball = float(
                        np.linalg.norm(
                            c1_balls[int(f)] - b2[["x", "y"]].to_numpy(dtype=float)[0]
                        )
                    )
                    if d_ball < 8.0:
                        losses.append(d_ball * 0.7)
                        matches += 2
            p1 = c1_players.get(int(f))
            p2_df = df2.loc[df2.role.isin(["home", "away"])]
            if p1 is not None and not p2_df.empty:
                p2 = p2_df[["x", "y"]].to_numpy(dtype=float)
                dists = np.linalg.norm(p1[:, None, :] - p2[None, :, :], axis=2)
                r_ind, c_ind = linear_sum_assignment(np.minimum(dists, 5.0))
                paired = dists[r_ind, c_ind]
                close = paired[paired < 3.5]
                if len(close):
                    losses.extend(close.tolist())
                    matches += len(close)
        if matches < 3:
            return float("inf")
        return float(np.mean(losses)) - 0.01 * min(matches, 60)

    coarse_grid = np.arange(-max_offset_s, max_offset_s + 1e-9, coarse_step_s)
    coarse_scores = [(off, score_offset(float(off))) for off in coarse_grid]
    best_coarse, best_val = min(coarse_scores, key=lambda item: item[1])
    if not math.isfinite(best_val):
        return 0.0

    fine_grid = np.arange(
        max(-max_offset_s, best_coarse - coarse_step_s),
        min(max_offset_s, best_coarse + coarse_step_s) + 1e-9,
        fine_step_s,
    )
    best_off, _ = min(
        ((float(off), score_offset(float(off))) for off in fine_grid),
        key=lambda item: item[1],
    )
    return round(float(best_off), 4)


def _should_swap_cam2_roles(
    cam1: Clip,
    cam2: Clip,
    cam2_by_frame: dict[int, pd.DataFrame],
    match_radius_m: float,
) -> bool:
    """Align Cam 2 home/away labels to Cam 1 via spatial overlap + kit colour."""
    same_votes = 0
    swap_votes = 0
    for f, df2 in cam2_by_frame.items():
        if not cam1.usable(f):
            continue
        df1 = cam1.at(f)
        p1 = df1.loc[df1.observed & df1.role.isin(["home", "away"])]
        p2 = df2.loc[df2.role.isin(["home", "away"])]
        if p1.empty or p2.empty:
            continue
        xy1 = p1[["x", "y"]].to_numpy(dtype=float)
        xy2 = p2[["x", "y"]].to_numpy(dtype=float)
        dists = np.linalg.norm(xy1[:, None, :] - xy2[None, :, :], axis=2)
        r_ind, c_ind = linear_sum_assignment(dists)
        r1 = p1.role.to_numpy()
        r2 = p2.role.to_numpy()
        for i, j in zip(r_ind, c_ind):
            if dists[i, j] <= match_radius_m:
                if r1[i] == r2[j]:
                    same_votes += 1
                else:
                    swap_votes += 1

    if same_votes + swap_votes >= 5:
        return swap_votes > same_votes

    # Fall back to kit RGB distance when cameras have zero spatial overlap.
    h1, a1 = _hex_to_rgb(cam1.meta.home.colour), _hex_to_rgb(cam1.meta.away.colour)
    h2, a2 = _hex_to_rgb(cam2.meta.home.colour), _hex_to_rgb(cam2.meta.away.colour)
    keep_cost = np.linalg.norm(h1 - h2) + np.linalg.norm(a1 - a2)
    swap_cost = np.linalg.norm(h1 - a2) + np.linalg.norm(a1 - h2)
    return bool(swap_cost + 15.0 < keep_cost)


def _polygon_weight(poly: np.ndarray | None, xy: np.ndarray, conf: float) -> float:
    """Higher weight when well inside the camera footprint (away from edge distortion)."""
    base = max(0.05, float(conf))
    if poly is None or len(poly) < 3:
        return base
    centroid = poly.mean(axis=0)
    radius = max(1.0, float(np.max(np.linalg.norm(poly - centroid, axis=1))))
    dist_ratio = min(1.0, float(np.linalg.norm(xy - centroid)) / radius)
    edge_factor = 1.0 - 0.35 * (dist_ratio**2)
    return base * edge_factor


def _stitch_handover_tracks(
    df: pd.DataFrame, fps: float, max_gap_s: float = 1.2, max_speed_mps: float = 9.5
) -> pd.DataFrame:
    """Link non-overlapping player tracklets across camera boundaries."""
    if df.empty:
        return df
    balls = df.loc[df.role == "ball"].copy()
    people = df.loc[df.role != "ball"].copy()
    if people.empty:
        return df

    summaries = []
    for tid, grp in people.sort_values("frame").groupby("track_id", sort=True):
        summaries.append(
            {
                "tid": int(tid),
                "role": str(grp.role.iloc[0]),
                "start_f": int(grp.frame.iloc[0]),
                "end_f": int(grp.frame.iloc[-1]),
                "start_xy": grp[["x", "y"]].iloc[0].to_numpy(dtype=float),
                "end_xy": grp[["x", "y"]].iloc[-1].to_numpy(dtype=float),
            }
        )

    max_gap_f = max(1, int(round(max_gap_s * fps)))
    parent = {s["tid"]: s["tid"] for s in summaries}

    def find(u: int) -> int:
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    candidates = []
    for i, a in enumerate(summaries):
        for b in summaries[i + 1 :]:
            if a["role"] != b["role"] or a["role"] == "unknown":
                continue
            first, second = (a, b) if a["end_f"] < b["start_f"] else (b, a)
            df_gap = second["start_f"] - first["end_f"]
            if 1 <= df_gap <= max_gap_f:
                dt = df_gap / fps
                dist = float(np.linalg.norm(second["start_xy"] - first["end_xy"]))
                if dist <= max(2.2, max_speed_mps * dt):
                    candidates.append((dist, first["tid"], second["tid"]))

    used_left, used_right = set(), set()
    for _, left_id, right_id in sorted(candidates, key=lambda item: item[0]):
        if left_id in used_left or right_id in used_right:
            continue
        rl, rr = find(left_id), find(right_id)
        if rl != rr:
            parent[rr] = rl
            used_left.add(left_id)
            used_right.add(right_id)

    people["track_id"] = [find(int(t)) for t in people.track_id]
    # Re-number people compactly starting at 1 (0 is reserved for ball).
    unique_ids = sorted(people.track_id.unique())
    remap = {old: idx + 1 for idx, old in enumerate(unique_ids)}
    people["track_id"] = [remap[int(t)] for t in people.track_id]
    # Guard against any rare same-frame collision after merge.
    people = (
        people.sort_values(["frame", "track_id", "confidence"], ascending=[True, True, False])
        .drop_duplicates(["frame", "track_id"])
        .copy()
    )
    out = pd.concat([people, balls], ignore_index=True)
    return out.sort_values(["frame", "track_id"]).reset_index(drop=True)


def fuse_clips(
    cam1: Clip,
    cam2: Clip,
    offset_s: float | None = None,
    auto_sync: bool = True,
    max_sync_offset_s: float = 5.0,
    match_radius_m: float = 2.8,
) -> tuple[Clip, FusionReport, dict]:
    """Fuse two calibrated single-camera Clips into one unified pitch Clip."""
    if not (
        math.isclose(cam1.meta.pitch_length, cam2.meta.pitch_length, abs_tol=0.5)
        and math.isclose(cam1.meta.pitch_width, cam2.meta.pitch_width, abs_tol=0.5)
    ):
        raise ValueError("Camera 1 and Camera 2 pitch dimensions must match")

    did_auto_sync = False
    if offset_s is None:
        if auto_sync:
            offset_s = estimate_time_offset_s(cam1, cam2, max_offset_s=max_sync_offset_s)
            did_auto_sync = True
        else:
            offset_s = 0.0

    fps = cam1.meta.fps
    n_frames = cam1.meta.n_frames
    target_times = np.arange(n_frames, dtype=float) / fps
    cam2_by_frame, cam2_polys = _resample_clip_to_timeline(cam2, target_times, offset_s)

    swapped = _should_swap_cam2_roles(cam1, cam2, cam2_by_frame, match_radius_m)
    if swapped:
        swap_map = {"home": "away", "away": "home"}
        for df2 in cam2_by_frame.values():
            df2["role"] = df2["role"].map(lambda r: swap_map.get(r, r))

    # Persistent global ID map for unmatched Camera 2 tracks.
    max_c1_id = (
        int(cam1.frames.loc[cam1.frames.role != "ball", "track_id"].max())
        if not cam1.frames.loc[cam1.frames.role != "ball"].empty
        else 0
    )
    cam2_to_global: dict[int, int] = {}
    next_global_id = max_c1_id + 1

    # Precompute pitch grid (2m resolution) for fast coverage measurement.
    length, width = cam1.meta.pitch_length, cam1.meta.pitch_width
    gx = np.linspace(-length / 2 + 1.0, length / 2 - 1.0, 52)
    gy = np.linspace(-width / 2 + 1.0, width / 2 - 1.0, 34)
    gxx, gyy = np.meshgrid(gx, gy)
    grid_pts = np.column_stack((gxx.ravel(), gyy.ravel()))
    n_grid = len(grid_pts)

    c1_cov_list, c2_cov_list, union_cov_list = [], [], []
    visible_player_counts = []
    pair_sq_errors = []
    overlap_frames = 0

    rows = []
    view_rows = []
    dual_polygons_meta = {}
    usable_flags = np.zeros(n_frames, dtype=bool)

    for f in range(n_frames):
        u1 = cam1.usable(f)
        poly1 = cam1.visible_polygon(f) if u1 else None
        poly2 = cam2_polys.get(f)
        u2 = poly2 is not None or f in cam2_by_frame
        if not (u1 or u2):
            continue
        usable_flags[f] = True

        cov1 = _inside_convex(poly1, grid_pts) if poly1 is not None else np.zeros(n_grid, bool)
        cov2 = _inside_convex(poly2, grid_pts) if poly2 is not None else np.zeros(n_grid, bool)
        c1_cov_list.append(float(cov1.mean() * 100.0))
        c2_cov_list.append(float(cov2.mean() * 100.0))
        union_cov_list.append(float((cov1 | cov2).mean() * 100.0))
        if (cov1 & cov2).any():
            overlap_frames += 1

        if poly1 is not None and poly2 is not None:
            hull = _convex_hull(np.vstack((poly1, poly2)))
            if len(hull) >= 3:
                view_rows.append((f, hull.ravel()))
            dual_polygons_meta[str(f)] = {
                "cam1": np.round(poly1, 2).tolist(),
                "cam2": np.round(poly2, 2).tolist(),
            }
        elif poly1 is not None:
            view_rows.append((f, poly1.astype(np.float32).ravel()))
            dual_polygons_meta[str(f)] = {"cam1": np.round(poly1, 2).tolist()}
        elif poly2 is not None:
            view_rows.append((f, poly2.astype(np.float32).ravel()))
            dual_polygons_meta[str(f)] = {"cam2": np.round(poly2, 2).tolist()}

        df1 = cam1.at(f) if u1 else cam1._empty
        df1 = df1.loc[df1.observed]
        df2 = cam2_by_frame.get(f)

        p1 = df1.loc[df1.role != "ball"] if not df1.empty else df1
        p2 = (
            df2.loc[df2.role != "ball"]
            if df2 is not None and not df2.empty
            else pd.DataFrame(columns=["track_id", "role", "x", "y", "confidence"])
        )

        matched_c1, matched_c2 = set(), set()
        t_sec = f / fps

        if not p1.empty and not p2.empty:
            xy1 = p1[["x", "y"]].to_numpy(dtype=float)
            xy2 = p2[["x", "y"]].to_numpy(dtype=float)
            r1 = p1.role.to_numpy()
            r2 = p2.role.to_numpy()
            cost = np.linalg.norm(xy1[:, None, :] - xy2[None, :, :], axis=2)
            # Penalize incompatible known team roles while still allowing unknown->known fusion.
            for i in range(len(r1)):
                for j in range(len(r2)):
                    if (
                        r1[i] != r2[j]
                        and r1[i] != "unknown"
                        and r2[j] != "unknown"
                    ):
                        cost[i, j] += 100.0
            row_ind, col_ind = linear_sum_assignment(cost)
            for i, j in zip(row_ind, col_ind):
                if cost[i, j] <= match_radius_m:
                    matched_c1.add(i)
                    matched_c2.add(j)
                    row1 = p1.iloc[i]
                    row2 = p2.iloc[j]
                    pair_sq_errors.append(float(cost[i, j] ** 2))
                    w1 = _polygon_weight(poly1, xy1[i], float(row1.confidence))
                    w2 = _polygon_weight(poly2, xy2[j], float(row2.confidence))
                    fx = (w1 * xy1[i, 0] + w2 * xy2[j, 0]) / (w1 + w2)
                    fy = (w1 * xy1[i, 1] + w2 * xy2[j, 1]) / (w1 + w2)
                    fconf = min(
                        1.0,
                        1.0 - (1.0 - float(row1.confidence)) * (1.0 - float(row2.confidence)),
                    )
                    frole = str(row1.role) if str(row1.role) != "unknown" else str(row2.role)
                    gid = int(row1.track_id)
                    cam2_to_global[int(row2.track_id)] = gid
                    rows.append((f, t_sec, gid, frole, fx, fy, True, fconf))

        for i in range(len(p1)):
            if i in matched_c1:
                continue
            r = p1.iloc[i]
            rows.append(
                (
                    f,
                    t_sec,
                    int(r.track_id),
                    str(r.role),
                    float(r.x),
                    float(r.y),
                    True,
                    float(r.confidence),
                )
            )

        used_ids_in_frame = {row[2] for row in rows if row[0] == f}
        for j in range(len(p2)):
            if j in matched_c2:
                continue
            r = p2.iloc[j]
            c2_tid = int(r.track_id)
            gid = cam2_to_global.get(c2_tid)
            if gid is None or gid in used_ids_in_frame:
                gid = next_global_id
                next_global_id += 1
                cam2_to_global[c2_tid] = gid
            used_ids_in_frame.add(gid)
            rows.append(
                (
                    f,
                    t_sec,
                    gid,
                    str(r.role),
                    float(r.x),
                    float(r.y),
                    True,
                    float(r.confidence),
                )
            )

        frame_players = sum(
            1 for row in rows if row[0] == f and row[3] in ("home", "away")
        )
        visible_player_counts.append(frame_players)

        # Dual-camera ball fusion: consensus when close, else higher weighted confidence.
        b1 = df1.loc[df1.role == "ball"] if not df1.empty else pd.DataFrame()
        b2 = (
            df2.loc[df2.role == "ball"]
            if df2 is not None and not df2.empty
            else pd.DataFrame()
        )
        if not b1.empty and not b2.empty:
            xy_b1 = b1[["x", "y"]].iloc[0].to_numpy(dtype=float)
            xy_b2 = b2[["x", "y"]].iloc[0].to_numpy(dtype=float)
            c_b1 = float(b1.confidence.iloc[0])
            c_b2 = float(b2.confidence.iloc[0])
            w1 = _polygon_weight(poly1, xy_b1, c_b1)
            w2 = _polygon_weight(poly2, xy_b2, c_b2)
            if float(np.linalg.norm(xy_b1 - xy_b2)) <= 3.0:
                bx = (w1 * xy_b1[0] + w2 * xy_b2[0]) / (w1 + w2)
                by = (w1 * xy_b1[1] + w2 * xy_b2[1]) / (w1 + w2)
                bc = min(1.0, 1.0 - (1.0 - c_b1) * (1.0 - c_b2))
            elif w1 >= w2:
                bx, by, bc = float(xy_b1[0]), float(xy_b1[1]), c_b1
            else:
                bx, by, bc = float(xy_b2[0]), float(xy_b2[1]), c_b2
            rows.append((f, t_sec, 0, "ball", bx, by, True, bc))
        elif not b1.empty:
            r = b1.iloc[0]
            rows.append((f, t_sec, 0, "ball", float(r.x), float(r.y), True, float(r.confidence)))
        elif not b2.empty:
            r = b2.iloc[0]
            rows.append((f, t_sec, 0, "ball", float(r.x), float(r.y), True, float(r.confidence)))

    # Build contiguous usable segments for MatchMeta.
    segments = []
    if n_frames > 0:
        start = 0
        cur = bool(usable_flags[0])
        for f in range(1, n_frames):
            flag = bool(usable_flags[f])
            if flag != cur:
                segments.append(
                    Segment(start, f - 1, cur, None if cur else "mapping")
                )
                start = f
                cur = flag
        segments.append(Segment(start, n_frames - 1, cur, None if cur else "mapping"))

    frames_df = pd.DataFrame(rows, columns=list(FRAME_COLUMNS))
    frames_df = _stitch_handover_tracks(frames_df, fps)
    try:
        from .extract.long_match import consolidate_squad_tracks

        frames_df = consolidate_squad_tracks(frames_df, fps)
    except Exception:
        pass

    view_df = (
        pd.DataFrame(view_rows, columns=["frame", "polygon"]).astype({"frame": "int32"})
        if view_rows
        else None
    )

    meta = MatchMeta(
        fps=fps,
        home=cam1.meta.home,
        away=cam1.meta.away,
        source=f"Dual-camera fusion ({cam1.meta.source} + {cam2.meta.source})",
        n_frames=n_frames,
        segments=segments,
        pitch_length=length,
        pitch_width=width,
        source_video=cam1.meta.source_video,
        video_start_s=cam1.meta.video_start_s,
        home_attacks=cam1.meta.home_attacks or (
            ("left" if cam2.meta.home_attacks == "right" else "right")
            if swapped and cam2.meta.home_attacks
            else cam2.meta.home_attacks
        ),
    )

    fused = Clip(meta, frames_df, view=view_df)
    rmse = (
        round(float(math.sqrt(np.mean(pair_sq_errors))), 3)
        if pair_sq_errors
        else None
    )
    report = FusionReport(
        camera_mode="dual_camera",
        offset_s=float(offset_s),
        auto_synced=did_auto_sync,
        swapped_cam2_roles=swapped,
        overlap_frames=int(overlap_frames),
        matched_player_pairs=len(pair_sq_errors),
        cross_camera_rmse_m=rmse,
        cam1_coverage_pct=round(float(np.mean(c1_cov_list)) if c1_cov_list else 0.0, 1),
        cam2_coverage_pct=round(float(np.mean(c2_cov_list)) if c2_cov_list else 0.0, 1),
        union_coverage_pct=round(
            float(np.mean(union_cov_list)) if union_cov_list else 0.0, 1
        ),
        mean_visible_players=round(
            float(np.mean(visible_player_counts)) if visible_player_counts else 0.0, 2
        ),
    )
    extra_meta = {
        "report": asdict(report),
        "cam2_source_video": cam2.meta.source_video,
        "dual_polygons": dual_polygons_meta,
    }
    fused._multicam_meta = extra_meta
    return fused, report, extra_meta


def save_fused_clip(
    fused: Clip, report: FusionReport, extra_meta: dict, folder: Path
) -> None:
    folder = Path(folder)
    save_clip(fused, folder)
    payload = {
        "format_version": 1,
        "report": asdict(report),
        "cam2_source_video": extra_meta.get("cam2_source_video"),
        "dual_polygons": extra_meta.get("dual_polygons", {}),
    }
    (folder / "multicam.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )


def load_multicam_meta(folder: Path | None) -> dict | None:
    if folder is None:
        return None
    p = Path(folder) / "multicam.json"
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
