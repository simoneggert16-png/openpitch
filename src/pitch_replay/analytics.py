"""SofaScore / FotMob-grade football match & player analytics from 1-cam or 2-cam tracking.

Computes tactical, event, physical, and rating metrics strictly from observed
2D pitch trajectories, ball kinematics, and camera coverage polygons:
- Expected Goals (geometric + defender-pressure xG) & Karun Singh 12x8 Expected Threat (xT)
- SofaScore-style Attack Momentum timeline
- Passing accuracy, direction/length breakdown, Progressive Passes, Line-Breaking
  Passes, Switches of Play, Crosses, Deep Completions, Key Passes & Passing Network
- Progressive Carries, Final-Third Entries, Box Touches & Field Tilt %
- PPDA, Pressing Events, Proximity Duels Won %, Interceptions, High & Counter-Press
  (Gegenpressing) Ball Recoveries, High/Mid/Low Block % & Team Compactness
- 5 FIFA EPTS Speed Zones + High-Intensity Accelerations / Decelerations
- Tactical Role & Formation inference + 3.0-10.0 SofaScore/FotMob Player Ratings & MVP
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .multicam import load_multicam_meta
from .stats import (
    attack_directions,
    possession,
    position_series,
    smoothed_speed,
    sprints,
    track_kinematics,
)
from .tactical_ai import (
    compute_ai_predictions_and_form,
    compute_player_radars,
    estimate_offscreen_ghosts,
)
from .tracking import Clip

# Empirical Karun Singh 12x8 Expected Threat (xT) pitch surface (attacking left -> right).
XT_GRID_12X8 = np.array(
    [
        [0.00638303, 0.00779616, 0.00844854, 0.00977659, 0.01126267, 0.01248344, 0.01473596, 0.01745060, 0.02122129, 0.02756312, 0.03485072, 0.03792590],
        [0.00750072, 0.00878589, 0.00942382, 0.01059490, 0.01214719, 0.01384540, 0.01611813, 0.01870347, 0.02401521, 0.02953272, 0.04066992, 0.04647721],
        [0.00887990, 0.00977745, 0.01001304, 0.01110462, 0.01269174, 0.01429128, 0.01685596, 0.01935132, 0.02412240, 0.02855202, 0.05491138, 0.06442595],
        [0.00941056, 0.01082722, 0.01016549, 0.01132376, 0.01262646, 0.01484598, 0.01689528, 0.01997070, 0.02385149, 0.03511326, 0.10805102, 0.25745362],
        [0.00941056, 0.01082722, 0.01016549, 0.01132376, 0.01262646, 0.01484598, 0.01689528, 0.01997070, 0.02385149, 0.03511326, 0.10805102, 0.25745362],
        [0.00887990, 0.00977745, 0.01001304, 0.01110462, 0.01269174, 0.01429128, 0.01685596, 0.01935132, 0.02412240, 0.02855202, 0.05491138, 0.06442595],
        [0.00750072, 0.00878589, 0.00942382, 0.01059490, 0.01214719, 0.01384540, 0.01611813, 0.01870347, 0.02401521, 0.02953272, 0.04066992, 0.04647721],
        [0.00638303, 0.00779616, 0.00844854, 0.00977659, 0.01126267, 0.01248344, 0.01473596, 0.01745060, 0.02122129, 0.02756312, 0.03485072, 0.03792590],
    ],
    dtype=float,
)


def xt_value(
    x: float, y: float, attack_sign: int, length: float = 105.0, width: float = 68.0
) -> float:
    """Bilinearly interpolated Expected Threat (xT) for attacking toward `attack_sign * +x`."""
    ax = float(np.clip(attack_sign * x, -length / 2, length / 2))
    ay = float(np.clip(attack_sign * y, -width / 2, width / 2))
    u = ((ax + length / 2) / length) * 12.0 - 0.5
    v = ((ay + width / 2) / width) * 8.0 - 0.5
    u = float(np.clip(u, 0.0, 11.0))
    v = float(np.clip(v, 0.0, 7.0))
    i0, j0 = int(math.floor(v)), int(math.floor(u))
    i1, j1 = min(7, i0 + 1), min(11, j0 + 1)
    du, dv = u - j0, v - i0
    val = (
        (1 - dv) * (1 - du) * XT_GRID_12X8[i0, j0]
        + (1 - dv) * du * XT_GRID_12X8[i0, j1]
        + dv * (1 - du) * XT_GRID_12X8[i1, j0]
        + dv * du * XT_GRID_12X8[i1, j1]
    )
    return float(val)


def _xt_cell(
    x: float, y: float, attack_sign: int, length: float = 105.0, width: float = 68.0
) -> tuple[int, int]:
    ax = float(np.clip(attack_sign * x, -length / 2, length / 2 - 1e-6))
    ay = float(np.clip(attack_sign * y, -width / 2, width / 2 - 1e-6))
    col = int(np.clip(math.floor(((ax + length / 2) / length) * 12), 0, 11))
    row = int(np.clip(math.floor(((ay + width / 2) / width) * 8), 0, 7))
    return row, col


def _effective_directions(clip: Clip) -> tuple[dict[str, int], str]:
    """Use strict attack_directions when available, else best-effort team mean-x fallback."""
    strict = attack_directions(clip)
    if strict is not None:
        src = "metadata" if clip.meta.home_attacks else "inferred"
        return strict, src
    usable = np.fromiter((clip.usable(f) for f in range(clip.meta.n_frames)), bool)
    df = clip.frames
    df = df.loc[df.observed & usable[df.frame.to_numpy()] & df.role.isin(["home", "away"])]
    if not df.empty:
        means = df.groupby("role").x.mean()
        if "home" in means and "away" in means and abs(means["home"] - means["away"]) > 0.5:
            sign = 1 if means["home"] < means["away"] else -1
            return {"home": sign, "away": -sign}, "heuristic_mean_x"
    return {"home": 1, "away": -1}, "default_right"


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


def _is_near_or_outside_fov(
    clip: Clip, frame: int, x: float, y: float, margin_m: float = 2.0
) -> bool:
    """Return True if (x, y) is outside or within `margin_m` of the pitch or camera FOV boundary."""
    hl = clip.meta.pitch_length / 2.0
    hw = clip.meta.pitch_width / 2.0
    if abs(x) >= hl - margin_m or abs(y) >= hw - margin_m:
        return True
    if clip.view is None:
        return False
    poly = clip.visible_polygon(frame)
    if poly is None or len(poly) < 3:
        return True
    pos = True
    neg = True
    min_edge_dist = 999.0
    n = len(poly)
    for i in range(n):
        ax, ay = float(poly[i, 0]), float(poly[i, 1])
        bx, by = float(poly[(i + 1) % n, 0]), float(poly[(i + 1) % n, 1])
        cross = (bx - ax) * (y - ay) - (by - ay) * (x - ax)
        if cross < -1e-4:
            pos = False
        if cross > 1e-4:
            neg = False
        dx, dy = bx - ax, by - ay
        seg_l2 = dx * dx + dy * dy
        if seg_l2 > 1e-6:
            t = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / seg_l2))
            d = math.hypot(x - (ax + t * dx), y - (ay + t * dy))
            min_edge_dist = min(min_edge_dist, d)
    if not (pos or neg):
        return True
    return min_edge_dist <= margin_m


def _bounded_tanh(raw: float, neg_cap: float, pos_cap: float, scale: float = 1.0) -> float:
    """Smooth zero-anchored asymmetric tanh saturation in `[-neg_cap, +pos_cap]`."""
    x = float(raw) / max(1e-6, float(scale))
    return float(pos_cap * math.tanh(x)) if x >= 0.0 else float(neg_cap * math.tanh(x))


def _camera_diagnostics(clip: Clip) -> dict:
    multicam = getattr(clip, "_multicam_meta", None) or load_multicam_meta(clip._folder)
    usable_frames = [f for f in range(clip.meta.n_frames) if clip.usable(f)]
    df = clip.frames
    obs_players = (
        df.loc[df.observed & df.role.isin(["home", "away"])]
        .groupby("frame")
        .size()
    )
    mean_players = (
        float(np.mean([obs_players.get(f, 0) for f in usable_frames]))
        if usable_frames
        else 0.0
    )

    if multicam and "report" in multicam:
        rep = multicam["report"]
        cov = float(rep.get("union_coverage_pct", 0.0))
        return {
            "camera_mode": "dual_camera",
            "confidence_tier": "Dual-Camera Pro" if cov >= 70 else "Dual-Camera Overlap",
            "usable_frames": len(usable_frames),
            "total_frames": clip.meta.n_frames,
            "mean_pitch_coverage_pct": round(cov, 1),
            "cam1_coverage_pct": rep.get("cam1_coverage_pct"),
            "cam2_coverage_pct": rep.get("cam2_coverage_pct"),
            "sync_offset_s": rep.get("offset_s"),
            "cross_camera_rmse_m": rep.get("cross_camera_rmse_m"),
            "mean_visible_players": round(mean_players, 1),
        }

    if clip.view is None and clip.meta.source_video is None:
        return {
            "camera_mode": "full_pitch_tracking",
            "confidence_tier": "Full-Pitch Stadium Tracking",
            "usable_frames": len(usable_frames),
            "total_frames": clip.meta.n_frames,
            "mean_pitch_coverage_pct": 100.0 if usable_frames else 0.0,
            "mean_visible_players": round(mean_players, 1),
        }

    length, width = clip.meta.pitch_length, clip.meta.pitch_width
    gx = np.linspace(-length / 2 + 1.5, length / 2 - 1.5, 35)
    gy = np.linspace(-width / 2 + 1.5, width / 2 - 1.5, 22)
    gxx, gyy = np.meshgrid(gx, gy)
    grid_pts = np.column_stack((gxx.ravel(), gyy.ravel()))
    step = max(1, len(usable_frames) // 80) if usable_frames else 1
    sampled = usable_frames[::step]
    covs = []
    for f in sampled:
        poly = clip.visible_polygon(f)
        if poly is not None:
            covs.append(float(_inside_convex(poly, grid_pts).mean() * 100.0))
    mean_cov = float(np.mean(covs)) if covs else 0.0
    return {
        "camera_mode": "single_camera",
        "confidence_tier": (
            "Single-Camera Wide Tactical"
            if mean_cov >= 55
            else "Single-Camera Broadcast (In-View Adjusted)"
        ),
        "usable_frames": len(usable_frames),
        "total_frames": clip.meta.n_frames,
        "mean_pitch_coverage_pct": round(mean_cov, 1),
        "mean_visible_players": round(mean_players, 1),
    }


def _point_in_triangle(pt: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> bool:
    def sign(p1, p2, p3):
        return (p1[0] - p3[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[1] - p3[1])

    d1, d2, d3 = sign(pt, a, b), sign(pt, b, c), sign(pt, c, a)
    has_neg = (d1 < 0) or (d2 < 0) or (d3 < 0)
    has_pos = (d1 > 0) or (d2 > 0) or (d3 > 0)
    return not (has_neg and has_pos)


def _shot_xg(
    x: float,
    y: float,
    attack_sign: int,
    opp_points: np.ndarray,
    length: float = 105.0,
) -> tuple[float, float, float, int]:
    """Geometric goal-angle + defender-cone-blockers + pressure xG model.

    Returns `(xg, distance_m, goal_angle_deg, close_cone_blockers)` where
    `close_cone_blockers` counts outfield defenders (excluding at most 1 goalkeeper
    near the goalmouth) within `9.0m` inside the shot cone.
    """
    goal_x = attack_sign * (length / 2.0)
    dx = max(0.4, abs(goal_x - x))
    dy = abs(y)
    dist_m = math.hypot(dx, dy)
    post_half = 3.66
    # Visible goal angle subtended by the two posts at (goal_x, +-3.66).
    v1 = np.array([goal_x - x, -post_half - y], dtype=float)
    v2 = np.array([goal_x - x, post_half - y], dtype=float)
    cos_ang = float(
        np.clip(
            np.dot(v1, v2) / max(1e-6, np.linalg.norm(v1) * np.linalg.norm(v2)),
            -1.0,
            1.0,
        )
    )
    angle_rad = math.acos(cos_ang)

    ball_pt = np.array([x, y], dtype=float)
    p_left = np.array([goal_x, -post_half], dtype=float)
    p_right = np.array([goal_x, post_half], dtype=float)

    cone_opp: list[tuple[float, float]] = []
    nearest_def = 99.0
    if len(opp_points) > 0:
        dists = np.linalg.norm(opp_points - ball_pt, axis=1)
        nearest_def = float(dists.min())
        for op, d_ball in zip(opp_points, dists):
            if _point_in_triangle(op, ball_pt, p_left, p_right):
                d_goal_line = abs(goal_x - float(op[0]))
                cone_opp.append((float(d_ball), d_goal_line, abs(float(op[1]))))

    # Identify at most 1 goalkeeper positioned near the goalmouth (<= 6.0m from goal line, |y| <= 5.5m),
    # so an outfield shot-blocker standing directly in front of the shooter is never miscounted as GK.
    gk_idx = None
    best_gk_d = 99.0
    for idx_c, (d_ball, d_gl, abs_oy) in enumerate(cone_opp):
        if d_gl <= 6.0 and abs_oy <= 5.5 and (dist_m <= 6.5 or d_ball > 2.5):
            if d_gl < best_gk_d:
                best_gk_d = d_gl
                gk_idx = idx_c

    outfield_blockers = 0
    close_cone_blockers = 0
    for idx_c, (d_ball, _, _) in enumerate(cone_opp):
        if idx_c == gk_idx:
            continue
        outfield_blockers += 1
        if d_ball <= 9.0:
            close_cone_blockers += 1

    z = (
        -1.15
        + 1.95 * angle_rad
        - 0.085 * dist_m
        - 0.45 * min(outfield_blockers, 3)
        - (0.35 if nearest_def < 1.8 else 0.0)
    )
    xg = 1.0 / (1.0 + math.exp(-z))
    return (
        float(np.clip(xg, 0.01, 0.96)),
        round(dist_m, 2),
        round(math.degrees(angle_rad), 1),
        close_cone_blockers,
    )


def _detect_possession_spells(
    clip: Clip,
    owners: pd.DataFrame,
    frame_lookup: dict[tuple[int, int], tuple[float, float]],
    ball_by_frame: dict[int, tuple[float, float]] | None = None,
    ball_vel_span: dict[int, tuple[float, float, float]] | None = None,
) -> list[dict]:
    """Group consecutive known-owner frames into player possession spells and suppress 1-frame fly-bys."""
    known = owners.dropna(subset=["owner_track_id", "owner_role"])
    if known.empty:
        return []
    fps = max(0.5, float(clip.meta.fps))
    raw_spells: list[dict] = []
    cur = None
    max_bridge_frames = max(2, int(round(0.75 * fps)))
    for row in known.itertuples():
        f = int(row.frame)
        tid = int(row.owner_track_id)
        role = str(row.owner_role)
        xy = frame_lookup.get((f, tid))
        if xy is None:
            continue
        b_xy = ball_by_frame.get(f, xy) if ball_by_frame else xy
        d_ball = math.hypot(xy[0] - b_xy[0], xy[1] - b_xy[1])
        if (
            cur is not None
            and cur["track_id"] == tid
            and cur["role"] == role
            and (f - cur["end_frame"]) <= max_bridge_frames
        ):
            cur["end_frame"] = f
            cur["end_xy"] = xy
            cur["touch_frames"] += 1
            cur["min_ball_dist"] = min(cur["min_ball_dist"], d_ball)
        else:
            if cur is not None:
                raw_spells.append(cur)
            cur = {
                "track_id": tid,
                "role": role,
                "start_frame": f,
                "end_frame": f,
                "start_xy": xy,
                "end_xy": xy,
                "touch_frames": 1,
                "min_ball_dist": d_ball,
            }
    if cur is not None:
        raw_spells.append(cur)

    if len(raw_spells) < 3:
        return raw_spells

    # Suppress transient 1-frame opponent "fly-by" owners between two spells of team A:
    # if team B appears for only 1 isolated frame while the ball travels fast (>= 7.5 m/s)
    # along a continuous non-deflected pass trajectory (or without dispossessing a continuing
    # dribbler), drop the 1-frame fly-by so team A's pass/carry connects cleanly.
    spells: list[dict] = []
    merge_bridge = max(3, int(round(1.5 * fps)))
    hl = clip.meta.pitch_length / 2.0
    for idx, sp in enumerate(raw_spells):
        if 0 < idx < len(raw_spells) - 1 and sp["touch_frames"] == 1:
            prev_s = spells[-1] if spells else raw_spells[idx - 1]
            nxt_s = raw_spells[idx + 1]
            if (
                prev_s["role"] == nxt_s["role"]
                and sp["role"] != prev_s["role"]
                and (nxt_s["start_frame"] - prev_s["end_frame"]) / fps <= 5.0
            ):
                fc = sp["start_frame"]
                v_in = (
                    (ball_vel_span.get(fc - 1) or ball_vel_span.get(prev_s["end_frame"]))
                    if ball_vel_span
                    else None
                )
                v_out = (
                    (ball_vel_span.get(fc) or ball_vel_span.get(fc + 1))
                    if ball_vel_span
                    else None
                )
                dt_chord = max(1.0 / fps, (nxt_s["start_frame"] - prev_s["end_frame"]) / fps)
                chord_spd = (
                    math.hypot(
                        nxt_s["start_xy"][0] - prev_s["end_xy"][0],
                        nxt_s["start_xy"][1] - prev_s["end_xy"][1],
                    )
                    / dt_chord
                )
                spd_fly = max(
                    v_in[0] if v_in else 0.0,
                    v_out[0] if v_out else 0.0,
                    chord_spd,
                )
                sharp_reversal = False
                if v_in is not None and v_out is not None and v_in[0] >= 2.0 and v_out[0] >= 2.0:
                    cos_turn = (v_in[1] * v_out[1] + v_in[2] * v_out[2]) / (v_in[0] * v_out[0])
                    if cos_turn < 0.25:
                        sharp_reversal = True
                # Never suppress a genuine 1-touch attacking shot strike near either goal!
                is_one_touch_shot_zone = (
                    sp["min_ball_dist"] <= 1.65
                    and v_out is not None
                    and v_out[0] >= 12.5
                    and (
                        math.hypot(hl - sp["start_xy"][0], sp["start_xy"][1]) <= 26.0
                        or math.hypot(-hl - sp["start_xy"][0], sp["start_xy"][1]) <= 26.0
                    )
                    and abs(v_out[1]) > 5.0
                )
                if not is_one_touch_shot_zone:
                    is_fast_flyby = spd_fly >= 7.5 and not sharp_reversal
                    is_same_carrier = prev_s["track_id"] == nxt_s["track_id"] and not sharp_reversal
                    is_grazing_pass = sp["min_ball_dist"] > 2.0 and spd_fly >= 4.5 and not sharp_reversal
                    if is_fast_flyby or is_same_carrier or is_grazing_pass:
                        continue

        sp_copy = dict(sp)
        if (
            spells
            and spells[-1]["track_id"] == sp_copy["track_id"]
            and spells[-1]["role"] == sp_copy["role"]
            and (sp_copy["start_frame"] - spells[-1]["end_frame"]) <= merge_bridge
        ):
            spells[-1]["end_frame"] = sp_copy["end_frame"]
            spells[-1]["end_xy"] = sp_copy["end_xy"]
            spells[-1]["touch_frames"] += sp_copy["touch_frames"]
            spells[-1]["min_ball_dist"] = min(spells[-1]["min_ball_dist"], sp_copy["min_ball_dist"])
        else:
            spells.append(sp_copy)
    return spells


def _infer_formation_and_roles(
    player_centroids: dict[int, tuple[str, float, float]],
    directions: dict[str, int],
    length: float,
    width: float,
    obs_counts: dict[int, int] | None = None,
) -> tuple[dict[str, str], dict[int, str]]:
    """Infer tactical positions (GK/DF/MF/FW) and team formation strings."""
    roles_out: dict[int, str] = {}
    formations: dict[str, str] = {"home": "N/A", "away": "N/A"}

    for team in ("home", "away"):
        sign = directions[team]
        members = [
            (tid, sign * x, sign * y)
            for tid, (r, x, y) in player_centroids.items()
            if r == team
        ]
        if not members:
            continue
        members.sort(key=lambda item: item[1])  # deepest to highest

        gk_id = None
        outfield = members
        deepest_tid, deepest_ax, deepest_ay = members[0]
        if deepest_ax <= -length / 2 + 20.0 and abs(deepest_ay) <= 18.0 and (
            len(members) == 1 or members[1][1] - deepest_ax >= 3.5
        ):
            gk_id = deepest_tid
            roles_out[gk_id] = "GK"
            outfield = members[1:]

        if not outfield:
            formations[team] = "GK only"
            continue

        # Select at most 10 primary outfield starters (most observed frames) for the 3-line formation string,
        # while still assigning positional roles to every tracked player/substitute.
        if len(outfield) > 10 and obs_counts:
            starters = sorted(outfield, key=lambda m: -obs_counts.get(m[0], 0))[:10]
            starters.sort(key=lambda item: item[1])
        else:
            starters = outfield[:10]

        xs_all = np.array([m[1] for m in outfield], dtype=float)
        x_min, x_max = float(xs_all.min()), float(xs_all.max())
        span = max(1.0, x_max - x_min)

        def lateral_role(ay_val: float, line_tag: str) -> str:
            # Note: after multiplying y by attack_sign, negative y is Left flank when sign=+1
            # (since top/far is -y and attacking +x means left wing is -y).
            if line_tag == "DF":
                if ay_val < -width * 0.16:
                    return "LB"
                if ay_val > width * 0.16:
                    return "RB"
                return "CB"
            if line_tag == "MF":
                if ay_val < -width * 0.20:
                    return "LM"
                if ay_val > width * 0.20:
                    return "RM"
                return "CM"
            if ay_val < -width * 0.18:
                return "LW"
            if ay_val > width * 0.18:
                return "RW"
            return "ST"

        if len(starters) < 6 or span < 8.0:
            for tid, ax_val, ay_val in outfield:
                rel = (ax_val - x_min) / span if span >= 4.0 else 0.5
                tag = "DF" if rel < 0.34 else ("MF" if rel < 0.70 else "FW")
                roles_out[tid] = lateral_role(ay_val, tag)
            formations[team] = f"Partial ({len(members)} visible)"
            continue

        # Partition primary outfielders (<= 10) into 3 tactical lines (DF - MF - FW) via optimal 1D splits.
        xs = np.array([m[1] for m in starters], dtype=float)
        n_out = len(starters)
        best_split = (max(1, round(n_out * 0.4)), max(2, round(n_out * 0.75)))
        best_sse = float("inf")
        for i in range(2, max(3, n_out - 1)):
            for j in range(i + 1, n_out):
                d_c, m_c, f_c = i, j - i, n_out - j
                if n_out >= 9 and not (3 <= d_c <= 5 and 2 <= m_c <= 5 and 1 <= f_c <= 4):
                    continue
                g1, g2, g3 = xs[:i], xs[i:j], xs[j:]
                if len(g1) == 0 or len(g2) == 0 or len(g3) == 0:
                    continue
                sse = (
                    float(np.sum((g1 - g1.mean()) ** 2))
                    + float(np.sum((g2 - g2.mean()) ** 2))
                    + float(np.sum((g3 - g3.mean()) ** 2))
                )
                if sse < best_sse:
                    best_sse = sse
                    best_split = (i, j)

        i_sp, j_sp = best_split
        cut1 = 0.5 * (xs[i_sp - 1] + xs[i_sp])
        cut2 = 0.5 * (xs[j_sp - 1] + xs[j_sp])
        for tid, ax_val, ay_val in outfield:
            tag = "DF" if ax_val <= cut1 else ("MF" if ax_val <= cut2 else "FW")
            roles_out[tid] = lateral_role(ay_val, tag)
        d_cnt, m_cnt, f_cnt = i_sp, j_sp - i_sp, n_out - j_sp
        suffix = "" if n_out >= 9 else f" ({len(members)} vis)"
        formations[team] = f"{d_cnt}-{m_cnt}-{f_cnt}{suffix}"

    return formations, roles_out


def full_analytics(clip: Clip) -> dict:
    """Compute complete SofaScore / FotMob Pro match & player analytics bundle."""
    fps = clip.meta.fps
    n_frames = clip.meta.n_frames
    duration_s = n_frames / fps if fps > 0 else 0.0
    length, width = clip.meta.pitch_length, clip.meta.pitch_width
    directions, direction_source = _effective_directions(clip)
    cam_diag = _camera_diagnostics(clip)

    usable_arr = np.fromiter((clip.usable(f) for f in range(n_frames)), bool)
    usable_count = int(usable_arr.sum())
    usable_duration_s = usable_count / fps if fps > 0 else 0.0

    obs = clip.frames.loc[clip.frames.observed & usable_arr[clip.frames.frame.to_numpy()]].copy()
    players_obs = obs.loc[obs.role.isin(["home", "away"])].copy()
    balls_obs = obs.loc[obs.role == "ball"].sort_values("frame").drop_duplicates("frame").copy()

    frame_lookup = {
        (int(r.frame), int(r.track_id)): (float(r.x), float(r.y))
        for r in players_obs.itertuples()
    }
    team_points_by_frame: dict[tuple[int, str], np.ndarray] = {
        (int(f), str(role)): grp[["x", "y"]].to_numpy(dtype=float)
        for (f, role), grp in players_obs.groupby(["frame", "role"], sort=False)
    }
    ball_by_frame = {
        int(r.frame): (float(r.x), float(r.y)) for r in balls_obs.itertuples()
    }

    # Ball speed series for release/shot detection + spanned velocity for fly-by & FOV projection.
    ball_speed_by_frame: dict[int, tuple[float, float, float]] = {}
    ball_vel_span: dict[int, tuple[float, float, float]] = {}
    if len(balls_obs) >= 2:
        bf = balls_obs.frame.to_numpy(dtype=int)
        bxy = balls_obs[["x", "y"]].to_numpy(dtype=float)
        max_shot_gap = max(3, int(round(0.35 * fps)))
        max_span_gap = max(4, int(round(1.6 * fps)))
        for idx in range(len(bf) - 1):
            df_gap = int(bf[idx + 1] - bf[idx])
            if 1 <= df_gap <= max_span_gap:
                dt = df_gap / fps
                vx = float((bxy[idx + 1, 0] - bxy[idx, 0]) / dt)
                vy = float((bxy[idx + 1, 1] - bxy[idx, 1]) / dt)
                spd = math.hypot(vx, vy)
                if spd <= 42.0:
                    if df_gap <= max_shot_gap:
                        ball_speed_by_frame[int(bf[idx])] = (spd, vx, vy)
                    for f_fill in range(int(bf[idx]), int(bf[idx + 1])):
                        ball_vel_span[f_fill] = (spd, vx, vy)

    poss_radius = 2.5 if fps >= 6.0 else 2.8
    owners = possession(clip, radius_m=poss_radius)
    spells = _detect_possession_spells(
        clip, owners, frame_lookup, ball_by_frame=ball_by_frame, ball_vel_span=ball_vel_span
    )

    # Initialize per-player and per-team accumulators.
    track_roles = (
        clip.frames.loc[clip.frames.role.isin(["home", "away"])]
        .drop_duplicates("track_id")
        .set_index("track_id")
        .role.to_dict()
    )
    p_stats: dict[int, dict] = {}
    for tid, r_str in track_roles.items():
        p_stats[int(tid)] = {
            "track_id": int(tid),
            "team": str(r_str),
            "touches": 0,
            "possession_s": 0.0,
            "passes_completed": 0,
            "passes_attempted": 0,
            "progressive_passes": 0,
            "line_breaking_passes": 0,
            "key_passes": 0,
            "switches_of_play": 0,
            "crosses": 0,
            "deep_completions": 0,
            "pass_xt": 0.0,
            "carries": 0,
            "progressive_carries": 0,
            "carry_distance_m": 0.0,
            "carry_xt": 0.0,
            "shots": 0,
            "shots_on_target": 0,
            "shots_off_target": 0,
            "shots_blocked": 0,
            "xg": 0.0,
            "xgot": 0.0,
            "big_chances_created": 0,
            "big_chances_missed": 0,
            "box_entries": 0,
            "box_touches": 0,
            "final_third_touches": 0,
            "interceptions": 0,
            "recoveries": 0,
            "high_recoveries": 0,
            "counterpress_recoveries": 0,
            "pressing_actions": 0,
            "duels_won": 0,
            "duels_lost": 0,
            "turnovers": 0,
        }

    xt_grid_team = {
        "home": np.zeros((8, 12), dtype=float),
        "away": np.zeros((8, 12), dtype=float),
    }
    pass_events = []
    carry_events = []
    recovery_events = []
    shot_events = []

    last_loss_by_team: dict[str, int] = {}

    # Pre-detect debounced Pressing Waves (>= 3.5s cooldown) & 1v1 Proximity Duels.
    duel_events = []
    duel_win_frames_by_team: dict[str, list[int]] = {"home": [], "away": []}
    pressing_counts = {"home": 0, "away": 0}
    last_duel_frame = -9999
    duel_cooldown = max(4, int(round(3.5 * fps)))
    press_wave_cooldown = max(4, int(round(3.5 * fps)))
    last_team_press_frame = {"home": -9999, "away": -9999}
    last_player_press_frame: dict[int, int] = {}

    owner_id_arr = owners.owner_track_id.to_numpy()
    owner_role_arr = owners.owner_role.to_numpy()

    for f in range(n_frames):
        if not usable_arr[f] or f not in ball_by_frame:
            continue
        bx, by = ball_by_frame[f]
        p_home = team_points_by_frame.get((f, "home"), np.empty((0, 2)))
        p_away = team_points_by_frame.get((f, "away"), np.empty((0, 2)))

        # Pressing wave check against active ball owner (debounced >= 3.5s per defending team & player).
        o_role = owner_role_arr[f]
        o_tid = owner_id_arr[f]
        if pd.notna(o_role) and pd.notna(o_tid):
            carrier_role = str(o_role)
            carrier_tid = int(o_tid)
            def_role = "away" if carrier_role == "home" else "home"
            c_xy = frame_lookup.get((f, carrier_tid))
            if c_xy is not None and (f - last_team_press_frame[def_role]) >= press_wave_cooldown:
                sub_defs = players_obs.loc[
                    (players_obs.frame == f) & (players_obs.role == def_role)
                ]
                for d_row in sub_defs.itertuples():
                    d_tid = int(d_row.track_id)
                    d_now = math.hypot(float(d_row.x) - c_xy[0], float(d_row.y) - c_xy[1])
                    if d_now <= 2.8:
                        prev_xy = frame_lookup.get((f - 1, d_tid))
                        prev_c = frame_lookup.get((f - 1, carrier_tid))
                        closing = (
                            (math.hypot(prev_xy[0] - prev_c[0], prev_xy[1] - prev_c[1]) - d_now) * fps
                            if (prev_xy is not None and prev_c is not None)
                            else 0.0
                        )
                        if closing >= 1.6 and (
                            f - last_player_press_frame.get(d_tid, -9999)
                        ) >= press_wave_cooldown:
                            last_team_press_frame[def_role] = f
                            last_player_press_frame[d_tid] = f
                            pressing_counts[def_role] += 1
                            if d_tid in p_stats:
                                p_stats[d_tid]["pressing_actions"] += 1
                            break

        # 1v1 Proximity Duel check (both teams simultaneously within 1.95m of ball).
        if (
            f - last_duel_frame >= duel_cooldown
            and len(p_home) > 0
            and len(p_away) > 0
        ):
            dh = np.linalg.norm(p_home - [bx, by], axis=1)
            da = np.linalg.norm(p_away - [bx, by], axis=1)
            if dh.min() <= 1.95 and da.min() <= 1.95:
                sub_h = players_obs.loc[
                    (players_obs.frame == f) & (players_obs.role == "home")
                ]
                sub_a = players_obs.loc[
                    (players_obs.frame == f) & (players_obs.role == "away")
                ]
                h_tid = int(sub_h.iloc[int(np.argmin(dh))].track_id)
                a_tid = int(sub_a.iloc[int(np.argmin(da))].track_id)
                prior_own = owners.iloc[max(0, f - max(2, int(round(1.5 * fps)))) : f + 1].owner_role.dropna()
                poss_before = str(prior_own.iloc[-1]) if not prior_own.empty else None
                lookahead = owners.iloc[
                    f + 1 : min(n_frames, f + 1 + max(3, int(round(2.0 * fps))))
                ].owner_role.dropna()
                if not lookahead.empty:
                    win_role = str(lookahead.value_counts().index[0])
                    win_id = h_tid if win_role == "home" else a_tid
                    lose_id = a_tid if win_role == "home" else h_tid
                    if win_id in p_stats:
                        p_stats[win_id]["duels_won"] += 1
                    if lose_id in p_stats:
                        p_stats[lose_id]["duels_lost"] += 1
                    duel_events.append(
                        {
                            "frame": f,
                            "t_s": round(f / fps, 2),
                            "xy": [round(bx, 2), round(by, 2)],
                            "home_track_id": h_tid,
                            "away_track_id": a_tid,
                            "winner_team": win_role,
                            "winner_track_id": win_id,
                            "poss_team_before": poss_before,
                        }
                    )
                    duel_win_frames_by_team[win_role].append(f)
                    last_duel_frame = f

    # 1. Process Carries & Touches from spells.
    for sp in spells:
        tid, role = sp["track_id"], sp["role"]
        if tid not in p_stats:
            continue
        ps = p_stats[tid]
        sign = directions[role]
        ps["touches"] += 1
        ps["possession_s"] += (sp["end_frame"] - sp["start_frame"] + 1) / fps

        sx, sy = sp["start_xy"]
        ex, ey = sp["end_xy"]
        if sign * sx >= length / 6.0 or sign * ex >= length / 6.0:
            ps["final_third_touches"] += 1
        if (sign * sx >= length / 2.0 - 16.5 and abs(sy) <= 20.16) or (
            sign * ex >= length / 2.0 - 16.5 and abs(ey) <= 20.16
        ):
            ps["box_touches"] += 1

        disp = math.hypot(ex - sx, ey - sy)
        dur_s = (sp["end_frame"] - sp["start_frame"]) / fps if fps > 0 else 0.0
        if disp >= 3.0 or dur_s >= 0.45:
            ps["carries"] += 1
            ps["carry_distance_m"] += disp
            goal_pt = (sign * length / 2.0, 0.0)
            d_before = math.hypot(goal_pt[0] - sx, goal_pt[1] - sy)
            d_after = math.hypot(goal_pt[0] - ex, goal_pt[1] - ey)
            prog_gain = d_before - d_after
            entered_box = (
                not (sign * sx >= length / 2.0 - 16.5 and abs(sy) <= 20.16)
                and (sign * ex >= length / 2.0 - 16.5 and abs(ey) <= 20.16)
            )
            is_prog = (prog_gain >= 5.0 and sign * ex > -length * 0.1) or entered_box
            if is_prog:
                ps["progressive_carries"] += 1
            if entered_box:
                ps["box_entries"] += 1
            dxt = max(
                0.0,
                xt_value(ex, ey, sign, length, width)
                - xt_value(sx, sy, sign, length, width),
            )
            ps["carry_xt"] += dxt
            r_cell, c_cell = _xt_cell(ex, ey, sign, length, width)
            xt_grid_team[role][r_cell, c_cell] += dxt
            carry_events.append(
                {
                    "team": role,
                    "track_id": tid,
                    "start_frame": sp["start_frame"],
                    "end_frame": sp["end_frame"],
                    "t_s": round(sp["start_frame"] / fps, 2),
                    "start_xy": [round(sx, 2), round(sy, 2)],
                    "end_xy": [round(ex, 2), round(ey, 2)],
                    "distance_m": round(disp, 2),
                    "progressive": bool(is_prog),
                    "into_final_third": bool(
                        sign * sx < length / 6.0 <= sign * ex
                    ),
                    "into_box": bool(entered_box),
                    "xt": round(dxt, 4),
                }
            )

    # 2. Process Pass transitions, Camera-FOV Censoring, Turnovers, Interceptions & Recoveries.
    max_pass_gap_s = 4.8 if fps <= 2.5 else 4.5
    censored_transitions = 0
    for idx in range(len(spells) - 1):
        a, b = spells[idx], spells[idx + 1]
        gap_s = (b["start_frame"] - a["end_frame"]) / fps if fps > 0 else 99.0
        if not bool(usable_arr[a["end_frame"] : b["start_frame"] + 1].all()):
            continue
        sx, sy = a["end_xy"]
        ex, ey = b["start_xy"]
        dist = math.hypot(ex - sx, ey - sy)
        role_a = a["role"]
        sign_a = directions[role_a]
        opp_role = "away" if role_a == "home" else "home"

        if a["role"] == b["role"] and a["track_id"] != b["track_id"] and gap_s <= max_pass_gap_s:
            # Completed Pass!
            pa = p_stats.get(a["track_id"])
            if pa:
                pa["passes_attempted"] += 1
                pa["passes_completed"] += 1

            goal_pt = (sign_a * length / 2.0, 0.0)
            d_before = math.hypot(goal_pt[0] - sx, goal_pt[1] - sy)
            d_after = math.hypot(goal_pt[0] - ex, goal_pt[1] - ey)
            prog_gain = d_before - d_after
            started_in_box = sign_a * sx >= length / 2.0 - 16.5 and abs(sy) <= 20.16
            ended_in_box = sign_a * ex >= length / 2.0 - 16.5 and abs(ey) <= 20.16
            into_box = (not started_in_box) and ended_in_box
            into_final_third = sign_a * sx < length / 6.0 <= sign_a * ex
            is_prog = (
                prog_gain >= 10.0
                or (sign_a * sx >= 0 and prog_gain >= 7.0)
                or into_box
            )

            # Check opponents bypassed along attacking axis for Line-Breaking Pass.
            opp_pts = team_points_by_frame.get((a["end_frame"], opp_role), np.empty((0, 2)))
            bypassed = 0
            through_ball = False
            if len(opp_pts) > 0 and sign_a * (ex - sx) > 3.0:
                opp_ax = sign_a * opp_pts[:, 0]
                start_ax, end_ax = sign_a * sx, sign_a * ex
                bypassed = int(np.sum((opp_ax > start_ax + 0.5) & (opp_ax < end_ax - 0.5)))
                if len(opp_pts) >= 4:
                    sorted_opp = np.sort(opp_ax)
                    def_line_ax = sorted_opp[-2]  # last outfield defender (excluding keeper)
                    through_ball = start_ax < def_line_ax - 0.5 and end_ax >= def_line_ax
            is_line_breaking = bypassed >= 2 or through_ball
            is_switch = abs(ey - sy) >= 35.0
            is_cross = (
                sign_a * sx >= length / 6.0
                and abs(sy) >= 18.0
                and ended_in_box
            )
            is_deep = (not is_cross) and d_after <= 20.0
            dx_att = sign_a * (ex - sx)
            direction = (
                "forward" if dx_att > 2.5 else ("backward" if dx_att < -2.5 else "lateral")
            )
            len_bucket = "short" if dist < 15.0 else ("medium" if dist < 30.0 else "long")
            dxt = max(
                0.0,
                xt_value(ex, ey, sign_a, length, width)
                - xt_value(sx, sy, sign_a, length, width),
            )
            r_cell, c_cell = _xt_cell(ex, ey, sign_a, length, width)
            xt_grid_team[role_a][r_cell, c_cell] += dxt

            if pa:
                if is_prog:
                    pa["progressive_passes"] += 1
                if is_line_breaking:
                    pa["line_breaking_passes"] += 1
                if is_switch:
                    pa["switches_of_play"] += 1
                if is_cross:
                    pa["crosses"] += 1
                if is_deep:
                    pa["deep_completions"] += 1
                if into_box:
                    pa["box_entries"] += 1
                pa["pass_xt"] += dxt

            pass_events.append(
                {
                    "team": role_a,
                    "passer_id": a["track_id"],
                    "receiver_id": b["track_id"],
                    "completed": True,
                    "frame": a["end_frame"],
                    "receive_frame": b["start_frame"],
                    "t_s": round(a["end_frame"] / fps, 2),
                    "start_xy": [round(sx, 2), round(sy, 2)],
                    "end_xy": [round(ex, 2), round(ey, 2)],
                    "length_m": round(dist, 2),
                    "length_bucket": len_bucket,
                    "direction": direction,
                    "progressive": bool(is_prog),
                    "line_breaking": bool(is_line_breaking),
                    "through_ball": bool(through_ball),
                    "switch_of_play": bool(is_switch),
                    "cross": bool(is_cross),
                    "deep_completion": bool(is_deep),
                    "into_final_third": bool(into_final_third),
                    "into_box": bool(into_box),
                    "key_pass": False,
                    "xt": round(dxt, 4),
                }
            )
        elif a["role"] != b["role"]:
            max_turnover_gap_s = 4.2
            if gap_s > max_turnover_gap_s:
                censored_transitions += 1
                continue

            # Camera-FOV Censoring: when a spell ends because the ball (or projected pass target)
            # exits or sits within 2.0m of the CAM FOV boundary followed by an unobserved gap
            # (>= 2 frames without ball), classify as censored_out_of_view (no failed pass / turnover).
            missing_ball_frames = sum(
                1 for f_g in range(a["end_frame"] + 1, b["start_frame"]) if f_g not in ball_by_frame
            )
            max_unobs_run = 0
            cur_unobs = 0
            for f_g in range(a["end_frame"] + 1, b["start_frame"]):
                if f_g not in ball_by_frame:
                    cur_unobs += 1
                    max_unobs_run = max(max_unobs_run, cur_unobs)
                else:
                    cur_unobs = 0

            bx_end, by_end = ball_by_frame.get(a["end_frame"], (sx, sy))
            v_rel = (
                ball_speed_by_frame.get(a["end_frame"])
                or ball_vel_span.get(a["end_frame"])
                or ball_vel_span.get(max(0, a["end_frame"] - 1))
                or (0.0, 0.0, 0.0)
            )
            near_fov_exit = (
                _is_near_or_outside_fov(clip, a["end_frame"], bx_end, by_end, margin_m=2.0)
                or _is_near_or_outside_fov(clip, b["start_frame"], ex, ey, margin_m=2.0)
                or any(
                    _is_near_or_outside_fov(
                        clip,
                        a["end_frame"],
                        bx_end + v_rel[1] * dt_p,
                        by_end + v_rel[2] * dt_p,
                        margin_m=2.0,
                    )
                    for dt_p in (0.5, 1.0, 1.5)
                )
            )
            censored_out_of_view = missing_ball_frames >= 2 and (
                near_fov_exit or (clip.view is not None and (max_unobs_run / fps) >= 1.5)
            )
            if censored_out_of_view:
                censored_transitions += 1
                continue

            # Only count an incomplete pass / turnover when the opposing team genuinely establishes
            # controlled possession (>= 2 frames, connected teammate spell, or clear interception/duel win)
            # inside view, after team A genuinely held or passed the ball!
            duel_tol = max(1, int(round(0.8 * fps)))
            b_won_duel = any(
                abs(df_w - b["start_frame"]) <= duel_tol
                for df_w in duel_win_frames_by_team[b["role"]]
            )
            b_chains_to_teammate = (
                idx + 2 < len(spells)
                and spells[idx + 2]["role"] == b["role"]
                and (spells[idx + 2]["start_frame"] - b["end_frame"]) / fps <= 4.0
                and (spells[idx + 2]["touch_frames"] >= 2 or duration_s <= 60.0)
            )
            b_not_immediately_lost = (
                idx + 2 >= len(spells)
                or spells[idx + 2]["role"] == b["role"]
                or (spells[idx + 2]["start_frame"] - b["end_frame"]) / fps > 2.5
            )
            b_controlled = (
                b["touch_frames"] >= 2
                or b_chains_to_teammate
                or (b_won_duel and b_not_immediately_lost)
            )

            a_prev_teammate = (
                idx > 0
                and spells[idx - 1]["role"] == a["role"]
                and (a["start_frame"] - spells[idx - 1]["end_frame"]) / fps <= 4.0
                and (spells[idx - 1]["touch_frames"] >= 2 or duration_s <= 60.0)
            )
            a_had_control = (
                a["touch_frames"] >= 2
                or a_prev_teammate
                or (idx == 0 and a.get("min_ball_dist", 2.0) <= 1.8)
            )
            if not a_had_control:
                continue

            pa = p_stats.get(a["track_id"])
            pb = p_stats.get(b["track_id"])
            rel_speeds = [
                ball_speed_by_frame[f][0]
                for f in range(max(a["start_frame"], a["end_frame"] - 1), min(n_frames, a["end_frame"] + 2))
                if f in ball_speed_by_frame
            ]
            peak_rel = max(rel_speeds + [v_rel[0]], default=0.0)
            is_failed_pass = 3.5 <= dist <= 38.0 and gap_s <= 3.8 and peak_rel >= 4.2

            if not b_controlled:
                # Deflected / broken-up pass inside view without controlled opposing takeover:
                # record incomplete pass attempt on passer A, without counting a controlled turnover.
                if is_failed_pass and b.get("min_ball_dist", 2.5) <= 2.2:
                    if pa:
                        pa["passes_attempted"] += 1
                    dx_att = sign_a * (ex - sx)
                    direction = (
                        "forward" if dx_att > 2.5 else ("backward" if dx_att < -2.5 else "lateral")
                    )
                    len_bucket = "short" if dist < 15.0 else ("medium" if dist < 30.0 else "long")
                    pass_events.append(
                        {
                            "team": role_a,
                            "passer_id": a["track_id"],
                            "receiver_id": None,
                            "intercepted_by": None,
                            "completed": False,
                            "frame": a["end_frame"],
                            "receive_frame": b["start_frame"],
                            "t_s": round(a["end_frame"] / fps, 2),
                            "start_xy": [round(sx, 2), round(sy, 2)],
                            "end_xy": [round(ex, 2), round(ey, 2)],
                            "length_m": round(dist, 2),
                            "length_bucket": len_bucket,
                            "direction": direction,
                            "progressive": False,
                            "line_breaking": False,
                            "through_ball": False,
                            "switch_of_play": bool(abs(ey - sy) >= 35.0),
                            "cross": False,
                            "deep_completion": False,
                            "into_final_third": False,
                            "into_box": False,
                            "key_pass": False,
                            "xt": 0.0,
                        }
                    )
                continue

            # Genuine Possession Turnover -> Controlled Recovery for team B!
            last_loss_by_team[role_a] = a["end_frame"]
            if pa:
                pa["turnovers"] += 1

            is_intercepted_pass = is_failed_pass and gap_s <= 2.0 and peak_rel >= 6.0
            if is_failed_pass:
                if pa:
                    pa["passes_attempted"] += 1
                if pb and is_intercepted_pass:
                    pb["interceptions"] += 1
                dx_att = sign_a * (ex - sx)
                direction = (
                    "forward" if dx_att > 2.5 else ("backward" if dx_att < -2.5 else "lateral")
                )
                len_bucket = "short" if dist < 15.0 else ("medium" if dist < 30.0 else "long")
                pass_events.append(
                    {
                        "team": role_a,
                        "passer_id": a["track_id"],
                        "receiver_id": None,
                        "intercepted_by": b["track_id"] if is_intercepted_pass else None,
                        "completed": False,
                        "frame": a["end_frame"],
                        "receive_frame": b["start_frame"],
                        "t_s": round(a["end_frame"] / fps, 2),
                        "start_xy": [round(sx, 2), round(sy, 2)],
                        "end_xy": [round(ex, 2), round(ey, 2)],
                        "length_m": round(dist, 2),
                        "length_bucket": len_bucket,
                        "direction": direction,
                        "progressive": False,
                        "line_breaking": False,
                        "through_ball": False,
                        "switch_of_play": bool(abs(ey - sy) >= 35.0),
                        "cross": False,
                        "deep_completion": False,
                        "into_final_third": False,
                        "into_box": False,
                        "key_pass": False,
                        "xt": 0.0,
                    }
                )

            sign_b = directions[b["role"]]
            goal_b_dist = math.hypot(sign_b * length / 2.0 - ex, ey)
            is_high_rec = goal_b_dist <= 40.0
            prev_loss = last_loss_by_team.get(b["role"])
            is_counterpress = (
                prev_loss is not None and 0 < (b["start_frame"] - prev_loss) / fps <= 5.0
            )
            if pb:
                pb["recoveries"] += 1
                if is_high_rec:
                    pb["high_recoveries"] += 1
                if is_counterpress:
                    pb["counterpress_recoveries"] += 1
            recovery_events.append(
                {
                    "team": b["role"],
                    "track_id": b["track_id"],
                    "frame": b["start_frame"],
                    "t_s": round(b["start_frame"] / fps, 2),
                    "xy": [round(ex, 2), round(ey, 2)],
                    "height_m": round(sign_b * ex + length / 2.0, 2),
                    "high_recovery": bool(is_high_rec),
                    "counterpress": bool(is_counterpress),
                    "interception": bool(is_intercepted_pass),
                }
            )

    # 3. Detect Shot Attempts (strict <= 28.5m, vetoes, outcomes, xGOT) & assign Key Passes.
    last_shot_frame = -9999
    cooldown_frames = max(4, int(round(3.5 * fps)))
    shot_spd_short_min = 11.5 if fps >= 5.0 else 12.8
    shot_max_dist = 28.5
    rel_lookahead = max(2, int(round(0.65 * fps)))

    for sp in spells:
        role = sp["role"]
        sign = directions[role]
        opp_role = "away" if role == "home" else "home"
        f_rel = sp["end_frame"]
        if f_rel - last_shot_frame < cooldown_frames:
            continue

        # Goal-Kick / Own-Box Veto: never classify a ball starting inside the team's OWN penalty box as a shot.
        sp_sx, sp_sy = sp["start_xy"]
        sx, sy = sp["end_xy"]
        if (sign * sp_sx <= -length / 2.0 + 16.5 and abs(sp_sy) <= 20.16) or (
            sign * sx <= -length / 2.0 + 16.5 and abs(sy) <= 20.16
        ):
            continue

        goal_x = sign * (length / 2.0)
        if math.hypot(goal_x - sx, sy) > shot_max_dist + 3.0:
            continue

        # Check ball velocity vector at/immediately after release [f_rel .. f_rel + rel_lookahead].
        best_burst = None
        for f_chk in range(f_rel, min(n_frames, f_rel + rel_lookahead + 1)):
            if f_chk not in ball_speed_by_frame or f_chk not in ball_by_frame:
                continue
            spd, vx, vy = ball_speed_by_frame[f_chk]
            bx, by = ball_by_frame[f_chk]

            # Never classify a ball inside own penalty box as a shot.
            if sign * bx <= -length / 2.0 + 16.5 and abs(by) <= 20.16:
                continue

            # Require attacking player strike within <= 2.4m of the shot origin (vetoes static GK / in-flight ghosts).
            shooter_xy = frame_lookup.get((f_chk, sp["track_id"]), (sx, sy))
            if math.hypot(shooter_xy[0] - bx, shooter_xy[1] - by) > 2.4:
                continue

            # Static 6-yard box GK veto: reject balls sitting next to opponent's 6-yard box controlled by GK.
            if sign * bx >= length / 2.0 - 6.5 and abs(by) <= 10.5:
                opp_at_f = team_points_by_frame.get((f_chk, opp_role), np.empty((0, 2)))
                prev_spd = ball_vel_span.get(max(0, f_chk - 1), (9.9, 0.0, 0.0))[0]
                if prev_spd < 1.0 and len(opp_at_f) > 0:
                    d_opp_min = float(np.linalg.norm(opp_at_f - np.array([bx, by]), axis=1).min())
                    d_att = math.hypot(shooter_xy[0] - bx, shooter_xy[1] - by)
                    if d_opp_min + 0.25 < d_att:
                        continue

            dist_origin = math.hypot(goal_x - bx, by)
            if dist_origin > shot_max_dist:
                continue

            req_spd = 16.5 if dist_origin > 20.0 else shot_spd_short_min
            req_cone_y = 5.5 if dist_origin > 20.0 else 6.4

            if spd >= req_spd and sign * vx > 5.0:
                t_to_goal = (goal_x - bx) / vx if abs(vx) > 1e-5 else 999.0
                if 0.0 <= t_to_goal <= 2.6:
                    y_at_goal = by + vy * t_to_goal
                    if abs(y_at_goal) <= req_cone_y:
                        if best_burst is None or spd > best_burst[0]:
                            best_burst = (spd, bx, by, y_at_goal, f_chk, dist_origin)

        if best_burst is not None:
            spd, bx, by, y_goal, f_shot, dist_origin = best_burst

            # Downstream Teammate Reception Veto:
            # If ANY teammate gains/touches the ball downstream (closer to goal, > 3m from shooter,
            # within 2.5s) inside the field of play (|x| < length/2 - 1.2), it is a PASS/CROSS/THROUGH-BALL!
            veto_horizon_f = min(n_frames - 1, f_shot + int(math.ceil(2.5 * fps)))
            is_downstream_pass = False
            for sp_next in spells:
                if (
                    sp_next["role"] == role
                    and sp_next["track_id"] != sp["track_id"]
                    and f_shot < sp_next["start_frame"] <= veto_horizon_f
                ):
                    tx, ty = sp_next["start_xy"]
                    b_rx, b_ry = ball_by_frame.get(sp_next["start_frame"], (tx, ty))
                    rx_chk, ry_chk = (b_rx, b_ry) if math.hypot(tx - b_rx, ty - b_ry) <= 2.8 else (tx, ty)
                    if (
                        abs(rx_chk) < length / 2.0 - 1.2
                        and math.hypot(goal_x - rx_chk, ry_chk) < dist_origin - 0.8
                        and math.hypot(rx_chk - bx, ry_chk - by) > 3.0
                    ):
                        is_downstream_pass = True
                        break

            if not is_downstream_pass:
                for f_aft in range(f_shot + 1, veto_horizon_f + 1):
                    if f_aft not in ball_by_frame:
                        continue
                    b_ax, b_ay = ball_by_frame[f_aft]
                    if (
                        abs(b_ax) < length / 2.0 - 1.2
                        and math.hypot(goal_x - b_ax, b_ay) < dist_origin - 0.8
                        and math.hypot(b_ax - bx, b_ay - by) > 3.0
                    ):
                        o_tid_aft = owner_id_arr[f_aft]
                        o_role_aft = owner_role_arr[f_aft]
                        if (
                            pd.notna(o_role_aft)
                            and pd.notna(o_tid_aft)
                            and str(o_role_aft) == role
                            and int(o_tid_aft) != sp["track_id"]
                        ):
                            is_downstream_pass = True
                            break
            if is_downstream_pass:
                continue

            opp_pts = team_points_by_frame.get((f_shot, opp_role), np.empty((0, 2)))
            xg_val, s_dist, s_ang, n_blk = _shot_xg(bx, by, sign, opp_pts, length)
            if n_blk > 0:
                outcome = "blocked"
            elif abs(y_goal) <= 3.66:
                outcome = "on_target"
            else:
                outcome = "off_target"
            on_target = outcome == "on_target"
            eff_spd = spd
            if fps <= 5.0 and spd * 3.6 > 102.0 and (f_shot + 2) in ball_by_frame:
                b2x, b2y = ball_by_frame[f_shot + 2]
                spd_2f = math.hypot(b2x - bx, b2y - by) / (2.0 / fps)
                if spd_2f >= shot_spd_short_min:
                    eff_spd = 0.35 * spd + 0.65 * spd_2f
            ball_speed_kmh = round(min(112.0, eff_spd * 3.6), 1)
            if on_target:
                xgot_val = float(
                    np.clip(
                        xg_val
                        * (
                            1.12
                            + 0.28 * min(1.0, abs(y_goal) / 3.66)
                            + 0.12 * min(1.0, ball_speed_kmh / 85.0)
                        ),
                        0.03,
                        0.98,
                    )
                )
            else:
                xgot_val = 0.0

            ps = p_stats.get(sp["track_id"])
            if ps:
                ps["shots"] += 1
                ps["xg"] += xg_val
                ps["xgot"] += xgot_val
                if outcome == "on_target":
                    ps["shots_on_target"] += 1
                elif outcome == "blocked":
                    ps["shots_blocked"] += 1
                else:
                    ps["shots_off_target"] += 1
                if xg_val >= 0.25 and outcome == "off_target":
                    ps["big_chances_missed"] += 1

            # Check for Key Pass feeding this shooter within 5s.
            kp_passer = None
            for pev in reversed(pass_events):
                if (
                    pev["completed"]
                    and pev["team"] == role
                    and pev["receiver_id"] == sp["track_id"]
                    and 0 <= (f_shot - pev["receive_frame"]) / fps <= 5.0
                ):
                    pev["key_pass"] = True
                    kp_passer = pev["passer_id"]
                    if kp_passer in p_stats:
                        p_stats[kp_passer]["key_passes"] += 1
                        if xg_val >= 0.22:
                            p_stats[kp_passer]["big_chances_created"] += 1
                    break

            shot_events.append(
                {
                    "team": role,
                    "shooter_id": sp["track_id"],
                    "assisted_by": kp_passer,
                    "frame": f_shot,
                    "t_s": round(f_shot / fps, 2),
                    "xy": [round(bx, 2), round(by, 2)],
                    "target_y_m": round(y_goal, 2),
                    "outcome": outcome,
                    "on_target_trajectory": bool(on_target),
                    "ball_speed_kmh": ball_speed_kmh,
                    "distance_m": s_dist,
                    "goal_angle_deg": s_ang,
                    "blockers_in_cone": n_blk,
                    "xg": round(xg_val, 3),
                    "xgot": round(xgot_val, 3),
                }
            )
            last_shot_frame = f_shot

    # 5. Physical Performance: 5 FIFA Speed Zones + High-Intensity Accelerations/Decelerations.
    phys_max_mps = 9.7  # 34.9 km/h physiological football sprint ceiling
    kinetics = track_kinematics(clip, max_speed=phys_max_mps)
    sm_speed = smoothed_speed(clip, max_speed=phys_max_mps)
    sprint_df = sprints(clip)
    sprint_counts = sprint_df.groupby("track_id").size().to_dict() if not sprint_df.empty else {}

    dt_frame = 1.0 / fps if fps > 0 else 0.0
    physical_by_track: dict[int, dict] = {}
    accel_step = max(1, int(round(0.25 * fps)))
    min_burst_frames = max(2, int(round(0.25 * fps)))

    for tid in p_stats:
        physical_by_track[tid] = {
            "distance_m": 0.0,
            "meters_per_min": 0.0,
            "top_speed_kmh": 0.0,
            "mean_speed_kmh": 0.0,
            "sprints": int(sprint_counts.get(tid, 0)),
            "accelerations_high": 0,
            "decelerations_high": 0,
            "peak_accel_mps2": 0.0,
            "zones_distance_m": {
                "walking_0_7_kmh": 0.0,
                "jogging_7_14_kmh": 0.0,
                "running_14_19_8_kmh": 0.0,
                "hsr_19_8_25_2_kmh": 0.0,
                "sprinting_25_2_plus_kmh": 0.0,
            },
            "hsr_plus_sprint_m": 0.0,
        }

    for tid, grp in kinetics.groupby("track_id", sort=False):
        tid_int = int(tid)
        if tid_int not in physical_by_track:
            continue
        dist_total = float(grp.cum_distance_m.max()) if not grp.empty else 0.0
        obs_f = int((players_obs.track_id == tid_int).sum())
        obs_min = (obs_f / fps) / 60.0 if fps > 0 else 0.0
        physical_by_track[tid_int]["distance_m"] = round(dist_total, 1)
        physical_by_track[tid_int]["meters_per_min"] = (
            round(dist_total / obs_min, 1) if obs_min >= 0.05 else 0.0
        )

    for tid, grp in sm_speed.groupby("track_id", sort=False):
        tid_int = int(tid)
        if tid_int not in physical_by_track:
            continue
        grp = grp.sort_values("frame")
        sp_mps = grp.speed_mps.to_numpy(dtype=float)
        frames_t = grp.frame.to_numpy(dtype=int)
        valid_sp = sp_mps[np.isfinite(sp_mps)]
        if len(valid_sp) == 0:
            continue
        sp_kmh = valid_sp * 3.6
        physical_by_track[tid_int]["top_speed_kmh"] = round(float(sp_kmh.max()), 1)
        physical_by_track[tid_int]["mean_speed_kmh"] = round(float(sp_kmh.mean()), 1)

        # FIFA Speed Zone distances (using v * dt per valid smoothed sample).
        z = physical_by_track[tid_int]["zones_distance_m"]
        d_samples = valid_sp * dt_frame
        z["walking_0_7_kmh"] = round(float(d_samples[sp_kmh < 7.0].sum()), 1)
        z["jogging_7_14_kmh"] = round(
            float(d_samples[(sp_kmh >= 7.0) & (sp_kmh < 14.0)].sum()), 1
        )
        z["running_14_19_8_kmh"] = round(
            float(d_samples[(sp_kmh >= 14.0) & (sp_kmh < 19.8)].sum()), 1
        )
        z["hsr_19_8_25_2_kmh"] = round(
            float(d_samples[(sp_kmh >= 19.8) & (sp_kmh < 25.2)].sum()), 1
        )
        z["sprinting_25_2_plus_kmh"] = round(float(d_samples[sp_kmh >= 25.2].sum()), 1)
        physical_by_track[tid_int]["hsr_plus_sprint_m"] = round(
            z["hsr_19_8_25_2_kmh"] + z["sprinting_25_2_plus_kmh"], 1
        )

        # Centred accelerations / decelerations.
        if len(sp_mps) > 2 * accel_step:
            dv = sp_mps[2 * accel_step :] - sp_mps[: -2 * accel_step]
            df_span = frames_t[2 * accel_step :] - frames_t[: -2 * accel_step]
            ok = np.isfinite(dv) & (df_span == 2 * accel_step)
            acc = np.where(ok, dv / ((2 * accel_step) * dt_frame), np.nan)
            acc = np.where(np.abs(acc) <= 8.5, acc, np.nan)
            finite_acc = acc[np.isfinite(acc)]
            if len(finite_acc):
                physical_by_track[tid_int]["peak_accel_mps2"] = round(
                    float(np.max(np.abs(finite_acc))), 2
                )

                def count_bursts(cond_arr: np.ndarray) -> int:
                    bursts, run_len = 0, 0
                    for flag in cond_arr:
                        if flag:
                            run_len += 1
                        else:
                            if run_len >= min_burst_frames:
                                bursts += 1
                            run_len = 0
                    if run_len >= min_burst_frames:
                        bursts += 1
                    return bursts

                physical_by_track[tid_int]["accelerations_high"] = count_bursts(
                    np.isfinite(acc) & (acc >= 2.5)
                )
                physical_by_track[tid_int]["decelerations_high"] = count_bursts(
                    np.isfinite(acc) & (acc <= -2.5)
                )

    # 6. Team Territory, Field Tilt, Pitch Thirds, Flanks, Block Height & PPDA.
    pos_series = position_series(clip)
    territory = {"home": {}, "away": {}}

    # Ball pitch-thirds distribution (overall match tilt).
    ball_thirds = {"home_def": 0, "middle": 0, "away_def": 0}
    if not balls_obs.empty:
        h_sign = directions["home"]
        bx_att = h_sign * balls_obs.x.to_numpy(dtype=float)
        h_def_pct = round(float((bx_att < -length / 6.0).mean() * 100.0), 1)
        h_att_pct = round(float((bx_att > length / 6.0).mean() * 100.0), 1)
        ball_thirds = {
            "home_defensive_third_pct": h_def_pct,
            "middle_third_pct": round(max(0.0, 100.0 - h_def_pct - h_att_pct), 1),
            "home_attacking_third_pct": h_att_pct,
        }

    ft_touches_home = sum(
        ps["final_third_touches"] for ps in p_stats.values() if ps["team"] == "home"
    )
    ft_touches_away = sum(
        ps["final_third_touches"] for ps in p_stats.values() if ps["team"] == "away"
    )
    ft_total = ft_touches_home + ft_touches_away
    ft_home_pct = round(100.0 * ft_touches_home / ft_total, 1) if ft_total else 50.0
    field_tilt = {
        "home": ft_home_pct,
        "away": round(100.0 - ft_home_pct, 1) if ft_total else 50.0,
    }

    # Attack flanks (Left / Centre / Right in attacking third).
    attack_flanks = {"home": {"left_pct": 0.0, "centre_pct": 0.0, "right_pct": 0.0}, "away": {"left_pct": 0.0, "centre_pct": 0.0, "right_pct": 0.0}}
    for team in ("home", "away"):
        sign = directions[team]
        att_pts = []
        for sp in spells:
            if sp["role"] == team:
                for xy in (sp["start_xy"], sp["end_xy"]):
                    if sign * xy[0] >= length / 6.0:
                        att_pts.append(sign * xy[1])
        if att_pts:
            arr_y = np.asarray(att_pts, dtype=float)
            l_pct = round(float((arr_y < -width / 6.0).mean() * 100.0), 1)
            r_pct = round(float((arr_y > width / 6.0).mean() * 100.0), 1)
            attack_flanks[team] = {
                "left_pct": l_pct,
                "centre_pct": round(max(0.0, 100.0 - l_pct - r_pct), 1),
                "right_pct": r_pct,
            }

    # 7. Player Centroids, Tactical Roles, Formations & SofaScore/FotMob 3.0-10.0 Ratings.
    player_centroids: dict[int, tuple[str, float, float]] = {}
    player_obs_counts: dict[int, int] = {}
    for tid, grp in players_obs.groupby("track_id", sort=False):
        tid_int = int(tid)
        if tid_int in p_stats:
            player_obs_counts[tid_int] = len(grp)
            player_centroids[tid_int] = (
                p_stats[tid_int]["team"],
                float(grp.x.mean()),
                float(grp.y.mean()),
            )

    formations, tactical_roles = _infer_formation_and_roles(
        player_centroids, directions, length, width, obs_counts=player_obs_counts
    )

    players_report = []
    mvp_player = None
    active_obs_list = sorted([count for count in player_obs_counts.values() if count > 0], reverse=True)
    median_obs_frames = float(np.median(active_obs_list)) if active_obs_list else 1.0
    starter_median_obs = float(np.median(active_obs_list[:22])) if active_obs_list else 1.0

    for tid, ps in sorted(p_stats.items()):
        phys = physical_by_track[tid]
        obs_frames = int(player_obs_counts.get(tid, 0))
        if obs_frames == 0:
            continue
        team = ps["team"]
        role_code = tactical_roles.get(tid, "MF")
        p_att = ps["passes_attempted"]
        p_cmp = ps["passes_completed"]
        p_acc = round(100.0 * p_cmp / p_att, 1) if p_att > 0 else None

        # Active-minute normalization (`obs_min`) so 20s clips & 90m matches share identical SofaScore 6.50 scale.
        obs_sec = obs_frames / fps if fps > 0 else 60.0
        obs_min = max(0.10, obs_sec / 60.0)
        norm_div = max(0.28, 0.18 + 0.82 * (obs_min / 3.2))

        # Shrink very brief cameos (`obs_frames < 0.20 * median_obs_frames`) smoothly toward 0.0 delta,
        # and gently damp brief sub fragments relative to 22-starter median so 30s fragments don't outrank starters.
        ref_med = max(median_obs_frames, 0.75 * starter_median_obs)
        cameo_thresh = max(3.0, 0.20 * ref_med)
        full_thresh = max(cameo_thresh + 1.0, 0.45 * starter_median_obs)
        if len(active_obs_list) >= 4 and obs_frames < cameo_thresh:
            cameo_scale = float((obs_frames / cameo_thresh) ** 1.2) * 0.65
        elif len(active_obs_list) >= 14 and obs_frames < full_thresh:
            cameo_scale = 0.65 + 0.35 * float((obs_frames - cameo_thresh) / (full_thresh - cameo_thresh))
        else:
            cameo_scale = 1.0

        # 1. Shooting delta in [-0.45, +1.55]: shots on target, xg, xgot, big chances created/missed.
        raw_shoot = (
            0.26 * ps["shots_on_target"]
            + 0.65 * ps["xg"]
            + 1.10 * ps["xgot"]
            + 0.34 * ps["big_chances_created"]
            - 0.34 * ps["big_chances_missed"]
            - 0.10 * ps["shots_off_target"]
        ) / max(0.80, math.sqrt(norm_div))
        d_shoot = _bounded_tanh(raw_shoot, neg_cap=0.45, pos_cap=1.55, scale=1.35) * cameo_scale

        # 2. Passing delta in [-1.10, +1.15]: completed passes rate, accuracy vs 74% ((acc - 74)/25 weighted by attempts),
        #    key passes, line-breaking & progressive passes, pass_xt, with explicit sub-55% volume accuracy penalty.
        acc_term = (
            0.36 * ((p_acc - 74.0) / 25.0) * min(1.30, math.sqrt(p_att / 5.0))
            if (p_acc is not None and p_att > 0)
            else 0.0
        )
        low_acc_pen = (
            0.35 * ((55.0 - p_acc) / 15.0) * min(1.50, p_att / 8.0)
            if (p_acc is not None and p_acc < 55.0 and p_att >= 5)
            else 0.0
        )
        raw_pass = (
            0.038 * (p_cmp / norm_div)
            + acc_term
            - low_acc_pen
            + (
                0.34 * ps["key_passes"]
                + 0.20 * ps["line_breaking_passes"]
                + 0.14 * ps["progressive_passes"]
                + 0.10 * (ps["deep_completions"] + ps["switches_of_play"])
                + 4.2 * ps["pass_xt"]
                - 0.09 * (p_att - p_cmp)
            )
            / norm_div
        )
        d_pass = _bounded_tanh(raw_pass, neg_cap=1.10, pos_cap=1.15, scale=1.60) * cameo_scale

        # 3. Dribbling / Carrying delta in [-1.10, +0.95]: progressive carries, carry_xt, box entries,
        #    athletic sprint work-rate MINUS turnovers/dispossessions (-0.22 * turnovers_rate + heavy turnover drag).
        turnovers_rate = ps["turnovers"] / norm_div
        heavy_to_pen = 0.10 * max(0, ps["turnovers"] - 7)
        work_rate_term = (
            0.08 * math.tanh((phys["meters_per_min"] - 78.0) / 42.0)
            + 0.06 * min(2.5, phys["sprints"] / max(1.0, obs_min * 0.8))
            + 0.025
            * min(
                3.0,
                (phys["accelerations_high"] + phys["decelerations_high"])
                / max(1.0, obs_min * 1.0),
            )
        )
        raw_drib = (
            0.16 * (ps["progressive_carries"] / norm_div)
            + 4.5 * (ps["carry_xt"] / norm_div)
            + 0.18 * (ps["box_entries"] / norm_div)
            + 0.045 * (ps["box_touches"] / norm_div)
            + work_rate_term
            - 0.22 * turnovers_rate
            - heavy_to_pen
        )
        d_drib = _bounded_tanh(raw_drib, neg_cap=1.10, pos_cap=0.95, scale=1.05) * cameo_scale

        # 4. Defending delta in [-0.60, +1.10]: interceptions, log/sqrt-damped recoveries,
        #    duels won minus duels lost (duel win % relative to 50%).
        duel_tot = ps["duels_won"] + ps["duels_lost"]
        duel_net = ps["duels_won"] - ps["duels_lost"]  # 2 * duel_tot * (win_pct - 0.50)
        raw_def = (
            0.20 * math.sqrt(ps["interceptions"])
            + 0.14 * math.log1p(ps["recoveries"])
            + 0.09 * math.log1p(ps["high_recoveries"] + ps["counterpress_recoveries"])
            + 0.05 * math.log1p(ps["pressing_actions"])
            + 0.20 * duel_net
        ) / max(0.85, math.sqrt(norm_div))
        d_def = _bounded_tanh(raw_def, neg_cap=0.60, pos_cap=1.10, scale=1.40) * cameo_scale

        final_rating = round(float(np.clip(6.50 + d_shoot + d_pass + d_drib + d_def, 3.0, 10.0)), 1)
        penalties_val = round(min(0.0, -0.18 * ps["turnovers"] / norm_div) * cameo_scale, 2)

        # Itemized SofaScore +/- contribution breakdown pills (in true SofaScore rating units).
        contribs = []
        if ps["shots"] > 0 or abs(d_shoot) >= 0.05:
            contribs.append(
                {
                    "label": f"{ps['shots']} Shots ({ps['xg']:.2f} xG · {ps['xgot']:.2f} xGOT)",
                    "delta": round(d_shoot, 2),
                }
            )
        if ps["key_passes"] > 0:
            contribs.append(
                {
                    "label": f"{ps['key_passes']} Key Passes",
                    "delta": round(min(0.65, (0.30 * ps["key_passes"]) / norm_div) * cameo_scale, 2),
                }
            )
        if ps["progressive_passes"] + ps["line_breaking_passes"] > 0 or p_att >= 3:
            acc_lbl = f"{p_acc}%" if p_acc is not None else "—"
            contribs.append(
                {
                    "label": f"{p_cmp}/{p_att} Passes ({acc_lbl}) · {ps['progressive_passes'] + ps['line_breaking_passes']} Prog",
                    "delta": round(d_pass, 2),
                }
            )
        if ps["progressive_carries"] > 0 or phys["sprints"] > 0 or phys["top_speed_kmh"] >= 23.0:
            contribs.append(
                {
                    "label": f"{ps['progressive_carries']} Prog Carries · {phys['sprints']} Sprints",
                    "delta": round(max(d_drib, round(work_rate_term * cameo_scale, 2)), 2),
                }
            )
        if ps["recoveries"] + ps["interceptions"] + duel_tot > 0:
            contribs.append(
                {
                    "label": f"{ps['recoveries']} Recov · {ps['interceptions']} Int · {ps['duels_won']}/{duel_tot} Duels",
                    "delta": round(d_def, 2),
                }
            )
        if ps["turnovers"] > 0:
            contribs.append(
                {
                    "label": f"{ps['turnovers']} Turnovers",
                    "delta": penalties_val,
                }
            )

        _, cx, cy = player_centroids.get(tid, (team, 0.0, 0.0))
        entry = {
            **ps,
            "tactical_role": role_code,
            "observed_frames": obs_frames,
            "observed_seconds": round(obs_sec, 1),
            "avg_xy": [round(cx, 2), round(cy, 2)],
            "pass_accuracy_pct": p_acc,
            "pass_xt": round(ps["pass_xt"], 4),
            "carry_xt": round(ps["carry_xt"], 4),
            "total_xt": round(ps["pass_xt"] + ps["carry_xt"], 4),
            "carry_distance_m": round(ps["carry_distance_m"], 1),
            "possession_s": round(ps["possession_s"], 1),
            "xg": round(ps["xg"], 3),
            "xgot": round(ps["xgot"], 3),
            "physical": phys,
            "rating": final_rating,
            "rating_contributions": contribs,
            "rating_breakdown": {
                "base": 6.5,
                "shooting": round(d_shoot, 2),
                "passing": round(d_pass, 2),
                "dribbling": round(d_drib, 2),
                "defending": round(d_def, 2),
                "attacking": round(d_shoot, 2),
                "progression": round(d_pass, 2),
                "athletic": round(d_drib, 2),
                "penalties": penalties_val,
            },
        }
        players_report.append(entry)
        if mvp_player is None or (
            entry["rating"],
            entry["total_xt"] + entry["xg"] + entry["xgot"],
            entry["touches"],
        ) > (
            mvp_player["rating"],
            mvp_player["total_xt"] + mvp_player["xg"] + mvp_player["xgot"],
            mvp_player["touches"],
        ):
            mvp_player = entry

    players_report.sort(key=lambda item: (-item["rating"], -item["total_xt"], item["track_id"]))

    # 8. Passing Network per team (nodes + directed pass edges).
    passing_networks = {"home": {"nodes": [], "edges": []}, "away": {"nodes": [], "edges": []}}
    p_by_id = {p["track_id"]: p for p in players_report}
    for team in ("home", "away"):
        for p in players_report:
            if p["team"] == team:
                passing_networks[team]["nodes"].append(
                    {
                        "track_id": p["track_id"],
                        "tactical_role": p["tactical_role"],
                        "x": p["avg_xy"][0],
                        "y": p["avg_xy"][1],
                        "touches": p["touches"],
                        "passes_completed": p["passes_completed"],
                        "rating": p["rating"],
                        "total_xt": p["total_xt"],
                    }
                )
        edge_acc: dict[tuple[int, int], dict] = {}
        for pev in pass_events:
            if pev["completed"] and pev["team"] == team and pev["receiver_id"] is not None:
                key = (int(pev["passer_id"]), int(pev["receiver_id"]))
                if key not in edge_acc:
                    edge_acc[key] = {"count": 0, "progressive_count": 0, "xt": 0.0}
                edge_acc[key]["count"] += 1
                if pev["progressive"]:
                    edge_acc[key]["progressive_count"] += 1
                edge_acc[key]["xt"] += pev["xt"]
        for (src_id, dst_id), info in sorted(
            edge_acc.items(), key=lambda item: -item[1]["count"]
        ):
            if src_id in p_by_id and dst_id in p_by_id:
                passing_networks[team]["edges"].append(
                    {
                        "source": src_id,
                        "target": dst_id,
                        "source_xy": p_by_id[src_id]["avg_xy"],
                        "target_xy": p_by_id[dst_id]["avg_xy"],
                        "count": info["count"],
                        "progressive_count": info["progressive_count"],
                        "xt": round(info["xt"], 4),
                    }
                )

    # 9. SofaScore Attack Momentum Timeline (signed dominance wave [-100 .. +100]).
    bucket_s = 2.0 if duration_s <= 25.0 else (5.0 if duration_s <= 180.0 else 15.0)
    n_buckets = max(1, math.ceil(duration_s / bucket_s)) if duration_s > 0 else 1
    momentum_timeline = []
    for b_idx in range(n_buckets):
        t0 = b_idx * bucket_s
        t1 = min(duration_s, (b_idx + 1) * bucket_s)
        f0 = int(round(t0 * fps))
        f1 = min(n_frames, int(round(t1 * fps)))
        if f1 <= f0:
            continue
        sub_own = owners.iloc[f0:f1].owner_role.dropna()
        h_own = int((sub_own == "home").sum())
        a_own = int((sub_own == "away").sum())
        poss_term = (
            32.0 * (h_own - a_own) / (h_own + a_own) if (h_own + a_own) > 0 else 0.0
        )

        # Ball territory bias toward opponent goal.
        b_xs = [
            directions["home"] * ball_by_frame[f][0] / (length / 2.0)
            for f in range(f0, f1)
            if f in ball_by_frame
        ]
        terr_term = 28.0 * float(np.mean(b_xs)) if b_xs else 0.0

        # xT + shot danger in this window.
        h_threat, a_threat = 0.0, 0.0
        for pev in pass_events:
            if f0 <= pev["frame"] < f1 and pev["completed"]:
                val = 380.0 * pev["xt"] + (14.0 if pev["into_box"] else 0.0)
                if pev["team"] == "home":
                    h_threat += val
                else:
                    a_threat += val
        for cev in carry_events:
            if f0 <= cev["start_frame"] < f1:
                val = 350.0 * cev["xt"] + (12.0 if cev["into_box"] else 0.0)
                if cev["team"] == "home":
                    h_threat += val
                else:
                    a_threat += val
        for sev in shot_events:
            if f0 <= sev["frame"] < f1:
                val = 35.0 + 90.0 * sev["xg"]
                if sev["team"] == "home":
                    h_threat += val
                else:
                    a_threat += val

        raw = poss_term + terr_term + (h_threat - a_threat)
        score = round(float(np.clip(100.0 * math.tanh(raw / 55.0), -100.0, 100.0)), 1)
        momentum_timeline.append(
            {
                "bucket": b_idx,
                "start_s": round(t0, 1),
                "end_s": round(t1, 1),
                "score": score,
                "dominant": "home" if score > 5 else ("away" if score < -5 else "balanced"),
            }
        )

    # 10. Aggregate comprehensive Head-to-Head Team Comparison stats.
    poss_counts = owners.owner_role.value_counts()
    poss_tot = int(poss_counts.sum())
    poss_pct_by_team = {"home": 0.0, "away": 0.0}
    if poss_tot > 0:
        h_poss = round(100.0 * float(poss_counts.get("home", 0)) / poss_tot, 1)
        poss_pct_by_team = {"home": h_poss, "away": round(100.0 - h_poss, 1)}
    teams_summary = {}

    for team in ("home", "away"):
        opp = "away" if team == "home" else "home"
        sign = directions[team]
        opp_sign = directions[opp]
        t_players = [p for p in players_report if p["team"] == team]
        t_passes = [p for p in pass_events if p["team"] == team]
        t_cmp = [p for p in t_passes if p["completed"]]
        t_carries = [c for c in carry_events if c["team"] == team]
        t_shots = [s for s in shot_events if s["team"] == team]
        t_recs = [r for r in recovery_events if r["team"] == team]
        t_duels_won = sum(p["duels_won"] for p in t_players)
        t_duels_lost = sum(p["duels_lost"] for p in t_players)

        # Opta PPDA: opp_passes_in_buildup_60pct / max(1, distinct_def_actions_in_buildup_60pct)
        # where distinct defensive actions in that zone (opp_sign * x <= 0.10 * length, i.e. sign * x >= -0.10 * length)
        # are debounced defensive tackles/duels against opponent possession + interceptions + high recoveries.
        opp_buildup_passes = sum(
            1
            for pev in pass_events
            if pev["team"] == opp and opp_sign * pev["start_xy"][0] <= length * 0.10
        )
        buildup_def_frames = sorted(
            [
                int(d["frame"])
                for d in duel_events
                if sign * d["xy"][0] >= -length * 0.10
                and d.get("poss_team_before") == opp
                and d["winner_team"] == team
            ]
            + [
                int(r["frame"])
                for r in t_recs
                if (r["interception"] or r["high_recovery"])
                and sign * r["xy"][0] >= -length * 0.10
            ]
        )
        ppda_wave_cooldown = max(4, int(round(6.0 * fps)))
        distinct_def_actions = 0
        last_def_f = -9999
        for df_act in buildup_def_frames:
            if df_act - last_def_f >= ppda_wave_cooldown:
                distinct_def_actions += 1
                last_def_f = df_act

        ppda = (
            round(opp_buildup_passes / max(1, distinct_def_actions), 2)
            if (opp_buildup_passes > 0 or distinct_def_actions > 0)
            else None
        )

        # Tactical shape & High/Mid/Low block % from position_series (with in-view single-cam fallback).
        lines = pos_series[f"{team}_line"].dropna().to_numpy(dtype=float)
        if len(lines) == 0:
            inview_lines: list[float] = []
            for f_idx in range(n_frames):
                if not usable_arr[f_idx]:
                    continue
                pts_f = team_points_by_frame.get((f_idx, team))
                if pts_f is None or len(pts_f) < 4:
                    continue
                depths = sign * pts_f[:, 0]
                order_d = np.argsort(depths)
                i0, i1 = int(order_d[0]), int(order_d[1])
                if (
                    depths[i0] <= -length / 2.0 + 16.5
                    and abs(float(pts_f[i0, 1])) <= 20.16
                    and (depths[i1] - depths[i0]) >= 3.0
                ):
                    d_ax = float(depths[i1])
                else:
                    d_ax = float(depths[i0])
                h_m = d_ax + length / 2.0
                if 2.0 <= h_m <= length / 2.0:
                    inview_lines.append(h_m)
            if inview_lines:
                lines = np.asarray(inview_lines, dtype=float)
        areas = pos_series[f"{team}_area"].dropna().to_numpy(dtype=float)
        ns = pos_series[f"{team}_n"].dropna().to_numpy(dtype=float)
        widths = pos_series[f"{team}_width"].dropna().to_numpy(dtype=float)
        lengths_arr = pos_series[f"{team}_length"].dropna().to_numpy(dtype=float)
        spaces = pos_series[f"{team}_space"].dropna().to_numpy(dtype=float)

        block_dist = {"high_block_pct": None, "mid_block_pct": None, "low_block_pct": None}
        if len(lines) > 0:
            hi_pct = round(float((lines >= 40.0).mean() * 100.0), 1)
            lo_pct = round(float((lines < 26.0).mean() * 100.0), 1)
            block_dist = {
                "high_block_pct": hi_pct,
                "mid_block_pct": round(max(0.0, 100.0 - hi_pct - lo_pct), 1),
                "low_block_pct": lo_pct,
            }

        compactness = (
            round(float(np.mean(areas / np.maximum(ns, 1.0))), 1)
            if len(areas) > 0 and len(areas) == len(ns)
            else None
        )

        total_dist = round(sum(p["physical"]["distance_m"] for p in t_players), 1)
        hsr_dist = round(sum(p["physical"]["hsr_plus_sprint_m"] for p in t_players), 1)
        sprint_dist = round(
            sum(
                p["physical"]["zones_distance_m"]["sprinting_25_2_plus_kmh"]
                for p in t_players
            ),
            1,
        )
        top_spd = max((p["physical"]["top_speed_kmh"] for p in t_players), default=0.0)
        avg_rating = (
            round(float(np.mean([p["rating"] for p in t_players])), 2)
            if t_players
            else None
        )

        pass_xt_sum = sum(p["pass_xt"] for p in t_players)
        carry_xt_sum = sum(p["carry_xt"] for p in t_players)
        shots_on = sum(1 for s in t_shots if s["outcome"] == "on_target")
        shots_blk = sum(1 for s in t_shots if s["outcome"] == "blocked")
        shots_off = sum(1 for s in t_shots if s["outcome"] == "off_target")
        shots_in_box = sum(
            1
            for s in t_shots
            if sign * s["xy"][0] >= length / 2.0 - 16.5 and abs(s["xy"][1]) <= 20.16
        )
        big_chances = sum(1 for s in t_shots if s["xg"] >= 0.22)
        opp_shots_on = sum(
            1 for s in shot_events if s["team"] == opp and s["on_target_trajectory"]
        )
        clearances = sum(
            1
            for p in t_cmp
            if sign * p["start_xy"][0] <= -length / 2.0 + 18.0 and p["length_m"] >= 16.0
        )
        opp_half_passes = sum(1 for p in t_cmp if sign * p["end_xy"][0] > 0.0)
        corner_zone_actions = sum(
            1
            for p in t_cmp
            if sign * p["start_xy"][0] >= length / 2.0 - 14.0 and abs(p["start_xy"][1]) >= 22.0
        )
        total_carry_m = round(sum(p["carry_distance_m"] for p in t_players), 1)
        hsr_only_m = round(
            sum(
                p["physical"]["zones_distance_m"]["hsr_19_8_25_2_kmh"]
                for p in t_players
            ),
            1,
        )
        avg_m_per_min = (
            round(float(np.mean([p["physical"]["meters_per_min"] for p in t_players if p["physical"]["meters_per_min"] > 0])), 1)
            if any(p["physical"]["meters_per_min"] > 0 for p in t_players)
            else 0.0
        )
        t_turnovers = sum(p["turnovers"] for p in t_players)

        teams_summary[team] = {
            "name": getattr(clip.meta, team).name,
            "colour": getattr(clip.meta, team).colour,
            "formation": formations[team],
            "average_rating": avg_rating,
            "possession_pct": poss_pct_by_team[team],
            "field_tilt_pct": field_tilt[team],
            "space_control_pct": (
                round(float(spaces.mean() * 100.0), 1) if len(spaces) else None
            ),
            "xg": round(sum(s["xg"] for s in t_shots), 3),
            "xgot": round(sum(s["xgot"] for s in t_shots), 3),
            "big_chances": big_chances,
            "xt": round(pass_xt_sum + carry_xt_sum, 4),
            "pass_xt": round(pass_xt_sum, 4),
            "carry_xt": round(carry_xt_sum, 4),
            "shots": len(t_shots),
            "shots_on_target_trajectory": shots_on,
            "shots_off_target": shots_off,
            "shots_blocked": shots_blk,
            "shots_inside_box": shots_in_box,
            "shots_outside_box": max(0, len(t_shots) - shots_in_box),
            "avg_shot_distance_m": (
                round(float(np.mean([s["distance_m"] for s in t_shots])), 1)
                if t_shots
                else None
            ),
            "peak_shot_speed_kmh": (
                round(max(s["ball_speed_kmh"] for s in t_shots), 1) if t_shots else None
            ),
            "gk_saves_est": opp_shots_on,
            "corner_zone_actions": corner_zone_actions,
            "key_passes": sum(p["key_passes"] for p in t_players),
            "passes_completed": len(t_cmp),
            "passes_attempted": len(t_passes),
            "pass_accuracy_pct": (
                round(100.0 * len(t_cmp) / len(t_passes), 1) if t_passes else None
            ),
            "opposition_half_passes": opp_half_passes,
            "pass_breakdown": {
                "forward": sum(1 for p in t_cmp if p["direction"] == "forward"),
                "lateral": sum(1 for p in t_cmp if p["direction"] == "lateral"),
                "backward": sum(1 for p in t_cmp if p["direction"] == "backward"),
                "short_u15m": sum(1 for p in t_cmp if p["length_bucket"] == "short"),
                "medium_15_30m": sum(1 for p in t_cmp if p["length_bucket"] == "medium"),
                "long_30m_plus": sum(1 for p in t_cmp if p["length_bucket"] == "long"),
            },
            "progressive_passes": sum(p["progressive_passes"] for p in t_players),
            "line_breaking_passes": sum(p["line_breaking_passes"] for p in t_players),
            "through_balls": sum(1 for p in t_cmp if p["through_ball"]),
            "switches_of_play": sum(p["switches_of_play"] for p in t_players),
            "crosses": sum(p["crosses"] for p in t_players),
            "deep_completions": sum(p["deep_completions"] for p in t_players),
            "carries": len(t_carries),
            "carry_distance_m": total_carry_m,
            "progressive_carries": sum(p["progressive_carries"] for p in t_players),
            "final_third_entries": sum(1 for p in t_cmp if p["into_final_third"])
            + sum(1 for c in t_carries if c["into_final_third"]),
            "penalty_box_entries": sum(1 for p in t_cmp if p["into_box"])
            + sum(1 for c in t_carries if c["into_box"]),
            "touches_in_box": sum(p["box_touches"] for p in t_players),
            "attack_flanks": attack_flanks[team],
            "ppda": ppda,
            "pressing_actions": pressing_counts[team],
            "ball_recoveries": len(t_recs),
            "high_recoveries": sum(1 for r in t_recs if r["high_recovery"]),
            "counterpress_recoveries": sum(1 for r in t_recs if r["counterpress"]),
            "avg_recovery_height_m": (
                round(float(np.mean([r["height_m"] for r in t_recs])), 1)
                if t_recs
                else None
            ),
            "interceptions": sum(p["interceptions"] for p in t_players),
            "clearances": clearances,
            "duels_won": t_duels_won,
            "tackles_won": t_duels_won,
            "duels_total": t_duels_won + t_duels_lost,
            "duels_won_pct": (
                round(100.0 * t_duels_won / (t_duels_won + t_duels_lost), 1)
                if (t_duels_won + t_duels_lost) > 0
                else None
            ),
            "turnovers": t_turnovers,
            "dispossessed": t_turnovers,
            "distance_km": round(total_dist / 1000.0, 2),
            "shape": {
                "mean_width_m": round(float(widths.mean()), 1) if len(widths) else None,
                "mean_length_m": (
                    round(float(lengths_arr.mean()), 1) if len(lengths_arr) else None
                ),
                "mean_area_m2": round(float(areas.mean()), 1) if len(areas) else None,
                "compactness_m2_per_player": compactness,
                "mean_defensive_line_m": (
                    round(float(lines.mean()), 1) if len(lines) else None
                ),
                **block_dist,
            },
            "physical": {
                "total_distance_m": total_dist,
                "avg_meters_per_min": avg_m_per_min,
                "hsr_distance_m": hsr_only_m,
                "hsr_plus_sprint_distance_m": hsr_dist,
                "sprint_distance_m": sprint_dist,
                "sprints": sum(p["physical"]["sprints"] for p in t_players),
                "high_accelerations": sum(
                    p["physical"]["accelerations_high"] for p in t_players
                ),
                "high_decelerations": sum(
                    p["physical"]["decelerations_high"] for p in t_players
                ),
                "top_speed_kmh": top_spd,
            },
            "xt_heatmap_8x12": np.round(xt_grid_team[team], 4).tolist(),
        }

    events_bundle = {
        "shots": shot_events,
        "passes": pass_events,
        "carries": carry_events,
        "recoveries": recovery_events,
        "duels": duel_events,
    }

    # 11. Period-split SofaScore statistics (p1 = first half of clip, p2 = second half of clip)
    mid_t = duration_s / 2.0
    mid_f = n_frames // 2

    def _period_slice(t_lo: float, t_hi: float, f_lo: int, f_hi: int) -> dict:
        p_own = owners.iloc[f_lo:f_hi].owner_role.value_counts()
        p_tot = int(p_own.sum())
        p_poss = {"home": 50.0, "away": 50.0}
        if p_tot > 0:
            ph_val = round(100.0 * float(p_own.get("home", 0)) / p_tot, 1)
            p_poss = {"home": ph_val, "away": round(100.0 - ph_val, 1)}
        out = {}
        for team in ("home", "away"):
            p_ps = [p for p in pass_events if p["team"] == team and t_lo <= p["t_s"] < t_hi]
            p_cm = [p for p in p_ps if p["completed"]]
            p_cr = [c for c in carry_events if c["team"] == team and t_lo <= c["t_s"] < t_hi]
            p_sh = [s for s in shot_events if s["team"] == team and t_lo <= s["t_s"] < t_hi]
            p_rc = [r for r in recovery_events if r["team"] == team and t_lo <= r["t_s"] < t_hi]
            p_dw = sum(1 for d in duel_events if t_lo <= d["t_s"] < t_hi and d["winner_team"] == team)
            p_dt = sum(1 for d in duel_events if t_lo <= d["t_s"] < t_hi)
            out[team] = {
                "possession_pct": p_poss[team],
                "xg": round(sum(s["xg"] for s in p_sh), 3),
                "xgot": round(sum(s["xgot"] for s in p_sh), 3),
                "xt": round(sum(p["xt"] for p in p_cm) + sum(c["xt"] for c in p_cr), 4),
                "shots": len(p_sh),
                "shots_on_target_trajectory": sum(1 for s in p_sh if s["on_target_trajectory"]),
                "big_chances": sum(1 for s in p_sh if s["xg"] >= 0.22),
                "passes_completed": len(p_cm),
                "passes_attempted": len(p_ps),
                "pass_accuracy_pct": round(100.0 * len(p_cm) / len(p_ps), 1) if p_ps else None,
                "progressive_passes": sum(1 for p in p_cm if p["progressive"]),
                "line_breaking_passes": sum(1 for p in p_cm if p["line_breaking"]),
                "key_passes": sum(1 for p in p_cm if p["key_pass"]),
                "progressive_carries": sum(1 for c in p_cr if c["progressive"]),
                "final_third_entries": sum(1 for p in p_cm if p["into_final_third"]) + sum(1 for c in p_cr if c["into_final_third"]),
                "penalty_box_entries": sum(1 for p in p_cm if p["into_box"]) + sum(1 for c in p_cr if c["into_box"]),
                "ball_recoveries": len(p_rc),
                "high_recoveries": sum(1 for r in p_rc if r["high_recovery"]),
                "counterpress_recoveries": sum(1 for r in p_rc if r["counterpress"]),
                "interceptions": sum(1 for r in p_rc if r["interception"]),
                "duels_won": p_dw,
                "duels_won_pct": round(100.0 * p_dw / p_dt, 1) if p_dt else None,
            }
        return out

    periods_summary = {
        "p1_label": f"1ST (0–{int(round(mid_t / 60))}')" if duration_s >= 180 else f"1ST (0–{int(round(mid_t))}s)",
        "p2_label": f"2ND ({int(round(mid_t / 60))}–{int(round(duration_s / 60))}')" if duration_s >= 180 else f"2ND ({int(round(mid_t))}–{int(round(duration_s))}s)",
        "p1": _period_slice(0.0, mid_t + 1e-6, 0, mid_f),
        "p2": _period_slice(mid_t + 1e-6, duration_s + 1.0, mid_f, n_frames),
    }

    # 12. AI Off-Screen Ghost Estimator, 5-Axis Radars, Win Predictions & Form/Fatigue Engine
    ghost_frames, ghost_summary = estimate_offscreen_ghosts(
        clip, players_report, formations, directions, owners
    )
    clip._cached_ghost_frames = ghost_frames
    radars = compute_player_radars(players_report, duration_s)
    ai_bundle = compute_ai_predictions_and_form(
        clip, teams_summary, players_report, events_bundle, momentum_timeline, ghost_summary
    )
    for p in players_report:
        tid = int(p["track_id"])
        p["radar"] = radars.get(tid, {"attacking": 65, "technical": 65, "tactical": 65, "defending": 65, "physical": 65})
        p["form"] = ai_bundle["player_form"].get(tid, {"trend": "steady", "fatigue_drop_pct": 0.0})

    return {
        "meta": {
            "source": clip.meta.source,
            "fps": fps,
            "n_frames": n_frames,
            "duration_s": round(duration_s, 2),
            "usable_duration_s": round(usable_duration_s, 2),
            "pitch_length_m": length,
            "pitch_width_m": width,
            "attack_directions": {**directions, "source": direction_source},
            "camera": cam_diag,
        },
        "teams": teams_summary,
        "periods": periods_summary,
        "ghost_summary": ghost_summary,
        "ai": ai_bundle,
        "ball_pitch_thirds": ball_thirds,
        "momentum_timeline": momentum_timeline,
        "mvp": (
            {
                "track_id": mvp_player["track_id"],
                "team": mvp_player["team"],
                "tactical_role": mvp_player["tactical_role"],
                "rating": mvp_player["rating"],
                "total_xt": mvp_player["total_xt"],
                "xg": mvp_player["xg"],
                "xgot": mvp_player["xgot"],
                "passes_completed": mvp_player["passes_completed"],
            }
            if mvp_player
            else None
        ),
        "players": players_report,
        "passing_networks": passing_networks,
        "events": events_bundle,
    }
