"""AI Off-Screen Player Estimator ("Ghost Players"), Match Predictions, Form & Tactical Coach.

Extends single-camera and dual-camera tracking with:
1. 22-Player Full-Pitch Off-Screen State-Space Estimator:
   Reconstructs off-screen teammates & opponents outside the camera FOV polygon
   by coupling bidirectional kinematic velocity decay with ball- & line-anchored
   formation attractors and strict camera-FOV boundary exclusion, plus honest
   uncertainty radius `sigma_m` (1.2m .. 9.5m).
2. Live Win / Draw / Loss Probability & Next-Goal Threat Forecast:
   Calibrated Poisson-xG + Expected Threat (xT) + Field Tilt + Pressing model,
   both full-match and evolving time-bucket curve.
3. Rolling Team/Player Form, Work-Rate & Fatigue Drop Analysis:
   Detects physical intensity drop-offs (`m/min` & high-speed bursts vs peak window)
   and flags amateur coaching substitution alerts.
4. SofaScore 5-Axis Player Attribute Radar (Attacking, Technical, Tactical, Defending, Physical)
   and Automated Tactical / Amateur Training Drill Recommendations.
"""

from __future__ import annotations

import math
import numpy as np
import pandas as pd

from .tracking import Clip

# Canonical 11-player tactical templates in normalized attacking coords:
# depth in [-0.92 (GK) .. +0.72 (ST)], lateral in [-0.78 (Left) .. +0.78 (Right)].
_CANONICAL_11_TEMPLATES: dict[str, list[tuple[str, float, float]]] = {
    "4-3-3": [
        ("GK", -0.91, 0.00),
        ("LB", -0.46, -0.70),
        ("CB", -0.52, -0.24),
        ("CB", -0.52, 0.24),
        ("RB", -0.46, 0.70),
        ("CM", -0.10, -0.42),
        ("CM", -0.18, 0.00),
        ("CM", -0.10, 0.42),
        ("LW", 0.36, -0.68),
        ("ST", 0.48, 0.00),
        ("RW", 0.36, 0.68),
    ],
    "4-4-2": [
        ("GK", -0.91, 0.00),
        ("LB", -0.46, -0.70),
        ("CB", -0.52, -0.24),
        ("CB", -0.52, 0.24),
        ("RB", -0.46, 0.70),
        ("LM", -0.04, -0.68),
        ("CM", -0.12, -0.22),
        ("CM", -0.12, 0.22),
        ("RM", -0.04, 0.68),
        ("ST", 0.44, -0.24),
        ("ST", 0.44, 0.24),
    ],
    "3-5-2": [
        ("GK", -0.91, 0.00),
        ("CB", -0.52, -0.46),
        ("CB", -0.55, 0.00),
        ("CB", -0.52, 0.46),
        ("LM", -0.06, -0.74),
        ("CM", -0.14, -0.34),
        ("CM", -0.20, 0.00),
        ("CM", -0.14, 0.34),
        ("RM", -0.06, 0.74),
        ("ST", 0.44, -0.24),
        ("ST", 0.44, 0.24),
    ],
}


def _pick_template(formation_str: str) -> list[tuple[str, float, float]]:
    clean = (formation_str or "").split()[0].strip()
    if clean in _CANONICAL_11_TEMPLATES:
        return _CANONICAL_11_TEMPLATES[clean]
    if clean.startswith("3-"):
        return _CANONICAL_11_TEMPLATES["3-5-2"]
    if clean.endswith("-2"):
        return _CANONICAL_11_TEMPLATES["4-4-2"]
    return _CANONICAL_11_TEMPLATES["4-3-3"]


def _point_inside_convex(poly: np.ndarray | None, x: float, y: float) -> bool:
    if poly is None or len(poly) < 3:
        return False
    pos = True
    neg = True
    n = len(poly)
    for i in range(n):
        ax, ay = poly[i]
        bx, by = poly[(i + 1) % n]
        cross = (bx - ax) * (y - ay) - (by - ay) * (x - ax)
        if cross < -1e-4:
            pos = False
        if cross > 1e-4:
            neg = False
    return pos or neg


def _push_outside_fov(
    poly: np.ndarray | None,
    x: float,
    y: float,
    hl: float,
    hw: float,
    margin_m: float = 1.8,
) -> tuple[float, float]:
    """Ensure an unobserved off-screen ghost player never sits inside the visible camera FOV."""
    if poly is None or len(poly) < 3 or not _point_inside_convex(poly, x, y):
        return (
            float(np.clip(x, -hl + 0.8, hl - 0.8)),
            float(np.clip(y, -hw + 0.8, hw - 0.8)),
        )

    best_pt = (x, y)
    best_d2 = float("inf")
    cx, cy = float(poly[:, 0].mean()), float(poly[:, 1].mean())
    n = len(poly)
    for i in range(n):
        ax, ay = float(poly[i, 0]), float(poly[i, 1])
        bx, by = float(poly[(i + 1) % n, 0]), float(poly[(i + 1) % n, 1])
        dx, dy = bx - ax, by - ay
        seg_l2 = dx * dx + dy * dy
        if seg_l2 < 1e-6:
            continue
        # Skip edges that lie right along the outer pitch boundary so we don't push out-of-bounds
        if (abs(ax) >= hl - 0.6 and abs(bx) >= hl - 0.6) or (
            abs(ay) >= hw - 0.6 and abs(by) >= hw - 0.6
        ):
            continue
        t = float(np.clip(((x - ax) * dx + (y - ay) * dy) / seg_l2, 0.0, 1.0))
        px, py = ax + t * dx, ay + t * dy
        # Outward unit normal pointing away from polygon centroid
        nx, ny = -dy, dx
        nl = math.hypot(nx, ny)
        nx, ny = nx / nl, ny / nl
        if (px - cx) * nx + (py - cy) * ny < 0:
            nx, ny = -nx, -ny
        ox = float(np.clip(px + margin_m * nx, -hl + 1.0, hl - 1.0))
        oy = float(np.clip(py + margin_m * ny, -hw + 1.0, hw - 1.0))
        d2 = (ox - x) ** 2 + (oy - y) ** 2
        if d2 < best_d2:
            best_d2 = d2
            best_pt = (ox, oy)
    return best_pt


def estimate_offscreen_ghosts(
    clip: Clip,
    players_report: list[dict],
    formations: dict[str, str],
    directions: dict[str, int],
    owners: pd.DataFrame,
) -> tuple[list[list], dict]:
    """Reconstruct off-screen squad positions (`ghost_frames`) & 22-player tactical diagnostics.

    Each frame entry in `ghost_frames[f]` has compact format:
      `[ghost_id, team_code (0=home,1=away), x_m, y_m, sigma_m, role_str]`
    """
    n_frames = clip.meta.n_frames
    fps = max(0.5, float(clip.meta.fps))
    length, width = float(clip.meta.pitch_length), float(clip.meta.pitch_width)
    hl, hw = length / 2.0, width / 2.0

    # Full-pitch tracking datasets already observe all 22 players; no ghosts needed.
    if clip.view is None and clip.meta.source_video is None:
        return [[] for _ in range(n_frames)], {
            "enabled": False,
            "reason": "full_pitch_observed",
            "mean_ghost_players": 0.0,
            "mean_uncertainty_m": 0.0,
            "home_full11_compactness_m2": None,
            "away_full11_compactness_m2": None,
            "weak_side_switch_space_m": {"home": 0.0, "away": 0.0},
        }

    df = clip.frames
    obs_df = df.loc[df.observed & df.role.isin(["home", "away"])].sort_values(["track_id", "frame"])
    balls_df = df.loc[df.observed & (df.role == "ball")].sort_values("frame").drop_duplicates("frame")

    # Smooth interpolated ball trajectory across all frames for tactical coupling
    ball_x = np.zeros(n_frames, dtype=float)
    ball_y = np.zeros(n_frames, dtype=float)
    if not balls_df.empty:
        bf = balls_df.frame.to_numpy(dtype=int)
        ball_x = np.interp(np.arange(n_frames), bf, balls_df.x.to_numpy(dtype=float))
        ball_y = np.interp(np.arange(n_frames), bf, balls_df.y.to_numpy(dtype=float))

    owner_roles = owners.owner_role.to_numpy() if len(owners) == n_frames else np.full(n_frames, None)

    # Build 11 canonical slots per team, binding top observed player IDs by positional match
    slots_by_team: dict[str, list[dict]] = {"home": [], "away": []}
    track_obs_map: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for tid, grp in obs_df.groupby("track_id", sort=False):
        track_obs_map[int(tid)] = (
            grp.frame.to_numpy(dtype=int),
            grp.x.to_numpy(dtype=float),
            grp.y.to_numpy(dtype=float),
        )

    virtual_next_id = 101
    for team in ("home", "away"):
        sign = directions.get(team, 1 if team == "home" else -1)
        tmpl = _pick_template(formations.get(team, "4-3-3"))
        t_players = sorted(
            [p for p in players_report if p["team"] == team],
            key=lambda item: -item.get("observed_frames", 0),
        )[:11]
        used_tids: set[int] = set()

        for role_lbl, nd_x, nw_y in tmpl:
            # Find closest unmatched real squad track in normalized attacking coords
            best_p = None
            best_cost = float("inf")
            for p in t_players:
                tid = int(p["track_id"])
                if tid in used_tids:
                    continue
                px_n = (sign * float(p["avg_xy"][0])) / hl
                py_n = (sign * float(p["avg_xy"][1])) / hw
                role_pen = 0.0 if p.get("tactical_role") == role_lbl else (
                    0.85 if (role_lbl == "GK") != (p.get("tactical_role") == "GK") else 0.18
                )
                c = math.hypot(px_n - nd_x, py_n - nw_y) + role_pen
                if c < best_cost:
                    best_cost = c
                    best_p = p

            if best_p is not None and best_cost <= 1.25:
                tid = int(best_p["track_id"])
                used_tids.add(tid)
                disp_role = best_p.get("tactical_role") or role_lbl
            else:
                tid = virtual_next_id
                virtual_next_id += 1
                disp_role = role_lbl

            slots_by_team[team].append(
                {
                    "slot_id": tid,
                    "role": disp_role,
                    "norm_x": nd_x,
                    "norm_y": nw_y,
                    "obs": track_obs_map.get(tid),
                }
            )

    # Pre-index observed player IDs and team coordinates per frame
    obs_ids_per_frame: list[set[int]] = [set() for _ in range(n_frames)]
    obs_team_xy: dict[tuple[int, str], list[tuple[float, float]]] = {}
    for r in obs_df.itertuples():
        f = int(r.frame)
        if 0 <= f < n_frames:
            obs_ids_per_frame[f].add(int(r.track_id))
            obs_team_xy.setdefault((f, str(r.role)), []).append((float(r.x), float(r.y)))

    ghost_frames: list[list] = [[] for _ in range(n_frames)]
    sigmas_all: list[float] = []
    ghost_counts: list[int] = []
    full_areas: dict[str, list[float]] = {"home": [], "away": []}
    switch_spaces: dict[str, list[float]] = {"home": [], "away": []}

    for f in range(n_frames):
        if not clip.usable(f):
            continue
        poly = clip.visible_polygon(f)
        bx, by = float(ball_x[f]), float(ball_y[f])
        poss_team = owner_roles[f] if f < len(owner_roles) else None
        vis_ids = obs_ids_per_frame[f]
        frame_ghosts = []

        full_pts_team: dict[str, list[tuple[float, float]]] = {
            "home": list(obs_team_xy.get((f, "home"), [])),
            "away": list(obs_team_xy.get((f, "away"), [])),
        }

        for team_code, team in ((0, "home"), (1, "away")):
            sign = directions.get(team, 1 if team == "home" else -1)
            in_poss = bool(pd.notna(poss_team) and str(poss_team) == team)
            att_bx = sign * bx  # [-52.5 .. +52.5] in team's attacking frame
            att_by = sign * by

            # Dynamic team block centre & spread coupled to ball & visible teammates
            vis_pts = obs_team_xy.get((f, team), [])
            block_center_ax = 0.50 * att_bx + (4.5 if in_poss else -5.5)
            if len(vis_pts) >= 3:
                vis_mean_ax = float(np.mean([sign * p[0] for p in vis_pts]))
                block_center_ax = 0.58 * block_center_ax + 0.42 * vis_mean_ax
            block_half_len = 26.5 if in_poss else 19.5
            block_half_wid = 25.5 if in_poss else 18.5
            lateral_shift = (0.20 if in_poss else 0.36) * att_by

            # Count how many real tracks of this team are already visible in this frame
            n_vis_team = len(vis_pts)
            needed_ghosts = max(0, 11 - n_vis_team)
            team_candidates = []

            for sl in slots_by_team[team]:
                sid = sl["slot_id"]
                if sid in vis_ids:
                    continue

                # 1. Tactical attractor in world (x, y) metres
                if sl["role"] == "GK":
                    gk_ax = -hl + 4.5 + 0.14 * max(0.0, att_bx + 15.0)
                    gk_ay = 0.14 * att_by
                    tac_x, tac_y = sign * gk_ax, sign * gk_ay
                else:
                    ax_t = float(np.clip(block_center_ax + sl["norm_x"] * block_half_len, -hl + 6.0, hl - 3.0))
                    ay_t = float(np.clip(lateral_shift + sl["norm_y"] * block_half_wid, -hw + 2.5, hw - 2.5))
                    tac_x, tac_y = sign * ax_t, sign * ay_t

                # 2. Bidirectional kinematic bridge to nearest past & future real sighting
                obs_pack = sl["obs"]
                est_x, est_y = tac_x, tac_y
                min_dt = 12.0
                if obs_pack is not None and len(obs_pack[0]) > 0:
                    f_arr, x_arr, y_arr = obs_pack
                    idx_ins = int(np.searchsorted(f_arr, f))
                    w_past, w_fut = 0.0, 0.0
                    px_p, py_p, px_n, py_n = tac_x, tac_y, tac_x, tac_y
                    if idx_ins > 0:
                        dt_p = (f - int(f_arr[idx_ins - 1])) / fps
                        min_dt = min(min_dt, dt_p)
                        w_past = math.exp(-dt_p / 4.2)
                        px_p, py_p = float(x_arr[idx_ins - 1]), float(y_arr[idx_ins - 1])
                    if idx_ins < len(f_arr):
                        dt_n = (int(f_arr[idx_ins]) - f) / fps
                        min_dt = min(min_dt, dt_n)
                        w_fut = math.exp(-dt_n / 4.2)
                        px_n, py_n = float(x_arr[idx_ins]), float(y_arr[idx_ins])
                    w_tac = max(0.18, 1.0 - 0.55 * max(w_past, w_fut))
                    w_sum = w_past + w_fut + w_tac
                    est_x = (w_past * px_p + w_fut * px_n + w_tac * tac_x) / w_sum
                    est_y = (w_past * py_p + w_fut * py_n + w_tac * tac_y) / w_sum

                was_inside = _point_inside_convex(poly, est_x, est_y)
                gx, gy = _push_outside_fov(poly, est_x, est_y, hl, hw, margin_m=1.8)
                sigma = round(float(np.clip(1.3 + 1.05 * min_dt, 1.3, 9.2)), 1)
                # Prefer slots whose natural position is genuinely outside the current FOV
                team_candidates.append((1 if was_inside else 0, min_dt, sid, gx, gy, sigma, sl["role"]))

            team_candidates.sort(key=lambda item: (item[0], item[1]))
            for _, _, sid, gx, gy, sigma, r_str in team_candidates[:needed_ghosts]:
                frame_ghosts.append([int(sid), team_code, round(gx, 2), round(gy, 2), sigma, r_str])
                full_pts_team[team].append((gx, gy))
                sigmas_all.append(sigma)

            # Full-11 estimated block area (outfielders excluding deepest GK)
            pts11 = full_pts_team[team]
            if len(pts11) >= 5:
                arr11 = np.asarray(pts11, dtype=float)
                span_x = float(np.percentile(arr11[:, 0], 90) - np.percentile(arr11[:, 0], 15))
                span_y = float(np.percentile(arr11[:, 1], 92) - np.percentile(arr11[:, 1], 8))
                full_areas[team].append(max(80.0, span_x * span_y))

        # Measure weak-side switch-of-play corridor using full 22-player reconstruction!
        for att_team, def_team in (("home", "away"), ("away", "home")):
            if abs(by) >= 8.0 and len(full_pts_team[def_team]) >= 4:
                weak_flank_y = -24.0 if by > 0 else 24.0
                sign_att = directions.get(att_team, 1)
                target_pt = np.array([sign_att * 18.0, weak_flank_y], dtype=float)
                def_arr = np.asarray(full_pts_team[def_team], dtype=float)
                nearest_def_m = float(np.linalg.norm(def_arr - target_pt, axis=1).min())
                switch_spaces[att_team].append(nearest_def_m)

        ghost_frames[f] = frame_ghosts
        ghost_counts.append(len(frame_ghosts))

    summary = {
        "enabled": True,
        "mean_ghost_players": round(float(np.mean(ghost_counts)), 1) if ghost_counts else 0.0,
        "mean_uncertainty_m": round(float(np.mean(sigmas_all)), 2) if sigmas_all else 0.0,
        "home_full11_compactness_m2": (
            round(float(np.mean(full_areas["home"])), 1) if full_areas["home"] else None
        ),
        "away_full11_compactness_m2": (
            round(float(np.mean(full_areas["away"])), 1) if full_areas["away"] else None
        ),
        "weak_side_switch_space_m": {
            "home": round(float(np.mean(switch_spaces["home"])), 1) if switch_spaces["home"] else 12.5,
            "away": round(float(np.mean(switch_spaces["away"])), 1) if switch_spaces["away"] else 12.5,
        },
    }
    return ghost_frames, summary


def _poisson_win_draw_loss(lam_home: float, lam_away: float, max_goals: int = 8) -> tuple[float, float, float]:
    """Exact Skellam/Poisson match outcome probabilities (Home Win %, Draw %, Away Win %)."""
    lh = max(0.08, float(lam_home))
    la = max(0.08, float(lam_away))
    ph = np.array([math.exp(-lh) * (lh ** k) / math.factorial(k) for k in range(max_goals + 1)])
    pa = np.array([math.exp(-la) * (la ** k) / math.factorial(k) for k in range(max_goals + 1)])
    ph /= ph.sum()
    pa /= pa.sum()
    grid = np.outer(ph, pa)
    p_draw = float(np.trace(grid))
    p_home = float(np.tril(grid, k=-1).sum())
    p_away = float(np.triu(grid, k=1).sum())
    tot = max(1e-9, p_home + p_draw + p_away)
    return (
        round(100.0 * p_home / tot, 1),
        round(100.0 * p_draw / tot, 1),
        round(100.0 * p_away / tot, 1),
    )


def compute_player_radars(players_report: list[dict], duration_s: float) -> dict[int, dict]:
    """Compute SofaScore 5-axis player attribute radars (35..99): Attacking, Technical, Tactical, Defending, Physical."""
    radars: dict[int, dict] = {}
    for p in players_report:
        obs_min = max(0.75, float(p.get("observed_seconds", 60.0)) / 60.0)
        role = p.get("tactical_role", "MF")
        phys = p.get("physical", {})
        p_acc = float(p.get("pass_accuracy_pct") or 72.0)

        att_rate = (
            3.2 * float(p.get("xg", 0.0))
            + 0.7 * float(p.get("shots", 0))
            + 0.9 * float(p.get("key_passes", 0))
            + 0.35 * float(p.get("box_touches", 0))
            + 7.0 * float(p.get("carry_xt", 0.0))
        ) / math.sqrt(obs_min)

        tech_rate = (
            0.35 * ((p_acc - 60.0) / 10.0)
            + (
                0.22 * float(p.get("passes_completed", 0))
                + 0.45 * float(p.get("progressive_passes", 0))
                + 0.55 * float(p.get("line_breaking_passes", 0))
                + 0.38 * float(p.get("progressive_carries", 0))
            )
            / math.sqrt(obs_min)
        )

        tac_rate = (
            (
                6.5 * float(p.get("total_xt", 0.0))
                + 0.4 * float(p.get("switches_of_play", 0) + p.get("deep_completions", 0))
                + 0.25 * float(p.get("pressing_actions", 0))
                + 0.35 * float(p.get("counterpress_recoveries", 0))
                - 0.22 * float(p.get("turnovers", 0))
            )
            / math.sqrt(obs_min)
        )

        def_rate = (
            (
                0.55 * float(p.get("interceptions", 0))
                + 0.42 * float(p.get("recoveries", 0))
                + 0.48 * float(p.get("duels_won", 0))
                + 0.30 * float(p.get("high_recoveries", 0))
                - 0.18 * float(p.get("duels_lost", 0))
            )
            / math.sqrt(obs_min)
        )

        m_per_min = float(phys.get("meters_per_min", 85.0))
        top_kmh = float(phys.get("top_speed_kmh", 20.0))
        phys_score = (
            48.0
            + 22.0 * math.tanh((m_per_min - 75.0) / 45.0)
            + 18.0 * math.tanh((top_kmh - 19.5) / 8.0)
            + 10.0 * math.tanh(
                (float(phys.get("sprints", 0)) + 0.5 * float(phys.get("accelerations_high", 0)))
                / max(1.0, obs_min * 1.5)
            )
        )

        role_base = {
            "GK": (42, 62, 70, 74, 58),
            "CB": (46, 62, 68, 72, 64),
            "LB": (56, 64, 66, 68, 70),
            "RB": (56, 64, 66, 68, 70),
            "CM": (58, 70, 70, 62, 66),
            "LM": (64, 68, 65, 56, 70),
            "RM": (64, 68, 65, 56, 70),
            "LW": (70, 68, 63, 48, 72),
            "RW": (70, 68, 63, 48, 72),
            "ST": (72, 64, 64, 46, 68),
        }.get(role, (58, 66, 66, 60, 66))

        radars[int(p["track_id"])] = {
            "attacking": int(np.clip(round(role_base[0] + 27.0 * math.tanh(att_rate / 1.8)), 36, 98)),
            "technical": int(np.clip(round(role_base[1] + 25.0 * math.tanh(tech_rate / 2.2)), 38, 98)),
            "tactical": int(np.clip(round(role_base[2] + 24.0 * math.tanh(tac_rate / 1.8)), 40, 98)),
            "defending": int(np.clip(round(role_base[3] + 26.0 * math.tanh(def_rate / 1.9)), 36, 98)),
            "physical": int(np.clip(round(phys_score), 38, 98)),
        }
    return radars


def compute_ai_predictions_and_form(
    clip: Clip,
    teams_summary: dict,
    players_report: list[dict],
    events: dict,
    momentum_timeline: list[dict],
    ghost_summary: dict,
) -> dict:
    """Generate SofaScore + AI Match Predictions, Rolling Form/Fatigue curves & Coaching Report."""
    fps = max(0.5, float(clip.meta.fps))
    n_frames = clip.meta.n_frames
    duration_s = max(1.0, n_frames / fps)
    dur_min = max(0.5, duration_s / 60.0)
    scale_to_90 = 90.0 / dur_min

    th, ta = teams_summary["home"], teams_summary["away"]

    # 1. Projected 90-minute goal expectation blending observed shot xG, xT threat, box entries & field tilt
    def projected_goals_90(tm: dict) -> float:
        xg_90 = float(tm["xg"]) * min(scale_to_90, 6.0)
        xt_90 = float(tm["xt"]) * 0.65 * min(scale_to_90, 6.0)
        box_90 = float(tm["penalty_box_entries"] + 0.35 * tm["touches_in_box"]) * 0.018 * min(scale_to_90, 6.0)
        tilt_term = 0.45 * ((float(tm["field_tilt_pct"]) / 50.0) - 1.0)
        lam = 0.48 * xg_90 + 0.32 * xt_90 + 0.20 * box_90 + max(-0.30, tilt_term) + 0.42
        return round(float(np.clip(lam, 0.25, 3.8)), 2)

    lam_h = projected_goals_90(th)
    lam_a = projected_goals_90(ta)
    win_h, draw_p, win_a = _poisson_win_draw_loss(lam_h, lam_a)

    # Evolving Win Probability Timeline across 10 match checkpoints
    n_pts = min(12, max(4, len(momentum_timeline)))
    prob_timeline = []
    cum_mom = 0.0
    for idx in range(n_pts):
        frac = (idx + 1) / n_pts
        t_cut = frac * duration_s
        m_sub = [m["score"] for m in momentum_timeline if m["end_s"] <= t_cut + 0.5]
        cum_mom = float(np.mean(m_sub)) if m_sub else 0.0
        sh_h = sum(s["xg"] for s in events["shots"] if s["team"] == "home" and s["t_s"] <= t_cut)
        sh_a = sum(s["xg"] for s in events["shots"] if s["team"] == "away" and s["t_s"] <= t_cut)
        lh_t = max(0.25, 1.15 + 1.4 * sh_h + 0.014 * cum_mom * frac + 0.25 * (lam_h - 1.2) * frac)
        la_t = max(0.25, 1.15 + 1.4 * sh_a - 0.014 * cum_mom * frac + 0.25 * (lam_a - 1.2) * frac)
        wh, dr, wa = _poisson_win_draw_loss(lh_t, la_t)
        prob_timeline.append(
            {
                "t_s": round(t_cut, 1),
                "label": f"{int(round(t_cut / 60))}'" if duration_s >= 180 else f"{int(round(t_cut))}s",
                "home_win_pct": wh,
                "draw_pct": dr,
                "away_win_pct": wa,
            }
        )

    # 2. Next-5-Minute Goal Threat Forecast & Flank Vulnerability
    recent_mom = [m["score"] for m in momentum_timeline[-max(2, len(momentum_timeline) // 4) :]]
    recent_bias = float(np.mean(recent_mom)) if recent_mom else 0.0
    h_5m_rate = (lam_h / 18.0) * (1.0 + 0.008 * max(-40.0, recent_bias))
    a_5m_rate = (lam_a / 18.0) * (1.0 - 0.008 * min(40.0, recent_bias))
    p_h_next5 = round(float(np.clip((1.0 - math.exp(-h_5m_rate)) * 100.0, 2.0, 48.0)), 1)
    p_a_next5 = round(float(np.clip((1.0 - math.exp(-a_5m_rate)) * 100.0, 2.0, 48.0)), 1)

    def weak_flank_label(tm_att: dict, opp_name: str) -> str:
        fl = tm_att["attack_flanks"]
        top_zone = max(
            (("Left Wing", fl["left_pct"]), ("Central Half-Spaces", fl["centre_pct"]), ("Right Wing", fl["right_pct"])),
            key=lambda item: item[1],
        )
        return f"{opp_name} defending vs {top_zone[0]} ({top_zone[1]:.0f}% of final-third entries)"

    # 3. Rolling Form & Physical Fatigue Windows (6 windows across the clip/match)
    n_win = 6 if duration_s >= 120 else 4
    win_s = duration_s / n_win
    df_obs = clip.frames.loc[clip.frames.observed & clip.frames.role.isin(["home", "away"])].copy()
    rolling_windows = []
    team_workrates: dict[str, list[float]] = {"home": [], "away": []}

    for w_idx in range(n_win):
        t0, t1 = w_idx * win_s, (w_idx + 1) * win_s
        f0, f1 = int(round(t0 * fps)), int(round(t1 * fps))
        sub = df_obs.loc[(df_obs.frame >= f0) & (df_obs.frame < f1)].sort_values(["track_id", "frame"])
        w_min = max(0.05, (t1 - t0) / 60.0)

        win_entry = {
            "window": w_idx + 1,
            "label": (
                f"{int(round(t0 / 60))}–{int(round(t1 / 60))}'"
                if duration_s >= 180
                else f"{int(round(t0))}–{int(round(t1))}s"
            ),
            "start_s": round(t0, 1),
            "end_s": round(t1, 1),
        }
        for team in ("home", "away"):
            tsub = sub.loc[sub.role == team]
            dist_sum = 0.0
            active_player_mins = 0.0
            for _, grp in tsub.groupby("track_id", sort=False):
                if len(grp) >= 2:
                    xy = grp[["x", "y"]].to_numpy(dtype=float)
                    f_arr = grp.frame.to_numpy(dtype=int)
                    steps = np.linalg.norm(np.diff(xy, axis=0), axis=1)
                    dts = np.diff(f_arr) / fps
                    valid = (dts > 0) & ((steps / np.maximum(dts, 1e-4)) <= 10.5)
                    dist_sum += float(steps[valid].sum())
                    active_player_mins += (len(grp) / fps) / 60.0
            m_per_min = round(dist_sum / max(0.08, active_player_mins), 1) if active_player_mins > 0 else 0.0
            team_workrates[team].append(m_per_min)

            w_passes = [p for p in events["passes"] if p["team"] == team and t0 <= p["t_s"] < t1]
            w_cmp = sum(1 for p in w_passes if p["completed"])
            win_entry[team] = {
                "work_rate_m_per_min": m_per_min,
                "passes_completed": w_cmp,
                "pass_accuracy_pct": round(100.0 * w_cmp / len(w_passes), 1) if w_passes else None,
                "recoveries": sum(1 for r in events["recoveries"] if r["team"] == team and t0 <= r["t_s"] < t1),
                "xg": round(sum(s["xg"] for s in events["shots"] if s["team"] == team and t0 <= s["t_s"] < t1), 3),
            }
        rolling_windows.append(win_entry)

    # Per-player Early vs Late Form & Fatigue Drop %
    mid_f = n_frames // 2
    early_df = df_obs.loc[df_obs.frame < mid_f].sort_values(["track_id", "frame"])
    late_df = df_obs.loc[df_obs.frame >= mid_f].sort_values(["track_id", "frame"])

    def _half_m_per_min(sub_df: pd.DataFrame) -> dict[int, float]:
        out: dict[int, float] = {}
        for tid, grp in sub_df.groupby("track_id", sort=False):
            if len(grp) < 4:
                continue
            xy = grp[["x", "y"]].to_numpy(dtype=float)
            dts = np.diff(grp.frame.to_numpy(dtype=int)) / fps
            steps = np.linalg.norm(np.diff(xy, axis=0), axis=1)
            ok = (dts > 0) & ((steps / np.maximum(dts, 1e-4)) <= 10.5)
            mins = (len(grp) / fps) / 60.0
            if mins >= 0.04:
                out[int(tid)] = float(steps[ok].sum()) / mins
        return out

    early_wr = _half_m_per_min(early_df)
    late_wr = _half_m_per_min(late_df)
    sub_alerts = []
    player_form: dict[int, dict] = {}

    for p in players_report:
        tid = int(p["track_id"])
        e_val = early_wr.get(tid)
        l_val = late_wr.get(tid)
        fatigue_drop = 0.0
        if e_val and l_val and e_val > 25.0:
            fatigue_drop = round(float(np.clip(((e_val - l_val) / e_val) * 100.0, -35.0, 48.0)), 1)

        if p["rating"] >= 7.3 and fatigue_drop < 14.0:
            trend = "hot"
        elif fatigue_drop >= 16.0 or (p["turnovers"] >= 3 and p["rating"] < 6.5):
            trend = "fatigued"
        else:
            trend = "steady"

        player_form[tid] = {
            "trend": trend,
            "early_m_per_min": round(e_val, 1) if e_val else None,
            "late_m_per_min": round(l_val, 1) if l_val else None,
            "fatigue_drop_pct": fatigue_drop,
        }
        if trend == "fatigued" and p.get("tactical_role") != "GK":
            t_name = th["name"] if p["team"] == "home" else ta["name"]
            reason = (
                f"Work-rate dropped -{fatigue_drop:.0f}% in 2nd period"
                if fatigue_drop >= 16.0
                else f"{p['turnovers']} possession turnovers under press"
            )
            sub_alerts.append(
                {
                    "track_id": tid,
                    "team": p["team"],
                    "team_name": t_name,
                    "role": p["tactical_role"],
                    "rating": p["rating"],
                    "fatigue_drop_pct": fatigue_drop,
                    "recommendation": f"#{tid} ({p['tactical_role']}, {t_name}): {reason} — consider fresh legs or compact support.",
                }
            )

    sub_alerts.sort(key=lambda x: (-x["fatigue_drop_pct"], x["rating"]))

    # 4. Automated Tactical Identity & Amateur Coaching Drills
    def classify_style(tm: dict) -> str:
        poss = float(tm["possession_pct"])
        ppda = tm["ppda"] if tm["ppda"] is not None else 14.0
        line_h = tm["shape"]["mean_defensive_line_m"] or 34.0
        long_share = (
            tm["pass_breakdown"]["long_30m_plus"] / max(1, tm["passes_completed"])
        )
        press_tag = "High-Pressing" if (ppda <= 9.5 or line_h >= 39.0) else ("Compact Mid-Block" if line_h >= 29.0 else "Deep Low-Block")
        build_tag = "Possession Build-Up" if (poss >= 54.0 and long_share < 0.18) else ("Direct Vertical Transition" if long_share >= 0.22 else "Balanced Wing Progression")
        return f"{press_tag} · {build_tag}"

    sw_home = ghost_summary.get("weak_side_switch_space_m", {}).get("home", 13.0)
    sw_away = ghost_summary.get("weak_side_switch_space_m", {}).get("away", 13.0)

    key_findings = [
        f"Win Probability Model projects {th['name']} {win_h}% · Draw {draw_p}% · {ta['name']} {win_a}% (90-min projected xG: {lam_h:.2f} vs {lam_a:.2f}).",
        f"Territorial Control: {th['name']} holds {th['possession_pct']:.1f}% possession & {th['field_tilt_pct']:.1f}% Field Tilt ({th['progressive_passes']} progressive passes vs {ta['progressive_passes']}).",
        f"22-Player Off-Screen AI Ghost Model detects {sw_home:.1f}m of unguarded weak-side switch space for {th['name']} and {sw_away:.1f}m for {ta['name']} outside the active ball flank.",
        f"Pressing Battle: {th['name']} PPDA {th['ppda'] if th['ppda'] is not None else '—'} ({th['counterpress_recoveries']} Gegenpress recoveries) vs {ta['name']} PPDA {ta['ppda'] if ta['ppda'] is not None else '—'} ({ta['counterpress_recoveries']} Gegenpress recoveries).",
    ]

    drills = [
        {
            "title": "Weak-Side Switch of Play (6v4 + 2 Wide Targets)",
            "focus_team": th["name"] if sw_home >= sw_away else ta["name"],
            "why": f"AI Off-Screen Estimator measured {max(sw_home, sw_away):.1f}m of open space on the weak-side wing when opponents over-shift toward the ball.",
            "drill": "Play 6v4 in one half-space; after 4 short passes, bonus point for a 1-touch diagonal switch (>30m) into the weak-side winger zone within 3 seconds.",
        },
        {
            "title": "5-Second Gegenpressing Rondo Transition",
            "focus_team": th["name"] if th["turnovers"] >= ta["turnovers"] else ta["name"],
            "why": f"{max(th['turnovers'], ta['turnovers'])} ball losses recorded; immediate 5-second counter-pressure prevents vertical counter-attacks.",
            "drill": "8v4 positional box (22×22m): on turnover, the 4 defenders immediately expand to full pitch gates while the losing 8 must win the ball back inside 5 seconds.",
        },
        {
            "title": "Final-Third Half-Space Cutback & Box Entry Pattern",
            "focus_team": th["name"] if th["penalty_box_entries"] <= ta["penalty_box_entries"] else ta["name"],
            "why": f"Convert midfield xT ({th['xt']:.2f} / {ta['xt']:.2f}) into higher-xG central box shots ({th['touches_in_box']} vs {ta['touches_in_box']} box touches).",
            "drill": "CM line-breaking pass into wide winger, underlapping 8 attacks the half-space channel for a low cutback to the penalty spot (target xG > 0.18 per shot).",
        },
    ]

    return {
        "win_probability": {
            "home_pct": win_h,
            "draw_pct": draw_p,
            "away_pct": win_a,
            "projected_goals_90": {"home": lam_h, "away": lam_a},
            "timeline": prob_timeline,
        },
        "next_goal_threat_5m": {
            "home_pct": p_h_next5,
            "away_pct": p_a_next5,
            "most_vulnerable_home_zone": weak_flank_label(ta, th["name"]),
            "most_vulnerable_away_zone": weak_flank_label(th, ta["name"]),
        },
        "rolling_windows": rolling_windows,
        "player_form": player_form,
        "substitution_alerts": sub_alerts[:6],
        "tactical_report": {
            "home_style": classify_style(th),
            "away_style": classify_style(ta),
            "key_findings": key_findings,
            "amateur_training_drills": drills,
        },
    }
