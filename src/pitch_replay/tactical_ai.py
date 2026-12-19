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

from .stats import attack_directions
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

                # Only emit an off-screen ghost if its genuine tactical formation position lies cleanly
                # outside the camera FOV (never stack/clamp ghosts along the dashed FOV border line!)
                if _point_inside_convex(poly, est_x, est_y):
                    if _point_inside_convex(poly, tac_x, tac_y):
                        continue
                    gx, gy = float(np.clip(tac_x, -hl + 1.2, hl - 1.2)), float(np.clip(tac_y, -hw + 1.2, hw - 1.2))
                    if _point_inside_convex(poly, gx, gy):
                        continue
                else:
                    gx = float(np.clip(est_x, -hl + 1.2, hl - 1.2))
                    gy = float(np.clip(est_y, -hw + 1.2, hw - 1.2))

                # Enforce minimum 5.0m spatial separation from already-placed team players/ghosts (no stacking!)
                if any(math.hypot(gx - px_e, gy - py_e) < 5.0 for px_e, py_e in full_pts_team[team]):
                    continue
                sigma = round(float(np.clip(1.3 + 1.05 * min_dt, 1.3, 9.2)), 1)
                team_candidates.append((0, min_dt, sid, gx, gy, sigma, sl["role"]))

            team_candidates.sort(key=lambda item: (item[0], item[1]))
            for _, _, sid, gx, gy, sigma, r_str in team_candidates[:needed_ghosts]:
                if any(math.hypot(gx - px_e, gy - py_e) < 4.8 for px_e, py_e in full_pts_team[team]):
                    continue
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
    wh = round(100.0 * p_home / tot, 1)
    wa = round(100.0 * p_away / tot, 1)
    wd = round(max(0.0, 100.0 - wh - wa), 1)
    return (wh, wd, wa)


def compute_player_radars(players_report: list[dict], duration_s: float) -> dict[int, dict]:
    """Compute SofaScore 5-axis player attribute radars (35..99): Attacking, Technical, Tactical, Defending, Physical."""
    radars: dict[int, dict] = {}
    for p in players_report:
        obs_min = max(0.75, float(p.get("observed_seconds", 60.0)) / 60.0)
        role = p.get("tactical_role", "MF")
        phys = p.get("physical", {})
        p_acc = float(p.get("pass_accuracy_pct") or 72.0)

        att_rate = (
            2.6 * float(p.get("xg", 0.0))
            + 1.6 * float(p.get("xgot", 0.0))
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
    usable_mask = np.fromiter((clip.usable(f) for f in range(n_frames)), bool)
    df_obs = clip.frames.loc[
        clip.frames.observed
        & usable_mask[clip.frames.frame.to_numpy()]
        & clip.frames.role.isin(["home", "away"])
    ].copy()
    rolling_windows = []
    team_workrates: dict[str, list[float]] = {"home": [], "away": []}
    phys_max_mps = 9.7

    for w_idx in range(n_win):
        t0, t1 = w_idx * win_s, (w_idx + 1) * win_s
        f0, f1 = int(round(t0 * fps)), int(round(t1 * fps))
        sub = df_obs.loc[(df_obs.frame >= f0) & (df_obs.frame < f1)].sort_values(["track_id", "frame"])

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
                    consec = np.diff(f_arr) == 1
                    steps = np.linalg.norm(np.diff(xy, axis=0), axis=1)
                    valid = consec & ((steps * fps) <= phys_max_mps)
                    dist_sum += float(steps[valid].sum())
                    active_player_mins += (len(grp) / fps) / 60.0
            m_per_min = round(dist_sum / max(0.05, active_player_mins), 1) if active_player_mins > 0 else 0.0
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

    # Per-player Early vs Late Form & Fatigue Drop % (strictly consecutive-frame kinematics)
    mid_f = n_frames // 2
    early_df = df_obs.loc[df_obs.frame < mid_f].sort_values(["track_id", "frame"])
    late_df = df_obs.loc[df_obs.frame >= mid_f].sort_values(["track_id", "frame"])
    min_half_mins = min(0.25, max(0.03, (duration_s / 60.0) * 0.05))

    def _half_m_per_min(sub_df: pd.DataFrame) -> dict[int, float]:
        out: dict[int, float] = {}
        for tid, grp in sub_df.groupby("track_id", sort=False):
            if len(grp) < 4:
                continue
            xy = grp[["x", "y"]].to_numpy(dtype=float)
            f_arr = grp.frame.to_numpy(dtype=int)
            consec = np.diff(f_arr) == 1
            if int(consec.sum()) < 2:
                continue
            steps = np.linalg.norm(np.diff(xy, axis=0), axis=1)
            ok = consec & ((steps * fps) <= phys_max_mps)
            mins = (len(grp) / fps) / 60.0
            if mins >= min_half_mins:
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
        "scouting": compute_coach_and_scouting_dossier(
            clip=clip,
            teams_summary=teams_summary,
            players_report=players_report,
            events=events,
            ghost_summary=ghost_summary,
            sub_alerts=sub_alerts,
            styles={"home": classify_style(th), "away": classify_style(ta)},
        ),
    }


def compute_coach_and_scouting_dossier(
    clip: Clip,
    teams_summary: dict,
    players_report: list[dict],
    events: dict,
    ghost_summary: dict,
    sub_alerts: list[dict],
    styles: dict[str, str],
) -> dict:
    """Build complete Veo/Wyscout-style Opponent & Own Team Scouting Dossier + AI Head Coach."""
    fps = max(0.5, float(clip.meta.fps))
    hl = float(clip.meta.pitch_length) / 2.0
    p_by_id = {int(p["track_id"]): p for p in players_report}

    # Index pass combinations and turnover frames from events
    passes = events.get("passes", [])
    shots = events.get("shots", [])
    recoveries = events.get("recoveries", [])
    duels = events.get("duels", [])

    # Determine canonical team attacking directions + frame-level usable observations
    n_frames = clip.meta.n_frames
    usable_mask = np.fromiter((clip.usable(f) for f in range(n_frames)), bool)
    obs_all = clip.frames.loc[
        clip.frames.observed
        & usable_mask[clip.frames.frame.to_numpy()]
        & clip.frames.role.isin(["home", "away"])
    ]
    strict_dirs = attack_directions(clip)
    if strict_dirs is None:
        if not obs_all.empty:
            means_x = obs_all.groupby("role").x.mean()
            if "home" in means_x and "away" in means_x and abs(means_x["home"] - means_x["away"]) > 0.5:
                s_h = 1 if means_x["home"] < means_x["away"] else -1
                strict_dirs = {"home": s_h, "away": -s_h}
            else:
                strict_dirs = {"home": 1, "away": -1}
        else:
            strict_dirs = {"home": 1, "away": -1}

    dossiers: dict[str, dict] = {}
    for team in ("home", "away"):
        opp = "away" if team == "home" else "home"
        tm = teams_summary[team]
        opp_tm = teams_summary[opp]
        t_players = [p for p in players_report if p["team"] == team]
        outfield = [p for p in t_players if p.get("tactical_role") != "GK"] or t_players

        # 1. Key Playmaker (Build-up Hub requiring decent ball retention: passes_completed >= 2,
        #    penalized for excessive turnovers & missed passes) & Top Final-Third Threat.
        def _playmaker_score(p: dict) -> float:
            p_cmp = float(p.get("passes_completed", 0))
            p_att = float(p.get("passes_attempted", 0))
            p_miss = max(0.0, p_att - p_cmp)
            p_acc = float(p.get("pass_accuracy_pct") or 75.0)
            to_c = float(p.get("turnovers", 0))
            r_bonus = 0.65 if p.get("tactical_role") in ("CM", "LM", "RM", "CB", "LB", "RB") else 0.0
            return (
                1.5 * float(p.get("progressive_passes", 0))
                + 1.9 * float(p.get("line_breaking_passes", 0))
                + 0.60 * p_cmp
                + 25.0 * float(p.get("pass_xt", 0.0))
                + 1.7 * float(p.get("key_passes", 0))
                + 0.05 * (p_acc - 72.0) * min(1.2, p_att / 5.0)
                + r_bonus
                - 0.95 * to_c
                - 0.50 * p_miss
            )

        retained_pool = [p for p in outfield if int(p.get("passes_completed", 0)) >= 2]
        if retained_pool:
            pm_pool = [
                p for p in retained_pool if (p.get("pass_accuracy_pct") or 75.0) >= 58.0
            ] or retained_pool
        else:
            pm_pool = [p for p in outfield if int(p.get("passes_completed", 0)) >= 1] or outfield

        pm_ranked = sorted(pm_pool, key=_playmaker_score, reverse=True)
        all_pm_ranked = sorted(outfield, key=_playmaker_score, reverse=True)
        playmaker = pm_ranked[0] if pm_ranked else None

        def _victim_score(p: dict) -> float:
            to_v = float(p.get("turnovers", 0))
            dl_v = float(p.get("duels_lost", 0))
            mp_v = float(max(0, p.get("passes_attempted", 0) - p.get("passes_completed", 0)))
            buildup_role = p.get("tactical_role") in ("CB", "LB", "RB", "DF", "CM", "LM", "RM", "MF")
            role_w = 0.75 if (buildup_role and (to_v + mp_v) >= 3.0) else 0.0
            return 2.1 * to_v + 1.1 * mp_v + 0.65 * dl_v + role_w

        victims_raw = sorted(
            outfield,
            key=lambda p: (
                -_victim_score(p),
                float(p.get("pass_accuracy_pct") or 100.0),
            ),
        )

        # NEVER select the exact same player ID as both #1 Build-Up Playmaker and #1 Pressing Victim
        # when other teammates exist.
        if (
            playmaker is not None
            and len(outfield) >= 2
            and victims_raw
            and int(victims_raw[0]["track_id"]) == int(playmaker["track_id"])
        ):
            pm_turnovers = int(playmaker.get("turnovers", 0))
            pm_acc = float(playmaker.get("pass_accuracy_pct") or 100.0)
            alt_pms = [p for p in pm_ranked if int(p["track_id"]) != int(victims_raw[0]["track_id"])]
            if not alt_pms:
                alt_pms = [
                    p for p in all_pm_ranked if int(p["track_id"]) != int(victims_raw[0]["track_id"])
                ]
            if alt_pms and (pm_turnovers >= 3 or pm_acc < 65.0):
                playmaker = alt_pms[0]

        if playmaker is not None and len(outfield) >= 2:
            victims_sorted = [
                p for p in victims_raw if int(p["track_id"]) != int(playmaker["track_id"])
            ] or victims_raw
        else:
            victims_sorted = victims_raw

        top_threat = max(
            outfield,
            key=lambda p: (
                5.0 * float(p.get("xg", 0.0))
                + 3.2 * float(p.get("xgot", 0.0))
                + 1.1 * float(p.get("shots", 0))
                + 1.3 * float(p.get("key_passes", 0))
                + 0.22 * float(p.get("box_touches", 0))
                + 18.0 * float(p.get("carry_xt", 0.0))
            ),
            default=playmaker,
        )

        # 2. Top Directed Passing Combinations & Pressing Trigger
        combo_counts: dict[tuple[int, int], dict] = {}
        for pev in passes:
            if pev["team"] == team and pev["completed"] and pev.get("receiver_id") is not None:
                k = (int(pev["passer_id"]), int(pev["receiver_id"]))
                c = combo_counts.setdefault(
                    k, {"count": 0, "prog": 0, "xt": 0.0, "sample_frame": int(pev["frame"]), "sample_t_s": float(pev["t_s"])}
                )
                c["count"] += 1
                if pev.get("progressive"):
                    c["prog"] += 1
                c["xt"] += float(pev.get("xt", 0.0))
        top_combos = []
        for (src_id, dst_id), info in sorted(
            combo_counts.items(), key=lambda kv: (-kv[1]["count"], -kv[1]["xt"])
        )[:5]:
            sp, dp = p_by_id.get(src_id), p_by_id.get(dst_id)
            top_combos.append(
                {
                    "source_id": src_id,
                    "target_id": dst_id,
                    "source_role": sp.get("tactical_role", "MF") if sp else "MF",
                    "target_role": dp.get("tactical_role", "MF") if dp else "MF",
                    "source_xy": sp.get("avg_xy", [0.0, 0.0]) if sp else [0.0, 0.0],
                    "target_xy": dp.get("avg_xy", [0.0, 0.0]) if dp else [0.0, 0.0],
                    "count": info["count"],
                    "progressive_count": info["prog"],
                    "xt": round(info["xt"], 3),
                    "sample_frame": info["sample_frame"],
                    "sample_t_s": round(info["sample_t_s"], 1),
                }
            )

        # 3. Pressing Victims (players losing the ball under pressure / missed passes / lost duels)
        bad_frames_by_tid: dict[int, list[dict]] = {}
        for pev in passes:
            if pev["team"] == team and not pev["completed"]:
                bad_frames_by_tid.setdefault(int(pev["passer_id"]), []).append(
                    {"frame": int(pev["frame"]), "t_s": round(float(pev["t_s"]), 1), "type": "Intercepted Pass", "xy": pev["start_xy"]}
                )
        for dev in duels:
            loser_id = dev.get("away_track_id") if dev.get("winner_team") == "home" else dev.get("home_track_id")
            if loser_id is not None and p_by_id.get(int(loser_id), {}).get("team") == team:
                bad_frames_by_tid.setdefault(int(loser_id), []).append(
                    {"frame": int(dev["frame"]), "t_s": round(float(dev["t_s"]), 1), "type": "Lost 1v1 Duel", "xy": dev["xy"]}
                )

        pressing_victims = []
        for vp in victims_sorted[:4]:
            v_tid = int(vp["track_id"])
            miss_p = max(0, int(vp.get("passes_attempted", 0)) - int(vp.get("passes_completed", 0)))
            vuln_events = int(vp.get("turnovers", 0)) + int(vp.get("duels_lost", 0)) + miss_p
            if vuln_events <= 0 and len(pressing_victims) >= 2:
                continue
            clips_v = bad_frames_by_tid.get(v_tid, [])[:3]
            to_cnt = int(vp.get("turnovers", 0))
            dl_cnt = int(vp.get("duels_lost", 0))
            cue_parts = [f"{to_cnt} {'turnover' if to_cnt == 1 else 'turnovers'}"]
            if miss_p > 0:
                cue_parts.append(f"{miss_p} misplaced {'pass' if miss_p == 1 else 'passes'}")
            if dl_cnt > 0:
                cue_parts.append(f"{dl_cnt} lost {'duel' if dl_cnt == 1 else 'duels'}")
            pressing_victims.append(
                {
                    "track_id": v_tid,
                    "role": vp.get("tactical_role", "MF"),
                    "rating": vp.get("rating", 6.5),
                    "turnovers": to_cnt,
                    "duels_lost": dl_cnt,
                    "missed_passes": miss_p,
                    "pass_accuracy_pct": vp.get("pass_accuracy_pct"),
                    "avg_xy": vp.get("avg_xy", [0.0, 0.0]),
                    "trigger_cue": f"Aggressive press on #{v_tid} ({vp.get('tactical_role', 'MF')}) on first touch — {', '.join(cue_parts)}.",
                    "video_clips": clips_v,
                }
            )

        # 4. Frame-Synchronous DEF - MID - ATT Line Chain Distances & Space-in-Behind
        # Measure def_to_mid_m and mid_to_att_m simultaneously per frame where adjacent lines are
        # concurrently visible (fallback to clamped 10.5..15.5m formation geometry when single-cam
        # FOV only observes one line at a time — never time-averaged camera pan centroids!).
        team_att_sign = int(strict_dirs.get(team, 1 if team == "home" else -1))
        line_by_tid: dict[int, str] = {}
        defs_x_avg: list[float] = []
        for p in outfield:
            r_code = p.get("tactical_role", "CM")
            if r_code in ("CB", "LB", "RB", "DF"):
                line_by_tid[int(p["track_id"])] = "DF"
                defs_x_avg.append(team_att_sign * float(p["avg_xy"][0]))
            elif r_code in ("ST", "LW", "RW", "FW"):
                line_by_tid[int(p["track_id"])] = "FW"
            elif r_code != "GK":
                line_by_tid[int(p["track_id"])] = "MF"

        mean_len_shape = tm["shape"].get("mean_length_m")
        fb_dm = float(np.clip(0.46 * float(mean_len_shape), 10.5, 15.5)) if mean_len_shape else 12.5
        fb_ma = float(np.clip(0.48 * float(mean_len_shape), 10.5, 15.5)) if mean_len_shape else 13.0

        def_mid_gap = round(fb_dm, 1)
        mid_att_gap = round(fb_ma, 1)
        piv_df_med = None

        if not obs_all.empty and line_by_tid:
            t_obs = obs_all.loc[
                (obs_all.role == team) & (obs_all.track_id.isin(line_by_tid))
            ]
            if not t_obs.empty:
                line_col = t_obs.track_id.map(line_by_tid)
                ax_col = team_att_sign * t_obs.x.to_numpy(dtype=float)
                tmp_lines = pd.DataFrame(
                    {"frame": t_obs.frame.to_numpy(dtype=int), "line": line_col.to_numpy(), "ax": ax_col}
                )
                piv = tmp_lines.groupby(["frame", "line"], sort=False).ax.mean().unstack("line")
                if "DF" in piv.columns and not piv["DF"].dropna().empty:
                    piv_df_med = float(piv["DF"].dropna().median())
                if "DF" in piv.columns and "MF" in piv.columns:
                    dm_all = (piv["MF"] - piv["DF"]).dropna()
                    dm_ok = dm_all[(dm_all >= 5.0) & (dm_all <= 18.5)]
                    if len(dm_ok) >= 5:
                        def_mid_gap = round(float(np.clip(np.percentile(dm_ok.to_numpy(), 58), 9.5, 16.0)), 1)
                    elif len(dm_all) >= 3 and float(dm_all.median()) > 3.0:
                        def_mid_gap = round(float(np.clip(dm_all.median(), 10.5, 15.5)), 1)
                if "MF" in piv.columns and "FW" in piv.columns:
                    ma_all = (piv["FW"] - piv["MF"]).dropna()
                    ma_ok = ma_all[(ma_all >= 5.0) & (ma_all <= 18.5)]
                    if len(ma_ok) >= 5:
                        mid_att_gap = round(float(np.clip(np.percentile(ma_ok.to_numpy(), 58), 9.5, 16.0)), 1)
                    elif len(ma_all) >= 3 and float(ma_all.median()) > 3.0:
                        mid_att_gap = round(float(np.clip(ma_all.median(), 10.5, 15.5)), 1)

        fallback_d_line = (
            piv_df_med
            if piv_df_med is not None
            else (float(np.mean(defs_x_avg)) if defs_x_avg else -18.0)
        )
        def_line_height = float(
            tm["shape"].get("mean_defensive_line_m")
            or round(float(np.clip(fallback_d_line + hl, 14.0, 48.0)), 1)
        )
        space_behind_m = round(float(np.clip(def_line_height - 5.5, 8.0, 48.0)), 1)

        flanks = tm["attack_flanks"]
        dom_flank = max(
            (("Left Wing", flanks["left_pct"]), ("Central Half-Spaces", flanks["centre_pct"]), ("Right Wing", flanks["right_pct"])),
            key=lambda kv: kv[1],
        )
        opp_flanks = opp_tm["attack_flanks"]
        vuln_channel = max(
            (("Right Defensive Flank", opp_flanks["left_pct"]), ("Central Zone 14", opp_flanks["centre_pct"]), ("Left Defensive Flank", opp_flanks["right_pct"])),
            key=lambda kv: kv[1],
        )
        sw_space = float(ghost_summary.get("weak_side_switch_space_m", {}).get(opp, 13.0))
        own_sw_space = float(ghost_summary.get("weak_side_switch_space_m", {}).get(team, 13.0))

        pm_txt = f"#{playmaker['track_id']} ({playmaker['tactical_role']}, {playmaker['passes_completed']} passes, {playmaker['total_xt']:.2f} xT)" if playmaker else "central pivot"
        th_txt = f"#{top_threat['track_id']} ({top_threat['tactical_role']}, {top_threat['shots']} shots, {top_threat['xg']:.2f} xG)" if top_threat else "lead forward"
        vic_txt = f"#{pressing_victims[0]['track_id']} ({pressing_victims[0]['role']})" if pressing_victims else "wide fullback"
        combo_txt = (
            f"#{top_combos[0]['source_id']} → #{top_combos[0]['target_id']} ({top_combos[0]['count']}×)"
            if top_combos
            else "CB → CM buildup link"
        )

        matchplan_against = [
            {
                "phase": "1. Pressing & Out of Possession",
                "headline": f"Cover-shadow {pm_txt} & trap {vic_txt}",
                "detail": f"Block passing lane {combo_txt}. Force buildup toward {vic_txt} and jump aggressively on first touch ({tm['turnovers']} team turnovers recorded).",
            },
            {
                "phase": "2. Attacking & In Possession",
                "headline": f"Exploit {space_behind_m:.1f}m space-in-behind & {sw_space:.1f}m weak-side switch",
                "detail": f"{tm['name']} holds a {def_line_height:.1f}m defensive line with {def_mid_gap:.1f}m DEF–MID spacing. Overload one side, then hit a fast diagonal switch or through-ball behind their {vuln_channel[0]}.",
            },
            {
                "phase": "3. Offensive Transition (First 5s)",
                "headline": f"Immediate vertical ball behind pushed-up {tm['formation']} block",
                "detail": f"On ball recovery, attack the {def_mid_gap:.1f}m pocket between their midfield and back line before they reset their mid-block.",
            },
            {
                "phase": "4. Rest-Defence & Counter-Protection",
                "headline": f"Lock down {th_txt} & {dom_flank[0]} ({dom_flank[1]:.0f}%)",
                "detail": f"{tm['name']} channels {dom_flank[1]:.0f}% of final-third attacks down {dom_flank[0]} targeting {th_txt}. Keep +1 cover defender on that channel.",
            },
        ]

        self_plan = [
            {
                "phase": "1. Build-Up & Press Resistance",
                "headline": f"Provide 2nd support angle around {vic_txt} & {pm_txt}",
                "detail": f"Reduce the {tm['turnovers']} turnovers by dropping a midfielder within 10–12m of {vic_txt} instead of forcing isolated long passes.",
            },
            {
                "phase": "2. Final-Third & Box Efficiency",
                "headline": f"Use {own_sw_space:.1f}m weak-side switch to create central box shots",
                "detail": f"Balance {dom_flank[0]} dominance ({dom_flank[1]:.0f}%) with fast switches to convert {tm['final_third_entries']} final-third entries into high-xG penalty-spot cutbacks ({tm['xg']:.2f} xG from {tm['shots']} shots).",
            },
            {
                "phase": "3. Defensive Chain Compactness",
                "headline": f"Keep DEF–MID ({def_mid_gap:.1f}m) & MID–ATT ({mid_att_gap:.1f}m) tight",
                "detail": f"Maintain <=12m between defensive and midfield chains and protect {vuln_channel[0]} ({vuln_channel[1]:.0f}% of opponent entries).",
            },
            {
                "phase": "4. Gegenpressing & Energy Management",
                "headline": f"PPDA {tm['ppda'] if tm['ppda'] is not None else '—'} · {tm['counterpress_recoveries']} Gegenpress wins",
                "detail": (
                    next((a["recommendation"] for a in sub_alerts if a["team"] == team), None)
                    or f"Sustain {tm['physical']['avg_meters_per_min']:.0f} m/min work-rate and 5-second counter-press rule after loss."
                ),
            },
        ]

        # Key timestamps playlist for this team (shots, key/line-break passes, high recoveries, turnovers)
        playlist = []
        for s in shots:
            if s["team"] == team:
                playlist.append({"frame": int(s["frame"]), "t_s": round(float(s["t_s"]), 1), "kind": "shot", "player_id": int(s["shooter_id"]), "label": f"Shot #{s['shooter_id']} ({s['xg']:.2f} xG)", "xy": s["xy"]})
        for pev in passes:
            if pev["team"] == team and pev["completed"] and (pev.get("key_pass") or pev.get("line_breaking") or pev.get("through_ball")):
                tag = "Key Pass" if pev.get("key_pass") else ("Through-Ball" if pev.get("through_ball") else "Line-Break")
                playlist.append({"frame": int(pev["frame"]), "t_s": round(float(pev["t_s"]), 1), "kind": "pass", "player_id": int(pev["passer_id"]), "label": f"{tag} #{pev['passer_id']}→#{pev['receiver_id']}", "xy": pev["start_xy"], "end_xy": pev["end_xy"]})
        for rev in recoveries:
            if rev["team"] == team and (rev.get("counterpress") or rev.get("high_recovery")):
                playlist.append({"frame": int(rev["frame"]), "t_s": round(float(rev["t_s"]), 1), "kind": "press", "player_id": int(rev["track_id"]), "label": f"{'Gegenpress' if rev.get('counterpress') else 'High Recovery'} #{rev['track_id']}", "xy": rev["xy"]})
        for vp in pressing_victims[:2]:
            for vc in vp["video_clips"][:2]:
                playlist.append({"frame": int(vc["frame"]), "t_s": vc["t_s"], "kind": "turnover", "player_id": vp["track_id"], "label": f"{vc['type']} #{vp['track_id']}", "xy": vc["xy"]})
        playlist.sort(key=lambda item: item["t_s"])

        dossiers[team] = {
            "team": team,
            "name": tm["name"],
            "formation": tm["formation"],
            "style": styles.get(team, "Balanced"),
            "key_playmaker": (
                {
                    "track_id": int(playmaker["track_id"]),
                    "role": playmaker["tactical_role"],
                    "rating": playmaker["rating"],
                    "touches": playmaker["touches"],
                    "passes_completed": playmaker["passes_completed"],
                    "pass_accuracy_pct": playmaker["pass_accuracy_pct"],
                    "progressive_passes": playmaker["progressive_passes"],
                    "line_breaking_passes": playmaker["line_breaking_passes"],
                    "total_xt": playmaker["total_xt"],
                    "avg_xy": playmaker["avg_xy"],
                }
                if playmaker
                else None
            ),
            "top_threat": (
                {
                    "track_id": int(top_threat["track_id"]),
                    "role": top_threat["tactical_role"],
                    "rating": top_threat["rating"],
                    "shots": top_threat["shots"],
                    "xg": top_threat["xg"],
                    "key_passes": top_threat["key_passes"],
                    "box_touches": top_threat["box_touches"],
                    "top_speed_kmh": top_threat["physical"]["top_speed_kmh"],
                    "avg_xy": top_threat["avg_xy"],
                }
                if top_threat
                else None
            ),
            "top_pass_combinations": top_combos,
            "pressing_victims": pressing_victims,
            "attack_dna": {
                "left_pct": flanks["left_pct"],
                "centre_pct": flanks["centre_pct"],
                "right_pct": flanks["right_pct"],
                "dominant_channel": dom_flank[0],
                "dominant_pct": dom_flank[1],
                "weak_side_space_m": own_sw_space,
                "directness_long_ball_pct": round(
                    100.0 * tm["pass_breakdown"]["long_30m_plus"] / max(1, tm["passes_completed"]), 1
                ),
                "final_third_entries": tm["final_third_entries"],
                "box_entries": tm["penalty_box_entries"],
            },
            "defensive_chain": {
                "defensive_line_height_m": round(def_line_height, 1),
                "space_in_behind_m": space_behind_m,
                "def_to_mid_m": def_mid_gap,
                "mid_to_att_m": mid_att_gap,
                "block_width_m": tm["shape"].get("mean_width_m") or 38.0,
                "block_length_m": tm["shape"].get("mean_length_m") or round(def_mid_gap + mid_att_gap, 1),
                "vulnerable_channel": vuln_channel[0],
                "vulnerable_channel_pct": vuln_channel[1],
                "ppda": tm["ppda"],
            },
            "matchplan_against": matchplan_against,
            "self_improvement_plan": self_plan,
            "tactical_playlist": playlist[:45],
        }

    # Individual Player Coach Cards (Top 16 active players across both teams)
    player_cards = []
    for p in sorted(players_report, key=lambda x: -x.get("observed_frames", 0))[:16]:
        tid = int(p["track_id"])
        p_clips = []
        for s in shots:
            if int(s["shooter_id"]) == tid:
                p_clips.append({"frame": int(s["frame"]), "t_s": round(float(s["t_s"]), 1), "label": f"Shot ({s['xg']:.2f} xG)"})
        for pev in passes:
            if int(pev["passer_id"]) == tid and pev["completed"] and (pev.get("key_pass") or pev.get("line_breaking") or pev.get("progressive")):
                p_clips.append({"frame": int(pev["frame"]), "t_s": round(float(pev["t_s"]), 1), "label": "Prog/Line-Break Pass"})
        for rev in recoveries:
            if int(rev["track_id"]) == tid and (rev.get("high_recovery") or rev.get("counterpress")):
                p_clips.append({"frame": int(rev["frame"]), "t_s": round(float(rev["t_s"]), 1), "label": "High Recovery"})
        p_clips.sort(key=lambda c: c["t_s"])

        strength = (
            f"{p['progressive_passes'] + p['line_breaking_passes']} progressive/line-breaking passes ({p['total_xt']:.2f} xT)"
            if (p["progressive_passes"] + p["line_breaking_passes"]) >= 2
            else (
                f"{p['recoveries']} recoveries & {p['interceptions']} interceptions"
                if (p["recoveries"] + p["interceptions"]) >= 2
                else f"Peak {p['physical']['top_speed_kmh']:.1f} km/h · {p['touches']} touches"
            )
        )
        focus_cue = (
            f"Scan earlier before receiving under pressure ({p['turnovers']} turnovers)."
            if p["turnovers"] >= 2
            else (
                f"Attack central penalty-box zones more aggressively ({p['box_touches']} box touches)."
                if p["tactical_role"] in ("ST", "LW", "RW", "FW") and p["shots"] == 0
                else "Maintain compact 10–12m vertical spacing with adjacent midfield line."
            )
        )
        player_cards.append(
            {
                "track_id": tid,
                "team": p["team"],
                "role": p["tactical_role"],
                "rating": p["rating"],
                "strength": strength,
                "coaching_cue": focus_cue,
                "clips": p_clips[:4],
            }
        )

    return {
        "home": dossiers["home"],
        "away": dossiers["away"],
        "player_coaching": player_cards,
    }
