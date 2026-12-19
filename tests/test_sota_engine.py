"""Unit tests for OpenPitch SOTA 10-FPS 3D-PTZ & Zero-Drop Tracking Engine."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from pitch_replay.extract.long_match import ptz_homography
from pitch_replay.extract.sota_engine import (
    H_p2i_from_ptr,
    _consolidate_squad_zero_drop,
    project_3d,
    rot_ptr,
    step_H_from_ptr,
)
from pitch_replay.studio import _load_pixel_anchors, build_web_bundle
from pitch_replay.tracking import Clip, FRAME_COLUMNS, MatchMeta, Segment, TeamMeta, save_clip


def test_sota_and_long_match_ptz_homography_match_to_machine_precision():
    """Verify exact equivalence between sota_engine (Z-down) and long_match (Z-up) including roll."""
    w, h = 640, 360
    cam_z_up = (-1.64, 54.58, 11.77)
    cam_z_down = np.array([-1.64, 54.58, -11.77], dtype=np.float64)

    for yaw_deg in (-35.0, 0.0, 22.5, 46.0):
        for tilt_deg in (9.5, 16.0):
            for roll_deg in (-2.5, 0.0, 1.8):
                for focal in (820.0, 1620.0):
                    yaw = math.radians(yaw_deg)
                    tilt = math.radians(tilt_deg)
                    roll = math.radians(roll_deg)
                    _, H_lm = ptz_homography(w, h, yaw, tilt, focal, cam_pos=cam_z_up, roll_rad=roll)
                    H_sota = H_p2i_from_ptr(cam_z_down, yaw, tilt, roll, focal, w / 2.0, h / 2.0)
                    np.testing.assert_allclose(H_sota, H_lm, atol=1e-9, rtol=1e-9)


def test_step_homography_matches_direct_projection_of_ground_points():
    """Pure 3D tripod rotation + zoom step H maps frame t-1 projections onto frame t projections."""
    cam = np.array([-1.5, 55.0, -12.0], dtype=np.float64)
    cx, cy = 320.0, 180.0
    p0 = np.array([0.10, 0.20, 0.01, math.log(1200.0)])
    p1 = np.array([0.25, 0.24, -0.01, math.log(1450.0)])
    pts_3d = np.array([
        [0.0, 0.0, 0.0],
        [9.15, 0.0, 0.0],
        [36.0, 20.16, 0.0],
        [52.5, -3.66, -2.44],  # 3D crossbar point also obeys pure tripod H_step!
    ])
    uv0, _ = project_3d(pts_3d, cam, p0[0], p0[1], p0[2], math.exp(p0[3]), cx, cy)
    uv1, _ = project_3d(pts_3d, cam, p1[0], p1[1], p1[2], math.exp(p1[3]), cx, cy)
    H_step = step_H_from_ptr(p0, p1, cx, cy)
    pr = np.column_stack([uv0, np.ones(len(uv0))]) @ H_step.T
    uv1_from_step = pr[:, :2] / pr[:, 2:3]
    np.testing.assert_allclose(uv1_from_step, uv1, atol=1e-8)


def test_zero_drop_squad_consolidation_never_drops_players_and_assigns_gk():
    """Verify _consolidate_squad_zero_drop preserves every tracklet with zero frame collisions."""
    # 12 simultaneous home players + 2 goalkeepers (left & right) + 1 ref + 1 re-entering player
    n_f = 20
    tracks_by_t = [[] for _ in range(n_f)]
    tid_role = {}
    for k in range(12):
        tid = k + 1
        tid_role[tid] = "home"
        for t in range(10):
            tracks_by_t[t].append((tid, 0, 0, 10, 20, 5.0, 20.0, -20.0 + k * 2.0, -10.0 + k, True, 0.9))
    # Re-entering home player on frames 12..19 near k=0's last position
    tid_role[50] = "home"
    for t in range(12, n_f):
        tracks_by_t[t].append((50, 0, 0, 10, 20, 5.0, 20.0, -19.5, -9.8, True, 0.9))
    # Left GK (home if home_attacks=='right') and Right GK (away)
    tid_role[60] = "goalkeeper"
    tid_role[61] = "goalkeeper"
    tid_role[70] = "referee"
    for t in range(n_f):
        tracks_by_t[t].append((60, 0, 0, 10, 20, 5.0, 20.0, -49.0, 0.0, True, 0.9))
        tracks_by_t[t].append((61, 0, 0, 10, 20, 5.0, 20.0, 49.0, 0.0, True, 0.9))
        tracks_by_t[t].append((70, 0, 0, 10, 20, 5.0, 20.0, 0.0, 5.0, True, 0.9))

    mapping = _consolidate_squad_zero_drop(tracks_by_t, tid_role, fps=10.0, home_attacks="right")
    # Every input tracklet is mapped (zero drops!)
    assert set(mapping.keys()) == set(tid_role.keys())
    # GKs assigned to correct sides
    assert mapping[60][1] == "home"
    assert mapping[61][1] == "away"
    assert mapping[70] == (999, "referee")
    # Re-entering player 50 merges cleanly into an existing non-overlapping home slot (1..12)
    assert mapping[50][1] == "home"
    assert 1 <= mapping[50][0] <= 13
    # Zero duplicate (frame, squad_id) collisions for home & away players
    for t in range(n_f):
        sq_ids = [mapping[r[0]][0] for r in tracks_by_t[t] if mapping[r[0]][1] != "referee"]
        assert len(sq_ids) == len(set(sq_ids))


def test_pixel_anchors_bundle_roundtrip(tmp_path: Path):
    """Verify pixel_anchors.npz attaches [u_px, v_px] into build_web_bundle frames cleanly."""
    rows = [
        (0, 0.0, 1, "home", -10.0, 5.0, True, 0.9),
        (0, 0.0, 101, "away", 12.0, -4.0, True, 0.85),
        (0, 0.0, -1, "ball", 0.0, 0.0, True, 0.95),
    ]
    df = pd.DataFrame(rows, columns=list(FRAME_COLUMNS))
    meta = MatchMeta(
        fps=5.0,
        home=TeamMeta("Home", "#E63946"),
        away=TeamMeta("Away", "#2A6FDB"),
        source="test",
        n_frames=2,
        segments=[Segment(0, 1, True)],
    )
    clip = Clip(meta=meta, frames=df)
    save_clip(clip, tmp_path)
    clip._folder = tmp_path
    np.savez_compressed(
        tmp_path / "pixel_anchors.npz",
        frame=np.array([0, 0, 0], dtype=np.int32),
        track_id=np.array([1, 101, -1], dtype=np.int32),
        u_px=np.array([210.4, 420.2, 318.7], dtype=np.float32),
        v_px=np.array([190.5, 165.1, 182.3], dtype=np.float32),
    )
    anchors = _load_pixel_anchors(tmp_path)
    assert anchors[(0, 1)] == (210.4, 190.5)
    assert anchors[(0, -1)] == (318.7, 182.3)

    bundle = build_web_bundle(clip, "test_clip")
    by_tid = {r[0]: r for r in bundle["frames"][0]}
    assert len(by_tid[1]) == 8 and by_tid[1][6] == 210.4 and by_tid[1][7] == 190.5
    assert len(by_tid[-1]) == 8 and by_tid[-1][6] == 318.7 and by_tid[-1][7] == 182.3
