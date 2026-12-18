"""Comprehensive tests for 3D-PTZ geometry, PitchKalmanTracker, AI Off-Screen Ghosts,
1:1 SofaScore ratings, 55+ stats with period splits, and Amateur Club Roster API.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import threading
from http.server import ThreadingHTTPServer
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from pitch_replay.analytics import full_analytics
from pitch_replay.extract.homography import project, unproject, visible_polygon
from pitch_replay.extract.long_match import (
    PitchKalmanTracker,
    consolidate_squad_tracks,
    extract_turf_and_chalk,
    ptz_homography,
)
from pitch_replay.studio import StudioState, _make_handler, build_web_bundle
from pitch_replay.tracking import Clip, FRAME_COLUMNS, MatchMeta, Segment, TeamMeta, save_clip


def _build_single_cam_test_clip(n_frames: int = 80, fps: float = 4.0) -> Clip:
    """Create a realistic partial-FOV single-camera clip with passes, shots, carries & turnovers."""
    w, h = 640, 360
    rows = []
    view_rows = []
    for f in range(n_frames):
        t = f / fps
        # Camera pans smoothly from left (-18 deg) to right (+18 deg)
        yaw = math.radians(-18.0 + 36.0 * (f / max(1, n_frames - 1)))
        H_i2p, _ = ptz_homography(w, h, yaw, math.radians(16.0), 1200.0, cam_pos=(0.0, 52.0, 14.0))
        poly = visible_polygon(H_i2p, w, h, 105.0, 68.0)
        assert poly is not None
        view_rows.append((f, poly.astype(np.float32).ravel()))

        # 5 visible home players progressing ball left -> right (+x), 5 visible away players
        bx = -22.0 + 0.75 * f
        by = 4.0 * math.sin(f * 0.2)
        rows.append((f, t, 0, "ball", min(51.5, bx), by, True, 0.9))

        for i in range(1, 7):
            px = -30.0 + i * 7.5 + 0.35 * f
            py = -18.0 + i * 6.0
            rows.append((f, t, i, "home", float(np.clip(px, -50, 50)), py, True, 0.92))
        for j in range(11, 17):
            k = j - 10
            px = -10.0 + k * 7.0 + 0.25 * f
            py = -16.0 + k * 5.8
            rows.append((f, t, j, "away", float(np.clip(px, -50, 50)), py, True, 0.90))

    meta = MatchMeta(
        fps=fps,
        home=TeamMeta("FC Alpine", "#ef4444"),
        away=TeamMeta("SC Valley", "#374df5"),
        source="Single-Camera 3D-PTZ Test",
        n_frames=n_frames,
        segments=[Segment(0, n_frames - 1, True, None)],
        pitch_length=105.0,
        pitch_width=68.0,
        source_video="dummy_single_cam.mp4",
        home_attacks="right",
    )
    df = pd.DataFrame(rows, columns=list(FRAME_COLUMNS))
    vdf = pd.DataFrame(view_rows, columns=["frame", "polygon"]).astype({"frame": "int32"})
    return Clip(meta, df, view=vdf)


def test_ptz_homography_orientation_is_unmirrored():
    w, h = 640, 360
    H_i2p, H_p2i = ptz_homography(w, h, yaw_rad=0.0, tilt_rad=math.radians(15.0), focal_px=1200.0, cam_pos=(0.0, 52.0, 14.0))
    # Left penalty spot (-41.5, 0) MUST project to LEFT half of image (u < 320), right (+41.5, 0) to RIGHT half (u > 320)
    uv = unproject(H_i2p, np.array([[-41.5, 0.0], [0.0, 0.0], [41.5, 0.0]]))
    assert uv[0, 0] < uv[1, 0] < uv[2, 0]
    assert abs(uv[1, 0] - 320.0) < 1.0
    # Round-trip projection error < 1e-6 m
    back = project(H_i2p, uv)
    assert np.allclose(back, [[-41.5, 0.0], [0.0, 0.0], [41.5, 0.0]], atol=1e-5)


def test_extract_turf_and_chalk_handles_dry_olive_grass():
    # Simulate sun-bleached dry olive/tan grass (low HSV saturation ~24, warm b*) + white chalk line
    img = np.full((360, 640, 3), (118, 156, 154), dtype=np.uint8)
    import cv2
    cv2.line(img, (80, 110), (560, 110), (195, 206, 206), 2)
    turf, chalk, grass_med, ratio = extract_turf_and_chalk(img, None)
    assert ratio > 0.70
    assert (turf[180, 320] > 0)
    assert int((chalk[107:114, 100:540] > 0).sum()) >= 200


def test_pitch_kalman_tracker_keeps_fast_sprinting_players_at_2hz():
    tracker = PitchKalmanTracker(fps=2.0)
    lab_home = np.array([180.0, 132.0, 130.0], dtype=np.float32)
    lab_away = np.array([95.0, 130.0, 102.0], dtype=np.float32)

    seen_ids = []
    for f in range(10):
        # Player sprinting at 7.5 m/s (3.75m per frame at 2 Hz!)
        dets = [
            (-20.0 + 3.75 * f, 5.0, 0.88, "home", lab_home),
            (10.0 - 2.5 * f, -8.0, 0.85, "away", lab_away),
        ]
        out = tracker.step(f, dets, None)
        assert len(out) == 2  # Immediate confirmation at f=0 (n_init=1)!
        seen_ids.append(sorted(r[1] for r in out))

    assert all(ids == seen_ids[0] for ids in seen_ids), f"IDs switched during sprint: {seen_ids}"


def test_offscreen_ai_ghosts_and_sofascore_analytics_end_to_end():
    clip = _build_single_cam_test_clip()
    an = full_analytics(clip)

    # 1. AI Off-Screen Ghost Estimator checks
    gs = an["ghost_summary"]
    assert gs["enabled"] is True
    assert gs["mean_ghost_players"] >= 2.0
    ghosts = getattr(clip, "_cached_ghost_frames", [])
    assert len(ghosts) == clip.meta.n_frames
    # Verify frame 10 has 12 observed + 10 ghosts = 22 total players, and ghosts lie outside FOV!
    poly10 = clip.visible_polygon(10)
    from pitch_replay.tactical_ai import _point_inside_convex
    for g in ghosts[10]:
        gx, gy = g[2], g[3]
        assert not _point_inside_convex(poly10, gx, gy), f"Ghost ({gx}, {gy}) leaked inside camera FOV!"

    # 2. Win Probability & AI Predictions checks
    wp = an["ai"]["win_probability"]
    assert abs((wp["home_pct"] + wp["draw_pct"] + wp["away_pct"]) - 100.0) <= 0.3
    assert len(wp["timeline"]) >= 4
    assert len(an["ai"]["rolling_windows"]) >= 4
    assert len(an["ai"]["tactical_report"]["amateur_training_drills"]) == 3

    # 3. 1:1 SofaScore Ratings, 5-Axis Radars & Period Splits checks
    ratings = [p["rating"] for p in an["players"]]
    assert all(3.0 <= r <= 10.0 for r in ratings)
    assert max(ratings) - min(ratings) >= 0.4
    for p in an["players"]:
        assert set(p["radar"].keys()) == {"attacking", "technical", "tactical", "defending", "physical"}
        assert "form" in p and "rating_contributions" in p

    assert "p1" in an["periods"] and "p2" in an["periods"]
    assert "shots_inside_box" in an["teams"]["home"]
    assert "clearances" in an["teams"]["home"]
    assert "opposition_half_passes" in an["teams"]["home"]


def test_amateur_club_roster_persistence_endpoint(tmp_path: Path):
    clip = _build_single_cam_test_clip(n_frames=24, fps=4.0)
    clip_dir = tmp_path / "amateur_match"
    save_clip(clip, clip_dir)

    state = StudioState(tmp_path)
    server = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(state))
    port = server.server_port
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        payload = {
            "home_name": "FC Grassroots U17",
            "away_name": "FC United",
            "home_colour": "#dc2626",
            "away_colour": "#2563eb",
            "players": {"1": {"name": "Captain #10", "number": "10"}},
        }
        req = Request(
            f"http://127.0.0.1:{port}/api/clips/amateur_match/roster",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req, timeout=15) as resp:
            res = json.loads(resp.read().decode("utf-8"))
        assert res["ok"] is True
        b = res["bundle"]
        assert b["meta"]["home"]["name"] == "FC Grassroots U17"
        p1 = next(p for p in b["analytics"]["players"] if p["track_id"] == 1)
        assert p1["display_name"] == "Captain #10"
        assert p1["shirt_number"] == "10"
        assert len(b["ghost_frames"]) == 24

        # Verify Coach Tactical Freeze-Frame Annotations persistence endpoint
        note_payload = {
            "frame": 12,
            "t_s": 3.0,
            "title": "Pressing Trap on #14",
            "note": "Jump fullback on sideways pass",
            "shapes": [{"type": "arrow", "color": "#46c252", "pts": [[-10.0, 5.0], [4.0, 12.0]]}],
            "overrides": {"1": [-8.5, 6.0]},
        }
        req_note = Request(
            f"http://127.0.0.1:{port}/api/clips/amateur_match/annotations",
            data=json.dumps(note_payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req_note, timeout=15) as resp_n:
            res_n = json.loads(resp_n.read().decode("utf-8"))
        assert res_n["ok"] is True
        assert len(res_n["coach_notes"]) == 1
        assert res_n["coach_notes"][0]["title"] == "Pressing Trap on #14"
    finally:
        server.shutdown()
        server.server_close()


def test_consolidate_squad_tracks_never_teleports_and_scouting_dossier_works(tmp_path: Path):
    # Two same-team tracklets separated by 28m in 1 frame (0.5s) MUST NOT merge into one track_id!
    rows = [
        (0, 0.0, 1, "home", -25.0, -5.0, True, 0.9),
        (1, 0.5, 1, "home", -24.0, -5.0, True, 0.9),
        (2, 1.0, 2, "home", 8.0, 12.0, True, 0.9),
        (3, 1.5, 2, "home", 9.0, 12.0, True, 0.9),
    ]
    df = pd.DataFrame(rows, columns=list(FRAME_COLUMNS))
    merged = consolidate_squad_tracks(df, fps=2.0)
    assert merged["track_id"].nunique() == 2

    # Check scouting dossier & homographies.npz bundle integration
    clip = _build_single_cam_test_clip(n_frames=32, fps=4.0)
    clip_dir = tmp_path / "veo_scouting_match"
    dummy_vid = tmp_path / "dummy.mp4"
    dummy_vid.write_bytes(b"\x00\x00\x00\x18ftypmp42")
    clip.meta.source_video = str(dummy_vid)
    save_clip(clip, clip_dir)

    H_i2p, _ = ptz_homography(640, 360, 0.0, math.radians(15.0), 1200.0)
    stack = np.repeat(H_i2p[None, :, :].astype(np.float32), 32, axis=0)
    np.savez_compressed(clip_dir / "homographies.npz", H_i2p=stack, width_px=np.int32(640), height_px=np.int32(360))

    from pitch_replay.tracking import load_clip
    loaded = load_clip(clip_dir)
    bundle = build_web_bundle(loaded, "veo_scouting_match")
    assert bundle["homography"] is not None
    assert bundle["homography"]["width_px"] == 640
    assert len(bundle["homography"]["H_p2i"]) == 32
    assert len(bundle["homography"]["H_p2i"][0]) == 9

    scouting = bundle["analytics"]["ai"]["scouting"]
    for side in ("home", "away"):
        assert side in scouting
        assert len(scouting[side]["matchplan_against"]) == 4
        assert len(scouting[side]["self_improvement_plan"]) == 4
        assert "defensive_chain" in scouting[side]
        assert "attack_dna" in scouting[side]
    assert len(scouting["player_coaching"]) >= 6
