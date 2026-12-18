import json
import numpy as np
import pandas as pd

from pitch_replay.analytics import full_analytics, xt_value
from pitch_replay.cli import main
from pitch_replay.synthetic import synthetic_clip
from pitch_replay.tracking import Clip, FRAME_COLUMNS, MatchMeta, Segment, TeamMeta, save_clip


def test_xt_value_increases_toward_opponent_goal():
    own_half = xt_value(-30.0, 0.0, attack_sign=1)
    midfield = xt_value(0.0, 0.0, attack_sign=1)
    penalty_spot = xt_value(41.5, 0.0, attack_sign=1)
    assert own_half < midfield < penalty_spot
    # Symmetric when attacking left (-1)
    assert abs(xt_value(-41.5, 0.0, attack_sign=-1) - penalty_spot) < 1e-6


def test_full_analytics_detects_pass_carry_shot_and_ratings():
    fps = 25.0
    n_frames = 100  # 4 seconds
    rows = []
    for f in range(n_frames):
        t = f / fps
        # Home #1 midfielder at (5, 0) passes at frame 20 to Home #2 striker running (22 -> 34, 0)
        rows.append((f, t, 1, "home", 5.0, 0.0, True, 0.95))
        s_x = 22.0 + 0.16 * f  # 4 m/s forward run into box
        rows.append((f, t, 2, "home", s_x, 0.0, True, 0.95))
        rows.append((f, t, 3, "home", -15.0, -12.0, True, 0.95))
        rows.append((f, t, 4, "home", -18.0, 12.0, True, 0.95))

        # Away defenders + keeper
        rows.append((f, t, 11, "away", 50.0, 0.0, True, 0.95))
        rows.append((f, t, 12, "away", 36.0, -6.0, True, 0.95))
        rows.append((f, t, 13, "away", 36.0, 6.0, True, 0.95))
        rows.append((f, t, 14, "away", 15.0, 10.0, True, 0.95))

        # Ball trajectory: with #1 (0..19), pass in flight (20..34), carried by #2 (35..60), shot (61..75)
        if f < 20:
            bx, by = 5.4, 0.0
        elif f < 35:
            alpha = (f - 20) / 15.0
            target_x = 22.0 + 0.16 * 35
            bx, by = (1 - alpha) * 5.4 + alpha * target_x, 0.0
        elif f <= 60:
            bx, by = s_x + 0.4, 0.0
        elif f <= 75:
            shot_start = 22.0 + 0.16 * 60 + 0.4
            bx = min(52.4, shot_start + (f - 60) * (22.0 / fps))  # 22 m/s shot on goal!
            by = 0.5
        else:
            bx, by = 52.4, 0.5
        rows.append((f, t, 0, "ball", bx, by, True, 0.95))

    meta = MatchMeta(
        fps=fps,
        home=TeamMeta("Home FC", "#E63946"),
        away=TeamMeta("Away FC", "#2A6FDB"),
        source="Analytics unit test",
        n_frames=n_frames,
        segments=[Segment(0, n_frames - 1, True)],
        home_attacks="right",
    )
    clip = Clip(meta, pd.DataFrame(rows, columns=list(FRAME_COLUMNS)))
    report = full_analytics(clip)

    th = report["teams"]["home"]
    assert th["passes_completed"] >= 1
    assert th["progressive_passes"] >= 1
    assert th["shots"] == 1
    assert th["xg"] > 0.05
    assert th["key_passes"] == 1
    assert th["xt"] > 0.01
    assert report["mvp"] is not None
    assert 3.0 <= report["mvp"]["rating"] <= 10.0
    assert len(report["passing_networks"]["home"]["edges"]) == 1
    assert len(report["momentum_timeline"]) >= 1


def test_cli_analytics_outputs_valid_json(tmp_path):
    clip = synthetic_clip(4.0)
    save_clip(clip, tmp_path / "clip")
    out_json = tmp_path / "analytics.json"
    assert main(["analytics", str(tmp_path / "clip"), "-o", str(out_json)]) == 0
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert "teams" in data and "players" in data and "momentum_timeline" in data
