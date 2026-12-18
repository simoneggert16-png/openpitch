import numpy as np
import pandas as pd

from pitch_replay.cli import main
from pitch_replay.multicam import estimate_time_offset_s, fuse_clips, load_multicam_meta
from pitch_replay.synthetic import synthetic_clip
from pitch_replay.tracking import Clip, FRAME_COLUMNS, MatchMeta, Segment, TeamMeta, load_clip, save_clip


def _split_into_two_cameras(base: Clip, lag_frames: int = 8, swap_roles: bool = True):
    """Simulate Left-Half Cam 1 (x <= +8m) and Right-Half Cam 2 (x >= -8m) with time lag."""
    fps = base.meta.fps
    L, W = base.meta.pitch_length, base.meta.pitch_width
    poly_left = np.array([[-L / 2, -W / 2], [8.0, -W / 2], [8.0, W / 2], [-L / 2, W / 2]], dtype=np.float32)
    poly_right = np.array([[-8.0, -W / 2], [L / 2, -W / 2], [L / 2, W / 2], [-8.0, W / 2]], dtype=np.float32)

    df1 = base.frames.loc[(base.frames.x <= 8.0) & base.frames.observed].copy()
    v1 = pd.DataFrame(
        [(f, poly_left.ravel()) for f in range(base.meta.n_frames)],
        columns=["frame", "polygon"],
    ).astype({"frame": "int32"})
    m1 = MatchMeta(
        fps=fps,
        home=base.meta.home,
        away=base.meta.away,
        source="Left-Half Camera 1",
        n_frames=base.meta.n_frames,
        segments=[Segment(0, base.meta.n_frames - 1, True)],
        pitch_length=L,
        pitch_width=W,
        source_video="cam1.mp4",
    )
    cam1 = Clip(m1, df1, view=v1)

    # Cam 2 starts `lag_frames` earlier (so t_cam1 - t_cam2 = -lag_frames/fps, or shifted frames).
    df2 = base.frames.loc[(base.frames.x >= -8.0) & base.frames.observed].copy()
    df2["frame"] = df2["frame"] - lag_frames
    df2 = df2.loc[df2.frame >= 0].copy()
    df2["t"] = df2["frame"] / fps
    # Offset Cam 2 track IDs + tiny 0.15m noise + optional home/away swap
    is_person = df2.role != "ball"
    df2.loc[is_person, "track_id"] = df2.loc[is_person, "track_id"] + 50
    rng = np.random.default_rng(42)
    df2["x"] = (df2["x"] + rng.normal(0.0, 0.12, len(df2))).clip(-L / 2, L / 2)
    df2["y"] = (df2["y"] + rng.normal(0.0, 0.12, len(df2))).clip(-W / 2, W / 2)
    if swap_roles:
        df2["role"] = df2["role"].replace({"home": "away", "away": "home"})

    n2 = base.meta.n_frames - lag_frames
    v2 = pd.DataFrame(
        [(f, poly_right.ravel()) for f in range(n2)],
        columns=["frame", "polygon"],
    ).astype({"frame": "int32"})
    m2 = MatchMeta(
        fps=fps,
        home=TeamMeta("Cam2Home", base.meta.away.colour if swap_roles else base.meta.home.colour),
        away=TeamMeta("Cam2Away", base.meta.home.colour if swap_roles else base.meta.away.colour),
        source="Right-Half Camera 2",
        n_frames=n2,
        segments=[Segment(0, n2 - 1, True)],
        pitch_length=L,
        pitch_width=W,
        source_video="cam2.mp4",
    )
    cam2 = Clip(m2, df2.astype(FRAME_COLUMNS), view=v2)
    return cam1, cam2


def test_dual_camera_autosync_role_alignment_and_full_coverage():
    base = synthetic_clip(8.0)
    # lag_frames = 10 at 25 fps -> true offset t_cam1 - t_cam2 = +0.40s
    cam1, cam2 = _split_into_two_cameras(base, lag_frames=10, swap_roles=True)

    est_off = estimate_time_offset_s(cam1, cam2, max_offset_s=2.0)
    assert abs(est_off - 0.40) <= 0.12

    fused, report, extra = fuse_clips(cam1, cam2, offset_s=None, auto_sync=True)
    assert report.camera_mode == "dual_camera"
    assert report.auto_synced is True
    assert report.swapped_cam2_roles is True
    assert report.union_coverage_pct > 95.0
    assert report.cam1_coverage_pct < 65.0
    assert report.cam2_coverage_pct < 65.0
    assert report.cross_camera_rmse_m is not None and report.cross_camera_rmse_m < 0.6
    assert "dual_polygons" in extra and len(extra["dual_polygons"]) > 0
    # Fused clip sees players on both halves simultaneously.
    assert fused.frames.x.min() < -10 or fused.frames.x.max() > 10 or len(fused.frames) > len(cam1.frames)


def test_cli_fuse_writes_multicam_bundle(tmp_path):
    base = synthetic_clip(4.0)
    cam1, cam2 = _split_into_two_cameras(base, lag_frames=0, swap_roles=False)
    save_clip(cam1, tmp_path / "c1")
    save_clip(cam2, tmp_path / "c2")
    out = tmp_path / "fused"
    assert main(["fuse", str(tmp_path / "c1"), str(tmp_path / "c2"), "-o", str(out), "--offset-s", "0"]) == 0
    loaded = load_clip(out)
    mc = load_multicam_meta(out)
    assert loaded.meta.n_frames == base.meta.n_frames
    assert mc is not None and mc["report"]["camera_mode"] == "dual_camera"
