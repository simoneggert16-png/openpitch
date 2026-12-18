"""Extraction orchestration; only the Clip contract crosses into the viewer."""

from collections.abc import Callable
from dataclasses import dataclass, asdict, is_dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
import shutil
import time
import numpy as np
import pandas as pd
from ..tracking import Clip, MatchMeta, TeamMeta, Segment, FRAME_COLUMNS, save_clip
from .video import VideoReader
from .shots import find_segments
from .detect import Detector, RFDetrDetector
from .track import track_people
from .calibration import (
    PitchMapper,
    FrameMapping,
    KeyframeFlowMapper,
    Calibration,
    Keyframe,
)
from .homography import CalibrationError, project, visible_polygon
from .teams import track_colours, assign_roles
from .cleanup import stitch_tracks, clean_tracks
from .ball import select_ball


@dataclass
class ExtractConfig:
    start_s: float = 0.0
    end_s: float | None = None
    device: str = "auto"
    detector: Detector | None = None
    mapper: PitchMapper | None = None
    cache_dir: Path | None = None
    home_attacks: str | None = None


def _settings(value):
    if isinstance(value, pd.DataFrame):
        return {
            "columns": list(value),
            "hash": sha256(
                pd.util.hash_pandas_object(value, index=True).values.tobytes()
            ).hexdigest(),
        }
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        if value.is_file():
            st = value.stat()
            return {
                "path": str(value.resolve()),
                "size": st.st_size,
                "mtime_ns": st.st_mtime_ns,
            }
        return str(value)
    if is_dataclass(value):
        return _settings(asdict(value))
    if isinstance(value, dict):
        return {str(k): _settings(v) for k, v in value.items() if not callable(v)}
    if isinstance(value, (tuple, list)):
        return [_settings(v) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return {
        "type": type(value).__module__ + "." + type(value).__qualname__,
        "settings": {
            k: _settings(v)
            for k, v in vars(value).items()
            if not k.startswith("_")
            and not callable(v)
            and k != "model"
            and not (k == "boxes" and isinstance(value, KeyframeFlowMapper))
        },
    }


def _key(*parts):
    return sha256(json.dumps(_settings(parts), sort_keys=True).encode()).hexdigest()[
        :32
    ]


def mapping_segments(mappings, shots):
    """Tile the clip; retain even adjacent usable shot boundaries for resets."""
    result = []
    for s in shots:
        start = s.start_frame
        previous = bool(s.usable and mappings[start].usable)
        for f in range(start + 1, s.end_frame + 1):
            usable = bool(s.usable and mappings[f].usable)
            if usable != previous:
                result.append(
                    Segment(
                        start,
                        f - 1,
                        previous,
                        None if previous else "shot" if not s.usable else "mapping",
                    )
                )
                start = f
                previous = usable
        result.append(
            Segment(
                start,
                s.end_frame,
                previous,
                None if previous else "shot" if not s.usable else "mapping",
            )
        )
    return result


def _atomic_parquet(df, path):
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, suffix=".parquet")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        df.to_parquet(tmp, index=False)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def run_extract(
    video: Path,
    out_dir: Path,
    config: ExtractConfig,
    progress: Callable[[str, int, int], None] | None = None,
) -> Clip:
    if config.mapper is None:
        raise CalibrationError("calibration or pitch weights are required")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _recover_artifacts(out_dir)
    cache = (
        Path(config.cache_dir) if config.cache_dir is not None else out_dir / ".cache"
    )
    cache.mkdir(parents=True, exist_ok=True)
    timings = {}
    with VideoReader(video, config.start_s, config.end_s) as reader:
        n, fps = reader.info.n_frames, reader.info.fps
        mapper = config.mapper
        if isinstance(mapper, KeyframeFlowMapper):
            if not np.isclose(fps, mapper.calibration.fps, rtol=0.001):
                raise CalibrationError(
                    f"calibration fps {mapper.calibration.fps:g} does not match video fps {fps:g}"
                )

        def stage(name, fn):
            if progress:
                progress(name, 0, n)
            then = time.perf_counter()
            result = fn()
            elapsed = time.perf_counter() - then
            timings[name] = elapsed
            if progress:
                progress(f"{name} ({elapsed:.3f}s)", n, n)
            return result

        stat = Path(video).stat()
        # Code hashes invalidate caches after algorithm changes, without coupling
        # detection to calibration or role settings.
        source = {
            "path": str(Path(video).resolve()),
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "window": [reader.first, n],
            "fps": fps,
        }
        shots = stage("segments", lambda: find_segments(reader))
        detector = (
            config.detector
            if config.detector is not None
            else RFDetrDetector(device=config.device)
        )
        detect_key = _key(
            source, detector, shots, Path(__file__).with_name("detect.py").read_text()
        )
        det_path = cache / f"detections-{detect_key}.parquet"

        def detections():
            if det_path.exists():
                return pd.read_parquet(det_path)
            frames = (
                (f, reader.read(f))
                for s in shots
                if s.usable
                for f in range(s.start_frame, s.end_frame + 1)
            )
            result = detector.detect(frames)
            _atomic_parquet(result, det_path)
            return result

        dets = stage("detections", detections)
        tracks = stage("people tracks", lambda: track_people(dets, fps, shots))
        if isinstance(mapper, KeyframeFlowMapper):
            mapper.boxes = tracks
        mapping_key = _key(
            source,
            mapper,
            shots,
            tracks,
            Path(__file__).with_name("calibration.py").read_text(),
            Path(__file__).with_name("auto_pitch.py").read_text(),
            Path(__file__).with_name("homography.py").read_text(),
            Path(__file__).with_name("pitch_model.py").read_text(),
        )
        map_path = cache / f"mappings-{mapping_key}.npz"

        def mapping():
            if map_path.exists():
                with np.load(map_path, allow_pickle=False) as data:
                    return [
                        FrameMapping(
                            H if valid else None, float(error), bool(valid), int(sid)
                        )
                        for H, error, valid, sid in zip(
                            data["H"], data["error"], data["usable"], data["sid"]
                        )
                    ]
            result = (
                _map_assisted_window(mapper, reader, shots, tracks)
                if isinstance(mapper, KeyframeFlowMapper)
                else mapper.map_frames(reader, shots)
            )
            if len(result) != n:
                raise CalibrationError("pitch mapper returned wrong frame count")
            # Enforce shot masks even for third-party mappers, and supply cut IDs.
            for sid, s in enumerate(shots):
                for f in range(s.start_frame, s.end_frame + 1):
                    result[f].segment_id = sid
                    if not s.usable or result[f].H is None:
                        result[f] = FrameMapping(None, float("inf"), False, sid)
            fd, tmp_name = tempfile.mkstemp(dir=cache, suffix=".npz")
            os.close(fd)
            tmp = Path(tmp_name)
            try:
                np.savez(
                    str(tmp),
                    H=np.array(
                        [
                            m.H if m.H is not None else np.full((3, 3), np.nan)
                            for m in result
                        ]
                    ).reshape(-1, 3, 3),
                    error=np.array([m.error_m for m in result]),
                    usable=np.array([m.usable for m in result]),
                    sid=np.array([m.segment_id for m in result]),
                )
                tmp.replace(map_path)
            finally:
                tmp.unlink(missing_ok=True)
            return result

        mappings = stage("pitch mapping", mapping)
        length = getattr(getattr(mapper, "calibration", None), "pitch_length", 105.0)
        width = getattr(getattr(mapper, "calibration", None), "pitch_width", 68.0)
        view_path = (
            cache
            / f"view-{_key(mapping_key, length, width, Path(__file__).with_name('homography.py').read_text())}.parquet"
        )

        def camera_view():
            if view_path.exists():
                return pd.read_parquet(view_path)
            rows = []
            for f, m in enumerate(mappings):
                if not m.usable:
                    continue
                polygon = visible_polygon(
                    m.H, reader.info.width, reader.info.height, length, width
                )
                if polygon is not None:
                    rows.append((f, polygon.astype("float32").ravel()))
            result = pd.DataFrame(rows, columns=["frame", "polygon"]).astype(
                {"frame": "int32"}
            )
            _atomic_parquet(result, view_path)
            return result

        view = stage("visible area", camera_view)
        known = set(view.frame)
        mappings = [
            m
            if not m.usable or f in known
            else FrameMapping(None, float("inf"), False, m.segment_id)
            for f, m in enumerate(mappings)
        ]
        segments = mapping_segments(mappings, shots)
        sid_by_frame = {
            f: i
            for i, s in enumerate(segments)
            if s.usable
            for f in range(s.start_frame, s.end_frame + 1)
        }
        length = getattr(getattr(mapper, "calibration", None), "pitch_length", 105.0)
        width = getattr(getattr(mapper, "calibration", None), "pitch_width", 68.0)

        def positions():
            rows = []
            for f, g in tracks.groupby("frame"):
                if f not in sid_by_frame:
                    continue
                xy = project(mappings[f].H, np.column_stack(((g.x1 + g.x2) / 2, g.y2)))
                for r, (x, y) in zip(g.itertuples(), xy):
                    if np.isfinite([x, y]).all():
                        rows.append(
                            (
                                int(f),
                                int(r.track_id),
                                x,
                                y,
                                r.confidence,
                                r.cls,
                                sid_by_frame[f],
                                int(r.track_id),
                            )
                        )
            p = pd.DataFrame(
                rows,
                columns=[
                    "frame",
                    "track_id",
                    "x",
                    "y",
                    "confidence",
                    "cls",
                    "segment_id",
                    "original_track_id",
                ],
            )
            # Mapping gaps must not let a track identity continue through an untrusted span.
            if not p.empty:
                keys = list(zip(p.track_id, p.segment_id))
                ids = {key: i + 1 for i, key in enumerate(dict.fromkeys(keys))}
                p["track_id"] = [ids[key] for key in keys]
            p["t"] = p.frame / fps
            return p

        pos = stage("projection", positions)
        colour_key = _key(
            source, tracks, Path(__file__).with_name("teams.py").read_text()
        )
        colour_path = cache / f"colours-{colour_key}.parquet"

        def sample_colours():
            if colour_path.exists():
                return pd.read_parquet(colour_path)
            sampled = track_colours(tracks, reader)
            _atomic_parquet(sampled, colour_path)
            return sampled

        sampled = stage("torso colours", sample_colours)

        def teams():
            # Colour samples use original image-track IDs, then map to trusted runs.
            links = pos[["track_id", "original_track_id"]].drop_duplicates()
            colour = links.merge(
                sampled,
                left_on="original_track_id",
                right_on="track_id",
                suffixes=("", "_image"),
            )
            return assign_roles(colour[["track_id", "L", "a", "b"]], pos, length, width)

        roles, colours = stage("roles", teams)
        # Preserve all finite projections for whole-track off-pitch evidence;
        # only censor individual rows after tracks have been accepted.
        pos = pos.loc[
            pos.track_id.isin(roles.track_id)
            & (pos.x.abs() <= length / 2 + 2)
            & (pos.y.abs() <= width / 2 + 2)
        ].copy()
        stitched = stage("stitching", lambda: stitch_tracks(pos, roles, fps))
        cleaned = stage("clean-up", lambda: clean_tracks(stitched, fps, segments))
        ball_dets = dets.copy(deep=False)
        ball_dets.attrs.update(pitch_length=length, pitch_width=width)
        ball = stage("ball", lambda: select_ball(ball_dets, mappings, fps))
        role_by_id = roles.set_index("track_id").role.to_dict()
        rows = []
        for r in cleaned.itertuples():
            rows.append(
                (
                    r.frame,
                    r.frame / fps,
                    r.track_id,
                    role_by_id.get(r.track_id, "unknown"),
                    r.x,
                    r.y,
                    r.observed,
                    r.confidence,
                )
            )
        for r in ball.itertuples():
            rows.append(
                (r.frame, r.frame / fps, 0, "ball", r.x, r.y, r.observed, r.confidence)
            )
        meta = MatchMeta(
            fps,
            TeamMeta("Home", colours["home_colour"]),
            TeamMeta("Away", colours["away_colour"]),
            "Broadcast extraction: visible tracks",
            n,
            segments,
            length,
            width,
            source_video=str(Path(video).resolve()),
            video_start_s=reader.first / fps,
            home_attacks=config.home_attacks,
        )
        clip = Clip(meta, pd.DataFrame(rows, columns=FRAME_COLUMNS), view=view)

        def write_artifacts(staging):
            save_clip(clip, staging)
            # Match each actual observed box to its final stitched ID; never draw
            # a carry or an interpolated ball as an image-space measurement.
            link = stitched[["frame", "original_track_id", "track_id"]]
            observed = cleaned.loc[cleaned.observed, ["frame", "track_id"]]
            link = link.merge(observed, on=["frame", "track_id"])
            boxes = tracks.merge(
                link,
                left_on=["frame", "track_id"],
                right_on=["frame", "original_track_id"],
                suffixes=("_old", ""),
            )
            boxes = boxes.reindex(columns=["frame", "track_id", "x1", "y1", "x2", "y2"])
            ball_boxes = []
            for r in ball.itertuples():
                candidates = dets.loc[dets.frame.eq(r.frame) & dets.cls.eq("ball")]
                if candidates.empty:
                    continue
                pts = project(
                    mappings[r.frame].H,
                    np.column_stack(
                        (
                            (candidates.x1 + candidates.x2) / 2,
                            (candidates.y1 + candidates.y2) / 2,
                        )
                    ),
                )
                distances = np.linalg.norm(pts - [r.x, r.y], axis=1)
                if distances.min() > 1e-4:
                    continue
                b = candidates.iloc[int(np.argmin(distances))]
                ball_boxes.append((r.frame, 0, b.x1, b.y1, b.x2, b.y2))
            if ball_boxes:
                boxes = pd.concat(
                    [boxes, pd.DataFrame(ball_boxes, columns=boxes.columns)],
                    ignore_index=True,
                )
            boxes["frame"] = boxes.frame.astype("int32")
            boxes["track_id"] = boxes.track_id.astype("int32")
            boxes.sort_values(["frame", "track_id"]).to_parquet(
                staging / "boxes.parquet", index=False
            )

        def assemble():
            with tempfile.TemporaryDirectory(prefix=".assemble-", dir=out_dir) as temp:
                staging = Path(temp)
                write_artifacts(staging)
                _publish_artifacts(staging, out_dir)
            clip._folder = out_dir.resolve()

        stage("assemble", assemble)
        errors = [m.error_m for m in mappings if m.usable and np.isfinite(m.error_m)]
        report = {
            "usable_frames": sum(m.usable for m in mappings),
            "n_frames": n,
            "people_tracks": int(
                clip.frames.loc[clip.frames.role.ne("ball"), "track_id"].nunique()
            ),
            "ball_frames": len(ball),
            "unknown_error_frames": sum(
                m.usable and not np.isfinite(m.error_m) for m in mappings
            ),
            "mean_calibration_error_m": float(np.mean(errors)) if errors else None,
            "seconds_by_stage": timings,
        }
        (cache / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        if progress:
            error = (
                f"{report['mean_calibration_error_m']:.3f} m" if errors else "unknown"
            )
            progress(
                f"usable {report['usable_frames']}/{n}; people tracks {report['people_tracks']}; "
                f"ball frames {len(ball)}; mean calibration error {error}; unknown error {report['unknown_error_frames']} frames",
                n,
                n,
            )
        return clip


def _map_assisted_window(mapper, reader, shots, tracks):
    """Retain bracketing source anchors, and discover cuts outside the output window."""
    c = mapper.calibration
    first, last = reader.first, reader.first + reader.info.n_frames - 1
    left = max((k.frame for k in c.keyframes if k.frame < first), default=first)
    right = min((k.frame for k in c.keyframes if k.frame > last), default=last)
    if first == 0 and left == 0 and right == last:
        return mapper.map_frames(reader, shots)
    with VideoReader(reader.path, left / c.fps, (right + 1) / c.fps) as extended:
        shifted = Calibration(
            c.video,
            c.fps,
            c.pitch_length,
            c.pitch_width,
            [
                Keyframe(k.frame - left, k.points, k.confirmed)
                for k in c.keyframes
                if left <= k.frame <= right
            ],
        )
        local = KeyframeFlowMapper(
            shifted, mapper.max_gap_s, mapper.max_extrapolate_s, mapper.max_error_m
        )
        local.boxes = tracks.assign(frame=tracks.frame + first - left)
        segments = find_segments(extended)
        mapped = local.map_frames(extended, segments)
        return mapped[first - left : first - left + reader.info.n_frames]


def _publish_artifacts(staging, out_dir):
    """Stage serialization first; restore the previous bundle if publication fails.

    Readers should wait for extraction to finish. Three-file replacement cannot
    be atomic against a concurrent reader or process kill on every platform.
    """
    names = ("match.json", "frames.parquet", "boxes.parquet", "view.parquet")
    backup = Path(tempfile.mkdtemp(prefix=".previous-extract-", dir=out_dir))
    existed = set()
    try:
        for name in names:
            if (out_dir / name).exists():
                shutil.copy2(out_dir / name, backup / name)
                existed.add(name)
    except BaseException:
        shutil.rmtree(backup)
        raise
    (backup / "manifest.json").write_text(json.dumps({"existed": sorted(existed)}))
    try:
        for name in names:
            if (staging / name).exists():
                (staging / name).replace(out_dir / name)
            else:
                (out_dir / name).unlink(missing_ok=True)
        # Record commit before deleting any backup member. Recovery must never
        # restore only the leftovers from interrupted successful cleanup.
        committed = backup / "committed.json"
        committed.write_text(
            json.dumps({"existed": sorted(existed), "committed": True})
        )
        committed.replace(backup / "manifest.json")
    except BaseException:
        # Rename, rather than re-serialize/copy, the preserved complete files.
        # If restoration is interrupted the remaining backups survive staging
        # cleanup and are discoverable on the next run.
        for name in names:
            if name in existed:
                (backup / name).replace(out_dir / name)
            else:
                (out_dir / name).unlink(missing_ok=True)
        shutil.rmtree(backup)
        raise
    shutil.rmtree(backup)


def _recover_artifacts(out_dir):
    """Recover a publication whose rollback or process was interrupted."""
    for backup in sorted(Path(out_dir).glob(".previous-extract-*")):
        manifest = backup / "manifest.json"
        if not manifest.exists():
            # No files were published before the complete backup manifest.
            shutil.rmtree(backup)
            continue
        state = json.loads(manifest.read_text())
        if state.get("committed"):
            shutil.rmtree(backup)
            continue
        existed = set(state["existed"])
        for name in ("match.json", "frames.parquet", "boxes.parquet", "view.parquet"):
            if (backup / name).exists():
                (backup / name).replace(Path(out_dir) / name)
            elif name not in existed:
                (Path(out_dir) / name).unlink(missing_ok=True)
        shutil.rmtree(backup)
