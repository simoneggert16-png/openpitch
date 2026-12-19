"""Interactive SofaScore/FotMob Match Center Web Studio & 1-Cam/2-Cam Upload Server.

Provides:
- Zero-dependency local HTTP server (`pitch-replay studio`) serving the Match Center UI
- Multi-part / raw binary upload for 1-camera or 2-camera `.mp4` match clips
- Interactive browser keyframe preview & live RANSAC homography validation (`fit_homography`)
- Background RF-DETR + ByteTrack extraction & automatic Dual-Camera fusion jobs
- Standalone static HTML Match Report exporter (`pitch-replay report`) for sharing / GitHub Pages
"""

from __future__ import annotations

import base64
import gzip
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import re
import threading
import time
from urllib.parse import parse_qs, unquote, urlparse
import uuid
import webbrowser

import numpy as np

from .analytics import full_analytics
from .multicam import fuse_clips, load_multicam_meta, save_fused_clip
from .stats import cumulative_team_stats, smoothed_speed
from .tracking import Clip, load_clip


def _slugify(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_-]+", "-", name.strip()).strip("-").lower()
    return s or f"clip-{int(time.time())}"


def _load_club_roster(folder: Path | None) -> dict:
    if folder is None:
        return {}
    p = Path(folder) / "club_roster.json"
    if p.is_file():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _load_coach_notes(folder: Path | None) -> list[dict]:
    if folder is None:
        return []
    p = Path(folder) / "coach_notes.json"
    if p.is_file():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except Exception:
            return []
    return []


_ROLE_SHIRT_POOLS: dict[str, list[int]] = {
    "GK": [1, 12, 13, 22, 23],
    "RB": [2, 12, 22, 15, 14],
    "LB": [3, 13, 23, 15, 16],
    "CB": [4, 5, 15, 6, 16, 2, 3],
    "DF": [4, 5, 2, 3, 15, 12, 13, 22, 23],
    "CM": [6, 8, 10, 7, 11, 14, 16, 18],
    "LM": [11, 7, 6, 8, 10, 14, 16, 18],
    "RM": [7, 11, 8, 6, 10, 14, 16, 18],
    "MF": [6, 8, 10, 7, 11, 14, 16, 18],
    "ST": [9, 7, 11, 17, 19, 20, 21],
    "LW": [11, 7, 9, 17, 19, 20, 21],
    "RW": [7, 11, 9, 17, 19, 20, 21],
    "FW": [9, 7, 11, 17, 19, 20, 21],
}
_FALLBACK_SHIRTS: list[int] = list(range(1, 24)) + list(range(24, 99))


def _assign_squad_shirt_numbers(analytics: dict, custom_players: dict) -> None:
    """Assign deterministic realistic 1..23 football shirt numbers per team when no custom roster number is set."""
    all_players = analytics.get("players", [])
    for team in ("home", "away"):
        squad = sorted(
            [p for p in all_players if p.get("team") == team],
            key=lambda item: (-int(item.get("observed_frames", 0)), int(item["track_id"])),
        )
        used_numbers: set[str] = set()
        explicit_num: dict[int, str] = {}

        for p in squad:
            tid = int(p["track_id"])
            ov_p = custom_players.get(str(tid)) or {}
            if ov_p.get("position"):
                p["tactical_role"] = str(ov_p["position"]).strip()
            raw_num = str(ov_p.get("number") or "").strip()
            raw_name = str(ov_p.get("name") or "").strip()
            is_echoed_tracker_id = (
                raw_num == str(tid)
                and tid > 23
                and (not raw_name or raw_name == f"Player #{tid}")
            )
            if raw_num and not is_echoed_tracker_id:
                explicit_num[tid] = raw_num
                used_numbers.add(raw_num)

        for p in squad:
            tid = int(p["track_id"])
            ov_p = custom_players.get(str(tid)) or {}
            role = str(p.get("tactical_role") or "MF").upper()
            if tid in explicit_num:
                shirt = explicit_num[tid]
            else:
                pool = _ROLE_SHIRT_POOLS.get(role, _ROLE_SHIRT_POOLS["MF"]) + _FALLBACK_SHIRTS
                shirt = str(next((n for n in pool if str(n) not in used_numbers), tid))
                used_numbers.add(shirt)
            p["shirt_number"] = shirt

            raw_name = str(ov_p.get("name") or "").strip()
            if raw_name and not re.fullmatch(r"Player #\d+", raw_name):
                p["display_name"] = raw_name
            else:
                p["display_name"] = f"{role} #{shirt}"

    tid_to_shirt = {int(p["track_id"]): p["shirt_number"] for p in all_players}

    def _remap_shirt_refs(text: str) -> str:
        return re.sub(
            r"#(\d+)\b",
            lambda m: f"#{tid_to_shirt.get(int(m.group(1)), m.group(1))}",
            text,
        )

    ai_block = analytics.get("ai") or {}
    for alert in ai_block.get("substitution_alerts") or []:
        if isinstance(alert.get("recommendation"), str):
            alert["recommendation"] = _remap_shirt_refs(alert["recommendation"])

    scouting = ai_block.get("scouting") or {}
    for side in ("home", "away"):
        dos = scouting.get(side)
        if not isinstance(dos, dict):
            continue
        for vic in dos.get("pressing_victims") or []:
            if isinstance(vic.get("trigger_cue"), str):
                vic["trigger_cue"] = _remap_shirt_refs(vic["trigger_cue"])
        for plan_key in ("matchplan_against", "self_improvement_plan"):
            for step in dos.get(plan_key) or []:
                for fld in ("headline", "detail"):
                    if isinstance(step.get(fld), str):
                        step[fld] = _remap_shirt_refs(step[fld])
        for item in dos.get("tactical_playlist") or []:
            if isinstance(item.get("label"), str):
                item["label"] = _remap_shirt_refs(item["label"])


def _load_homography_bundle(folder: Path | None, n_frames: int) -> dict | None:
    """Load per-frame pitch->image 3x3 matrices `H_p2i` and optional 3D PTZ parameters."""
    if folder is None:
        return None
    p = Path(folder) / "homographies.npz"
    if not p.is_file():
        return None
    try:
        npz = np.load(p)
        H_i2p = npz["H_i2p"]
        w_px = int(npz["width_px"])
        h_px = int(npz["height_px"])
        files = set(getattr(npz, "files", ()))
        if "ptz_params" in files and "cam_pos" in files:
            return {
                "width_px": w_px,
                "height_px": h_px,
                "cam_pos": [round(float(x), 3) for x in npz["cam_pos"]],
                "ptz": [
                    [round(float(v), 5) for v in row]
                    for row in npz["ptz_params"][:n_frames]
                ],
            }
        p2i_list: list[list[float] | None] = []
        limit = min(n_frames, len(H_i2p))
        for i in range(limit):
            m = H_i2p[i].astype(np.float64)
            if np.abs(m).sum() < 1e-8:
                p2i_list.append(None)
                continue
            inv = np.linalg.inv(m)
            if abs(inv[2, 2]) > 1e-12:
                inv = inv / inv[2, 2]
            p2i_list.append([round(float(x), 5) for x in inv.ravel()])
        while len(p2i_list) < n_frames:
            p2i_list.append(None)
        return {
            "width_px": w_px,
            "height_px": h_px,
            "H_p2i": p2i_list,
        }
    except Exception:
        return None


def _load_pixel_anchors(folder: Path | None) -> dict[tuple[int, int], tuple[float, float]]:
    """Load exact pixel-space foot/ball anchors `(frame, track_id) -> (u_px, v_px)` for 0-px video rings."""
    if folder is None:
        return {}
    p = Path(folder) / "pixel_anchors.npz"
    if not p.is_file():
        return {}
    try:
        npz = np.load(p)
        fr = npz["frame"]
        tids = npz["track_id"]
        us = npz["u_px"]
        vs = npz["v_px"]
        out: dict[tuple[int, int], tuple[float, float]] = {}
        for f_i, tid_i, u_i, v_i in zip(fr, tids, us, vs):
            if np.isfinite(u_i) and np.isfinite(v_i):
                out[(int(f_i), int(tid_i))] = (round(float(u_i), 1), round(float(v_i), 1))
        return out
    except Exception:
        return {}


def build_web_bundle(clip: Clip, clip_id: str = "clip") -> dict:
    """Serialize a Clip + full SofaScore/FotMob analytics + AI Ghost frames into a UI bundle."""
    analytics = full_analytics(clip)
    ghost_frames = getattr(clip, "_cached_ghost_frames", None) or []
    roster = _load_club_roster(getattr(clip, "_folder", None))
    multicam = getattr(clip, "_multicam_meta", None) or load_multicam_meta(clip._folder)
    fps = clip.meta.fps
    n_frames = clip.meta.n_frames

    # Apply persisted Amateur Club overrides (custom club names, colours, player names & shirt numbers)
    home_name = roster.get("home_name") or clip.meta.home.name
    away_name = roster.get("away_name") or clip.meta.away.name
    home_col = roster.get("home_colour") or clip.meta.home.colour
    away_col = roster.get("away_colour") or clip.meta.away.colour
    analytics["teams"]["home"]["name"] = home_name
    analytics["teams"]["away"]["name"] = away_name
    analytics["teams"]["home"]["colour"] = home_col
    analytics["teams"]["away"]["colour"] = away_col
    custom_players = roster.get("players") or {}
    _assign_squad_shirt_numbers(analytics, custom_players)

    # Precompute smoothed km/h lookup per (frame, track_id) capped to physiological 34.9 km/h.
    sm = smoothed_speed(clip, max_speed=9.7)
    speed_lookup = {
        (int(r.frame), int(r.track_id)): round(float(r.speed_mps) * 3.6, 1)
        for r in sm.itertuples()
        if np.isfinite(r.speed_mps)
    }

    poss_shares, pass_cum = cumulative_team_stats(clip)

    # Compact per-frame array:
    # [[track_id, role_code, x, y, observed_int, speed_kmh_or_null, (optional u_px, v_px)], ...]
    folder_ref = getattr(clip, "_folder", None)
    pixel_anchors = _load_pixel_anchors(folder_ref)
    role_to_code = {"home": 0, "away": 1, "referee": 2, "ball": 3, "unknown": 4}
    frames_out: list[list] = [[] for _ in range(n_frames)]
    for r in clip.frames.itertuples():
        f = int(r.frame)
        if 0 <= f < n_frames:
            tid = int(r.track_id)
            spd = speed_lookup.get((f, tid)) if bool(r.observed) else None
            row_item: list = [
                tid,
                role_to_code.get(str(r.role), 4),
                round(float(r.x), 2),
                round(float(r.y), 2),
                1 if bool(r.observed) else 0,
                spd,
            ]
            uv = pixel_anchors.get((f, tid))
            if uv is not None:
                row_item.append(uv[0])
                row_item.append(uv[1])
            frames_out[f].append(row_item)

    # Camera view polygons (sampled every frame or stored compactly).
    polygons: dict[str, list] = {}
    if clip.view is not None:
        for r in clip.view.itertuples():
            poly = np.asarray(r.polygon, dtype=float).reshape(-1, 2)
            polygons[str(int(r.frame))] = np.round(poly, 2).tolist()

    has_video1 = bool(clip.meta.source_video and Path(clip.meta.source_video).is_file())
    cam2_vid = multicam.get("cam2_source_video") if multicam else None
    has_video2 = bool(cam2_vid and Path(cam2_vid).is_file())
    coach_notes = _load_coach_notes(folder_ref)
    homography_pack = _load_homography_bundle(folder_ref, n_frames) if has_video1 else None

    return {
        "id": clip_id,
        "title": clip_id.replace("_", " ").replace("-", " ").title(),
        "meta": {
            "fps": fps,
            "n_frames": n_frames,
            "duration_s": round(n_frames / fps, 2) if fps > 0 else 0.0,
            "pitch_length": clip.meta.pitch_length,
            "pitch_width": clip.meta.pitch_width,
            "home": {"name": home_name, "colour": home_col},
            "away": {"name": away_name, "colour": away_col},
            "source": clip.meta.source,
            "video_start_s": clip.meta.video_start_s,
            "has_video1": has_video1,
            "has_video2": has_video2,
            "usable": [1 if clip.usable(f) else 0 for f in range(n_frames)],
        },
        "roster": roster,
        "coach_notes": coach_notes,
        "homography": homography_pack,
        "running_hud": {
            "possession_home_pct": np.round(poss_shares[:, 0] * 100.0, 1).tolist(),
            "possession_away_pct": np.round(poss_shares[:, 1] * 100.0, 1).tolist(),
            "passes_home": pass_cum[:, 0].astype(int).tolist(),
            "passes_away": pass_cum[:, 1].astype(int).tolist(),
        },
        "frames": frames_out,
        "ghost_frames": ghost_frames,
        "polygons": polygons,
        "dual_polygons": multicam.get("dual_polygons", {}) if multicam else {},
        "analytics": analytics,
    }


def discover_clips(root: Path) -> dict[str, Path]:
    """Find all valid tracking clip directories (`match.json` + `frames.parquet`) under root."""
    root = Path(root)
    found: dict[str, Path] = {}
    if not root.exists():
        return found
    if (root / "match.json").is_file() and (root / "frames.parquet").is_file():
        found[root.name] = root
    for match_file in sorted(root.rglob("match.json")):
        folder = match_file.parent
        if any(part.startswith(".") for part in folder.relative_to(root).parts):
            continue
        if not (folder / "frames.parquet").is_file():
            continue
        rel = folder.relative_to(root).as_posix().replace("/", "__")
        found[rel] = folder
    return found


def export_static_report(
    clip_folders: list[Path] | Path, out_html: Path, title: str = "OpenPitch Match Center"
) -> Path:
    """Export a 100% standalone interactive HTML Match Center with embedded clip bundles."""
    if isinstance(clip_folders, Path):
        folders = [clip_folders]
    else:
        folders = list(clip_folders)
    bundles = {}
    order = []
    for folder in folders:
        folder = Path(folder)
        cid = folder.name
        if cid in bundles:
            cid = f"{folder.parent.name}_{folder.name}"
        clip = load_clip(folder)
        # Strip local machine video paths in static open-source exports for privacy.
        bundle = build_web_bundle(clip, cid)
        bundle["meta"]["has_video1"] = False
        bundle["meta"]["has_video2"] = False
        bundle["homography"] = None
        bundle["frames"] = [[r[:6] for r in f_rows] for f_rows in bundle["frames"]]
        bundles[cid] = bundle
        order.append(cid)

    template = Path(__file__).with_name("studio_ui.html").read_text(encoding="utf-8")
    payload_js = json.dumps(
        {"static_mode": True, "title": title, "order": order, "bundles": bundles},
        separators=(",", ":"),
    )
    injected = template.replace(
        "/*__EMBEDDED_STUDIO_DATA__*/",
        f"window.__EMBEDDED_STUDIO_DATA__ = {payload_js};",
    )
    out_html = Path(out_html)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(injected, encoding="utf-8")
    return out_html


def _extract_keyframes_preview(
    video_path: Path, start_s: float, end_s: float | None, every_s: float = 4.0
) -> dict:
    from .extract import require_extract

    require_extract()
    import cv2
    from .extract.video import VideoReader

    with VideoReader(video_path, start_s, end_s) as reader:
        fps = reader.info.fps
        n_frames = reader.info.n_frames
        width, height = reader.info.width, reader.info.height
        step = max(1, int(round(every_s * fps)))
        indices = list(range(0, n_frames, step))
        if not indices:
            indices = [0]
        if len(indices) > 12:
            # Cap browser preview strip to 12 evenly spaced keyframes for responsiveness.
            picks = np.linspace(0, len(indices) - 1, 12).round().astype(int)
            indices = sorted({indices[i] for i in picks})
        keyframes = []
        for local_f in indices:
            source_f = reader.first + local_f
            bgr = reader.read(local_f)
            scale = min(1.0, 960.0 / max(1, width))
            disp = (
                cv2.resize(bgr, (round(width * scale), round(height * scale)))
                if scale < 1.0
                else bgr
            )
            ok, jpg = cv2.imencode(".jpg", disp, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            b64 = base64.b64encode(jpg.tobytes()).decode("ascii") if ok else ""
            keyframes.append(
                {
                    "frame": int(source_f),
                    "local_frame": int(local_f),
                    "t_s": round(source_f / fps, 2),
                    "jpeg_data_url": f"data:image/jpeg;base64,{b64}",
                }
            )
    return {
        "fps": fps,
        "n_frames": n_frames,
        "width": width,
        "height": height,
        "keyframes": keyframes,
    }


def _pitch_wireframe_segments(length: float = 105.0, width: float = 68.0) -> list[list[tuple[float, float]]]:
    """2D pitch line polylines in metre coordinates for live homography projection preview."""
    hl, hw = length / 2.0, width / 2.0
    segs = [
        [(-hl, -hw), (hl, -hw), (hl, hw), (-hl, hw), (-hl, -hw)],
        [(0.0, -hw), (0.0, hw)],
    ]
    # Centre circle
    circle = [
        (9.15 * np.cos(a), 9.15 * np.sin(a))
        for a in np.linspace(0, 2 * np.pi, 37)
    ]
    segs.append([(float(x), float(y)) for x, y in circle])
    for sign in (-1, 1):
        gx = sign * hl
        px = gx - sign * 16.5
        six_x = gx - sign * 5.5
        segs.append([(gx, -20.16), (px, -20.16), (px, 20.16), (gx, 20.16)])
        segs.append([(gx, -9.16), (six_x, -9.16), (six_x, 9.16), (gx, 9.16)])
    return segs


def preview_homography_fit(
    points_dict: dict[str, list[float]],
    image_width: int,
    image_height: int,
    length: float = 105.0,
    width: float = 68.0,
) -> dict:
    """Validate clicked landmarks and project 2D pitch lines back into image pixels."""
    from .extract.homography import CalibrationError, fit_homography, unproject
    from .extract.pitch_model import landmarks

    table = landmarks(length, width)
    img_pts, pitch_pts = [], []
    for name, pt in points_dict.items():
        if name in table and isinstance(pt, (list, tuple)) and len(pt) == 2:
            img_pts.append((float(pt[0]), float(pt[1])))
            pitch_pts.append(table[name])
    if len(img_pts) < 4:
        return {"valid": False, "reason": f"Click at least 4 non-collinear landmarks ({len(img_pts)}/4 placed)."}
    try:
        fit = fit_homography(img_pts, pitch_pts)
    except CalibrationError as exc:
        return {"valid": False, "reason": str(exc)}

    projected_lines = []
    for poly in _pitch_wireframe_segments(length, width):
        pts_m = np.asarray(poly, dtype=float)
        px = unproject(fit.H, pts_m)
        clean = []
        for x_val, y_val in px:
            if (
                np.isfinite(x_val)
                and np.isfinite(y_val)
                and -image_width * 2 <= x_val <= image_width * 3
                and -image_height * 2 <= y_val <= image_height * 3
            ):
                clean.append([round(float(x_val), 1), round(float(y_val), 1)])
            else:
                if len(clean) >= 2:
                    projected_lines.append(clean)
                clean = []
        if len(clean) >= 2:
            projected_lines.append(clean)

    return {
        "valid": True,
        "n_inliers": fit.n_inliers,
        "residual_m": (
            round(float(fit.residual_m), 3) if np.isfinite(fit.residual_m) else None
        ),
        "projected_lines": projected_lines,
    }


class StudioState:
    def __init__(self, build_dir: Path):
        self.build_dir = Path(build_dir).resolve()
        self.build_dir.mkdir(parents=True, exist_ok=True)
        self.uploads_dir = self.build_dir / ".studio_uploads"
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.bundle_cache: dict[tuple[str, int], dict] = {}
        self.sessions: dict[str, dict] = {}
        self.jobs: dict[str, dict] = {}
        self.lock = threading.Lock()

    def get_bundle(self, clip_id: str, folder: Path) -> dict:
        mtime = int((folder / "frames.parquet").stat().st_mtime_ns)
        roster_p = folder / "club_roster.json"
        notes_p = folder / "coach_notes.json"
        hom_p = folder / "homographies.npz"
        rmtime = int(roster_p.stat().st_mtime_ns) if roster_p.is_file() else 0
        nmtime = int(notes_p.stat().st_mtime_ns) if notes_p.is_file() else 0
        hmtime = int(hom_p.stat().st_mtime_ns) if hom_p.is_file() else 0
        key = (clip_id, mtime ^ rmtime ^ nmtime ^ hmtime)
        with self.lock:
            if key in self.bundle_cache:
                return self.bundle_cache[key]
        bundle = build_web_bundle(load_clip(folder), clip_id)
        with self.lock:
            self.bundle_cache[key] = bundle
        return bundle


def _run_extraction_job(state: StudioState, job_id: str, payload: dict) -> None:
    def update(**kwargs):
        with state.lock:
            state.jobs[job_id].update(kwargs)

    try:
        from .extract import require_extract

        require_extract()
        from .extract.calibration import Calibration, Keyframe, KeyframeFlowMapper, save_calibration
        from .extract.detect import RFDetrDetector
        from .extract.pipeline import ExtractConfig, run_extract

        session_id = payload["session_id"]
        with state.lock:
            sess = state.sessions.get(session_id)
        if not sess:
            raise ValueError("Upload session expired or not found")

        slug = _slugify(payload.get("title") or sess["title"])
        out_root = state.build_dir / slug
        out_root.mkdir(parents=True, exist_ok=True)

        start_s = float(sess.get("start_s", 0.0))
        end_s = sess.get("end_s")
        end_s = float(end_s) if end_s is not None else None
        model_size = payload.get("model_size", "nano")
        device = payload.get("device", "auto")
        home_attacks = payload.get("home_attacks") or None
        if home_attacks == "auto":
            home_attacks = None

        def build_cal(cam_key: str, kf_list: list[dict]) -> Path:
            info = sess[cam_key]
            kfs = []
            for item in kf_list:
                pts = {
                    k: (float(v[0]), float(v[1]))
                    for k, v in item.get("points", {}).items()
                }
                if len(pts) >= 4:
                    kfs.append(Keyframe(int(item["frame"]), pts, sorted(pts.keys())))
            if not kfs:
                raise ValueError(f"No confirmed keyframes (>= 4 landmarks) supplied for {cam_key}")
            cal = Calibration(
                video=str(info["path"]),
                fps=float(info["fps"]),
                pitch_length=105.0,
                pitch_width=68.0,
                keyframes=kfs,
            )
            cal_path = out_root / f"{cam_key}_calibration.json"
            save_calibration(cal, cal_path)
            return cal_path

        dual = "cam2" in sess and bool(payload.get("cam2_keyframes"))
        detector = RFDetrDetector(size=model_size, device=device)

        # Extract Camera 1
        update(status="running", stage="Camera 1: validating calibration", pct=8)
        cal1_path = build_cal("cam1", payload.get("cam1_keyframes", []))
        from .extract.calibration import load_calibration

        mapper1 = KeyframeFlowMapper(load_calibration(cal1_path))
        cfg1 = ExtractConfig(
            start_s=start_s,
            end_s=end_s,
            device=device,
            detector=detector,
            mapper=mapper1,
            home_attacks=home_attacks,
        )
        cam1_out = (out_root / "cam1_tracking") if dual else out_root

        def prog1(stage_name: str, i: int, n: int):
            base = 12 if dual else 15
            span = 36 if dual else 75
            frac = (i / max(1, n)) if n else 1.0
            update(stage=f"Cam 1 · {stage_name}", pct=min(92, round(base + span * frac)))

        clip1 = run_extract(Path(sess["cam1"]["path"]), cam1_out, cfg1, prog1)

        if dual:
            update(stage="Camera 2: validating calibration", pct=50)
            cal2_path = build_cal("cam2", payload.get("cam2_keyframes", []))
            mapper2 = KeyframeFlowMapper(load_calibration(cal2_path))
            cfg2 = ExtractConfig(
                start_s=start_s,
                end_s=end_s,
                device=device,
                detector=detector,
                mapper=mapper2,
                home_attacks=None,
            )
            cam2_out = out_root / "cam2_tracking"

            def prog2(stage_name: str, i: int, n: int):
                frac = (i / max(1, n)) if n else 1.0
                update(stage=f"Cam 2 · {stage_name}", pct=min(88, round(52 + 34 * frac)))

            clip2 = run_extract(Path(sess["cam2"]["path"]), cam2_out, cfg2, prog2)

            update(stage="Fusing Camera 1 + Camera 2 onto unified 105x68m pitch", pct=91)
            raw_off = payload.get("offset_s")
            manual_off = (
                float(raw_off)
                if raw_off is not None and str(raw_off).strip() != ""
                else None
            )
            fused, rep, extra = fuse_clips(
                clip1, clip2, offset_s=manual_off, auto_sync=(manual_off is None)
            )
            save_fused_clip(fused, rep, extra, out_root)

        update(stage="Computing SofaScore / FotMob Pro Analytics", pct=96)
        clips = discover_clips(state.build_dir)
        result_id = slug
        for cid, folder in clips.items():
            if folder.resolve() == out_root.resolve():
                result_id = cid
                break
        state.get_bundle(result_id, out_root)
        update(status="completed", stage="Complete", pct=100, result_clip=result_id)
    except Exception as exc:
        update(status="failed", stage="Error", error=str(exc))


def _run_auto_extract_job(state: StudioState, job_id: str, payload: dict) -> None:
    def update(**kwargs):
        with state.lock:
            state.jobs[job_id].update(kwargs)

    try:
        video_path_str = payload.get("video_path")
        session_id = payload.get("session_id")
        if video_path_str and Path(video_path_str).is_file():
            video_path = Path(video_path_str)
            default_title = video_path.stem
        elif session_id:
            with state.lock:
                sess = state.sessions.get(session_id)
            if not sess or "cam1" not in sess:
                raise ValueError("Upload a video or choose a local video file first")
            video_path = Path(sess["cam1"]["path"])
            default_title = sess.get("title") or video_path.stem
        else:
            raise ValueError("No video_path or session_id supplied")

        slug = _slugify(payload.get("title") or default_title)
        out_root = state.build_dir / slug
        start_s = float(payload.get("start_s") or 0.0)
        end_raw = str(payload.get("end_s") or "").strip()
        end_s = float(end_raw) if end_raw else None
        sample_fps = float(payload.get("sample_fps") or 5.0)
        home_name = (payload.get("home_name") or "Home").strip() or "Home"
        away_name = (payload.get("away_name") or "Away").strip() or "Away"
        home_attacks = payload.get("home_attacks") or None
        if home_attacks == "auto":
            home_attacks = None

        update(status="running", stage="Initializing OpenPitch SOTA 10-FPS GPU Engine...", pct=5)

        try:
            from .extract.sota_engine import extract_match_sota

            def prog_sota(stage_name: str, frac: float):
                update(stage=stage_name, pct=min(95, max(6, round(6 + 89 * frac))))

            extract_match_sota(
                video_path=video_path,
                out_dir=out_root,
                target_fps=10.0,
                output_fps=max(2.0, min(10.0, sample_fps)),
                start_s=start_s,
                end_s=end_s,
                home_name=home_name,
                away_name=away_name,
                home_attacks=home_attacks,
                progress_cb=prog_sota,
            )
        except Exception as sota_exc:
            from .extract.long_match import run_auto_long_extract

            update(stage=f"Fallback legacy extractor ({sota_exc})...", pct=8)

            def prog(stage_name: str, i: int, n: int):
                frac = (i / max(1, n)) if n else 1.0
                update(stage=stage_name, pct=min(94, max(8, round(8 + 86 * frac))))

            run_auto_long_extract(
                video=video_path,
                out_dir=out_root,
                start_s=start_s,
                end_s=end_s,
                sample_fps=sample_fps,
                home_name=home_name,
                away_name=away_name,
                home_attacks=home_attacks,
                progress=prog,
            )
        update(stage="Computing SofaScore / FotMob Pro Analytics...", pct=97)
        state.get_bundle(slug, out_root)
        update(status="completed", stage="Complete", pct=100, result_clip=slug)
    except Exception as exc:
        update(status="failed", stage="Error", error=str(exc))


def _run_export_mp4_job(state: StudioState, job_id: str, payload: dict) -> None:
    def update(**kwargs):
        with state.lock:
            state.jobs[job_id].update(kwargs)

    try:
        from .export import render_video
        from .renderer import RenderOptions

        cid = payload["clip_id"]
        clips = discover_clips(state.build_dir)
        if cid not in clips:
            raise ValueError(f"Unknown clip: {cid}")
        clip = load_clip(clips[cid])
        exports_dir = state.build_dir / "exports"
        exports_dir.mkdir(parents=True, exist_ok=True)
        out_mp4 = exports_dir / f"{_slugify(cid)}.mp4"

        opts = RenderOptions(
            width=1920,
            height=1080,
            trails=True,
            shape=bool(payload.get("shape", False)),
            control=bool(payload.get("control", True)),
            lines=bool(payload.get("lines", True)),
            labels="speed",
        )
        update(status="running", stage="Encoding 1080p H.264 Tactical MP4...", pct=5)

        def prog(i: int, total: int):
            update(
                stage=f"Encoding 1080p MP4 ({i}/{total} frames)",
                pct=min(99, round(5 + 94 * (i / max(1, total)))),
            )

        render_video(clip, out_mp4, opts, progress=prog)
        update(
            status="completed",
            stage="MP4 Export Complete",
            pct=100,
            output_path=str(out_mp4.resolve()),
        )
    except Exception as exc:
        update(status="failed", stage="Error", error=str(exc))


PWA_ICON_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256">
  <rect width="256" height="256" rx="56" fill="#171c1f"/>
  <rect x="24" y="42" width="208" height="172" rx="16" fill="#203b27" stroke="#46c252" stroke-width="6"/>
  <line x1="128" y1="42" x2="128" y2="214" stroke="rgba(255,255,255,0.55)" stroke-width="4"/>
  <circle cx="128" cy="128" r="34" fill="none" stroke="rgba(255,255,255,0.55)" stroke-width="4"/>
  <line x1="74" y1="154" x2="128" y2="104" stroke="#7a84ff" stroke-width="6" stroke-linecap="round"/>
  <line x1="128" y1="104" x2="184" y2="124" stroke="#46c252" stroke-width="6" stroke-linecap="round"/>
  <circle cx="74" cy="154" r="13" fill="#7a84ff" stroke="#fff" stroke-width="3"/>
  <circle cx="128" cy="104" r="13" fill="#46c252" stroke="#fff" stroke-width="3"/>
  <circle cx="184" cy="124" r="13" fill="#46c252" stroke="#fff" stroke-width="3"/>
</svg>
"""

PWA_MANIFEST = {
    "name": "OpenPitch — SofaScore & Veo Coach",
    "short_name": "OpenPitch",
    "description": "1:1 SofaScore Match Center, Veo Tactical Analysebrett, Opponent Scouting & AI Head Coach",
    "start_url": "./",
    "display": "standalone",
    "background_color": "#000000",
    "theme_color": "#171c1f",
    "icons": [
        {
            "src": "icon.svg",
            "sizes": "any",
            "type": "image/svg+xml",
            "purpose": "any maskable",
        }
    ],
}


def _make_handler(state: StudioState):
    ui_path = Path(__file__).with_name("studio_ui.html")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return  # Keep terminal output clean

        def _send_bytes(self, raw: bytes, content_type: str, status: int = 200, cache: str = "no-store") -> None:
            accept_enc = self.headers.get("Accept-Encoding", "")
            use_gzip = "gzip" in accept_enc and len(raw) >= 1024
            payload = gzip.compress(raw, compresslevel=5) if use_gzip else raw
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            if use_gzip:
                self.send_header("Content-Encoding", "gzip")
                self.send_header("Vary", "Accept-Encoding")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", cache)
            self.end_headers()
            try:
                self.wfile.write(payload)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                pass

        def _send_json(self, data: object, status: int = 200) -> None:
            raw = json.dumps(data, allow_nan=False, separators=(",", ":")).encode("utf-8")
            self._send_bytes(raw, "application/json; charset=utf-8", status=status)

        def _read_json(self) -> dict:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(body.decode("utf-8"))

        def _serve_video_file(self, path: Path) -> None:
            if not path.is_file():
                self.send_error(HTTPStatus.NOT_FOUND, "Video file not found")
                return
            size = path.stat().st_size
            mime = mimetypes.guess_type(str(path))[0] or "video/mp4"
            range_hdr = self.headers.get("Range")
            start, end = 0, size - 1
            status = HTTPStatus.OK
            if range_hdr and range_hdr.startswith("bytes="):
                m = re.match(r"bytes=(\d*)-(\d*)", range_hdr)
                if m:
                    if m.group(1):
                        start = int(m.group(1))
                    if m.group(2):
                        end = min(size - 1, int(m.group(2)))
                    if start <= end < size:
                        status = HTTPStatus.PARTIAL_CONTENT
            length = end - start + 1
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(length))
            if status == HTTPStatus.PARTIAL_CONTENT:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            with path.open("rb") as fh:
                fh.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = fh.read(min(65536, remaining))
                    if not chunk:
                        break
                    try:
                        self.wfile.write(chunk)
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                        break
                    remaining -= len(chunk)

        def do_GET(self):
            parsed = urlparse(self.path)
            route = parsed.path

            if route in ("/", "/index.html"):
                html = ui_path.read_text(encoding="utf-8").encode("utf-8")
                self._send_bytes(html, "text/html; charset=utf-8")
                return

            if route == "/manifest.json":
                self._send_json(PWA_MANIFEST)
                return

            if route == "/icon.svg":
                self._send_bytes(PWA_ICON_SVG.encode("utf-8"), "image/svg+xml; charset=utf-8", cache="public, max-age=3600")
                return

            if route == "/api/landmarks":
                from .extract.pitch_model import landmarks

                table = landmarks(105.0, 68.0)
                # Deduplicatefar/top aliases for cleaner UI picker while keeping canonical keys.
                canonical = {
                    k: [round(v[0], 3), round(v[1], 3)]
                    for k, v in table.items()
                    if not k.endswith(("_top", "_bottom"))
                    or "area" in k
                    or "circle" in k
                }
                self._send_json({"pitch_length": 105.0, "pitch_width": 68.0, "landmarks": canonical})
                return

            if route == "/api/clips":
                clips = discover_clips(state.build_dir)
                items = []
                for cid, folder in clips.items():
                    # Hide intermediate cam1_tracking/cam2_tracking sub-bundles if parent is a fused dual-cam clip.
                    if cid.endswith(("__cam1_tracking", "__cam2_tracking")):
                        continue
                    try:
                        meta_raw = json.loads((folder / "match.json").read_text(encoding="utf-8"))
                        mc = load_multicam_meta(folder)
                        mode = (
                            "dual_camera"
                            if mc
                            else (
                                "single_camera"
                                if meta_raw.get("source_video")
                                else "full_pitch_tracking"
                            )
                        )
                        fps = float(meta_raw.get("fps", 25.0))
                        nf = int(meta_raw.get("n_frames", 0))
                        items.append(
                            {
                                "id": cid,
                                "title": cid.replace("__", " / ").replace("_", " ").replace("-", " ").title(),
                                "source": meta_raw.get("source", ""),
                                "camera_mode": mode,
                                "duration_s": round(nf / fps, 1) if fps > 0 else 0.0,
                                "home": meta_raw.get("home", {}),
                                "away": meta_raw.get("away", {}),
                            }
                        )
                    except Exception:
                        continue
                # Prioritize full / 30-min matches and dual-camera clips at the top of the library
                items.sort(
                    key=lambda c: (
                        -(1 if c["duration_s"] >= 300 else 0),
                        -(1 if c["camera_mode"] == "dual_camera" else 0),
                        -c["duration_s"],
                    )
                )
                self._send_json({"clips": items})
                return

            m_bundle = re.fullmatch(r"/api/clips/([^/]+)/bundle", route)
            if m_bundle:
                cid = unquote(m_bundle.group(1))
                clips = discover_clips(state.build_dir)
                if cid not in clips:
                    self._send_json({"error": f"Unknown clip: {cid}"}, 404)
                    return
                try:
                    bundle = state.get_bundle(cid, clips[cid])
                    self._send_json(bundle)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, 500)
                return

            m_vid = re.fullmatch(r"/api/clips/([^/]+)/video([12]?)", route)
            if m_vid:
                cid = unquote(m_vid.group(1))
                which = m_vid.group(2) or "1"
                clips = discover_clips(state.build_dir)
                if cid not in clips:
                    self.send_error(HTTPStatus.NOT_FOUND, "Clip not found")
                    return
                folder = clips[cid]
                if which == "2":
                    mc = load_multicam_meta(folder)
                    vpath = Path(mc["cam2_source_video"]) if mc and mc.get("cam2_source_video") else None
                else:
                    meta_raw = json.loads((folder / "match.json").read_text(encoding="utf-8"))
                    vpath = Path(meta_raw["source_video"]) if meta_raw.get("source_video") else None
                if vpath is None:
                    self.send_error(HTTPStatus.NOT_FOUND, "No source video linked")
                    return
                self._serve_video_file(vpath)
                return

            m_job = re.fullmatch(r"/api/jobs/([^/]+)", route)
            if m_job:
                jid = unquote(m_job.group(1))
                with state.lock:
                    job = state.jobs.get(jid)
                if not job:
                    self._send_json({"error": "Job not found"}, 404)
                    return
                self._send_json(job)
                return

            self.send_error(HTTPStatus.NOT_FOUND, "Not found")

        def do_POST(self):
            parsed = urlparse(self.path)
            route = parsed.path
            qs = parse_qs(parsed.query)

            m_notes = re.fullmatch(r"/api/clips/([^/]+)/annotations", route)
            if m_notes:
                cid = unquote(m_notes.group(1))
                clips = discover_clips(state.build_dir)
                if cid not in clips:
                    self._send_json({"error": f"Unknown clip: {cid}"}, 404)
                    return
                try:
                    body = self._read_json()
                    folder = clips[cid]
                    notes = _load_coach_notes(folder)
                    action = body.get("action", "add")
                    if action == "delete":
                        note_id = str(body.get("id", ""))
                        notes = [n for n in notes if str(n.get("id")) != note_id]
                    elif action == "replace" and isinstance(body.get("notes"), list):
                        notes = body["notes"][:100]
                    else:
                        entry = {
                            "id": str(body.get("id") or uuid.uuid4().hex[:8]),
                            "frame": int(body.get("frame", 0)),
                            "t_s": round(float(body.get("t_s", 0.0)), 2),
                            "title": str(body.get("title") or "Tactical Freeze-Frame").strip()[:120],
                            "note": str(body.get("note") or "").strip()[:600],
                            "tag": str(body.get("tag") or "tactic").strip()[:32],
                            "shapes": body.get("shapes") if isinstance(body.get("shapes"), list) else [],
                            "overrides": body.get("overrides") if isinstance(body.get("overrides"), dict) else {},
                        }
                        notes = [n for n in notes if str(n.get("id")) != entry["id"]]
                        notes.append(entry)
                        notes.sort(key=lambda x: float(x.get("t_s", 0.0)))
                    (folder / "coach_notes.json").write_text(
                        json.dumps(notes, indent=2) + "\n", encoding="utf-8"
                    )
                    bundle = state.get_bundle(cid, folder)
                    self._send_json({"ok": True, "coach_notes": notes, "bundle": bundle})
                except Exception as exc:
                    self._send_json({"error": str(exc)}, 400)
                return

            m_roster = re.fullmatch(r"/api/clips/([^/]+)/roster", route)
            if m_roster:
                cid = unquote(m_roster.group(1))
                clips = discover_clips(state.build_dir)
                if cid not in clips:
                    self._send_json({"error": f"Unknown clip: {cid}"}, 404)
                    return
                try:
                    body = self._read_json()
                    folder = clips[cid]
                    existing = _load_club_roster(folder)
                    for k in ("home_name", "away_name", "home_colour", "away_colour"):
                        if k in body and body[k]:
                            existing[k] = str(body[k]).strip()
                    if isinstance(body.get("players"), dict):
                        p_map = existing.setdefault("players", {})
                        for tid_str, p_info in body["players"].items():
                            if isinstance(p_info, dict):
                                cur_p = p_map.setdefault(str(tid_str), {})
                                for pk in ("name", "number", "position"):
                                    if pk in p_info:
                                        cur_p[pk] = str(p_info[pk]).strip()
                    (folder / "club_roster.json").write_text(
                        json.dumps(existing, indent=2) + "\n", encoding="utf-8"
                    )
                    bundle = state.get_bundle(cid, folder)
                    self._send_json({"ok": True, "roster": existing, "bundle": bundle})
                except Exception as exc:
                    self._send_json({"error": str(exc)}, 400)
                return

            if route == "/api/upload/file":
                # Raw streaming upload: /api/upload/file?session_id=...&slot=cam1&filename=...&start_s=0&end_s=15
                session_id = (qs.get("session_id") or [uuid.uuid4().hex[:12]])[0]
                slot = (qs.get("slot") or ["cam1"])[0]
                if slot not in ("cam1", "cam2"):
                    self._send_json({"error": "slot must be cam1 or cam2"}, 400)
                    return
                orig_name = Path((qs.get("filename") or [f"{slot}.mp4"])[0]).name
                suffix = Path(orig_name).suffix or ".mp4"
                title = (qs.get("title") or [Path(orig_name).stem])[0]
                start_s = float((qs.get("start_s") or ["0"])[0] or 0.0)
                end_raw = (qs.get("end_s") or [""])[0].strip()
                end_s = float(end_raw) if end_raw else None
                every_s = float((qs.get("every_s") or ["4.0"])[0] or 4.0)

                sess_dir = state.uploads_dir / _slugify(session_id)
                sess_dir.mkdir(parents=True, exist_ok=True)
                dest = sess_dir / f"{slot}{suffix}"
                length = int(self.headers.get("Content-Length", "0"))
                remaining = length
                with dest.open("wb") as fh:
                    while remaining > 0:
                        chunk = self.rfile.read(min(131072, remaining))
                        if not chunk:
                            break
                        fh.write(chunk)
                        remaining -= len(chunk)

                try:
                    preview = _extract_keyframes_preview(dest, start_s, end_s, every_s)
                except Exception as exc:
                    dest.unlink(missing_ok=True)
                    self._send_json({"error": f"Failed to decode video ({orig_name}): {exc}"}, 400)
                    return

                with state.lock:
                    sess = state.sessions.setdefault(
                        session_id,
                        {
                            "session_id": session_id,
                            "title": title,
                            "start_s": start_s,
                            "end_s": end_s,
                        },
                    )
                    sess["title"] = title
                    sess["start_s"] = start_s
                    sess["end_s"] = end_s
                    sess[slot] = {
                        "path": str(dest.resolve()),
                        "filename": orig_name,
                        **preview,
                    }

                self._send_json(
                    {
                        "session_id": session_id,
                        "slot": slot,
                        "filename": orig_name,
                        **preview,
                    }
                )
                return

            if route == "/api/calibrate/check":
                try:
                    body = self._read_json()
                    res = preview_homography_fit(
                        body.get("points", {}),
                        int(body.get("width", 1920)),
                        int(body.get("height", 1080)),
                    )
                    self._send_json(res)
                except Exception as exc:
                    self._send_json({"valid": False, "reason": str(exc)}, 400)
                return

            if route == "/api/jobs/extract":
                try:
                    body = self._read_json()
                    job_id = uuid.uuid4().hex[:10]
                    with state.lock:
                        state.jobs[job_id] = {
                            "job_id": job_id,
                            "status": "queued",
                            "stage": "Starting extraction pipeline...",
                            "pct": 2,
                            "error": None,
                            "result_clip": None,
                        }
                    t = threading.Thread(
                        target=_run_extraction_job,
                        args=(state, job_id, body),
                        daemon=True,
                    )
                    t.start()
                    self._send_json({"job_id": job_id})
                except Exception as exc:
                    self._send_json({"error": str(exc)}, 400)
                return

            if route == "/api/jobs/auto-extract":
                try:
                    body = self._read_json()
                    job_id = uuid.uuid4().hex[:10]
                    with state.lock:
                        state.jobs[job_id] = {
                            "job_id": job_id,
                            "status": "queued",
                            "stage": "Starting 1-Click Auto-Extract...",
                            "pct": 2,
                            "error": None,
                            "result_clip": None,
                        }
                    threading.Thread(
                        target=_run_auto_extract_job,
                        args=(state, job_id, body),
                        daemon=True,
                    ).start()
                    self._send_json({"job_id": job_id})
                except Exception as exc:
                    self._send_json({"error": str(exc)}, 400)
                return

            if route == "/api/jobs/export-mp4":
                try:
                    body = self._read_json()
                    job_id = uuid.uuid4().hex[:10]
                    with state.lock:
                        state.jobs[job_id] = {
                            "job_id": job_id,
                            "status": "queued",
                            "stage": "Preparing 1080p MP4 encoder...",
                            "pct": 2,
                            "error": None,
                            "output_path": None,
                        }
                    threading.Thread(
                        target=_run_export_mp4_job,
                        args=(state, job_id, body),
                        daemon=True,
                    ).start()
                    self._send_json({"job_id": job_id})
                except Exception as exc:
                    self._send_json({"error": str(exc)}, 400)
                return

            if route == "/api/desktop/export-report":
                try:
                    body = self._read_json()
                    cid = body["clip_id"]
                    clips = discover_clips(state.build_dir)
                    if cid not in clips:
                        self._send_json({"error": "Unknown clip"}, 404)
                        return
                    exports_dir = state.build_dir / "exports"
                    exports_dir.mkdir(parents=True, exist_ok=True)
                    out_html = exports_dir / f"{_slugify(cid)}_match_report.html"
                    export_static_report(clips[cid], out_html, title=f"OpenPitch Report · {cid}")
                    self._send_json({"output_path": str(out_html.resolve())})
                except Exception as exc:
                    self._send_json({"error": str(exc)}, 400)
                return

            if route == "/api/desktop/reveal":
                try:
                    import subprocess, sys

                    body = self._read_json()
                    target = Path(body.get("path") or state.build_dir)
                    if not target.exists():
                        target = state.build_dir
                    if sys.platform == "win32":
                        if target.is_file():
                            subprocess.Popen(["explorer.exe", f"/select,{target.resolve()}"])
                        else:
                            os.startfile(str(target.resolve()))
                    self._send_json({"ok": True, "path": str(target.resolve())})
                except Exception as exc:
                    self._send_json({"error": str(exc)}, 400)
                return

            if route == "/api/desktop/open-pygame":
                try:
                    import subprocess, sys

                    body = self._read_json()
                    cid = body["clip_id"]
                    clips = discover_clips(state.build_dir)
                    if cid not in clips:
                        self._send_json({"error": "Unknown clip"}, 404)
                        return
                    subprocess.Popen(
                        [
                            sys.executable,
                            "-m",
                            "pitch_replay.cli",
                            "view",
                            str(clips[cid]),
                            "--control",
                            "--lines",
                            "--labels",
                            "speed",
                        ]
                    )
                    self._send_json({"ok": True})
                except Exception as exc:
                    self._send_json({"error": str(exc)}, 400)
                return

            self.send_error(HTTPStatus.NOT_FOUND, "Not found")

    return Handler


def run_studio(
    build_dir: Path = Path("build"),
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
) -> None:
    state = StudioState(build_dir)
    server = ThreadingHTTPServer((host, port), _make_handler(state))
    url = f"http://{host}:{server.server_port}"
    print(f"OpenPitch Match Center Studio running at {url}", flush=True)
    print(f"Clips directory: {state.build_dir}", flush=True)
    if open_browser and not os.environ.get("CI"):
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
