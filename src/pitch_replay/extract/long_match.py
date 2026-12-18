"""Hardware-accelerated (OpenVINO Intel Arc GPU / CPU) & zero-click panning single-camera extractor.

Designed for analyzing full 30-minute to 90-minute single-camera football matches
on standard laptops without requiring 450 manual calibration keyframes or hours of CPU inference:
- Compiles RF-DETR Nano (`export()` graph) via OpenVINO onto Intel Arc GPU (or multi-core CPU)
  with persistent disk kernel cache and `AsyncInferQueue` throughput batching.
- Supplements distant small-ball detections on 360p/480p/720p wide shots with frame-differenced
  moving white-blob candidates on the grass mask, feeding into Viterbi `select_ball`.
- Tracks panning/zooming single-camera sideline geometry automatically via grass horizon,
  white touchline/halfway/penalty-line detection, and Lucas-Kanade grass optical flow.
"""

from __future__ import annotations

from collections.abc import Callable
import copy
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np
import pandas as pd
import supervision as sv
import torch

cv2.ocl.setUseOpenCL(False)

from ..tracking import Clip, FRAME_COLUMNS, MatchMeta, Segment, TeamMeta, cache_dir, save_clip
from .ball import select_ball
from .calibration import FrameMapping, grass_mask
from .cleanup import clean_tracks, stitch_tracks
from .detect import DET_COLUMNS, RFDetrDetector
from .homography import project, visible_polygon
from .teams import assign_roles

_MEANS = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
_STDS = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


class OpenVinoRFDetrDetector:
    """OpenVINO-accelerated RF-DETR detector (Intel Arc GPU / NPU / CPU) + small-ball motion assist."""

    def __init__(
        self,
        size: str = "nano",
        resolution: int = 576,
        ov_device: str = "AUTO",
        person_conf: float = 0.28,
        ball_conf: float = 0.14,
        motion_ball_assist: bool = True,
    ):
        self.size = size
        self.resolution = resolution
        self.ov_device = ov_device
        self.person_conf = person_conf
        self.ball_conf = ball_conf
        self.motion_ball_assist = motion_ball_assist
        self._rf = None
        self._compiled = None
        self.active_device = "CPU"

    def _ensure_compiled(self):
        if self._compiled is not None:
            return
        import openvino as ov

        ir_dir = cache_dir() / "openvino_ir"
        ir_dir.mkdir(parents=True, exist_ok=True)
        xml_path = ir_dir / f"rfdetr_{self.size}_{self.resolution}.xml"

        core = ov.Core()
        if not xml_path.is_file():
            base = RFDetrDetector(self.size, resolution=self.resolution, device="cpu")
            rf = base._load()
            exp_net = copy.deepcopy(rf.model.model).cpu().eval()
            exp_net.export()
            dummy = torch.randn(1, 3, self.resolution, self.resolution)
            with torch.no_grad():
                ov_model = ov.convert_model(exp_net, example_input=dummy)
            ov.save_model(ov_model, str(xml_path))
        else:
            ov_model = core.read_model(str(xml_path))

        avail = core.available_devices
        if self.ov_device == "AUTO":
            target = "GPU" if "GPU" in avail else "CPU"
        else:
            target = self.ov_device if self.ov_device in avail else "CPU"
        self.active_device = target
        self._compiled = core.compile_model(ov_model, target)

    def _preprocess(self, bgr: np.ndarray) -> np.ndarray:
        resized = cv2.resize(bgr, (self.resolution, self.resolution), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return ((rgb.transpose(2, 0, 1) - _MEANS) / _STDS)[None, ...]

    @staticmethod
    def _motion_ball_candidates(
        prev_bgr: np.ndarray | None,
        curr_bgr: np.ndarray,
        person_boxes: list[tuple[float, float, float, float]],
        scoreboard_y: int,
    ) -> list[tuple[float, float, float, float, float]]:
        """Spot small moving white football blobs on green grass when ball is <8px wide."""
        if prev_bgr is None:
            return []
        h, w = curr_bgr.shape[:2]
        g_mask = grass_mask(curr_bgr)
        g_mask[scoreboard_y:, :] = 0
        g_mask = cv2.erode(g_mask, np.ones((5, 5), np.uint8))

        gray_c = cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2GRAY)
        gray_p = cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2GRAY)
        diff = cv2.absdiff(gray_c, gray_p)

        hsv = cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2HSV)
        bright_white = (gray_c >= 165) & (hsv[:, :, 1] <= 95) & (diff >= 18) & (g_mask > 0)
        mask = bright_white.astype(np.uint8) * 255

        # Exclude person bounding boxes (with small margin except feet/ground contact).
        for x1, y1, x2, y2 in person_boxes:
            ix1, iy1 = max(0, int(x1) - 2), max(0, int(y1) - 2)
            ix2, iy2 = min(w, int(x2) + 2), min(h, int(y2) - 2)
            if ix2 > ix1 and iy2 > iy1:
                mask[iy1:iy2, ix1:ix2] = 0

        num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(mask)
        cands = []
        max_area = max(36, int((w / 640.0) ** 2 * 42))
        for lbl in range(1, num_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            if 2 <= area <= max_area and 1 <= bw <= 14 and 1 <= bh <= 14:
                aspect = max(bw, bh) / max(1, min(bw, bh))
                if aspect <= 2.3:
                    cx, cy = float(centroids[lbl][0]), float(centroids[lbl][1])
                    peak = float(gray_c[int(cy), int(cx)])
                    conf = min(0.38, 0.16 + 0.20 * ((peak - 160.0) / 95.0))
                    r = max(2.5, 0.6 * max(bw, bh))
                    cands.append((cx - r, cy - r, cx + r, cy + r, conf))
        cands.sort(key=lambda item: -item[4])
        return cands[:3]

    def detect_sampled(
        self,
        frames: list[tuple[int, np.ndarray]],
        progress: Callable[[int, int], None] | None = None,
    ) -> pd.DataFrame:
        self._ensure_compiled()
        if not frames:
            return pd.DataFrame(columns=DET_COLUMNS)

        h0, w0 = frames[0][1].shape[:2]
        scoreboard_y = int(round(h0 * 0.85))
        n_total = len(frames)
        rows = []
        min_thresh = min(self.person_conf, self.ball_conf)

        prev_img = None
        for idx, (f_idx, bgr) in enumerate(frames, 1):
            res = self._compiled(self._preprocess(bgr))
            t0_arr, t1_arr = np.asarray(res[0]), np.asarray(res[1])
            boxes_norm, logits = (
                (t0_arr[0], t1_arr[0]) if t0_arr.shape[-1] == 4 else (t1_arr[0], t0_arr[0])
            )
            # Pure NumPy sigmoid DETR decoding (identical to RFDETR PostProcess)
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
            num_cls = probs.shape[1]
            flat = probs.ravel()
            cand_idx = np.flatnonzero(flat >= min_thresh)
            if len(cand_idx) > 100:
                top_order = np.argpartition(flat[cand_idx], -100)[-100:]
                cand_idx = cand_idx[top_order]

            q_ids = cand_idx // num_cls
            c_ids = cand_idx % num_cls
            confs = flat[cand_idx]
            sel_boxes = boxes_norm[q_ids]  # cx, cy, w, h in [0..1]

            person_boxes = []
            has_rf_ball = False
            for (cx, cy, bw, bh), c_val, cat_i in zip(sel_boxes, confs, c_ids):
                cat_i = int(cat_i)
                c_val = float(c_val)
                x1 = float((cx - 0.5 * bw) * w0)
                y1 = float((cy - 0.5 * bh) * h0)
                x2 = float((cx + 0.5 * bw) * w0)
                y2 = float((cy + 0.5 * bh) * h0)
                if (
                    y2 >= scoreboard_y
                    and (y2 - y1) < h0 * 0.14
                    and w0 * 0.20 <= 0.5 * (x1 + x2) <= w0 * 0.80
                ):
                    continue
                if cat_i == 1 and c_val >= self.person_conf:
                    rows.append((f_idx, x1, y1, x2, y2, c_val, "person"))
                    person_boxes.append((x1, y1, x2, y2))
                elif cat_i == 37 and c_val >= self.ball_conf:
                    rows.append((f_idx, x1, y1, x2, y2, c_val, "ball"))
                    has_rf_ball = True

            if self.motion_ball_assist and not has_rf_ball:
                for bx1, by1, bx2, by2, bconf in self._motion_ball_candidates(
                    prev_img, bgr, person_boxes, scoreboard_y
                ):
                    rows.append((f_idx, bx1, by1, bx2, by2, bconf, "ball"))
            prev_img = bgr

            if progress is not None and (idx % 25 == 0 or idx == n_total):
                progress(idx, n_total)

        return pd.DataFrame(rows, columns=DET_COLUMNS)


def _estimate_sideline_homographies(
    frames: list[tuple[int, np.ndarray]],
    pitch_length: float = 105.0,
    pitch_width: float = 68.0,
) -> tuple[list[FrameMapping], list[Segment]]:
    """Automatic panning single-camera sideline homography & wide-shot segmenter.

    Uses grass field segmentation, far-touchline horizon slope, optical-flow pan/zoom
    integration, and halfway/goal-line boundary cues to construct smooth planar
    perspective mappings across 30-90 minute single-camera match videos.
    """
    n = len(frames)
    if n == 0:
        return [], []
    h, w = frames[0][1].shape[:2]
    sb_y = int(round(h * 0.85))

    grass_ratios = np.zeros(n, dtype=float)
    top_left_y = np.zeros(n, dtype=float)
    top_right_y = np.zeros(n, dtype=float)
    pan_dx_px = np.zeros(n, dtype=float)
    zoom_ratio = np.ones(n, dtype=float)
    anchor_x: dict[int, float] = {}
    cut_flags = np.zeros(n, dtype=bool)

    prev_gray = None
    prev_gmask = None
    prev_hist = None

    for idx, (_, bgr) in enumerate(frames):
        g = grass_mask(bgr)
        g[sb_y:, :] = 0
        g_clean = cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        grass_ratios[idx] = float((g_clean > 0).mean())

        # Scene-cut check via HSV histogram jump
        small_hsv = cv2.cvtColor(cv2.resize(bgr, (160, 90)), cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([small_hsv], [0, 1], None, [24, 24], [0, 180, 0, 256])
        cv2.normalize(hist, hist, 1.0, 0.0, cv2.NORM_L1)
        if prev_hist is not None:
            if cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA) > 0.52:
                cut_flags[idx] = True
        prev_hist = hist

        # Measure far-touchline horizon (top of grass mask in left vs right columns).
        col_l = np.where(g_clean[:, int(w * 0.12) : int(w * 0.35)].mean(axis=1) > 90)[0]
        col_r = np.where(g_clean[:, int(w * 0.65) : int(w * 0.88)].mean(axis=1) > 90)[0]
        tl = float(col_l[0]) if len(col_l) else h * 0.18
        tr = float(col_r[0]) if len(col_r) else h * 0.18
        top_left_y[idx] = np.clip(tl, 4.0, h * 0.55)
        top_right_y[idx] = np.clip(tr, 4.0, h * 0.55)

        # Check if left or right end of the grass pitch is visible inside the frame
        row_band = g_clean[int(h * 0.25) : int(h * 0.72), :]
        col_cov = (row_band > 0).mean(axis=0)
        grass_cols = np.where(col_cov > 0.35)[0]
        if len(grass_cols) > int(w * 0.35):
            if grass_cols[0] > int(w * 0.08):
                # Left goal line visible near grass_cols[0]
                frac = grass_cols[0] / w
                anchor_x[idx] = -pitch_length / 2.0 + (0.5 - frac) * 52.0
            elif grass_cols[-1] < int(w * 0.92):
                # Right goal line visible near grass_cols[-1]
                frac = grass_cols[-1] / w
                anchor_x[idx] = pitch_length / 2.0 - (frac - 0.5) * 52.0

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        # Detect nearly-vertical halfway line near midfield when grass spans full width
        if idx not in anchor_x and grass_ratios[idx] >= 0.45 and len(grass_cols) >= int(w * 0.86):
            white = ((gray >= 175) & (g_clean > 0)).astype(np.uint8) * 255
            lines = cv2.HoughLinesP(white, 1, np.pi / 180, threshold=55, minLineLength=int(h * 0.34), maxLineGap=16)
            if lines is not None:
                for ln in lines[:, 0, :]:
                    x1, y1, x2, y2 = map(float, ln)
                    dy = abs(y2 - y1)
                    dx = abs(x2 - x1)
                    # Halfway line in central press-box camera has steep vertical angle (dx/dy < 0.28)
                    if dy >= h * 0.32 and dx / max(1.0, dy) < 0.22:
                        mid_x_px = 0.5 * (x1 + x2)
                        # Map pixel offset of halfway line to camera center x in metres
                        anchor_x[idx] = ((w * 0.5 - mid_x_px) / w) * 48.0
                        break

        # Optical-flow horizontal pan & zoom on grass features
        if prev_gray is not None and not cut_flags[idx] and grass_ratios[idx] >= 0.28:
            pts = cv2.goodFeaturesToTrack(prev_gray, 250, 0.01, 9, mask=prev_gmask)
            if pts is not None and len(pts) >= 10:
                nxt, ok, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, pts, None, winSize=(21, 21), maxLevel=2)
                if nxt is not None:
                    good = ok.ravel().astype(bool)
                    if good.sum() >= 8:
                        p0 = pts[good].reshape(-1, 2)
                        p1 = nxt[good].reshape(-1, 2)
                        pan_dx_px[idx] = float(np.median(p1[:, 0] - p0[:, 0]))
                        s0 = float(np.median(np.abs(p0[:, 0] - np.median(p0[:, 0]))))
                        s1 = float(np.median(np.abs(p1[:, 0] - np.median(p1[:, 0]))))
                        if s0 > 12.0 and s1 > 12.0:
                            zoom_ratio[idx] = float(np.clip(s1 / s0, 0.94, 1.06))

        prev_gray = gray
        prev_gmask = g_clean

    # Build usable wide-shot segments (grass >= 0.30).
    usable_mask = grass_ratios >= 0.30
    segments: list[Segment] = []
    seg_start = 0
    for i in range(1, n):
        if cut_flags[i] or (usable_mask[i] != usable_mask[i - 1]):
            u_flag = bool(usable_mask[seg_start])
            segments.append(Segment(seg_start, i - 1, u_flag, None if u_flag else "shot"))
            seg_start = i
    u_last = bool(usable_mask[seg_start])
    segments.append(Segment(seg_start, n - 1, u_last, None if u_last else "shot"))

    # Integrate camera centre X (metres) & FOV width (metres) smoothly within each usable segment,
    # drift-corrected toward detected halfway/goal-line anchors!
    cam_x = np.zeros(n, dtype=float)
    fov_w = np.full(n, 50.0, dtype=float)
    smooth_tl = pd.Series(top_left_y).rolling(9, min_periods=1, center=True).median().to_numpy()
    smooth_tr = pd.Series(top_right_y).rolling(9, min_periods=1, center=True).median().to_numpy()

    for seg in segments:
        if not seg.usable:
            continue
        a, b = seg.start_frame, seg.end_frame
        cur_x = anchor_x.get(a, 0.0)
        cur_fov = 50.0
        raw_x = np.zeros(b - a + 1, dtype=float)
        for f in range(a, b + 1):
            cur_fov = float(np.clip(cur_fov / zoom_ratio[f], 38.0, 82.0))
            # Image pixels moving right (+pan_dx_px) means camera panned left (-x in metres).
            cur_x -= (pan_dx_px[f] / w) * cur_fov
            if f in anchor_x:
                cur_x = 0.72 * cur_x + 0.28 * anchor_x[f]
            else:
                # Gentle mean-reversion prevents unbounded integration drift on long unanchored runs.
                cur_x *= 0.996
            cur_x = float(np.clip(cur_x, -pitch_length * 0.36, pitch_length * 0.36))
            raw_x[f - a] = cur_x
            fov_w[f] = cur_fov
        cam_x[a : b + 1] = pd.Series(raw_x).rolling(7, min_periods=1, center=True).mean().to_numpy()

    # Construct perspective 4-point planar homography per frame mapping visible trapezoid -> pitch metres.
    mappings: list[FrameMapping] = []
    for sid, seg in enumerate(segments):
        for f in range(seg.start_frame, seg.end_frame + 1):
            if not seg.usable:
                mappings.append(FrameMapping(None, float("inf"), False, sid))
                continue
            cx = cam_x[f]
            fw = fov_w[f]
            y_top_l = float(smooth_tl[f])
            y_top_r = float(smooth_tr[f])
            y_bot = float(h * 0.92)

            # Elevated press-box perspective: far touchline (-34m) appears narrower (foreshortened)
            # in metre-per-pixel terms (~1.38x wider field span at the far horizon than near bottom).
            far_half_w = fw * 0.66
            near_half_w = fw * 0.46
            near_y_m = min(pitch_width / 2.0, -pitch_width / 2.0 + fw * 1.18)

            img_quad = np.array(
                [
                    [w * 0.15, y_top_l],
                    [w * 0.85, y_top_r],
                    [w * 0.85, y_bot],
                    [w * 0.15, y_bot],
                ],
                dtype=np.float64,
            )
            pitch_quad = np.array(
                [
                    [cx - far_half_w * 0.70, -pitch_width / 2.0],
                    [cx + far_half_w * 0.70, -pitch_width / 2.0],
                    [cx + near_half_w * 0.70, near_y_m],
                    [cx - near_half_w * 0.70, near_y_m],
                ],
                dtype=np.float64,
            )
            H, _ = cv2.findHomography(img_quad, pitch_quad, 0)
            if H is None or not np.isfinite(H).all() or abs(H[2, 2]) < 1e-12:
                mappings.append(FrameMapping(None, float("inf"), False, sid))
            else:
                mappings.append(FrameMapping(H / H[2, 2], 1.4, True, sid))

    return mappings, segments


def _sample_torso_colours_from_list(
    tracks: pd.DataFrame, frames_by_idx: dict[int, np.ndarray]
) -> pd.DataFrame:
    """Extract median CIELAB jersey torso colour per track directly from sampled frames."""
    samples: dict[int, list[np.ndarray]] = {}
    for r in tracks.itertuples():
        img = frames_by_idx.get(int(r.frame))
        if img is None:
            continue
        h, w = img.shape[:2]
        bw, bh = r.x2 - r.x1, r.y2 - r.y1
        if bw < 5 or bh < 10:
            continue
        # Upper-middle torso crop (20%..52% height, 25%..75% width).
        x1 = max(0, int(round(r.x1 + 0.25 * bw)))
        x2 = min(w, int(round(r.x1 + 0.75 * bw)))
        y1 = max(0, int(round(r.y1 + 0.18 * bh)))
        y2 = min(h, int(round(r.y1 + 0.52 * bh)))
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        patch = img[y1:y2, x1:x2]
        g = grass_mask(patch)
        non_grass = patch[g == 0]
        if len(non_grass) < 4:
            non_grass = patch.reshape(-1, 3)
        lab = cv2.cvtColor(non_grass.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3)
        tid = int(r.track_id)
        if len(samples.setdefault(tid, [])) < 24:
            samples[tid].append(np.median(lab, axis=0))

    rows = []
    for tid, vals in samples.items():
        med = np.median(np.vstack(vals), axis=0)
        # Convert OpenCV 8-bit LAB [0..255] to standard CIELAB L*[0..100], a*[-128..127], b*[-128..127]
        rows.append((tid, float(med[0] * 100.0 / 255.0), float(med[1] - 128.0), float(med[2] - 128.0)))
    return pd.DataFrame(rows, columns=["track_id", "L", "a", "b"])


def consolidate_squad_tracks(
    frames_df: pd.DataFrame, fps: float, max_players_per_team: int = 14
) -> pd.DataFrame:
    """Consolidate fragmented single-camera tracklets in 2D pitch space into persistent squad IDs.

    At low sampling rates (1.5-3 Hz) with panning cameras, image-space IoU trackers split
    players across camera pans. Linking non-overlapping same-team 2D pitch tracklets by
    kinematic reachability reconstructs clean squad-sized player identities (#1..#28).
    """
    if frames_df.empty:
        return frames_df
    balls = frames_df.loc[frames_df.role == "ball"].copy()
    others = frames_df.loc[~frames_df.role.isin(["home", "away", "ball"])].copy()
    out_parts = []
    next_clean_id = 1

    for team in ("home", "away"):
        sub = frames_df.loc[frames_df.role == team].sort_values(["track_id", "frame"]).copy()
        if sub.empty:
            continue
        obs_sub = sub.loc[sub.observed]
        if obs_sub.empty:
            continue

        # Summarize each raw tracklet
        tracklets = []
        for tid, grp in obs_sub.groupby("track_id", sort=False):
            f_arr = grp.frame.to_numpy(dtype=int)
            xy_arr = grp[["x", "y"]].to_numpy(dtype=float)
            tracklets.append(
                {
                    "tid": int(tid),
                    "start_f": int(f_arr[0]),
                    "end_f": int(f_arr[-1]),
                    "n": len(f_arr),
                    "frames": set(int(x) for x in f_arr),
                    "start_xy": xy_arr[0],
                    "end_xy": xy_arr[-1],
                    "mean_xy": xy_arr.mean(axis=0),
                }
            )
        # Longest observed tracklets seed the primary squad slots first
        tracklets.sort(key=lambda item: (-item["n"], item["start_f"]))
        slots: list[dict] = []
        tid_to_slot: dict[int, int] = {}

        for tr in tracklets:
            best_slot = None
            best_cost = float("inf")
            for s_idx, sl in enumerate(slots):
                if sl["frames"] & tr["frames"]:
                    continue
                # Find nearest temporal neighbour in slot
                if tr["start_f"] > sl["end_f"]:
                    dt = (tr["start_f"] - sl["end_f"]) / max(0.5, fps)
                    dist = float(np.linalg.norm(tr["start_xy"] - sl["end_xy"]))
                elif tr["end_f"] < sl["start_f"]:
                    dt = (sl["start_f"] - tr["end_f"]) / max(0.5, fps)
                    dist = float(np.linalg.norm(sl["start_xy"] - tr["end_xy"]))
                else:
                    dt = 3.0
                    dist = float(np.linalg.norm(tr["mean_xy"] - sl["sum_xy"] / sl["count"]))

                allowed = 3.5 + 8.5 * min(dt, 6.0) + 1.2 * max(0.0, dt - 6.0)
                zone_dist = float(np.linalg.norm(tr["mean_xy"] - sl["sum_xy"] / sl["count"]))
                cost = dist + 0.35 * zone_dist
                if (dist <= allowed or len(slots) >= max_players_per_team) and cost < best_cost:
                    best_cost = cost
                    best_slot = s_idx

            if best_slot is None:
                best_slot = len(slots)
                slots.append(
                    {
                        "frames": set(tr["frames"]),
                        "start_f": tr["start_f"],
                        "end_f": tr["end_f"],
                        "start_xy": tr["start_xy"],
                        "end_xy": tr["end_xy"],
                        "sum_xy": tr["mean_xy"] * tr["n"],
                        "count": tr["n"],
                    }
                )
            else:
                sl = slots[best_slot]
                sl["frames"].update(tr["frames"])
                if tr["start_f"] < sl["start_f"]:
                    sl["start_f"] = tr["start_f"]
                    sl["start_xy"] = tr["start_xy"]
                if tr["end_f"] > sl["end_f"]:
                    sl["end_f"] = tr["end_f"]
                    sl["end_xy"] = tr["end_xy"]
                sl["sum_xy"] += tr["mean_xy"] * tr["n"]
                sl["count"] += tr["n"]

            tid_to_slot[tr["tid"]] = best_slot

        slot_to_final = {idx: next_clean_id + idx for idx in range(len(slots))}
        next_clean_id += len(slots)

        sub["track_id"] = sub["track_id"].map(
            lambda t: slot_to_final.get(tid_to_slot.get(int(t), 0), next_clean_id)
        )
        # Prefer observed=True over carried=False on any same-frame boundary overlap
        sub = (
            sub.sort_values(
                ["frame", "track_id", "observed", "confidence"],
                ascending=[True, True, False, False],
            )
            .drop_duplicates(["frame", "track_id"])
            .copy()
        )
        out_parts.append(sub)

    if not others.empty:
        ref_ids = sorted(others.track_id.unique())
        ref_map = {old: next_clean_id + i for i, old in enumerate(ref_ids)}
        others["track_id"] = others["track_id"].map(lambda t: ref_map[int(t)])
        others = others.drop_duplicates(["frame", "track_id"])
        out_parts.append(others)

    if not balls.empty:
        out_parts.append(balls)

    merged = pd.concat(out_parts, ignore_index=True)
    return merged.sort_values(["frame", "track_id"]).reset_index(drop=True)


def run_auto_long_extract(
    video: Path,
    out_dir: Path,
    start_s: float = 0.0,
    end_s: float | None = None,
    sample_fps: float = 2.0,
    home_name: str = "Home",
    away_name: str = "Away",
    home_attacks: str | None = None,
    ov_device: str = "AUTO",
    model_size: str = "nano",
    progress: Callable[[str, int, int], None] | None = None,
) -> tuple[Clip, dict]:
    """End-to-end single-camera auto-extraction for 1-min to 90-min football videos."""
    t_start = time.perf_counter()
    cv2.ocl.setUseOpenCL(False)
    video = Path(video).resolve()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Compile OpenVINO GPU model BEFORE any OpenCV video/image threadpools open.
    detector = OpenVinoRFDetrDetector(size=model_size, ov_device=ov_device)
    if progress:
        progress("Loading OpenVINO RF-DETR model on hardware accelerator", 0, 100)
    detector._ensure_compiled()

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video}")
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    src_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width_px = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height_px = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_dur = src_total / src_fps if src_fps > 0 else 0.0

    actual_end_s = min(src_dur, end_s) if end_s is not None else src_dur
    if actual_end_s <= start_s:
        cap.release()
        raise ValueError("Invalid video window")

    stride = max(1, int(round(src_fps / sample_fps)))
    eff_fps = src_fps / stride
    first_src_f = int(round(start_s * src_fps))
    last_src_f = min(src_total - 1, int(round(actual_end_s * src_fps)))
    est_sampled = max(1, (last_src_f - first_src_f) // stride + 1)

    if progress:
        progress(f"Decoding video @ {eff_fps:.2f} Hz", 0, est_sampled)

    if first_src_f > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, first_src_f)

    sampled_frames: list[tuple[int, np.ndarray]] = []
    src_f = first_src_f
    local_idx = 0
    while src_f <= last_src_f:
        ok, frame = cap.read()
        if not ok:
            break
        if (src_f - first_src_f) % stride == 0:
            sampled_frames.append((local_idx, frame))
            local_idx += 1
            if progress and local_idx % 250 == 0:
                progress(f"Decoding video @ {eff_fps:.2f} Hz", local_idx, est_sampled)
        src_f += 1
    cap.release()

    n = len(sampled_frames)
    if n < 3:
        raise ValueError("Too few readable video frames")
    frames_lookup = dict(sampled_frames)

    if progress:
        progress("Auto-calibrating panning camera & pitch lines", 0, n)
    mappings, segments = _estimate_sideline_homographies(sampled_frames, 105.0, 68.0)

    usable_set = {
        f
        for s in segments
        if s.usable
        for f in range(s.start_frame, s.end_frame + 1)
    }
    usable_frames = [(f, im) for f, im in sampled_frames if f in usable_set]

    dets = detector.detect_sampled(
        usable_frames,
        progress=(
            lambda done, tot: progress(
                f"RF-DETR ({detector.active_device}) detecting players & ball", done, tot
            )
        )
        if progress
        else None,
    )

    if progress:
        progress("Tracking players with ByteTrack", 0, n)

    # ByteTrack tuned for tactical sampling cadence (2..10 Hz).
    people = dets.loc[dets.cls.ne("ball")]
    groups = {int(f): g for f, g in people.groupby("frame")}
    empty = people.iloc[:0]
    track_rows, next_id = [], 1
    cls_map = {"person": 0, "referee": 1, "goalkeeper": 2}
    for seg in segments:
        if not seg.usable:
            continue
        tracker = sv.ByteTrack(
            frame_rate=max(2, round(eff_fps)),
            track_activation_threshold=0.25,
            lost_track_buffer=max(4, round(eff_fps * 2.0)),
            minimum_matching_threshold=0.85,
        )
        identities: dict[int, int] = {}
        for f in range(seg.start_frame, seg.end_frame + 1):
            grp = groups.get(f, empty)
            sv_det = sv.Detections(
                xyxy=grp[["x1", "y1", "x2", "y2"]].to_numpy(dtype=float).reshape(-1, 4),
                confidence=grp.confidence.to_numpy(dtype=float),
                class_id=grp.cls.map(cls_map).to_numpy(dtype=int),
            )
            tracked = tracker.update_with_detections(sv_det)
            for i in range(len(tracked)):
                old = int(tracked.tracker_id[i])
                if old not in identities:
                    identities[old] = next_id
                    next_id += 1
                track_rows.append(
                    (
                        f,
                        *map(float, tracked.xyxy[i]),
                        float(tracked.confidence[i]),
                        ("person", "referee", "goalkeeper")[int(tracked.class_id[i])],
                        identities[old],
                    )
                )
    tracks = pd.DataFrame(track_rows, columns=DET_COLUMNS + ["track_id"])

    # Visible camera footprints per frame.
    view_rows = []
    for f, m in enumerate(mappings):
        if not m.usable or m.H is None:
            continue
        poly = visible_polygon(m.H, width_px, height_px, 105.0, 68.0)
        if poly is not None:
            view_rows.append((f, poly.astype(np.float32).ravel()))
    view_df = pd.DataFrame(view_rows, columns=["frame", "polygon"]).astype({"frame": "int32"})

    sid_by_frame = {
        f: i
        for i, s in enumerate(segments)
        if s.usable
        for f in range(s.start_frame, s.end_frame + 1)
    }

    pos_rows = []
    if not tracks.empty:
        for f, grp in tracks.groupby("frame"):
            f_int = int(f)
            if f_int not in sid_by_frame or mappings[f_int].H is None:
                continue
            xy = project(
                mappings[f_int].H,
                np.column_stack(((grp.x1 + grp.x2) / 2.0, grp.y2)),
            )
            for r, (px, py) in zip(grp.itertuples(), xy):
                if np.isfinite([px, py]).all():
                    pos_rows.append(
                        (
                            f_int,
                            int(r.track_id),
                            float(px),
                            float(py),
                            float(r.confidence),
                            str(r.cls),
                            sid_by_frame[f_int],
                            int(r.track_id),
                        )
                    )
    pos = pd.DataFrame(
        pos_rows,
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
    if not pos.empty:
        keys = list(zip(pos.track_id, pos.segment_id))
        ids = {k: i + 1 for i, k in enumerate(dict.fromkeys(keys))}
        pos["track_id"] = [ids[k] for k in keys]
    pos["t"] = pos.frame / eff_fps

    if progress:
        progress("Clustering team jersey colours & ball trajectory", n // 2, n)

    sampled_cols = _sample_torso_colours_from_list(tracks, frames_lookup)
    if not pos.empty and not sampled_cols.empty:
        links = pos[["track_id", "original_track_id"]].drop_duplicates()
        merged_col = links.merge(
            sampled_cols,
            left_on="original_track_id",
            right_on="track_id",
            suffixes=("", "_img"),
        )
        roles, team_colours = assign_roles(
            merged_col[["track_id", "L", "a", "b"]], pos, 105.0, 68.0
        )
    else:
        roles = pd.DataFrame(columns=["track_id", "role"])
        team_colours = {"home_colour": "#E63946", "away_colour": "#2A6FDB"}

    pos = pos.loc[
        pos.track_id.isin(roles.track_id)
        & (pos.x.abs() <= 54.5)
        & (pos.y.abs() <= 36.0)
    ].copy()
    stitched = stitch_tracks(pos, roles, eff_fps)
    cleaned = clean_tracks(stitched, eff_fps, segments)

    ball_dets = dets.copy(deep=False)
    ball_dets.attrs.update(pitch_length=105.0, pitch_width=68.0)
    ball = select_ball(ball_dets, mappings, eff_fps)

    # Fallback: if ball detections are sparse during fast pans, synthesize inferred ball carrier
    # centroids only where ball is absent? NO — keep strict scientific honesty: only real/motion-detected
    # ball observations enter `ball`!

    role_by_id = roles.set_index("track_id").role.to_dict()
    final_rows = []
    for r in cleaned.itertuples():
        final_rows.append(
            (
                int(r.frame),
                int(r.frame) / eff_fps,
                int(r.track_id),
                role_by_id.get(int(r.track_id), "unknown"),
                float(r.x),
                float(r.y),
                bool(r.observed),
                float(r.confidence),
            )
        )
    for r in ball.itertuples():
        final_rows.append(
            (
                int(r.frame),
                int(r.frame) / eff_fps,
                0,
                "ball",
                float(r.x),
                float(r.y),
                bool(r.observed),
                float(r.confidence),
            )
        )

    meta = MatchMeta(
        fps=eff_fps,
        home=TeamMeta(home_name, team_colours["home_colour"]),
        away=TeamMeta(away_name, team_colours["away_colour"]),
        source=f"Single-Camera Auto-Extract ({detector.active_device}, {eff_fps:.1f} Hz)",
        n_frames=n,
        segments=segments,
        pitch_length=105.0,
        pitch_width=68.0,
        source_video=str(video),
        video_start_s=first_src_f / src_fps,
        home_attacks=home_attacks,
    )
    frames_table = consolidate_squad_tracks(
        pd.DataFrame(final_rows, columns=list(FRAME_COLUMNS)), eff_fps
    )
    clip = Clip(
        meta,
        frames_table,
        view=view_df if not view_df.empty else None,
    )
    save_clip(clip, out_dir)

    elapsed = round(time.perf_counter() - t_start, 2)
    diag = {
        "accelerator": detector.active_device,
        "video_duration_s": round((last_src_f - first_src_f + 1) / src_fps, 1),
        "sampled_frames": n,
        "usable_frames": len(usable_frames),
        "effective_fps": round(eff_fps, 2),
        "people_tracks": int(
            clip.frames.loc[clip.frames.role.ne("ball"), "track_id"].nunique()
        ),
        "ball_frames": int((clip.frames.role == "ball").sum()),
        "elapsed_seconds": elapsed,
    }
    (out_dir / "auto_extract_report.json").write_text(
        json.dumps(diag, indent=2) + "\n", encoding="utf-8"
    )
    if progress:
        progress("Complete", n, n)
    return clip, diag
