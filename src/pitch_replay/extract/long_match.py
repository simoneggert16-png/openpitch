"""Hardware-accelerated (OpenVINO Intel Arc GPU / CPU) 3D-PTZ & Pitch-Kalman single-camera extractor.

Engineered for analyzing full 30-minute to 90-minute single-camera football matches
(amateur tripods, Veo/Hudl-style press-box cameras, and college/broadcast wide feeds):
- Multi-scale overlapping tiled RF-DETR inference on OpenVINO (Intel Arc GPU / CPU) so both
  distant far-touchline players and small 6-12px footballs are detected at high recall.
- Physical 3D Stadium Press-Box Tripod PTZ Camera Model (`yaw, tilt, focal_px` at auto-calibrated
  `(X_cam, Y_cam, Z_cam)`) aligned to MAD-filtered achromatic white chalk lines & adaptive LAB turf,
  globally smoothed via Lucas-Kanade grass optical-flow bounded Viterbi dynamic programming.
- Foreground-isolated CIELAB + HSV jersey clustering separating Home kit, Away kit, and Referee.
- 2D Pitch-Space Constant-Velocity Kalman + Appearance Hungarian Multi-Object Tracker (`n_init=1`
  for confident on-pitch players) eliminating low-cadence image-IoU track loss.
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
from scipy.optimize import linear_sum_assignment
import torch

cv2.ocl.setUseOpenCL(False)

from ..tracking import Clip, FRAME_COLUMNS, MatchMeta, Segment, TeamMeta, cache_dir, save_clip
from .ball import select_ball
from .calibration import FrameMapping
from .detect import DET_COLUMNS, RFDetrDetector
from .homography import project, visible_polygon

_MEANS = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
_STDS = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def ptz_homography(
    w: int,
    h: int,
    yaw_rad: float,
    tilt_rad: float,
    focal_px: float,
    cam_pos: tuple[float, float, float] = (-1.5, 54.0, 14.5),
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(H_img_to_pitch, H_pitch_to_img)` for a 3D press-box tripod camera.

    Pitch world coords:
      `X in [-L/2 .. +L/2]` (+X = Right on 2D pitch)
      `Y in [-W/2 .. +W/2]` (-Y = Far touchline / top of 2D pitch, +Y = Near touchline / bottom)
      `Z = 0` on grass (+Z = Up).
    Camera sits at `cam_pos = (X_cam, +Y_cam, +Z_cam)` behind the near touchline looking toward `-Y`.
    Positive `yaw_rad` pans right (`+X`); positive `tilt_rad` pitches downward (`-Z`).
    """
    fx = math.sin(yaw_rad) * math.cos(tilt_rad)
    fy = -math.cos(yaw_rad) * math.cos(tilt_rad)
    fz = -math.sin(tilt_rad)
    fwd = np.array([fx, fy, fz], dtype=np.float64)
    fwd /= np.linalg.norm(fwd)

    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(world_up, fwd)  # +u points along +X when yaw=0
    right /= np.linalg.norm(right)
    down = np.cross(right, fwd)      # +v points downward (-Z)

    R = np.vstack([right, down, fwd])
    t = -R @ np.asarray(cam_pos, dtype=np.float64)
    K = np.array([[focal_px, 0.0, w / 2.0], [0.0, focal_px, h / 2.0], [0.0, 0.0, 1.0]])

    H_p2i = K @ np.column_stack([R[:, 0], R[:, 1], t])
    H_i2p = np.linalg.inv(H_p2i)
    return H_i2p / H_i2p[2, 2], H_p2i / H_p2i[2, 2]


def _build_pitch_sample_points(length: float = 105.0, width: float = 68.0) -> np.ndarray:
    """Dense 0.75m sample points along all FIFA regulation pitch markings."""
    hl, hw = length / 2.0, width / 2.0
    pts: list[tuple[float, float]] = []

    def add_seg(x1: float, y1: float, x2: float, y2: float, step: float = 0.75) -> None:
        n = max(2, int(math.hypot(x2 - x1, y2 - y1) / step) + 1)
        for t in np.linspace(0.0, 1.0, n):
            pts.append((x1 + t * (x2 - x1), y1 + t * (y2 - y1)))

    add_seg(-hl, -hw, hl, -hw)
    add_seg(-hl, hw, hl, hw)
    add_seg(-hl, -hw, -hl, hw)
    add_seg(hl, -hw, hl, hw)
    add_seg(0.0, -hw, 0.0, hw)
    for a in np.linspace(0.0, 2.0 * math.pi, 90, endpoint=False):
        pts.append((9.15 * math.cos(a), 9.15 * math.sin(a)))

    arc_ang = math.acos(5.5 / 9.15)
    for s in (-1, 1):
        gx = s * hl
        for depth, half_w in ((16.5, 20.16), (5.5, 9.16)):
            px = gx - s * depth
            add_seg(gx, -half_w, px, -half_w)
            add_seg(gx, half_w, px, half_w)
            add_seg(px, -half_w, px, half_w)
        ps_x = gx - s * 11.0
        angs = (
            np.linspace(-arc_ang, arc_ang, 32)
            if s == -1
            else np.linspace(math.pi - arc_ang, math.pi + arc_ang, 32)
        )
        for a in angs:
            pts.append((ps_x + 9.15 * math.cos(a), 9.15 * math.sin(a)))
    return np.asarray(pts, dtype=np.float64)


def extract_turf_and_chalk(
    bgr: np.ndarray,
    person_boxes: list[tuple[float, float, float, float]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Adaptive CIELAB turf segmentation + MAD-filtered elongated white chalk line detector.

    Works reliably across sun-bleached dry olive/tan grass and lush green stadium turf.
    Returns `(turf_filled_mask, clean_chalk_lines_mask, grass_median_lab, raw_turf_ratio)`.
    """
    h, w = bgr.shape[:2]
    sb_y = int(round(h * 0.855))
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    patch = lab[int(h * 0.30) : int(h * 0.78), int(w * 0.14) : int(w * 0.86)].reshape(-1, 3)
    mid = patch[(patch[:, 0] < np.percentile(patch[:, 0], 88)) & (patch[:, 2] > 118)]
    grass_med = np.median(mid if len(mid) > 50 else patch, axis=0)

    # Check that central median actually looks like natural grass/turf (warm green/olive b* >= 120, not blue/black)
    de = np.linalg.norm(lab - grass_med, axis=2)
    raw_turf = ((de <= 26.5) & (lab[:, :, 2] >= 118.0) & (lab[:, :, 1] <= 142.0)).astype(np.uint8) * 255
    raw_turf[sb_y:, :] = 0
    turf_ratio = float((raw_turf[:sb_y, :] > 0).mean()) if sb_y > 0 else 0.0

    turf = cv2.morphologyEx(raw_turf, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    turf = cv2.morphologyEx(turf, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    nl, labels, stats, _ = cv2.connectedComponentsWithStats(turf)
    if nl > 1:
        best_lbl = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        turf = np.where(labels == best_lbl, 255, 0).astype(np.uint8)

    cnts, _ = cv2.findContours(turf, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    turf_filled = np.zeros_like(turf)
    if cnts:
        cv2.fillConvexPoly(turf_filled, cv2.convexHull(max(cnts, key=cv2.contourArea)), 255)
    turf_filled[sb_y:, :] = 0

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    whiteness = gray - 0.85 * (lab[:, :, 2] - grass_med[2])
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    tophat = whiteness - cv2.morphologyEx(whiteness, cv2.MORPH_OPEN, se)

    eroded = cv2.erode(turf_filled, np.ones((7, 7), np.uint8))
    if person_boxes:
        for bx in person_boxes:
            x1, y1, x2, y2 = bx[:4]
            cv2.rectangle(
                eroded,
                (max(0, int(x1) - 5), max(0, int(y1) - 5)),
                (min(w, int(x2) + 5), min(h, int(y2) + 5)),
                0,
                -1,
            )

    vals = tophat[eroded > 0]
    if len(vals) > 100:
        med = float(np.median(vals))
        mad = max(0.85, float(np.median(np.abs(vals - med))))
        thresh = max(4.2, med + 4.4 * mad)
        gray_floor = float(np.median(gray[eroded > 0])) + 1.5
    else:
        thresh = 5.5
        gray_floor = 135.0

    raw_lines = ((tophat >= thresh) & (eroded > 0) & (gray >= gray_floor)).astype(np.uint8) * 255
    bridged = cv2.morphologyEx(raw_lines, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    nl2, lbl2, st2, _ = cv2.connectedComponentsWithStats(bridged)
    clean_lines = np.zeros_like(bridged)
    min_span = max(12, int(round(w * 0.022)))
    for idx in range(1, nl2):
        bw = int(st2[idx, cv2.CC_STAT_WIDTH])
        bh = int(st2[idx, cv2.CC_STAT_HEIGHT])
        area = int(st2[idx, cv2.CC_STAT_AREA])
        if max(bw, bh) >= min_span and area >= 9:
            clean_lines[lbl2 == idx] = 255

    return turf_filled, clean_lines, grass_med, turf_ratio


def _nms_containment(boxes: list[list[float]], iou_thresh: float = 0.45) -> list[list[float]]:
    if not boxes:
        return []
    b = np.asarray(boxes, dtype=np.float32)
    order = b[:, 4].argsort()[::-1]
    keep: list[list[float]] = []
    while len(order) > 0:
        i = order[0]
        keep.append(b[i].tolist())
        if len(order) == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(b[i, 0], b[rest, 0])
        yy1 = np.maximum(b[i, 1], b[rest, 1])
        xx2 = np.minimum(b[i, 2], b[rest, 2])
        yy2 = np.minimum(b[i, 3], b[rest, 3])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        a_i = max(1e-3, float((b[i, 2] - b[i, 0]) * (b[i, 3] - b[i, 1])))
        a_r = np.maximum(1e-3, (b[rest, 2] - b[rest, 0]) * (b[rest, 3] - b[rest, 1]))
        iou = inter / (a_i + a_r - inter + 1e-6)
        contain = inter / np.minimum(a_i, a_r)
        order = rest[(iou <= iou_thresh) & (contain <= 0.72)]
    return keep


class OpenVinoRFDetrDetector:
    """OpenVINO-accelerated Multi-Scale Tiled RF-DETR detector + adaptive-turf ball motion assist."""

    def __init__(
        self,
        size: str = "nano",
        resolution: int = 576,
        ov_device: str = "AUTO",
        person_conf: float = 0.26,
        ball_conf: float = 0.16,
        motion_ball_assist: bool = True,
        tiled: bool = True,
    ):
        self.size = size
        self.resolution = resolution
        self.ov_device = ov_device
        self.person_conf = person_conf
        self.ball_conf = ball_conf
        self.motion_ball_assist = motion_ball_assist
        self.tiled = tiled
        self._compiled = None
        self.active_device = "CPU"

    def _ensure_compiled(self) -> None:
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

    def _infer_crop(
        self, crop_bgr: np.ndarray, ox: int, oy: int
    ) -> tuple[list[list[float]], list[list[float]]]:
        ch, cw = crop_bgr.shape[:2]
        resized = cv2.resize(crop_bgr, (self.resolution, self.resolution), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        inp = ((rgb.transpose(2, 0, 1) - _MEANS) / _STDS)[None, ...]
        res = self._compiled(inp)
        t0, t1 = np.asarray(res[0]), np.asarray(res[1])
        boxes_norm, logits = (t0[0], t1[0]) if t0.shape[-1] == 4 else (t1[0], t0[0])
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))

        min_th = min(self.person_conf, self.ball_conf)
        p_scores = probs[:, 1]
        b_scores = probs[:, 37] if probs.shape[1] > 37 else np.zeros(len(probs))

        persons: list[list[float]] = []
        balls: list[list[float]] = []
        for q in np.flatnonzero((p_scores >= self.person_conf) | (b_scores >= min_th)):
            cx, cy, bw, bh = boxes_norm[q]
            x1 = float(ox + (cx - 0.5 * bw) * cw)
            y1 = float(oy + (cy - 0.5 * bh) * ch)
            x2 = float(ox + (cx + 0.5 * bw) * cw)
            y2 = float(oy + (cy + 0.5 * bh) * ch)
            if p_scores[q] >= self.person_conf:
                persons.append([x1, y1, x2, y2, float(p_scores[q])])
            if b_scores[q] >= self.ball_conf:
                balls.append([x1, y1, x2, y2, float(b_scores[q])])
        return persons, balls

    @staticmethod
    def _motion_ball_candidates(
        prev_bgr: np.ndarray | None,
        curr_bgr: np.ndarray,
        turf_mask: np.ndarray,
        person_boxes: list[list[float]],
        scoreboard_y: int,
    ) -> list[list[float]]:
        """Spot small (<8px) moving white footballs on adaptive grass mask during wide shots."""
        if prev_bgr is None:
            return []
        h, w = curr_bgr.shape[:2]
        eroded = cv2.erode(turf_mask, np.ones((5, 5), np.uint8))
        eroded[scoreboard_y:, :] = 0

        gray_c = cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2GRAY)
        gray_p = cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2GRAY)
        diff = cv2.absdiff(gray_c, gray_p)
        hsv = cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2HSV)
        turf_med_g = float(np.median(gray_c[eroded > 0])) if (eroded > 0).any() else 145.0

        bright_white = (
            (gray_c >= max(168, int(turf_med_g + 24)))
            & (hsv[:, :, 1] <= 88)
            & (diff >= 22)
            & (eroded > 0)
        )
        mask = bright_white.astype(np.uint8) * 255
        for x1, y1, x2, y2, *_ in person_boxes:
            ix1, iy1 = max(0, int(x1) - 4), max(0, int(y1) - 3)
            ix2, iy2 = min(w, int(x2) + 4), min(h, int(y2) + 5)
            if ix2 > ix1 and iy2 > iy1:
                mask[iy1:iy2, ix1:ix2] = 0

        nl, _, stats, centroids = cv2.connectedComponentsWithStats(mask)
        cands: list[list[float]] = []
        max_area = max(36, int((w / 640.0) ** 2 * 44))
        for lbl in range(1, nl):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            if 2 <= area <= max_area and 1 <= bw <= 14 and 1 <= bh <= 14:
                if max(bw, bh) / max(1, min(bw, bh)) <= 2.2:
                    cx, cy = float(centroids[lbl][0]), float(centroids[lbl][1])
                    peak = float(gray_c[int(cy), int(cx)])
                    conf = min(0.36, 0.17 + 0.18 * ((peak - 155.0) / 100.0))
                    r = max(2.5, 0.6 * max(bw, bh))
                    cands.append([cx - r, cy - r, cx + r, cy + r, conf])
        cands.sort(key=lambda item: -item[4])
        return cands[:2]

    def detect_sampled(
        self,
        frames: list[tuple[int, np.ndarray]],
        turf_by_frame: dict[int, np.ndarray] | None = None,
        progress: Callable[[int, int], None] | None = None,
    ) -> pd.DataFrame:
        self._ensure_compiled()
        if not frames:
            return pd.DataFrame(columns=DET_COLUMNS)

        h0, w0 = frames[0][1].shape[:2]
        sb_y = int(round(h0 * 0.865))
        n_total = len(frames)
        rows = []
        use_three_crop = n_total <= 900  # Full + 2 tiles on clips <=7.5 min; 2 wide overlapping 64% tiles on 30-90 min matches

        prev_img = None
        for idx, (f_idx, bgr) in enumerate(frames, 1):
            if self.tiled and w0 >= 320:
                x_r = int(round(w0 * 0.36))
                x_l_end = int(round(w0 * 0.64))
                p1, b1 = self._infer_crop(bgr[:sb_y, :x_l_end], 0, 0)
                p2, b2 = self._infer_crop(bgr[:sb_y, x_r:], x_r, 0)
                if use_three_crop:
                    p0, b0 = self._infer_crop(bgr, 0, 0)
                    p_all, b_all = p0 + p1 + p2, b0 + b1 + b2
                else:
                    p_all, b_all = p1 + p2, b1 + b2
                persons = _nms_containment(p_all, 0.45)
                balls = _nms_containment(b_all, 0.35)
            else:
                persons, balls = self._infer_crop(bgr, 0, 0)

            turf = turf_by_frame.get(f_idx) if turf_by_frame else None
            kept_persons: list[list[float]] = []
            for x1, y1, x2, y2, sc in persons:
                bh = y2 - y1
                if y2 >= sb_y and bh < h0 * 0.14 and w0 * 0.18 <= 0.5 * (x1 + x2) <= w0 * 0.82:
                    continue
                if not (7.0 <= bh <= h0 * 0.52):
                    continue
                kept_persons.append([x1, y1, x2, y2, sc])
                rows.append((f_idx, x1, y1, x2, y2, sc, "person"))

            has_good_ball = False
            max_ball_px = max(24.0, w0 * 0.042)
            for bx1, by1, bx2, by2, bsc in balls:
                bcx, bcy = 0.5 * (bx1 + bx2), 0.5 * (by1 + by2)
                if bcy >= sb_y or max(bx2 - bx1, by2 - by1) > max_ball_px:
                    continue
                # Reject low-confidence static goal-net / fence false balls outside grass turf
                if turf is not None and bsc < 0.42:
                    iy = min(h0 - 1, max(0, int(round(bcy))))
                    ix = min(w0 - 1, max(0, int(round(bcx))))
                    if turf[iy, ix] == 0:
                        continue
                rows.append((f_idx, bx1, by1, bx2, by2, bsc, "ball"))
                if bsc >= 0.24:
                    has_good_ball = True

            if self.motion_ball_assist and not has_good_ball and turf is not None:
                for bx1, by1, bx2, by2, bsc in self._motion_ball_candidates(
                    prev_img, bgr, turf, kept_persons, sb_y
                ):
                    rows.append((f_idx, bx1, by1, bx2, by2, bsc, "ball"))
            prev_img = bgr

            if progress is not None and (idx % 25 == 0 or idx == n_total):
                progress(idx, n_total)

        return pd.DataFrame(rows, columns=DET_COLUMNS)


def estimate_ptz_homographies(
    frames: list[tuple[int, np.ndarray]],
    turf_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, float]],
    person_boxes_by_frame: dict[int, list[tuple[float, float, float, float, float]]],
    pitch_length: float = 105.0,
    pitch_width: float = 68.0,
    progress: Callable[[int, int], None] | None = None,
) -> tuple[list[FrameMapping], list[Segment], tuple[float, float, float]]:
    """Globally optimal 3D Tripod PTZ camera solver with chalk-line Chamfer & optical-flow Viterbi."""
    n = len(frames)
    if n == 0:
        return [], [], (-1.5, 54.0, 14.5)
    h, w = frames[0][1].shape[:2]
    f_scale = w / 640.0

    pitch_pts = _build_pitch_sample_points(pitch_length, pitch_width)
    homog_pts = np.column_stack([pitch_pts, np.ones(len(pitch_pts))])
    hl, hw = pitch_length / 2.0, pitch_width / 2.0

    # 1. Detect scene cuts & grass optical-flow odometry (du, dv, zoom_scale) across frames
    cut_flags = np.zeros(n, dtype=bool)
    usable_mask = np.zeros(n, dtype=bool)
    flow_du = np.zeros(n, dtype=np.float64)
    flow_dv = np.zeros(n, dtype=np.float64)
    flow_scale = np.ones(n, dtype=np.float64)

    prev_gray = None
    prev_turf = None
    prev_hist = None

    for idx, (f_idx, bgr) in enumerate(frames):
        turf, _, _, t_ratio = turf_cache[f_idx]
        usable_mask[idx] = t_ratio >= 0.24

        small_hsv = cv2.cvtColor(cv2.resize(bgr, (160, 90)), cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([small_hsv], [0, 1], None, [24, 24], [0, 180, 0, 256])
        cv2.normalize(hist, hist, 1.0, 0.0, cv2.NORM_L1)
        if prev_hist is not None and cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA) > 0.50:
            cut_flags[idx] = True
        prev_hist = hist

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        if prev_gray is not None and not cut_flags[idx] and usable_mask[idx] and usable_mask[idx - 1]:
            # Mask out players from optical-flow tracking points so running players never bias camera pan!
            flow_mask = prev_turf.copy()
            for x1, y1, x2, y2, _ in person_boxes_by_frame.get(frames[idx - 1][0], []):
                cv2.rectangle(flow_mask, (max(0, int(x1) - 4), max(0, int(y1) - 4)), (min(w, int(x2) + 4), min(h, int(y2) + 4)), 0, -1)
            pts = cv2.goodFeaturesToTrack(prev_gray, 220, 0.01, 8, mask=flow_mask)
            if pts is not None and len(pts) >= 10:
                nxt, ok, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, pts, None, winSize=(21, 21), maxLevel=2)
                if nxt is not None:
                    good = ok.ravel().astype(bool)
                    if good.sum() >= 8:
                        p0 = pts[good].reshape(-1, 2)
                        p1 = nxt[good].reshape(-1, 2)
                        flow_du[idx] = float(np.median(p1[:, 0] - p0[:, 0]))
                        flow_dv[idx] = float(np.median(p1[:, 1] - p0[:, 1]))
                        d0 = np.linalg.norm(p0 - np.median(p0, axis=0), axis=1)
                        d1 = np.linalg.norm(p1 - np.median(p1, axis=0), axis=1)
                        val = d0 > 18.0 * f_scale
                        if val.sum() >= 6:
                            flow_scale[idx] = float(np.clip(np.median(d1[val] / d0[val]), 0.88, 1.14))
        prev_gray = gray
        prev_turf = turf

    # Build continuous segments
    segments: list[Segment] = []
    seg_start = 0
    for i in range(1, n):
        if cut_flags[i] or (usable_mask[i] != usable_mask[i - 1]):
            u_flag = bool(usable_mask[seg_start])
            segments.append(Segment(seg_start, i - 1, u_flag, None if u_flag else "shot"))
            seg_start = i
    u_last = bool(usable_mask[seg_start])
    segments.append(Segment(seg_start, n - 1, u_last, None if u_last else "shot"))

    # 2. Auto-calibrate stadium press-box tripod position (X_cam, Y_cam, Z_cam) from top line-rich frames
    gy, gx = np.meshgrid(
        np.linspace(int(h * 0.06), int(h * 0.82), 6).astype(int),
        np.linspace(int(w * 0.06), int(w * 0.94), 9).astype(int),
        indexing="ij",
    )
    grid_uv = np.column_stack([gx.ravel(), gy.ravel()]).astype(np.float64)

    line_counts = [
        (int((turf_cache[f_idx][1] > 0).sum()), idx)
        for idx, (f_idx, _) in enumerate(frames)
        if usable_mask[idx]
    ]
    line_counts.sort(reverse=True)
    # Pick up to 4 temporally separated line-rich anchor frames
    anchors: list[int] = []
    min_sep = max(1, n // 12)
    for cnt, idx in line_counts:
        if cnt < 120:
            break
        if all(abs(idx - a) >= min_sep for a in anchors):
            anchors.append(idx)
        if len(anchors) >= 4:
            break
    if not anchors and line_counts:
        anchors = [line_counts[0][1]]

    cam_pos = (-1.5, 54.0, 14.5)
    if anchors:
        anchor_packs = []
        for a_idx in anchors:
            f_idx = frames[a_idx][0]
            turf, clines, _, _ = turf_cache[f_idx]
            inv = np.where(clines > 0, 0, 255).astype(np.uint8)
            dt_obs = np.minimum(cv2.distanceTransform(inv, cv2.DIST_L2, 3), 32.0 * f_scale) / f_scale
            obs_yx = np.argwhere(clines > 0)
            if len(obs_yx) > 220:
                obs_yx = obs_yx[np.random.default_rng(a_idx).choice(len(obs_yx), 220, replace=False)]
            obs_uv = obs_yx[:, ::-1].astype(np.float32)
            anchor_packs.append((turf[gy.ravel(), gx.ravel()] > 0, dt_obs, obs_uv))

        best_cam = (1e9, -1.5, 54.0, 14.5)
        for yc, zc in ((54.0, 14.5), (62.0, 16.0)):
            for xc in (-1.5, 0.0, 1.5):
                c_try = (xc, yc, zc)
                tot_sc = 0.0
                for is_t, dt_o, o_uv in anchor_packs:
                    best_a = 1e9
                    for yd in np.linspace(-56.0, 56.0, 15):
                        for td in (11.0, 14.5, 18.0, 21.5):
                            for fc_base in (720.0, 1020.0, 1380.0, 1780.0):
                                H_i2p, H_p2i = ptz_homography(w, h, math.radians(yd), math.radians(td), fc_base * f_scale, cam_pos=c_try)
                                pr = homog_pts @ H_p2i.T
                                vz = pr[:, 2] > 1e-3
                                if vz.sum() < 16:
                                    continue
                                uv = pr[vz, :2] / pr[vz, 2:3]
                                ix, iy = np.rint(uv[:, 0]).astype(int), np.rint(uv[:, 1]).astype(int)
                                in_i = (ix >= 4) & (ix < w - 4) & (iy >= 4) & (iy < int(h * 0.855))
                                if in_i.sum() < 16:
                                    continue
                                fwd = float(dt_o[iy[in_i], ix[in_i]].mean())
                                vis = uv[in_i].astype(np.float32)
                                d2 = np.min((o_uv[:, None, 0] - vis[None, :, 0]) ** 2 + (o_uv[:, None, 1] - vis[None, :, 1]) ** 2, axis=1)
                                rev = float(np.mean(np.minimum(np.sqrt(d2) / f_scale, 32.0)))
                                g_xy = project(H_i2p, grid_uv)
                                fin = np.isfinite(g_xy).all(axis=1)
                                in_ap = fin & (np.abs(g_xy[:, 0]) <= hl + 3.0) & (np.abs(g_xy[:, 1]) <= hw + 2.8)
                                in_st = fin & (np.abs(g_xy[:, 0]) <= hl - 1.5) & (np.abs(g_xy[:, 1]) <= hw - 1.5)
                                t_pen = float((is_t & ~in_ap).mean()) * 32.0 + float((~is_t & in_st).mean()) * 36.0
                                if fwd + rev + t_pen < best_a:
                                    best_a = fwd + rev + t_pen
                    tot_sc += best_a
                if tot_sc < best_cam[0]:
                    best_cam = (tot_sc, xc, yc, zc)
        cam_pos = best_cam[1:]

    # 3. Precompute structured 3D PTZ Lattice (NY=65 x NT=11 x NF=7 = 5005 grid slots) for O(1) bounded Viterbi!
    yaw_grid = np.deg2rad(np.linspace(-64.0, 64.0, 65))    # 2.0 deg step
    tilt_grid = np.deg2rad(np.linspace(9.0, 24.0, 11))     # 1.5 deg step
    focal_grid = np.array([620.0, 790.0, 980.0, 1190.0, 1430.0, 1700.0, 2000.0]) * f_scale
    NY, NT, NF = len(yaw_grid), len(tilt_grid), len(focal_grid)

    states: list[tuple[float, float, float]] = []
    state_ijk: list[tuple[int, int, int]] = []
    ijk_to_sid = np.full((NY, NT, NF), -1, dtype=np.int32)
    proj_uv_list: list[np.ndarray] = []
    H_i2p_list: list[np.ndarray] = []
    grid_in_apron_list: list[np.ndarray] = []
    grid_in_strict_list: list[np.ndarray] = []

    sb_lim = int(round(h * 0.855))
    for yi, yr in enumerate(yaw_grid):
        for ti, tr in enumerate(tilt_grid):
            for fi, fc in enumerate(focal_grid):
                H_i2p, H_p2i = ptz_homography(w, h, float(yr), float(tr), float(fc), cam_pos=cam_pos)
                pr = homog_pts @ H_p2i.T
                vz = pr[:, 2] > 1e-3
                if vz.sum() < 12:
                    continue
                uv = np.rint(pr[vz, :2] / pr[vz, 2:3]).astype(np.int32)
                in_i = (uv[:, 0] >= 4) & (uv[:, 0] < w - 4) & (uv[:, 1] >= 4) & (uv[:, 1] < sb_lim)
                if int(in_i.sum()) < 14:
                    continue
                g_xy = project(H_i2p, grid_uv)
                fin = np.isfinite(g_xy).all(axis=1)
                sid = len(states)
                ijk_to_sid[yi, ti, fi] = sid
                states.append((float(yr), float(tr), float(fc)))
                state_ijk.append((yi, ti, fi))
                proj_uv_list.append(uv[in_i])
                H_i2p_list.append(H_i2p)
                grid_in_apron_list.append(fin & (np.abs(g_xy[:, 0]) <= hl + 3.0) & (np.abs(g_xy[:, 1]) <= hw + 2.8))
                grid_in_strict_list.append(fin & (np.abs(g_xy[:, 0]) <= hl - 1.5) & (np.abs(g_xy[:, 1]) <= hw - 1.5))

    S = len(states)
    states_arr = np.asarray(states, dtype=np.float64)
    ijk_arr = np.asarray(state_ijk, dtype=np.int32)
    grid_in_apron = np.asarray(grid_in_apron_list, dtype=bool)
    grid_in_strict = np.asarray(grid_in_strict_list, dtype=bool)
    gy_flat, gx_flat = gy.ravel(), gx.ravel()

    # Score visual chalk-line & turf likelihood on EVERY usable frame (fast with C scatter-min Viterbi!)
    obs_costs = np.zeros((n, S), dtype=np.float32)
    dt_by_idx: dict[int, np.ndarray] = {}
    obsuv_by_idx: dict[int, np.ndarray] = {}

    for idx, (f_idx, _) in enumerate(frames):
        if not usable_mask[idx]:
            continue
        turf, clines, _, _ = turf_cache[f_idx]
        is_t = turf[gy_flat, gx_flat] > 0
        t_out = (~grid_in_apron[:, is_t]).mean(axis=1) if is_t.any() else np.zeros(S)
        nt_in = (grid_in_strict[:, ~is_t]).mean(axis=1) if (~is_t).any() else np.zeros(S)
        c_vec = (t_out * 34.0 + nt_in * 38.0).astype(np.float64)

        obs_yx = np.argwhere(clines > 0)
        if len(obs_yx) >= 10:
            inv = np.where(clines > 0, 0, 255).astype(np.uint8)
            dt_o = (np.minimum(cv2.distanceTransform(inv, cv2.DIST_L2, 3), 32.0 * f_scale) / f_scale).astype(np.float32)
            dt_by_idx[idx] = dt_o
            fwd_vec = np.fromiter(
                (float(dt_o[uv[:, 1], uv[:, 0]].mean()) for uv in proj_uv_list),
                dtype=np.float64,
                count=S,
            )
            c_vec += fwd_vec * 1.15

            if len(obs_yx) > 180:
                obs_yx = obs_yx[np.random.default_rng(idx).choice(len(obs_yx), 180, replace=False)]
            obs_uv = obs_yx[:, ::-1].astype(np.float32)
            obsuv_by_idx[idx] = obs_uv

            feet = [
                (0.5 * (x1 + x2), float(y2))
                for x1, y1, x2, y2, sc in person_boxes_by_frame.get(f_idx, [])
                if sc >= 0.55 and y2 < sb_lim and turf[min(h - 1, int(y2)), min(w - 1, max(0, int(0.5 * (x1 + x2))))] > 0
            ]
            feet_arr = np.asarray(feet, dtype=np.float64) if feet else np.empty((0, 2))

            k_top = min(S, 160)
            top_idx = np.argpartition(c_vec, k_top - 1)[:k_top]
            extra = np.full(S, 30.0 * 1.15, dtype=np.float64)
            for s_i in top_idx:
                uv_f = proj_uv_list[s_i].astype(np.float32)
                d2 = np.min(
                    (obs_uv[:, None, 0] - uv_f[None, :, 0]) ** 2
                    + (obs_uv[:, None, 1] - uv_f[None, :, 1]) ** 2,
                    axis=1,
                )
                rev = float(np.mean(np.minimum(np.sqrt(d2) / f_scale, 32.0))) * 1.15
                ppen = 0.0
                if len(feet_arr) > 0:
                    pxy = project(H_i2p_list[s_i], feet_arr)
                    bad = (~np.isfinite(pxy).all(axis=1)) | (np.abs(pxy[:, 0]) > hl + 1.2) | (np.abs(pxy[:, 1]) > hw + 1.2)
                    ppen = float(bad.sum()) * 16.0
                extra[s_i] = rev + ppen
            c_vec += extra
        obs_costs[idx] = c_vec.astype(np.float32)

        if progress and (idx % 100 == 0 or idx == n - 1):
            progress(idx + 1, n)

    # 4. Ultra-Fast C-Scatter Bounded-Window Viterbi + Continuous Sub-Degree Polish + Optical-Flow RTS Smoother!
    yaw_step_rad = math.radians(2.0)
    tilt_step_rad = math.radians(1.5)
    chosen_params = np.zeros((n, 3), dtype=np.float64)

    rel_offsets = [
        (dyi, dti, dfi)
        for dyi in range(-5, 6)
        for dti in range(-2, 3)
        for dfi in range(-1, 2)
    ]

    # Extra halfway-line points (x = 0) to boost sub-pixel halfway-line lock when near midfield!
    halfway_homog = np.column_stack([np.zeros(45), np.linspace(-hw, hw, 45), np.ones(45)])

    def _polish_continuous(idx_f: int, y0: float, t0: float, f0: float) -> tuple[float, float, float, float]:
        """Sub-degree continuous coordinate refinement against chalk distance transform + reverse Chamfer."""
        dt_o = dt_by_idx.get(idx_f)
        o_uv = obsuv_by_idx.get(idx_f)
        if dt_o is None or o_uv is None or len(o_uv) < 16:
            return y0, t0, f0, 0.15  # low chalk confidence -> trust optical flow in RTS smoother

        pts_eval = np.vstack([homog_pts, halfway_homog]) if abs(y0) <= math.radians(24.0) else homog_pts

        def eval_c(yc: float, tc: float, fc: float) -> float:
            prior = 0.45 * (((yc - y0) / math.radians(2.2)) ** 2 + ((tc - t0) / math.radians(1.6)) ** 2 + ((fc - f0) / (130.0 * f_scale)) ** 2)
            _, H_p2i = ptz_homography(w, h, yc, tc, fc, cam_pos=cam_pos)
            pr = pts_eval @ H_p2i.T
            vz = pr[:, 2] > 1e-3
            if vz.sum() < 14:
                return 1e6
            uv = pr[vz, :2] / pr[vz, 2:3]
            ix, iy = np.rint(uv[:, 0]).astype(int), np.rint(uv[:, 1]).astype(int)
            in_i = (ix >= 4) & (ix < w - 4) & (iy >= 4) & (iy < sb_lim)
            if in_i.sum() < 14:
                return 1e6
            fwd = float(dt_o[iy[in_i], ix[in_i]].mean())
            vis = uv[in_i].astype(np.float32)
            d2 = np.min((o_uv[:, None, 0] - vis[None, :, 0]) ** 2 + (o_uv[:, None, 1] - vis[None, :, 1]) ** 2, axis=1)
            rev = float(np.mean(np.minimum(np.sqrt(d2) / f_scale, 32.0)))
            return fwd + rev + prior

        by, bt, bf = y0, t0, f0
        best_sc = eval_c(by, bt, bf)
        for sy, st, sf in ((0.55, 0.35, 34.0 * f_scale), (0.16, 0.10, 10.0 * f_scale)):
            for dy in (-sy, 0.0, sy):
                for dt_ in (-st, 0.0, st):
                    for df in (-sf, 0.0, sf):
                        if dy == 0.0 and dt_ == 0.0 and df == 0.0:
                            continue
                        cy = float(np.clip(by + math.radians(dy), math.radians(-66.0), math.radians(66.0)))
                        ct = float(np.clip(bt + math.radians(dt_), math.radians(7.0), math.radians(27.0)))
                        cf = float(np.clip(bf + df, 540.0 * f_scale, 2350.0 * f_scale))
                        sc = eval_c(cy, ct, cf)
                        if sc < best_sc:
                            best_sc, by, bt, bf = sc, cy, ct, cf
        # Measurement confidence weight in [0.2 .. 1.0] based on chalk line richness & low Chamfer residual
        conf_w = float(np.clip((len(o_uv) / 95.0) * math.exp(-max(0.0, best_sc - 3.5) / 14.0), 0.18, 1.0))
        return by, bt, bf, conf_w

    for seg in segments:
        if not seg.usable:
            continue
        a, b = seg.start_frame, seg.end_frame
        seg_len = b - a + 1
        dp = np.full((seg_len, S), 1e9, dtype=np.float64)
        back = np.zeros((seg_len, S), dtype=np.int32)
        dp[0] = obs_costs[a]
        s_prev_ids = np.arange(S, dtype=np.int32)

        for t_loc in range(1, seg_len):
            g_idx = a + t_loc
            du, dv, sc_z = flow_du[g_idx], flow_dv[g_idx], flow_scale[g_idx]

            pred_yaw = states_arr[:, 0] - du / states_arr[:, 2]
            pred_tilt = states_arr[:, 1] - dv / states_arr[:, 2]
            pred_foc = states_arr[:, 2] * sc_z

            c_yi = np.clip(np.rint((pred_yaw - yaw_grid[0]) / yaw_step_rad).astype(np.int32), 0, NY - 1)
            c_ti = np.clip(np.rint((pred_tilt - tilt_grid[0]) / tilt_step_rad).astype(np.int32), 0, NT - 1)
            c_fi = np.argmin(np.abs(focal_grid[None, :] - pred_foc[:, None]), axis=1).astype(np.int32)

            prev_dp = dp[t_loc - 1]
            cur_dp = np.full(S, 1e9, dtype=np.float64)
            cur_bk = np.zeros(S, dtype=np.int32)

            for dyi, dti, dfi in rel_offsets:
                nyi = c_yi + dyi
                nti = c_ti + dti
                nfi = c_fi + dfi
                valid = (nyi >= 0) & (nyi < NY) & (nti >= 0) & (nti < NT) & (nfi >= 0) & (nfi < NF)
                if not valid.any():
                    continue
                v_prev = s_prev_ids[valid]
                v_next = ijk_to_sid[nyi[valid], nti[valid], nfi[valid]]
                ok = v_next >= 0
                if not ok.any():
                    continue
                v_prev = v_prev[ok]
                v_next = v_next[ok]

                dy_err = (states_arr[v_next, 0] - pred_yaw[v_prev]) / math.radians(1.4)
                dt_err = (states_arr[v_next, 1] - pred_tilt[v_prev]) / math.radians(1.1)
                df_err = (states_arr[v_next, 2] - pred_foc[v_prev]) / (75.0 * f_scale)
                cand_cost = prev_dp[v_prev] + 5.5 * (dy_err ** 2 + dt_err ** 2 + df_err ** 2)

                # O(N) C-level atomic scatter-min (zero sorting overhead!)
                np.minimum.at(cur_dp, v_next, cand_cost)
                hit = cand_cost == cur_dp[v_next]
                if hit.any():
                    cur_bk[v_next[hit]] = v_prev[hit]

            dp[t_loc] = cur_dp + obs_costs[g_idx]
            back[t_loc] = cur_bk

        path_s = [int(np.argmin(dp[-1]))]
        for t_loc in range(seg_len - 1, 0, -1):
            path_s.append(int(back[t_loc, path_s[-1]]))
        path_s.reverse()

        # Sub-degree continuous coordinate polish on every frame with visible chalk markings
        pol = np.zeros((seg_len, 3), dtype=np.float64)
        meas_w = np.zeros(seg_len, dtype=np.float64)
        for t_loc in range(seg_len):
            y0, t0, f0 = states_arr[path_s[t_loc]]
            by, bt, bf, cw = _polish_continuous(a + t_loc, float(y0), float(t0), float(f0))
            pol[t_loc] = (by, bt, bf)
            meas_w[t_loc] = cw

        # Lag-Free Forward-Backward Optical-Flow Kalman RTS Smoother!
        # Uses exact measured grass optical flow `(du, dv, scale)` as the kinematic transition
        # so fast camera pans have ZERO lag while stationary/slow pans have ZERO grid jitter!
        if seg_len >= 2:
            q_var = np.array([math.radians(0.45) ** 2, math.radians(0.30) ** 2, (22.0 * f_scale) ** 2])
            r_base = np.array([math.radians(0.55) ** 2, math.radians(0.40) ** 2, (32.0 * f_scale) ** 2])

            xf = np.zeros((seg_len, 3), dtype=np.float64)
            Pf = np.zeros((seg_len, 3), dtype=np.float64)
            xp = np.zeros((seg_len, 3), dtype=np.float64)
            Pp = np.zeros((seg_len, 3), dtype=np.float64)

            xf[0] = pol[0]
            Pf[0] = r_base / max(0.2, meas_w[0])
            for t_loc in range(1, seg_len):
                g_idx = a + t_loc
                f_prev = max(450.0 * f_scale, xf[t_loc - 1, 2])
                step_delta = np.array([
                    -flow_du[g_idx] / f_prev,
                    -flow_dv[g_idx] / f_prev,
                    xf[t_loc - 1, 2] * (flow_scale[g_idx] - 1.0),
                ])
                xp[t_loc] = xf[t_loc - 1] + step_delta
                Pp[t_loc] = Pf[t_loc - 1] + q_var
                R_t = r_base / max(0.15, meas_w[t_loc])
                K_gain = Pp[t_loc] / (Pp[t_loc] + R_t)
                xf[t_loc] = xp[t_loc] + K_gain * (pol[t_loc] - xp[t_loc])
                Pf[t_loc] = (1.0 - K_gain) * Pp[t_loc]

            # Rauch-Tung-Striebel backward pass (zero phase lag!)
            xs = xf.copy()
            for t_loc in range(seg_len - 2, -1, -1):
                C_rts = Pf[t_loc] / np.maximum(1e-12, Pp[t_loc + 1])
                xs[t_loc] = xf[t_loc] + C_rts * (xs[t_loc + 1] - xp[t_loc + 1])
            chosen_params[a : b + 1] = xs
        else:
            chosen_params[a : b + 1] = pol

    mappings: list[FrameMapping] = []
    for sid, seg in enumerate(segments):
        for f in range(seg.start_frame, seg.end_frame + 1):
            if not seg.usable:
                mappings.append(FrameMapping(None, float("inf"), False, sid))
                continue
            yr, tr, fc = chosen_params[f]
            H_i2p, _ = ptz_homography(w, h, float(yr), float(tr), float(fc), cam_pos=cam_pos)
            mappings.append(FrameMapping(H_i2p, 0.9, True, sid))

    return mappings, segments, cam_pos


def _extract_jersey_feature(
    bgr: np.ndarray,
    box: tuple[float, float, float, float],
    grass_med_lab: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return `(feature_vec [L70, a, b, hue, sat, blue_minus_red], median_bgr)` of non-grass torso."""
    h, w = bgr.shape[:2]
    x1, y1, x2, y2 = box[:4]
    bw, bh = x2 - x1, y2 - y1
    cx1 = max(0, int(round(x1 + 0.22 * bw)))
    cx2 = min(w, int(round(x1 + 0.78 * bw)))
    cy1 = max(0, int(round(y1 + 0.14 * bh)))
    cy2 = min(h, int(round(y1 + 0.46 * bh)))
    if cx2 - cx1 < 2 or cy2 - cy1 < 2:
        return None
    crop_bgr = bgr[cy1:cy2, cx1:cx2]
    clab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB).astype(np.float32).reshape(-1, 3)
    chsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV).astype(np.float32).reshape(-1, 3)
    fg = np.linalg.norm(clab - grass_med_lab, axis=1) > 12.0
    if fg.sum() < 3:
        fg = np.ones(len(clab), dtype=bool)
    l_fg = clab[fg]
    h_fg = chsv[fg]
    b_fg = crop_bgr.reshape(-1, 3)[fg].astype(np.float32)

    L70 = float(np.percentile(l_fg[:, 0], 70))
    a_m = float(np.median(l_fg[:, 1]))
    b_m = float(np.median(l_fg[:, 2]))
    hue_m = float(np.median(h_fg[:, 0]))
    sat_m = float(np.median(h_fg[:, 1]))
    b_minus_r = float(np.median(b_fg[:, 0] - b_fg[:, 2]))
    feat = np.array([L70, a_m, b_m, hue_m, sat_m, b_minus_r], dtype=np.float32)
    med_bgr = np.median(b_fg, axis=0)
    return feat, med_bgr


def _bgr_to_vivid_hex(bgr_vec: np.ndarray, default_hex: str) -> str:
    b, g, r = float(bgr_vec[0]), float(bgr_vec[1]), float(bgr_vec[2])
    # Map muted sun-washed broadcast RGB to crisp high-contrast SofaScore team colours
    if b - r >= 10.0:
        return "#374df5"
    if r - b >= 14.0:
        return "#ef4444"
    if g - max(r, b) >= 14.0:
        return "#00b16a"
    lum = (r + g + b) / 3.0
    if lum >= 135.0:
        return default_hex
    r_i = int(np.clip(lum + 1.85 * (r - lum), 36, 245))
    g_i = int(np.clip(lum + 1.85 * (g - lum), 36, 245))
    b_i = int(np.clip(lum + 1.85 * (b - lum), 36, 245))
    if max(r_i, g_i, b_i) - min(r_i, g_i, b_i) < 35:
        return default_hex
    return f"#{r_i:02x}{g_i:02x}{b_i:02x}"


def _fit_kit_classifier(
    dets: pd.DataFrame,
    frames_lookup: dict[int, np.ndarray],
    turf_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, float]],
    mappings: list[FrameMapping],
    pitch_length: float = 105.0,
    pitch_width: float = 68.0,
):
    """Learn unsupervised 2-team + referee kit model across the video and classify every detection."""
    hl, hw = pitch_length / 2.0, pitch_width / 2.0
    people = dets.loc[dets.cls.ne("ball")].copy()
    if people.empty:
        return [], {"home_colour": "#ef4444", "away_colour": "#3b82f6"}

    records = []
    for row in people.itertuples():
        f_i = int(row.frame)
        if f_i >= len(mappings) or not mappings[f_i].usable or mappings[f_i].H is None:
            continue
        bgr = frames_lookup.get(f_i)
        if bgr is None:
            continue
        h_img, w_img = bgr.shape[:2]
        bh = float(row.y2 - row.y1)
        if row.y1 <= 2.0 and bh < 14.0 and float(row.confidence) < 0.50:
            continue
        cx_px = 0.5 * ( float(row.x1) + float(row.x2) )
        xm, ym = project(mappings[f_i].H, np.array([[cx_px, float(row.y2)]]))[0]
        if not (np.isfinite([xm, ym]).all() and abs(xm) <= hl + 0.35 and abs(ym) <= hw - 0.35):
            continue
        turf_m, _, g_med, _ = turf_cache[f_i]
        ix_c = min(w_img - 1, max(0, int(round(cx_px))))
        iy_foot = min(h_img - 1, max(0, int(round(row.y2))))
        iy_head = min(h_img - 1, max(0, int(round(row.y1))))
        # Reject far-sideline bench substitutes/coaches standing against stadium wall/banners
        # (never reject bottom-of-frame players whose feet overlap the TV scoreboard bar!)
        if iy_foot < int(h_img * 0.835) and turf_m[iy_foot, ix_c] == 0:
            continue
        if ym <= -hw + 1.85 and (turf_m[iy_head, ix_c] == 0 or float(row.confidence) < 0.72):
            continue
        jf = _extract_jersey_feature(bgr, (row.x1, row.y1, row.x2, row.y2), g_med)
        if jf is None:
            continue
        feat, med_bgr = jf
        # Require yellow jersey to be markedly yellower & brighter than dry olive grass (prevents tiny distant grass-mixed crops from becoming fake referees)
        is_yellow_cand = bool(
            16.0 <= feat[3] <= 42.0
            and feat[4] >= 80.0
            and feat[2] >= max(154.0, float(g_med[2]) + 11.0)
            and feat[0] >= 158.0
        )
        records.append((f_i, float(row.x1), float(row.y1), float(row.x2), float(row.y2), float(row.confidence), float(xm), float(ym), feat, med_bgr, is_yellow_cand))

    if not records:
        return [], {"home_colour": "#ef4444", "away_colour": "#3b82f6"}

    # Yellow is referee ONLY if < 24% of confident interior pitch detections wear yellow (otherwise one team wears yellow!)
    interior_recs = [r for r in records if r[5] >= 0.62 and abs(r[6]) <= hl - 1.5 and abs(r[7]) <= hw - 2.5]
    ref_pool = interior_recs if len(interior_recs) >= 10 else records
    yellow_frac = sum(1 for r in ref_pool if r[10]) / len(ref_pool)
    yellow_is_ref = yellow_frac < 0.24

    non_ref_feats = np.array(
        [
            [0.9 * r[8][0], 1.35 * r[8][1], 1.35 * r[8][2], 0.8 * r[8][5]]
            for r in records
            if not (yellow_is_ref and r[10]) and r[5] >= 0.45
        ],
        dtype=np.float32,
    )
    if len(non_ref_feats) < 6:
        non_ref_feats = np.array([[0.9 * r[8][0], 1.35 * r[8][1], 1.35 * r[8][2], 0.8 * r[8][5]] for r in records], dtype=np.float32)

    # Deterministic 2-means clustering seeded along principal colour axis (15th vs 85th percentile)
    proj_axis = non_ref_feats[:, 0] - non_ref_feats[:, 3]  # high L - blue_dom (White/Red vs Dark/Blue)
    c0 = np.median(non_ref_feats[proj_axis >= np.percentile(proj_axis, 75)], axis=0)
    c1 = np.median(non_ref_feats[proj_axis <= np.percentile(proj_axis, 25)], axis=0)
    for _ in range(15):
        d0 = np.linalg.norm(non_ref_feats - c0, axis=1)
        d1 = np.linalg.norm(non_ref_feats - c1, axis=1)
        m0 = d0 <= d1
        if m0.any() and (~m0).any():
            c0 = non_ref_feats[m0].mean(axis=0)
            c1 = non_ref_feats[~m0].mean(axis=0)

    # Assign c0 -> home (brighter/warmer kit), c1 -> away (cooler/darker kit), consistent across clips
    bgr0, bgr1 = [], []
    classified = []
    for f_i, x1, y1, x2, y2, conf, xm, ym, feat, med_bgr, is_yel in records:
        if yellow_is_ref and is_yel:
            role = "referee"
        else:
            vec = np.array([0.9 * feat[0], 1.35 * feat[1], 1.35 * feat[2], 0.8 * feat[5]], dtype=np.float32)
            if float(np.linalg.norm(vec - c0)) <= float(np.linalg.norm(vec - c1)):
                role = "home"
                bgr0.append(med_bgr)
            else:
                role = "away"
                bgr1.append(med_bgr)
        classified.append((f_i, x1, y1, x2, y2, conf, xm, ym, role, feat[:3]))

    home_hex = _bgr_to_vivid_hex(np.median(bgr0, axis=0), "#ef4444") if bgr0 else "#ef4444"
    away_hex = _bgr_to_vivid_hex(np.median(bgr1, axis=0), "#2563eb") if bgr1 else "#2563eb"
    if home_hex == away_hex:
        home_hex, away_hex = "#ef4444", "#2563eb"

    return classified, {"home_colour": home_hex, "away_colour": away_hex}


class PitchKalmanTracker:
    """2D Pitch-Metre Constant-Velocity + Jersey-Appearance Multi-Object Tracker."""

    def __init__(self, fps: float):
        self.fps = max(0.5, float(fps))
        self.dt = 1.0 / self.fps
        self.next_id = 1
        self.tracks: list[dict] = []

    def step(
        self,
        frame_idx: int,
        detections: list[tuple[float, float, float, str, np.ndarray]],
        fov_poly: np.ndarray | None,
    ) -> list[tuple[int, int, str, float, float, bool, float]]:
        """Update active pitch tracks with `(xm, ym, conf, role, lab)` detections for `frame_idx`."""
        # 1. Predict existing tracks forward by 1 frame with slight velocity damping
        for tr in self.tracks:
            tr["x"] += tr["vx"] * self.dt
            tr["y"] += tr["vy"] * self.dt
            tr["vx"] *= 0.86
            tr["vy"] *= 0.86
            tr["missed"] += 1

        # 2. Hungarian optimal assignment in 2D pitch metres + role + jersey LAB distance
        max_gate_m = 0.95 + 9.2 * self.dt  # physiological 33 km/h sprint ceiling + sub-metre foot jitter
        matched_tr: set[int] = set()
        matched_det: set[int] = set()

        if self.tracks and detections:
            cost = np.full((len(self.tracks), len(detections)), 1e6, dtype=np.float64)
            for ti, tr in enumerate(self.tracks):
                allow_m = max_gate_m + min(2.4, 1.05 * (tr["missed"] - 1))
                for di, (dx, dy, dconf, drole, dlab) in enumerate(detections):
                    if (tr["role"] == "referee") != (drole == "referee"):
                        continue
                    dist = math.hypot(dx - tr["x"], dy - tr["y"])
                    if dist > allow_m:
                        continue
                    role_pen = 0.0 if tr["role"] == drole else 3.8
                    lab_pen = 0.05 * float(np.linalg.norm(dlab - tr["lab"]))
                    cost[ti, di] = dist + role_pen + lab_pen

            r_ind, c_ind = linear_sum_assignment(cost)
            for ti, di in zip(r_ind, c_ind):
                if cost[ti, di] < 1e5:
                    matched_tr.add(int(ti))
                    matched_det.add(int(di))
                    dx, dy, dconf, drole, dlab = detections[di]
                    tr = self.tracks[ti]
                    # Estimate smoothed velocity from innovation
                    dt_eff = tr["missed"] * self.dt
                    inst_vx = float(np.clip((dx - (tr["x"] - tr["vx"] * self.dt)) / max(0.1, dt_eff), -9.8, 9.8))
                    inst_vy = float(np.clip((dy - (tr["y"] - tr["vy"] * self.dt)) / max(0.1, dt_eff), -9.8, 9.8))
                    tr["vx"] = 0.55 * inst_vx + 0.45 * tr["vx"]
                    tr["vy"] = 0.55 * inst_vy + 0.45 * tr["vy"]
                    tr["x"] = 0.82 * dx + 0.18 * tr["x"]
                    tr["y"] = 0.82 * dy + 0.18 * tr["y"]
                    tr["conf"] = dconf
                    tr["lab"] = 0.75 * tr["lab"] + 0.25 * dlab
                    tr["role_votes"][drole] = tr["role_votes"].get(drole, 0) + 1
                    tr["role"] = max(tr["role_votes"].items(), key=lambda kv: kv[1])[0]
                    tr["hits"] += 1
                    tr["missed"] = 0

        # 3. Spawn new tracks for unmatched confident on-pitch detections (n_init=1 so 0 players vanish!)
        for di, (dx, dy, dconf, drole, dlab) in enumerate(detections):
            if di in matched_det or dconf < 0.30:
                continue
            tid = self.next_id
            self.next_id += 1
            self.tracks.append(
                {
                    "id": tid,
                    "x": dx,
                    "y": dy,
                    "vx": 0.0,
                    "vy": 0.0,
                    "role": drole,
                    "role_votes": {drole: 1},
                    "lab": dlab.copy(),
                    "conf": dconf,
                    "hits": 1,
                    "missed": 0,
                }
            )
            matched_tr.add(len(self.tracks) - 1)

        # 4. Emit active observed tracks + 1-frame short occlusion bridges; prune lost tracks (>2.2s)
        max_missed = max(2, int(round(2.2 * self.fps)))
        out_rows: list[tuple[int, int, str, float, float, bool, float]] = []
        alive: list[dict] = []
        for tr in self.tracks:
            if tr["missed"] == 0:
                out_rows.append((frame_idx, tr["id"], tr["role"], tr["x"], tr["y"], True, tr["conf"]))
                alive.append(tr)
            elif tr["missed"] <= max_missed:
                # Bridge 1 missed frame as carried (observed=False) if track had >=2 hits
                if tr["missed"] == 1 and tr["hits"] >= 2 and abs(tr["x"]) <= 52.5 and abs(tr["y"]) <= 34.0:
                    out_rows.append((frame_idx, tr["id"], tr["role"], tr["x"], tr["y"], False, tr["conf"] * 0.7))
                alive.append(tr)
        self.tracks = alive
        return out_rows


def consolidate_squad_tracks(
    frames_df: pd.DataFrame, fps: float, max_players_per_team: int = 24
) -> pd.DataFrame:
    """Link non-overlapping same-team 2D pitch tracklets ONLY when kinematically reachable.

    Never force-merges unreachable tracklets across the pitch (eliminates teleportation
    trails and artificial >35 km/h speed spikes). Also prunes isolated 1-frame low-confidence
    spurious person detections.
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

        tracklets = []
        valid_raw_tids: set[int] = set()
        for tid, grp_all in sub.groupby("track_id", sort=False):
            grp_obs = grp_all.loc[grp_all.observed]
            if grp_obs.empty:
                continue
            if len(grp_obs) == 1 and float(grp_obs.confidence.iloc[0]) < 0.52:
                continue
            valid_raw_tids.add(int(tid))
            f_all = grp_all.frame.to_numpy(dtype=int)
            f_obs = grp_obs.frame.to_numpy(dtype=int)
            xy_obs = grp_obs[["x", "y"]].to_numpy(dtype=float)
            tracklets.append(
                {
                    "tid": int(tid),
                    "span_start": int(f_all[0]),
                    "span_end": int(f_all[-1]),
                    "start_f": int(f_obs[0]),
                    "end_f": int(f_obs[-1]),
                    "n": len(f_obs),
                    "start_xy": xy_obs[0],
                    "end_xy": xy_obs[-1],
                    "mean_xy": xy_obs.mean(axis=0),
                }
            )
        sub = sub.loc[sub.track_id.isin(valid_raw_tids)].copy()
        if sub.empty:
            continue

        tracklets.sort(key=lambda item: (-item["n"], item["start_f"]))
        slots: list[dict] = []
        tid_to_slot: dict[int, int] = {}

        for tr in tracklets:
            best_slot = None
            best_cost = float("inf")
            for s_idx, sl in enumerate(slots):
                # Strict non-interleaving temporal intervals (including 1-frame carried tails!)
                if any(not (p[5] < tr["span_start"] or p[4] > tr["span_end"]) for p in sl["segments"]):
                    continue
                prev_pts = [p for p in sl["segments"] if p[1] < tr["start_f"]]
                next_pts = [p for p in sl["segments"] if p[0] > tr["end_f"]]

                ok_link = True
                edge_dists = []
                if prev_pts:
                    p_seg = max(prev_pts, key=lambda item: item[1])
                    gap_p = tr["start_f"] - p_seg[1]
                    dt_p = gap_p / max(0.5, fps)
                    d_p = float(np.linalg.norm(tr["start_xy"] - p_seg[3]))
                    # Consecutive / short-gap frames: strict sprint bound (zero jump trails or speed spikes!).
                    # Long off-camera gaps (>3s, >=6 empty frames): re-link same tactical lane up to 28m.
                    allow_p = (0.9 + 6.2 * dt_p) if dt_p <= 3.0 else min(28.0, 14.0 + 1.3 * (dt_p - 3.0))
                    if d_p > allow_p:
                        ok_link = False
                    if dt_p > 3.0 and abs(float(tr["start_xy"][1] - p_seg[3][1])) > 11.5:
                        ok_link = False
                    edge_dists.append(d_p)
                if next_pts and ok_link:
                    n_seg = min(next_pts, key=lambda item: item[0])
                    gap_n = n_seg[0] - tr["end_f"]
                    dt_n = gap_n / max(0.5, fps)
                    d_n = float(np.linalg.norm(n_seg[2] - tr["end_xy"]))
                    allow_n = (0.9 + 6.2 * dt_n) if dt_n <= 3.0 else min(28.0, 14.0 + 1.3 * (dt_n - 3.0))
                    if d_n > allow_n:
                        ok_link = False
                    if dt_n > 3.0 and abs(float(n_seg[2][1] - tr["end_xy"][1])) > 11.5:
                        ok_link = False
                    edge_dists.append(d_n)
                if not ok_link:
                    continue

                slot_mean = sl["sum_xy"] / sl["count"]
                if abs(float(tr["mean_xy"][1] - slot_mean[1])) > 14.0:
                    continue
                zone_dist = float(np.linalg.norm(tr["mean_xy"] - slot_mean))
                cost = (min(edge_dists) if edge_dists else zone_dist) + 0.35 * zone_dist
                if cost < best_cost:
                    best_cost = cost
                    best_slot = s_idx

            seg_tuple = (
                tr["start_f"],
                tr["end_f"],
                tr["start_xy"],
                tr["end_xy"],
                tr["span_start"],
                tr["span_end"],
            )
            if best_slot is None:
                best_slot = len(slots)
                slots.append(
                    {
                        "segments": [seg_tuple],
                        "sum_xy": tr["mean_xy"] * tr["n"],
                        "count": tr["n"],
                    }
                )
            else:
                sl = slots[best_slot]
                sl["segments"].append(seg_tuple)
                sl["sum_xy"] += tr["mean_xy"] * tr["n"]
                sl["count"] += tr["n"]

            tid_to_slot[tr["tid"]] = best_slot

        slot_to_final = {idx: next_clean_id + idx for idx in range(len(slots))}
        next_clean_id += len(slots)

        sub["track_id"] = sub["track_id"].map(
            lambda t: slot_to_final.get(tid_to_slot.get(int(t), 0), next_clean_id)
        )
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
        # Consolidate fragmented referee/official tracklets into <=3 persistent official IDs
        others = others.sort_values(["frame", "confidence"], ascending=[True, False]).copy()
        ref_slots: list[set[int]] = []
        new_tids = []
        for r in others.itertuples():
            f_i = int(r.frame)
            placed = None
            for s_idx, fset in enumerate(ref_slots):
                if f_i not in fset:
                    placed = s_idx
                    fset.add(f_i)
                    break
            if placed is None and len(ref_slots) < 3:
                placed = len(ref_slots)
                ref_slots.append({f_i})
            new_tids.append(next_clean_id + (placed if placed is not None else 0))
        others["track_id"] = new_tids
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
    """End-to-end single-camera auto-extraction (Tiled RF-DETR + 3D PTZ Viterbi + Pitch Kalman)."""
    t_start = time.perf_counter()
    cv2.ocl.setUseOpenCL(False)
    video = Path(video).resolve()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Compile OpenVINO model BEFORE opening OpenCV VideoCapture (prevents Intel OpenCL driver lock).
    detector = OpenVinoRFDetrDetector(size=model_size, ov_device=ov_device, tiled=True)
    if progress:
        progress("Loading OpenVINO Multi-Scale RF-DETR on hardware accelerator", 0, 100)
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
            if progress and local_idx % 200 == 0:
                progress(f"Decoding video @ {eff_fps:.2f} Hz", local_idx, est_sampled)
        src_f += 1
    cap.release()

    n = len(sampled_frames)
    if n < 3:
        raise ValueError("Too few readable video frames")
    frames_lookup = dict(sampled_frames)

    # Step 1: Adaptive LAB turf mask pre-pass so non-pitch cutaways are skipped before GPU detection
    pre_turf: dict[int, np.ndarray] = {}
    candidate_frames: list[tuple[int, np.ndarray]] = []
    for f_idx, bgr in sampled_frames:
        turf_f, _, _, t_ratio = extract_turf_and_chalk(bgr, None)
        pre_turf[f_idx] = turf_f
        if t_ratio >= 0.24:
            candidate_frames.append((f_idx, bgr))

    # Step 2: Multi-Scale Tiled RF-DETR detection on all usable pitch frames (cached per clip window!)
    det_cache_path = out_dir / ".raw_dets.parquet"
    cache_meta_path = out_dir / ".raw_dets_meta.json"
    want_meta = {"video": str(video), "first": first_src_f, "last": last_src_f, "stride": stride, "n": n}
    dets = None
    if det_cache_path.is_file() and cache_meta_path.is_file():
        try:
            if json.loads(cache_meta_path.read_text(encoding="utf-8")) == want_meta:
                dets = pd.read_parquet(det_cache_path)
        except Exception:
            dets = None
    if dets is None:
        dets = detector.detect_sampled(
            candidate_frames,
            turf_by_frame=pre_turf,
            progress=(
                lambda done, tot: progress(
                    f"Tiled RF-DETR ({detector.active_device}) detecting all players & ball", done, tot
                )
            )
            if progress
            else None,
        )
        dets.to_parquet(det_cache_path, index=False)
        cache_meta_path.write_text(json.dumps(want_meta), encoding="utf-8")

    person_boxes_by_frame: dict[int, list[tuple[float, float, float, float, float]]] = {}
    if not dets.empty:
        for r in dets.loc[dets.cls == "person"].itertuples():
            person_boxes_by_frame.setdefault(int(r.frame), []).append(
                (float(r.x1), float(r.y1), float(r.x2), float(r.y2), float(r.confidence))
            )

    # Step 3: Player-masked MAD chalk-line extraction + Global 3D Tripod PTZ Viterbi calibration
    turf_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, float]] = {}
    for f_idx, bgr in sampled_frames:
        turf_cache[f_idx] = extract_turf_and_chalk(bgr, person_boxes_by_frame.get(f_idx))

    mappings, segments, cam_pos = estimate_ptz_homographies(
        sampled_frames,
        turf_cache,
        person_boxes_by_frame,
        105.0,
        68.0,
        progress=(
            lambda done, tot: progress("3D PTZ Camera & Chalk-Line Viterbi Calibration", done, tot)
        )
        if progress
        else None,
    )

    # Visible camera footprints & per-frame 3x3 homographies (for live video AI overlay!)
    view_rows = []
    poly_by_frame: dict[int, np.ndarray] = {}
    homog_stack = np.zeros((n, 3, 3), dtype=np.float32)
    for f, m in enumerate(mappings):
        if not m.usable or m.H is None:
            continue
        homog_stack[f] = m.H.astype(np.float32)
        poly = visible_polygon(m.H, width_px, height_px, 105.0, 68.0)
        if poly is not None:
            poly_by_frame[f] = poly
            view_rows.append((f, poly.astype(np.float32).ravel()))
    view_df = pd.DataFrame(view_rows, columns=["frame", "polygon"]).astype({"frame": "int32"})
    np.savez_compressed(
        out_dir / "homographies.npz",
        H_i2p=homog_stack,
        width_px=np.int32(width_px),
        height_px=np.int32(height_px),
    )

    # Step 4: Foreground Jersey Clustering + 2D Pitch-Space Kalman Tracking
    if progress:
        progress("Clustering kits & tracking players in 2D pitch coordinates", n // 2, n)

    classified, team_colours = _fit_kit_classifier(
        dets, frames_lookup, turf_cache, mappings, 105.0, 68.0
    )
    dets_2d_by_frame: dict[int, list[tuple[float, float, float, str, np.ndarray]]] = {}
    for f_i, _x1, _y1, _x2, _y2, conf, xm, ym, role, lab3 in classified:
        dets_2d_by_frame.setdefault(f_i, []).append((xm, ym, conf, role, lab3))

    final_rows = []
    for seg in segments:
        if not seg.usable:
            continue
        tracker = PitchKalmanTracker(eff_fps)
        for f in range(seg.start_frame, seg.end_frame + 1):
            t_rows = tracker.step(f, dets_2d_by_frame.get(f, []), poly_by_frame.get(f))
            for f_out, tid, role, xm, ym, obs_flag, c_val in t_rows:
                final_rows.append(
                    (f_out, f_out / eff_fps, tid, role, float(xm), float(ym), bool(obs_flag), float(c_val))
                )

    # Step 5: Kinematic Viterbi Ball Trajectory (`select_ball`) + short <=1.5s flight interpolation
    ball_dets = dets.copy(deep=False)
    ball_dets.attrs.update(pitch_length=105.0, pitch_width=68.0)
    ball = select_ball(ball_dets, mappings, eff_fps)

    # Filter sideline-bench static ball false positives (|y| > 33.2m) & 1-frame V-spike grass-glint outliers!
    if not ball.empty:
        ball = ball.loc[ball.y.abs() <= 33.2].copy()
        ball = ball.sort_values("frame").drop_duplicates("frame").reset_index(drop=True)
        # V-spike Hampel filter: discard 1-frame spikes jumping >6.5m out and >6.5m back with no player within 2.2m
        player_xy_by_f: dict[int, list[tuple[float, float]]] = {}
        for r_p in final_rows:
            if r_p[6]:  # observed player
                player_xy_by_f.setdefault(int(r_p[0]), []).append((float(r_p[4]), float(r_p[5])))
        b_list = list(ball.itertuples())
        cleaned_b = []
        for k, br in enumerate(b_list):
            if 0 < k < len(b_list) - 1:
                prv, nxt = b_list[k - 1], b_list[k + 1]
                dt_tot = (int(nxt.frame) - int(prv.frame)) / eff_fps
                if 0 < dt_tot <= 3.0 and float(br.confidence) < 0.48:
                    alpha_k = (int(br.frame) - int(prv.frame)) / max(1, int(nxt.frame) - int(prv.frame))
                    lin_x = float(prv.x) + alpha_k * (float(nxt.x) - float(prv.x))
                    lin_y = float(prv.y) + alpha_k * (float(nxt.y) - float(prv.y))
                    dev = math.hypot(float(br.x) - lin_x, float(br.y) - lin_y)
                    p_near = player_xy_by_f.get(int(br.frame), [])
                    near_d = min((math.hypot(px - float(br.x), py - float(br.y)) for px, py in p_near), default=99.0)
                    if dev >= 6.0 and near_d > 2.2:
                        continue  # drop false 1-frame grass-speck outlier!
            cleaned_b.append(br)

        bridged_ball = []
        max_gap_f = max(2, int(round(1.6 * eff_fps)))
        for idx_b, r in enumerate(cleaned_b):
            bridged_ball.append((int(r.frame), float(r.x), float(r.y), bool(r.observed), float(r.confidence)))
            if idx_b + 1 < len(cleaned_b):
                nxt = cleaned_b[idx_b + 1]
                gap = int(nxt.frame) - int(r.frame)
                if 1 < gap <= max_gap_f and mappings[int(r.frame)].segment_id == mappings[int(nxt.frame)].segment_id:
                    dist_b = math.hypot(float(nxt.x) - float(r.x), float(nxt.y) - float(r.y))
                    if dist_b / (gap / eff_fps) <= 32.0:
                        for g_step in range(1, gap):
                            alpha = g_step / gap
                            gf = int(r.frame) + g_step
                            bridged_ball.append(
                                (
                                    gf,
                                    float(r.x) + alpha * (float(nxt.x) - float(r.x)),
                                    float(r.y) + alpha * (float(nxt.y) - float(r.y)),
                                    True,
                                    round(0.5 * (float(r.confidence) + float(nxt.confidence)), 3),
                                )
                            )
        for bf_i, bx_m, by_m, b_obs, b_conf in bridged_ball:
            final_rows.append((bf_i, bf_i / eff_fps, 0, "ball", bx_m, by_m, b_obs, b_conf))

    meta = MatchMeta(
        fps=eff_fps,
        home=TeamMeta(home_name, team_colours["home_colour"]),
        away=TeamMeta(away_name, team_colours["away_colour"]),
        source=f"Single-Camera 3D-PTZ Tiled RF-DETR ({detector.active_device}, {eff_fps:.1f} Hz)",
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
    obs_players_per_f = (
        clip.frames.loc[clip.frames.observed & clip.frames.role.isin(["home", "away"])]
        .groupby("frame")
        .size()
    )
    diag = {
        "accelerator": detector.active_device,
        "tripod_cam_pos_m": [round(c, 2) for c in cam_pos],
        "video_duration_s": round((last_src_f - first_src_f + 1) / src_fps, 1),
        "sampled_frames": n,
        "usable_frames": len(candidate_frames),
        "effective_fps": round(eff_fps, 2),
        "mean_visible_players_per_frame": round(float(obs_players_per_f.mean()), 2) if not obs_players_per_f.empty else 0.0,
        "people_tracks": int(clip.frames.loc[clip.frames.role.ne("ball"), "track_id"].nunique()),
        "ball_frames": int((clip.frames.role == "ball").sum()),
        "elapsed_seconds": elapsed,
    }
    (out_dir / "auto_extract_report.json").write_text(
        json.dumps(diag, indent=2) + "\n", encoding="utf-8"
    )
    if progress:
        progress("Complete", n, n)
    return clip, diag
