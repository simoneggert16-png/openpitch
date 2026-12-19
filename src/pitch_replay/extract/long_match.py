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
    roll_rad: float = 0.0,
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

    if abs(roll_rad) > 1e-9:
        cr, sr = math.cos(roll_rad), math.sin(roll_rad)
        right, down = cr * right - sr * down, sr * right + cr * down

    R = np.vstack([right, down, fwd])
    t = -R @ np.asarray(cam_pos, dtype=np.float64)
    K = np.array([[focal_px, 0.0, w / 2.0], [0.0, focal_px, h / 2.0], [0.0, 0.0, 1.0]])

    H_p2i = K @ np.column_stack([R[:, 0], R[:, 1], t])
    H_i2p = np.linalg.inv(H_p2i)
    return H_i2p / H_i2p[2, 2], H_p2i / H_p2i[2, 2]


def _build_oriented_pitch_model(
    length: float = 105.0, width: float = 68.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(pts_xy, tangents_xy, line_group_id)` along all FIFA regulation pitch markings.

    `line_group_id` tags straight lines:
      0 = curved markings (centre circle, penalty arcs)
      1 = far touchline (y = -W/2)
      2 = near touchline (y = +W/2)
      3 = left goal line (x = -L/2)
      4 = right goal line (x = +L/2)
      5 = halfway line (x = 0)
      6 = left penalty-area vertical front line (x = -L/2 + 16.5)
      7 = right penalty-area vertical front line (x = +L/2 - 16.5)
      8 = other straight box lines (horizontal penalty/6-yard edges & 6-yard verticals)
    """
    hl, hw = length / 2.0, width / 2.0
    pts: list[tuple[float, float]] = []
    tans: list[tuple[float, float]] = []
    gids: list[int] = []

    def add_seg(x1: float, y1: float, x2: float, y2: float, gid: int, step: float = 0.75) -> None:
        dist = math.hypot(x2 - x1, y2 - y1)
        if dist < 1e-6:
            return
        tx, ty = (x2 - x1) / dist, (y2 - y1) / dist
        n = max(2, int(dist / step) + 1)
        for t in np.linspace(0.0, 1.0, n):
            pts.append((x1 + t * (x2 - x1), y1 + t * (y2 - y1)))
            tans.append((tx, ty))
            gids.append(gid)

    add_seg(-hl, -hw, hl, -hw, 1)
    add_seg(-hl, hw, hl, hw, 2)
    add_seg(-hl, -hw, -hl, hw, 3)
    add_seg(hl, -hw, hl, hw, 4)
    add_seg(0.0, -hw, 0.0, hw, 5)
    for a in np.linspace(0.0, 2.0 * math.pi, 96, endpoint=False):
        pts.append((9.15 * math.cos(a), 9.15 * math.sin(a)))
        tans.append((-math.sin(a), math.cos(a)))
        gids.append(0)

    arc_ang = math.acos(5.5 / 9.15)
    for s in (-1, 1):
        gx = s * hl
        for depth, half_w in ((16.5, 20.16), (5.5, 9.16)):
            px = gx - s * depth
            add_seg(gx, -half_w, px, -half_w, 8)
            add_seg(gx, half_w, px, half_w, 8)
            v_gid = (6 if s == -1 else 7) if depth > 10.0 else 8
            add_seg(px, -half_w, px, half_w, v_gid)
        ps_x = gx - s * 11.0
        angs = (
            np.linspace(-arc_ang, arc_ang, 32)
            if s == -1
            else np.linspace(math.pi - arc_ang, math.pi + arc_ang, 32)
        )
        for a in angs:
            pts.append((ps_x + 9.15 * math.cos(a), 9.15 * math.sin(a)))
            tans.append((-math.sin(a), math.cos(a)))
            gids.append(0)
    return (
        np.asarray(pts, dtype=np.float64),
        np.asarray(tans, dtype=np.float64),
        np.asarray(gids, dtype=np.int32),
    )


def _build_pitch_sample_points_oriented(
    length: float = 105.0, width: float = 68.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(pts_xy, tangents_xy, is_straight_line_flag)`."""
    pts_xy, tans_xy, gids = _build_oriented_pitch_model(length, width)
    return pts_xy, tans_xy, gids > 0


def _build_pitch_sample_points(length: float = 105.0, width: float = 68.0) -> np.ndarray:
    """Dense 0.75m sample points along all FIFA regulation pitch markings."""
    pts_xy, _, _ = _build_oriented_pitch_model(length, width)
    return pts_xy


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
    # Subtract solid >=9x9 non-line stadium banner blobs while preserving intersecting thin chalk lines!
    fat_k = max(9, int(round(9 * max(1.0, w / 640.0))))
    fat_core = cv2.erode(bridged, np.ones((fat_k, fat_k), np.uint8))
    if (fat_core > 0).any():
        fat_mask = cv2.dilate(fat_core, np.ones((fat_k + 4, fat_k + 4), np.uint8))
        bridged = np.where(fat_mask > 0, 0, bridged).astype(np.uint8)
    turf_near = cv2.dilate(turf, np.ones((11, 11), np.uint8))
    nl2, lbl2, st2, _ = cv2.connectedComponentsWithStats(bridged)
    clean_lines = np.zeros_like(bridged)
    min_span = max(12, int(round(w * 0.022)))
    for idx in range(1, nl2):
        bw = int(st2[idx, cv2.CC_STAT_WIDTH])
        bh = int(st2[idx, cv2.CC_STAT_HEIGHT])
        area = int(st2[idx, cv2.CC_STAT_AREA])
        if max(bw, bh) >= min_span and area >= 9:
            comp = lbl2 == idx
            if (turf_near[comp] > 0).mean() >= 0.30:
                clean_lines[comp] = 255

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

        if self.ov_device.upper() == "CPU":
            target = "CPU"
        else:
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


def _project_rect_top_horizon(
    w: int,
    h: int,
    yaw_rad: float,
    tilt_rad: float,
    focal_px: float,
    cam_pos: tuple[float, float, float],
    x_lim: float,
    y_lim: float,
    u_cols: np.ndarray,
) -> np.ndarray:
    """Return topmost projected image row `v(u)` of `[-x_lim, x_lim] x [-y_lim, y_lim]` at `u_cols`."""
    fx = math.sin(yaw_rad) * math.cos(tilt_rad)
    fy = -math.cos(yaw_rad) * math.cos(tilt_rad)
    fz = -math.sin(tilt_rad)
    fwd = np.array([fx, fy, fz], dtype=np.float64)
    fwd /= np.linalg.norm(fwd)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(world_up, fwd)
    right /= np.linalg.norm(right)
    down = np.cross(right, fwd)
    R = np.vstack([right, down, fwd])
    t = -R @ np.asarray(cam_pos, dtype=np.float64)

    corners = np.array(
        [[-x_lim, -y_lim, 0.0], [x_lim, -y_lim, 0.0], [x_lim, y_lim, 0.0], [-x_lim, y_lim, 0.0]],
        dtype=np.float64,
    )
    cam_pts = (corners @ R.T) + t[None, :]

    # Sutherland-Hodgman clip against z_cam >= 0.25m in front of camera
    z_min = 0.25
    clipped: list[np.ndarray] = []
    m = len(cam_pts)
    for i in range(m):
        a = cam_pts[i]
        b = cam_pts[(i + 1) % m]
        in_a = a[2] >= z_min
        in_b = b[2] >= z_min
        if in_a and in_b:
            clipped.append(b)
        elif in_a and not in_b:
            alpha = (z_min - a[2]) / (b[2] - a[2])
            clipped.append(a + alpha * (b - a))
        elif (not in_a) and in_b:
            alpha = (z_min - a[2]) / (b[2] - a[2])
            clipped.append(a + alpha * (b - a))
            clipped.append(b)

    out = np.full(len(u_cols), float(h), dtype=np.float32)
    if len(clipped) < 3:
        return out

    c_arr = np.asarray(clipped, dtype=np.float64)
    uv = np.column_stack(
        [
            focal_px * (c_arr[:, 0] / c_arr[:, 2]) + w * 0.5,
            focal_px * (c_arr[:, 1] / c_arr[:, 2]) + h * 0.5,
        ]
    )
    k_len = len(uv)
    u_f = u_cols.astype(np.float64)
    for i in range(k_len):
        u0, v0 = uv[i]
        u1, v1 = uv[(i + 1) % k_len]
        du = u1 - u0
        if abs(du) < 1e-6:
            hit = np.abs(u_f - u0) <= 0.5
            if hit.any():
                out[hit] = np.minimum(out[hit], float(min(v0, v1)))
            continue
        lo, hi = (u0, u1) if u0 <= u1 else (u1, u0)
        hit = (u_f >= lo) & (u_f <= hi)
        if hit.any():
            alpha = (u_f[hit] - u0) / du
            v_interp = (v0 + alpha * (v1 - v0)).astype(np.float32)
            out[hit] = np.minimum(out[hit], v_interp)
    return out


def _project_oriented_points(
    H_p2i: np.ndarray,
    homog_pts: np.ndarray,
    tangents_xy: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project 2D pitch sample points & tangents to `(vz_mask, uv_float, orient_bin_0_to_3)`."""
    pr = homog_pts @ H_p2i.T
    vz = pr[:, 2] > 1e-3
    if not vz.any():
        return vz, np.empty((0, 2), dtype=np.float64), np.empty(0, dtype=np.int32)
    uv = pr[vz, :2] / pr[vz, 2:3]
    dp = tangents_xy[vz] @ H_p2i[:, :2].T
    du = dp[:, 0] - uv[:, 0] * dp[:, 2]
    dv = dp[:, 1] - uv[:, 1] * dp[:, 2]
    theta = np.arctan2(dv, du) % math.pi
    bins = (np.rint(theta / (math.pi / 4.0)).astype(np.int32)) % 4
    return vz, uv, bins


def _compute_oriented_chalk_dt4(
    gray: np.ndarray,
    clines: np.ndarray,
    f_scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute 4-channel oriented distance transform `dt4[0..3]` and per-pixel tangent `theta`."""
    h, w = clines.shape[:2]
    sig = gray.astype(np.float32) + 0.35 * cv2.GaussianBlur(clines.astype(np.float32), (3, 3), 0.8)
    gx = cv2.Sobel(sig, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(sig, cv2.CV_32F, 0, 1, ksize=3)
    jxx = cv2.GaussianBlur(gx * gx, (5, 5), 1.1)
    jxy = cv2.GaussianBlur(gx * gy, (5, 5), 1.1)
    jyy = cv2.GaussianBlur(gy * gy, (5, 5), 1.1)
    theta = (0.5 * np.arctan2(-2.0 * jxy, jyy - jxx)) % math.pi
    coh = np.hypot(2.0 * jxy, jyy - jxx) / (jxx + jyy + 1e-5)

    chalk_bool = clines > 0
    dt4 = np.full((4, h, w), 32.0, dtype=np.float32)
    if not chalk_bool.any():
        return dt4, theta

    half_tol = math.radians(34.0)
    junction = chalk_bool & (coh < 0.16)
    for b in range(4):
        c_ang = b * (math.pi / 4.0)
        adiff = np.abs(((theta - c_ang + 0.5 * math.pi) % math.pi) - 0.5 * math.pi)
        mask_b = (chalk_bool & (adiff <= half_tol)) | junction
        if mask_b.any():
            inv_b = np.where(mask_b, 0, 255).astype(np.uint8)
            dt4[b] = np.minimum(cv2.distanceTransform(inv_b, cv2.DIST_L2, 3), 32.0 * f_scale) / f_scale
    return dt4, theta


def _measure_grass_horizon(turf_filled: np.ndarray, u_cols: np.ndarray) -> np.ndarray:
    """Measure top grass boundary `v_top(u)` across horizontal columns `u_cols`."""
    h = turf_filled.shape[0]
    v_top = np.full(len(u_cols), h, dtype=np.int32)
    for k, u in enumerate(u_cols):
        col = turf_filled[:, int(u)] > 0
        if col.any():
            v_top[k] = int(np.argmax(col))
    return v_top


def estimate_ptz_homographies(
    frames: list[tuple[int, np.ndarray]],
    turf_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, float]],
    person_boxes_by_frame: dict[int, list[tuple[float, float, float, float, float]]],
    pitch_length: float = 105.0,
    pitch_width: float = 68.0,
    progress: Callable[[int, int], None] | None = None,
    return_ptz_params: bool = False,
):
    """Globally optimal 3D Tripod PTZ camera solver with 4-channel oriented Chamfer & horizon lock."""
    n = len(frames)
    if n == 0:
        empty_ptz = np.zeros((0, 4), dtype=np.float32)
        return ([], [], (-1.5, 56.0, 14.5), empty_ptz) if return_ptz_params else ([], [], (-1.5, 56.0, 14.5))
    h, w = frames[0][1].shape[:2]
    f_scale = w / 640.0
    sb_lim = int(round(h * 0.855))

    pitch_pts, pitch_tans, pitch_gids = _build_oriented_pitch_model(pitch_length, pitch_width)
    homog_pts = np.column_stack([pitch_pts, np.ones(len(pitch_pts))])
    hl, hw = pitch_length / 2.0, pitch_width / 2.0
    checked_straight_ids = (3, 4, 5, 6, 7)

    # 1. Detect scene cuts, grass optical-flow odometry (du, dv, zoom_scale), & grass horizon v_top(u)
    cut_flags = np.zeros(n, dtype=bool)
    usable_mask = np.zeros(n, dtype=bool)
    flow_du = np.zeros(n, dtype=np.float64)
    flow_dv = np.zeros(n, dtype=np.float64)
    flow_scale = np.ones(n, dtype=np.float64)
    flow_conf = np.zeros(n, dtype=np.float64)

    u_horizon_cols = np.linspace(int(round(w * 0.05)), int(round(w * 0.95)), 16).astype(np.int32)
    v_horizon_max = int(h * 0.65)
    v_top_all = np.full((n, len(u_horizon_cols)), h, dtype=np.int32)
    gray_cache: dict[int, np.ndarray] = {}

    prev_gray = None
    prev_turf = None
    prev_hist = None

    for idx, (f_idx, bgr) in enumerate(frames):
        turf, _, _, t_ratio = turf_cache[f_idx]
        usable_mask[idx] = t_ratio >= 0.24
        if usable_mask[idx]:
            v_top_all[idx] = _measure_grass_horizon(turf, u_horizon_cols)

        small_hsv = cv2.cvtColor(cv2.resize(bgr, (160, 90)), cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([small_hsv], [0, 1], None, [24, 24], [0, 180, 0, 256])
        cv2.normalize(hist, hist, 1.0, 0.0, cv2.NORM_L1)
        if prev_hist is not None and cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA) > 0.50:
            cut_flags[idx] = True
        prev_hist = hist

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        gray_cache[idx] = gray
        if prev_gray is not None and not cut_flags[idx] and usable_mask[idx] and usable_mask[idx - 1]:
            flow_mask = prev_turf.copy()
            for x1, y1, x2, y2, _ in person_boxes_by_frame.get(frames[idx - 1][0], []):
                cv2.rectangle(
                    flow_mask,
                    (max(0, int(x1) - 4), max(0, int(y1) - 4)),
                    (min(w, int(x2) + 4), min(h, int(y2) + 4)),
                    0,
                    -1,
                )
            pts = cv2.goodFeaturesToTrack(prev_gray, 320, 0.0015, 7, mask=flow_mask)
            n_good = 0
            if pts is not None and len(pts) >= 8:
                lk_win = (25, 25)
                nxt, ok, _ = cv2.calcOpticalFlowPyrLK(
                    prev_gray, gray, pts, None, winSize=lk_win, maxLevel=4
                )
                if nxt is not None:
                    bck, ok_b, _ = cv2.calcOpticalFlowPyrLK(
                        gray, prev_gray, nxt, None, winSize=lk_win, maxLevel=4
                    )
                    if bck is not None:
                        fb_err = np.linalg.norm(
                            pts.reshape(-1, 2) - bck.reshape(-1, 2), axis=1
                        )
                        good = (
                            ok.ravel().astype(bool)
                            & ok_b.ravel().astype(bool)
                            & (fb_err <= 2.6 * f_scale)
                        )
                        n_good = int(good.sum())
                        if n_good >= 6:
                            p0 = pts[good].reshape(-1, 2)
                            p1 = nxt[good].reshape(-1, 2)
                            flow_du[idx] = float(np.median(p1[:, 0] - p0[:, 0]))
                            flow_dv[idx] = float(np.median(p1[:, 1] - p0[:, 1]))
                            d0 = np.linalg.norm(p0 - np.median(p0, axis=0), axis=1)
                            d1 = np.linalg.norm(p1 - np.median(p1, axis=0), axis=1)
                            val = d0 > 18.0 * f_scale
                            if int(val.sum()) >= 6:
                                flow_scale[idx] = float(
                                    np.clip(np.median(d1[val] / d0[val]), 0.84, 1.18)
                                )
            flow_conf[idx] = float(np.clip((n_good - 4) / 22.0, 0.0, 1.0))
            if n_good < 6 and idx >= 2 and not cut_flags[idx - 1]:
                # Carry pan momentum into whip-pan blur frames where LK lost lock
                flow_du[idx] = 0.85 * flow_du[idx - 1]
                flow_dv[idx] = 0.60 * flow_dv[idx - 1]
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

    # 2. Dense 12 x 15 turf occupancy grid (~22-24px vertical spacing from 0.03*h to 0.83*h)
    gy, gx = np.meshgrid(
        np.linspace(int(round(h * 0.03)), int(round(h * 0.83)), 12).astype(int),
        np.linspace(int(round(w * 0.04)), int(round(w * 0.96)), 15).astype(int),
        indexing="ij",
    )
    grid_uv = np.column_stack([gx.ravel(), gy.ravel()]).astype(np.float64)
    gy_flat, gx_flat = gy.ravel(), gx.ravel()

    # Auto-calibrate stadium press-box tripod position (X_cam, Y_cam, Z_cam) across anchor frames
    line_counts = [
        (int((turf_cache[f_idx][1] > 0).sum()), idx)
        for idx, (f_idx, _) in enumerate(frames)
        if usable_mask[idx]
    ]
    line_counts.sort(reverse=True)
    anchors: list[int] = []
    min_sep = max(1, n // 12)
    for cnt, idx in line_counts:
        if cnt < 120:
            break
        if all(abs(idx - a) >= min_sep for a in anchors):
            anchors.append(idx)
        if len(anchors) >= 5:
            break
    if not anchors and line_counts:
        anchors = [line_counts[0][1]]

    u_int_lo, u_int_hi = int(round(24.0 * f_scale)), w - int(round(24.0 * f_scale))
    v_int_lo, v_int_hi = int(round(16.0 * f_scale)), sb_lim - int(round(16.0 * f_scale))

    cam_pos = (-1.5, 56.0, 14.5)
    if anchors:
        anchor_packs = []
        for a_idx in anchors:
            f_idx = frames[a_idx][0]
            turf, clines, _, _ = turf_cache[f_idx]
            dt4_a, theta_a = _compute_oriented_chalk_dt4(gray_cache[a_idx], clines, f_scale)
            obs_yx = np.argwhere(clines > 0)
            if len(obs_yx) > 220:
                obs_yx = obs_yx[np.random.default_rng(a_idx).choice(len(obs_yx), 220, replace=False)]
            obs_uv = obs_yx[:, ::-1].astype(np.float32)
            obs_b = (np.rint(theta_a[obs_yx[:, 0], obs_yx[:, 1]] / (math.pi / 4.0)).astype(np.int32)) % 4
            anchor_packs.append(
                (turf[gy_flat, gx_flat] > 0, dt4_a, obs_uv, obs_b, v_top_all[a_idx])
            )

        def _eval_anchor_pose(
            c_try: tuple[float, float, float],
            yr_c: float,
            tr_c: float,
            fc_c: float,
            pack: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        ) -> float:
            is_t, dt4_a, o_uv, o_b, v_top_a = pack
            obs_h_mask = (v_top_a >= 8) & (v_top_a <= v_horizon_max)
            full_g_mask = v_top_a < 8
            H_i2p, H_p2i = ptz_homography(w, h, yr_c, tr_c, fc_c, cam_pos=c_try)
            vz, uv, bins = _project_oriented_points(H_p2i, homog_pts, pitch_tans)
            if int(vz.sum()) < 14:
                return 1e9
            ix = np.rint(uv[:, 0]).astype(np.int32)
            iy = np.rint(uv[:, 1]).astype(np.int32)
            in_i = (ix >= 4) & (ix < w - 4) & (iy >= 4) & (iy < sb_lim)
            if int(in_i.sum()) < (32 if len(o_uv) >= 140 else 14):
                return 1e9
            ix_in, iy_in, b_in = ix[in_i], iy[in_i], bins[in_i]
            fwd = float(dt4_a[b_in, iy_in, ix_in].mean())

            g_vz = pitch_gids[vz]
            in_int = (ix >= u_int_lo) & (ix <= u_int_hi) & (iy >= v_int_lo) & (iy <= v_int_hi)
            sl_pen = 0.0
            for lid in checked_straight_ids:
                m_l = in_int & (g_vz == lid)
                if int(m_l.sum()) >= 10:
                    if float((dt4_a[bins[m_l], iy[m_l], ix[m_l]] <= 6.5).mean()) < 0.32:
                        sl_pen += 18.0

            vis = uv[in_i].astype(np.float32)
            b_vis = bins[in_i]
            rev_parts = []
            for b_k in range(4):
                ob_m = o_b == b_k
                if not ob_m.any():
                    continue
                vb_m = (b_vis == b_k) | (b_vis == (b_k + 1) % 4) | (b_vis == (b_k - 1) % 4)
                if not vb_m.any():
                    rev_parts.append(np.full(int(ob_m.sum()), 32.0, dtype=np.float32))
                else:
                    d2_b = np.min(
                        (o_uv[ob_m, None, 0] - vis[None, vb_m, 0]) ** 2
                        + (o_uv[ob_m, None, 1] - vis[None, vb_m, 1]) ** 2,
                        axis=1,
                    )
                    rev_parts.append(np.minimum(np.sqrt(d2_b) / f_scale, 32.0))
            rev = float(np.mean(np.concatenate(rev_parts))) * 1.35 if rev_parts else 0.0

            g_xy = project(H_i2p, grid_uv)
            fin = np.isfinite(g_xy).all(axis=1)
            in_ap = fin & (np.abs(g_xy[:, 0]) <= hl + 3.0) & (np.abs(g_xy[:, 1]) <= hw + 2.8)
            in_st = fin & (np.abs(g_xy[:, 0]) <= hl - 1.5) & (np.abs(g_xy[:, 1]) <= hw - 1.5)
            t_pen = float((is_t & ~in_ap).mean()) * 34.0 + float((~is_t & in_st).mean()) * 38.0

            h_pen = 0.0
            if obs_h_mask.any() or full_g_mask.any():
                vp_top = _project_rect_top_horizon(w, h, yr_c, tr_c, fc_c, c_try, hl, hw, u_horizon_cols)
                va_top = _project_rect_top_horizon(
                    w, h, yr_c, tr_c, fc_c, c_try, hl + 3.0, hw + 2.6, u_horizon_cols
                )
                if obs_h_mask.any():
                    vt_obs = v_top_a[obs_h_mask].astype(np.float32)
                    wall_over = np.maximum(0.0, (vt_obs - 2.0 * f_scale - vp_top[obs_h_mask]) / f_scale)
                    ap_err = np.abs(va_top[obs_h_mask] - vt_obs) / f_scale
                    h_pen += float(np.mean(1.35 * np.minimum(wall_over, 40.0) + 0.65 * np.minimum(ap_err, 32.0)))
                if full_g_mask.any():
                    under_g = np.maximum(0.0, (va_top[full_g_mask] - 8.0 * f_scale) / f_scale)
                    h_pen += float(np.mean(0.70 * np.minimum(under_g, 36.0)))
            return fwd + rev + t_pen + h_pen + sl_pen

        def _score_cam_candidate(
            c_try: tuple[float, float, float], weight_vertical: bool = False
        ) -> float:
            tot_sc = 0.0
            for pack in anchor_packs:
                best_p = (1e9, 0.0, math.radians(13.5), 1400.0 * f_scale)
                for yd in np.linspace(-56.0, 56.0, 29):
                    yr_c = math.radians(float(yd))
                    for td in (8.5, 11.0, 13.5, 16.0, 18.5, 21.5):
                        tr_c = math.radians(td)
                        for fc_base in (560.0, 740.0, 980.0, 1300.0, 1740.0, 2320.0, 3100.0):
                            fc_c = fc_base * f_scale
                            sc_tot = _eval_anchor_pose(c_try, yr_c, tr_c, fc_c, pack)
                            if sc_tot < best_p[0]:
                                best_p = (sc_tot, yr_c, tr_c, fc_c)
                # Sub-degree axial polish so wide & tele tripod positions suffer zero grid bias!
                by, bt, bf = best_p[1], best_p[2], best_p[3]
                bsc = best_p[0]
                for sy, st, f_rel in ((1.6, 0.9, 0.10), (0.55, 0.35, 0.04)):
                    for _sw in range(3):
                        imp_a = False
                        sf = bf * f_rel
                        for dy, dt_, df in (
                            (sy, 0.0, 0.0),
                            (-sy, 0.0, 0.0),
                            (0.0, st, 0.0),
                            (0.0, -st, 0.0),
                            (0.0, 0.0, sf),
                            (0.0, 0.0, -sf),
                        ):
                            cy = float(np.clip(by + math.radians(dy), math.radians(-64.0), math.radians(64.0)))
                            ct = float(np.clip(bt + math.radians(dt_), math.radians(7.0), math.radians(26.0)))
                            cf = float(np.clip(bf + df, 480.0 * f_scale, 3800.0 * f_scale))
                            sc2 = _eval_anchor_pose(c_try, cy, ct, cf, pack)
                            if sc2 < bsc - 1e-4:
                                bsc, by, bt, bf = sc2, cy, ct, cf
                                imp_a = True
                        if not imp_a:
                            break
                w_a = 1.6 if (weight_vertical and int((pack[3] == 2).sum()) >= 28) else 1.0
                tot_sc += w_a * bsc
            return tot_sc

        yz_scores = []
        for yc in (48.0, 58.0, 66.0):
            for zc in (10.5, 14.5, 19.0):
                sc_0 = _score_cam_candidate((0.0, yc, zc), weight_vertical=False)
                yz_scores.append((sc_0, yc, zc))
        yz_scores.sort(key=lambda item: item[0])

        best_yc, best_zc = yz_scores[0][1], yz_scores[0][2]
        best_x_sc = _score_cam_candidate((0.0, best_yc, best_zc), weight_vertical=True)
        best_xc = 0.0
        for xc in (-1.5, 1.5):
            sc_x = _score_cam_candidate((xc, best_yc, best_zc), weight_vertical=True)
            if sc_x < best_x_sc:
                best_x_sc = sc_x
                best_xc = xc
        cam_pos = (best_xc, best_yc, best_zc)

    # 3. Precompute Wide-to-Tele 3D PTZ Lattice (NY=65 x NT=13 x NF=10, 560..3600px) for O(1) Viterbi!
    yaw_grid = np.deg2rad(np.linspace(-64.0, 64.0, 65))     # 2.0 deg step
    tilt_grid = np.deg2rad(np.linspace(7.5, 25.5, 13))      # 1.5 deg step
    focal_grid = (
        np.array([560.0, 680.0, 830.0, 1020.0, 1260.0, 1560.0, 1930.0, 2380.0, 2930.0, 3600.0]) * f_scale
    )
    NY, NT, NF = len(yaw_grid), len(tilt_grid), len(focal_grid)

    states: list[tuple[float, float, float]] = []
    ijk_to_sid = np.full((NY, NT, NF), -1, dtype=np.int32)
    H_i2p_list: list[np.ndarray] = []
    grid_in_apron_list: list[np.ndarray] = []
    grid_in_strict_list: list[np.ndarray] = []
    v_pitch_top_list: list[np.ndarray] = []
    v_apron_top_list: list[np.ndarray] = []

    fwd_flat_chunks: list[np.ndarray] = []
    fwd_counts_list: list[int] = []

    sl_state_ids_list: list[int] = []
    sl_flat_chunks: list[np.ndarray] = []
    sl_counts_list: list[int] = []

    # Coarse 4 x 24 x 42 oriented grid for smooth all-state reverse chalk coverage (zero k_top cliff!)
    GH, GW = 24, 42
    rev_seed_s: list[np.ndarray] = []
    rev_seed_b: list[np.ndarray] = []
    rev_seed_y: list[np.ndarray] = []
    rev_seed_x: list[np.ndarray] = []

    hw_plane = h * w
    center_uv = np.array([[w * 0.5, h * 0.52]], dtype=np.float64)

    for yi, yr in enumerate(yaw_grid):
        for ti, tr in enumerate(tilt_grid):
            for fi, fc in enumerate(focal_grid):
                H_i2p, H_p2i = ptz_homography(w, h, float(yr), float(tr), float(fc), cam_pos=cam_pos)
                c_xy = project(H_i2p, center_uv)[0]
                if not (
                    np.isfinite(c_xy).all()
                    and abs(float(c_xy[0])) <= hl + 14.0
                    and abs(float(c_xy[1])) <= hw + 16.0
                ):
                    continue

                g_xy = project(H_i2p, grid_uv)
                fin = np.isfinite(g_xy).all(axis=1)
                in_ap = fin & (np.abs(g_xy[:, 0]) <= hl + 3.0) & (np.abs(g_xy[:, 1]) <= hw + 2.8)
                if int(in_ap.sum()) < 8:
                    continue

                vz, uv, bins = _project_oriented_points(H_p2i, homog_pts, pitch_tans)
                if vz.any():
                    ix = np.rint(uv[:, 0]).astype(np.int32)
                    iy = np.rint(uv[:, 1]).astype(np.int32)
                    in_i = (ix >= 4) & (ix < w - 4) & (iy >= 4) & (iy < sb_lim)
                else:
                    ix = np.empty(0, dtype=np.int32)
                    iy = np.empty(0, dtype=np.int32)
                    in_i = np.empty(0, dtype=bool)

                sid = len(states)
                ijk_to_sid[yi, ti, fi] = sid
                states.append((float(yr), float(tr), float(fc)))
                H_i2p_list.append(H_i2p)
                grid_in_apron_list.append(in_ap)
                grid_in_strict_list.append(
                    fin & (np.abs(g_xy[:, 0]) <= hl - 1.5) & (np.abs(g_xy[:, 1]) <= hw - 1.5)
                )
                v_pitch_top_list.append(
                    _project_rect_top_horizon(w, h, float(yr), float(tr), float(fc), cam_pos, hl, hw, u_horizon_cols)
                )
                v_apron_top_list.append(
                    _project_rect_top_horizon(
                        w, h, float(yr), float(tr), float(fc), cam_pos, hl + 3.0, hw + 2.6, u_horizon_cols
                    )
                )

                n_in = int(in_i.sum())
                fwd_counts_list.append(n_in)
                if n_in > 0:
                    ix_in, iy_in, b_in = ix[in_i], iy[in_i], bins[in_i]
                    fwd_flat_chunks.append((b_in * hw_plane + iy_in * w + ix_in).astype(np.int32))

                    gy_c = np.clip((iy_in * GH) // h, 0, GH - 1)
                    gx_c = np.clip((ix_in * GW) // w, 0, GW - 1)
                    rev_seed_s.append(np.full(n_in, sid, dtype=np.int32))
                    rev_seed_b.append(b_in)
                    rev_seed_y.append(gy_c)
                    rev_seed_x.append(gx_c)

                    g_vz = pitch_gids[vz]
                    in_int = (
                        (ix >= u_int_lo)
                        & (ix <= u_int_hi)
                        & (iy >= v_int_lo)
                        & (iy <= v_int_hi)
                    )
                    for lid in checked_straight_ids:
                        m_l = in_int & (g_vz == lid)
                        cnt_l = int(m_l.sum())
                        if cnt_l >= 10:
                            sl_state_ids_list.append(sid)
                            sl_counts_list.append(cnt_l)
                            sl_flat_chunks.append(
                                (bins[m_l] * hw_plane + iy[m_l] * w + ix[m_l]).astype(np.int32)
                            )

    S = len(states)
    if S == 0:
        mappings = [FrameMapping(None, float("inf"), False, 0) for _ in range(n)]
        empty_ptz = np.zeros((n, 4), dtype=np.float32)
        return (mappings, segments, cam_pos, empty_ptz) if return_ptz_params else (mappings, segments, cam_pos)

    states_arr = np.asarray(states, dtype=np.float64)
    H_i2p_stack = np.asarray(H_i2p_list, dtype=np.float64)
    grid_in_apron = np.asarray(grid_in_apron_list, dtype=bool)
    grid_in_strict = np.asarray(grid_in_strict_list, dtype=bool)
    v_pitch_top = np.asarray(v_pitch_top_list, dtype=np.float32)
    v_apron_top = np.asarray(v_apron_top_list, dtype=np.float32)

    fwd_counts = np.asarray(fwd_counts_list, dtype=np.int32)
    has_fwd = fwd_counts > 0
    if fwd_flat_chunks:
        all_fwd_flat = np.concatenate(fwd_flat_chunks)
        pos_counts = fwd_counts[has_fwd]
        fwd_offsets = np.zeros(len(pos_counts), dtype=np.int64)
        if len(pos_counts) > 1:
            np.cumsum(pos_counts[:-1], out=fwd_offsets[1:])
    else:
        all_fwd_flat = np.empty(0, dtype=np.int32)
        pos_counts = np.empty(0, dtype=np.int32)
        fwd_offsets = np.empty(0, dtype=np.int64)

    if sl_flat_chunks:
        sl_state_ids = np.asarray(sl_state_ids_list, dtype=np.int32)
        sl_counts = np.asarray(sl_counts_list, dtype=np.float32)
        sl_all_flat = np.concatenate(sl_flat_chunks)
        sl_offsets = np.zeros(len(sl_counts_list), dtype=np.int64)
        if len(sl_counts_list) > 1:
            np.cumsum(np.asarray(sl_counts_list[:-1], dtype=np.int64), out=sl_offsets[1:])
    else:
        sl_state_ids = np.empty(0, dtype=np.int32)
        sl_counts = np.empty(0, dtype=np.float32)
        sl_all_flat = np.empty(0, dtype=np.int32)
        sl_offsets = np.empty(0, dtype=np.int64)

    # Build smooth all-state 4-channel oriented reverse distance table (S, 4 * GH * GW) in float16
    cell_w_640 = 640.0 / GW
    cell_h_640 = 360.0 / GH
    d2_grid = np.full((S, 4, GH, GW), 32.0 ** 2, dtype=np.float32)
    if rev_seed_s:
        rs_s = np.concatenate(rev_seed_s)
        rs_b = np.concatenate(rev_seed_b)
        rs_y = np.concatenate(rev_seed_y)
        rs_x = np.concatenate(rev_seed_x)
        d2_grid[rs_s, rs_b, rs_y, rs_x] = 0.0
        # Allow adjacent orientation bin (+-45 deg) with mild +4.5px^2 offset so boundary angles stay smooth
        d2_grid[rs_s, (rs_b + 1) % 4, rs_y, rs_x] = np.minimum(
            d2_grid[rs_s, (rs_b + 1) % 4, rs_y, rs_x], 4.5 ** 2
        )
        d2_grid[rs_s, (rs_b - 1) % 4, rs_y, rs_x] = np.minimum(
            d2_grid[rs_s, (rs_b - 1) % 4, rs_y, rs_x], 4.5 ** 2
        )
        d2_x = d2_grid.copy()
        for dx in (1, 2, 3):
            step_x2 = (dx * cell_w_640) ** 2
            d2_x[:, :, :, dx:] = np.minimum(d2_x[:, :, :, dx:], d2_grid[:, :, :, :-dx] + step_x2)
            d2_x[:, :, :, :-dx] = np.minimum(d2_x[:, :, :, :-dx], d2_grid[:, :, :, dx:] + step_x2)
        d2_xy = d2_x.copy()
        for dy in (1, 2, 3):
            step_y2 = (dy * cell_h_640) ** 2
            d2_xy[:, :, dy:, :] = np.minimum(d2_xy[:, :, dy:, :], d2_x[:, :, :-dy, :] + step_y2)
            d2_xy[:, :, :-dy, :] = np.minimum(d2_xy[:, :, :-dy, :], d2_x[:, :, dy:, :] + step_y2)
        state_rev_dt = np.minimum(np.sqrt(d2_xy), 32.0).reshape(S, 4 * GH * GW).astype(np.float16)
        del d2_grid, d2_x, d2_xy
    else:
        state_rev_dt = np.full((S, 4 * GH * GW), 32.0, dtype=np.float16)

    # 4. Score continuous visual chalk, horizon, straight-line & turf likelihood across ALL S states!
    obs_costs = np.zeros((n, S), dtype=np.float32)
    dt4_by_idx: dict[int, np.ndarray] = {}
    occ_by_idx: dict[int, np.ndarray] = {}
    obsuv_by_idx: dict[int, tuple[np.ndarray, np.ndarray, int]] = {}

    for idx, (f_idx, _) in enumerate(frames):
        if not usable_mask[idx]:
            continue
        turf, clines, _, _ = turf_cache[f_idx]
        occ_m = np.zeros((h, w), dtype=bool)
        for x1, y1, x2, y2, _sc in person_boxes_by_frame.get(f_idx, []):
            occ_m[
                max(0, int(y1) - 6) : min(h, int(y2) + 6),
                max(0, int(x1) - 6) : min(w, int(x2) + 6),
            ] = True
        occ_by_idx[idx] = occ_m
        is_t = turf[gy_flat, gx_flat] > 0
        t_out = (~grid_in_apron[:, is_t]).mean(axis=1) if is_t.any() else np.zeros(S)
        nt_in = (grid_in_strict[:, ~is_t]).mean(axis=1) if (~is_t).any() else np.zeros(S)
        c_vec = (t_out * 34.0 + nt_in * 38.0).astype(np.float64)

        # Direct Grass-Horizon Boundary Lock (v_horizon) across 16 horizontal columns
        vt_row = v_top_all[idx]
        obs_h_mask = (vt_row >= 8) & (vt_row <= v_horizon_max)
        full_g_mask = vt_row < 8
        if obs_h_mask.any():
            vt_obs = vt_row[obs_h_mask].astype(np.float32)[None, :]
            wall_over = np.maximum(0.0, (vt_obs - 2.0 * f_scale - v_pitch_top[:, obs_h_mask]) / f_scale)
            ap_err = np.abs(v_apron_top[:, obs_h_mask] - vt_obs) / f_scale
            c_vec += np.mean(
                1.35 * np.minimum(wall_over, 40.0) + 0.65 * np.minimum(ap_err, 32.0), axis=1
            )
        if full_g_mask.any():
            under_g = np.maximum(0.0, (v_apron_top[:, full_g_mask] - 8.0 * f_scale) / f_scale)
            c_vec += np.mean(0.70 * np.minimum(under_g, 36.0), axis=1)

        # Player-feet on-pitch/apron constraint across ALL S states (allow 4.5m sideline apron for coaches/linesmen!)
        feet = [
            (0.5 * (x1 + x2), float(y2), 1.0)
            for x1, y1, x2, y2, sc in person_boxes_by_frame.get(f_idx, [])
            if sc >= 0.60
            and int(round(h * 0.18)) < y2 < sb_lim
            and turf[min(h - 1, int(y2)), min(w - 1, max(0, int(0.5 * (x1 + x2))))] > 0
        ]
        if feet:
            feet_h = np.asarray(feet, dtype=np.float64)
            p_hom = np.einsum("sij,fj->sfi", H_i2p_stack, feet_h)
            w_z = p_hom[:, :, 2]
            good_z = np.abs(w_z) > 1e-6
            safe_w = np.where(good_z, w_z, 1.0)
            px = p_hom[:, :, 0] / safe_w
            py = p_hom[:, :, 1] / safe_w
            bad_f = (~good_z) | (w_z <= 0.0) | (np.abs(px) > hl + 5.0) | (np.abs(py) > hw + 4.5)
            c_vec += bad_f.sum(axis=1).astype(np.float64) * 12.0

        obs_yx = np.argwhere(clines > 0)
        n_chalk_raw = len(obs_yx)
        dt4, theta = _compute_oriented_chalk_dt4(gray_cache[idx], clines, f_scale)
        if n_chalk_raw >= 10:
            # Quantize dt4 in 0.25px uint8 units (4x smaller RAM: 3.3 GB vs 13.3 GB on 30-min matches!)
            dt4_by_idx[idx] = np.clip(np.rint(dt4 * 4.0), 0, 255).astype(np.uint8)
            dt4_flat = dt4.ravel()

            # 4-channel oriented forward Chamfer across ALL S states
            fwd_vec = np.full(S, min(14.0, n_chalk_raw / 35.0), dtype=np.float64)
            if len(all_fwd_flat) > 0:
                sums = np.add.reduceat(dt4_flat[all_fwd_flat], fwd_offsets)
                raw_means = sums / pos_counts
                # Smoothly blend tiny-count edge states (<6 pts) so 1 stray edge pixel never dominates
                blend = np.minimum(1.0, pos_counts / 6.0)
                fwd_vec[has_fwd] = blend * raw_means + (1.0 - blend) * min(12.0, n_chalk_raw / 40.0)
            c_vec += fwd_vec * 1.15

            # Empty-Grass Straight-Line Hallucination Penalty (+18.0 per hallucinated interior straight line)
            # Exclude player-occluded pixels where chalk was masked out by person_boxes!
            flow_mag = math.hypot(flow_du[idx], flow_dv[idx]) / max(1e-3, f_scale)
            pen_scale = 1.0 if (n_chalk_raw >= 110 or flow_mag < 26.0) else 0.35
            if len(sl_all_flat) > 0:
                sl_yx_flat = sl_all_flat % hw_plane
                unocc = (~occ_m.ravel()[sl_yx_flat]).astype(np.float32)
                inliers = ((dt4_flat[sl_all_flat] <= 6.5) & (unocc > 0.5)).astype(np.float32)
                unocc_cnts = np.add.reduceat(unocc, sl_offsets)
                inlier_cnts = np.add.reduceat(inliers, sl_offsets)
                bad_sl = ((unocc_cnts >= 10.0) & ((inlier_cnts / np.maximum(1.0, unocc_cnts)) < 0.32)).astype(
                    np.float64
                )
                np.add.at(c_vec, sl_state_ids, (18.0 * pen_scale) * bad_sl)

            # Smooth All-State Oriented Reverse Chalk Coverage (eliminates k_top = 160 cliff!)
            if n_chalk_raw > 220:
                sel = np.random.default_rng(idx).choice(n_chalk_raw, 220, replace=False)
                sub_yx = obs_yx[sel]
            else:
                sub_yx = obs_yx
            obs_uv = sub_yx[:, ::-1].astype(np.float32)
            obs_b = (np.rint(theta[sub_yx[:, 0], sub_yx[:, 1]] / (math.pi / 4.0)).astype(np.int32)) % 4
            obsuv_by_idx[idx] = (obs_uv, obs_b, n_chalk_raw)

            cy_c = np.clip((sub_yx[:, 0] * GH) // h, 0, GH - 1)
            cx_c = np.clip((sub_yx[:, 1] * GW) // w, 0, GW - 1)
            cell_ids = obs_b * (GH * GW) + cy_c * GW + cx_c
            rev_vec = state_rev_dt[:, cell_ids].astype(np.float32).mean(axis=1).astype(np.float64)
            c_vec += rev_vec * 1.35
        else:
            # Near-zero chalk frame: penalize states that hallucinate interior straight lines on sharp grass
            flow_mag = math.hypot(flow_du[idx], flow_dv[idx]) / max(1e-3, f_scale)
            if flow_mag < 26.0 and len(sl_state_ids) > 0:
                np.add.at(c_vec, sl_state_ids, 18.0)

        obs_costs[idx] = c_vec.astype(np.float32)

        if progress and (idx % 100 == 0 or idx == n - 1):
            progress(idx + 1, n)

    del state_rev_dt

    # 5. Bounded-Window Viterbi + Continuous Oriented Polish + Log-Focal Optical-Flow RTS Smoother
    yaw_step_rad = math.radians(2.0)
    tilt_step_rad = math.radians(1.5)
    log_focal_grid = np.log(focal_grid)
    chosen_params = np.zeros((n, 3), dtype=np.float64)

    rel_offsets_tight = [
        (dyi, dti, dfi)
        for dyi in range(-5, 6)
        for dti in range(-2, 3)
        for dfi in range(-1, 2)
    ]
    rel_offsets_wide = [
        (dyi, dti, dfi)
        for dyi in range(-11, 12)
        for dti in range(-3, 4)
        for dfi in range(-2, 3)
    ]

    def _polish_continuous(idx_f: int, y0: float, t0: float, f0: float) -> tuple[float, float, float, float]:
        """Sub-degree continuous coordinate refinement with oriented dt4, horizon lock & straight-line penalty."""
        dt4_f = dt4_by_idx.get(idx_f)
        occ_f = occ_by_idx.get(idx_f)
        obs_pack = obsuv_by_idx.get(idx_f)
        vt_row = v_top_all[idx_f]
        obs_h_mask = (vt_row >= 8) & (vt_row <= v_horizon_max)
        full_g_mask = vt_row < 8

        if (dt4_f is None or obs_pack is None or len(obs_pack[0]) < 16) and not obs_h_mask.any():
            return y0, t0, f0, 0.14

        o_uv = obs_pack[0] if obs_pack is not None else np.empty((0, 2), dtype=np.float32)
        o_b = obs_pack[1] if obs_pack is not None else np.empty(0, dtype=np.int32)
        n_chalk_raw = obs_pack[2] if obs_pack is not None else 0
        log_f0 = math.log(max(300.0 * f_scale, f0))
        prior_w = 0.22 if n_chalk_raw >= 300 else 0.55

        def eval_c(yc: float, tc: float, fc: float) -> float:
            prior = prior_w * (
                ((yc - y0) / math.radians(2.2)) ** 2
                + ((tc - t0) / math.radians(1.4)) ** 2
                + ((math.log(fc) - log_f0) / 0.12) ** 2
            )
            sc_val = prior

            if obs_h_mask.any() or full_g_mask.any():
                vp_t = _project_rect_top_horizon(w, h, yc, tc, fc, cam_pos, hl, hw, u_horizon_cols)
                va_t = _project_rect_top_horizon(
                    w, h, yc, tc, fc, cam_pos, hl + 3.0, hw + 2.6, u_horizon_cols
                )
                if obs_h_mask.any():
                    vt_o = vt_row[obs_h_mask].astype(np.float32)
                    w_ov = np.maximum(0.0, (vt_o - 2.0 * f_scale - vp_t[obs_h_mask]) / f_scale)
                    ap_e = np.abs(va_t[obs_h_mask] - vt_o) / f_scale
                    sc_val += float(np.mean(1.35 * np.minimum(w_ov, 40.0) + 0.65 * np.minimum(ap_e, 32.0)))
                if full_g_mask.any():
                    un_g = np.maximum(0.0, (va_t[full_g_mask] - 8.0 * f_scale) / f_scale)
                    sc_val += float(np.mean(0.70 * np.minimum(un_g, 36.0)))

            if dt4_f is None or len(o_uv) < 12:
                return sc_val

            _, H_p2i = ptz_homography(w, h, yc, tc, fc, cam_pos=cam_pos)
            vz, uv, bins = _project_oriented_points(H_p2i, homog_pts, pitch_tans)
            if int(vz.sum()) < 8:
                return sc_val + 28.0
            ix = np.rint(uv[:, 0]).astype(np.int32)
            iy = np.rint(uv[:, 1]).astype(np.int32)
            in_i = (ix >= 4) & (ix < w - 4) & (iy >= 4) & (iy < sb_lim)
            n_in = int(in_i.sum())
            if n_in < 6:
                return sc_val + 26.0

            ix_in, iy_in, b_in = ix[in_i], iy[in_i], bins[in_i]
            unocc_in = (~occ_f[iy_in, ix_in]) if occ_f is not None else np.ones(n_in, dtype=bool)
            fwd = 0.25 * (
                float(dt4_f[b_in[unocc_in], iy_in[unocc_in], ix_in[unocc_in]].mean())
                if int(unocc_in.sum()) >= 6
                else float(dt4_f[b_in, iy_in, ix_in].mean())
            )

            g_vz = pitch_gids[vz]
            in_int = (ix >= u_int_lo) & (ix <= u_int_hi) & (iy >= v_int_lo) & (iy <= v_int_hi)
            if occ_f is not None:
                in_int = in_int & (~occ_f[np.clip(iy, 0, h - 1), np.clip(ix, 0, w - 1)])
            sl_pen = 0.0
            for lid in checked_straight_ids:
                m_l = in_int & (g_vz == lid)
                if int(m_l.sum()) >= 10:
                    if float((dt4_f[bins[m_l], iy[m_l], ix[m_l]] <= 26).mean()) < 0.32:
                        sl_pen += 18.0

            vis = uv[in_i].astype(np.float32)
            b_vis = bins[in_i]
            rev_parts = []
            for b_k in range(4):
                ob_m = o_b == b_k
                if not ob_m.any():
                    continue
                vb_m = (b_vis == b_k) | (b_vis == (b_k + 1) % 4) | (b_vis == (b_k - 1) % 4)
                if not vb_m.any():
                    rev_parts.append(np.full(int(ob_m.sum()), 32.0, dtype=np.float32))
                else:
                    d2_b = np.min(
                        (o_uv[ob_m, None, 0] - vis[None, vb_m, 0]) ** 2
                        + (o_uv[ob_m, None, 1] - vis[None, vb_m, 1]) ** 2,
                        axis=1,
                    )
                    rev_parts.append(np.minimum(np.sqrt(d2_b) / f_scale, 32.0))
            rev = float(np.mean(np.concatenate(rev_parts))) * 1.25 if rev_parts else 0.0
            return sc_val + fwd + rev + sl_pen

        by, bt, bf = y0, t0, f0
        best_sc = eval_c(by, bt, bf)
        # Fast multi-scale axial coordinate descent bridging full half-lattice intervals cleanly!
        for sy, st, f_rel in ((0.85, 0.50, 0.080), (0.36, 0.22, 0.032), (0.12, 0.08, 0.010)):
            for _sweep in range(3):
                improved = False
                sf = max(8.0 * f_scale, bf * f_rel)
                for dy, dt_, df in (
                    (sy, 0.0, 0.0),
                    (-sy, 0.0, 0.0),
                    (0.0, st, 0.0),
                    (0.0, -st, 0.0),
                    (0.0, 0.0, sf),
                    (0.0, 0.0, -sf),
                ):
                    cy = float(np.clip(by + math.radians(dy), math.radians(-66.0), math.radians(66.0)))
                    ct = float(np.clip(bt + math.radians(dt_), math.radians(6.5), math.radians(27.0)))
                    cf = float(np.clip(bf + df, 480.0 * f_scale, 4200.0 * f_scale))
                    sc = eval_c(cy, ct, cf)
                    if sc < best_sc - 1e-4:
                        best_sc, by, bt, bf = sc, cy, ct, cf
                        improved = True
                if not improved:
                    break

        # Compute RTS measurement confidence weight from actual oriented chalk inlier quality
        if dt4_f is None or n_chalk_raw < 40:
            meas_conf = 0.24 if obs_h_mask.any() else 0.14
        else:
            _, H_p2i_b = ptz_homography(w, h, by, bt, bf, cam_pos=cam_pos)
            vz_b, uv_b, bins_b = _project_oriented_points(H_p2i_b, homog_pts, pitch_tans)
            if vz_b.any():
                ix_b = np.rint(uv_b[:, 0]).astype(np.int32)
                iy_b = np.rint(uv_b[:, 1]).astype(np.int32)
                in_b = (ix_b >= 4) & (ix_b < w - 4) & (iy_b >= 4) & (iy_b < sb_lim)
                n_in_b = int(in_b.sum())
                if n_in_b >= 8:
                    inlier_f = float((dt4_f[bins_b[in_b], iy_b[in_b], ix_b[in_b]] <= 22).mean())
                    richness = min(1.0, n_chalk_raw / 260.0) * min(1.0, n_in_b / 24.0)
                    meas_conf = float(np.clip(0.16 + 0.84 * richness * inlier_f, 0.14, 1.0))
                else:
                    meas_conf = 0.18
            else:
                meas_conf = 0.14
        return by, bt, bf, meas_conf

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
            fc_w = flow_conf[g_idx]
            g_chalk = obsuv_by_idx[g_idx][2] if g_idx in obsuv_by_idx else 0
            # Only widen search window on whip-pan blur recovery when destination frame has rich chalk markings!
            use_offsets = rel_offsets_wide if (fc_w < 0.30 and g_chalk >= 400) else rel_offsets_tight
            trans_mul = (0.14 + 0.86 * fc_w) if g_chalk >= 400 else (0.55 + 0.45 * fc_w)

            pred_yaw = states_arr[:, 0] - du / states_arr[:, 2]
            pred_tilt = states_arr[:, 1] - dv / states_arr[:, 2]
            pred_foc = states_arr[:, 2] * sc_z
            pred_log_foc = np.log(np.maximum(300.0 * f_scale, pred_foc))

            c_yi = np.clip(np.rint((pred_yaw - yaw_grid[0]) / yaw_step_rad).astype(np.int32), 0, NY - 1)
            c_ti = np.clip(np.rint((pred_tilt - tilt_grid[0]) / tilt_step_rad).astype(np.int32), 0, NT - 1)
            c_fi = np.argmin(np.abs(log_focal_grid[None, :] - pred_log_foc[:, None]), axis=1).astype(np.int32)

            prev_dp = dp[t_loc - 1]
            beam_ids = np.argpartition(prev_dp, 1400)[:1400] if S > 1400 else s_prev_ids
            c_yi_b = c_yi[beam_ids]
            c_ti_b = c_ti[beam_ids]
            c_fi_b = c_fi[beam_ids]
            cur_dp = np.full(S, 1e9, dtype=np.float64)
            cur_bk = np.zeros(S, dtype=np.int32)

            for dyi, dti, dfi in use_offsets:
                nyi = c_yi_b + dyi
                nti = c_ti_b + dti
                nfi = c_fi_b + dfi
                valid = (nyi >= 0) & (nyi < NY) & (nti >= 0) & (nti < NT) & (nfi >= 0) & (nfi < NF)
                if not valid.any():
                    continue
                v_prev = beam_ids[valid]
                v_next = ijk_to_sid[nyi[valid], nti[valid], nfi[valid]]
                ok = v_next >= 0
                if not ok.any():
                    continue
                v_prev = v_prev[ok]
                v_next = v_next[ok]

                dy_err = (states_arr[v_next, 0] - pred_yaw[v_prev]) / math.radians(1.30)
                dt_err = (states_arr[v_next, 1] - pred_tilt[v_prev]) / math.radians(0.68)
                df_err = (np.log(states_arr[v_next, 2]) - pred_log_foc[v_prev]) / 0.080
                cand_cost = prev_dp[v_prev] + trans_mul * (
                    6.0 * dy_err ** 2 + 11.5 * dt_err ** 2 + 10.5 * df_err ** 2
                )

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

        pol = np.zeros((seg_len, 3), dtype=np.float64)
        meas_w = np.zeros(seg_len, dtype=np.float64)
        for t_loc in range(seg_len):
            y0, t0, f0 = states_arr[path_s[t_loc]]
            by, bt, bf, cw = _polish_continuous(a + t_loc, float(y0), float(t0), float(f0))
            pol[t_loc] = (by, bt, math.log(max(300.0 * f_scale, bf)))
            meas_w[t_loc] = cw

        # Lag-Free Forward-Backward Optical-Flow Kalman RTS Smoother in (yaw, tilt, log_focal)
        if seg_len >= 2:
            q_var = np.array([math.radians(0.32) ** 2, math.radians(0.18) ** 2, 0.018 ** 2])
            r_base = np.array([math.radians(0.28) ** 2, math.radians(0.20) ** 2, 0.022 ** 2])

            xf = np.zeros((seg_len, 3), dtype=np.float64)
            Pf = np.zeros((seg_len, 3), dtype=np.float64)
            xp = np.zeros((seg_len, 3), dtype=np.float64)
            Pp = np.zeros((seg_len, 3), dtype=np.float64)

            xf[0] = pol[0]
            Pf[0] = r_base / max(0.14, meas_w[0] ** 1.5)
            for t_loc in range(1, seg_len):
                g_idx = a + t_loc
                fc_w = flow_conf[g_idx]
                q_step = q_var / (0.015 + 0.985 * fc_w)
                f_prev = max(450.0 * f_scale, math.exp(xf[t_loc - 1, 2]))
                step_delta = np.array(
                    [
                        -flow_du[g_idx] / f_prev,
                        -flow_dv[g_idx] / f_prev,
                        math.log(max(0.80, flow_scale[g_idx])),
                    ]
                )
                xp[t_loc] = xf[t_loc - 1] + step_delta
                Pp[t_loc] = Pf[t_loc - 1] + q_step
                R_t = r_base / max(0.08, meas_w[t_loc] ** 1.8)
                K_gain = Pp[t_loc] / (Pp[t_loc] + R_t)
                xf[t_loc] = xp[t_loc] + K_gain * (pol[t_loc] - xp[t_loc])
                Pf[t_loc] = (1.0 - K_gain) * Pp[t_loc]

            xs = xf.copy()
            for t_loc in range(seg_len - 2, -1, -1):
                C_rts = Pf[t_loc] / np.maximum(1e-12, Pp[t_loc + 1])
                xs[t_loc] = xf[t_loc] + C_rts * (xs[t_loc + 1] - xp[t_loc + 1])
            xs[:, 2] = np.clip(np.exp(xs[:, 2]), 480.0 * f_scale, 4200.0 * f_scale)
            xs[:, 1] = np.clip(xs[:, 1], math.radians(6.5), math.radians(27.0))
            chosen_params[a : b + 1] = xs
        else:
            pol[:, 2] = np.exp(pol[:, 2])
            chosen_params[a : b + 1] = pol

    # Evaluate final inlier chalk match quality line_conf in [0.0 .. 1.0] & build FrameMappings + ptz_stack
    mappings: list[FrameMapping] = []
    ptz_stack = np.zeros((n, 4), dtype=np.float32)
    for sid, seg in enumerate(segments):
        for f in range(seg.start_frame, seg.end_frame + 1):
            if not seg.usable:
                mappings.append(FrameMapping(None, float("inf"), False, sid))
                continue
            yr, tr, fc = chosen_params[f]
            H_i2p, H_p2i = ptz_homography(w, h, float(yr), float(tr), float(fc), cam_pos=cam_pos)

            dt4_f = dt4_by_idx.get(f)
            occ_f = occ_by_idx.get(f)
            obs_pack = obsuv_by_idx.get(f)
            n_chalk_raw = obs_pack[2] if obs_pack is not None else 0
            vz, uv, bins = _project_oriented_points(H_p2i, homog_pts, pitch_tans)
            n_in = 0
            inlier_frac = 0.0
            bad_sl_cnt = 0
            if vz.any():
                ix = np.rint(uv[:, 0]).astype(np.int32)
                iy = np.rint(uv[:, 1]).astype(np.int32)
                in_i = (ix >= 4) & (ix < w - 4) & (iy >= 4) & (iy < sb_lim)
                if occ_f is not None:
                    in_i_unocc = in_i & (~occ_f[np.clip(iy, 0, h - 1), np.clip(ix, 0, w - 1)])
                else:
                    in_i_unocc = in_i
                eval_mask = in_i_unocc if int(in_i_unocc.sum()) >= 6 else in_i
                n_in = int(eval_mask.sum())
                if n_in > 0 and dt4_f is not None:
                    inlier_frac = float((dt4_f[bins[eval_mask], iy[eval_mask], ix[eval_mask]] <= 22).mean())
                g_vz = pitch_gids[vz]
                in_int = (ix >= u_int_lo) & (ix <= u_int_hi) & (iy >= v_int_lo) & (iy <= v_int_hi)
                if occ_f is not None:
                    in_int = in_int & (~occ_f[np.clip(iy, 0, h - 1), np.clip(ix, 0, w - 1)])
                for lid in checked_straight_ids:
                    m_l = in_int & (g_vz == lid)
                    if int(m_l.sum()) >= 10:
                        if dt4_f is None or float((dt4_f[bins[m_l], iy[m_l], ix[m_l]] <= 26).mean()) < 0.32:
                            bad_sl_cnt += 1

            # Check horizon consistency on visible far-boundary columns
            vt_row = v_top_all[f]
            obs_h_mask = (vt_row >= 8) & (vt_row <= v_horizon_max)
            h_bad = False
            if obs_h_mask.any():
                vp_t = _project_rect_top_horizon(
                    w, h, float(yr), float(tr), float(fc), cam_pos, hl, hw, u_horizon_cols
                )
                if float(np.mean(np.maximum(0.0, (vt_row[obs_h_mask] - 4.0 * f_scale - vp_t[obs_h_mask]) / f_scale))) > 12.0:
                    h_bad = True

            # Smoothly floor line_conf at >= 0.45 on low-chalk optical-flow-carried frames and < 0.30 on bad frames
            alpha_chalk = min(1.0, n_chalk_raw / 420.0) * min(1.0, n_in / 38.0)
            base_floor = 0.45 + 0.06 * (1.0 - alpha_chalk)
            line_conf = alpha_chalk * inlier_frac + (1.0 - alpha_chalk) * max(inlier_frac, base_floor)
            if alpha_chalk < 0.65 and bad_sl_cnt == 0 and not h_bad:
                line_conf = max(line_conf, 0.45)
            if bad_sl_cnt > 0:
                line_conf = min(line_conf, 0.24 / bad_sl_cnt)
            if h_bad:
                line_conf = min(line_conf, 0.25)
            line_conf = float(np.clip(line_conf, 0.0, 1.0))

            ptz_stack[f] = (float(yr), float(tr), float(fc), line_conf)
            mappings.append(FrameMapping(H_i2p, line_conf, True, sid))

    if return_ptz_params:
        return mappings, segments, cam_pos, ptz_stack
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
        col_turf = turf_m[:, ix_c] > 0
        v_top_col = int(np.argmax(col_turf)) if col_turf.any() else 0
        if v_top_col >= 6 and ym <= -hw + 1.2 and (iy_foot - v_top_col) <= int(round(12.0 * (h_img / 360.0))):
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
                dt_last = tr["missed"] * self.dt
                max_from_last = 0.50 + 8.7 * dt_last  # strictly <= 4.85m per 0.5s (34.9 km/h)
                lx, ly = tr.get("last_obs_xy", (tr["x"], tr["y"]))
                for di, (dx, dy, dconf, drole, dlab) in enumerate(detections):
                    if (tr["role"] == "referee") != (drole == "referee"):
                        continue
                    dist = math.hypot(dx - tr["x"], dy - tr["y"])
                    if dist > allow_m or math.hypot(dx - lx, dy - ly) > max_from_last:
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
                    # Estimate smoothed velocity from innovation & enforce physiological step cap from last_obs_xy
                    dt_eff = tr["missed"] * self.dt
                    inst_vx = float(np.clip((dx - (tr["x"] - tr["vx"] * self.dt)) / max(0.1, dt_eff), -9.6, 9.6))
                    inst_vy = float(np.clip((dy - (tr["y"] - tr["vy"] * self.dt)) / max(0.1, dt_eff), -9.6, 9.6))
                    tr["vx"] = 0.55 * inst_vx + 0.45 * tr["vx"]
                    tr["vy"] = 0.55 * inst_vy + 0.45 * tr["vy"]
                    nx_p = 0.82 * dx + 0.18 * tr["x"]
                    ny_p = 0.82 * dy + 0.18 * tr["y"]
                    lx, ly = tr.get("last_obs_xy", (nx_p, ny_p))
                    step_d = math.hypot(nx_p - lx, ny_p - ly)
                    cap_d = 9.65 * dt_eff
                    if step_d > cap_d and step_d > 1e-6:
                        nx_p = lx + (nx_p - lx) * (cap_d / step_d)
                        ny_p = ly + (ny_p - ly) * (cap_d / step_d)
                    tr["x"] = nx_p
                    tr["y"] = ny_p
                    tr["last_obs_xy"] = (nx_p, ny_p)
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
                    "last_obs_xy": (dx, dy),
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
    frames_df: pd.DataFrame, fps: float, max_players_per_team: int = 15
) -> pd.DataFrame:
    """Link non-overlapping same-team 2D pitch tracklets into clean persistent squad slots.

    - Strictly forbids 1-frame / short-gap teleports (`if gap_frames <= max(3, int(round(1.5 * fps)))`,
      strictly requires `d <= 0.9 + 6.2 * dt`!).
    - Re-binds new tracklets after long off-camera gaps (`dt >= 2.5s`, `>= 5` empty frames so zero
      speed/trail connects them) into the closest non-overlapping tactical-zone slot
      (`cost = 0.5 * edge_dist + 0.5 * zone_dist <= 36.0`) so over a 30-minute match each team stays
      cleanly consolidated into `<= max_players_per_team` squad slots (`1..15` Home, `16..30` Away).
    """
    if frames_df.empty:
        return frames_df
    eff_fps = max(0.5, float(fps))
    short_gap_f = max(3, int(round(1.5 * eff_fps)))
    min_long_empty_f = max(5, int(round(2.5 * eff_fps)) - 1)

    balls = frames_df.loc[frames_df.role == "ball"].copy()
    others = frames_df.loc[~frames_df.role.isin(["home", "away", "ball"])].copy()
    out_parts = []
    next_clean_id = 1
    saw_home = False

    for team in ("home", "away"):
        sub = frames_df.loc[frames_df.role == team].sort_values(["track_id", "frame"]).copy()
        if sub.empty:
            continue
        obs_sub = sub.loc[sub.observed]
        if obs_sub.empty:
            continue

        # Split input tracks at ANY long gap OR physiological teleport (including 1-frame >9.65 m/s jumps & bad bridges!)
        max_1f_m = 9.65 / eff_fps
        raw_pieces: list[pd.DataFrame] = []
        for _tid, grp_all in sub.groupby("track_id", sort=False):
            grp_all = grp_all.sort_values("frame")
            # Drop any carried (observed=False) bridge row that jumps > max_1f_m from an adjacent row
            if not grp_all.observed.all() and len(grp_all) >= 2:
                f_a = grp_all.frame.to_numpy(dtype=int)
                xy_a = grp_all[["x", "y"]].to_numpy(dtype=float)
                obs_a = grp_all.observed.to_numpy(dtype=bool)
                keep_a = np.ones(len(grp_all), dtype=bool)
                for idx_a in range(len(grp_all)):
                    if not obs_a[idx_a]:
                        if idx_a > 0 and (f_a[idx_a] - f_a[idx_a - 1] == 1) and float(np.linalg.norm(xy_a[idx_a] - xy_a[idx_a - 1])) > max_1f_m:
                            keep_a[idx_a] = False
                        elif idx_a + 1 < len(grp_all) and (f_a[idx_a + 1] - f_a[idx_a] == 1) and float(np.linalg.norm(xy_a[idx_a + 1] - xy_a[idx_a])) > max_1f_m:
                            keep_a[idx_a] = False
                grp_all = grp_all.loc[keep_a]
            grp_o = grp_all.loc[grp_all.observed]
            if len(grp_o) <= 1:
                if not grp_o.empty:
                    raw_pieces.append(grp_o)
                continue
            f_o = grp_o.frame.to_numpy(dtype=int)
            xy_o = grp_o[["x", "y"]].to_numpy(dtype=float)
            df_o = np.diff(f_o)
            d_o = np.linalg.norm(np.diff(xy_o, axis=0), axis=1)
            dt_o = df_o / eff_fps
            step_lim = np.where(df_o == 1, max_1f_m, 0.9 + 6.2 * dt_o)
            bad_o = np.flatnonzero((df_o > short_gap_f) | (d_o > step_lim))
            if len(bad_o) == 0:
                raw_pieces.append(grp_all)
            else:
                cut_frames = [int(f_o[idx_b + 1]) for idx_b in bad_o]
                f_all_arr = grp_all.frame.to_numpy(dtype=int)
                cut_pos = [0] + [int(np.searchsorted(f_all_arr, cf)) for cf in cut_frames] + [len(grp_all)]
                for a_i, b_i in zip(cut_pos[:-1], cut_pos[1:]):
                    if b_i > a_i:
                        raw_pieces.append(grp_all.iloc[a_i:b_i])

        tracklets = []
        kept_chunks = []
        for new_raw_id, grp_all in enumerate(raw_pieces, 1):
            obs_idx = np.flatnonzero(grp_all.observed.to_numpy(dtype=bool))
            if len(obs_idx) == 0:
                continue
            grp_all = grp_all.iloc[int(obs_idx[0]) : int(obs_idx[-1]) + 1]
            grp_obs = grp_all.loc[grp_all.observed]
            if len(grp_obs) == 1 and float(grp_obs.confidence.iloc[0]) < 0.52:
                continue
            chunk = grp_all.copy()
            chunk["track_id"] = new_raw_id
            kept_chunks.append(chunk)
            f_all = chunk.frame.to_numpy(dtype=int)
            f_obs = grp_obs.frame.to_numpy(dtype=int)
            xy_obs = grp_obs[["x", "y"]].to_numpy(dtype=float)
            tracklets.append(
                {
                    "tid": new_raw_id,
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
        if not kept_chunks:
            continue
        sub = pd.concat(kept_chunks, ignore_index=True)

        # Stage 1: Stitch short-occlusion kinematic continuations (gap <= short_gap_f, d <= 0.9 + 6.2 * dt)
        tracklets.sort(key=lambda item: (item["start_f"], -item["n"]))
        chains: list[dict] = []
        for tr in tracklets:
            best_c = None
            best_d = float("inf")
            for c_idx, ch in enumerate(chains):
                if ch["span_end"] >= tr["span_start"]:
                    continue
                gap_f = tr["start_f"] - ch["end_f"]
                if 1 <= gap_f <= short_gap_f:
                    dt_c = gap_f / eff_fps
                    d_c = float(np.linalg.norm(tr["start_xy"] - ch["end_xy"]))
                    if d_c <= 0.9 + 6.2 * dt_c and d_c < best_d:
                        best_d = d_c
                        best_c = c_idx
            if best_c is None:
                chains.append(
                    {
                        "tids": [tr["tid"]],
                        "span_start": tr["span_start"],
                        "span_end": tr["span_end"],
                        "start_f": tr["start_f"],
                        "end_f": tr["end_f"],
                        "n": tr["n"],
                        "start_xy": tr["start_xy"],
                        "end_xy": tr["end_xy"],
                        "sum_xy": tr["mean_xy"] * tr["n"],
                    }
                )
            else:
                ch = chains[best_c]
                ch["tids"].append(tr["tid"])
                ch["span_end"] = max(ch["span_end"], tr["span_end"])
                ch["end_f"] = tr["end_f"]
                ch["end_xy"] = tr["end_xy"]
                ch["sum_xy"] += tr["mean_xy"] * tr["n"]
                ch["n"] += tr["n"]

        # Stage 2: Chronological assignment into <= max_players_per_team persistent tactical squad slots
        # ONLY across LONG off-camera gaps (dt >= 2.5s AND >= min_long_empty_f empty frames -> zero teleports!)
        chains.sort(key=lambda item: (item["start_f"], -item["n"]))
        slots: list[dict] = []
        tid_to_slot: dict[int, int] = {}
        starter_target = min(11, max_players_per_team)

        for ch in chains:
            ch_mean = ch["sum_xy"] / ch["n"]
            best_slot = None
            best_cost = float("inf")

            if len(slots) < starter_target:
                thresh_cost = 18.0
            elif len(slots) < max_players_per_team:
                thresh_cost = 25.0
            else:
                thresh_cost = 36.0

            for s_idx, sl in enumerate(slots):
                # Hard Constraint 1: Zero temporal overlap
                if any(
                    not (p[5] < ch["span_start"] or p[4] > ch["span_end"])
                    for p in sl["segments"]
                ):
                    continue
                prev_pts = [p for p in sl["segments"] if p[1] < ch["start_f"]]
                next_pts = [p for p in sl["segments"] if p[0] > ch["end_f"]]

                # Hard Constraint 2: Strict LONG off-camera gap (dt >= 2.5s, >= 5 empty frames)
                ok_long = True
                edge_candidates = []
                if prev_pts:
                    p_seg = max(prev_pts, key=lambda item: item[1])
                    gap_p = ch["start_f"] - p_seg[1]
                    empty_p = ch["span_start"] - p_seg[5] - 1
                    dt_p = gap_p / eff_fps
                    d_p = float(np.linalg.norm(ch["start_xy"] - p_seg[3]))
                    if gap_p <= short_gap_f or dt_p < 2.5 or empty_p < min_long_empty_f:
                        ok_long = False
                    else:
                        cap_p = 36.0 if dt_p >= 12.0 else 44.0
                        edge_candidates.append(min(d_p, cap_p))

                if next_pts and ok_long:
                    n_seg = min(next_pts, key=lambda item: item[0])
                    gap_n = n_seg[0] - ch["end_f"]
                    empty_n = n_seg[4] - ch["span_end"] - 1
                    dt_n = gap_n / eff_fps
                    d_n = float(np.linalg.norm(n_seg[2] - ch["end_xy"]))
                    if gap_n <= short_gap_f or dt_n < 2.5 or empty_n < min_long_empty_f:
                        ok_long = False
                    else:
                        cap_n = 36.0 if dt_n >= 12.0 else 44.0
                        edge_candidates.append(min(d_n, cap_n))

                if not ok_long:
                    continue

                slot_mean = sl["sum_xy"] / sl["count"]
                if len(slots) < max_players_per_team and abs(float(ch_mean[1] - slot_mean[1])) > 14.0:
                    continue
                zone_raw = float(np.linalg.norm(ch_mean - slot_mean))
                zone_dist = min(zone_raw, 36.0) if len(slots) >= max_players_per_team else zone_raw
                edge_dist = min(edge_candidates) if edge_candidates else zone_dist
                cost = 0.5 * edge_dist + 0.5 * zone_dist
                if cost <= thresh_cost and cost < best_cost:
                    best_cost = cost
                    best_slot = s_idx

            seg_tuple = (
                ch["start_f"],
                ch["end_f"],
                ch["start_xy"],
                ch["end_xy"],
                ch["span_start"],
                ch["span_end"],
            )
            if best_slot is None:
                best_slot = len(slots)
                slots.append(
                    {
                        "segments": [seg_tuple],
                        "sum_xy": ch["sum_xy"].copy(),
                        "count": ch["n"],
                    }
                )
            else:
                sl = slots[best_slot]
                sl["segments"].append(seg_tuple)
                sl["sum_xy"] += ch["sum_xy"]
                sl["count"] += ch["n"]

            for raw_tid in ch["tids"]:
                tid_to_slot[raw_tid] = best_slot

        # Order slots by appearance count so starters consistently take #1..#11 (Home) and #16..#26 (Away),
        # pruning any tiny residual >max_players_per_team duplicate spikes
        slot_order = sorted(range(len(slots)), key=lambda i: (-slots[i]["count"], i))
        kept_slot_order = slot_order[:max_players_per_team]
        for extra_idx in slot_order[max_players_per_team:]:
            # Keep an extra >max_players_per_team slot ONLY if it cannot re-bind across a long gap AND is substantial
            extra_segs = slots[extra_idx]["segments"]
            placed_into = None
            best_z = float("inf")
            for p_idx in kept_slot_order:
                p_segs = slots[p_idx]["segments"]
                if any(
                    not (ps[5] + min_long_empty_f < es[4] or ps[4] - min_long_empty_f > es[5])
                    for es in extra_segs
                    for ps in p_segs
                ):
                    continue
                dz = float(
                    np.linalg.norm(
                        (slots[extra_idx]["sum_xy"] / slots[extra_idx]["count"])
                        - (slots[p_idx]["sum_xy"] / slots[p_idx]["count"])
                    )
                )
                if dz < best_z:
                    best_z = dz
                    placed_into = p_idx
            if placed_into is not None:
                slots[placed_into]["segments"].extend(extra_segs)
                slots[placed_into]["sum_xy"] += slots[extra_idx]["sum_xy"]
                slots[placed_into]["count"] += slots[extra_idx]["count"]
                for tid_k, s_val in list(tid_to_slot.items()):
                    if s_val == extra_idx:
                        tid_to_slot[tid_k] = placed_into

        kept_set = set(kept_slot_order)
        valid_tids_final = {tid_k for tid_k, s_val in tid_to_slot.items() if s_val in kept_set}
        sub = sub.loc[sub.track_id.isin(valid_tids_final)].copy()
        if sub.empty:
            continue

        if team == "home":
            saw_home = True
            base_id = 1
        else:
            base_id = max(next_clean_id, max_players_per_team + 1) if saw_home else 1

        slot_to_final = {old_idx: base_id + rank for rank, old_idx in enumerate(kept_slot_order)}
        next_clean_id = base_id + len(kept_slot_order)

        sub["track_id"] = sub["track_id"].map(lambda t: slot_to_final[tid_to_slot[int(t)]])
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
        official_base = max(next_clean_id, 2 * max_players_per_team + 1 if saw_home else next_clean_id)
        others = others.loc[others.observed].sort_values(["frame", "confidence"], ascending=[True, False]).copy()
        if not others.empty:
            max_1f_ref = 9.65 / eff_fps
            # Spatially continuous 3-slot referee tracker (zero head-ref <-> linesman 1-frame swaps!)
            ref_state: list[dict] = [{"last_f": -9999, "xy": np.zeros(2), "fset": set()} for _ in range(3)]
            kept_ref_rows = []
            new_tids = []
            for f_i, f_grp in others.groupby("frame", sort=True):
                f_int = int(f_i)
                cands = list(f_grp.itertuples())[:3]
                used_s: set[int] = set()
                # Pass 1: match spatially continuous active official slots
                unmatched = []
                for r in cands:
                    r_xy = np.array([float(r.x), float(r.y)], dtype=float)
                    best_s = None
                    best_d = float("inf")
                    for s_idx, st in enumerate(ref_state):
                        if s_idx in used_s or f_int in st["fset"]:
                            continue
                        gap = f_int - st["last_f"]
                        if 1 <= gap <= short_gap_f:
                            lim = max_1f_ref if gap == 1 else (0.9 + 6.2 * (gap / eff_fps))
                            d_r = float(np.linalg.norm(r_xy - st["xy"]))
                            if d_r <= lim and d_r < best_d:
                                best_d = d_r
                                best_s = s_idx
                    if best_s is not None:
                        used_s.add(best_s)
                        ref_state[best_s]["last_f"] = f_int
                        ref_state[best_s]["xy"] = r_xy
                        ref_state[best_s]["fset"].add(f_int)
                        kept_ref_rows.append(r.Index)
                        new_tids.append(official_base + best_s)
                    else:
                        unmatched.append((r, r_xy))
                # Pass 2: assign new officials only into slots idle for >= min_long_empty_f + 1 frames
                for r, r_xy in unmatched:
                    best_s = None
                    for s_idx, st in enumerate(ref_state):
                        if s_idx in used_s or f_int in st["fset"]:
                            continue
                        if f_int - st["last_f"] > min_long_empty_f:
                            best_s = s_idx
                            break
                    if best_s is not None:
                        used_s.add(best_s)
                        ref_state[best_s]["last_f"] = f_int
                        ref_state[best_s]["xy"] = r_xy
                        ref_state[best_s]["fset"].add(f_int)
                        kept_ref_rows.append(r.Index)
                        new_tids.append(official_base + best_s)
            if kept_ref_rows:
                others_clean = others.loc[kept_ref_rows].copy()
                others_clean["track_id"] = new_tids
                others_clean = others_clean.drop_duplicates(["frame", "track_id"])
                out_parts.append(others_clean)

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

    # Compile OpenVINO model BEFORE opening OpenCV VideoCapture unless detections are already cached.
    det_cache_path = out_dir / ".raw_dets.parquet"
    cache_meta_path = out_dir / ".raw_dets_meta.json"
    detector = OpenVinoRFDetrDetector(size=model_size, ov_device=ov_device, tiled=True)
    if not (det_cache_path.is_file() and cache_meta_path.is_file()):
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

    mappings, segments, cam_pos, ptz_stack = estimate_ptz_homographies(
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
        return_ptz_params=True,
    )

    # Visible camera footprints & per-frame 3x3 homographies + rigid 3D PTZ parameters (for live video AI overlay!)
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
        ptz_params=ptz_stack,
        cam_pos=np.asarray(cam_pos, dtype=np.float32),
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
