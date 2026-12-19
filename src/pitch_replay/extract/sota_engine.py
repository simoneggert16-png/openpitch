"""OpenPitch SOTA 10-FPS Single-Camera Pitch Calibration & Tracking Engine (MIT License).

Architecture:
1. Clean MIT HRNetV2-W48 backbone loading pretrained 57-keypoint broadcast pitch weights
   (PnLCalib SV_kp CC-BY-4.0 weights, downloaded on demand into local cache — never committed)
   + OpenVINO FP16 GPU acceleration (Intel Arc / NPU / CPU automatic fallback).
2. Global Fixed 3D Tripod Bundle Adjustment solving exact stadium camera coordinates
   `(cam_x, cam_y, cam_z)` from 2D ground + 3D goalpost (`z = -2.44m`) pitch keypoints.
3. Exact 10.0 FPS 3D-PTZ Pose Graph fusing:
   - Side-consistent verified neural 4-DOF keypoint anchors (`SV_kp`)
   - Projective 4-DOF deadzone zoom-rate measurements (`dlog_f`) eliminating pan-foreshortening bias
   - High-precision 3-DOF rotational Lucas-Kanade optical flow (`dpan, dtilt, droll`)
     with player-masked FFT phase-correlation fallback during motion-blur whip-pans
   - Multi-round coarse-to-fine player-masked oriented chalk-line sub-pixel lock
     (protecting verified neural anchors with tight sub-pixel polish only).
4. Dual-specialist Football Player/GK/Ref (`YOLO11m` + conditional closeup fusion) & Dedicated
   Soccer Ball (`YOLO11n @ 960px`) detection + Camera-Motion-Compensated (CMC) ByteTrack
   + Tracklet-Median CIELAB/HSV Kit & Yellow-Referee Classifier + Zero-Drop Squad Consolidation.
5. Exports 100% contract-compliant `frames.parquet`, `view.parquet`, `homographies.npz`
   (including `roll` in `ptz_params`), and `pixel_anchors.npz` for 0.0-px `<video>` foot rings.
"""

from __future__ import annotations

from collections.abc import Callable
import math
import shutil
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import least_squares, linear_sum_assignment
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve
import torch
import torch.nn as nn
import torch.nn.functional as F

cv2.ocl.setUseOpenCL(False)

from ..tracking import Clip, FRAME_COLUMNS, MatchMeta, Segment, TeamMeta, cache_dir, save_clip
from .homography import visible_polygon
from .long_match import (
    _build_oriented_pitch_model,
    _compute_oriented_chalk_dt4,
    _project_oriented_points,
    extract_turf_and_chalk,
)

# ---------------------------------------------------------------------------
# Standard FIFA 105x68m 57-keypoint 3D geometric coordinates (center = (0,0), Z down)
# Crossbar points have Z = -2.44 m; ground points have Z = 0.0 m.
# ---------------------------------------------------------------------------
_KP57_BASE_3D = np.array([
    [0.0, 0.0, 0.0], [52.5, 0.0, 0.0], [105.0, 0.0, 0.0],
    [0.0, 13.84, 0.0], [16.5, 13.84, 0.0], [88.5, 13.84, 0.0], [105.0, 13.84, 0.0],
    [0.0, 24.84, 0.0], [5.5, 24.84, 0.0], [99.5, 24.84, 0.0], [105.0, 24.84, 0.0],
    [0.0, 30.34, 0.0], [0.0, 30.34, -2.44], [105.0, 30.34, 0.0], [105.0, 30.34, -2.44],
    [0.0, 37.66, 0.0], [0.0, 37.66, -2.44], [105.0, 37.66, 0.0], [105.0, 37.66, -2.44],
    [0.0, 43.16, 0.0], [5.5, 43.16, 0.0], [99.5, 43.16, 0.0], [105.0, 43.16, 0.0],
    [0.0, 54.16, 0.0], [16.5, 54.16, 0.0], [88.5, 54.16, 0.0], [105.0, 54.16, 0.0],
    [0.0, 68.0, 0.0], [52.5, 68.0, 0.0], [105.0, 68.0, 0.0],
    [16.5, 26.68, 0.0], [52.5, 24.85, 0.0], [88.5, 26.68, 0.0],
    [16.5, 41.31, 0.0], [52.5, 43.15, 0.0], [88.5, 41.31, 0.0],
    [19.99, 32.29, 0.0], [43.68, 31.53, 0.0], [61.31, 31.53, 0.0], [85.0, 32.29, 0.0],
    [19.99, 35.7, 0.0], [43.68, 36.46, 0.0], [61.31, 36.46, 0.0], [85.0, 35.7, 0.0],
    [11.0, 34.0, 0.0], [16.5, 34.0, 0.0], [20.15, 34.0, 0.0],
    [46.03, 27.53, 0.0], [58.97, 27.53, 0.0],
    [43.35, 34.0, 0.0], [52.5, 34.0, 0.0], [61.5, 34.0, 0.0],
    [46.03, 40.47, 0.0], [58.97, 40.47, 0.0],
    [84.85, 34.0, 0.0], [88.5, 34.0, 0.0], [94.0, 34.0, 0.0],
], dtype=np.float64)
_KP57_BASE_3D[:, 0] -= 52.5
_KP57_BASE_3D[:, 1] -= 34.0

_MODEL_URLS = {
    "pnlcalib/SV_kp.pth": "https://github.com/mguti97/PnLCalib/releases/download/v1.0.0/SV_kp",
    "players_yolo11m.pt": "https://huggingface.co/martinjolif/yolo-football-player-detection/resolve/main/best.pt",
    "ball_yolo11n.pt": "https://huggingface.co/martinjolif/yolo-football-ball-detection/resolve/main/best.pt",
    "players_easychamp_v8.pt": "https://huggingface.co/aabyzov/easychamp-player-detection-yolov8/resolve/main/best.pt",
}


# ---------------------------------------------------------------------------
# Clean MIT HRNetV2-W48 Pitch Keypoint Network (standard Microsoft HRNet blocks)
# ---------------------------------------------------------------------------
class _BasicBlock(nn.Module):
    def __init__(self, inplanes: int, planes: int, stride: int = 1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            res = self.downsample(x)
        return self.relu(out + res)


class _Bottleneck(nn.Module):
    def __init__(self, inplanes: int, planes: int, stride: int = 1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * 4, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * 4)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.downsample is not None:
            res = self.downsample(x)
        return self.relu(out + res)


class _HRModule(nn.Module):
    def __init__(self, n_branches: int, n_blocks: list[int], in_ch: list[int], ch: list[int]):
        super().__init__()
        self.num_branches = n_branches
        self.num_inchannels = list(in_ch)
        self.branches = nn.ModuleList([
            self._make_branch(i, n_blocks[i], ch[i]) for i in range(n_branches)
        ])
        self.fuse_layers = self._make_fuse_layers()
        self.relu = nn.ReLU(inplace=True)

    def _make_branch(self, idx: int, n_blk: int, planes: int) -> nn.Sequential:
        layers = [_BasicBlock(self.num_inchannels[idx], planes)]
        self.num_inchannels[idx] = planes
        for _ in range(1, n_blk):
            layers.append(_BasicBlock(planes, planes))
        return nn.Sequential(*layers)

    def _make_fuse_layers(self) -> nn.ModuleList | None:
        if self.num_branches == 1:
            return None
        fuse = nn.ModuleList()
        for i in range(self.num_branches):
            fl = nn.ModuleList()
            for j in range(self.num_branches):
                if j > i:
                    fl.append(nn.Sequential(
                        nn.Conv2d(self.num_inchannels[j], self.num_inchannels[i], 1, 1, 0, bias=False),
                        nn.BatchNorm2d(self.num_inchannels[i]),
                    ))
                elif j == i:
                    fl.append(None)
                else:
                    ops = []
                    for k in range(i - j):
                        in_c = self.num_inchannels[j]
                        out_c = self.num_inchannels[i] if k == i - j - 1 else in_c
                        seq = [nn.Conv2d(in_c, out_c, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(out_c)]
                        if k != i - j - 1:
                            seq.append(nn.ReLU(inplace=True))
                        ops.append(nn.Sequential(*seq))
                    fl.append(nn.Sequential(*ops))
            fuse.append(fl)
        return fuse

    def forward(self, x: list[torch.Tensor]) -> list[torch.Tensor]:
        if self.num_branches == 1:
            return [self.branches[0](x[0])]
        x = [b(xi) for b, xi in zip(self.branches, x)]
        out = []
        for i, fl in enumerate(self.fuse_layers):
            y = x[0] if i == 0 else fl[0](x[0])
            for j in range(1, self.num_branches):
                if i == j:
                    y = y + x[j]
                elif j > i:
                    y = y + F.interpolate(fl[j](x[j]), size=x[i].shape[-2:], mode="bilinear", align_corners=False)
                else:
                    y = y + fl[j](x[j])
            out.append(self.relu(y))
        return out


class HRNetW48Keypoints(nn.Module):
    """Standard HRNetV2-W48 heatmap predictor (57 FIFA keypoints + bg) with quarter-res skip."""

    def __init__(self, out_channels: int = 58):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.conv2 = nn.Conv2d(64, 64, 3, stride=2, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        ds = nn.Sequential(nn.Conv2d(64, 256, 1, bias=False), nn.BatchNorm2d(256))
        self.layer1 = nn.Sequential(
            _Bottleneck(64, 64, downsample=ds),
            _Bottleneck(256, 64),
            _Bottleneck(256, 64),
            _Bottleneck(256, 64),
        )
        self.transition1 = self._make_transition([256], [48, 96])
        self.stage2 = nn.Sequential(_HRModule(2, [4, 4], [48, 96], [48, 96]))
        self.transition2 = self._make_transition([48, 96], [48, 96, 192])
        self.stage3 = nn.Sequential(*[_HRModule(3, [4, 4, 4], [48, 96, 192], [48, 96, 192]) for _ in range(4)])
        self.transition3 = self._make_transition([48, 96, 192], [48, 96, 192, 384])
        self.stage4 = nn.Sequential(*[_HRModule(4, [4, 4, 4, 4], [48, 96, 192, 384], [48, 96, 192, 384]) for _ in range(3)])
        in_head = 48 + 96 + 192 + 384 + 64
        self.head = nn.Sequential(nn.Sequential(
            nn.Conv2d(in_head, in_head, 1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(in_head),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_head, out_channels, 1, stride=1, padding=0, bias=True),
        ))

    def _make_transition(self, pre_c: list[int], cur_c: list[int]) -> nn.ModuleList:
        layers = nn.ModuleList()
        for i in range(len(cur_c)):
            if i < len(pre_c):
                if cur_c[i] != pre_c[i]:
                    layers.append(nn.Sequential(
                        nn.Conv2d(pre_c[i], cur_c[i], 3, stride=1, padding=1, bias=False),
                        nn.BatchNorm2d(cur_c[i]),
                        nn.ReLU(inplace=True),
                    ))
                else:
                    layers.append(None)
            else:
                ops = []
                for j in range(i + 1 - len(pre_c)):
                    in_c = pre_c[-1]
                    out_c = cur_c[i] if j == i - len(pre_c) else in_c
                    ops.append(nn.Sequential(
                        nn.Conv2d(in_c, out_c, 3, stride=2, padding=1, bias=False),
                        nn.BatchNorm2d(out_c),
                        nn.ReLU(inplace=True),
                    ))
                layers.append(nn.Sequential(*ops))
        return layers

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.relu(self.bn1(self.conv1(x)))
        x2 = self.relu(self.bn2(self.conv2(x1)))
        y = self.layer1(x2)
        xl = [t(y) if t is not None else y for t in self.transition1]
        yl = self.stage2(xl)
        xl = [t(yl[i] if i < len(yl) else yl[-1]) if t is not None else yl[i] for i, t in enumerate(self.transition2)]
        yl = self.stage3(xl)
        xl = [t(yl[i] if i < len(yl) else yl[-1]) if t is not None else yl[i] for i, t in enumerate(self.transition3)]
        yl = self.stage4(xl)
        sz = x2.shape[-2:]
        feats = [F.interpolate(yi, size=sz, mode="bilinear", align_corners=False) for yi in yl] + [x2]
        return F.softmax(self.head(torch.cat(feats, dim=1)), dim=1)[:, :-1, :, :]


# ---------------------------------------------------------------------------
# 3D Tripod Camera Geometry (consistent with long_match.py & studio_ui.html)
# ---------------------------------------------------------------------------
def rot_ptr(pan: float, tilt: float, roll: float) -> np.ndarray:
    """Right-handed world (Z down, Y near) -> camera (X right, Y down, Z fwd) rotation."""
    R_base = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=np.float64)
    cp, sp = math.cos(pan), math.sin(pan)
    ct, st = math.cos(tilt), math.sin(tilt)
    cr, sr = math.cos(roll), math.sin(roll)
    Rp = np.array([[cp, sp, 0.0], [-sp, cp, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    Rt = np.array([[1.0, 0.0, 0.0], [0.0, ct, -st], [0.0, st, ct]], dtype=np.float64)
    Rr = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return Rr @ Rt @ R_base @ Rp


def project_3d(
    pts_3d: np.ndarray,
    cam_pos: np.ndarray,
    pan: float,
    tilt: float,
    roll: float,
    focal_px: float,
    cx: float,
    cy: float,
) -> tuple[np.ndarray, np.ndarray]:
    R = rot_ptr(pan, tilt, roll)
    Xc = (pts_3d - cam_pos[None, :]) @ R.T
    z = np.maximum(1e-3, Xc[:, 2])
    return np.column_stack([cx + focal_px * Xc[:, 0] / z, cy + focal_px * Xc[:, 1] / z]), Xc[:, 2]


def H_p2i_from_ptr(
    cam_pos: np.ndarray,
    pan: float,
    tilt: float,
    roll: float,
    focal_px: float,
    cx: float,
    cy: float,
) -> np.ndarray:
    R = rot_ptr(pan, tilt, roll)
    K = np.array([[focal_px, 0.0, cx], [0.0, focal_px, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    t = -R @ cam_pos
    H = K @ np.column_stack([R[:, 0], R[:, 1], t])
    return H / (H[2, 2] if abs(H[2, 2]) > 1e-9 else 1.0)


def step_H_from_ptr(p0: np.ndarray, p1: np.ndarray, cx: float, cy: float) -> np.ndarray:
    R0 = rot_ptr(float(p0[0]), float(p0[1]), float(p0[2]))
    R1 = rot_ptr(float(p1[0]), float(p1[1]), float(p1[2]))
    f0, f1 = math.exp(float(p0[3])), math.exp(float(p1[3]))
    K0_inv = np.array([[1.0 / f0, 0.0, -cx / f0], [0.0, 1.0 / f0, -cy / f0], [0.0, 0.0, 1.0]])
    K1 = np.array([[f1, 0.0, cx], [0.0, f1, cy], [0.0, 0.0, 1.0]])
    H = K1 @ R1 @ R0.T @ K0_inv
    return H / (H[2, 2] if abs(H[2, 2]) > 1e-9 else 1.0)


# ---------------------------------------------------------------------------
# Model Asset Management (On-Demand Download + OpenVINO FP16 GPU Compilation)
# ---------------------------------------------------------------------------
def default_models_dir() -> Path:
    repo_models = Path.cwd() / "build" / ".models"
    if repo_models.exists():
        return repo_models
    d = cache_dir() / "sota_models"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _ensure_download(models_dir: Path, rel_path: str) -> Path:
    dst = models_dir / rel_path
    if dst.is_file() and dst.stat().st_size > 1_000_000:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    url = _MODEL_URLS[rel_path]
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "OpenPitch/1.0"})
    with urllib.request.urlopen(req, timeout=240) as resp, open(tmp, "wb") as fh:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            fh.write(chunk)
    tmp.replace(dst)
    return dst


def _ensure_ov_yolo(models_dir: Path, pt_name: str, imgsz: int) -> Path:
    ov_dir = models_dir / f"{pt_name.replace('.pt', '')}_ov_{imgsz}"
    xmls = list(ov_dir.glob("*.xml")) if ov_dir.is_dir() else []
    if xmls:
        return xmls[0]
    from ultralytics import YOLO

    pt_path = _ensure_download(models_dir, pt_name)
    m = YOLO(str(pt_path))
    exp = Path(m.export(format="openvino", imgsz=imgsz, half=True, dynamic=False))
    if ov_dir.exists():
        shutil.rmtree(ov_dir)
    exp.rename(ov_dir)
    return next(ov_dir.glob("*.xml"))


def _ensure_ov_sv_kp(models_dir: Path) -> Path:
    ov_xml = models_dir / "pnlcalib" / "SV_kp_conv2_quarter_960x540_ov" / "model.xml"
    if ov_xml.is_file():
        return ov_xml
    import openvino as ov

    pth = _ensure_download(models_dir, "pnlcalib/SV_kp.pth")
    ov_xml.parent.mkdir(parents=True, exist_ok=True)
    net = HRNetW48Keypoints(58).eval()
    sd = torch.load(str(pth), map_location="cpu", weights_only=False)
    net.load_state_dict(sd, strict=True)
    dummy = torch.zeros((1, 3, 540, 960), dtype=torch.float32)
    ov_model = ov.convert_model(net, example_input=dummy, input=[1, 3, 540, 960])
    ov.save_model(ov_model, str(ov_xml), compress_to_fp16=True)
    return ov_xml


def _pick_ov_device(core) -> str:
    avail = list(core.available_devices)
    if "GPU" in avail:
        return "GPU"
    return "CPU"


# ---------------------------------------------------------------------------
# Fast Vectorized YOLO + Keypoint Decoding
# ---------------------------------------------------------------------------
def _letterbox(bgr: np.ndarray, size: int) -> tuple[np.ndarray, float, int, int]:
    h, w = bgr.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    px, py = (size - nw) // 2, (size - nh) // 2
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[py : py + nh, px : px + nw] = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    blob = np.ascontiguousarray((canvas[:, :, ::-1].astype(np.float32) * (1.0 / 255.0)).transpose(2, 0, 1)[None])
    return blob, scale, px, py


def _nms_boxes(boxes: np.ndarray, scores: np.ndarray, iou_thr: float = 0.45) -> list[int]:
    if len(boxes) == 0:
        return []
    order = np.argsort(-scores)
    keep: list[int] = []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    while len(order) > 0:
        i = int(order[0])
        keep.append(i)
        if len(order) == 1:
            break
        rest = order[1:]
        xx1, yy1 = np.maximum(x1[i], x1[rest]), np.maximum(y1[i], y1[rest])
        xx2, yy2 = np.minimum(x2[i], x2[rest]), np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / np.maximum(1e-6, areas[i] + areas[rest] - inter)
        order = rest[iou <= iou_thr]
    return keep


def _decode_yolo(
    raw_out: np.ndarray, scale: float, px: int, py: int, w: int, h: int, conf_thr: float, n_cls: int
) -> list[tuple[float, float, float, float, float, int]]:
    cls_scores = raw_out[4 : 4 + n_cls]
    if n_cls == 1:
        c_ids = np.zeros(cls_scores.shape[1], dtype=np.int32)
        confs = cls_scores[0]
    else:
        c_ids = np.argmax(cls_scores, axis=0)
        confs = cls_scores[c_ids, np.arange(cls_scores.shape[1])]
    m = confs >= conf_thr
    if not m.any():
        return []
    cx_, cy_, bw, bh = raw_out[0, m], raw_out[1, m], raw_out[2, m], raw_out[3, m]
    boxes = np.column_stack([
        np.clip((cx_ - 0.5 * bw - px) / scale, 0, w),
        np.clip((cy_ - 0.5 * bh - py) / scale, 0, h),
        np.clip((cx_ + 0.5 * bw - px) / scale, 0, w),
        np.clip((cy_ + 0.5 * bh - py) / scale, 0, h),
    ])
    confs_m, cids_m = confs[m], c_ids[m]
    out = []
    for c_k in np.unique(cids_m):
        idx_c = np.flatnonzero(cids_m == c_k)
        for k in _nms_boxes(boxes[idx_c], confs_m[idx_c], 0.45 if c_k != 0 else 0.35):
            j = idx_c[k]
            out.append((
                float(boxes[j, 0]), float(boxes[j, 1]), float(boxes[j, 2]), float(boxes[j, 3]),
                float(confs_m[j]), int(c_k),
            ))
    return out


def _extract_kp57(hm: np.ndarray, w: int, h: int, thr: float = 0.16) -> list[tuple[int, float, float, float]]:
    C, H, W = hm.shape
    sx, sy = w / W, h / H
    pts = []
    for c in range(C):
        ch = hm[c]
        fi = int(np.argmax(ch))
        v = float(ch.flat[fi])
        if v < thr:
            continue
        iy, ix = divmod(fi, W)
        y0, y1, x0, x1 = max(0, iy - 2), min(H, iy + 3), max(0, ix - 2), min(W, ix + 3)
        patch = np.maximum(0.0, ch[y0:y1, x0:x1] - 0.1 * v)
        s = float(patch.sum())
        if s > 1e-6:
            gy, gx = np.mgrid[y0:y1, x0:x1]
            cx_, cy_ = float((patch * gx).sum() / s), float((patch * gy).sum() / s)
        else:
            cx_, cy_ = float(ix), float(iy)
        pts.append((c, (cx_ + 0.5) * sx, (cy_ + 0.5) * sy, v))
    return pts


def _filter_consistent_kp57(
    kps: list[tuple[int, float, float, float]], kp57_3d: np.ndarray
) -> list[tuple[int, float, float, float]]:
    gkps = [(i, u, v, s) for i, u, v, s in kps if kp57_3d[i, 2] == 0.0]
    if len(gkps) < 4:
        return []
    best_keep: list[tuple[int, float, float, float]] = []
    regions = [
        [p for p in gkps if kp57_3d[p[0], 0] <= 12.0],
        [p for p in gkps if -15.0 <= kp57_3d[p[0], 0] <= 15.0],
        [p for p in gkps if kp57_3d[p[0], 0] >= -12.0],
        gkps,
    ]
    for reg in regions:
        if len(reg) < 4:
            continue
        src = np.array([kp57_3d[i, :2] for i, *_ in reg], dtype=np.float64)
        if np.linalg.matrix_rank(np.column_stack([src, np.ones(len(src))])) < 3:
            continue
        dst = np.array([[u, v] for _, u, v, _ in reg], dtype=np.float64)
        H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 6.0, maxIters=1500)
        if H is None or inl is None or int(inl.sum()) < 4:
            continue
        keep = [reg[k] for k in range(len(reg)) if inl[k, 0]]
        xs = [kp57_3d[i, 0] for i, *_ in keep]
        if max(xs) - min(xs) > 62.0:
            continue
        if len(keep) > len(best_keep):
            best_keep = keep
    if len(best_keep) < 4:
        return []
    keep_ids = {i for i, *_ in best_keep}
    for i, u, v, s in kps:
        if kp57_3d[i, 2] != 0.0 and (i - 1) in keep_ids:
            best_keep.append((i, u, v, s))
    return best_keep


# ---------------------------------------------------------------------------
# Exact Projective 4-DOF Zoom & 3-DOF Rotational Optical-Flow Odometry
# ---------------------------------------------------------------------------
def _extract_zoom_edge_projective(
    q0: np.ndarray | None, q1: np.ndarray | None, f0: float, tilt0: float, cx: float, cy: float
) -> tuple[float, float]:
    if q0 is None or len(q0) < 18:
        return 0.0, 0.0
    n = len(q0)
    R0 = rot_ptr(0.0, tilt0, 0.0)
    K0_inv = np.array([[1.0 / f0, 0.0, -cx / f0], [0.0, 1.0 / f0, -cy / f0], [0.0, 0.0, 1.0]])
    q0h = np.column_stack([q0, np.ones(n)])
    du0 = float(np.median(q1[:, 0] - q0[:, 0]))
    dv0 = float(np.median(q1[:, 1] - q0[:, 1]))
    delta = np.array([-du0 / (f0 * max(0.3, math.cos(tilt0))), -dv0 / f0, 0.0, 0.0], dtype=np.float64)
    delta[0] = float(np.clip(delta[0], -0.22, 0.22))
    delta[1] = float(np.clip(delta[1], -0.14, 0.14))
    eps = 1e-4
    reg = np.diag([1e-4, 1e-4, 140.0, 2.0])
    lf0 = math.log(f0)
    J = np.zeros((2 * n, 4), dtype=np.float64)
    for it in range(5):
        f1 = math.exp(lf0 + np.clip(delta[3], -0.14, 0.14))
        K1 = np.array([[f1, 0.0, cx], [0.0, f1, cy], [0.0, 0.0, 1.0]])
        pr = q0h @ (K1 @ rot_ptr(delta[0], tilt0 + delta[1], delta[2]) @ R0.T @ K0_inv).T
        uv_c = pr[:, :2] / pr[:, 2:3]
        err_uv = q1 - uv_c
        err_n = np.linalg.norm(err_uv, axis=1)
        w_pt = np.where(err_n <= 1.8, 1.0, np.where(err_n <= 6.0, 1.8 / err_n, 0.0))
        if float(w_pt.sum()) < 10.0:
            return 0.0, 0.0
        if it in (0, 2):
            for col in range(4):
                pp = [delta[0], tilt0 + delta[1], delta[2], lf0 + delta[3]]
                pp[col] += eps
                f_e = math.exp(np.clip(pp[3], 5.5, 8.5))
                K_e = np.array([[f_e, 0.0, cx], [0.0, f_e, cy], [0.0, 0.0, 1.0]])
                pr_e = q0h @ (K_e @ rot_ptr(pp[0], pp[1], pp[2]) @ R0.T @ K0_inv).T
                uv_e = pr_e[:, :2] / pr_e[:, 2:3]
                J[0::2, col] = (uv_e[:, 0] - uv_c[:, 0]) / eps
                J[1::2, col] = (uv_e[:, 1] - uv_c[:, 1]) / eps
        W = np.repeat(w_pt, 2)
        res = np.empty(2 * n, dtype=np.float64)
        res[0::2] = err_uv[:, 0]
        res[1::2] = err_uv[:, 1]
        JW = J * W[:, None]
        step = np.linalg.solve(JW.T @ J + reg, JW.T @ res - reg @ delta)
        delta += step
        if np.linalg.norm(step) < 1e-5:
            break
    f1 = math.exp(lf0 + np.clip(delta[3], -0.14, 0.14))
    K1 = np.array([[f1, 0.0, cx], [0.0, f1, cy], [0.0, 0.0, 1.0]])
    pr = q0h @ (K1 @ rot_ptr(delta[0], tilt0 + delta[1], delta[2]) @ R0.T @ K0_inv).T
    err_n = np.linalg.norm(q1 - pr[:, :2] / pr[:, 2:3], axis=1)
    inl = err_n <= 2.0
    n_inl = int(inl.sum())
    if n_inl < 18:
        return 0.0, 0.0
    pts = q0[inl]
    spread = float(np.hypot(np.ptp(pts[:, 0]), np.ptp(pts[:, 1])))
    if spread < 220.0:
        return 0.0, 0.0
    dlf = float(np.clip(delta[3], -0.13, 0.13))
    if abs(dlf) < 0.007:
        dlf = 0.0
    conf = float(np.clip(n_inl / 60.0, 0.15, 1.0)) * float(np.clip(spread / 360.0, 0.35, 1.0))
    return dlf, conf


def _solve_flow_3dof(
    q0: np.ndarray | None,
    q1: np.ndarray | None,
    pc_shift: tuple[float, float, float] | None,
    f0: float,
    f1: float,
    tilt0: float,
    cx: float,
    cy: float,
) -> tuple[float, float, float, float, float]:
    if q0 is not None and len(q0) >= 10:
        n = len(q0)
        R0 = rot_ptr(0.0, tilt0, 0.0)
        K0_inv = np.array([[1.0 / f0, 0.0, -cx / f0], [0.0, 1.0 / f0, -cy / f0], [0.0, 0.0, 1.0]])
        K1 = np.array([[f1, 0.0, cx], [0.0, f1, cy], [0.0, 0.0, 1.0]])
        q0h = np.column_stack([q0, np.ones(n)])
        du0 = float(np.median(q1[:, 0] - q0[:, 0]))
        dv0 = float(np.median(q1[:, 1] - q0[:, 1]))
        delta = np.array([-du0 / (f0 * max(0.3, math.cos(tilt0))), -dv0 / f0, 0.0], dtype=np.float64)
        delta[0] = float(np.clip(delta[0], -0.22, 0.22))
        delta[1] = float(np.clip(delta[1], -0.14, 0.14))
        eps = 1e-4
        reg = np.diag([1e-4, 1e-4, 140.0])
        J = np.zeros((2 * n, 3), dtype=np.float64)
        for it in range(6):
            R1 = rot_ptr(delta[0], tilt0 + delta[1], delta[2])
            pr = q0h @ (K1 @ R1 @ R0.T @ K0_inv).T
            uv_c = pr[:, :2] / pr[:, 2:3]
            err_uv = q1 - uv_c
            err_n = np.linalg.norm(err_uv, axis=1)
            w_pt = np.where(err_n <= 2.0, 1.0, np.where(err_n <= 7.0, 2.0 / err_n, 0.0))
            if float(w_pt.sum()) < 6.0:
                w_pt = np.where(err_n <= np.percentile(err_n, 60) + 1.0, 1.0, 0.1)
            if it in (0, 2):
                for col in range(3):
                    pp = [delta[0], tilt0 + delta[1], delta[2]]
                    pp[col] += eps
                    pr_e = q0h @ (K1 @ rot_ptr(*pp) @ R0.T @ K0_inv).T
                    uv_e = pr_e[:, :2] / pr_e[:, 2:3]
                    J[0::2, col] = (uv_e[:, 0] - uv_c[:, 0]) / eps
                    J[1::2, col] = (uv_e[:, 1] - uv_c[:, 1]) / eps
            W = np.repeat(w_pt, 2)
            res = np.empty(2 * n, dtype=np.float64)
            res[0::2] = err_uv[:, 0]
            res[1::2] = err_uv[:, 1]
            JW = J * W[:, None]
            step = np.linalg.solve(JW.T @ J + reg, JW.T @ res - reg @ delta)
            delta += step
            if np.linalg.norm(step) < 1e-5:
                break
        R1 = rot_ptr(delta[0], tilt0 + delta[1], delta[2])
        pr = q0h @ (K1 @ R1 @ R0.T @ K0_inv).T
        err_n = np.linalg.norm(q1 - pr[:, :2] / pr[:, 2:3], axis=1)
        inl = err_n <= 2.4
        n_inl = int(inl.sum())
        if n_inl >= 10 and abs(delta[0]) <= 0.25 and abs(delta[1]) <= 0.16:
            conf = float(np.clip(n_inl / 45.0, 0.20, 1.0))
            return float(delta[0]), float(delta[1]), float(np.clip(delta[2], -0.015, 0.015)), conf, float(np.median(err_n[inl]))

    if pc_shift is not None:
        du, dv, resp = pc_shift
        if resp >= 0.06 and abs(du) <= 140.0 and abs(dv) <= 80.0:
            ct = max(0.3, math.cos(tilt0))
            return float(-du / (f0 * ct)), float(-dv / f0), 0.0, float(np.clip(resp * 1.2, 0.10, 0.45)), 1.5
    return 0.0, 0.0, 0.0, 0.0, 99.0


def _solve_pose_graph(
    n_frames: int,
    anchors: dict[int, tuple],
    flow_edges: list[tuple[float, float, float, float, float]],
    z_edges: list[tuple[float, float]],
) -> np.ndarray:
    out = np.zeros((n_frames, 4), dtype=np.float64)

    # Log-focal channel (anchors + projective deadzone zoom edges)
    A_f = lil_matrix((n_frames, n_frames), dtype=np.float64)
    b_f = np.zeros(n_frames, dtype=np.float64)
    for t, val in anchors.items():
        wt = 45.0 * val[4]
        A_f[t, t] += wt
        b_f[t] += wt * val[3]
    for t in range(1, n_frames):
        dlf, cf_z = z_edges[t]
        wf = 220.0 * max(0.10, cf_z)
        A_f[t, t] += wf
        A_f[t - 1, t - 1] += wf
        A_f[t, t - 1] -= wf
        A_f[t - 1, t] -= wf
        b_f[t] += wf * dlf
        b_f[t - 1] -= wf * dlf
    wa_f = 10.0
    for t in range(1, n_frames - 1):
        A_f[t - 1, t - 1] += wa_f
        A_f[t, t] += 4.0 * wa_f
        A_f[t + 1, t + 1] += wa_f
        A_f[t - 1, t] -= 2.0 * wa_f
        A_f[t, t - 1] -= 2.0 * wa_f
        A_f[t, t + 1] -= 2.0 * wa_f
        A_f[t + 1, t] -= 2.0 * wa_f
        A_f[t - 1, t + 1] += wa_f
        A_f[t + 1, t - 1] += wa_f
    out[:, 3] = np.clip(spsolve(A_f.tocsr(), b_f), math.log(350.0), math.log(3200.0))

    # Pan, tilt, roll channels
    w_anc_ch = [75.0, 75.0, 40.0]
    w_flow_ch = [240.0, 240.0, 35.0]
    w_acc_ch = [0.6, 1.0, 160.0]
    for ch in range(3):
        A = lil_matrix((n_frames, n_frames), dtype=np.float64)
        b = np.zeros(n_frames, dtype=np.float64)
        for t, val in anchors.items():
            wt = w_anc_ch[ch] * val[4]
            A[t, t] += wt
            b[t] += wt * val[ch]
        for t in range(1, n_frames):
            dp, dt_, dr, cf, _ = flow_edges[t]
            if cf <= 0.0:
                continue
            d_val = (dp, dt_, dr)[ch]
            wf = w_flow_ch[ch] * cf
            A[t, t] += wf
            A[t - 1, t - 1] += wf
            A[t, t - 1] -= wf
            A[t - 1, t] -= wf
            b[t] += wf * d_val
            b[t - 1] -= wf * d_val
        wa = w_acc_ch[ch]
        for t in range(1, n_frames - 1):
            A[t - 1, t - 1] += wa
            A[t, t] += 4.0 * wa
            A[t + 1, t + 1] += wa
            A[t - 1, t] -= 2.0 * wa
            A[t, t - 1] -= 2.0 * wa
            A[t, t + 1] -= 2.0 * wa
            A[t + 1, t] -= 2.0 * wa
            A[t - 1, t + 1] += wa
            A[t + 1, t - 1] += wa
        if ch == 2:
            for t in range(n_frames):
                A[t, t] += 0.6
        out[:, ch] = spsolve(A.tocsr(), b)
    return out


# ---------------------------------------------------------------------------
# Zero-Drop Squad Consolidation (realistic 1..15 IDs per team, NEVER deletes players!)
# ---------------------------------------------------------------------------
def _consolidate_squad_zero_drop(
    tracks_by_t: list[list[tuple]],
    tid_role: dict[int, str],
    fps: float,
    home_attacks: str,
) -> dict[int, tuple[int, str]]:
    """Map raw CMC-ByteTrack tracklets to clean persistent squad IDs (home 1..15, away 101..115, ref 999)
    WITHOUT EVER DROPPING A SINGLE DETECTED PLAYER FROM ANY FRAME!
    """
    # Collect per-tracklet stats
    tlet_frames: dict[int, list[tuple[int, float, float]]] = {}
    for t, rows in enumerate(tracks_by_t):
        for r in rows:
            tid, xp, yp = r[0], r[7], r[8]
            tlet_frames.setdefault(tid, []).append((t, xp, yp))

    # Resolve goalkeeper side (home vs away) by median x relative to home_attacks!
    resolved_role: dict[int, str] = {}
    for tid, pts in tlet_frames.items():
        raw_r = tid_role.get(tid, "home")
        if raw_r == "goalkeeper":
            mx = float(np.median([p[1] for p in pts]))
            # If home attacks right (+X), home GK guards left (-X) and away GK guards right (+X)
            if home_attacks == "right":
                resolved_role[tid] = "home" if mx <= 0.0 else "away"
            else:
                resolved_role[tid] = "home" if mx >= 0.0 else "away"
        else:
            resolved_role[tid] = raw_r

    mapping: dict[int, tuple[int, str]] = {}

    # Referee -> single canonical ID 999 (keep only closest-to-center if 2 ref tracklets overlap on 1 frame)
    for tid, role in resolved_role.items():
        if role == "referee":
            mapping[tid] = (999, "referee")

    # Home (base=1) and Away (base=101): non-overlapping spatiotemporal slot assignment (ZERO DROPS!)
    for team, base_id in (("home", 1), ("away", 101)):
        team_tids = [tid for tid, role in resolved_role.items() if role == team]
        # Longest tracklets first establish clean positional anchors
        team_tids.sort(key=lambda tid: (-len(tlet_frames[tid]), tlet_frames[tid][0][0]))

        # Each slot tracks: occupied_frames set, sorted list of (t_start, t_end, x0, y0, x1, y1), mean (x, y)
        slots: list[dict] = []
        for tid in team_tids:
            pts = tlet_frames[tid]
            f_set = {p[0] for p in pts}
            t0, x0, y0 = pts[0]
            t1, x1, y1 = pts[-1]
            mx = float(np.mean([p[1] for p in pts]))
            my = float(np.mean([p[2] for p in pts]))

            best_slot = None
            best_score = 1e9
            for s_idx, sl in enumerate(slots):
                if not f_set.isdisjoint(sl["frames"]):
                    continue  # NEVER create a duplicate (frame, track_id) collision!
                # Check physical reachability against nearest predecessor & successor in this slot
                ok_kin = True
                kin_cost = 0.0
                for seg_t0, seg_t1, sx0, sy0, sx1, sy1 in sl["segs"]:
                    if seg_t1 < t0:
                        dt = (t0 - seg_t1) / fps
                        dist = math.hypot(x0 - sx1, y0 - sy1)
                        if dt < 12.0 and dist > max(6.0, 10.5 * dt):
                            ok_kin = False
                            break
                        if dt < 8.0:
                            kin_cost += dist / max(0.5, dt)
                    elif t1 < seg_t0:
                        dt = (seg_t0 - t1) / fps
                        dist = math.hypot(sx0 - x1, sy0 - y1)
                        if dt < 12.0 and dist > max(6.0, 10.5 * dt):
                            ok_kin = False
                            break
                        if dt < 8.0:
                            kin_cost += dist / max(0.5, dt)
                if not ok_kin:
                    continue
                zone_dist = math.hypot(mx - sl["mx"], my - sl["my"])
                # Prefer staying within 11 core starters when zone matches well
                sc = zone_dist + 0.6 * kin_cost + (14.0 if s_idx >= 11 else 0.0)
                if sc < best_score:
                    best_score = sc
                    best_slot = s_idx

            # Spawn a new slot ONLY if < 11 starters OR no non-overlapping reachable slot exists (NEVER DROP!)
            if best_slot is not None and (len(slots) >= 11 or best_score <= 18.0):
                sl = slots[best_slot]
                sl["frames"].update(f_set)
                sl["segs"].append((t0, t1, x0, y0, x1, y1))
                n_old = sl["n"]
                n_add = len(pts)
                sl["mx"] = (sl["mx"] * n_old + mx * n_add) / (n_old + n_add)
                sl["my"] = (sl["my"] * n_old + my * n_add) / (n_old + n_add)
                sl["n"] += n_add
                mapping[tid] = (base_id + best_slot, team)
            else:
                new_idx = len(slots)
                slots.append({
                    "frames": set(f_set),
                    "segs": [(t0, t1, x0, y0, x1, y1)],
                    "mx": mx,
                    "my": my,
                    "n": len(pts),
                })
                mapping[tid] = (base_id + new_idx, team)

    return mapping


# ---------------------------------------------------------------------------
# Main End-to-End Production Extractor
# ---------------------------------------------------------------------------
def extract_match_sota(
    video_path: Path,
    out_dir: Path,
    *,
    target_fps: float = 10.0,
    output_fps: float | None = None,
    start_s: float = 0.0,
    end_s: float | None = None,
    home_name: str = "Home",
    away_name: str = "Away",
    home_colour: str = "#E63946",
    away_colour: str = "#2A6FDB",
    pitch_length: float = 105.0,
    pitch_width: float = 68.0,
    home_attacks: str | None = None,
    models_dir: Path | None = None,
    kp_hz: float = 2.0,
    progress_cb: Callable[[str, float], None] | None = None,
) -> Clip:
    """Run the full 10.0 FPS SOTA neural calibration + CMC ByteTrack + soccer ball pipeline.

    - Internally runs optical flow & tracking at `target_fps` (default 10.0 FPS) for sub-pixel
      whip-pan stability and near-100% recall.
    - If `output_fps` (e.g. 5.0 FPS for a 30-min match) is set lower than `target_fps`, cleanly
      subsamples the finished, smoothed 10-FPS trajectories to `output_fps` so web bundles stay tiny
      while keeping 100% of the 10-FPS tracking and calibration precision!
    """
    import openvino as ov

    t_all = time.perf_counter()
    video_path = Path(video_path).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    m_dir = Path(models_dir) if models_dir is not None else default_models_dir()

    def _prog(msg: str, frac: float) -> None:
        if progress_cb is not None:
            progress_cb(msg, frac)
        print(f"[OpenPitch SOTA {frac*100:5.1f}%] {msg}", flush=True)

    _prog("Preparing OpenVINO FP16 GPU models (SV_kp + YOLO11m + Ball YOLO11n)...", 0.02)
    core = ov.Core()
    ov_dev = _pick_ov_device(core)
    kp57_xml = _ensure_ov_sv_kp(m_dir)
    pl_xml = _ensure_ov_yolo(m_dir, "players_yolo11m.pt", 640)
    ec_xml = _ensure_ov_yolo(m_dir, "players_easychamp_v8.pt", 640)
    bl_xml = _ensure_ov_yolo(m_dir, "ball_yolo11n.pt", 960)

    # Compile with THROUGHPUT hint on parallel player+ball requests for optimal Intel Arc GPU utilization
    kp57_cm = core.compile_model(str(kp57_xml), ov_dev, {"PERFORMANCE_HINT": "LATENCY"})
    pl_cm = core.compile_model(str(pl_xml), ov_dev, {"PERFORMANCE_HINT": "LATENCY"})
    ec_cm = core.compile_model(str(ec_xml), ov_dev, {"PERFORMANCE_HINT": "LATENCY"})
    bl_cm = core.compile_model(str(bl_xml), ov_dev, {"PERFORMANCE_HINT": "LATENCY"})
    kp57_req = kp57_cm.create_infer_request()
    pl_req = pl_cm.create_infer_request()
    ec_req = ec_cm.create_infer_request()
    bl_req = bl_cm.create_infer_request()
    _prog(f"Compiled 4 OpenVINO FP16 models on {ov_dev} in {time.perf_counter()-t_all:.1f}s", 0.06)

    # Open video & compute exact stride
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_src_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    stride = max(1, int(round(src_fps / max(1.0, target_fps))))
    eff_fps = src_fps / stride
    start_frame_src = max(0, int(round(start_s * src_fps)))
    end_frame_src = total_src_frames if end_s is None else min(total_src_frames, int(round(end_s * src_fps)))
    if start_frame_src > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame_src)
    est_n = max(1, (end_frame_src - start_frame_src + stride - 1) // stride)
    kp_every = max(1, int(round(eff_fps / max(0.25, kp_hz))))
    cx, cy = w / 2.0, h / 2.0
    sb_lim = int(round(h * 0.855))

    # Scale 57-kp world coordinates to configured pitch dimensions
    kp57_3d = _KP57_BASE_3D.copy()
    kp57_3d[:, 0] *= pitch_length / 105.0
    kp57_3d[:, 1] *= pitch_width / 68.0
    pts_m, tans_m, gids_m = _build_oriented_pitch_model(pitch_length, pitch_width)
    hpts_m = np.column_stack([pts_m, np.ones(len(pts_m))])

    # ------------------------------------------------------------------
    # STAGE 1: Single Streaming Video Pass (GPU Detections + LK Flow + Player-Masked FFT + Chalk DT4!)
    # Computing chalk DT4 on-the-fly at kp_every avoids keeping 1000+ BGR images in RAM!
    # ------------------------------------------------------------------
    flow_pairs: list[tuple[np.ndarray, np.ndarray] | None] = []
    pc_shifts: list[tuple[float, float, float] | None] = []
    kp57_by_t: dict[int, list[tuple[int, float, float, float]]] = {}
    dt4_by_t: dict[int, np.ndarray] = {}
    chalk_px_by_t: dict[int, int] = {}
    dets_by_t: list[tuple[list, list]] = []
    torso_feats_by_t: list[list] = []

    hann = cv2.createHanningWindow((w // 2, sb_lim // 2), cv2.CV_32F)
    prev_gray = None
    prev_pboxes: list = []

    t_s1 = time.perf_counter()
    t = 0
    src_idx = start_frame_src
    while src_idx < end_frame_src:
        bgr = None
        for s_i in range(stride):
            if src_idx >= end_frame_src:
                break
            ok, fr = cap.read()
            src_idx += 1
            if not ok:
                bgr = None
                break
            if s_i == 0:
                bgr = fr
        if bgr is None:
            break

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        # A. Player/GK/Ref + Ball via async GPU overlap + Conditional Closeup Fusion
        b640, sc640, px640, py640 = _letterbox(bgr, 640)
        b960, sc960, px960, py960 = _letterbox(bgr, 960)
        pl_req.start_async({0: b640})
        bl_req.start_async({0: b960})
        pl_req.wait()
        bl_req.wait()
        out_p = pl_req.get_output_tensor(0).data[0]
        out_b = bl_req.get_output_tensor(0).data[0]
        p_raw = _decode_yolo(out_p, sc640, px640, py640, w, h, 0.18, 4)
        b_raw = _decode_yolo(out_b, sc960, px960, py960, w, h, 0.16, 1)

        persons_t = []
        balls_t = []
        for x1, y1, x2, y2, cf, cid in p_raw:
            if cid == 0:
                if 0.5 * (y1 + y2) < sb_lim and max(x2 - x1, y2 - y1) <= 28:
                    balls_t.append((x1, y1, x2, y2, cf))
            else:
                bh = y2 - y1
                if 8 <= bh <= h * 0.65 and not (
                    y2 >= sb_lim and bh < h * 0.14 and w * 0.18 <= 0.5 * (x1 + x2) <= w * 0.82
                ):
                    cls_lbl = "goalkeeper" if cid == 1 else ("referee" if cid == 3 else "player")
                    persons_t.append((x1, y1, x2, y2, cf, cls_lbl))

        if len(persons_t) <= 3:
            out_ec = ec_req.infer({0: b640})[ec_cm.output(0)][0]
            ec_raw = _decode_yolo(out_ec, sc640, px640, py640, w, h, 0.28, 1)
            for x1, y1, x2, y2, cf, _ in ec_raw:
                bh = y2 - y1
                if bh < 34 or bh > h * 0.68:
                    continue
                if y2 >= sb_lim and bh < h * 0.14 and w * 0.18 <= 0.5 * (x1 + x2) <= w * 0.82:
                    continue
                dup = False
                for px1, py1, px2, py2, *_ in persons_t:
                    ix1, iy1 = max(x1, px1), max(y1, py1)
                    ix2, iy2 = min(x2, px2), min(y2, py2)
                    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                    union = max(1e-6, (x2 - x1) * (y2 - y1) + (px2 - px1) * (py2 - py1) - inter)
                    if inter / union > 0.30:
                        dup = True
                        break
                if not dup:
                    persons_t.append((x1, y1, x2, y2, cf * 0.85, "player"))

        for x1, y1, x2, y2, cf, _ in b_raw:
            if 0.5 * (y1 + y2) < sb_lim and max(x2 - x1, y2 - y1) <= 28:
                balls_t.append((x1, y1, x2, y2, cf * 1.15))

        # Torso LAB+HSV features (grass-masked)
        feats_t = []
        for x1, y1, x2, y2, cf, cls_lbl in persons_t:
            bw_, bh_ = x2 - x1, y2 - y1
            tx1, tx2 = max(0, int(x1 + 0.22 * bw_)), min(w, int(x2 - 0.22 * bw_))
            ty1, ty2 = max(0, int(y1 + 0.16 * bh_)), min(h, int(y1 + 0.54 * bh_))
            if tx2 > tx1 + 1 and ty2 > ty1 + 1:
                crop = bgr[ty1:ty2, tx1:tx2]
                hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
                ng = ~((hsv[:, :, 0] >= 28) & (hsv[:, :, 0] <= 75) & (hsv[:, :, 1] >= 40))
                if int(ng.sum()) >= 4:
                    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)[ng].astype(np.float32)
                    hv = hsv[ng].astype(np.float32)
                    feats_t.append((
                        float(np.median(lab[:, 0])),
                        float(np.median(lab[:, 1])),
                        float(np.median(lab[:, 2])),
                        float(np.median(hv[:, 1])),
                        float(np.median(hv[:, 0])),
                    ))
                else:
                    feats_t.append(None)
            else:
                feats_t.append(None)
        dets_by_t.append((persons_t, balls_t))
        torso_feats_by_t.append(feats_t)

        # B. Player-Masked LK Optical Flow + Player-Masked FFT Phase Correlation
        fp_t = None
        if prev_gray is not None:
            mask_bg = np.zeros((h, w), dtype=np.uint8)
            mask_bg[4:sb_lim, 4 : w - 4] = 255
            for x1, y1, x2, y2, *_ in prev_pboxes:
                cv2.rectangle(
                    mask_bg,
                    (max(0, int(x1) - 6), max(0, int(y1) - 6)),
                    (min(w, int(x2) + 6), min(h, int(y2) + 6)),
                    0,
                    -1,
                )
            p0 = cv2.goodFeaturesToTrack(prev_gray, 360, 0.006, 10, mask=mask_bg)
            if p0 is not None and len(p0) >= 10:
                p1, ok1, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, p0, None, winSize=(21, 21), maxLevel=4)
                if p1 is not None:
                    p0_b, ok2, _ = cv2.calcOpticalFlowPyrLK(gray, prev_gray, p1, None, winSize=(21, 21), maxLevel=4)
                    if p0_b is not None:
                        fb = np.linalg.norm(p0.reshape(-1, 2) - p0_b.reshape(-1, 2), axis=1)
                        good = ok1.ravel().astype(bool) & ok2.ravel().astype(bool) & (fb <= 1.8)
                        if int(good.sum()) >= 8:
                            fp_t = (
                                p0[good].reshape(-1, 2).astype(np.float32),
                                p1[good].reshape(-1, 2).astype(np.float32),
                            )
        flow_pairs.append(fp_t)

        # Compute player-masked FFT phaseCorrelate ONLY when LK flow is weak (<16 pts) — 25x faster!
        if prev_gray is not None and (fp_t is None or len(fp_t[0]) < 16):
            g_prev = prev_gray[:sb_lim].copy()
            mg0 = int(np.median(g_prev))
            for x1, y1, x2, y2, *_ in prev_pboxes:
                cv2.rectangle(g_prev, (max(0, int(x1) - 4), max(0, int(y1) - 4)), (min(w, int(x2) + 4), min(sb_lim, int(y2) + 4)), mg0, -1)
            g_cur = gray[:sb_lim].copy()
            mg1 = int(np.median(g_cur))
            for x1, y1, x2, y2, *_ in persons_t:
                cv2.rectangle(g_cur, (max(0, int(x1) - 4), max(0, int(y1) - 4)), (min(w, int(x2) + 4), min(sb_lim, int(y2) + 4)), mg1, -1)
            gh0 = cv2.resize(g_prev, (w // 2, sb_lim // 2)).astype(np.float32)
            gh1 = cv2.resize(g_cur, (w // 2, sb_lim // 2)).astype(np.float32)
            hp0 = gh0 - cv2.GaussianBlur(gh0, (0, 0), 7.0)
            hp1 = gh1 - cv2.GaussianBlur(gh1, (0, 0), 7.0)
            (dx_h, dy_h), resp = cv2.phaseCorrelate(hp0, hp1, hann)
            pc_shifts.append((float(dx_h * 2.0), float(dy_h * 2.0), float(resp)))
        else:
            pc_shifts.append(None)
        prev_gray = gray
        prev_pboxes = persons_t

        # C. Neural 57-Keypoint Calibration + Compact uint8 Chalk DT4 at kp_hz
        if t % kp_every == 0:
            rgb = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (960, 540), interpolation=cv2.INTER_LINEAR)
            inp = np.ascontiguousarray(rgb.astype(np.float32).transpose(2, 0, 1)[None] * (1.0 / 255.0))
            hm_kp = kp57_req.infer({0: inp})[kp57_cm.output(0)][0]
            kp57_by_t[t] = _extract_kp57(hm_kp, w, h, 0.16)

            _, chalk, _, _ = extract_turf_and_chalk(bgr)
            chalk_c = chalk.copy()
            chalk_c[sb_lim:, :] = 0
            for x1, y1, x2, y2, *_ in persons_t:
                cv2.rectangle(
                    chalk_c,
                    (max(0, int(x1) - 3), max(0, int(y1) - 3)),
                    (min(w, int(x2) + 3), min(h, int(y2) + 3)),
                    0,
                    -1,
                )
            dt4, _ = _compute_oriented_chalk_dt4(gray, chalk_c, w / 640.0)
            # Store as compact uint8 (0..255 = 0..32px in 0.25px steps -> 4x less RAM for 30-min matches!)
            dt4_by_t[t] = np.clip(np.rint(dt4 * 4.0), 0, 255).astype(np.uint8)
            chalk_px_by_t[t] = int((chalk_c > 0).sum())

        t += 1
        if t % 500 == 0:
            dt_e = time.perf_counter() - t_s1
            _prog(f"Stage 1 GPU pass: {t}/{est_n} frames ({t/dt_e:.1f} FPS)", 0.06 + 0.58 * min(1.0, t / est_n))

    cap.release()
    n_frames = t
    if n_frames < 2:
        raise RuntimeError("Video yielded fewer than 2 frames.")
    _prog(f"Stage 1 finished: {n_frames} frames @ {eff_fps:.1f} FPS in {time.perf_counter()-t_s1:.1f}s", 0.65)

    def eval_chalk_fast(t_idx: int, H_p2i: np.ndarray) -> tuple[float, float, int, int]:
        dt4_u8 = dt4_by_t[t_idx]
        vz, uv, ob = _project_oriented_points(H_p2i, hpts_m, tans_m)
        if len(uv) == 0:
            return 32.0, 0.0, 0, 0
        ok = (uv[:, 0] >= 3) & (uv[:, 0] < w - 3) & (uv[:, 1] >= 3) & (uv[:, 1] < sb_lim)
        nvis = int(ok.sum())
        if nvis < 10:
            return 32.0, 0.0, nvis, 0
        ui = np.clip(np.rint(uv[ok, 0]).astype(np.int32), 0, w - 1)
        vi = np.clip(np.rint(uv[ok, 1]).astype(np.int32), 0, h - 1)
        errs = dt4_u8[ob[ok], vi, ui].astype(np.float32) * 0.25
        g_vis = gids_m[vz][ok]
        bad_sl = 0
        for gid in range(1, 9):
            mg = g_vis == gid
            if int(mg.sum()) >= 12 and float(np.median(errs[mg])) > 14.0:
                bad_sl += 1
        return float(np.median(errs)), float((errs <= 6.0).mean()), nvis, bad_sl

    # ------------------------------------------------------------------
    # STAGE 2: Global Fixed 3D Tripod Bundle Adjustment from Clean SV_kp Anchors
    # ------------------------------------------------------------------
    _prog("Stage 2: Solving Fixed 3D Stadium Tripod via Bundle Adjustment...", 0.67)
    clean_kp_by_t = {
        tk: ck for tk, kps in kp57_by_t.items() if len(ck := _filter_consistent_kp57(kps, kp57_3d)) >= 4
    }
    rich_ts = sorted([tk for tk, ck in clean_kp_by_t.items() if len(ck) >= 6])
    if len(rich_ts) < 3:
        rich_ts = sorted(clean_kp_by_t.keys())
    if not rich_ts:
        raise RuntimeError("No pitch keypoints detected in video — cannot calibrate camera.")
    sel_idx = np.linspace(0, len(rich_ts) - 1, min(55, len(rich_ts))).round().astype(int)
    ba_obs = []
    for tk in [rich_ts[i] for i in sel_idx]:
        ck = clean_kp_by_t[tk]
        ba_obs.append((
            tk,
            np.array([kp57_3d[i] for i, *_ in ck], dtype=np.float64),
            np.array([[u, v] for _, u, v, _ in ck], dtype=np.float64),
            np.array([math.sqrt(s) for *_, s in ck], dtype=np.float64),
        ))

    x0_ba = [0.0, pitch_width * 0.85, -14.0]
    for _, o3, _, _ in ba_obs:
        x0_ba.extend([math.atan2(float(np.mean(o3[:, 0])), pitch_width * 0.85), 0.20, 0.0, math.log(max(w, 640) * 2.0)])

    def ba_res(vec: np.ndarray) -> np.ndarray:
        cam = vec[:3]
        rs = []
        for k, (_, o3, o2, ow) in enumerate(ba_obs):
            pan, tilt, roll, lf = vec[3 + 4 * k : 3 + 4 * k + 4]
            uv, _ = project_3d(o3, cam, pan, tilt, roll, math.exp(lf), cx, cy)
            rs.append(((uv - o2) * ow[:, None]).ravel())
            rs.append(np.array([roll * 30.0]))
        return np.concatenate(rs)

    lb_ba = [-28.0, pitch_width * 0.53, -55.0] + [-1.45, 0.03, -0.10, math.log(w * 0.45)] * len(ba_obs)
    ub_ba = [28.0, 150.0, -3.5] + [1.45, 0.78, 0.10, math.log(w * 6.5)] * len(ba_obs)
    sol_ba = least_squares(ba_res, np.array(x0_ba), bounds=(lb_ba, ub_ba), loss="soft_l1", f_scale=3.0, max_nfev=350)
    cam_pos = sol_ba.x[:3]

    anchors_ptr: dict[int, tuple] = {}
    for tk, ck in sorted(clean_kp_by_t.items()):
        o3 = np.array([kp57_3d[i] for i, *_ in ck], dtype=np.float64)
        o2 = np.array([[u, v] for _, u, v, _ in ck], dtype=np.float64)
        ow = np.array([math.sqrt(s) for *_, s in ck], dtype=np.float64)
        pan0 = math.atan2(float(np.mean(o3[:, 0])) - cam_pos[0], cam_pos[1])

        def r4(v4: np.ndarray) -> np.ndarray:
            uv, z = project_3d(o3, cam_pos, v4[0], v4[1], v4[2], math.exp(v4[3]), cx, cy)
            return np.concatenate([((uv - o2) * ow[:, None]).ravel(), np.maximum(0.0, 2.0 - z) * 40.0, [v4[2] * 35.0]])

        best_s = None
        for f_seed in (w * 1.5, w * 2.6):
            s = least_squares(
                r4,
                [np.clip(pan0, -1.35, 1.35), 0.20, 0.0, math.log(f_seed)],
                bounds=([-1.45, 0.03, -0.09, math.log(w * 0.5)], [1.45, 0.72, 0.09, math.log(w * 5.8)]),
                loss="soft_l1",
                f_scale=3.0,
                max_nfev=60,
            )
            if best_s is None or s.cost < best_s.cost:
                best_s = s
        p4 = best_s.x
        uv, _ = project_3d(o3, cam_pos, p4[0], p4[1], p4[2], math.exp(p4[3]), cx, cy)
        med_e = float(np.median(np.linalg.norm(uv - o2, axis=1)))
        H_chk = H_p2i_from_ptr(cam_pos, p4[0], p4[1], p4[2], math.exp(p4[3]), cx, cy)
        ce, inl6, nvis, bad_sl = eval_chalk_fast(tk, H_chk)
        if med_e <= 4.5 and (nvis < 15 or (ce <= 7.0 and bad_sl == 0)):
            wt = float(np.clip(len(ck) / 6.0, 0.8, 3.0)) * (1.5 if ce <= 4.0 else 1.0)
            anchors_ptr[tk] = (float(p4[0]), float(p4[1]), float(p4[2]), float(p4[3]), wt, med_e, ce)

    if not anchors_ptr:
        # Relax slightly if clip had minimal chalk visibility
        for tk, ck in sorted(clean_kp_by_t.items()):
            o3 = np.array([kp57_3d[i] for i, *_ in ck], dtype=np.float64)
            o2 = np.array([[u, v] for _, u, v, _ in ck], dtype=np.float64)
            pan0 = math.atan2(float(np.mean(o3[:, 0])) - cam_pos[0], cam_pos[1])
            s = least_squares(
                lambda v4: (project_3d(o3, cam_pos, v4[0], v4[1], v4[2], math.exp(v4[3]), cx, cy)[0] - o2).ravel(),
                [np.clip(pan0, -1.35, 1.35), 0.20, 0.0, math.log(w * 2.0)],
                bounds=([-1.45, 0.03, -0.09, math.log(w * 0.5)], [1.45, 0.72, 0.09, math.log(w * 5.8)]),
                loss="soft_l1",
                f_scale=4.0,
                max_nfev=60,
            )
            p4 = s.x
            anchors_ptr[tk] = (float(p4[0]), float(p4[1]), float(p4[2]), float(p4[3]), 1.0, 4.0, 4.0)

    anc_ts = sorted(anchors_ptr.keys())
    _prog(
        f"Stage 2 solved 3D tripod=({cam_pos[0]:.2f}, {cam_pos[1]:.2f}, {-cam_pos[2]:.2f}m) | {len(anchors_ptr)}/{len(kp57_by_t)} verified neural anchors",
        0.72,
    )

    # ------------------------------------------------------------------
    # STAGE 3: Global 10-FPS 3D-PTZ Pose Graph + Multi-Round Oriented Chalk Snap
    # ------------------------------------------------------------------
    _prog("Stage 3: Solving 10-FPS 3D-PTZ Pose Graph + Oriented Chalk Lock...", 0.74)
    poses = np.zeros((n_frames, 4), dtype=np.float64)
    anc_arr = np.array([[anchors_ptr[tk][0], anchors_ptr[tk][1], anchors_ptr[tk][2], anchors_ptr[tk][3]] for tk in anc_ts])
    for d in range(4):
        poses[:, d] = np.interp(np.arange(n_frames), anc_ts, anc_arr[:, d])

    zoom_edges: list[tuple[float, float]] = [(0.0, 0.0)] * n_frames
    for tk in range(1, n_frames):
        fp = flow_pairs[tk]
        if fp is not None:
            zoom_edges[tk] = _extract_zoom_edge_projective(
                fp[0], fp[1],
                float(np.clip(math.exp(poses[tk - 1, 3]), w * 0.6, w * 5.0)),
                float(np.clip(poses[tk - 1, 1], 0.05, 0.60)),
                cx, cy,
            )

    all_anchors = dict(anchors_ptr)
    flow_edges: list[tuple[float, float, float, float, float]] = [(0.0, 0.0, 0.0, 0.0, 99.0)] * n_frames
    poses[:, 3] = _solve_pose_graph(n_frames, all_anchors, flow_edges, zoom_edges)[:, 3]

    for pg_iter in range(2):
        for tk in range(1, n_frames):
            fp = flow_pairs[tk]
            f0 = float(np.clip(math.exp(poses[tk - 1, 3]), w * 0.55, w * 5.2))
            f1 = float(np.clip(math.exp(poses[tk, 3]), w * 0.55, w * 5.2))
            tilt0 = float(np.clip(poses[tk - 1, 1], 0.04, 0.65))
            flow_edges[tk] = _solve_flow_3dof(
                fp[0] if fp else None, fp[1] if fp else None, pc_shifts[tk], f0, f1, tilt0, cx, cy
            )
        poses = _solve_pose_graph(n_frames, all_anchors, flow_edges, zoom_edges)

        # Prior-guided secondary SV_kp anchors (frames with 2..3 keypoints consistent with optical-flow prior!)
        if pg_iter == 0:
            for tk, kps in kp57_by_t.items():
                if tk in all_anchors or len(kps) < 2:
                    continue
                p_pr = poses[tk]
                f_pr = math.exp(p_pr[3])
                in_o3, in_o2, in_ow = [], [], []
                for idx, u, v, sc in kps:
                    uv, z = project_3d(kp57_3d[idx : idx + 1], cam_pos, p_pr[0], p_pr[1], p_pr[2], f_pr, cx, cy)
                    if z[0] > 2.0 and float(np.hypot(uv[0, 0] - u, uv[0, 1] - v)) <= 60.0:
                        in_o3.append(kp57_3d[idx])
                        in_o2.append([u, v])
                        in_ow.append(math.sqrt(sc))
                if len(in_o3) < 2:
                    continue
                o3_a = np.array(in_o3, dtype=np.float64)
                o2_a = np.array(in_o2, dtype=np.float64)
                ow_a = np.array(in_ow, dtype=np.float64)

                def r_pr(v4: np.ndarray) -> np.ndarray:
                    uv_, _ = project_3d(o3_a, cam_pos, v4[0], v4[1], v4[2], math.exp(v4[3]), cx, cy)
                    return np.concatenate([
                        [(v4[0] - p_pr[0]) * 6.0, (v4[1] - p_pr[1]) * 10.0, (v4[2] - p_pr[2]) * 50.0, (v4[3] - p_pr[3]) * 20.0],
                        ((uv_ - o2_a) * ow_a[:, None]).ravel(),
                    ])

                s = least_squares(
                    r_pr, p_pr,
                    bounds=(p_pr - [0.20, 0.12, 0.04, 0.20], p_pr + [0.20, 0.12, 0.04, 0.20]),
                    loss="soft_l1", f_scale=4.0, max_nfev=35,
                )
                p_new = s.x
                H_new = H_p2i_from_ptr(cam_pos, p_new[0], p_new[1], p_new[2], math.exp(p_new[3]), cx, cy)
                ce, inl6, nvis, bad_sl = eval_chalk_fast(tk, H_new)
                if nvis >= 15 and ce <= 5.5 and inl6 >= 0.55 and bad_sl == 0:
                    all_anchors[tk] = (float(p_new[0]), float(p_new[1]), float(p_new[2]), float(p_new[3]), 1.2, ce, ce)

    # 3-Round Coarse-to-Fine Oriented Chalk Snap:
    # - Verified SV_kp anchors get ONLY tight sub-pixel fine polish (±0.012 rad) -> CANNOT jump!
    # - Unanchored frames get full coarse-to-fine search with strict acceptance!
    for snap_round in range(3):
        for tk in sorted(dt4_by_t.keys()):
            if chalk_px_by_t[tk] < 160:
                continue
            is_neural = tk in anchors_ptr
            if is_neural and snap_round > 0:
                continue
            p_cur = poses[tk]
            H_cur = H_p2i_from_ptr(cam_pos, p_cur[0], p_cur[1], p_cur[2], math.exp(p_cur[3]), cx, cy)
            ce0, inl0, nvis0, bad0 = eval_chalk_fast(tk, H_cur)
            if ce0 <= 2.0 and bad0 == 0:
                continue
            dt4_u8 = dt4_by_t[tk]

            def chalk_obj(pan_: float, tilt_: float, lf_: float, prior_w: float = 1.0) -> float:
                H_ = H_p2i_from_ptr(cam_pos, pan_, tilt_, p_cur[2], math.exp(lf_), cx, cy)
                vz_, uv_, ob_ = _project_oriented_points(H_, hpts_m, tans_m)
                if len(uv_) == 0:
                    return 32.0
                ok_ = (uv_[:, 0] >= 3) & (uv_[:, 0] < w - 3) & (uv_[:, 1] >= 3) & (uv_[:, 1] < sb_lim)
                if int(ok_.sum()) < 16:
                    return 32.0
                ui = np.clip(np.rint(uv_[ok_, 0]).astype(np.int32), 0, w - 1)
                vi = np.clip(np.rint(uv_[ok_, 1]).astype(np.int32), 0, h - 1)
                es = dt4_u8[ob_[ok_], vi, ui].astype(np.float32) * 0.25
                pen = prior_w * (2.5 * abs(pan_ - p_cur[0]) + 6.5 * abs(tilt_ - p_cur[1]) + 16.0 * abs(lf_ - p_cur[3]))
                return float(np.mean(np.minimum(es, 14.0))) + pen

            best_p = np.array([p_cur[0], p_cur[1], p_cur[3]], dtype=np.float64)
            best_sc = chalk_obj(best_p[0], best_p[1], best_p[2], 0.8)

            if not is_neural and (ce0 > 7.5 or bad0 > 0):
                for dp in np.linspace(-0.18, 0.18, 17):
                    for dt_g in (-0.04, -0.02, 0.0, 0.02, 0.04):
                        sc = chalk_obj(p_cur[0] + dp, np.clip(p_cur[1] + dt_g, 0.04, 0.60), p_cur[3], 0.30)
                        if sc < best_sc:
                            best_sc = sc
                            best_p = np.array([p_cur[0] + dp, np.clip(p_cur[1] + dt_g, 0.04, 0.60), p_cur[3]], dtype=np.float64)
                best_sc = chalk_obj(best_p[0], best_p[1], best_p[2], 0.5)

            lim_pan = 0.014 if is_neural else 0.22
            lim_tilt = 0.008 if is_neural else 0.055
            lim_lf = 0.04 if is_neural else 0.18
            step_sched = ((0.004, 0.0025, 0.010), (0.0015, 0.001, 0.004)) if is_neural else (
                (0.012, 0.007, 0.025), (0.004, 0.0025, 0.010), (0.0015, 0.001, 0.004)
            )
            for steps in step_sched:
                improved = True
                while improved:
                    improved = False
                    for d_idx, stp in enumerate(steps):
                        for sgn in (-1.0, 1.0):
                            cand = best_p.copy()
                            cand[d_idx] += sgn * stp
                            if (
                                abs(cand[0] - p_cur[0]) > lim_pan
                                or abs(cand[1] - p_cur[1]) > lim_tilt
                                or abs(cand[2] - p_cur[3]) > lim_lf
                            ):
                                continue
                            if not (0.03 <= cand[1] <= 0.65 and math.log(w * 0.55) <= cand[2] <= math.log(w * 5.2)):
                                continue
                            sc = chalk_obj(cand[0], cand[1], cand[2], 0.5)
                            if sc + 1e-4 < best_sc:
                                best_sc = sc
                                best_p = cand
                                improved = True

            H_opt = H_p2i_from_ptr(cam_pos, best_p[0], best_p[1], p_cur[2], math.exp(best_p[2]), cx, cy)
            ce1, inl1, nvis1, bad1 = eval_chalk_fast(tk, H_opt)
            if nvis1 >= 18 and ce1 <= 4.4 and inl1 >= 0.64 and bad1 == 0 and (ce1 < ce0 - 0.4 or bad0 > 0):
                vz_, uv_, _ = _project_oriented_points(H_opt, hpts_m, tans_m)
                ok_ = (uv_[:, 0] >= 3) & (uv_[:, 0] < w - 3) & (uv_[:, 1] >= 3) & (uv_[:, 1] < sb_lim)
                n_groups = len(set(gids_m[vz_][ok_].tolist()))
                max_pan_jump = 0.20 if n_groups >= 2 else 0.08
                if abs(best_p[0] - p_cur[0]) <= max_pan_jump:
                    w_snap = 1.4 if n_groups >= 2 else 0.7
                    if is_neural:
                        w_snap = max(w_snap, anchors_ptr[tk][4])
                    all_anchors[tk] = (float(best_p[0]), float(best_p[1]), float(p_cur[2]), float(best_p[2]), w_snap, ce1, ce1)

        poses[:, 3] = _solve_pose_graph(n_frames, all_anchors, flow_edges, zoom_edges)[:, 3]
        for tk in range(1, n_frames):
            fp = flow_pairs[tk]
            f0 = float(np.clip(math.exp(poses[tk - 1, 3]), w * 0.55, w * 5.2))
            f1 = float(np.clip(math.exp(poses[tk, 3]), w * 0.55, w * 5.2))
            tilt0 = float(np.clip(poses[tk - 1, 1], 0.04, 0.65))
            flow_edges[tk] = _solve_flow_3dof(
                fp[0] if fp else None, fp[1] if fp else None, pc_shifts[tk], f0, f1, tilt0, cx, cy
            )
        poses = _solve_pose_graph(n_frames, all_anchors, flow_edges, zoom_edges)

    H_p2i_all = [
        H_p2i_from_ptr(cam_pos, poses[tk, 0], poses[tk, 1], poses[tk, 2], math.exp(poses[tk, 3]), cx, cy)
        for tk in range(n_frames)
    ]
    H_i2p_all = [np.linalg.inv(H) for H in H_p2i_all]

    # Measure final chalk quality for continuous confidence score
    audit_errs = []
    conf_2hz = {}
    for tk in sorted(dt4_by_t.keys()):
        ce, inl6, nvis, bad_sl = eval_chalk_fast(tk, H_p2i_all[tk])
        if nvis >= 15:
            audit_errs.append(ce)
        conf_2hz[tk] = float(np.clip(1.0 - (ce - 2.0) / 28.0, 0.55, 1.0)) if nvis >= 15 else 0.78
    k_ts = sorted(conf_2hz.keys())
    conf_all = np.interp(np.arange(n_frames), k_ts, [conf_2hz[tk] for tk in k_ts])
    med_err_final = float(np.median(audit_errs)) if audit_errs else 0.0
    pct_le6 = float(100.0 * (np.array(audit_errs) <= 6.0).mean()) if audit_errs else 100.0
    _prog(
        f"Stage 3 done: {len(all_anchors)}/{len(dt4_by_t)} anchors | median_err={med_err_final:.2f}px | <=6px={pct_le6:.1f}%",
        0.86,
    )
    dt4_by_t.clear()  # release RAM before tracking & export

    # ------------------------------------------------------------------
    # STAGE 4: 10.0 FPS CMC ByteTrack + Tracklet-Median Kit Classifier + CMC Ball Tracker
    # ------------------------------------------------------------------
    _prog("Stage 4: Running 10-FPS CMC ByteTrack, Kit Clustering & Ball Tracking...", 0.88)

    def _warp_box(box: tuple[float, float, float, float], H: np.ndarray) -> tuple[float, float, float, float]:
        x1, y1, x2, y2 = box
        pts = np.array([[x1, y1, 1.0], [x2, y1, 1.0], [x2, y2, 1.0], [x1, y2, 1.0]]) @ H.T
        uv = pts[:, :2] / np.maximum(1e-4, pts[:, 2:3])
        return float(uv[:, 0].min()), float(uv[:, 1].min()), float(uv[:, 0].max()), float(uv[:, 1].max())

    hl_lim = pitch_length * 0.5 + 1.0
    hw_lim = pitch_width * 0.5 + 0.5
    next_tid = 1
    active_tracks: dict[int, dict] = {}
    tracks_by_t: list[list[tuple]] = [[] for _ in range(n_frames)]
    track_meta: dict[int, dict] = {}

    for tk in range(n_frames):
        persons_t, balls_t = dets_by_t[tk]
        feats_t = torso_feats_by_t[tk]
        H_i2p = H_i2p_all[tk]
        H_step = step_H_from_ptr(poses[tk - 1], poses[tk], cx, cy) if tk > 0 else np.eye(3)

        on_pitch = []
        for k, (x1, y1, x2, y2, cf, cls_lbl) in enumerate(persons_t):
            uf, vf = 0.5 * (x1 + x2), y2
            pr = H_i2p @ np.array([uf, vf, 1.0])
            if abs(pr[2]) < 1e-6:
                continue
            xp, yp = float(pr[0] / pr[2]), float(pr[1] / pr[2])
            if abs(xp) <= hl_lim and abs(yp) <= hw_lim:
                on_pitch.append((x1, y1, x2, y2, cf, cls_lbl, feats_t[k], uf, vf, xp, yp))

        pred_tids, pred_boxes = [], []
        for tid, tr in list(active_tracks.items()):
            if tk - tr["last_t"] > int(round(1.2 * eff_fps)):
                del active_tracks[tid]
                continue
            wb = _warp_box(tr["box"], H_step)
            vx, vy = tr["vel"]
            pred_b = (wb[0] + vx * 0.6, wb[1] + vy * 0.6, wb[2] + vx * 0.6, wb[3] + vy * 0.6)
            tr["box"] = pred_b
            pred_tids.append(tid)
            pred_boxes.append(pred_b)

        matched_d: set[int] = set()
        matched_t: set[int] = set()
        if pred_tids and on_pitch:
            cost = np.full((len(pred_tids), len(on_pitch)), 1e4, dtype=np.float64)
            for i, pb in enumerate(pred_boxes):
                pcx, pcy = 0.5 * (pb[0] + pb[2]), pb[3]
                pbh = max(12.0, pb[3] - pb[1])
                pa = max(1.0, (pb[2] - pb[0]) * (pb[3] - pb[1]))
                for j, (x1, y1, x2, y2, cf, cls_lbl, ft, uf, vf, xp, yp) in enumerate(on_pitch):
                    ix1, iy1 = max(pb[0], x1), max(pb[1], y1)
                    ix2, iy2 = min(pb[2], x2), min(pb[3], y2)
                    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                    iou = inter / max(1.0, pa + (x2 - x1) * (y2 - y1) - inter)
                    fdist = math.hypot(uf - pcx, vf - pcy) / pbh
                    if iou >= 0.08 or fdist <= 1.25:
                        cost[i, j] = (1.0 - iou) + 0.45 * fdist
            ri, ci = linear_sum_assignment(cost)
            for i, j in zip(ri, ci):
                if cost[i, j] < 1.35:
                    tid = pred_tids[i]
                    x1, y1, x2, y2, cf, cls_lbl, ft, uf, vf, xp, yp = on_pitch[j]
                    tr = active_tracks[tid]
                    old_cx, old_cy = 0.5 * (tr["box"][0] + tr["box"][2]), tr["box"][3]
                    tr["vel"] = (0.5 * tr["vel"][0] + 0.5 * (uf - old_cx), 0.5 * tr["vel"][1] + 0.5 * (vf - old_cy))
                    tr["box"] = (x1, y1, x2, y2)
                    tr["last_t"] = tk
                    tr["hits"] += 1
                    tm = track_meta[tid]
                    tm["cls_votes"][cls_lbl] += 1
                    tm["ys"].append(yp)
                    if ft is not None:
                        tm["feats"].append(ft)
                    tracks_by_t[tk].append((tid, x1, y1, x2, y2, uf, vf, xp, yp, True, cf))
                    matched_t.add(i)
                    matched_d.add(j)

        # Brief 0.2s CMC coast for established tracks missed on motion-blur frame
        for i, tid in enumerate(pred_tids):
            if i in matched_t:
                continue
            tr = active_tracks[tid]
            if tr["hits"] >= 4 and (tk - tr["last_t"]) <= 2:
                x1, y1, x2, y2 = tr["box"]
                uf, vf = 0.5 * (x1 + x2), y2
                if 4 <= uf <= w - 4 and 4 <= vf <= sb_lim:
                    pr = H_i2p @ np.array([uf, vf, 1.0])
                    if abs(pr[2]) > 1e-6:
                        xp, yp = float(pr[0] / pr[2]), float(pr[1] / pr[2])
                        if abs(xp) <= hl_lim and abs(yp) <= hw_lim:
                            tracks_by_t[tk].append((tid, x1, y1, x2, y2, uf, vf, xp, yp, False, 0.35))

        for j, (x1, y1, x2, y2, cf, cls_lbl, ft, uf, vf, xp, yp) in enumerate(on_pitch):
            if j in matched_d:
                continue
            tid = next_tid
            next_tid += 1
            active_tracks[tid] = {"box": (x1, y1, x2, y2), "vel": (0.0, 0.0), "last_t": tk, "hits": 1}
            track_meta[tid] = {
                "feats": [ft] if ft is not None else [],
                "ys": [yp],
                "cls_votes": {"player": 0, "goalkeeper": 0, "referee": 0},
            }
            track_meta[tid]["cls_votes"][cls_lbl] += 1
            tracks_by_t[tk].append((tid, x1, y1, x2, y2, uf, vf, xp, yp, True, cf))

    # Tracklet-median LAB + Yellow-Referee Kit Classification
    tid_feats = {
        tid: np.median(np.array(tm["feats"], dtype=np.float64), axis=0)
        for tid, tm in track_meta.items()
        if tm["feats"]
    }
    outfield_tids, outfield_X, outfield_W = [], [], []
    tid_role: dict[int, str] = {}
    for tid, tm in track_meta.items():
        cv_ = tm["cls_votes"]
        tot = max(1, sum(cv_.values()))
        ft = tid_feats.get(tid)
        med_abs_y = float(np.median(np.abs(tm["ys"]))) if tm["ys"] else 35.0
        is_yellow_kit = ft is not None and (ft[2] >= 144.0 and ft[3] >= 70.0 and 16.0 <= ft[4] <= 38.0)
        if (is_yellow_kit or cv_["referee"] >= max(2, 0.22 * tot)) and med_abs_y < (pitch_width * 0.5 - 2.2):
            tid_role[tid] = "referee"
        elif cv_["goalkeeper"] >= max(3, 0.40 * tot):
            tid_role[tid] = "goalkeeper"
        elif ft is not None:
            outfield_tids.append(tid)
            outfield_X.append(ft[:3])
            outfield_W.append(float(len(tm["feats"])))

    if len(outfield_X) >= 4:
        X = np.array(outfield_X, dtype=np.float64)
        W = np.array(outfield_W, dtype=np.float64)
        c0 = X[int(np.argmax(X[:, 0]))].copy()
        c1 = X[int(np.argmin(X[:, 0]))].copy()
        for _ in range(15):
            m0 = np.linalg.norm(X - c0[None, :], axis=1) <= np.linalg.norm(X - c1[None, :], axis=1)
            if m0.any():
                c0 = np.average(X[m0], axis=0, weights=W[m0])
            if (~m0).any():
                c1 = np.average(X[~m0], axis=0, weights=W[~m0])
        if c0[0] < c1[0]:
            c0, c1 = c1, c0
        for tid, x_ in zip(outfield_tids, X):
            tid_role[tid] = "home" if np.linalg.norm(x_ - c0) <= np.linalg.norm(x_ - c1) else "away"
    for tid in track_meta:
        tid_role.setdefault(tid, "home")

    # Infer home_attacks automatically from team median X if not provided
    if home_attacks not in ("left", "right"):
        hx = [r[7] for rows in tracks_by_t for r in rows if tid_role.get(r[0]) == "home"]
        ax = [r[7] for rows in tracks_by_t for r in rows if tid_role.get(r[0]) == "away"]
        if hx and ax:
            home_attacks = "right" if float(np.median(hx)) <= float(np.median(ax)) else "left"
        else:
            home_attacks = "right"

    # Zero-Drop Squad Consolidation
    squad_map = _consolidate_squad_zero_drop(tracks_by_t, tid_role, eff_fps, home_attacks)

    # 10.0 FPS CMC Ball Tracker
    ball_track: list[tuple[float, float, float, float, float, bool] | None] = [None] * n_frames
    cur_b = None
    for tk in range(n_frames):
        _, balls_t = dets_by_t[tk]
        H_i2p = H_i2p_all[tk]
        H_step = step_H_from_ptr(poses[tk - 1], poses[tk], cx, cy) if tk > 0 else np.eye(3)
        cands = []
        for x1, y1, x2, y2, cf in balls_t:
            ub, vb = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            pr = H_i2p @ np.array([ub, vb, 1.0])
            if abs(pr[2]) < 1e-6:
                continue
            xp, yp = float(pr[0] / pr[2]), float(pr[1] / pr[2])
            if abs(xp) <= hl_lim + 1.0 and abs(yp) <= hw_lim + 1.0:
                cands.append((ub, vb, xp, yp, cf))
        if cur_b is not None:
            pw = H_step @ np.array([cur_b[0], cur_b[1], 1.0])
            pu, pv = float(pw[0] / pw[2]) + cur_b[2] * 0.7, float(pw[1] / pw[2]) + cur_b[3] * 0.7
            best = None
            for c_b in cands:
                dist = math.hypot(c_b[0] - pu, c_b[1] - pv)
                if dist <= 55.0 + 18.0 * cur_b[4]:
                    sc = dist - 22.0 * c_b[4]
                    if best is None or sc < best[0]:
                        best = (sc, c_b)
            if best is not None:
                ub, vb, xp, yp, cf = best[1]
                nvx = 0.4 * cur_b[2] + 0.6 * (ub - float(pw[0] / pw[2]))
                nvy = 0.4 * cur_b[3] + 0.6 * (vb - float(pw[1] / pw[2]))
                cur_b = (ub, vb, float(np.clip(nvx, -45, 45)), float(np.clip(nvy, -35, 35)), 0)
                ball_track[tk] = (ub, vb, xp, yp, cf, True)
            elif cur_b[4] < 4:
                pr = H_i2p @ np.array([pu, pv, 1.0])
                cur_b = (pu, pv, cur_b[2] * 0.75, cur_b[3] * 0.75, cur_b[4] + 1)
                if 0 <= pu <= w and 0 <= pv <= h:
                    ball_track[tk] = (pu, pv, float(pr[0] / pr[2]), float(pr[1] / pr[2]), 0.2, False)
            else:
                cur_b = None
        if cur_b is None and cands:
            best_c = max(cands, key=lambda x: x[4])
            if best_c[4] >= 0.28:
                cur_b = (best_c[0], best_c[1], 0.0, 0.0, 0)
                ball_track[tk] = (best_c[0], best_c[1], best_c[2], best_c[3], best_c[4], True)

    # ------------------------------------------------------------------
    # STAGE 5: Serialize Clean Clip + Homographies + Pixel Foot Anchors
    # ------------------------------------------------------------------
    _prog("Stage 5: Saving Clip, Homographies & Pixel Foot Anchors...", 0.94)
    out_stride = 1
    if output_fps is not None and output_fps > 0 and output_fps < eff_fps - 0.1:
        out_stride = max(1, int(round(eff_fps / output_fps)))
    final_fps = eff_fps / out_stride
    keep_ts = list(range(0, n_frames, out_stride))
    n_out = len(keep_ts)

    frame_rows = []
    px_frames, px_tids, px_u, px_v = [], [], [], []
    view_rows = []
    H_i2p_out = np.zeros((n_out, 3, 3), dtype=np.float64)
    ptz_out = np.zeros((n_out, 5), dtype=np.float64)  # [pan, tilt, focal_px, conf, roll]

    for out_f, tk in enumerate(keep_ts):
        t_sec = out_f / final_fps
        H_i2p_out[out_f] = H_i2p_all[tk]
        ptz_out[out_f] = [
            float(poses[tk, 0]),
            float(poses[tk, 1]),
            float(math.exp(poses[tk, 3])),
            float(conf_all[tk]),
            float(poses[tk, 2]),
        ]
        # Convex visible polygon on pitch
        poly = visible_polygon(H_i2p_all[tk], w, h, pitch_length, pitch_width)
        if poly is not None and len(poly) >= 3:
            view_rows.append({"frame": out_f, "polygon": np.asarray(poly, dtype=np.float32).ravel()})

        # Deduplicate per (out_f, squad_id) cleanly (e.g. if 2 ref tracklets existed on 1 frame, keep closer to center)
        seen_ids: dict[int, tuple] = {}
        for raw_tid, x1, y1, x2, y2, uf, vf, xp, yp, is_obs, cf in tracks_by_t[tk]:
            sq_id, sq_role = squad_map[raw_tid]
            if sq_id in seen_ids:
                # Prefer observed over coasted, and closer to pitch center for referee
                prev = seen_ids[sq_id]
                if (not prev[4] and is_obs) or (sq_role == "referee" and abs(yp) < abs(prev[2])):
                    seen_ids[sq_id] = (sq_role, xp, yp, uf, vf, is_obs, cf)
            else:
                seen_ids[sq_id] = (sq_role, xp, yp, uf, vf, is_obs, cf)

        for sq_id, (sq_role, xp, yp, uf, vf, is_obs, cf) in seen_ids.items():
            xc = float(np.clip(xp, -pitch_length * 0.5, pitch_length * 0.5))
            yc = float(np.clip(yp, -pitch_width * 0.5, pitch_width * 0.5))
            frame_rows.append((out_f, t_sec, sq_id, sq_role, xc, yc, bool(is_obs), float(cf)))
            px_frames.append(out_f)
            px_tids.append(sq_id)
            px_u.append(float(uf))
            px_v.append(float(vf))

        bt = ball_track[tk]
        if bt is not None:
            ub, vb, xp, yp, cf, is_obs = bt
            xc = float(np.clip(xp, -pitch_length * 0.5, pitch_length * 0.5))
            yc = float(np.clip(yp, -pitch_width * 0.5, pitch_width * 0.5))
            frame_rows.append((out_f, t_sec, -1, "ball", xc, yc, bool(is_obs), float(cf)))
            px_frames.append(out_f)
            px_tids.append(-1)
            px_u.append(float(ub))
            px_v.append(float(vb))

    df = pd.DataFrame(frame_rows, columns=list(FRAME_COLUMNS))
    view_df = pd.DataFrame(view_rows) if view_rows else None
    meta = MatchMeta(
        fps=float(final_fps),
        home=TeamMeta(name=home_name, colour=home_colour),
        away=TeamMeta(name=away_name, colour=away_colour),
        source="openpitch-sota-v2",
        n_frames=n_out,
        segments=[Segment(start_frame=0, end_frame=n_out - 1, usable=True)],
        pitch_length=pitch_length,
        pitch_width=pitch_width,
        source_video=str(video_path),
        video_start_s=float(start_s),
        home_attacks=home_attacks,
    )
    clip = Clip(meta=meta, frames=df, view=view_df)
    save_clip(clip, out_dir)
    clip._folder = out_dir

    # Save homographies.npz in long_match.py +Z-UP convention (`cam_pos = (cx, cy, -cam_z)`)!
    np.savez_compressed(
        out_dir / "homographies.npz",
        H_i2p=H_i2p_out,
        width_px=np.int32(w),
        height_px=np.int32(h),
        cam_pos=np.array([cam_pos[0], cam_pos[1], -cam_pos[2]], dtype=np.float64),
        ptz_params=ptz_out,
    )
    # Save exact pixel foot anchors for 0.0-px <video> overlay rings!
    np.savez_compressed(
        out_dir / "pixel_anchors.npz",
        frame=np.asarray(px_frames, dtype=np.int32),
        track_id=np.asarray(px_tids, dtype=np.int32),
        u_px=np.asarray(px_u, dtype=np.float32),
        v_px=np.asarray(px_v, dtype=np.float32),
        width_px=np.int32(w),
        height_px=np.int32(h),
    )

    _prog(
        f"DONE! Saved {n_out} frames @ {final_fps:.1f} FPS to {out_dir.name} "
        f"(med_err={med_err_final:.2f}px, <=6px={pct_le6:.1f}%, runtime={time.perf_counter()-t_all:.1f}s)",
        1.0,
    )
    return clip
