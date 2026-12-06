"""BoundaryContourNet 9-channel neural field definition & overlap-tiled multi-scale ONNX inference.

Repurposes the fast `LineVectorNet(base=48, out_ch=9)` backbone for exact geometric boundary restoration:
  - ch0 `boundary`: sub-pixel outer/inner/inter-color contour probability `[0, 1]`
  - ch1 `fg_cov`: denoised foreground coverage `[0, 1]`
  - ch2 `corner`: convex & concave `C0` sharp corner vertex probability `[0, 1]` (incl. star-circle inner corners!)
  - ch3 `slit`: narrow `<6.5px` inter-shape gap & color-seam separator `[0, 1]`
  - ch4, ch5 `dx, dy`: sub-pixel vector `[-6, +6] px` pointing to nearest exact `0.50` geometric boundary
  - ch6, ch7 `cos2t, sin2t`: boundary tangent orientation `(cos 2θ, sin 2θ)`
  - ch8 `thickness`: local shape thickness `[0, 32] px`
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .line_net import LineVectorNet, _blend_window, _get_ort_session

BOUNDARY_OFFSET_SPAN_PX = 6.0
THICKNESS_MAX_PX = 32.0


@dataclass
class DecodedBoundaryField:
    boundary: np.ndarray     # (H, W) [0, 1]
    fg_cov: np.ndarray       # (H, W) [0, 1]
    corner: np.ndarray       # (H, W) [0, 1]
    slit: np.ndarray         # (H, W) [0, 1]
    dx: np.ndarray           # (H, W) [-6, +6] px toward exact boundary
    dy: np.ndarray           # (H, W) [-6, +6] px toward exact boundary
    tx: np.ndarray           # (H, W) unit boundary tangent x
    ty: np.ndarray           # (H, W) unit boundary tangent y
    thickness: np.ndarray    # (H, W) [0, 32] px


def decode_boundary_tensor(pred: np.ndarray) -> DecodedBoundaryField:
    """Decode `(9, H, W)` network sigmoid output in `[0, 1]` into physical geometric quantities."""
    boundary = np.clip(pred[0], 0.0, 1.0).astype(np.float32)
    fg_cov = np.clip(pred[1], 0.0, 1.0).astype(np.float32)
    corner = np.clip(pred[2], 0.0, 1.0).astype(np.float32)
    slit = np.clip(pred[3], 0.0, 1.0).astype(np.float32)
    dx = ((pred[4] * 2.0 - 1.0) * BOUNDARY_OFFSET_SPAN_PX).astype(np.float32)
    dy = ((pred[5] * 2.0 - 1.0) * BOUNDARY_OFFSET_SPAN_PX).astype(np.float32)

    c2 = pred[6] * 2.0 - 1.0
    s2 = pred[7] * 2.0 - 1.0
    nrm = np.maximum(np.hypot(c2, s2), 1e-6)
    theta = (0.5 * np.arctan2(s2 / nrm, c2 / nrm)).astype(np.float32)
    tx = np.cos(theta).astype(np.float32)
    ty = np.sin(theta).astype(np.float32)
    thickness = (np.clip(pred[8], 0.0, 1.0) * THICKNESS_MAX_PX).astype(np.float32)
    return DecodedBoundaryField(
        boundary=boundary,
        fg_cov=fg_cov,
        corner=corner,
        slit=slit,
        dx=dx,
        dy=dy,
        tx=tx,
        ty=ty,
        thickness=thickness,
    )


def _infer_single_scale_raw(rgb_f: np.ndarray, sess, tile: int = 512, overlap: int = 64) -> np.ndarray:
    h, w = rgb_f.shape[:2]
    pad_h = (32 - h % 32) % 32
    pad_w = (32 - w % 32) % 32
    inp_name = sess.get_inputs()[0].name
    if h <= tile and w <= tile:
        padded = np.pad(rgb_f, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
        x = np.transpose(padded, (2, 0, 1))[None].astype(np.float32)
        out = sess.run(None, {inp_name: x})[0][0]
        return out[:, :h, :w]

    stride = tile - overlap
    ys = list(range(0, max(1, h - tile + 1), stride))
    if not ys or ys[-1] + tile < h:
        ys.append(max(0, h - tile))
    xs = list(range(0, max(1, w - tile + 1), stride))
    if not xs or xs[-1] + tile < w:
        xs.append(max(0, w - tile))

    acc = np.zeros((9, h, w), dtype=np.float32)
    w_acc = np.zeros((1, h, w), dtype=np.float32)
    for y0 in ys:
        for x0 in xs:
            y1, x1 = min(h, y0 + tile), min(w, x0 + tile)
            patch = rgb_f[y0:y1, x0:x1]
            ph, pw = patch.shape[:2]
            p_pad_h = (32 - ph % 32) % 32
            p_pad_w = (32 - pw % 32) % 32
            padded = np.pad(patch, ((0, p_pad_h), (0, p_pad_w), (0, 0)), mode="edge")
            x = np.transpose(padded, (2, 0, 1))[None].astype(np.float32)
            out = sess.run(None, {inp_name: x})[0][0][:, :ph, :pw]
            win = _blend_window(ph, pw)[None]
            acc[:, y0:y1, x0:x1] += out * win
            w_acc[:, y0:y1, x0:x1] += win
    return acc / np.maximum(w_acc, 1e-6)


def infer_boundary_field_onnx(
    rgb: np.ndarray,
    onnx_path: Path,
    tile: int = 512,
    overlap: int = 64,
) -> DecodedBoundaryField:
    """Multi-scale (`1.0x + 0.5x`) overlap-tiled ONNX inference for `BoundaryContourNet`."""
    sess = _get_ort_session(onnx_path)
    h, w = rgb.shape[:2]
    rgb_f = rgb.astype(np.float32) / 255.0
    p1 = _infer_single_scale_raw(rgb_f, sess, tile=tile, overlap=overlap)

    if min(h, w) >= 256:
        h2, w2 = max(32, h // 2), max(32, w // 2)
        rgb_half = cv2.resize(rgb_f, (w2, h2), interpolation=cv2.INTER_AREA)
        p_half = _infer_single_scale_raw(rgb_half, sess, tile=tile, overlap=overlap)
        p_up = np.stack(
            [cv2.resize(p_half[c], (w, h), interpolation=cv2.INTER_LINEAR) for c in range(9)],
            axis=0,
        )
        # Keep razor-sharp 1x boundary/corner/slit/offset & near-edge fg_cov; only use 0.5x to fill deep solid interiors!
        deep_int = (p1[0] < 0.06) & (p_up[0] < 0.08)
        p1[1] = np.where(deep_int, np.maximum(p1[1], 0.85 * p_up[1]), p1[1])
        p1[8] = np.maximum(p1[8], np.clip(p_up[8] * 2.0, 0.0, 1.0) * 0.85)

    return decode_boundary_tensor(p1)


__all__ = [
    "BOUNDARY_OFFSET_SPAN_PX",
    "THICKNESS_MAX_PX",
    "DecodedBoundaryField",
    "LineVectorNet",
    "decode_boundary_tensor",
    "infer_boundary_field_onnx",
]
