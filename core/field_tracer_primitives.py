"""Shared Sub-Pixel Neural Vector-Field Sampling Primitives (`core/field_tracer_primitives.py`).

Single source of truth shared between Pipeline A (`core/field_tracer.py`) and Pipeline B
(`core/layered/`):
  - Bilinear scalar & orientation-bin ridge sampling (`b ± 1`);
  - Branch-cut-free 180-deg nematic director interpolation (`sample_director_aligned`);
  - C1 Tukey-biweight 3×3 sub-pixel crest normal projection (`subpixel_crest_normal_offset`);
  - Sub-pixel typed structural node extraction (`extract_typed_nodes`: `junction`, `corner`, `g1`).
"""
from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import maximum_filter

from .bezier import unit
from .translation_canvas import CanvasPin
from .v4_schema import DecodedV4Field, V4_NUM_ORIENT_BINS


def sample_bilinear(arr: np.ndarray, x: float, y: float) -> float:
    h, w = arr.shape[:2]
    xf = float(np.clip(x - 0.5, 0.0, w - 1.001))
    yf = float(np.clip(y - 0.5, 0.0, h - 1.001))
    x0, y0 = int(xf), int(yf)
    x1, y1 = min(x0 + 1, w - 1), min(y0 + 1, h - 1)
    fx, fy = xf - x0, yf - y0
    return float(
        (1.0 - fy) * ((1.0 - fx) * arr[y0, x0] + fx * arr[y0, x1])
        + fy * ((1.0 - fx) * arr[y1, x0] + fx * arr[y1, x1])
    )


def bin_from_vec(vx: float, vy: float) -> int:
    theta = math.atan2(vy, vx) % math.pi
    return int(round(theta / (math.pi / V4_NUM_ORIENT_BINS))) % V4_NUM_ORIENT_BINS


def sample_bin_ridge(ridge_bins: np.ndarray, b: int, x: float, y: float) -> float:
    """Max response across active orientation bin `b` and its two immediate neighbors `{b-1, b, b+1}`."""
    b_m = (b - 1) % V4_NUM_ORIENT_BINS
    b_p = (b + 1) % V4_NUM_ORIENT_BINS
    return max(
        sample_bilinear(ridge_bins[b], x, y),
        sample_bilinear(ridge_bins[b_m], x, y),
        sample_bilinear(ridge_bins[b_p], x, y),
    )


def sample_director_aligned(tx_map: np.ndarray, ty_map: np.ndarray, x: float, y: float, ref_v: np.ndarray) -> np.ndarray:
    """Branch-cut-free bilinear interpolation of 180-deg nematic director `(tx, ty)` aligned to `ref_v`."""
    h, w = tx_map.shape[:2]
    xf = float(np.clip(x - 0.5, 0.0, w - 1.001))
    yf = float(np.clip(y - 0.5, 0.0, h - 1.001))
    x0, y0 = int(xf), int(yf)
    x1, y1 = min(x0 + 1, w - 1), min(y0 + 1, h - 1)
    fx, fy = xf - x0, yf - y0
    acc = np.zeros(2, dtype=np.float64)
    for iy, wy in ((y0, 1.0 - fy), (y1, fy)):
        for ix, wx in ((x0, 1.0 - fx), (x1, fx)):
            tv = np.array([float(tx_map[iy, ix]), float(ty_map[iy, ix])], dtype=np.float64)
            if float(tv @ ref_v) < 0.0:
                tv = -tv
            acc += (wx * wy) * tv
    return unit(acc)


def subpixel_crest_normal_offset(v4: DecodedV4Field, b_cur: int, cur: np.ndarray, n_cur: np.ndarray) -> float:
    """Tukey-gated 3x3 sub-pixel crest normal offset (immune to bilinear tent-snapping & Voronoi jumps)."""
    h, w = v4.boundary.shape[:2]
    cx = int(np.clip(math.floor(float(cur[0])), 0, w - 1))
    cy = int(np.clip(math.floor(float(cur[1])), 0, h - 1))
    b0 = b_cur % V4_NUM_ORIENT_BINS
    bm = (b0 - 1) % V4_NUM_ORIENT_BINS
    bp = (b0 + 1) % V4_NUM_ORIENT_BINS

    def _eval(gate: float) -> tuple[float, float]:
        w_sum, sn_sum = 0.0, 0.0
        for oy in (-1, 0, 1):
            iy = cy + oy
            if iy < 0 or iy >= h:
                continue
            py = iy + 0.5
            for ox in (-1, 0, 1):
                ix = cx + ox
                if ix < 0 or ix >= w:
                    continue
                rb = max(float(v4.ridge_bins[b0, iy, ix]), float(v4.ridge_bins[bm, iy, ix]), float(v4.ridge_bins[bp, iy, ix]))
                if rb < 0.20:
                    continue
                px = ix + 0.5
                p_c = np.array([px + float(v4.dx[iy, ix]), py + float(v4.dy[iy, ix])], dtype=np.float64)
                sn = float((p_c - cur) @ n_cur)
                if abs(sn) >= gate:
                    continue
                d2_pix = (px - float(cur[0])) ** 2 + (py - float(cur[1])) ** 2
                tukey = (1.0 - (sn / gate) ** 2) ** 2
                wt = rb * math.exp(-0.80 * d2_pix) * tukey
                w_sum += wt
                sn_sum += wt * sn
        return w_sum, sn_sum

    ws, sns = _eval(0.92)
    if ws > 1e-6:
        return float(np.clip(sns / ws, -0.55, 0.55))
    ws_fb, sns_fb = _eval(1.30)
    if ws_fb > 1e-6:
        return float(np.clip(sns_fb / ws_fb, -0.35, 0.35))
    return 0.0


def subpixel_boundary_dxdy_offset(v4: DecodedV4Field, cur: np.ndarray, n_cur: np.ndarray) -> float:
    """Fallback-safe 3x3 normal offset using ONLY `boundary` (`ch 0`) + `(dx, dy)` (`ch 4..5`),
    disabling `ridge_bins` orientation voting when `head_ink_valid == False`."""
    h, w = v4.boundary.shape[:2]
    cx = int(np.clip(math.floor(float(cur[0])), 0, w - 1))
    cy = int(np.clip(math.floor(float(cur[1])), 0, h - 1))
    gate = 0.85
    w_sum, sn_sum = 0.0, 0.0
    for oy in (-1, 0, 1):
        iy = cy + oy
        if iy < 0 or iy >= h:
            continue
        py = iy + 0.5
        for ox in (-1, 0, 1):
            ix = cx + ox
            if ix < 0 or ix >= w:
                continue
            bw = float(v4.boundary[iy, ix])
            if bw < 0.25:
                continue
            px = ix + 0.5
            p_c = np.array([px + float(v4.dx[iy, ix]), py + float(v4.dy[iy, ix])], dtype=np.float64)
            sn = float((p_c - cur) @ n_cur)
            if abs(sn) >= gate:
                continue
            d2_pix = (px - float(cur[0])) ** 2 + (py - float(cur[1])) ** 2
            tukey = (1.0 - (sn / gate) ** 2) ** 2
            wt = bw * math.exp(-0.85 * d2_pix) * tukey
            w_sum += wt
            sn_sum += wt * sn
    if w_sum > 1e-6:
        return float(np.clip(sn_sum / w_sum, -0.35, 0.35))
    return 0.0


def extract_typed_nodes(v4: DecodedV4Field) -> tuple[list[CanvasPin], int]:
    """Extract sub-pixel typed nodes (`junction`, `corner`, `g1`) from v4 heatmaps."""
    h, w = v4.boundary.shape[:2]
    w_f, h_f = float(w), float(h)
    pins: list[CanvasPin] = []

    def _add_peaks(hmap: np.ndarray, thresh: float, kind: str, is_c0: bool, min_sep: float) -> None:
        mx = maximum_filter(hmap, size=5)
        ys, xs = np.nonzero((hmap == mx) & (hmap >= thresh) & (v4.boundary >= 0.14))
        cands = []
        for y0, x0 in zip(ys.tolist(), xs.tolist()):
            px = float(np.clip(x0 + 0.5 + v4.dx[y0, x0], 0.0, w_f))
            py = float(np.clip(y0 + 0.5 + v4.dy[y0, x0], 0.0, h_f))
            cands.append((px, py, float(hmap[y0, x0])))
        cands.sort(key=lambda t: -t[2])
        for px, py, sc in cands:
            if all(math.hypot(px - p.x, py - p.y) >= min_sep for p in pins):
                k_use, c0_use = kind, is_c0
                if px <= 1.2:
                    px, k_use, c0_use = 0.0, "border", False
                elif px >= w_f - 1.2:
                    px, k_use, c0_use = w_f, "border", False
                if py <= 1.2:
                    py, k_use, c0_use = 0.0, "border", False
                elif py >= h_f - 1.2:
                    py, k_use, c0_use = h_f, "border", False
                pins.append(CanvasPin(len(pins), px, py, k_use, is_c0_sharp=c0_use, corner_score=sc))

    # Priority order: junctions first (exact multi-line hubs), then C0 corners, then G1 tangent transitions!
    _add_peaks(v4.junction, thresh=0.32, kind="junction", is_c0=True, min_sep=1.9)
    _add_peaks(v4.corner, thresh=0.36, kind="cnn_corner", is_c0=True, min_sep=1.9)
    _add_peaks(v4.g1, thresh=0.32, kind="g1_transition", is_c0=False, min_sep=2.2)

    c0_cnt = sum(1 for p in pins if p.is_c0_sharp)
    return pins, c0_cnt


__all__ = [
    "bin_from_vec",
    "extract_typed_nodes",
    "sample_bilinear",
    "sample_bin_ridge",
    "sample_director_aligned",
    "subpixel_boundary_dxdy_offset",
    "subpixel_crest_normal_offset",
]
