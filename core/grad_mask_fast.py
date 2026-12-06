"""Fast Gradient-Region Mask Extractor (`infer_gradient_mask_only`).

Runs ONLY the 3 gradient/surface ONNX models from `D:\\Lumina-Vec-Lumina\\weights`:
  - `feature_part.onnx`
  - `surface_style.onnx`
  - `element_grad.onnx`

Skips the 5 redundant ONNX models (`realesr_anime`, `defect_repair_net`, `anime_part_seg`,
`line_vector_net`, `line_net`) that `infer_feature_maps` runs, achieving zero capability loss
for gradient isolation at ~5-10x higher speed.
"""
from __future__ import annotations

import os
from pathlib import Path
import cv2
import numpy as np

from .cavity_color import srgb_to_oklab
from .line_net import _get_ort_session

_LOCAL_REPO_WEIGHTS = Path(__file__).resolve().parents[1] / "weights"
_DEFAULT_LUMINA_WEIGHTS = Path(r"D:\Lumina-Vec-Lumina\weights")


def _resolve_grad_weights_dir(weights_dir: Path | str | None) -> Path:
    if weights_dir:
        return Path(weights_dir)
    env_w = os.environ.get("LUMINA_WEIGHTS_DIR", "").strip()
    if env_w and Path(env_w).is_dir():
        return Path(env_w)
    if (_LOCAL_REPO_WEIGHTS / "feature_part.onnx").is_file():
        return _LOCAL_REPO_WEIGHTS
    return _DEFAULT_LUMINA_WEIGHTS


def _run_dense_unet_512(sess, rgb: np.ndarray, out_ch: int, hi_weight: float) -> np.ndarray:
    h, w = rgb.shape[:2]
    tile = 512
    inp_name = sess.get_inputs()[0].name

    g_img = cv2.resize(rgb, (tile, tile), interpolation=cv2.INTER_AREA if max(h, w) > tile else cv2.INTER_CUBIC)
    gx = (g_img.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
    g_out = sess.run(None, {inp_name: gx})[0][0]
    g_maps = np.stack([cv2.resize(g_out[c], (w, h), interpolation=cv2.INTER_LINEAR) for c in range(out_ch)], axis=0)
    if max(h, w) <= 720:
        return np.clip(g_maps, 0.0, 1.0)

    stride = 432
    acc = np.zeros((out_ch, h, w), np.float32)
    w_acc = np.zeros((h, w), np.float32)
    wy = np.hanning(tile)[:, None].astype(np.float32) * 0.96 + 0.04
    wx = np.hanning(tile)[None, :].astype(np.float32) * 0.96 + 0.04
    win = wy * wx

    ys = list(range(0, max(1, h - tile + 1), stride))
    if not ys or (ys[-1] + tile < h and h > tile):
        ys.append(max(0, h - tile))
    xs = list(range(0, max(1, w - tile + 1), stride))
    if not xs or (xs[-1] + tile < w and w > tile):
        xs.append(max(0, w - tile))

    for y0 in ys:
        for x0 in xs:
            y1, x1 = min(h, y0 + tile), min(w, x0 + tile)
            th, tw = y1 - y0, x1 - x0
            sub = rgb[y0:y1, x0:x1]
            if sub.shape[0] < tile or sub.shape[1] < tile:
                sub = cv2.copyMakeBorder(sub, 0, tile - sub.shape[0], 0, tile - sub.shape[1], cv2.BORDER_REFLECT_101)
            tx = (sub.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
            o = sess.run(None, {inp_name: tx})[0][0]
            acc[:, y0:y1, x0:x1] += o[:, :th, :tw] * win[:th, :tw]
            w_acc[y0:y1, x0:x1] += win[:th, :tw]

    t_maps = acc / np.maximum(w_acc[None], 1e-4)
    return np.clip(hi_weight * t_maps + (1.0 - hi_weight) * g_maps, 0.0, 1.0)


def _run_surface_cnn(sess, rgb: np.ndarray, grid: int = 10, batch_size: int = 32) -> np.ndarray:
    h, w = rgb.shape[:2]
    ps = 96
    if h < ps or w < ps:
        pad = np.full((max(h, ps), max(w, ps), 3), 255, np.uint8)
        pad[:h, :w] = rgb
        rgb_w = pad
    else:
        rgb_w = rgb
    H, W = rgb_w.shape[:2]
    gh = min(grid, max(2, H // ps + 1))
    gw = min(grid, max(2, W // ps + 1))
    ys = np.linspace(0, H - ps, gh, dtype=int)
    xs = np.linspace(0, W - ps, gw, dtype=int)

    patches = [rgb_w[y0 : y0 + ps, x0 : x0 + ps].astype(np.float32).transpose(2, 0, 1) / 255.0 for y0 in ys for x0 in xs]
    inp_name = sess.get_inputs()[0].name
    chunks = [sess.run(None, {inp_name: np.stack(patches[i : i + batch_size], axis=0)})[0] for i in range(0, len(patches), batch_size)]
    logits = np.concatenate(chunks, axis=0)
    logits = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)
    probs_grid = probs.reshape(gh, gw, 4).transpose(2, 0, 1)
    return np.stack([cv2.resize(probs_grid[c], (w, h), interpolation=cv2.INTER_LINEAR) for c in range(4)], axis=0)


def _compute_grad_core_95(elem_maps: np.ndarray, parts: np.ndarray) -> np.ndarray:
    h, w = elem_maps.shape[1:]
    grad_cand = (
        (elem_maps[1] >= 0.64)
        & (elem_maps[0] < 0.30)
        & ((parts[3] >= 0.32) | (elem_maps[1] >= 0.78))
        & (parts[2] < 0.38)
    )
    k3 = np.ones((3, 3), np.uint8)
    grad_clean = cv2.morphologyEx(grad_cand.astype(np.uint8), cv2.MORPH_CLOSE, k3) > 0
    if not grad_clean.any():
        return np.zeros((h, w), bool)

    pad_u8 = cv2.copyMakeBorder(grad_clean.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_REPLICATE)
    dist = cv2.distanceTransform(pad_u8, cv2.DIST_L2, 5)[1:-1, 1:-1]
    n_cc, cc_map, stats, _ = cv2.connectedComponentsWithStats(grad_clean.astype(np.uint8), connectivity=4)
    grad_core_95 = np.zeros((h, w), bool)
    min_open_area = max(1400, int(0.0010 * h * w))

    for cid in range(1, n_cc):
        if int(stats[cid, cv2.CC_STAT_AREA]) < min_open_area:
            continue
        x0, y0, bw, bh = (
            int(stats[cid, cv2.CC_STAT_LEFT]),
            int(stats[cid, cv2.CC_STAT_TOP]),
            int(stats[cid, cv2.CC_STAT_WIDTH]),
            int(stats[cid, cv2.CC_STAT_HEIGHT]),
        )
        sub = cc_map[y0 : y0 + bh, x0 : x0 + bw] == cid
        d_vals = dist[y0 : y0 + bh, x0 : x0 + bw][sub]
        if float(d_vals.max()) < 7.0:
            continue
        r_5 = float(np.clip(np.quantile(d_vals, 0.05), 1.5, 6.0))
        core_sub = sub & (dist[y0 : y0 + bh, x0 : x0 + bw] > r_5)
        if core_sub.any():
            grad_core_95[y0 : y0 + bh, x0 : x0 + bw] |= core_sub
    return grad_core_95


def infer_gradient_mask_only(
    rgb: np.ndarray,
    weights_dir: Path | str | None = None,
    *,
    aggressive: bool = True,
    scope: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast gradient-mask extractor running only `feature_part`, `surface_style`, and `element_grad`.

    `scope` controls envelope area: `"medium"` (core), `"large"` (dilated core + surface), `"aggressive"` (wider + hole-filled).
    Returns `(grad_mask, surface_probs)` at `(H, W)` / `(4, H, W)`.
    """
    eff_scope = scope if scope in ("medium", "large", "aggressive") else ("aggressive" if aggressive else "medium")
    wdir = _resolve_grad_weights_dir(weights_dir)
    p_part = wdir / "feature_part.onnx"
    p_surf = wdir / "surface_style.onnx"
    p_elem = wdir / "element_grad.onnx"
    h, w = rgb.shape[:2]

    if not (p_part.is_file() and p_surf.is_file() and p_elem.is_file()):
        empty = np.zeros((h, w), dtype=bool)
        return empty, np.full((4, h, w), 0.25, dtype=np.float32)

    parts = _run_dense_unet_512(_get_ort_session(p_part), rgb, out_ch=4, hi_weight=0.70)
    surf = _run_surface_cnn(_get_ort_session(p_surf), rgb)
    elem = _run_dense_unet_512(_get_ort_session(p_elem), rgb, out_ch=8, hi_weight=0.55)
    grad_core_95 = _compute_grad_core_95(elem, parts)

    # Oklab real-color-edge guard
    ok1 = srgb_to_oklab(rgb).astype(np.float32)
    g1h = np.zeros((h, w), np.float32)
    g1v = np.zeros((h, w), np.float32)
    dh = np.sqrt(((ok1[:, 1:, :] - ok1[:, :-1, :]) ** 2).sum(axis=2))
    dv = np.sqrt(((ok1[1:, :, :] - ok1[:-1, :, :]) ** 2).sum(axis=2))
    g1h[:, :-1] = np.maximum(g1h[:, :-1], dh)
    g1h[:, 1:] = np.maximum(g1h[:, 1:], dh)
    g1v[:-1, :] = np.maximum(g1v[:-1, :], dv)
    g1v[1:, :] = np.maximum(g1v[1:, :], dv)
    g1_edge = np.hypot(g1h, g1v)
    real_color_edge = g1_edge >= 0.028
    if real_color_edge.any():
        edge_guard = cv2.dilate(real_color_edge.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        grad_core_95 &= ~edge_guard

    if eff_scope == "medium":
        return grad_core_95, surf

    if eff_scope == "large":
        grad_large = cv2.dilate((grad_core_95 | (surf[1] >= 0.34)).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        return grad_large, surf

    grad_aggr = cv2.dilate((grad_core_95 | (surf[1] >= 0.28)).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    inv = (~grad_aggr).astype(np.uint8)
    n_cc, cc_l, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    for cid in range(1, n_cc):
        if int(stats[cid, cv2.CC_STAT_AREA]) < 600:
            grad_aggr[cc_l == cid] = True
    return grad_aggr, surf
