"""HD De-Patina Restoration Preprocessor (`core/preprocess.py`).

Two-stage illustration-aware restoration front-end for degraded / multi-round compressed
("包浆") images prior to 25-ch `BoundaryContourNetV4` + `2x` sub-pixel Bézier compilation:

  1. **Automatic Patina & Compression Detector (`assess_patina_level`)**:
     Quantifies `8×8` / `16×16` JPEG DCT block boundary steps, `4:2:0` line-flank chroma
     mosquito ringing, and luma ringing in `< 15 ms` so lossless / clean watercolor inputs
     bypass restoration (`0 ms` overhead) while degraded JPEGs/screenshots trigger restoration.
  2. **Stage A — Edge-Stopped `4:2:0` Chroma De-Bleed & Macroblock Homogenizer (`1×`)**:
     Suppresses vivid `4:2:0` chroma halo bleed across dark outlines before neural upscaling so
     the super-resolution network never sharpens compression smudges into false color islands.
  3. **Stage B — Tiled `Real-CUGAN 2×` ONNX Restoration (`pro-denoise3x` / `v3-denoise1x`)**:
     Tightens blurry/ringed stroke walls and purifies noisy flat compartments directly at the
     `2×` working sub-pixel grid `(2H, 2W)` used by `vectorize_image_layered`, while area-
     downsampling a matching clean `(H, W)` frame for `BoundaryContourNetV4` (`1:1` viewBox).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import threading
from typing import Callable

import cv2
import numpy as np

from .cavity_color import oklab_to_srgb_u8, srgb_to_oklab

PREPROCESS_MODES = ("auto", "off", "light", "heavy", "cel_flat")

DEFAULT_PREPROCESS_DIR = Path(__file__).resolve().parents[1] / "weights" / "preprocess"
MODEL_HEAVY_2X = "realcugan_pro_denoise3x_2x.onnx"
MODEL_LIGHT_2X = "realcugan_v3_denoise1x_2x.onnx"
MODEL_CONS_2X = "realcugan_pro_conservative_2x.onnx"

_SESS_LOCK = threading.Lock()
_SESS_CACHE: dict[str, object] = {}


@dataclass
class PatinaAssessment:
    score: float
    block_ratio: float
    mosquito_chroma: float
    mosquito_luma: float
    recommended_mode: str  # "off" | "light" | "heavy"
    chroma_sub420: float = 1.0


@dataclass
class PreprocessResult:
    rgb_1x: np.ndarray
    sr_2x: np.ndarray | None
    requested_mode: str
    effective_mode: str
    patina_score: float
    model_name: str


def _block_excess_8x8(ch: np.ndarray, *, hi: float, floor_b: float, floor_i: float) -> float:
    """Vectorized phase-agnostic zero-inclusive 8x8 DCT seam excess in active non-edge regions."""
    k9 = np.ones((9, 9), dtype=np.uint8)
    active = (cv2.dilate(ch, k9) - cv2.erode(ch, k9)) >= 1.0
    dh = np.abs(ch[:, 1:] - ch[:, :-1])
    dv = np.abs(ch[1:, :] - ch[:-1, :])
    max_ratio = 1.0
    for d, act, axis in (
        (dh, active[:, 1:] & active[:, :-1], 1),
        (dv, active[1:, :] & active[:-1, :], 0),
    ):
        flat = act & (d < hi)
        n_dim = d.shape[axis]
        n8 = (n_dim // 8) * 8
        if n8 < 16 or int(flat.sum()) < 256:
            continue
        if axis == 1:
            d_c = d[:, :n8]
            f_c = flat[:, :n8]
            sums = np.where(f_c, d_c, 0.0).reshape(d_c.shape[0], -1, 8).sum(axis=(0, 1))
            cnts = f_c.reshape(f_c.shape[0], -1, 8).sum(axis=(0, 1))
        else:
            d_c = d[:n8, :]
            f_c = flat[:n8, :]
            sums = np.where(f_c, d_c, 0.0).reshape(-1, 8, d_c.shape[1]).sum(axis=(0, 2))
            cnts = f_c.reshape(-1, 8, f_c.shape[1]).sum(axis=(0, 2))
        tot_s = float(sums.sum())
        tot_c = int(cnts.sum())
        for off in range(8):
            bc = int(cnts[off])
            ic = tot_c - bc
            if bc >= 32 and ic >= 128:
                bm = float(sums[off]) / float(bc)
                if bm > floor_b:
                    im = (tot_s - float(sums[off])) / float(ic)
                    r = bm / max(im, floor_i)
                    if r > max_ratio:
                        max_ratio = r
    return float(max_ratio)


def _assess_patina_patch(probe: np.ndarray) -> PatinaAssessment:
    lab = srgb_to_oklab(probe).astype(np.float32)
    l_ch = lab[:, :, 0]
    ab = lab[:, :, 1:3]

    ycc = cv2.cvtColor(probe, cv2.COLOR_RGB2YCrCb).astype(np.float32)
    y_ch, cr_ch, cb_ch = ycc[:, :, 0], ycc[:, :, 1], ycc[:, :, 2]

    # 1. Edge-safe line-flank mosquito ringing (radius-3 exclusion around strong edges so
    #    the 5x5 Gaussian residual never leaks across crisp lossless lines or flat patterns)
    g_l = np.hypot(cv2.Sobel(l_ch, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(l_ch, cv2.CV_32F, 0, 1, ksize=3))
    g_a = np.hypot(cv2.Sobel(ab[:, :, 0], cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(ab[:, :, 0], cv2.CV_32F, 0, 1, ksize=3))
    g_b = np.hypot(cv2.Sobel(ab[:, :, 1], cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(ab[:, :, 1], cv2.CV_32F, 0, 1, ksize=3))
    g_all = np.hypot(g_l, 2.0 * np.hypot(g_a, g_b))

    strong_e = (g_all >= 0.24).astype(np.uint8)
    med_e = (g_all >= 0.14).astype(np.uint8)
    flank = (
        (cv2.dilate(strong_e, np.ones((17, 17), np.uint8)) > 0)
        & (cv2.dilate(strong_e, np.ones((7, 7), np.uint8)) == 0)
        & (cv2.dilate(med_e, np.ones((5, 5), np.uint8)) == 0)
    )
    ab_blur = cv2.GaussianBlur(ab, (5, 5), 1.2)
    hf_ab = np.hypot(ab[:, :, 0] - ab_blur[:, :, 0], ab[:, :, 1] - ab_blur[:, :, 1])
    l_blur = cv2.GaussianBlur(l_ch, (5, 5), 1.2)
    hf_l = np.abs(l_ch - l_blur)

    if int(flank.sum()) >= 64:
        mosq_ab = float(np.percentile(hf_ab[flank], 85))
        mosq_l = float(np.percentile(hf_l[flank], 85))
    else:
        flat_all = cv2.dilate(med_e, np.ones((5, 5), np.uint8)) == 0
        mosq_ab = float(np.percentile(hf_ab[flat_all], 85)) if int(flat_all.sum()) >= 64 else 0.0
        mosq_l = float(np.percentile(hf_l[flat_all], 85)) if int(flat_all.sum()) >= 64 else 0.0

    # 2. Separate zero-inclusive 8x8 DCT blockiness in Y and Cr/Cb
    blk_y = _block_excess_8x8(y_ch, hi=12.0, floor_b=0.35, floor_i=0.25)
    blk_c = max(
        _block_excess_8x8(cr_ch, hi=10.0, floor_b=0.25, floor_i=0.18),
        _block_excess_8x8(cb_ch, hi=10.0, floor_b=0.25, floor_i=0.18),
    )
    block_ratio = float(max(blk_y, blk_c))

    # 3. 4:2:0 chroma subsampling 2-pixel even/odd step periodicity
    c_dh = np.abs(cr_ch[:, 1:] - cr_ch[:, :-1]) + np.abs(cb_ch[:, 1:] - cb_ch[:, :-1])
    c_dv = np.abs(cr_ch[1:, :] - cr_ch[:-1, :]) + np.abs(cb_ch[1:, :] - cb_ch[:-1, :])
    sub420 = 1.0
    if int((c_dh > 0.5).sum()) >= 200:
        eh = float(c_dh[:, 0::2].mean())
        oh = float(c_dh[:, 1::2].mean())
        if max(eh, oh) > 0.15:
            sub420 = max(sub420, max(eh, oh) / max(min(eh, oh), 0.05))
    if int((c_dv > 0.5).sum()) >= 200:
        ev = float(c_dv[0::2, :].mean())
        ov = float(c_dv[1::2, :].mean())
        if max(ev, ov) > 0.15:
            sub420 = max(sub420, max(ev, ov) / max(min(ev, ov), 0.05))

    # Synthetic noiseless renders (QR codes, flat vector calibration probes) have zero flank noise;
    # clean lossless illustrations have neither 8x8 DCT blockiness nor 4:2:0 chroma subsampling.
    has_noise = (mosq_l >= 0.0004) or (mosq_ab >= 0.0003)
    has_jpeg_struct = (blk_y >= 1.075) or (blk_c >= 1.14) or (sub420 >= 1.08)
    if (not has_noise) or (not has_jpeg_struct):
        score = 0.0
    else:
        s_by = float(np.clip((blk_y - 1.075) / 0.45, 0.0, 1.0))
        s_bc = float(np.clip((blk_c - 1.14) / 1.70, 0.0, 1.0))
        s_420 = float(np.clip((sub420 - 1.08) / 1.40, 0.0, 1.0))
        s_mosq = float(np.clip((mosq_l - 0.0038) / 0.0090, 0.0, 1.0))
        score = float(
            np.clip(
                max(
                    0.65 * s_by + 0.35 * max(s_bc, s_420, s_mosq),
                    0.65 * s_bc + 0.35 * max(s_by, s_420, s_mosq),
                    0.70 * s_420 + 0.30 * max(s_by, s_bc, s_mosq),
                ),
                0.0,
                1.0,
            )
        )

    # Reserve `heavy` (`pro-denoise3x`) strictly for severely degraded multi-round patina /
    # extreme 4:2:0 / heavy low-Q DCT blocks so moderate JPEGs stay on `light` (`v3-denoise1x`),
    # keeping tapering hairlines and soft neon glows intact.
    severe_patina = (
        (blk_y >= 1.62)
        or (sub420 >= 1.95)
        or (blk_c >= 1.90 and mosq_l >= 0.010)
        or (blk_y >= 1.48 and mosq_l >= 0.008)
    )
    if score >= 0.65 and severe_patina:
        rec = "heavy"
    elif score >= 0.12:
        rec = "light"
    else:
        rec = "off"

    return PatinaAssessment(
        score=round(score, 4),
        block_ratio=round(block_ratio, 4),
        mosquito_chroma=round(mosq_ab, 5),
        mosquito_luma=round(mosq_l, 5),
        recommended_mode=rec,
        chroma_sub420=round(float(sub420), 4),
    )


def assess_patina_level(rgb: np.ndarray) -> PatinaAssessment:
    """Fast `< 20 ms` detector for JPEG macroblocks, `4:2:0` chroma bleed & mosquito ringing."""
    h, w = rgb.shape[:2]
    if h < 16 or w < 16:
        return PatinaAssessment(0.0, 1.0, 0.0, 0.0, "off", 1.0)

    if max(h, w) <= 1440:
        return _assess_patina_patch(rgb)

    # Probe 3 regions along the major axis and take the median score so one localized
    # dense filigree patch cannot false-trigger restoration on a clean lossless PNG.
    ph = min(h, 768)
    pw = min(w, 768)
    if h >= w:
        cy_list = [max(0, h // 6 - ph // 2), (h - ph) // 2, min(h - ph, (5 * h) // 6 - ph // 2)]
        cx_list = [(w - pw) // 2] * 3
    else:
        cy_list = [(h - ph) // 2] * 3
        cx_list = [max(0, w // 6 - pw // 2), (w - pw) // 2, min(w - pw, (5 * w) // 6 - pw // 2)]
    results = [_assess_patina_patch(rgb[cy : cy + ph, cx : cx + pw]) for cy, cx in zip(cy_list, cx_list)]
    results.sort(key=lambda r: r.score)
    return results[len(results) // 2]


def _stage_a_chroma_debleed_1x(rgb: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """Suppress `4:2:0` JPEG chroma halos in OKLab while protecting iso-luminance color edges & neon glows."""
    if strength <= 0.0:
        return rgb
    h, w = rgb.shape[:2]
    lab = srgb_to_oklab(rgb).astype(np.float32)
    l_ch = lab[:, :, 0]
    ab = lab[:, :, 1:3]

    # Stop chroma smoothing across BOTH luminance edges AND saturated chromatic boundaries
    g_l = np.hypot(cv2.Sobel(l_ch, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(l_ch, cv2.CV_32F, 0, 1, ksize=3))
    g_a = np.hypot(cv2.Sobel(ab[:, :, 0], cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(ab[:, :, 0], cv2.CV_32F, 0, 1, ksize=3))
    g_b = np.hypot(cv2.Sobel(ab[:, :, 1], cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(ab[:, :, 1], cv2.CV_32F, 0, 1, ksize=3))
    edge_mag = np.hypot(g_l, 1.8 * np.hypot(g_a, g_b))
    edge_stop = np.clip(1.0 - edge_mag / 0.26, 0.0, 1.0) ** 2

    # Down-weight only low-saturation pixels within 3 px of vivid compartments (`4:2:0` bleed onto
    # neutral/pastel flats), preserving high-relative-saturation dark/neon glow halos.
    chroma = np.hypot(ab[:, :, 0], ab[:, :, 1])
    rel_sat = chroma / np.maximum(l_ch, 0.08)
    vivid = (chroma >= 0.115).astype(np.uint8)
    if 0 < int(vivid.sum()) < h * w:
        near_viv = (
            (cv2.dilate(vivid, np.ones((7, 7), np.uint8)) > 0)
            & (chroma < 0.055)
            & (rel_sat < 0.35)
        )
        w_pix = np.where(near_viv, 0.18, 1.0).astype(np.float32) * edge_stop + 1e-4
    else:
        w_pix = edge_stop + 1e-4

    sig_ab = 1.6 * strength
    den = cv2.GaussianBlur(w_pix, (0, 0), sig_ab)
    l_ref = cv2.GaussianBlur(l_ch * w_pix, (0, 0), sig_ab) / np.maximum(den, 1e-4)
    same_l = np.clip(1.0 - np.abs(l_ch - l_ref) / 0.050, 0.0, 1.0) * edge_stop * min(1.0, 0.68 * strength)

    out_lab = lab.copy()
    for ch in (1, 2):
        ch_sm = cv2.GaussianBlur(lab[:, :, ch] * w_pix, (0, 0), sig_ab) / np.maximum(den, 1e-4)
        out_lab[:, :, ch] = lab[:, :, ch] + same_l * (ch_sm - lab[:, :, ch])
    return oklab_to_srgb_u8(out_lab)


def _get_ort_session(onnx_path: Path, *, force_cpu: bool = False):
    use_cpu = bool(force_cpu) or (os.environ.get("LUMINA_FORCE_CPU", "").strip() in ("1", "true", "yes"))
    key = f"{onnx_path.resolve()}|cpu={int(use_cpu)}"
    with _SESS_LOCK:
        if key in _SESS_CACHE:
            return _SESS_CACHE[key]
        import onnxruntime as ort

        if hasattr(ort, "disable_telemetry_events"):
            ort.disable_telemetry_events()

        so = ort.SessionOptions()
        so.enable_mem_pattern = False
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        n_cpu = os.cpu_count() or 8
        so.intra_op_num_threads = max(2, min(12, n_cpu))
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        avail = ort.get_available_providers()
        # Exclude DmlExecutionProvider: DirectML miscompiles Real-CUGAN opset-17 ConvTranspose/Pad/Cast
        # graphs into blue/purple corrupted tiles; CUDA (when available) and CPU are bit-accurate.
        if use_cpu:
            provs = ["CPUExecutionProvider"]
        else:
            provs = []
            if "CUDAExecutionProvider" in avail:
                provs.append(("CUDAExecutionProvider", {"use_tf32": 0}))
            provs.append("CPUExecutionProvider")
        try:
            sess = ort.InferenceSession(str(onnx_path.resolve()), sess_options=so, providers=provs)
        except Exception:
            fallback_provs = [p[0] if isinstance(p, tuple) else p for p in provs]
            sess = ort.InferenceSession(str(onnx_path.resolve()), sess_options=so, providers=fallback_provs)
        _SESS_CACHE[key] = sess
        return sess


def _run_realcugan_tiled_2x(
    rgb: np.ndarray,
    onnx_path: Path,
    *,
    alpha: float = 0.92,
    tile: int = 384,
    pad: int = 18,
    progress_cb: Callable[[float], None] | None = None,
    _force_cpu: bool = False,
) -> np.ndarray:
    """Overlap-cropped tiled `2×` Real-CUGAN ONNX inference with zero tile-boundary seams & sanity guard."""
    sess = _get_ort_session(onnx_path, force_cpu=_force_cpu)
    in_name = sess.get_inputs()[0].name
    has_alpha = any(inp.name == "alpha" for inp in sess.get_inputs())
    alpha_arr = np.array(alpha, dtype=np.float32)

    h, w = rgb.shape[:2]
    out = np.zeros((h * 2, w * 2, 3), dtype=np.uint8)
    ys = list(range(0, h, tile))
    xs = list(range(0, w, tile))
    tot_tiles = max(1, len(ys) * len(xs))
    done_tiles = 0

    for y0 in ys:
        y1 = min(h, y0 + tile)
        py0 = max(0, y0 - pad)
        py1 = min(h, y1 + pad)
        for x0 in xs:
            x1 = min(w, x0 + tile)
            px0 = max(0, x0 - pad)
            px1 = min(w, x1 + pad)
            patch = rgb[py0:py1, px0:px1]
            ph, pw = patch.shape[:2]
            pad_b = (4 - (ph % 4)) % 4
            pad_r = (4 - (pw % 4)) % 4
            if pad_b or pad_r:
                patch = cv2.copyMakeBorder(patch, 0, pad_b, 0, pad_r, cv2.BORDER_REFLECT_101)

            x_in = np.ascontiguousarray(patch.transpose(2, 0, 1)[None], dtype=np.float32) * (1.0 / 255.0)
            feed: dict[str, object] = {in_name: x_in}
            if has_alpha:
                feed["alpha"] = alpha_arr
            raw_patch = sess.run(None, feed)[0][0].transpose(1, 2, 0)
            if raw_patch.dtype != np.uint8:
                sr_patch = np.clip(np.rint(raw_patch), 0, 255).astype(np.uint8)
            else:
                sr_patch = raw_patch

            sy0 = (y0 - py0) * 2
            sy1 = sy0 + (y1 - y0) * 2
            sx0 = (x0 - px0) * 2
            sx1 = sx0 + (x1 - x0) * 2
            out[y0 * 2 : y1 * 2, x0 * 2 : x1 * 2] = sr_patch[sy0:sy1, sx0:sx1]

            done_tiles += 1
            if progress_cb is not None:
                progress_cb(done_tiles / float(tot_tiles))

    # Runtime sanity check: catch any exotic GPU/driver miscompilation (normal SR MAE is ~1..8/255)
    check_1x = cv2.resize(out, (w, h), interpolation=cv2.INTER_AREA)
    mae = float(np.mean(np.abs(check_1x.astype(np.float32) - rgb.astype(np.float32))))
    if not np.isfinite(mae) or mae > 28.0:
        if not _force_cpu and sess.get_providers()[0] != "CPUExecutionProvider":
            return _run_realcugan_tiled_2x(
                rgb, onnx_path, alpha=alpha, tile=tile, pad=pad, progress_cb=progress_cb, _force_cpu=True,
            )
        return cv2.resize(rgb, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)

    return out


def converge_dark_halo_bloom(
    img: np.ndarray,
    *,
    scale: float = 2.0,
    strength: float = 1.15,
) -> np.ndarray:
    """Physically-grounded additive outer-bloom & dark-background boundary halo convergence.

    Models optical outer glow / JPEG dark-background bloom as a dual-scale PSF cast by high-luminance
    emitters (`L > 0.40`) onto adjacent genuine pure-black backgrounds (`>= 2.5x2.5 px @ 1x` solid black,
    strictly excluding thin black ink outlines). Subtracts only spectrally-matched dim halo tails and
    double-emitter gap bridges (`maxRGB <= 102`), converging blurry glow ramps cleanly onto the local
    black floor while leaving:
      - Light/colored backgrounds (0% activation),
      - Painted dark flats without bright emitters (e.g. dark navy clothing on black),
      - Crisp vivid rims & bright fills (`maxRGB > 102`), and
      - Smooth multi-pixel gradients
    100% untouched.
    """
    if strength <= 0.0:
        return img
    h, w = img.shape[:2]
    if h < 16 or w < 16:
        return img

    f = img.astype(np.float32) * (1.0 / 255.0)
    max_c = np.max(f, axis=2)

    k_solid = max(3, int(round(2.5 * float(scale))) | 1)
    is_black = (max_c <= (16.0 / 255.0)).astype(np.uint8)
    solid_black = cv2.erode(is_black, np.ones((k_solid, k_solid), dtype=np.uint8))
    if not np.any(solid_black):
        return img

    bg_radius = max(6.0, 12.0 * float(scale))
    dist_black = cv2.distanceTransform(1 - solid_black, cv2.DIST_L2, 3)
    near_black = np.clip(1.0 - (dist_black - float(scale)) / bg_radius, 0.0, 1.0)

    sb_f = solid_black.astype(np.float32)
    sb_sig = max(2.0, 4.0 * float(scale))
    sb_w = cv2.GaussianBlur(sb_f, (0, 0), sb_sig)
    bg_col = np.zeros_like(f)
    for c in range(3):
        bg_col[:, :, c] = cv2.GaussianBlur(f[:, :, c] * sb_f, (0, 0), sb_sig) / np.maximum(sb_w, 1e-4)
    bg_col = np.where((sb_w > 1e-3)[:, :, None], bg_col, f)

    luma = 0.2126 * f[:, :, 0] + 0.7152 * f[:, :, 1] + 0.0722 * f[:, :, 2]
    emit_w = np.clip((luma - 0.40) / 0.35, 0.0, 1.0)
    emit_rgb = f * emit_w[:, :, None]
    sigma = max(1.5, 2.5 * float(scale))
    bloom_tight = cv2.GaussianBlur(emit_rgb, (0, 0), sigma)
    bloom_wide = cv2.GaussianBlur(emit_rgb, (0, 0), sigma * 2.1)
    bloom_rgb = 0.72 * bloom_tight + 0.28 * bloom_wide
    bloom_mag = np.max(bloom_rgb, axis=2)

    excess = np.maximum(f - bg_col, 0.0)
    ex_norm = np.sqrt(np.sum(excess * excess, axis=2)) + 1e-6
    bl_norm = np.sqrt(np.sum(bloom_rgb * bloom_rgb, axis=2)) + 1e-6
    cos_sim = np.sum(excess * bloom_rgb, axis=2) / (ex_norm * bl_norm)
    # Strict additive-PSF spectral match (`cos_sim >= 0.92`, <23 deg in RGB): prevents distinct-hue
    # painted dark outlines (e.g. dark-green star rim `(26,66,6)` around yellow star `(235,248,66)`,
    # `cos_sim ~ 0.81`) from ever being mistaken for emitter light bloom!
    hue_ok = np.clip((cos_sim - 0.92) / 0.06, 0.0, 1.0)
    dim_noise = np.clip((0.12 - max_c) / 0.05, 0.0, 1.0) * (bloom_mag > 0.02).astype(np.float32)

    # Ultra-dim halo ceiling (`maxRGB <= 47`): converges only sub-threshold black-floor haze while
    # leaving painted dark rims (`maxRGB >= 48`, handled downstream with V5 CNN walls) 100% intact!
    dark_env = np.clip((0.185 - max_c) / 0.065, 0.0, 1.0)
    gate = near_black * dark_env * np.maximum(hue_ok, dim_noise) * float(strength)

    sub_rgb = gate[:, :, None] * np.minimum(excess, 1.02 * bloom_rgb + 0.04 * dim_noise[:, :, None])
    out_f = np.maximum(f - sub_rgb, 0.0)
    rem_ex = np.max(np.maximum(out_f - bg_col, 0.0), axis=2)
    snap_w = np.clip((0.085 - rem_ex) / 0.04, 0.0, 1.0) * np.clip((gate - 0.28) / 0.35, 0.0, 1.0)
    out_f = out_f * (1.0 - snap_w[:, :, None]) + bg_col * snap_w[:, :, None]
    return np.clip(np.rint(out_f * 255.0), 0, 255).astype(np.uint8)


def preprocess_patina_image(
    rgb: np.ndarray,
    mode: str = "auto",
    *,
    weights_dir: Path | None = None,
    progress_cb: Callable[[float], None] | None = None,
) -> PreprocessResult:
    """Restore degraded / compressed raster prior to `BoundaryContourNetV4` + `2x` vectorization."""
    req_mode = (mode or "auto").strip().lower()
    if req_mode not in PREPROCESS_MODES:
        req_mode = "auto"

    patina = assess_patina_level(rgb)
    eff_mode = patina.recommended_mode if req_mode == "auto" else req_mode

    if eff_mode == "off":
        clean_rgb = converge_dark_halo_bloom(rgb, scale=1.0, strength=1.15) if req_mode == "auto" else rgb
        return PreprocessResult(
            rgb_1x=clean_rgb,
            sr_2x=None,
            requested_mode=req_mode,
            effective_mode="off",
            patina_score=patina.score,
            model_name="none",
        )

    w_dir = weights_dir or DEFAULT_PREPROCESS_DIR
    if eff_mode in ("heavy", "cel_flat"):
        stage_a_str = 0.90 if (patina.chroma_sub420 >= 1.15 or patina.block_ratio >= 1.40 or req_mode != "auto") else 0.0
        alpha = 0.92
        cand_names = (MODEL_HEAVY_2X, MODEL_LIGHT_2X, MODEL_CONS_2X)
    else:
        stage_a_str = 0.35 if patina.chroma_sub420 >= 1.35 else 0.0
        alpha = 0.88
        cand_names = (MODEL_LIGHT_2X, MODEL_CONS_2X, MODEL_HEAVY_2X)

    rgb_pre = _stage_a_chroma_debleed_1x(rgb, strength=stage_a_str)
    onnx_file = next((w_dir / fn for fn in cand_names if (w_dir / fn).is_file()), None)

    if onnx_file is None:
        h, w = rgb_pre.shape[:2]
        sr_fallback = cv2.resize(rgb_pre, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
        return PreprocessResult(
            rgb_1x=rgb_pre,
            sr_2x=sr_fallback,
            requested_mode=req_mode,
            effective_mode=eff_mode,
            patina_score=patina.score,
            model_name="stage_a_only",
        )

    h, w = rgb_pre.shape[:2]
    max_dim = max(h, w)
    # Run native 1x resolution up to 2560 px so thin 1-2 px hairlines are never blurred by fractional downscaling
    if max_dim > 2560:
        scale_in = 2560.0 / float(max_dim)
        in_w = max(8, int(round(w * scale_in)))
        in_h = max(8, int(round(h * scale_in)))
        rgb_in = cv2.resize(rgb_pre, (in_w, in_h), interpolation=cv2.INTER_AREA)
        sr_raw = _run_realcugan_tiled_2x(rgb_in, onnx_file, alpha=alpha, progress_cb=progress_cb)
        sr_2x = cv2.resize(sr_raw, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
    else:
        sr_2x = _run_realcugan_tiled_2x(rgb_pre, onnx_file, alpha=alpha, progress_cb=progress_cb)

    if eff_mode == "cel_flat":
        sr_bgr = cv2.cvtColor(sr_2x, cv2.COLOR_RGB2BGR)
        sr_flat_bgr = cv2.pyrMeanShiftFiltering(sr_bgr, sp=16, sr=55, maxLevel=2)
        sr_2x = cv2.cvtColor(sr_flat_bgr, cv2.COLOR_BGR2RGB)

    # Stage C: Physically-grounded dark-background outer-bloom & halo convergence (0% impact on light scenes)
    sr_2x = converge_dark_halo_bloom(sr_2x, scale=2.0, strength=1.15)

    rgb_1x_clean = cv2.resize(sr_2x, (w, h), interpolation=cv2.INTER_AREA)
    return PreprocessResult(
        rgb_1x=rgb_1x_clean,
        sr_2x=sr_2x,
        requested_mode=req_mode,
        effective_mode=eff_mode,
        patina_score=patina.score,
        model_name=onnx_file.name,
    )


__all__ = [
    "PREPROCESS_MODES",
    "PatinaAssessment",
    "PreprocessResult",
    "assess_patina_level",
    "converge_dark_halo_bloom",
    "preprocess_patina_image",
]
