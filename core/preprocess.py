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


@dataclass
class PreprocessResult:
    rgb_1x: np.ndarray
    sr_2x: np.ndarray | None
    requested_mode: str
    effective_mode: str
    patina_score: float
    model_name: str


def _assess_patina_patch(probe: np.ndarray) -> PatinaAssessment:
    lab = srgb_to_oklab(probe).astype(np.float32)
    l_ch = lab[:, :, 0]
    ab = lab[:, :, 1:3]

    # 1. Line-flank mosquito ringing (2..6 px outside strong luminance edges)
    gx = cv2.Sobel(l_ch, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(l_ch, cv2.CV_32F, 0, 1, ksize=3)
    g_mag = np.hypot(gx, gy)
    strong_e = (g_mag >= 0.24).astype(np.uint8)
    flank = (
        (cv2.dilate(strong_e, np.ones((11, 11), np.uint8)) > 0)
        & (~(cv2.dilate(strong_e, np.ones((3, 3), np.uint8)) > 0))
        & (g_mag < 0.10)
    )
    ab_blur = cv2.GaussianBlur(ab, (5, 5), 1.2)
    hf_ab = np.hypot(ab[:, :, 0] - ab_blur[:, :, 0], ab[:, :, 1] - ab_blur[:, :, 1])
    l_blur = cv2.GaussianBlur(l_ch, (5, 5), 1.2)
    hf_l = np.abs(l_ch - l_blur)

    if int(flank.sum()) >= 48:
        mosq_ab = float(np.percentile(hf_ab[flank], 90))
        mosq_l = float(np.percentile(hf_l[flank], 90))
    else:
        flat_all = g_mag < 0.08
        mosq_ab = float(np.percentile(hf_ab[flat_all], 90)) if int(flat_all.sum()) >= 48 else 0.0
        mosq_l = float(np.percentile(hf_l[flat_all], 90)) if int(flat_all.sum()) >= 48 else 0.0

    # 2. Phase-agnostic 8x8 DCT block boundary excess (with noiseless-synthetic floor >= 0.0018)
    dh = np.abs(l_ch[:, 1:] - l_ch[:, :-1]) + 2.0 * np.hypot(
        ab[:, 1:, 0] - ab[:, :-1, 0], ab[:, 1:, 1] - ab[:, :-1, 1],
    )
    dv = np.abs(l_ch[1:, :] - l_ch[:-1, :]) + 2.0 * np.hypot(
        ab[1:, :, 0] - ab[:-1, :, 0], ab[1:, :, 1] - ab[:-1, :, 1],
    )
    flat_h = (dh < 0.045) & (dh > 0.0004)
    flat_v = (dv < 0.045) & (dv > 0.0004)
    b_ratios: list[float] = [1.0]
    if int(flat_h.sum()) >= 200:
        for off in range(8):
            m8 = np.zeros(dh.shape[1], dtype=bool)
            m8[off::8] = True
            b_vals = dh[:, m8][flat_h[:, m8]]
            i_vals = dh[:, ~m8][flat_h[:, ~m8]]
            if len(b_vals) >= 32 and len(i_vals) >= 128:
                denom = max(float(i_vals.mean()), 0.0018)
                if float(b_vals.mean()) > 0.0020:
                    b_ratios.append(float(b_vals.mean()) / denom)
    if int(flat_v.sum()) >= 200:
        for off in range(8):
            m8 = np.zeros(dv.shape[0], dtype=bool)
            m8[off::8] = True
            b_vals = dv[m8, :][flat_v[m8, :]]
            i_vals = dv[~m8, :][flat_v[~m8, :]]
            if len(b_vals) >= 32 and len(i_vals) >= 128:
                denom = max(float(i_vals.mean()), 0.0018)
                if float(b_vals.mean()) > 0.0020:
                    b_ratios.append(float(b_vals.mean()) / denom)
    block_ratio = float(max(b_ratios))

    # Pure lossless synthetic renders or clean high-detail PNG illustrations without 8x8 blockiness
    # (`block_ratio < 1.045`) and without 4:2:0 chroma bleed (`mosq_ab < 0.0028`) have zero compression
    # patina (`mosq_l` alone comes from dense filigree / eyelashes that denoisers must NOT smooth away),
    # unless BOTH luma ringing (`mosq_l >= 0.0052`) and chroma bleed (`mosq_ab >= 0.0020`) co-occur.
    dual_ringing = (mosq_l >= 0.0052) and (mosq_ab >= 0.0020)
    if (mosq_ab < 0.0006 and mosq_l < 0.0008) or (block_ratio < 1.045 and mosq_ab < 0.0028 and not dual_ringing):
        score = 0.0
    else:
        s_block = np.clip((block_ratio - 1.045) / 0.22, 0.0, 1.0)
        s_ab = np.clip((mosq_ab - 0.0024) / 0.0052, 0.0, 1.0)
        s_l = np.clip((mosq_l - 0.0034) / 0.0075, 0.0, 1.0)
        ring_score = 0.85 * s_l if dual_ringing else 0.0
        score = float(np.clip(max(0.55 * s_ab + 0.45 * s_l, 0.65 * s_block + 0.35 * max(s_ab, s_l), 0.85 * s_ab, ring_score), 0.0, 1.0))

    # Require substantive 8x8 blockiness (`block_ratio >= 1.085`) OR substantive luma mosquito
    # ringing (`mosq_l >= 0.0052`, i.e. `s_l >= 0.24`) before escalating to `pro-denoise3x` ("heavy"),
    # preventing pure `0.85 * s_ab` chroma-only bleed from over-smoothing fine hairlines.
    has_heavy_struct = (block_ratio >= 1.085) or (mosq_l >= 0.0052)
    if score >= 0.46 and has_heavy_struct:
        rec = "heavy"
    elif score >= 0.24:
        rec = "light"
    else:
        rec = "off"

    return PatinaAssessment(
        score=round(score, 4),
        block_ratio=round(block_ratio, 4),
        mosquito_chroma=round(mosq_ab, 5),
        mosquito_luma=round(mosq_l, 5),
        recommended_mode=rec,
    )


def assess_patina_level(rgb: np.ndarray) -> PatinaAssessment:
    """Fast `< 15 ms` detector for JPEG macroblocks, `4:2:0` chroma bleed & mosquito ringing."""
    h, w = rgb.shape[:2]
    if h < 16 or w < 16:
        return PatinaAssessment(0.0, 1.0, 0.0, 0.0, "off")

    if max(h, w) <= 1440:
        return _assess_patina_patch(rgb)

    # Probe 3 regions along the major axis so localized smooth areas (e.g. center face/hair)
    # don't hide compression noise / ringing elsewhere in the illustration.
    ph = min(h, 768)
    pw = min(w, 768)
    if h >= w:
        cy_list = [max(0, h // 6 - ph // 2), (h - ph) // 2, min(h - ph, (5 * h) // 6 - ph // 2)]
        cx_list = [(w - pw) // 2] * 3
    else:
        cy_list = [(h - ph) // 2] * 3
        cx_list = [max(0, w // 6 - pw // 2), (w - pw) // 2, min(w - pw, (5 * w) // 6 - pw // 2)]
    results = [_assess_patina_patch(rgb[cy : cy + ph, cx : cx + pw]) for cy, cx in zip(cy_list, cx_list)]
    return max(results, key=lambda r: r.score)


def _stage_a_chroma_debleed_1x(rgb: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """Suppress `4:2:0` JPEG chroma halos & faint block steps in OKLab while keeping L edges sharp."""
    if strength <= 0.0:
        return rgb
    h, w = rgb.shape[:2]
    lab = srgb_to_oklab(rgb).astype(np.float32)
    l_ch = lab[:, :, 0]
    gx = cv2.Sobel(l_ch, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(l_ch, cv2.CV_32F, 0, 1, ksize=3)
    edge_mag = np.hypot(gx, gy)
    edge_stop = np.clip(1.0 - edge_mag / 0.28, 0.0, 1.0) ** 2

    # Down-weight non-vivid pixels within 3 px of vivid compartments (`4:2:0` bleed zone)
    chroma = np.hypot(lab[:, :, 1], lab[:, :, 2])
    vivid = (chroma >= 0.115).astype(np.uint8)
    if 0 < int(vivid.sum()) < h * w:
        near_viv = (cv2.dilate(vivid, np.ones((7, 7), np.uint8)) > 0) & (vivid == 0)
        w_pix = np.where(near_viv, 0.18, 1.0).astype(np.float32) * edge_stop + 1e-4
    else:
        w_pix = edge_stop + 1e-4

    sig_ab = 1.8 * strength
    den = cv2.GaussianBlur(w_pix, (0, 0), sig_ab)
    l_ref = cv2.GaussianBlur(l_ch * w_pix, (0, 0), sig_ab) / np.maximum(den, 1e-4)
    same_l = np.clip(1.0 - np.abs(l_ch - l_ref) / 0.055, 0.0, 1.0) * edge_stop * min(1.0, 0.72 * strength)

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
            provs = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]
            if not provs:
                provs = ["CPUExecutionProvider"]
        sess = ort.InferenceSession(str(onnx_path.resolve()), sess_options=so, providers=provs)
        _SESS_CACHE[key] = sess
        return sess


def _run_realcugan_tiled_2x(
    rgb: np.ndarray,
    onnx_path: Path,
    *,
    alpha: float = 0.92,
    tile: int = 256,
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
        return PreprocessResult(
            rgb_1x=rgb,
            sr_2x=None,
            requested_mode=req_mode,
            effective_mode="off",
            patina_score=patina.score,
            model_name="none",
        )

    w_dir = weights_dir or DEFAULT_PREPROCESS_DIR
    if eff_mode in ("heavy", "cel_flat"):
        stage_a_str = 1.0
        alpha = 0.92
        cand_names = (MODEL_HEAVY_2X, MODEL_LIGHT_2X, MODEL_CONS_2X)
    else:
        stage_a_str = 0.65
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
    # Cap SR input long edge at 1536 px so even huge upscaled screenshots finish in ~2.5s
    if max_dim > 1536:
        scale_in = 1536.0 / float(max_dim)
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
    "preprocess_patina_image",
]
