"""Scale- & Quality-Adaptive Vectorization Parameters + Lightweight ONNX Meta-Parameter Predictor.

Two-tier automatic parameter adaptation designed to replace hand-tuned single-image constants:
  - Tier 1 (Deterministic Heuristic): Measures 16 physical image statistics (`w_stroke_2x` painted
    stroke width from V5 CNN, `patina_score` compression severity, dark-halo prevalence, vivid/pastel
    distributions, gradient interior ratio, color entropy) and derives scale-invariant spatial & color
    thresholds automatically.
  - Tier 2 (Learned ONNX Residual Model): Optional `< 50 KB` MLP (`weights/meta_param_predictor.onnx`)
    predicting bounded 10-D meta-parameter residuals on top of Tier 1's physical baseline (`< 1 ms` CPU).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path

import cv2
import numpy as np

from .cavity_color import srgb_to_oklab

DEFAULT_META_ONNX = Path(__file__).resolve().parent.parent / "weights" / "meta_param_predictor.onnx"

META_PARAM_NAMES: tuple[str, ...] = (
    "jnd_scale",
    "pal_jnd_scale",
    "glow_absorb_scale",
    "debleed_scale",
    "rim_reg_scale",
    "sandwich_scale",
    "bnd_smooth_scale",
    "curve_fair_scale",
    "stroke_unify_scale",
    "chroma_guard_ratio",
)

META_BOUNDS: tuple[tuple[float, float], ...] = (
    (0.65, 1.60),  # jnd_scale
    (0.65, 1.75),  # pal_jnd_scale
    (0.40, 1.45),  # glow_absorb_scale
    (0.25, 1.35),  # debleed_scale
    (0.00, 1.35),  # rim_reg_scale
    (0.50, 1.50),  # sandwich_scale
    (0.45, 1.45),  # bnd_smooth_scale
    (0.65, 1.50),  # curve_fair_scale
    (0.60, 1.40),  # stroke_unify_scale
    (0.55, 0.80),  # chroma_guard_ratio
)

FEATURE_NAMES: tuple[str, ...] = (
    "log_min_dim",
    "w_stroke_norm",
    "stroke_density",
    "boundary_density",
    "corner_density",
    "patina_score",
    "dark_bg_frac",
    "bright_bg_frac",
    "vivid_frac",
    "pastel_frac",
    "chroma_p90",
    "luma_mean",
    "luma_std",
    "grad_interior_frac",
    "color_entropy_norm",
    "dark_halo_ratio",
)

_META_ORT_CACHE: dict[str, object] = {}


@dataclass
class ImageStats:
    """16 fast, scale-aware physical image & CNN-field statistics."""

    width_1x: int
    height_1x: int
    log_min_dim: float
    w_stroke_2x: float          # Measured median stroke width at 2x subpixels (baseline ~3.2)
    s_line: float               # Dimensionless spatial scale factor `w_stroke_2x / 3.2`
    stroke_density: float
    boundary_density: float
    corner_density: float
    patina_score: float
    dark_bg_frac: float
    bright_bg_frac: float
    vivid_frac: float
    pastel_frac: float
    chroma_p90: float
    luma_mean: float
    luma_std: float
    grad_interior_frac: float
    color_entropy_norm: float
    dark_halo_ratio: float

    def to_feature_vec(self) -> np.ndarray:
        """Return normalized float32[16] feature vector for ML/ONNX inference."""
        return np.array(
            [
                float(np.clip(self.log_min_dim, -2.5, 2.5)) / 2.5,
                float(np.clip((self.w_stroke_2x - 3.2) / 3.2, -1.0, 2.0)),
                float(np.clip(self.stroke_density * 4.0, 0.0, 2.0)),
                float(np.clip(self.boundary_density * 4.0, 0.0, 2.0)),
                float(np.clip(self.corner_density * 20.0, 0.0, 2.0)),
                float(np.clip(self.patina_score, 0.0, 1.5)),
                float(np.clip(self.dark_bg_frac, 0.0, 1.0)),
                float(np.clip(self.bright_bg_frac, 0.0, 1.0)),
                float(np.clip(self.vivid_frac * 2.5, 0.0, 2.0)),
                float(np.clip(self.pastel_frac * 2.0, 0.0, 2.0)),
                float(np.clip(self.chroma_p90 * 4.0, 0.0, 1.5)),
                float(np.clip(self.luma_mean, 0.0, 1.0)),
                float(np.clip(self.luma_std * 3.0, 0.0, 1.5)),
                float(np.clip(self.grad_interior_frac * 3.0, 0.0, 2.0)),
                float(np.clip(self.color_entropy_norm, 0.0, 1.5)),
                float(np.clip(self.dark_halo_ratio * 25.0, 0.0, 2.0)),
            ],
            dtype=np.float32,
        )


@dataclass
class MetaParams:
    """10-D orthogonal continuous meta-parameters (`1.0` = verified v33 baseline)."""

    jnd_scale: float = 1.0
    pal_jnd_scale: float = 1.0
    glow_absorb_scale: float = 1.0
    debleed_scale: float = 1.0
    rim_reg_scale: float = 1.0
    sandwich_scale: float = 1.0
    bnd_smooth_scale: float = 1.0
    curve_fair_scale: float = 1.0
    stroke_unify_scale: float = 1.0
    chroma_guard_ratio: float = 0.72
    source: str = "baseline"

    @classmethod
    def baseline(cls) -> "MetaParams":
        return cls(source="baseline")

    def to_vec(self) -> np.ndarray:
        return np.array(
            [
                self.jnd_scale,
                self.pal_jnd_scale,
                self.glow_absorb_scale,
                self.debleed_scale,
                self.rim_reg_scale,
                self.sandwich_scale,
                self.bnd_smooth_scale,
                self.curve_fair_scale,
                self.stroke_unify_scale,
                self.chroma_guard_ratio,
            ],
            dtype=np.float32,
        )

    @classmethod
    def from_vec(cls, v: np.ndarray, *, source: str = "custom") -> "MetaParams":
        vals = [
            float(np.clip(float(v[i]), META_BOUNDS[i][0], META_BOUNDS[i][1]))
            for i in range(len(META_PARAM_NAMES))
        ]
        return cls(*vals, source=source)

    def clamped(self) -> "MetaParams":
        return MetaParams.from_vec(self.to_vec(), source=self.source)


@dataclass
class ResolvedAdaptiveConfig:
    """Concrete scale-adjusted thresholds consumed across segmentation, color, and curve stages."""

    meta: MetaParams
    stats: ImageStats
    s_line: float
    # Segmentation & perceptual merge
    jnd_base_mult: float
    a_ricco_mult: float
    glow_de_mult: float
    glow_max_L: float
    glow_max_rgb: float
    glow_valley_L: float
    glow_valley_rgb: float
    glow_max_area: int
    band_de_mult: float
    stroke_de_mult: float
    stroke_max_frag_area: int
    # Sandwiched transition split
    sandwich_max_w: float
    sandwich_dist_dark: float
    sandwich_interior_max_w: float
    # Rim regularization
    rim_reg_enabled: bool
    rim_sigma_w: float
    rim_fill_sigma: float
    rim_outer_sigma: float
    rim_max_gap_reach: float
    # Global subpixel label smoothing
    bnd_smooth_sigma: float
    bnd_smooth_iters: int
    bnd_protect_area: int
    # Color reconstruction & palette consolidation
    debleed_scale: float
    pal_jnd_mult: float
    vivid_chroma_ratio: float
    # Curve fairing & fitting
    n_taubin_scale: float
    disp_scale: float
    tol_scale: float
    extra: dict[str, float] = field(default_factory=dict)

    @property
    def refine_halos(self) -> bool:
        return self.rim_reg_enabled and self.stats.dark_halo_ratio >= 0.01


def extract_image_stats(
    rgb_1x: np.ndarray,
    v4,
    *,
    patina_score: float = 0.0,
) -> ImageStats:
    """Extract 16 fast physical statistics from 1x RGB and V5/V4 boundary-line fields (`< 15 ms`)."""
    h, w = rgb_1x.shape[:2]
    min_dim = max(16, min(h, w))
    log_min_dim = math.log2(float(min_dim) / 900.0)

    # Downsample very large images (max side > 640) for fast O(1) color/gradient statistics
    scale_ds = min(1.0, 640.0 / float(max(h, w)))
    if scale_ds < 0.99:
        ws = max(16, int(round(w * scale_ds)))
        hs = max(16, int(round(h * scale_ds)))
        rgb_s = cv2.resize(rgb_1x, (ws, hs), interpolation=cv2.INTER_AREA)
        bnd_s = cv2.resize(v4.boundary.astype(np.float32), (ws, hs), interpolation=cv2.INTER_AREA)
    else:
        rgb_s = rgb_1x
        bnd_s = v4.boundary.astype(np.float32)

    # 1. Measure painted stroke width directly from V5 `line_body` + `line_center` (at 1x, then x2 for 2x grid)
    bnd = v4.boundary.astype(np.float32)
    cor = v4.corner.astype(np.float32)
    lc = getattr(v4, "line_center", None)
    lb = getattr(v4, "line_body", None)

    boundary_density = float(np.mean(bnd >= 0.45))
    corner_density = float(np.mean(cor >= 0.40))

    if lb is not None and lc is not None:
        body_m = (lb >= 0.35)
        skel_m = (lc >= 0.45) & body_m
        stroke_density = float(np.mean(body_m))
        if int(skel_m.sum()) >= 24:
            dt1 = cv2.distanceTransform(body_m.astype(np.uint8), cv2.DIST_L2, 5)
            half_w_1x = float(np.median(dt1[skel_m]))
            # `dt1` on a 2px-wide line is 1.0 -> full width 2.0 px @ 1x = 4.0 @ 2x; subtract 0.25 px quantization bias
            w_stroke_2x = float(np.clip(2.0 * max(1.0, 2.0 * half_w_1x - 0.35), 2.2, 8.5))
        else:
            w_stroke_2x = float(np.clip(3.2 * (2.0 ** (0.45 * log_min_dim)), 2.2, 6.5))
    else:
        stroke_density = boundary_density * 0.65
        w_stroke_2x = float(np.clip(3.2 * (2.0 ** (0.45 * log_min_dim)), 2.2, 6.5))

    # For small diagnostic crops (< 320px) where min_dim is tiny only because it's a crop, trust `w_stroke_2x`!
    s_line = float(np.clip(w_stroke_2x / 3.2, 0.72, 2.15))

    # 2. Color & Luminance statistics in OKLab
    ok = srgb_to_oklab(rgb_s)
    L = ok[:, :, 0]
    C = np.hypot(ok[:, :, 1], ok[:, :, 2])
    max_rgb = np.max(rgb_s, axis=2)
    min_rgb = np.min(rgb_s, axis=2)

    dark_bg_frac = float(np.mean(max_rgb <= 28))
    bright_bg_frac = float(np.mean(min_rgb >= 235))
    vivid_frac = float(np.mean(C >= 0.13))
    pastel_frac = float(np.mean((L >= 0.75) & (C >= 0.02) & (C <= 0.085)))
    chroma_p90 = float(np.percentile(C, 90.0))
    luma_mean = float(np.mean(L))
    luma_std = float(np.std(L))

    # 3. Interior smooth-gradient prevalence (painted pixels away from CNN edges & dark bg with moderate OKLab gradient)
    gx = cv2.Sobel(ok, cv2.CV_32F, 1, 0, ksize=3) * 0.125
    gy = cv2.Sobel(ok, cv2.CV_32F, 0, 1, ksize=3) * 0.125
    gmag = np.sqrt(np.sum(gx * gx + gy * gy, axis=2))
    interior_m = (bnd_s < 0.25) & (max_rgb > 36)
    n_int = int(interior_m.sum())
    if n_int >= 64:
        g_int = gmag[interior_m]
        grad_interior_frac = float(np.mean((g_int >= 0.008) & (g_int <= 0.065)))
    else:
        grad_interior_frac = 0.0

    # 4. 3D Quantized Color Entropy (16x16x16 RGB bins -> distinguishes 13-color flat vs 130-color rich shading)
    q = (rgb_s >> 4).astype(np.int32)
    bins = (q[:, :, 0] << 8) | (q[:, :, 1] << 4) | q[:, :, 2]
    cnt = np.bincount(bins.ravel())
    p = cnt[cnt > 0].astype(np.float64)
    p /= p.sum()
    ent = float(-np.sum(p * np.log2(p)))
    color_entropy_norm = float(np.clip(ent / 7.5, 0.0, 1.5))

    # 5. Dark outer-glow / neon halo prevalence (mid-dark pixels sandwiched within 3px of black & bright paint)
    if dark_bg_frac >= 0.015:
        k7 = np.ones((7, 7), dtype=np.uint8)
        near_blk = cv2.dilate((max_rgb <= 24).astype(np.uint8), k7) > 0
        near_brt = cv2.dilate((max_rgb >= 145).astype(np.uint8), k7) > 0
        mid_dark = (max_rgb > 26) & (max_rgb <= 105)
        dark_halo_ratio = float(np.mean(mid_dark & near_blk & near_brt))
    else:
        dark_halo_ratio = 0.0

    return ImageStats(
        width_1x=w,
        height_1x=h,
        log_min_dim=log_min_dim,
        w_stroke_2x=w_stroke_2x,
        s_line=s_line,
        stroke_density=stroke_density,
        boundary_density=boundary_density,
        corner_density=corner_density,
        patina_score=float(patina_score),
        dark_bg_frac=dark_bg_frac,
        bright_bg_frac=bright_bg_frac,
        vivid_frac=vivid_frac,
        pastel_frac=pastel_frac,
        chroma_p90=chroma_p90,
        luma_mean=luma_mean,
        luma_std=luma_std,
        grad_interior_frac=grad_interior_frac,
        color_entropy_norm=color_entropy_norm,
        dark_halo_ratio=dark_halo_ratio,
    )


def compute_adaptive_meta_heuristic(stats: ImageStats) -> MetaParams:
    """Tier 1: Deterministic physics & image-statistics adaptive meta-parameters (zero ML needed).

    Calibrated so neon/compressed dark-bg illustrations (`STAR`-like: patina ~0.5+, dark_bg > 0.15,
    vivid > 0.15) land cleanly near `1.0`, while lossless clean PNGs, pastel flat art, and rich
    smooth-gradient high-res illustrations automatically adapt without hand-tuning!
    """
    pat = float(np.clip(stats.patina_score, 0.0, 1.0))
    dark_sig = float(np.clip((stats.dark_bg_frac - 0.03) / 0.18, 0.0, 1.0))
    halo_sig = float(np.clip(stats.dark_halo_ratio / 0.008, 0.0, 1.0))
    viv_sig = float(np.clip((stats.vivid_frac - 0.04) / 0.18, 0.0, 1.0))
    grad_sig = float(np.clip((stats.grad_interior_frac - 0.22) / 0.35, 0.0, 1.0))
    ent_sig = float(np.clip((stats.color_entropy_norm - 0.45) / 0.45, -0.5, 1.0))

    # 1. Face-level JND: preserve clean >=1.0 merge floor on flat/neon art; refine gently only on true painterly gradients
    jnd_scale = 1.00 + 0.14 * pat - 0.12 * grad_sig - 0.04 * max(0.0, ent_sig)

    # 2. Global palette JND: slightly firmer on sparse flat/noisy art, gentler on high-entropy richly shaded art
    pal_jnd_scale = 1.04 + 0.16 * pat - 0.12 * max(0.0, ent_sig) - 0.06 * grad_sig

    # 3. Dark glow cloud absorption: full strength on dark-bg halo art, gentle on bright-bg/low-halo art
    glow_absorb_scale = 0.65 + 0.35 * max(dark_sig * 0.75, halo_sig) + 0.10 * pat * dark_sig

    # 4. 4:2:0 chroma de-bleeding: strong on compressed/vivid art, gentle on clean lossless pastel PNGs
    debleed_scale = 0.58 + 0.30 * pat + 0.28 * viv_sig + 0.10 * pat * viv_sig

    # 5. Constant-width dark-bg rim regularization: full when dark-bg + vivid/halo rims exist; mild otherwise
    rim_reg_scale = 0.45 + 0.55 * max(dark_sig, halo_sig) * (0.60 + 0.40 * viv_sig)

    # 6. Sandwiched transition-band split: scales cleanly with vividness & compression
    sandwich_scale = 0.88 + 0.14 * viv_sig + 0.08 * pat

    # 7. Subpixel boundary smoothing: pixel-grid staircase filter (tighter on clean PNGs, smooth on compressed)
    bnd_smooth_scale = 0.94 + 0.12 * pat

    # 8. Curve fairing & tolerance: gentle adaptation to compression
    curve_fair_scale = 0.96 + 0.08 * pat

    # 9. Stroke color unification: firmer on compressed art, gentler on clean lossless gradients
    stroke_unify_scale = 0.96 + 0.14 * pat - 0.08 * grad_sig

    # 10. Vivid-vs-muted palette chroma guard: protect vivid eyes/accents when vivid pixels exist, relax on pastel-only
    chroma_guard_ratio = 0.66 + 0.06 * max(viv_sig, 1.0 - stats.pastel_frac)

    return MetaParams(
        jnd_scale=jnd_scale,
        pal_jnd_scale=pal_jnd_scale,
        glow_absorb_scale=glow_absorb_scale,
        debleed_scale=debleed_scale,
        rim_reg_scale=rim_reg_scale,
        sandwich_scale=sandwich_scale,
        bnd_smooth_scale=bnd_smooth_scale,
        curve_fair_scale=curve_fair_scale,
        stroke_unify_scale=stroke_unify_scale,
        chroma_guard_ratio=chroma_guard_ratio,
        source="heuristic",
    ).clamped()


def predict_adaptive_meta_onnx(
    stats: ImageStats,
    *,
    onnx_path: Path | None = None,
) -> MetaParams:
    """Tier 2: Predict residual meta-parameters via lightweight ONNX model on top of Tier 1 heuristic."""
    base = compute_adaptive_meta_heuristic(stats)
    mp = Path(onnx_path) if onnx_path is not None else DEFAULT_META_ONNX
    if not mp.is_file():
        return base
    try:
        import onnxruntime as ort

        key = str(mp.resolve())
        sess = _META_ORT_CACHE.get(key)
        if sess is None:
            sess = ort.InferenceSession(key, providers=["CPUExecutionProvider"])
            _META_ORT_CACHE[key] = sess
        inp_name = sess.get_inputs()[0].name
        feat = stats.to_feature_vec()[None, :]  # (1, 16)
        delta = np.asarray(sess.run(None, {inp_name: feat})[0], dtype=np.float32).reshape(-1)
        if delta.shape[0] != len(META_PARAM_NAMES) or not np.all(np.isfinite(delta)):
            return base
        # Bounded residual safety clamp so out-of-distribution inputs never destabilize topology
        delta = np.clip(delta, -0.35, 0.35)
        delta[-1] = float(np.clip(delta[-1], -0.10, 0.10))
        out_vec = base.to_vec() + delta
        return MetaParams.from_vec(out_vec, source="model")
    except Exception:
        return base


def resolve_adaptive_config(
    rgb_1x: np.ndarray,
    v4,
    *,
    patina_score: float = 0.0,
    mode: str = "heuristic",  # "off" | "heuristic" | "model"
    meta_override: MetaParams | None = None,
    onnx_path: Path | None = None,
) -> ResolvedAdaptiveConfig:
    """Compute concrete scale- & quality-adjusted thresholds for the entire vectorization pipeline."""
    stats = extract_image_stats(rgb_1x, v4, patina_score=patina_score)
    m_mode = str(mode or "off").strip().lower()

    if meta_override is not None:
        meta = meta_override.clamped()
        s_line = stats.s_line
    elif m_mode == "off":
        meta = MetaParams.baseline()
        s_line = 1.0
    elif m_mode == "model":
        meta = predict_adaptive_meta_onnx(stats, onnx_path=onnx_path)
        s_line = stats.s_line
    else:
        meta = compute_adaptive_meta_heuristic(stats)
        s_line = stats.s_line

    # Gentle sublinear spatial scaling so thick-line illustrations adapt smoothly without blunting sharp tips
    s_raw = float(np.clip(s_line, 0.72, 2.05))
    s_lin = 1.0 if m_mode == "off" else float(np.clip(1.0 + 0.38 * (s_raw - 1.0), 0.88, 1.40))
    s_bnd = 1.0 if m_mode == "off" else float(np.clip(1.0 + 0.22 * (s_raw - 1.0), 0.90, 1.22))
    s_area = s_lin * s_lin

    rim_eff = float(meta.rim_reg_scale)
    rim_enabled = rim_eff >= 0.12

    return ResolvedAdaptiveConfig(
        meta=meta,
        stats=stats,
        s_line=s_lin,
        jnd_base_mult=float(meta.jnd_scale),
        a_ricco_mult=float(np.clip(s_area * (0.88 + 0.12 * meta.jnd_scale), 0.72, 1.55)) if m_mode != "off" else 1.0,
        glow_de_mult=float(meta.glow_absorb_scale),
        glow_max_L=float(np.clip(22.0 + 9.5 * meta.glow_absorb_scale, 24.0, 36.5)),
        glow_max_rgb=float(np.clip(32.0 + 36.0 * meta.glow_absorb_scale, 42.0, 88.0)),
        glow_valley_L=float(np.clip(28.0 + 16.5 * meta.glow_absorb_scale, 32.0, 50.0)),
        glow_valley_rgb=float(np.clip(56.0 + 60.0 * meta.glow_absorb_scale, 70.0, 140.0)),
        glow_max_area=int(round(3000 * s_area * (0.70 + 0.30 * meta.glow_absorb_scale))),
        band_de_mult=float(meta.stroke_unify_scale),
        stroke_de_mult=float(meta.stroke_unify_scale),
        stroke_max_frag_area=int(round(600 * s_area)),
        sandwich_max_w=float(np.clip(6.5 * s_lin * meta.sandwich_scale, 3.8, 11.5)),
        sandwich_dist_dark=float(np.clip(3.6 * s_lin, 2.6, 5.8)),
        sandwich_interior_max_w=float(np.clip(18.0 * s_lin * meta.sandwich_scale, 11.0, 28.0)),
        rim_reg_enabled=rim_enabled,
        rim_sigma_w=float(np.clip(5.0 * s_lin * (0.75 + 0.25 * rim_eff), 3.0, 8.5)),
        rim_fill_sigma=float(np.clip(2.0 * s_bnd * (0.60 + 0.40 * rim_eff), 1.0, 3.0)),
        rim_outer_sigma=float(np.clip(1.8 * s_bnd * (0.60 + 0.40 * rim_eff), 0.9, 2.7)),
        rim_max_gap_reach=float(np.clip(6.0 * s_lin * (0.65 + 0.35 * rim_eff), 3.5, 9.0)),
        bnd_smooth_sigma=float(np.clip(1.56 * meta.bnd_smooth_scale, 0.85, 2.05)),
        bnd_smooth_iters=2 if meta.bnd_smooth_scale >= 0.70 else 1,
        bnd_protect_area=int(round(40 * s_area)),
        debleed_scale=float(meta.debleed_scale),
        pal_jnd_mult=float(meta.pal_jnd_scale),
        vivid_chroma_ratio=float(meta.chroma_guard_ratio),
        n_taubin_scale=float(meta.curve_fair_scale),
        disp_scale=float(np.clip(0.88 + 0.12 * meta.curve_fair_scale, 0.82, 1.18)),
        tol_scale=float(np.clip(0.88 + 0.12 * meta.curve_fair_scale, 0.80, 1.20)),
    )
