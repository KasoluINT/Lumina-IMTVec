"""Perceptual viewing-distance color model: IEC ambient screen flare + Hunt mesopic adaptation
+ iCAM06/S-CIELAB post-receptoral opponent spatial CSF.

Why post-receptoral opponent CSF (after linear optical blur + cone nonlinearity) beats naive
linear-XYZ opponent filtering:
  In naive linear-XYZ S-CIELAB, wide chromatic kernels (`sigma_by ≈ 1.35 px`) bleed huge linear
  luminance/chroma from bright regions (Y≈0.85) across sharp borders into black pixels (Y≈0.025),
  producing unphysical negative XYZ values that clamp to wild out-of-gamut `a* > 200` spikes.
  Following modern visual physiology (Fairchild iCAM06 / Hunt mesopic / Zhang-Wandell CSF):
    1. Pointwise photoreceptor response (`rgb_to_mesopic_cielab`):
       - IEC 61966-2-1 ambient screen reflection (`y_flare = 0.025`) in linear light.
       - CIE D65 XYZ -> CIE L*a*b* cone compression (strictly bounded, zero negative XYZ).
       - Hunt mesopic dark-field chroma adaptation `s_meso = Y / (Y + y_mesopic)` attenuating
         invisible chroma noise below ~2% display luminance.
    2. Viewing-distance S-CIELAB metric (`image_to_scielab` & `eval_scielab_metrics_1x`):
       - Non-negative linear optical PSF (`sigma_opt_1x = 0.30 px`) in linear sRGB.
       - Photoreceptor compression to mesopic CIE L*a*b*.
       - Post-receptoral opponent spatial CSF (`sigma_L = 0.25`, `sigma_a = 0.90`, `sigma_b = 1.25`).
    3. Analytical spatial-CSF CIEDE2000 energy (`ciede2000_scsf_sq_scalar`):
       - Evaluates the exact viewing-distance perturbation energy of merging two faces of
         hydraulic radius `r_eff` with sharp luminance acuity (`sigma_L = 0.30 px`) and
         wider chromatic CSF (`sigma_C = 1.25 px`), with ZERO cross-boundary color bleed.
"""
from __future__ import annotations

import math
import cv2
import numpy as np

from .jnd_color import ciede2000_pairs

_D65_WHITE = np.array([0.95047, 1.00000, 1.08883], dtype=np.float32)
_LAB_EPS = 216.0 / 24389.0
_LAB_KAP = 24389.0 / 27.0
_POW25_7 = 6103515625.0  # 25^7
_RAD2DEG = 180.0 / math.pi
_DEG2RAD = math.pi / 180.0

_SRGB_LUT_F32 = (
    lambda idx: np.where(idx <= 0.04045, idx / 12.92, np.power((idx + 0.055) / 1.055, 2.4)).astype(np.float32)
)(np.arange(256, dtype=np.float64) / 255.0)


def _linear_to_mesopic_cielab_f32(
    lin_raw: np.ndarray,
    *,
    y_flare: float = 0.025,
    y_mesopic: float = 0.020,
) -> np.ndarray:
    """Convert non-negative linear sRGB `(..., 3)` -> Mesopic Flare-Adapted CIE L*a*b* float32."""
    r0, g0, b0 = lin_raw[..., 0], lin_raw[..., 1], lin_raw[..., 2]
    y_raw = np.maximum(0.2126729 * r0 + 0.7151522 * g0 + 0.0721750 * b0, 0.0)

    yf = float(y_flare)
    one_m = 1.0 - yf
    r = r0 * one_m + yf
    g = g0 * one_m + yf
    b = b0 * one_m + yf

    xn = np.maximum((0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / _D65_WHITE[0], 0.0)
    yn = np.maximum((0.2126729 * r + 0.7151522 * g + 0.0721750 * b) / _D65_WHITE[1], 0.0)
    zn = np.maximum((0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / _D65_WHITE[2], 0.0)

    fx = np.where(xn > _LAB_EPS, np.cbrt(xn), (_LAB_KAP * xn + 16.0) / 116.0)
    fy = np.where(yn > _LAB_EPS, np.cbrt(yn), (_LAB_KAP * yn + 16.0) / 116.0)
    fz = np.where(zn > _LAB_EPS, np.cbrt(zn), (_LAB_KAP * zn + 16.0) / 116.0)

    ym = float(y_mesopic)
    s_meso = (y_raw / (y_raw + ym)).astype(np.float32) if ym > 0.0 else 1.0

    lab = np.empty_like(lin_raw, dtype=np.float32)
    lab[..., 0] = 116.0 * fy - 16.0
    lab[..., 1] = (500.0 * (fx - fy)) * s_meso
    lab[..., 2] = (200.0 * (fy - fz)) * s_meso
    return lab


def rgb_to_mesopic_cielab(
    rgb_u8: np.ndarray,
    *,
    y_flare: float = 0.025,
    y_mesopic: float = 0.020,
) -> np.ndarray:
    """Pointwise IEC-flare + Hunt-mesopic CIE L*a*b* from `[0..255]` sRGB (uint8 or float)."""
    arr = np.asarray(rgb_u8)
    if arr.dtype == np.uint8:
        lin_raw = _SRGB_LUT_F32[arr]
    else:
        c = np.clip(arr.astype(np.float32) * (1.0 / 255.0), 0.0, 1.0)
        lin_raw = np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4)).astype(np.float32)
    return _linear_to_mesopic_cielab_f32(lin_raw, y_flare=y_flare, y_mesopic=y_mesopic)


def rgb_to_mesopic_cielab_scalar(
    r8: float,
    g8: float,
    b8: float,
    y_flare: float = 0.025,
    y_mesopic: float = 0.020,
) -> tuple[float, float, float]:
    """Zero-overhead pure-`math` scalar IEC-flare + Hunt-mesopic CIE L*a*b*."""
    inv255 = 1.0 / 255.0
    one_m = 1.0 - y_flare

    c = r8 * inv255
    c = 0.0 if c < 0.0 else (1.0 if c > 1.0 else c)
    r0 = c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    c = g8 * inv255
    c = 0.0 if c < 0.0 else (1.0 if c > 1.0 else c)
    g0 = c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    c = b8 * inv255
    c = 0.0 if c < 0.0 else (1.0 if c > 1.0 else c)
    b0 = c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    y_raw = 0.2126729 * r0 + 0.7151522 * g0 + 0.0721750 * b0
    s_meso = (y_raw / (y_raw + y_mesopic)) if y_mesopic > 0.0 else 1.0

    rl = r0 * one_m + y_flare
    gl = g0 * one_m + y_flare
    bl = b0 * one_m + y_flare

    X = (0.4124564 * rl + 0.3575761 * gl + 0.1804375 * bl) / 0.95047
    Y = 0.2126729 * rl + 0.7151522 * gl + 0.0721750 * bl
    Z = (0.0193339 * rl + 0.1191920 * gl + 0.9503041 * bl) / 1.08883

    fx = X ** (1.0 / 3.0) if X > _LAB_EPS else (_LAB_KAP * X + 16.0) / 116.0
    fy = Y ** (1.0 / 3.0) if Y > _LAB_EPS else (_LAB_KAP * Y + 16.0) / 116.0
    fz = Z ** (1.0 / 3.0) if Z > _LAB_EPS else (_LAB_KAP * Z + 16.0) / 116.0
    return (
        116.0 * fy - 16.0,
        500.0 * (fx - fy) * s_meso,
        200.0 * (fy - fz) * s_meso,
    )


def ciede2000_scsf_sq_scalar(
    L1: float,
    a1: float,
    b1: float,
    L2: float,
    a2: float,
    b2: float,
    eta_L2: float = 1.0,
    eta_C2: float = 1.0,
) -> float:
    """Exact squared Spatial-CSF-weighted CIEDE2000 distance (`ΔE_S^2`).

    When `eta_L2 = eta_C2 = 1.0`, this is identically `ciede2000_scalar(...) ** 2`.
    When evaluating a narrow perturbation of effective 1x radius `r_eff`:
      - `eta_L2 = r_eff^2 / (r_eff^2 + sigma_L^2)` keeps high luminance acuity for thin hairlines.
      - `eta_C2 = r_eff^2 / (r_eff^2 + sigma_C^2)` naturally attenuates chromatic AA noise and
        micro-patch color scatter at normal viewing distance.
    """
    hypot = math.hypot
    sqrt = math.sqrt

    C1 = hypot(a1, b1)
    C2 = hypot(a2, b2)
    C_bar = 0.5 * (C1 + C2)
    C_bar2 = C_bar * C_bar
    C_bar7 = C_bar2 * C_bar2 * C_bar2 * C_bar
    G = 0.5 * (1.0 - sqrt(C_bar7 / (C_bar7 + _POW25_7)))

    a1p = (1.0 + G) * a1
    a2p = (1.0 + G) * a2
    C1p = hypot(a1p, b1)
    C2p = hypot(a2p, b2)

    h1p = 0.0 if (b1 == 0.0 and a1p == 0.0) else (math.atan2(b1, a1p) * _RAD2DEG) % 360.0
    h2p = 0.0 if (b2 == 0.0 and a2p == 0.0) else (math.atan2(b2, a2p) * _RAD2DEG) % 360.0

    dLp = L2 - L1
    dCp = C2p - C1p
    Cprod = C1p * C2p
    if Cprod == 0.0:
        dhp = 0.0
        hbp = h1p + h2p
    else:
        raw = h2p - h1p
        if abs(raw) <= 180.0:
            dhp = raw
            hbp = 0.5 * (h1p + h2p)
        else:
            dhp = raw - 360.0 if raw > 180.0 else raw + 360.0
            hsum = h1p + h2p
            hbp = 0.5 * (hsum + 360.0) if hsum < 360.0 else 0.5 * (hsum - 360.0)
    dHp = 2.0 * sqrt(Cprod) * math.sin(0.5 * dhp * _DEG2RAD)

    Lbp = 0.5 * (L1 + L2)
    Cbp = 0.5 * (C1p + C2p)
    T = (
        1.0
        - 0.17 * math.cos((hbp - 30.0) * _DEG2RAD)
        + 0.24 * math.cos((2.0 * hbp) * _DEG2RAD)
        + 0.32 * math.cos((3.0 * hbp + 6.0) * _DEG2RAD)
        - 0.20 * math.cos((4.0 * hbp - 63.0) * _DEG2RAD)
    )
    dt = (hbp - 275.0) * 0.04
    dtheta = 30.0 * math.exp(-(dt * dt))
    Cbp2 = Cbp * Cbp
    Cbp7 = Cbp2 * Cbp2 * Cbp2 * Cbp
    RC = 2.0 * sqrt(Cbp7 / (Cbp7 + _POW25_7))

    L50 = Lbp - 50.0
    SL = 1.0 + (0.015 * L50 * L50) / sqrt(20.0 + L50 * L50)
    SC = 1.0 + 0.045 * Cbp
    SH = 1.0 + 0.015 * Cbp * T
    RT = -math.sin(2.0 * dtheta * _DEG2RAD) * RC

    tL = dLp / SL
    tC = dCp / SC
    tH = dHp / SH
    lum_sq = tL * tL
    chr_sq = tC * tC + tH * tH + RT * tC * tH
    if chr_sq < 0.0:
        chr_sq = 0.0
    return eta_L2 * lum_sq + eta_C2 * chr_sq


def image_to_scielab(
    rgb_u8: np.ndarray,
    *,
    scale_factor: float = 1.0,
    y_flare: float = 0.025,
    y_mesopic: float = 0.020,
    sigma_opt_1x: float = 0.30,
    sigma_L_1x: float = 0.25,
    sigma_a_1x: float = 0.90,
    sigma_b_1x: float = 1.25,
) -> np.ndarray:
    """Transform an sRGB uint8 image into viewing-distance iCAM06/S-CIELAB `(H, W, 3)` float32."""
    sf = float(scale_factor)
    lin_raw = _SRGB_LUT_F32[rgb_u8]

    # 1. Non-negative optical PSF in linear light (eye lens blur, identical across R/G/B)
    sig_opt = float(sigma_opt_1x) * sf
    if sig_opt >= 0.20:
        lin_raw = cv2.GaussianBlur(lin_raw, (0, 0), sig_opt, borderType=cv2.BORDER_REPLICATE)

    # 2. IEC ambient screen flare + CIE L*a*b* cone compression + Hunt mesopic dark adaptation
    lab = _linear_to_mesopic_cielab_f32(lin_raw, y_flare=y_flare, y_mesopic=y_mesopic)

    # 3. Post-receptoral opponent spatial CSF filtering (sharp luminance, wider red-green & blue-yellow)
    for ch, sig in enumerate((sigma_L_1x * sf, sigma_a_1x * sf, sigma_b_1x * sf)):
        if sig >= 0.20:
            lab[:, :, ch] = cv2.GaussianBlur(lab[:, :, ch], (0, 0), float(sig), borderType=cv2.BORDER_REPLICATE)
    return lab


def eval_scielab_metrics_1x(
    gt_u8_1x: np.ndarray,
    pred_u8_1x: np.ndarray,
    *,
    y_flare: float = 0.025,
    y_mesopic: float = 0.020,
) -> dict[str, float]:
    """Compute objective human viewing-distance perceptual metrics between 1x GT and rendered SVG.

    Returns:
      - `psnr`: standard 1x sRGB PSNR (dB)
      - `scielab_mean`: mean viewing-distance S-CIELAB ΔE00 (lower = closer to human perception)
      - `scielab_p95`: 95th-percentile S-CIELAB ΔE00 (catches localized lost thin lines / bad rims)
      - `scielab_pct_gt5`: % of pixels with S-CIELAB ΔE00 > 5.0 (clearly visible errors)
    """
    mse = float(np.mean((gt_u8_1x.astype(np.float32) - pred_u8_1x.astype(np.float32)) ** 2))
    psnr = 10.0 * float(np.log10((255.0 ** 2) / max(mse, 1e-6)))

    s_gt = image_to_scielab(gt_u8_1x, scale_factor=1.0, y_flare=y_flare, y_mesopic=y_mesopic)
    s_pr = image_to_scielab(pred_u8_1x, scale_factor=1.0, y_flare=y_flare, y_mesopic=y_mesopic)
    de = ciede2000_pairs(s_gt, s_pr)

    return {
        "psnr": psnr,
        "scielab_mean": float(np.mean(de)),
        "scielab_p95": float(np.percentile(de, 95.0)),
        "scielab_pct_gt5": float(100.0 * np.mean(de > 5.0)),
    }
