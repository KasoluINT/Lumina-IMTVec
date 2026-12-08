"""Pure sRGB <-> OKLab / CIE-toe perceptual OKLab color-space utilities (zero legacy dependencies)."""
from __future__ import annotations

import numpy as np

_CIE_DELTA = 6.0 / 29.0
_CIE_DELTA3 = _CIE_DELTA ** 3          # 0.00885645...
_CIE_SLOPE = 1.0 / (3.0 * _CIE_DELTA * _CIE_DELTA)  # 7.787037...
_CIE_OFFSET = 4.0 / 29.0               # 0.137931...
_CIE_NORM = 1.0 / (1.0 - _CIE_OFFSET)  # 1.16


def _toe_cbrt(t: np.ndarray) -> np.ndarray:
    """C1-smooth cube root with CIE 1976 linear toe near 0 -> eliminates the OKLab
    singularity at RGB(0..8) where 1/255 jumps 6.7% and creates fake near-black colors."""
    t_pos = np.maximum(t, 0.0)
    raw = np.where(t_pos > _CIE_DELTA3, np.cbrt(t_pos), _CIE_SLOPE * t_pos + _CIE_OFFSET)
    return (raw - _CIE_OFFSET) * _CIE_NORM


def srgb_to_linear(rgb_u8: np.ndarray) -> np.ndarray:
    c = rgb_u8.astype(np.float32) * (1.0 / 255.0)
    return np.where(c <= 0.04045, c / 12.92, np.power(np.maximum((c + 0.055) / 1.055, 0.0), 2.4)).astype(np.float32)


def srgb_to_oklab(rgb_u8: np.ndarray) -> np.ndarray:
    """Convert uint8 sRGB (..., 3) -> float32 OKLab (..., 3)."""
    lin = srgb_to_linear(rgb_u8)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    l = np.cbrt(np.maximum(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b, 0.0))
    m = np.cbrt(np.maximum(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b, 0.0))
    s = np.cbrt(np.maximum(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b, 0.0))
    L = 0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s
    a = 1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s
    b_ch = 0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s
    return np.stack([L, a, b_ch], axis=-1).astype(np.float32)


def srgb_to_toe_oklab(rgb_u8: np.ndarray) -> np.ndarray:
    """Convert uint8 sRGB (..., 3) -> float32 CIE-toe OKLab (..., 3) for perceptual distance.

    Preserves OKLab's hue uniformity across the entire gamut while eliminating the infinite
    derivative at pure black so RGB(0..7) JPEG/Real-CUGAN noise stays within dE < 0.02 of #000000.
    """
    lin = srgb_to_linear(rgb_u8)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    l = _toe_cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b)
    m = _toe_cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b)
    s = _toe_cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b)
    L = 0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s
    a = 1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s
    b_ch = 0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s
    return np.stack([L, a, b_ch], axis=-1).astype(np.float32)


def oklab_to_srgb_u8(lab: np.ndarray) -> np.ndarray:
    """Convert float OKLab (..., 3) -> uint8 sRGB (..., 3)."""
    L = lab[..., 0].astype(np.float32)
    a = lab[..., 1].astype(np.float32)
    b = lab[..., 2].astype(np.float32)
    l_ = L + 0.3963377774 * a + 0.2158037573 * b
    m_ = L - 0.1055613458 * a - 0.0638541728 * b
    s_ = L - 0.0894841775 * a - 1.2914855480 * b
    l = l_ * l_ * l_
    m = m_ * m_ * m_
    s = s_ * s_ * s_
    r = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s
    g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s
    b_lin = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
    lin = np.clip(np.stack([r, g, b_lin], axis=-1), 0.0, 1.0)
    srgb = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(np.maximum(lin, 0.0), 1.0 / 2.4) - 0.055)
    return np.clip(np.rint(srgb * 255.0), 0, 255).astype(np.uint8)
