"""Source-image evidence for separating drawn ink from material colour boundaries.

The neural boundary heads also respond to unoutlined print, shading and highlights.
An ink candidate therefore needs a dark source core or a two-sided luminance valley.
Colour recovery separately requires source evidence before promoting a tone to black.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..cavity_color import _unmix_or_unify_ink_color


def source_dark_line_support(
    lab: np.ndarray,
    tx: np.ndarray,
    ty: np.ndarray,
    half_width: np.ndarray,
    *,
    source_scale: float = 2.0,
) -> np.ndarray:
    """Return source-supported dark ink, including a narrow antialiasing collar.

    A monotone colour step has a dark side but no two-sided dark valley. Bright
    strokes on dark material are handled separately by the existing light-ink field.
    Sampling radii are expressed in source pixels, independently of working scale.
    """
    lightness = np.asarray(lab[:, :, 0], dtype=np.float32)
    height, width = lightness.shape
    yy, xx = np.mgrid[:height, :width].astype(np.float32)
    tx = cv2.resize(tx, (width, height), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    ty = cv2.resize(ty, (width, height), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    norm = np.maximum(np.hypot(tx, ty), 1e-6)
    nx, ny = -ty / norm, tx / norm
    half_width = cv2.resize(half_width, (width, height), interpolation=cv2.INTER_LINEAR)

    radius = max(1, int(round(0.65 * source_scale)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    dark = cv2.dilate((lightness <= 0.32).astype(np.uint8), kernel) > 0
    valley = np.zeros((height, width), dtype=bool)
    best_contrast = np.zeros((height, width), dtype=np.float32)
    radii = (
        source_scale, 2 * source_scale, 4 * source_scale,
        np.clip((half_width + 0.8) * source_scale, 1.5 * source_scale, 12 * source_scale),
    )
    for distance in radii:
        plus = cv2.remap(lightness, xx + nx * distance, yy + ny * distance,
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) - lightness
        minus = cv2.remap(lightness, xx - nx * distance, yy - ny * distance,
                          cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) - lightness
        low, high = np.minimum(plus, minus), np.maximum(plus, minus)
        best_contrast = np.maximum(best_contrast, low)
        valley |= (low >= 0.020) & (low >= 0.15 * np.maximum(high, 0.001))

    allowed = dark | valley
    collar = cv2.dilate(allowed.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return allowed | (collar & (best_contrast >= 0.008))


def recover_source_ink_colour(
    trough_rgb: np.ndarray,
    bg_rgb: np.ndarray,
    anchor_rgb: np.ndarray,
    anchor_lin: np.ndarray,
    anchor_lab: np.ndarray,
    core_lab: np.ndarray,
) -> np.ndarray:
    """Preserve a grey/coloured source tone unless its core supports black ink.

    A blue-grey material against a pale neighbour can lie close to the same blend
    ray as antialiased black. Ray agreement alone cannot establish black ink.
    """
    native_dark = len(core_lab) > 0 and float(np.mean(core_lab[:, 0] <= 0.32)) >= 0.10
    if not native_dark:
        return trough_rgb.copy()
    return _unmix_or_unify_ink_color(trough_rgb, bg_rgb, anchor_rgb, anchor_lin, anchor_lab)
