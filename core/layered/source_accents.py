"""Protect coherent pale colour accents from heatmap-only seam pruning."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import find_objects


def source_colour_accent_ids(
    labels: np.ndarray,
    source_lab: np.ndarray,
    region_labs: np.ndarray,
    areas: np.ndarray,
    neighbours: dict[int, list[int]],
    *,
    objects=None,
    source_scale: float = 2.0,
) -> set[int]:
    """Identify small, source-supported chromatic accents in a pale material.

    The region must be compact, smaller than a neighbouring pale material, and
    have coherent source pixels that prefer its own colour. Luminance-only spots
    and diffuse colour noise do not qualify. No semantic part or image name is used.
    """
    objects = find_objects(labels) if objects is None else objects
    minimum_area = 16.0 * source_scale * source_scale
    weights = np.array([1.0, 2.2, 2.2], dtype=np.float32)
    protected: set[int] = set()
    for cid, adjacent in neighbours.items():
        own = region_labs[cid]
        if areas[cid] < minimum_area or own[0] < 0.75:
            continue
        sl = objects[cid - 1]
        if sl is None:
            continue
        mask = labels[sl] == cid
        if float(mask.mean()) < 0.25:
            continue
        candidates = [nb for nb in adjacent
                      if region_labs[nb, 0] >= 0.75 and areas[cid] <= 0.45 * areas[nb]]
        if not candidates:
            continue
        pixels = source_lab[sl][mask]
        own_distance = np.linalg.norm((pixels - own) * weights, axis=1)
        for nb in sorted(candidates, key=lambda item: -areas[item]):
            other = region_labs[nb]
            difference = own - other
            chromatic = float(np.hypot(difference[1], difference[2]))
            distance = float(np.linalg.norm(difference * weights))
            if chromatic < 0.009 or not 0.028 <= distance <= 0.14:
                continue
            other_distance = np.linalg.norm((pixels - other) * weights, axis=1)
            coherent = own_distance <= min(0.025, 0.45 * distance)
            favours_own = own_distance + 0.25 * distance < other_distance
            if float(np.mean(coherent & favours_own)) >= 0.75:
                protected.add(cid)
                break
    return protected
