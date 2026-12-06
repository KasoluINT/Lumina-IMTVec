"""Shared Dataclasses & Low-Level 2D Topology Utilities (`core/layered/__init__.py`)."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

import numpy as np

from ..bezier import BezierPath


def oklab_dist_w(lab_a: np.ndarray, lab_b: np.ndarray, chroma_weight: float = 2.0) -> np.ndarray | float:
    """Vectorized chroma-weighted OKLab distance supporting both `(3,)` scalars and `(..., 3)` arrays."""
    diff = np.asarray(lab_a, dtype=np.float32) - np.asarray(lab_b, dtype=np.float32)
    w = float(chroma_weight)
    res = np.sqrt(diff[..., 0] ** 2 + (w * diff[..., 1]) ** 2 + (w * diff[..., 2]) ** 2)
    return float(res) if res.ndim == 0 else res


@dataclass
class LayeredShapeRecord:
    shape_id: str
    layer: str              # "color" | "ink"
    fill_hex: str
    outer_path: BezierPath
    hole_paths: list[BezierPath]
    area_px: float

    @property
    def uses_evenodd(self) -> bool:
        return len(self.hole_paths) > 0

    def to_svg_d(self) -> str:
        parts = [self.outer_path.to_svg_d()]
        for hp in self.hole_paths:
            parts.append(hp.to_svg_d())
        return " ".join(parts)


@dataclass
class LayeredVectorResult:
    width: int
    height: int
    background_hex: str
    svg_text: str
    shapes: list[LayeredShapeRecord]
    color_shape_count: int
    ink_shape_count: int
    ink_anchor_hex: str
    metrics: dict[str, float | int | str]


def _shoelace_area(pts: np.ndarray) -> float:
    if len(pts) < 3:
        return 0.0
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _signed_area_pts(pts: np.ndarray) -> float:
    if len(pts) < 3:
        return 0.0
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _point_in_ring(pt: np.ndarray, ring: np.ndarray) -> bool:
    """Exact float64 ray-casting point-in-polygon test (immune to float32 boundary quantization)."""
    px, py = float(pt[0]), float(pt[1])
    x = ring[:, 0]
    y = ring[:, 1]
    x2 = np.roll(x, -1)
    y2 = np.roll(y, -1)
    cond = ((y > py) != (y2 > py)) & (px < (x2 - x) * (py - y) / np.where(np.abs(y2 - y) > 1e-15, y2 - y, 1e-15) + x)
    return bool(int(np.count_nonzero(cond)) & 1)


def _bridge_diagonal_4conn(mask: np.ndarray, guide: np.ndarray) -> np.ndarray:
    """Turn 8-connected diagonal 1-px steps into watertight 4-connected walls."""
    out = mask.copy()
    d1 = out[:-1, :-1] & out[1:, 1:] & (~out[1:, :-1]) & (~out[:-1, 1:])
    ys1, xs1 = np.where(d1)
    if len(ys1):
        pick_a = guide[ys1 + 1, xs1] >= guide[ys1, xs1 + 1]
        out[ys1[pick_a] + 1, xs1[pick_a]] = True
        out[ys1[~pick_a], xs1[~pick_a] + 1] = True

    d2 = out[1:, :-1] & out[:-1, 1:] & (~out[:-1, :-1]) & (~out[1:, 1:])
    ys2, xs2 = np.where(d2)
    if len(ys2):
        pick_a = guide[ys2, xs2] >= guide[ys2 + 1, xs2 + 1]
        out[ys2[pick_a], xs2[pick_a]] = True
        out[ys2[~pick_a] + 1, xs2[~pick_a] + 1] = True
    return out


def _trace_skel_tangent(skel: np.ndarray, sy: int, sx: int, max_steps: int = 8) -> tuple[float, float] | None:
    h, w = skel.shape
    curr = (sy, sx)
    prev = None
    path = [curr]
    for _ in range(max_steps):
        cy, cx = curr
        nbrs = []
        for dy in (-1, 0, 1):
            ny = cy + dy
            if ny < 0 or ny >= h:
                continue
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                nx = cx + dx
                if 0 <= nx < w and skel[ny, nx] and (ny, nx) != prev:
                    nbrs.append((ny, nx))
        if len(nbrs) != 1:
            break
        prev = curr
        curr = nbrs[0]
        path.append(curr)
    if len(path) < 3:
        return None
    ty, tx = path[-1]
    vy, vx = float(sy - ty), float(sx - tx)
    nrm = float(math.hypot(vy, vx))
    return (vy / nrm, vx / nrm) if nrm > 1e-4 else None


def _bfs_near_skel(skel: np.ndarray, sy: int, sx: int, max_depth: int = 18) -> set[tuple[int, int]]:
    h, w = skel.shape
    visited = {(sy, sx): 0}
    q = deque([(sy, sx, 0)])
    while q:
        cy, cx, d = q.popleft()
        if d >= max_depth:
            continue
        nd = d + 1
        for dy in (-1, 0, 1):
            ny = cy + dy
            if ny < 0 or ny >= h:
                continue
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                nx = cx + dx
                if 0 <= nx < w and skel[ny, nx] and (ny, nx) not in visited:
                    visited[(ny, nx)] = nd
                    q.append((ny, nx, nd))
    return set(visited.keys())


def _union_find_merge_2x(
    labels_map: np.ndarray,
    lab_colors: np.ndarray,
    mask_valid: np.ndarray,
    *,
    dE_always: float,
    area_sm: int,
    dE_sm: float,
    area_tiny: int,
    dE_tiny: float,
    min_tiny_abs: int = 0,
    chroma_weight: float = 2.0,
) -> np.ndarray:
    areas = np.bincount(labels_map.ravel())
    pairs_list = []
    for dh, dw in ((0, 1), (1, 0)):
        a = labels_map[:-1 if dh else None, :-1 if dw else None]
        b = labels_map[1 if dh else 0 :, 1 if dw else 0 :]
        diff = (a != b) & (a > 0) & (b > 0)
        if np.any(diff):
            pa, pb = a[diff], b[diff]
            lo, hi = np.minimum(pa, pb), np.maximum(pa, pb)
            pairs_list.append((lo.astype(np.int64) << 32) | hi.astype(np.int64))
    if not pairs_list:
        return labels_map

    all_edges = np.unique(np.concatenate(pairs_list))
    ea = (all_edges >> 32).astype(np.int32)
    eb = (all_edges & 0xFFFFFFFF).astype(np.int32)
    dE = oklab_dist_w(lab_colors[ea], lab_colors[eb], chroma_weight=chroma_weight)

    parent = np.arange(len(areas), dtype=np.int32)

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    area_cur = areas.copy()
    for idx in np.argsort(dE):
        u, v, de_val = int(ea[idx]), int(eb[idx]), float(dE[idx])
        ru, rv = _find(u), _find(v)
        if ru == rv:
            continue
        min_a = min(int(area_cur[ru]), int(area_cur[rv]))
        if (
            (de_val < dE_always)
            or (min_a < min_tiny_abs)
            or (min_a < area_sm and de_val < dE_sm)
            or (min_a < area_tiny and de_val < dE_tiny)
        ):
            if area_cur[ru] < area_cur[rv]:
                ru, rv = rv, ru
            parent[rv] = ru
            area_cur[ru] += area_cur[rv]

    for i in range(1, len(parent)):
        parent[i] = _find(i)
    return np.where(mask_valid, parent[labels_map], 0)


__all__ = [
    "LayeredShapeRecord",
    "LayeredVectorResult",
    "_bfs_near_skel",
    "_bridge_diagonal_4conn",
    "_point_in_ring",
    "_shoelace_area",
    "_signed_area_pts",
    "_trace_skel_tangent",
    "_union_find_merge_2x",
    "oklab_dist_w",
]
