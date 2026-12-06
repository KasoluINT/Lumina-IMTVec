"""Pure NumPy cubic Bézier, arc/circle/ellipse fitting, C0 corner detection, and variable-width envelope math.

Retained & extended from Schneider (1990) Newton-reparameterized cubic Bézier fitting:
  - Strictly compact SVG commands (`M`, `C`, `L`, `A`, `Z`) — zero dense polyline `L` spam.
  - Exact C0 sharp corner preservation (polygons, stars, zigzags stay crisp single-M paths).
  - G1-continuous seam tangents on smooth closed loops (circles, ellipses, closed waves).
  - Co-registered variable-width cubic Bézier ribbon envelope generation from `(centerline, w_left, w_right)`.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re

import numpy as np
from scipy.signal import find_peaks


def unit(v: np.ndarray) -> np.ndarray:
    """Return unit-length 2D vector, or [1, 0] if degenerate."""
    norm = float(np.hypot(v[0], v[1]))
    return v / norm if norm > 1e-12 else np.array([1.0, 0.0], dtype=float)


def fmt_coord(v: float) -> str:
    """Compact SVG coordinate formatter (0.01 px precision, strips trailing zeros)."""
    s = f"{v:.2f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return "0" if s == "-0" else s


def fmt_pt(pt: np.ndarray | tuple[float, float]) -> str:
    return f"{fmt_coord(float(pt[0]))},{fmt_coord(float(pt[1]))}"


def chord_lengths(pts: np.ndarray) -> np.ndarray:
    """Cumulative Euclidean arc-length array starting at 0.0 for `(N, 2)` points."""
    if len(pts) <= 1:
        return np.zeros(len(pts), dtype=float)
    diffs = np.diff(pts, axis=0)
    return np.concatenate(([0.0], np.cumsum(np.hypot(diffs[:, 0], diffs[:, 1]))))


def _chord_params(pts: np.ndarray) -> np.ndarray:
    cum = chord_lengths(pts)
    total = float(cum[-1])
    return cum / total if total > 0.0 else np.linspace(0.0, 1.0, len(pts))


def eval_cubic(ctrl: np.ndarray, u: np.ndarray) -> np.ndarray:
    t = u[:, None]
    mt = 1.0 - t
    return (
        (mt ** 3) * ctrl[0]
        + 3.0 * (mt ** 2) * t * ctrl[1]
        + 3.0 * mt * (t ** 2) * ctrl[2]
        + (t ** 3) * ctrl[3]
    )


def eval_cubic_d1(ctrl: np.ndarray, u: np.ndarray) -> np.ndarray:
    t = u[:, None]
    mt = 1.0 - t
    return (
        3.0 * (mt ** 2) * (ctrl[1] - ctrl[0])
        + 6.0 * mt * t * (ctrl[2] - ctrl[1])
        + 3.0 * (t ** 2) * (ctrl[3] - ctrl[2])
    )


def eval_cubic_d2(ctrl: np.ndarray, u: np.ndarray) -> np.ndarray:
    t = u[:, None]
    mt = 1.0 - t
    return 6.0 * mt * (ctrl[2] - 2.0 * ctrl[1] + ctrl[0]) + 6.0 * t * (ctrl[3] - 2.0 * ctrl[2] + ctrl[1])


def _fit_one(pts: np.ndarray, u: np.ndarray, t1: np.ndarray, t2: np.ndarray) -> np.ndarray:
    """Least-squares single cubic Bézier matching endpoint tangents `t1` (inward from p0), `t2` (inward from p3)."""
    mt = 1.0 - u
    a1 = np.outer(3.0 * (mt ** 2) * u, t1)
    a2 = np.outer(3.0 * mt * (u ** 2), t2)
    c00 = float((a1 * a1).sum())
    c01 = float((a1 * a2).sum())
    c11 = float((a2 * a2).sum())

    b0 = (mt ** 3) + 3.0 * (mt ** 2) * u
    b1 = 3.0 * mt * (u ** 2) + (u ** 3)
    rhs = pts - np.outer(b0, pts[0]) - np.outer(b1, pts[-1])
    x0 = float((a1 * rhs).sum())
    x1 = float((a2 * rhs).sum())

    det = c00 * c11 - c01 * c01
    chord = float(np.hypot(*(pts[-1] - pts[0])))
    if abs(det) > 1e-12:
        al1 = (x0 * c11 - x1 * c01) / det
        al2 = (c00 * x1 - c01 * x0) / det
    else:
        al1 = al2 = chord / 3.0

    if al1 < 1e-6 * chord or al2 < 1e-6 * chord or al1 > 3.0 * chord or al2 > 3.0 * chord:
        al1 = al2 = chord / 3.0
    return np.array([pts[0], pts[0] + t1 * al1, pts[-1] + t2 * al2, pts[-1]], dtype=float)


def _max_err(pts: np.ndarray, ctrl: np.ndarray, u: np.ndarray) -> tuple[float, int]:
    diff = eval_cubic(ctrl, u) - pts
    dist = np.hypot(diff[:, 0], diff[:, 1])
    idx = int(dist.argmax())
    return float(dist[idx]), idx


def _newton_reparam(pts: np.ndarray, ctrl: np.ndarray, u: np.ndarray) -> np.ndarray:
    q = eval_cubic(ctrl, u) - pts
    d1 = eval_cubic_d1(ctrl, u)
    d2 = eval_cubic_d2(ctrl, u)
    num = (q * d1).sum(axis=1)
    den = (d1 * d1).sum(axis=1) + (q * d2).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        u_next = np.where(np.abs(den) > 1e-12, u - num / den, u)
    return np.clip(u_next, 0.0, 1.0)


def fit_cubic(pts: np.ndarray, t1: np.ndarray, t2: np.ndarray, tol: float, depth: int = 0) -> list[np.ndarray]:
    """Recursively fit an `(N, 2)` point sequence with cubic Béziers `(4, 2)` within `tol`."""
    if len(pts) <= 2 or depth > 12:
        step = float(np.hypot(*(pts[-1] - pts[0]))) / 3.0
        return [np.array([pts[0], pts[0] + t1 * step, pts[-1] + t2 * step, pts[-1]], dtype=float)]

    u = _chord_params(pts)
    ctrl = _fit_one(pts, u, t1, t2)
    err, split = _max_err(pts, ctrl, u)
    if err <= tol:
        return [ctrl]

    if err <= tol * 4.5:
        for _ in range(5):
            u = _newton_reparam(pts, ctrl, u)
            ctrl = _fit_one(pts, u, t1, t2)
            err, split = _max_err(pts, ctrl, u)
            if err <= tol:
                return [ctrl]

    split = min(max(split, 1), len(pts) - 2)
    # Tangent at split point estimated symmetrically over a small local arc window
    lo = max(0, split - 2)
    hi = min(len(pts) - 1, split + 2)
    tc = unit(pts[lo] - pts[hi])
    return fit_cubic(pts[: split + 1], t1, tc, tol, depth + 1) + fit_cubic(
        pts[split:], -tc, t2, tol, depth + 1
    )


def fit_circle_kasa(pts: np.ndarray) -> tuple[float, float, float] | None:
    """Kasa algebraic least-squares circle fit returning `(cx, cy, r)` or None."""
    if len(pts) < 5:
        return None
    a_mat = np.c_[2.0 * pts[:, 0], 2.0 * pts[:, 1], np.ones(len(pts))]
    b_vec = (pts ** 2).sum(axis=1)
    try:
        sol, *_ = np.linalg.lstsq(a_mat, b_vec, rcond=None)
    except np.linalg.LinAlgError:
        return None
    cx, cy, c_val = float(sol[0]), float(sol[1]), float(sol[2])
    r2 = c_val + cx * cx + cy * cy
    if not np.isfinite(r2) or r2 <= 1e-6:
        return None
    return cx, cy, float(np.sqrt(r2))


def circle_to_four_cubics(cx: float, cy: float, rx: float, ry: float | None = None,
                          rot_rad: float = 0.0, ccw: bool = True) -> list[np.ndarray]:
    """Exact 4-quadrant kappa=0.5522847498 cubic Bézier representation of a circle/ellipse."""
    if ry is None:
        ry = rx
    k = 4.0 * (math.sqrt(2.0) - 1.0) / 3.0
    quads_ccw = [
        np.array([[rx, 0.0], [rx, k * ry], [k * rx, ry], [0.0, ry]]),
        np.array([[0.0, ry], [-k * rx, ry], [-rx, k * ry], [-rx, 0.0]]),
        np.array([[-rx, 0.0], [-rx, -k * ry], [-k * rx, -ry], [0.0, -ry]]),
        np.array([[0.0, -ry], [k * rx, -ry], [rx, -k * ry], [rx, 0.0]]),
    ]
    if not ccw:
        quads_ccw = [q[::-1].copy() for q in reversed(quads_ccw)]
    cs, sn = math.cos(rot_rad), math.sin(rot_rad)
    rot = np.array([[cs, -sn], [sn, cs]], dtype=float)
    center = np.array([cx, cy], dtype=float)
    return [q @ rot.T + center for q in quads_ccw]


def fit_closed_circle_or_ellipse(pts: np.ndarray, tol: float = 0.35) -> list[np.ndarray] | None:
    """If closed `pts` lies on a circle or ellipse within `tol`, return exact 4-segment cubic Béziers."""
    work = pts[:-1] if len(pts) > 4 and np.allclose(pts[0], pts[-1], atol=1e-3) else pts
    if len(work) < 12:
        return None
    # Signed shoelace area for winding orientation
    x, y = work[:, 0], work[:, 1]
    area2 = float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    ccw = area2 > 0.0

    # 1. Try circle first (with junction-bridge outlier tolerance if >=85% of loop is circular)
    circ = fit_circle_kasa(work)
    if circ is not None:
        cx, cy, r = circ
        if 1.5 <= r <= 3000.0:
            dx, dy = x - cx, y - cy
            abs_dev = np.abs(np.hypot(dx, dy) - r)
            p85_dev = float(np.percentile(abs_dev, 85))
            max_dev = float(abs_dev.max())
            if p85_dev <= tol and max_dev <= max(tol, 1.35):
                inliers = abs_dev <= max(p85_dev, 0.25) + 1e-4
                if int(np.sum(inliers)) >= 12:
                    ref_circ = fit_circle_kasa(work[inliers])
                    if ref_circ is not None:
                        cx, cy, r = ref_circ
                        dx, dy = x - cx, y - cy
                ang = np.arctan2(dy, dx)
                quads = ((ang >= 0.0).astype(int) * 2) + ((dx >= 0.0).astype(int))
                if len(np.unique(quads)) == 4 and abs(area2) >= 0.82 * 2.0 * math.pi * r * r:
                    return circle_to_four_cubics(cx, cy, r, r, 0.0, ccw=ccw)

    # 2. Try rotated ellipse via uniform-arclength resampled PCA
    s = chord_lengths(np.vstack([work, work[0]]))
    if s[-1] < 8.0:
        return None
    u_uni = np.linspace(0.0, s[-1], 128, endpoint=False)
    uni_pts = np.column_stack([
        np.interp(u_uni, s, np.r_[x, x[0]]),
        np.interp(u_uni, s, np.r_[y, y[0]]),
    ])
    cx, cy = float(uni_pts[:, 0].mean()), float(uni_pts[:, 1].mean())
    rel = uni_pts - np.array([cx, cy])
    eigvals, eigvecs = np.linalg.eigh((rel.T @ rel) / len(uni_pts))
    u_maj = eigvecs[:, 1].copy()
    if u_maj[0] < -1e-9 or (abs(u_maj[0]) <= 1e-9 and u_maj[1] < 0.0):
        u_maj = -u_maj
    u_min = np.array([-u_maj[1], u_maj[0]], dtype=float)
    rx = float(np.sqrt(max(eigvals[1] * 2.0, 1e-6)))
    ry = float(np.sqrt(max(eigvals[0] * 2.0, 1e-6)))
    if ry < 1.5 or rx > 3000.0 or rx / ry > 8.0:
        return None
    rel_orig = work - np.array([cx, cy])
    p = rel_orig @ u_maj
    q = rel_orig @ u_min
    rad_err_vec = np.abs(np.hypot(p / rx, q / ry) - 1.0) * math.sqrt(rx * ry)
    if float(np.percentile(rad_err_vec, 85)) <= tol and float(rad_err_vec.max()) <= max(tol, 1.35) and abs(area2) >= 0.82 * 2.0 * math.pi * rx * ry:
        rot_rad = math.atan2(float(u_maj[1]), float(u_maj[0]))
        return circle_to_four_cubics(cx, cy, rx, ry, rot_rad, ccw=ccw)
    return None


def is_collinear_segment(pts: np.ndarray, line_tol: float = 0.16) -> bool:
    """Return True if all points in `pts` lie within `line_tol` of the chord `pts[0] -> pts[-1]`."""
    if len(pts) <= 2:
        return True
    chord = pts[-1] - pts[0]
    length = float(np.hypot(chord[0], chord[1]))
    if length < 1e-6:
        return float(np.max(np.hypot(*(pts - pts[0]).T))) <= line_tol
    normal = np.array([-chord[1] / length, chord[0] / length], dtype=float)
    perp = np.abs((pts - pts[0]) @ normal)
    # Also ensure monotonic forward progression (no fold-backs)
    proj = (pts - pts[0]) @ (chord / length)
    if float(np.min(np.diff(proj))) < -line_tol:
        return False
    return float(np.max(perp)) <= line_tol


def detect_c0_corners(
    pts: np.ndarray,
    closed: bool = False,
    min_turn_deg: float = 28.0,
    arm_px: float = 5.0,
) -> list[int]:
    """Detect true sharp C0 corner indices along `(N, 2)` polyline while ignoring smooth curves.

    Distinguishes true corners from high-curvature smooth bends by comparing short-arm secant
    turn angle against double-arm secant turn angle: at a true C0 corner, the turn angle stays
    nearly constant across scales (`turn_short / turn_long >= 0.72`), whereas on a smooth circle
    or wave, halving the arm halves the turn angle (`turn_short / turn_long ~ 0.50`).
    """
    work = pts[:-1] if (closed and len(pts) > 3 and np.allclose(pts[0], pts[-1], atol=1e-4)) else pts
    n = len(work)
    if n < 5:
        # Check explicit small-vertex polygon (e.g. exact 3-vertex triangle or 4-vertex rectangle)
        if n >= 3:
            corners = []
            rng_idx = range(n) if closed else range(1, n - 1)
            for i in rng_idx:
                p_prev = work[(i - 1) % n]
                p_curr = work[i]
                p_next = work[(i + 1) % n]
                v1 = unit(p_curr - p_prev)
                v2 = unit(p_next - p_curr)
                ang = math.degrees(math.acos(float(np.clip(v1 @ v2, -1.0, 1.0))))
                if ang >= min_turn_deg:
                    corners.append(i)
            return corners
        return []

    if closed:
        ext = np.vstack([work, work, work])
        s_ext = chord_lengths(ext)
        total_perim = float(chord_lengths(np.vstack([work, work[0]]))[-1])
        offset_n = n
    else:
        ext = work
        s_ext = chord_lengths(ext)
        total_perim = float(s_ext[-1])
        offset_n = 0

    if total_perim < 2.5 * arm_px:
        return []

    def _interp_xy(stations: np.ndarray) -> np.ndarray:
        return np.column_stack([
            np.interp(stations, s_ext, ext[:, 0]),
            np.interp(stations, s_ext, ext[:, 1]),
        ])

    idx_eval = np.arange(offset_n, offset_n + n) if closed else np.arange(n)
    s_center = s_ext[idx_eval]
    a_short = max(2.2, arm_px)
    a_long = max(4.4, 2.0 * arm_px)

    p0 = ext[idx_eval]
    p_l1, p_r1 = _interp_xy(s_center - a_short), _interp_xy(s_center + a_short)
    p_l2, p_r2 = _interp_xy(s_center - a_long), _interp_xy(s_center + a_long)

    v_in1 = p0 - p_l1
    v_out1 = p_r1 - p0
    n1 = np.maximum(np.hypot(v_in1[:, 0], v_in1[:, 1]) * np.hypot(v_out1[:, 0], v_out1[:, 1]), 1e-9)
    turn1 = np.degrees(np.arccos(np.clip((v_in1 * v_out1).sum(axis=1) / n1, -1.0, 1.0)))

    v_in2 = p0 - p_l2
    v_out2 = p_r2 - p0
    n2 = np.maximum(np.hypot(v_in2[:, 0], v_in2[:, 1]) * np.hypot(v_out2[:, 0], v_out2[:, 1]), 1e-9)
    turn2 = np.degrees(np.arccos(np.clip((v_in2 * v_out2).sum(axis=1) / n2, -1.0, 1.0)))

    # Scale-invariance ratio: sharp corner keeps >= 68% of its long-arm turn at half scale
    sharp_ratio = turn1 / np.maximum(turn2, 1.0)
    score = np.where((turn1 >= min_turn_deg) & (sharp_ratio >= 0.68), turn1, 0.0)
    if not closed:
        margin = s_ext < a_short
        margin |= (s_ext[-1] - s_ext) < a_short
        score[margin] = 0.0

    step_med = max(0.25, float(np.median(np.diff(s_center)))) if len(s_center) > 1 else 1.0
    min_dist = max(1, int(round(a_short * 1.15 / step_med)))

    if closed:
        score_3x = np.tile(score, 3)
        peaks_3x, _ = find_peaks(score_3x, height=min_turn_deg, distance=min_dist)
        corners = sorted({int(p - n) for p in peaks_3x if n <= p < 2 * n})
    else:
        peaks, _ = find_peaks(score, height=min_turn_deg, distance=min_dist)
        corners = [int(p) for p in peaks]
    return corners


@dataclass
class BezierSegment:
    kind: str         # "L", "Q", "C", or "A"
    ctrl: np.ndarray  # (2,2) for "L", (3,2) for "Q", (4,2) for "C" and "A" [p0, (rx,ry), (x_rot,sweep), p3]


class BezierPath:
    __slots__ = ("start", "closed", "_segments", "_kinds", "_ctrl")

    def __init__(
        self,
        start: np.ndarray,
        segments: list[BezierSegment] | None = None,
        closed: bool = True,
        *,
        _kinds: np.ndarray | None = None,
        _ctrl: np.ndarray | None = None,
    ) -> None:
        self.start = start
        self.closed = closed
        self._segments = segments
        self._kinds = _kinds
        self._ctrl = _ctrl

    @classmethod
    def from_arrays(cls, start: np.ndarray, kinds: np.ndarray, ctrl: np.ndarray, closed: bool = True) -> "BezierPath":
        """Construct a BezierPath directly from contiguous `(N,) uint8` kinds (`0=L,1=Q,2=C`) and `(N,4,2) float64` ctrl."""
        return cls(start=start, segments=None, closed=closed, _kinds=kinds, _ctrl=ctrl)

    @property
    def segments(self) -> list[BezierSegment]:
        if self._segments is None:
            segs: list[BezierSegment] = []
            if self._kinds is not None and self._ctrl is not None:
                k_arr = self._kinds
                c_arr = self._ctrl
                for i in range(len(k_arr)):
                    ki = int(k_arr[i])
                    if ki == 0:
                        segs.append(BezierSegment("L", c_arr[i, :2].copy()))
                    elif ki == 1:
                        segs.append(BezierSegment("Q", c_arr[i, :3].copy()))
                    elif ki == 3:
                        segs.append(BezierSegment("A", c_arr[i].copy()))
                    else:
                        segs.append(BezierSegment("C", c_arr[i].copy()))
            self._segments = segs
        return self._segments

    @segments.setter
    def segments(self, value: list[BezierSegment]) -> None:
        self._segments = value
        self._kinds = None
        self._ctrl = None

    def ensure_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """Return contiguous `(kinds uint8 [0=L,1=Q,2=C], ctrl float64 (N,4,2))`, packing lazily if needed."""
        if self._kinds is not None and self._ctrl is not None and self._segments is None:
            return self._kinds, self._ctrl
        segs = self.segments
        n = len(segs)
        kinds = np.empty((n,), dtype=np.uint8)
        ctrl = np.zeros((n, 4, 2), dtype=np.float64)
        for i, seg in enumerate(segs):
            if seg.kind == "L":
                kinds[i] = 0
                ctrl[i, :2] = seg.ctrl
            elif seg.kind == "Q":
                kinds[i] = 1
                ctrl[i, :3] = seg.ctrl
            elif seg.kind == "A":
                kinds[i] = 3
                ctrl[i] = seg.ctrl
            else:
                kinds[i] = 2
                ctrl[i] = seg.ctrl
        self._kinds = kinds
        self._ctrl = ctrl
        return kinds, ctrl

    def scale_inplace(self, s_vec: np.ndarray) -> None:
        self.start = self.start * s_vec
        if self._ctrl is not None and self._segments is None:
            if self._kinds is not None and np.any(self._kinds == 3):
                c = self._ctrl.copy()
                m_a = self._kinds == 3
                m_o = ~m_a
                if np.any(m_o):
                    c[m_o] = c[m_o] * s_vec
                c[m_a, 0] = c[m_a, 0] * s_vec
                c[m_a, 1] = c[m_a, 1] * np.abs(s_vec)
                c[m_a, 3] = c[m_a, 3] * s_vec
                self._ctrl = c
            else:
                self._ctrl = self._ctrl * s_vec
        else:
            for seg in self.segments:
                if seg.kind == "A":
                    seg.ctrl = seg.ctrl.copy()
                    seg.ctrl[0] = seg.ctrl[0] * s_vec
                    seg.ctrl[1] = seg.ctrl[1] * np.abs(s_vec)
                    seg.ctrl[3] = seg.ctrl[3] * s_vec
                else:
                    seg.ctrl = seg.ctrl * s_vec
            if self._ctrl is not None:
                self._kinds = None
                self._ctrl = None

    def bbox(self, pad: float = 0.5) -> tuple[float, float, float, float]:
        if self._kinds is not None and self._ctrl is not None and len(self._kinds) > 0 and self._segments is None:
            c = self._ctrl
            k = self._kinds
            xs = [float(self.start[0])]
            ys = [float(self.start[1])]
            # Endpoints & control points
            m_l = k == 0
            if np.any(m_l):
                xs.extend((float(c[m_l, :2, 0].min()), float(c[m_l, :2, 0].max())))
                ys.extend((float(c[m_l, :2, 1].min()), float(c[m_l, :2, 1].max())))
            m_q = k == 1
            if np.any(m_q):
                xs.extend((float(c[m_q, :3, 0].min()), float(c[m_q, :3, 0].max())))
                ys.extend((float(c[m_q, :3, 1].min()), float(c[m_q, :3, 1].max())))
            m_c = k == 2
            if np.any(m_c):
                xs.extend((float(c[m_c, :, 0].min()), float(c[m_c, :, 0].max())))
                ys.extend((float(c[m_c, :, 1].min()), float(c[m_c, :, 1].max())))
            m_a = k == 3
            if np.any(m_a):
                p0 = c[m_a, 0]
                p3 = c[m_a, 3]
                sag = 0.5 * np.hypot(p3[:, 0] - p0[:, 0], p3[:, 1] - p0[:, 1])
                xs.extend((float(np.minimum(p0[:, 0], p3[:, 0]).min() - sag.max()),
                           float(np.maximum(p0[:, 0], p3[:, 0]).max() + sag.max())))
                ys.extend((float(np.minimum(p0[:, 1], p3[:, 1]).min() - sag.max()),
                           float(np.maximum(p0[:, 1], p3[:, 1]).max() + sag.max())))
            return min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad
        pts = [self.start[None, :]] + [seg.ctrl for seg in self.segments]
        arr = np.vstack(pts)
        return float(arr[:, 0].min()) - pad, float(arr[:, 1].min()) - pad, float(arr[:, 0].max()) + pad, float(arr[:, 1].max()) + pad

    def to_svg_d(self) -> str:
        parts = [f"M{fmt_pt(self.start)}"]
        if self._kinds is not None and self._ctrl is not None and self._segments is None:
            k_arr = self._kinds
            c_arr = self._ctrl
            for i in range(len(k_arr)):
                ki = int(k_arr[i])
                c = c_arr[i]
                if ki == 0:
                    parts.append(f"L{fmt_pt(c[1])}")
                elif ki == 1:
                    parts.append(f"Q{fmt_pt(c[1])} {fmt_pt(c[2])}")
                elif ki == 3:
                    parts.append(f"A{fmt_coord(float(c[1, 0]))} {fmt_coord(float(c[1, 1]))} 0 0 {int(round(float(c[2, 1])))} {fmt_pt(c[3])}")
                else:
                    parts.append(f"C{fmt_pt(c[1])} {fmt_pt(c[2])} {fmt_pt(c[3])}")
        else:
            for seg in self.segments:
                c = seg.ctrl
                if seg.kind == "L":
                    parts.append(f"L{fmt_pt(c[1])}")
                elif seg.kind == "Q":
                    parts.append(f"Q{fmt_pt(c[1])} {fmt_pt(c[2])}")
                elif seg.kind == "A":
                    parts.append(f"A{fmt_coord(float(c[1, 0]))} {fmt_coord(float(c[1, 1]))} 0 0 {int(round(float(c[2, 1])))} {fmt_pt(c[3])}")
                else:
                    parts.append(f"C{fmt_pt(c[1])} {fmt_pt(c[2])} {fmt_pt(c[3])}")
        if self.closed:
            parts.append("Z")
        return "".join(parts)

    def sample(self, step: float = 0.5) -> np.ndarray:
        kinds, ctrl = self.ensure_arrays()
        if len(kinds) == 0:
            return self.start[None, :].copy()
        from .field_tracer_cpp import sample_mixed_path_cpp
        res = sample_mixed_path_cpp(kinds, ctrl, step=step)
        if self.closed and len(res) > 1 and not np.allclose(res[0], res[-1], atol=1e-5):
            res = np.vstack([res, res[0]])
        return res

    @property
    def num_commands(self) -> int:
        n_seg = len(self._kinds) if (self._kinds is not None and self._segments is None) else len(self.segments)
        return 1 + n_seg + (1 if self.closed else 0)


def _endpoint_tangent(pts: np.ndarray, start: bool, look_px: float = 4.0) -> np.ndarray:
    """Inward unit tangent for `fit_cubic` (`p0 -> interior` if `start=True`, `p_end -> interior` if `False`)."""
    seq = pts if start else pts[::-1]
    if len(seq) <= 2:
        return unit(seq[-1] - seq[0])
    s = chord_lengths(seq)
    look = min(max(1.5, look_px), 0.45 * float(s[-1]))
    idx = min(len(seq) - 1, max(1, int(np.searchsorted(s, look))))
    mid = max(1, idx // 2)
    return unit(0.65 * unit(seq[idx] - seq[0]) + 0.35 * unit(seq[mid] - seq[0]))


def _fit_smooth_span(pts: np.ndarray, tol: float = 0.22, line_tol: float = 0.14,
                     t1_override: np.ndarray | None = None,
                     t2_override: np.ndarray | None = None) -> list[BezierSegment]:
    if len(pts) < 2:
        return []
    if is_collinear_segment(pts, line_tol=line_tol) and t1_override is None and t2_override is None:
        return [BezierSegment("L", np.array([pts[0], pts[-1]], dtype=float))]
    t1 = t1_override if t1_override is not None else _endpoint_tangent(pts, True)
    t2 = t2_override if t2_override is not None else _endpoint_tangent(pts, False)
    cubics = fit_cubic(pts, t1, t2, tol=tol)
    return [BezierSegment("C", c) for c in cubics]


def fit_piecewise_bezier(
    pts: np.ndarray,
    closed: bool = False,
    tol: float = 0.22,
    line_tol: float = 0.15,
    corner_indices: list[int] | None = None,
    min_turn_deg: float = 28.0,
) -> BezierPath:
    """Fit an open or closed point sequence into a strictly single-M `BezierPath` (`M ... C/L ... [Z]`)."""
    pts = np.asarray(pts, dtype=float)
    if len(pts) >= 2:
        keep = np.r_[True, np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1])) > 1e-4]
        pts = pts[keep]
    if len(pts) < 2:
        p0 = pts[0] if len(pts) else np.zeros(2, dtype=float)
        return BezierPath(p0, [], False)

    if closed:
        work = pts[:-1] if (len(pts) > 2 and np.allclose(pts[0], pts[-1], atol=1e-3)) else pts
        if len(work) < 3:
            return BezierPath(work[0], [BezierSegment("L", np.array([work[0], work[-1]]))], False)
        corners = corner_indices if corner_indices is not None else detect_c0_corners(
            work, closed=True, min_turn_deg=min_turn_deg
        )
        if not corners:
            # 1. Exact circle / ellipse 4-cubic fast path
            analytic = fit_closed_circle_or_ellipse(work, tol=max(tol, 0.30))
            if analytic is not None:
                return BezierPath(analytic[0][0], [BezierSegment("C", c) for c in analytic], True)
            # 2. Smooth G1-continuous cyclic loop: pick lowest-curvature point as seam & lock G1 tangent
            n = len(work)
            k = max(1, min(n // 8, 4))
            seam_tan = unit(work[k] - work[-k])
            loop_pts = np.vstack([work, work[0]])
            segs = _fit_smooth_span(loop_pts, tol=tol, line_tol=line_tol,
                                    t1_override=seam_tan, t2_override=-seam_tan)
            return BezierPath(loop_pts[0], segs, True)

        # Closed polygon / star / mixed C0-corner loop: rotate `work` so `corners[0]` is `M` start!
        c_sorted = sorted(set(c % len(work) for c in corners))
        first = c_sorted[0]
        rotated = np.roll(work, -first, axis=0)
        rel_corners = [c - first for c in c_sorted] + [len(work)]
        loop_pts = np.vstack([rotated, rotated[0]])
        segs: list[BezierSegment] = []
        for a, b in zip(rel_corners[:-1], rel_corners[1:]):
            span = loop_pts[a : b + 1]
            segs.extend(_fit_smooth_span(span, tol=tol, line_tol=line_tol))
        return BezierPath(loop_pts[0], segs, True)

    # Open path
    corners = corner_indices if corner_indices is not None else detect_c0_corners(
        pts, closed=False, min_turn_deg=min_turn_deg
    )
    breaks = [0] + sorted(c for c in set(corners) if 0 < c < len(pts) - 1) + [len(pts) - 1]
    segs = []
    for a, b in zip(breaks[:-1], breaks[1:]):
        segs.extend(_fit_smooth_span(pts[a : b + 1], tol=tol, line_tol=line_tol))
    return BezierPath(pts[0], segs, False)


def _compute_miter_normals(pts: np.ndarray, closed: bool, corner_set: set[int], miter_limit: float = 2.6) -> tuple[np.ndarray, np.ndarray]:
    """Compute unit left normals and miter scale factors at every vertex of `pts`."""
    n = len(pts)
    normals = np.zeros((n, 2), dtype=float)
    scales = np.ones(n, dtype=float)
    if n < 2:
        normals[:, 1] = 1.0
        return normals, scales

    for i in range(n):
        if not closed and i == 0:
            t = unit(pts[1] - pts[0])
            normals[i] = [-t[1], t[0]]
        elif not closed and i == n - 1:
            t = unit(pts[-1] - pts[-2])
            normals[i] = [-t[1], t[0]]
        else:
            p_prev = pts[(i - 1) % n]
            p_curr = pts[i]
            p_next = pts[(i + 1) % n]
            t_in = unit(p_curr - p_prev)
            t_out = unit(p_next - p_curr)
            n_in = np.array([-t_in[1], t_in[0]], dtype=float)
            n_out = np.array([-t_out[1], t_out[0]], dtype=float)
            bisec = unit(n_in + n_out)
            denom = float(bisec @ n_in)
            normals[i] = bisec
            if i in corner_set and denom > 0.2:
                scales[i] = min(miter_limit, 1.0 / denom)
            elif denom > 0.5:
                scales[i] = min(1.35, 1.0 / denom)
    return normals, scales


def _semicircle_cap_cubics(p_start: np.ndarray, p_end: np.ndarray, outward_dir: np.ndarray) -> list[BezierSegment]:
    """Two cubic Bézier quarter-arcs forming a smooth semicircular round endcap from `p_start` to `p_end`."""
    mid_base = 0.5 * (p_start + p_end)
    r = 0.5 * float(np.hypot(*(p_end - p_start)))
    if r < 0.15:
        return [BezierSegment("L", np.array([p_start, p_end], dtype=float))]
    apex = mid_base + unit(outward_dir) * r
    k = 4.0 * (math.sqrt(2.0) - 1.0) / 3.0
    v_side_a = p_start - mid_base
    v_side_b = p_end - mid_base
    u_out = unit(outward_dir) * r
    c1 = np.array([p_start, p_start + k * u_out, apex + k * v_side_a, apex], dtype=float)
    c2 = np.array([apex, apex + k * v_side_b, p_end + k * u_out, p_end], dtype=float)
    return [BezierSegment("C", c1), BezierSegment("C", c2)]


def build_variable_width_envelope(
    pts: np.ndarray,
    w_left: np.ndarray,
    w_right: np.ndarray | None = None,
    *,
    closed: bool = False,
    cap_style: str = "round",
    tol: float = 0.24,
    corner_indices: list[int] | None = None,
) -> list[BezierPath]:
    """Construct exact, spike-free, self-intersection-free cubic Bézier closed boundary path(s)
    for uniform or variable-width strokes (including sharp C0 triangles, rectangles, stars, and zigzags)."""
    from shapely import Polygon, get_parts, make_valid, union_all
    from shapely.geometry import Point

    pts = np.asarray(pts, dtype=float)
    w_l = np.maximum(0.15, np.asarray(w_left, dtype=float))
    w_r = w_l.copy() if w_right is None else np.maximum(0.15, np.asarray(w_right, dtype=float))

    if closed and len(pts) > 2 and np.allclose(pts[0], pts[-1], atol=1e-3):
        pts = pts[:-1]
        w_l = w_l[: len(pts)]
        w_r = w_r[: len(pts)]

    n = len(pts)
    if n < 2:
        return []

    corners = sorted(set(corner_indices if corner_indices is not None else detect_c0_corners(pts, closed=closed)))

    # Partition into smooth C1 spans so straight polygon edges have constant segment normals (zero spikes!)
    if closed:
        if corners:
            c0 = corners[0]
            pts_r = np.roll(pts, -c0, axis=0)
            wl_r = np.roll(w_l, -c0)
            wr_r = np.roll(w_r, -c0)
            rel_c = [c - c0 for c in corners] + [n]
            pts_loop = np.vstack([pts_r, pts_r[0]])
            wl_loop = np.r_[wl_r, wl_r[0]]
            wr_loop = np.r_[wr_r, wr_r[0]]
            spans = [(pts_loop[a : b + 1], wl_loop[a : b + 1], wr_loop[a : b + 1]) for a, b in zip(rel_c[:-1], rel_c[1:])]
        else:
            pts_loop = np.vstack([pts, pts[0]])
            wl_loop = np.r_[w_l, w_l[0]]
            wr_loop = np.r_[w_r, w_r[0]]
            spans = [(pts_loop, wl_loop, wr_loop)]
    else:
        brks = [0] + [c for c in corners if 0 < c < n - 1] + [n - 1]
        spans = [(pts[a : b + 1], w_l[a : b + 1], w_r[a : b + 1]) for a, b in zip(brks[:-1], brks[1:])]

    polys = []
    span_ends = []

    for sp_pts, sp_wl, sp_wr in spans:
        m = len(sp_pts)
        if m < 2:
            continue
        tans = np.zeros((m, 2), dtype=float)
        tans[0] = unit(sp_pts[1] - sp_pts[0])
        tans[-1] = unit(sp_pts[-1] - sp_pts[-2])
        if m > 2:
            tans[1:-1] = np.array([unit(sp_pts[k + 1] - sp_pts[k - 1]) for k in range(1, m - 1)])
        nrms = np.column_stack([-tans[:, 1], tans[:, 0]])
        l_ch = sp_pts + nrms * sp_wl[:, None]
        r_ch = sp_pts - nrms * sp_wr[:, None]
        ring_xy = np.vstack([l_ch, r_ch[::-1]])
        if len(ring_xy) >= 3:
            p_span = Polygon(ring_xy)
            if not p_span.is_valid:
                p_span = make_valid(p_span)
            polys.append(p_span)
        span_ends.append((
            sp_pts[0], tans[0], float(sp_wl[0]), float(sp_wr[0]), l_ch[0], r_ch[0],
            sp_pts[-1], tans[-1], float(sp_wl[-1]), float(sp_wr[-1]), l_ch[-1], r_ch[-1],
        ))

    # Add crisp miter/bevel corner wedges at C0 joins between consecutive spans
    n_sp = len(span_ends)
    join_pairs = [(k, (k + 1) % n_sp) for k in range(n_sp)] if closed else [(k, k + 1) for k in range(n_sp - 1)]
    for ia, ib in join_pairs:
        _, _, _, _, _, _, p_v, t_in, wl_a, wr_a, la_end, ra_end = span_ends[ia]
        _, t_out, wl_b, wr_b, lb_beg, rb_beg, *_ = span_ends[ib]
        cross = float(t_in[0] * t_out[1] - t_in[1] * t_out[0])
        w_j = 0.5 * (wl_a + wr_a)
        if abs(cross) < 1e-3:
            continue
        if cross < 0.0:
            p1, p2 = la_end, lb_beg
        else:
            p1, p2 = ra_end, rb_beg
        mat = np.column_stack([t_in, -t_out])
        det = float(np.linalg.det(mat))
        pts_wedge = [p_v, p1, p2]
        if abs(det) > 0.12:
            s_hit = float(np.linalg.solve(mat, p2 - p1)[0])
            apex = p1 + s_hit * t_in
            if s_hit > 0.0 and float(np.hypot(*(apex - p_v))) <= 2.6 * max(w_j, 1.0):
                pts_wedge = [p_v, p1, apex, p2]
        w_poly = Polygon(pts_wedge)
        if not w_poly.is_valid:
            w_poly = make_valid(w_poly)
        polys.append(w_poly)

    if not closed and cap_style == "round" and span_ends:
        p0, _, wl0, wr0, *_ = span_ends[0]
        *_, pe, _, wle, wre, _, _ = span_ends[-1]
        r0 = 0.5 * (wl0 + wr0)
        re = 0.5 * (wle + wre)
        if r0 > 0.25:
            polys.append(Point(p0).buffer(r0, quad_segs=16))
        if re > 0.25:
            polys.append(Point(pe).buffer(re, quad_segs=16))

    merged = union_all(polys)
    if not merged.is_valid:
        merged = make_valid(merged)

    out_paths: list[BezierPath] = []
    for part in get_parts(merged):
        if part.geom_type != "Polygon" or part.area < 0.25:
            continue
        ext_xy = np.asarray(part.exterior.coords, dtype=float)
        ext_dense, _ = _resample_ring_for_fit(ext_xy, step=1.0)
        c_ext = detect_c0_corners(ext_dense, closed=True, min_turn_deg=24.0, arm_px=3.5)
        out_paths.append(fit_piecewise_bezier(ext_dense, closed=True, tol=tol, corner_indices=c_ext))
        for hole in part.interiors:
            if Polygon(hole).area < 0.5:
                continue
            h_xy = np.asarray(hole.coords, dtype=float)
            h_dense, _ = _resample_ring_for_fit(h_xy, step=1.0)
            c_h = detect_c0_corners(h_dense, closed=True, min_turn_deg=24.0, arm_px=3.5)
            out_paths.append(fit_piecewise_bezier(h_dense, closed=True, tol=tol, corner_indices=c_h))
    return out_paths


def _resample_ring_for_fit(ring_xy: np.ndarray, step: float = 1.0) -> tuple[np.ndarray, list[int]]:
    out = [ring_xy[0].copy()]
    idx = [0]
    for i in range(len(ring_xy) - 1):
        a, b = ring_xy[i], ring_xy[i + 1]
        d = float(np.hypot(*(b - a)))
        if d < 1e-5:
            continue
        n = max(1, int(math.ceil(d / step)))
        ts = np.linspace(1.0 / n, 1.0, n)[:, None]
        out.extend(a * (1.0 - ts) + b * ts)
        idx.append(len(out) - 1)
    return np.asarray(out, dtype=float), idx


_CMD_RE = re.compile(r"([MmLlQqCcAaZz])([^MmLlQqCcAaZz]*)")


def parse_svg_d_points(d: str, step: float = 0.5) -> tuple[list[np.ndarray], dict]:
    """Lightweight exact sampler for SVG `M`, `L`, `Q`, `C`, `A`, `Z` path strings returning subpaths + command counts."""
    counts = {"M": 0, "L": 0, "C": 0, "Z": 0, "other": 0}
    raw_cmds = re.findall(r"[A-Za-z]", d)
    for ch in raw_cmds:
        up = ch.upper()
        if up in counts:
            counts[up] += 1
        elif up in ("Q", "A"):
            counts[up] = counts.get(up, 0) + 1
        else:
            counts["other"] += 1

    subpaths: list[np.ndarray] = []
    curr_pts: list[np.ndarray] = []
    cur = np.zeros(2, dtype=float)
    start_pt = np.zeros(2, dtype=float)

    for cmd, body in _CMD_RE.findall(d):
        nums = [float(x) for x in re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", body)]
        if cmd in ("M", "m"):
            if curr_pts:
                subpaths.append(np.vstack(curr_pts))
                curr_pts = []
            for k in range(0, len(nums), 2):
                pt = np.array([nums[k], nums[k + 1]], dtype=float)
                if cmd == "m":
                    pt = cur + pt
                cur = pt
                if k == 0:
                    start_pt = cur.copy()
                    curr_pts.append(cur[None, :].copy())
                else:
                    curr_pts.append(cur[None, :].copy())
        elif cmd in ("L", "l"):
            for k in range(0, len(nums), 2):
                nxt = np.array([nums[k], nums[k + 1]], dtype=float)
                if cmd == "l":
                    nxt = cur + nxt
                dist = float(np.hypot(*(nxt - cur)))
                n = max(1, int(math.ceil(dist / max(step, 0.05))))
                ts = np.linspace(1.0 / n, 1.0, n)[:, None]
                curr_pts.append(cur * (1.0 - ts) + nxt * ts)
                cur = nxt
        elif cmd in ("Q", "q"):
            for k in range(0, len(nums), 4):
                p1 = np.array([nums[k], nums[k + 1]], dtype=float)
                p2 = np.array([nums[k + 2], nums[k + 3]], dtype=float)
                if cmd == "q":
                    p1, p2 = cur + p1, cur + p2
                dist = float(np.hypot(*(p1 - cur)) + np.hypot(*(p2 - p1)))
                n = max(2, int(math.ceil(dist / max(step, 0.05))))
                t = np.linspace(1.0 / n, 1.0, n)[:, None]
                mt = 1.0 - t
                curr_pts.append((mt * mt) * cur + (2.0 * mt * t) * p1 + (t * t) * p2)
                cur = p2
        elif cmd in ("C", "c"):
            for k in range(0, len(nums), 6):
                p1 = np.array([nums[k], nums[k + 1]], dtype=float)
                p2 = np.array([nums[k + 2], nums[k + 3]], dtype=float)
                p3 = np.array([nums[k + 4], nums[k + 5]], dtype=float)
                if cmd == "c":
                    p1, p2, p3 = cur + p1, cur + p2, cur + p3
                ctrl = np.array([cur, p1, p2, p3], dtype=float)
                coarse = eval_cubic(ctrl, np.linspace(0.0, 1.0, 17))
                arc = float(chord_lengths(coarse)[-1])
                n = max(2, int(math.ceil(arc / max(step, 0.05))))
                curr_pts.append(eval_cubic(ctrl, np.linspace(1.0 / n, 1.0, n)))
                cur = p3
        elif cmd in ("A", "a"):
            for k in range(0, len(nums), 7):
                rx, ry = abs(nums[k]), abs(nums[k + 1])
                x_rot_deg = nums[k + 2]
                fA = 1 if nums[k + 3] >= 0.5 else 0
                fS = 1 if nums[k + 4] >= 0.5 else 0
                nxt = np.array([nums[k + 5], nums[k + 6]], dtype=float)
                if cmd == "a":
                    nxt = cur + nxt
                chord = float(np.hypot(*(nxt - cur)))
                if rx < 1e-6 or ry < 1e-6 or chord < 1e-6:
                    n = max(1, int(math.ceil(chord / max(step, 0.05))))
                    ts = np.linspace(1.0 / n, 1.0, n)[:, None]
                    curr_pts.append(cur * (1.0 - ts) + nxt * ts)
                else:
                    phi = math.radians(x_rot_deg)
                    cp, sp = math.cos(phi), math.sin(phi)
                    dx2 = 0.5 * (cur[0] - nxt[0])
                    dy2 = 0.5 * (cur[1] - nxt[1])
                    x1p = cp * dx2 + sp * dy2
                    y1p = -sp * dx2 + cp * dy2
                    lam = (x1p * x1p) / (rx * rx) + (y1p * y1p) / (ry * ry)
                    if lam > 1.0:
                        s_rad = math.sqrt(lam)
                        rx *= s_rad
                        ry *= s_rad
                    rx2, ry2 = rx * rx, ry * ry
                    num = max(0.0, rx2 * ry2 - rx2 * y1p * y1p - ry2 * x1p * x1p)
                    den = rx2 * y1p * y1p + ry2 * x1p * x1p
                    fac = math.sqrt(num / den) if den > 1e-18 else 0.0
                    sign = -1.0 if fA == fS else 1.0
                    cxp = sign * fac * (rx * y1p / ry)
                    cyp = sign * fac * (-ry * x1p / rx)
                    cx = cp * cxp - sp * cyp + 0.5 * (cur[0] + nxt[0])
                    cy = sp * cxp + cp * cyp + 0.5 * (cur[1] + nxt[1])
                    th1 = math.atan2((y1p - cyp) / ry, (x1p - cxp) / rx)
                    th2 = math.atan2((-y1p - cyp) / ry, (-x1p - cxp) / rx)
                    dth = th2 - th1
                    if fS == 1 and dth < 0.0:
                        dth += 2.0 * math.pi
                    elif fS == 0 and dth > 0.0:
                        dth -= 2.0 * math.pi
                    arc = abs(dth) * 0.5 * (rx + ry)
                    n = max(2, int(math.ceil(arc / max(step, 0.05))))
                    angs = th1 + dth * np.linspace(1.0 / n, 1.0, n)
                    px = rx * np.cos(angs)
                    py = ry * np.sin(angs)
                    pts_a = np.column_stack([cp * px - sp * py + cx, sp * px + cp * py + cy])
                    curr_pts.append(pts_a)
                cur = nxt
        elif cmd in ("Z", "z"):
            if float(np.hypot(*(start_pt - cur))) > 1e-5:
                dist = float(np.hypot(*(start_pt - cur)))
                n = max(1, int(math.ceil(dist / max(step, 0.05))))
                ts = np.linspace(1.0 / n, 1.0, n)[:, None]
                curr_pts.append(cur * (1.0 - ts) + start_pt * ts)
            cur = start_pt.copy()
    if curr_pts:
        subpaths.append(np.vstack(curr_pts))
    return subpaths, counts


_MERGE_TS = np.array([0.25, 0.5, 0.75], dtype=float)
_JOIN_TS = np.array([0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875], dtype=float)
_JOIN_MT = 1.0 - _JOIN_TS
_JOIN_W0 = (_JOIN_MT ** 3)[:, None]
_JOIN_W1 = (3.0 * (_JOIN_MT ** 2) * _JOIN_TS)[:, None]
_JOIN_W2 = (3.0 * _JOIN_MT * (_JOIN_TS ** 2))[:, None]
_JOIN_W3 = (_JOIN_TS ** 3)[:, None]
_Q_A1 = float(np.sum(_JOIN_W1[:, 0] ** 2))
_Q_A2 = float(np.sum(_JOIN_W2[:, 0] ** 2))
_Q_A12 = float(np.sum(_JOIN_W1[:, 0] * _JOIN_W2[:, 0]))


def _try_merge_g1_cubics(c1: np.ndarray, c2: np.ndarray, merge_tol: float) -> np.ndarray | None:
    """Try merging two consecutive G1 cubic segments into one cubic within `merge_tol` px."""
    t_out = c1[3] - c1[2]
    t_in = c2[1] - c2[0]
    n_out = float(np.hypot(t_out[0], t_out[1]))
    n_in = float(np.hypot(t_in[0], t_in[1]))
    if n_out < 1e-6 or n_in < 1e-6:
        return None
    if float(np.dot(t_out, t_in)) / (n_out * n_in) < 0.996:
        return None

    p0 = c1[0]
    p3 = c2[3]
    u_start = c1[1] - c1[0]
    ns = float(np.hypot(u_start[0], u_start[1]))
    u_end = c2[3] - c2[2]
    ne = float(np.hypot(u_end[0], u_end[1]))
    if ns < 1e-6 or ne < 1e-6:
        return None
    t0_hat = u_start / ns
    t1_hat = u_end / ne

    pts_a = eval_cubic(c1, _MERGE_TS)
    pts_b = eval_cubic(c2, _MERGE_TS)
    pts = np.vstack([pts_a, c1[3][None, :], pts_b])  # (7, 2)

    rhs = pts - _JOIN_W0 * p0 - _JOIN_W1 * p0 - _JOIN_W2 * p3 - _JOIN_W3 * p3
    # Solve 2x2 for (alpha1, alpha2) where P1 = P0 + alpha1*t0_hat, P2 = P3 - alpha2*t1_hat
    b1 = float(np.sum((_JOIN_W1 * rhs) @ t0_hat))
    b2 = -float(np.sum((_JOIN_W2 * rhs) @ t1_hat))
    m11 = _Q_A1
    m22 = _Q_A2
    m12 = -_Q_A12 * float(np.dot(t0_hat, t1_hat))
    det = m11 * m22 - m12 * m12
    if abs(det) < 1e-9:
        return None
    alpha1 = (b1 * m22 - b2 * m12) / det
    alpha2 = (m11 * b2 - m12 * b1) / det
    if alpha1 <= 0.1 or alpha2 <= 0.1:
        return None

    cand = np.array([p0, p0 + alpha1 * t0_hat, p3 - alpha2 * t1_hat, p3], dtype=float)
    pred = _JOIN_W0 * cand[0] + _JOIN_W1 * cand[1] + _JOIN_W2 * cand[2] + _JOIN_W3 * cand[3]
    err = float(np.max(np.hypot(pts[:, 0] - pred[:, 0], pts[:, 1] - pred[:, 1])))
    return cand if err <= merge_tol else None


def simplify_bezier_path_qc(
    bp: BezierPath,
    merge_tol: float = 0.05,
    quad_tol: float = 0.02,
    *,
    allow_span_merge: bool = True,
) -> BezierPath:
    """Merge consecutive G1 cubics (`<= merge_tol`) and degree-reduce cubics to Q/L (`<= quad_tol`) in C++."""
    kinds, ctrl = bp.ensure_arrays()
    if len(kinds) == 0:
        return bp
    from .field_tracer_cpp import simplify_bezier_batch_cpp
    out_kinds, out_ctrl = simplify_bezier_batch_cpp(
        kinds, ctrl,
        allow_span_merge=allow_span_merge,
        merge_tol=merge_tol,
        quad_tol=quad_tol,
    )
    return BezierPath.from_arrays(bp.start, out_kinds, out_ctrl, closed=bp.closed)
