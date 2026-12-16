"""Multi-primitive shared-chain curve fitting (`L` Line, `A` Circular Arc, `Q` Quadratic, `C` Cubic).

Every primitive has an exact analytical reverse so adjacent planar regions traverse
the exact same geometric curve in opposite directions with zero overlap and zero gap.
"""
from __future__ import annotations

import math
import numpy as np

from .planar_graph import SharedChain

# Primitive tuple formats (always starting from current pen position p0 -> ending at p1):
#   ("L", x1, y1)
#   ("A", r, large_arc, sweep, x1, y1)
#   ("Q", cx, cy, x1, y1)
#   ("C", c1x, c1y, c2x, c2y, x1, y1)
Primitive = tuple


def _fmt(v: float) -> str:
    s = f"{v:.2f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return "0" if s == "-0" else s


def reverse_primitives(start_pt: tuple[float, float], prims: list[Primitive]) -> tuple[tuple[float, float], list[Primitive]]:
    """Exact analytical reversal of a primitive sequence starting at `start_pt`."""
    if not prims:
        return start_pt, []
    # Collect endpoints of each primitive
    pts: list[tuple[float, float]] = [start_pt]
    for p in prims:
        pts.append((float(p[-2]), float(p[-1])))
    rev: list[Primitive] = []
    for i in range(len(prims) - 1, -1, -1):
        p = prims[i]
        p_prev = pts[i]
        kind = p[0]
        if kind == "L":
            rev.append(("L", p_prev[0], p_prev[1]))
        elif kind == "A":
            rev.append(("A", p[1], p[2], 1 - int(p[3]), p_prev[0], p_prev[1]))
        elif kind == "Q":
            rev.append(("Q", p[1], p[2], p_prev[0], p_prev[1]))
        elif kind == "C":
            rev.append(("C", p[3], p[4], p[1], p[2], p_prev[0], p_prev[1]))
    return pts[-1], rev


def primitives_to_svg_d(prims: list[Primitive]) -> str:
    parts: list[str] = []
    for p in prims:
        k = p[0]
        if k == "L":
            parts.append(f"L{_fmt(p[1])} {_fmt(p[2])}")
        elif k == "A":
            rs = _fmt(p[1])
            parts.append(f"A{rs} {rs} 0 {int(p[2])} {int(p[3])} {_fmt(p[4])} {_fmt(p[5])}")
        elif k == "Q":
            parts.append(f"Q{_fmt(p[1])} {_fmt(p[2])} {_fmt(p[3])} {_fmt(p[4])}")
        elif k == "C":
            parts.append(f"C{_fmt(p[1])} {_fmt(p[2])} {_fmt(p[3])} {_fmt(p[4])} {_fmt(p[5])} {_fmt(p[6])}")
    return "".join(parts)


def _chord_params(pts: np.ndarray) -> np.ndarray:
    diffs = np.diff(pts, axis=0)
    ds = np.hypot(diffs[:, 0], diffs[:, 1])
    s = np.concatenate([[0.0], np.cumsum(ds)])
    tot = float(s[-1])
    if tot <= 1e-9:
        return np.linspace(0.0, 1.0, len(pts))
    return s / tot


def _try_fit_line(pts: np.ndarray, tol: float) -> tuple[bool, float, int]:
    """Return `(ok, max_err, worst_idx)` for straight line `pts[0] -> pts[-1]`."""
    p0 = pts[0]
    p1 = pts[-1]
    v = p1 - p0
    L2 = float(v[0] * v[0] + v[1] * v[1])
    if len(pts) <= 2:
        return True, 0.0, 0
    w = pts[1:-1] - p0
    if L2 <= 1e-12:
        d = np.hypot(w[:, 0], w[:, 1])
    else:
        t = np.clip((w[:, 0] * v[0] + w[:, 1] * v[1]) / L2, 0.0, 1.0)
        proj = p0 + t[:, None] * v[None, :]
        d = np.hypot(pts[1:-1, 0] - proj[:, 0], pts[1:-1, 1] - proj[:, 1])
    wi = int(np.argmax(d))
    me = float(d[wi])
    return (me <= tol), me, wi + 1


def _try_fit_arc(pts: np.ndarray, tol: float) -> tuple[bool, Primitive | None]:
    """Exact endpoint-constrained least-squares circular arc fit `A(R, 0, sweep, p1)`."""
    n = len(pts)
    if n < 4:
        return False, None
    p0 = pts[0]
    p1 = pts[-1]
    chord = p1 - p0
    L = float(math.hypot(chord[0], chord[1]))
    if L < 1.2:
        return False, None

    mid = 0.5 * (p0 + p1)
    ux, uy = -chord[1] / L, chord[0] / L  # unit perpendicular bisector
    r = pts[1:-1] - mid
    alpha = r[:, 0] * ux + r[:, 1] * uy
    denom = 2.0 * float(np.sum(alpha * alpha))
    if denom <= 1e-8:
        return False, None
    rho2 = r[:, 0] * r[:, 0] + r[:, 1] * r[:, 1]
    half_L2 = 0.25 * L * L
    d_c = float(np.sum(alpha * (rho2 - half_L2))) / denom
    R = float(math.hypot(0.5 * L, d_c))
    if R < 1.0 or R > 800.0:
        return False, None

    ox = float(mid[0] + d_c * ux)
    oy = float(mid[1] + d_c * uy)

    # Check radial error on all interior points
    rad_err = np.abs(np.hypot(pts[1:-1, 0] - ox, pts[1:-1, 1] - oy) - R)
    if float(np.max(rad_err)) > tol:
        return False, None

    # Check monotonic sweep angle (no inflection, reject nearly-flat giant arcs < 10.3 deg, total angle <= 165 deg)
    ang = np.arctan2(pts[:, 1] - oy, pts[:, 0] - ox)
    da = np.diff(ang)
    da = np.arctan2(np.sin(da), np.cos(da))
    tot_a = float(np.sum(da))
    if abs(tot_a) < 0.18 or abs(tot_a) > 2.88:
        return False, None
    sgn = 1.0 if tot_a > 0.0 else -1.0
    if float(np.min(da * sgn)) < -0.18:
        return False, None
    # Verify actual arc midpoint matches chord midpoint side (reject complementary major arc)
    # In screen coords (x right, y down), positive atan2 delta is clockwise (sweep=1).
    sweep = 1 if tot_a > 0.0 else 0
    return True, ("A", R, 0, sweep, float(p1[0]), float(p1[1]))


def _try_fit_quad(pts: np.ndarray, tol: float) -> tuple[bool, Primitive | None, int]:
    """Closed-form chord-parameterized least-squares Quadratic Bezier `Q(c, p1)`."""
    n = len(pts)
    if n < 3:
        return False, None, 1
    t = _chord_params(pts)
    p0 = pts[0]
    p1 = pts[-1]
    tm = 1.0 - t
    b1 = 2.0 * tm * t  # basis for control point c
    denom = float(np.sum(b1[1:-1] ** 2))
    if denom <= 1e-8:
        return False, None, n // 2
    rhs = pts[1:-1] - (tm[1:-1] ** 2)[:, None] * p0[None, :] - (t[1:-1] ** 2)[:, None] * p1[None, :]
    c = np.sum(b1[1:-1, None] * rhs, axis=0) / denom

    # Guard against wild control-point overshoot
    chord_len = max(float(math.hypot(p1[0] - p0[0], p1[1] - p0[1])), 1.0)
    if float(math.hypot(c[0] - p0[0], c[1] - p0[1])) > 2.5 * chord_len + 4.0:
        return False, None, n // 2

    eval_p = (tm ** 2)[:, None] * p0[None, :] + b1[:, None] * c[None, :] + (t ** 2)[:, None] * p1[None, :]
    err = np.hypot(eval_p[1:-1, 0] - pts[1:-1, 0], eval_p[1:-1, 1] - pts[1:-1, 1])
    wi = int(np.argmax(err))
    if float(err[wi]) <= tol:
        return True, ("Q", float(c[0]), float(c[1]), float(p1[0]), float(p1[1])), wi + 1
    return False, None, wi + 1


def _try_fit_cubic(pts: np.ndarray, tol: float) -> tuple[bool, Primitive | None, int]:
    """Closed-form chord-parameterized least-squares Cubic Bezier `C(c1, c2, p1)`."""
    n = len(pts)
    if n < 4:
        return False, None, n // 2
    t = _chord_params(pts)
    p0 = pts[0]
    p1 = pts[-1]
    tm = 1.0 - t
    b1 = 3.0 * (tm ** 2) * t
    b2 = 3.0 * tm * (t ** 2)
    a11 = float(np.sum(b1[1:-1] ** 2))
    a12 = float(np.sum(b1[1:-1] * b2[1:-1]))
    a22 = float(np.sum(b2[1:-1] ** 2))
    det = a11 * a22 - a12 * a12
    if abs(det) <= 1e-8:
        return False, None, n // 2

    rhs = pts[1:-1] - (tm[1:-1] ** 3)[:, None] * p0[None, :] - (t[1:-1] ** 3)[:, None] * p1[None, :]
    r1 = np.sum(b1[1:-1, None] * rhs, axis=0)
    r2 = np.sum(b2[1:-1, None] * rhs, axis=0)
    c1 = (a22 * r1 - a12 * r2) / det
    c2 = (-a12 * r1 + a11 * r2) / det

    chord_len = max(float(math.hypot(p1[0] - p0[0], p1[1] - p0[1])), 1.0)
    lim = 2.5 * chord_len + 4.0
    if (
        float(math.hypot(c1[0] - p0[0], c1[1] - p0[1])) > lim
        or float(math.hypot(c2[0] - p1[0], c2[1] - p1[1])) > lim
    ):
        return False, None, n // 2

    eval_p = (
        (tm ** 3)[:, None] * p0[None, :]
        + b1[:, None] * c1[None, :]
        + b2[:, None] * c2[None, :]
        + (t ** 3)[:, None] * p1[None, :]
    )
    err = np.hypot(eval_p[1:-1, 0] - pts[1:-1, 0], eval_p[1:-1, 1] - pts[1:-1, 1])
    wi = int(np.argmax(err))
    if float(err[wi]) <= tol:
        return True, ("C", float(c1[0]), float(c1[1]), float(c2[0]), float(c2[1]), float(p1[0]), float(p1[1])), wi + 1
    return False, None, wi + 1


def _merge_collinear_lines(start_pt: tuple[float, float], prims: list[Primitive], col_tol: float = 0.035) -> list[Primitive]:
    """Collapse consecutive collinear `L` segments along the same straight edge into a single `L`."""
    if len(prims) < 2:
        return prims
    out: list[Primitive] = []
    cur_start = start_pt
    for pr in prims:
        if pr[0] == "L" and out and out[-1][0] == "L":
            p0x, p0y = cur_start
            p1x, p1y = float(out[-1][1]), float(out[-1][2])
            p2x, p2y = float(pr[1]), float(pr[2])
            vx, vy = p2x - p0x, p2y - p0y
            L2 = vx * vx + vy * vy
            if L2 <= 1e-10:
                out[-1] = ("L", p2x, p2y)
                continue
            wx, wy = p1x - p0x, p1y - p0y
            dot = wx * vx + wy * vy
            if 0.0 <= dot <= L2:
                t = dot / L2
                perp = math.hypot(wx - t * vx, wy - t * vy)
                if perp <= col_tol:
                    out[-1] = ("L", p2x, p2y)
                    continue
        if out:
            cur_start = (float(out[-1][-2]), float(out[-1][-1]))
        out.append(pr)
    return out


def _fit_smooth_segment(pts: np.ndarray, tol: float, depth: int = 0) -> list[Primitive]:
    """Recursively fit a corner-free polyline segment with hierarchical `L -> A -> Q -> C` primitives.

    Crucially avoids turning curved sub-arcs (`depth > 0` or short chords) into jagged polygonal `L`
    facets: `L` is emitted only when the span is genuinely straight (`me <= 0.06` on curved splits,
    or low deflection ratio `me / chord <= 0.024` on top-level straight edges), so smooth curves
    compile into compact `Q` / `A` / `C` Béziers & arcs with fewer 3MF wall vertices.
    """
    n = len(pts)
    if n <= 1:
        return []
    if n == 2:
        return [("L", float(pts[1, 0]), float(pts[1, 1]))]

    chord_len = float(math.hypot(pts[-1, 0] - pts[0, 0], pts[-1, 1] - pts[0, 1]))
    # Scale-aware straightness tolerance at ALL depths: short/medium/long straight mechanical edges fit cleanly as `L`
    # instead of being forced into unnecessary `A`/`Q`/`C` curves, while genuinely curved circle/anime arcs
    # (significant unidirectional sagitta) still bypass `L` and fit compact `A`/`Q`/`C` curves.
    if depth == 0:
        line_tol = min(tol, max(0.24, 0.055 * chord_len))
    else:
        line_tol = min(tol, max(0.16, 0.040 * chord_len))

    ok_l, me_l, wi_l = _try_fit_line(pts, line_tol)
    if ok_l:
        return [("L", float(pts[-1, 0]), float(pts[-1, 1]))]

    # Signed-curvature straight-line detector for long mechanical edges (e.g. V-fin blades, armor panel seams):
    # distinguishes zero-net-arch S-wobble (`|mean(s)| <= 0.58 * rms(s)`) or ultra-flat edges (`<= 0.85 deg` sagitta)
    # from true unidirectional curves/arcs (where all interior points arch to one side with `|mean(s)| / rms(s) ~ 0.9`).
    if n >= 6 and chord_len >= 10.0:
        dx_c = float(pts[-1, 0] - pts[0, 0])
        dy_c = float(pts[-1, 1] - pts[0, 1])
        s_dev = ((pts[1:-1, 0] - pts[0, 0]) * dy_c - (pts[1:-1, 1] - pts[0, 1]) * dx_c) / chord_len
        max_s = float(np.max(np.abs(s_dev)))
        rms_s = float(math.sqrt(float(np.mean(s_dev * s_dev))))
        abs_mean_s = abs(float(np.mean(s_dev)))
        is_osc_straight = (
            rms_s <= max(0.36, 1.15 * tol)
            and max_s <= min(1.35, 0.022 * chord_len)
            and abs_mean_s <= 0.58 * rms_s
        )
        is_flat_straight = rms_s <= 0.28 and max_s <= min(0.75, 0.015 * chord_len)
        if is_osc_straight or is_flat_straight:
            return [("L", float(pts[-1, 0]), float(pts[-1, 1]))]

    # Sharp 2-leg piecewise-linear mechanical corner/bevel (`L + L`) check BEFORE higher-order curves:
    # if splitting at the worst line deviation yields TWO crisp straight legs (`<= 0.78 * tol`) meeting at
    # a mechanical turn (`>= 31 deg`), emit two crisp `L` segments instead of rounding the corner with `A`/`Q`/`C`.
    if n >= 6 and 2 <= wi_l <= n - 3:
        v1 = pts[wi_l] - pts[0]
        v2 = pts[-1] - pts[wi_l]
        l1 = float(math.hypot(v1[0], v1[1]))
        l2 = float(math.hypot(v2[0], v2[1]))
        if l1 >= 1.5 and l2 >= 1.5:
            cos_t = float(v1[0] * v2[0] + v1[1] * v2[1]) / (l1 * l2)
            if cos_t <= 0.85:
                sub_lt = 0.78 * tol
                ok_1, _, _ = _try_fit_line(pts[: wi_l + 1], sub_lt)
                if ok_1:
                    ok_2, _, _ = _try_fit_line(pts[wi_l:], sub_lt)
                    if ok_2:
                        return [
                            ("L", float(pts[wi_l, 0]), float(pts[wi_l, 1])),
                            ("L", float(pts[-1, 0]), float(pts[-1, 1])),
                        ]

    ok_a, prim_a = _try_fit_arc(pts, tol)
    if ok_a and prim_a is not None:
        return [prim_a]

    ok_q, prim_q, wi_q = _try_fit_quad(pts, tol)
    if ok_q and prim_q is not None:
        return [prim_q]

    ok_c, prim_c, wi_c = _try_fit_cubic(pts, tol)
    if ok_c and prim_c is not None:
        return [prim_c]

    # Fallback: if a short 3-4 pt segment had wild Q overshoot yet lies within `tol` of its chord, use 1 L instead of 2-3 Ls
    if n <= 4 and me_l <= tol:
        return [("L", float(pts[-1, 0]), float(pts[-1, 1]))]

    if depth >= 14 or n <= 3:
        return [("L", float(pts[k, 0]), float(pts[k, 1])) for k in range(1, n)]

    # Split at worst error point (avoiding degenerate 0-length splits)
    split = wi_c if n >= 4 else wi_q
    if split <= 0 or split >= n - 1:
        split = n // 2
    return _fit_smooth_segment(pts[: split + 1], tol, depth + 1) + _fit_smooth_segment(pts[split:], tol, depth + 1)


def fit_shared_chain(chain: SharedChain, tol: float = 0.28) -> tuple[tuple[float, float], list[Primitive]]:
    """Fit a `SharedChain` respecting all pinned `corner_flags` (splitting closed loops cleanly)."""
    pts = chain.pts_1x
    n = len(pts)
    if n <= 1:
        return (float(pts[0, 0]), float(pts[0, 1])), []

    corners = chain.corner_flags
    if chain.is_closed:
        # pts[0] == pts[-1]; split at corners if any, otherwise split into 3 balanced spans for smooth A/Q/C arcs
        c_idx = [int(i) for i in np.flatnonzero(corners[:-1])]
        if not c_idx:
            m = n - 1
            if m <= 3:
                sp = (float(pts[0, 0]), float(pts[0, 1]))
                return sp, _merge_collinear_lines(sp, [("L", float(pts[k, 0]), float(pts[k, 1])) for k in range(1, n)])
            s1 = max(1, m // 3)
            s2 = max(s1 + 1, (2 * m) // 3)
            cuts = [0, s1, s2, m]
            prims: list[Primitive] = []
            for a, b in zip(cuts[:-1], cuts[1:]):
                prims.extend(_fit_smooth_segment(pts[a : b + 1], tol))
            sp = (float(pts[0, 0]), float(pts[0, 1]))
            return sp, _merge_collinear_lines(sp, prims)
        else:
            # Rotate closed loop to start at the first corner
            s0 = c_idx[0]
            ring = pts[:-1]
            pts_rot = np.vstack([ring[s0:], ring[:s0], ring[s0 : s0 + 1]])
            c_rot = np.concatenate([corners[:-1][s0:], corners[:-1][:s0], [True]])
            cuts = [int(i) for i in np.flatnonzero(c_rot)]
            prims = []
            for a, b in zip(cuts[:-1], cuts[1:]):
                prims.extend(_fit_smooth_segment(pts_rot[a : b + 1], tol))
            sp = (float(pts_rot[0, 0]), float(pts_rot[0, 1]))
            return sp, _merge_collinear_lines(sp, prims)
    else:
        cuts = [0] + [int(i) for i in np.flatnonzero(corners) if 0 < i < n - 1] + [n - 1]
        prims = []
        for a, b in zip(cuts[:-1], cuts[1:]):
            prims.extend(_fit_smooth_segment(pts[a : b + 1], tol))
        sp = (float(pts[0, 0]), float(pts[0, 1]))
        return sp, _merge_collinear_lines(sp, prims)
