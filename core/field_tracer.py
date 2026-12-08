"""v4 Deterministic 21-Channel Field Tracer & Closed-Form Bézier Compiler (`core/field_tracer.py`).

Replaces v3 scatter-clustering + global Fourier fitting with deterministic graph tracing directly on
`BoundaryContourNetV4`'s structured outputs:
  1. Typed nodes (`junction`, `corner`, `g1`) directly from CNN peaks refined by `(dx, dy)`.
  2. Orientation-separated ridge marching inside `ridge_0..7`: perpendicular crossing lines live in
     different orientation channels and never alias or swallow short strokes.
  3. Second-order curvature-guided stepping (`p_next = p + h*t + 0.5*h^2*k_vec`) + parabolic ridge centering.
  4. Closed-form per-edge compilation driven by predicted curvature `κ⃗`:
       - `|κ| ≈ 0` -> exact straight line `L`
       - `|κ| ≈ const` / smooth curve -> exact `G1`-tangent-locked closed-form `2x2` Cubic Bézier `C`
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import os

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

from .bezier import BezierPath, BezierSegment, chord_lengths, eval_cubic, unit
from .field_tracer_primitives import (
    bin_from_vec as _bin_from_vec,
    extract_typed_nodes as _extract_typed_nodes,
    sample_bilinear as _sample_bilinear,
    sample_bin_ridge as _sample_bin_ridge,
    sample_director_aligned as _sample_director_aligned,
    subpixel_crest_normal_offset as _subpixel_crest_normal_offset,
)
from .translation_canvas import CanvasPin, CompiledBezierCurve, FourierCanvasCurve, TranslationCanvas
from .v4_schema import DecodedV4Field, V4_NUM_ORIENT_BINS


@dataclass
class TracedEdge:
    edge_id: int
    start_pin_id: int
    end_pin_id: int
    pts: np.ndarray          # (N, 2) float64
    k_mag: np.ndarray        # (N,) float64 predicted |κ| along edge
    mean_heat: float
    is_closed_loop: bool = False
    mode: str = "curve"      # "straight_line" | "curve" | "closed_loop"
    g1_tan_start: np.ndarray | None = None
    g1_tan_end: np.ndarray | None = None


def _taubin_smooth(pts: np.ndarray, is_loop: bool, passes: int = 3) -> np.ndarray:
    work = pts.copy()
    n = len(work)
    if (is_loop and n < 8) or (not is_loop and n < 6):
        return work
    for _ in range(passes):
        for coef in (0.33, -0.34):
            if is_loop:
                lap = 0.5 * (np.roll(work, 1, axis=0) + np.roll(work, -1, axis=0)) - work
                work = work + coef * lap
            else:
                lap = 0.5 * (work[:-2] + work[2:]) - work[1:-1]
                work[1:-1] = work[1:-1] + coef * lap
    return work


def _probe_outgoing_rays(v4: DecodedV4Field, pin: CanvasPin, r_probe: float = 2.1) -> list[tuple[np.ndarray, int, float]]:
    """Sample a 16-angle ring around `pin` inside each angle's matching orientation bin to find outgoing branches."""
    h, w = v4.boundary.shape[:2]
    n_ang = 16
    scores = np.zeros(n_ang, dtype=np.float32)
    dirs = np.zeros((n_ang, 2), dtype=np.float64)
    bins = np.zeros(n_ang, dtype=np.int32)
    for m in range(n_ang):
        ang = m * (2.0 * math.pi / n_ang)
        ux, uy = math.cos(ang), math.sin(ang)
        dirs[m] = [ux, uy]
        b = _bin_from_vec(ux, uy)
        bins[m] = b
        px, py = pin.x + r_probe * ux, pin.y + r_probe * uy
        if 0.5 <= px <= w - 0.5 and 0.5 <= py <= h - 0.5:
            # Check both r_probe and r_probe + 0.9 to confirm an actual outgoing ridge (not a point blob)
            s1 = _sample_bin_ridge(v4.ridge_bins, b, px, py)
            s2 = _sample_bin_ridge(v4.ridge_bins, b, pin.x + (r_probe + 0.9) * ux, pin.y + (r_probe + 0.9) * uy)
            scores[m] = 0.6 * s1 + 0.4 * s2

    rays: list[tuple[np.ndarray, int, float]] = []
    for m in range(n_ang):
        sc = float(scores[m])
        if sc < 0.28:
            continue
        prev_s = float(scores[(m - 1) % n_ang])
        next_s = float(scores[(m + 1) % n_ang])
        if sc >= prev_s and sc >= next_s:
            # Refine angle via 3-point parabolic interpolation around the peak
            denom = prev_s - 2.0 * sc + next_s
            delta = 0.5 * (prev_s - next_s) / denom if abs(denom) > 1e-6 else 0.0
            delta = float(np.clip(delta, -0.45, 0.45))
            ang_ref = (m + delta) * (2.0 * math.pi / n_ang)
            u_ref = np.array([math.cos(ang_ref), math.sin(ang_ref)], dtype=np.float64)
            rays.append((u_ref, _bin_from_vec(u_ref[0], u_ref[1]), sc))
    return rays


def _march_oriented_ridge(
    v4: DecodedV4Field,
    start_xy: np.ndarray,
    init_dir: np.ndarray,
    init_bin: int,
    start_pin_id: int,
    pin_xy: np.ndarray,
    pin_tree: cKDTree | None,
    step_h: float = 0.80,
    max_steps: int = 1600,
) -> tuple[np.ndarray, int, bool]:
    """Deterministic 2nd-order curvature-guided ridge march inside active orientation bin `{b-1, b, b+1}`."""
    h, w = v4.boundary.shape[:2]
    w_f, h_f = float(w), float(h)
    pts = [start_xy.copy()]
    cur = start_xy + 1.4 * init_dir
    v_cur = unit(init_dir)
    b_cur = init_bin
    end_pin_id = -1
    closed_loop = False

    # Parabolic orthogonal centering offsets
    for st in range(max_steps):
        if cur[0] <= 0.6 or cur[0] >= w_f - 0.6 or cur[1] <= 0.6 or cur[1] >= h_f - 0.6:
            pts.append(np.array([np.clip(cur[0], 0.0, w_f), np.clip(cur[1], 0.0, h_f)], dtype=np.float64))
            break

        # Check hit on a typed node!
        if pin_tree is not None and len(pin_xy) > 0:
            d_n, idx_n = pin_tree.query(cur, k=1)
            idx_n = int(idx_n)
            if float(d_n) <= 1.85:
                if idx_n != start_pin_id and st >= 1:
                    pts.append(pin_xy[idx_n].copy())
                    end_pin_id = idx_n
                    break
                if idx_n == start_pin_id and st >= 8:
                    pts.append(pin_xy[idx_n].copy())
                    end_pin_id = idx_n
                    closed_loop = True
                    break

        # Check closed loop closure (when started from an unvisited non-pin seed)
        if start_pin_id < 0 and st >= 10 and float(np.hypot(*(cur - start_xy))) <= 1.5:
            closed_loop = True
            break

        # Check ridge support in active orientation bin
        r_val = _sample_bin_ridge(v4.ridge_bins, b_cur, cur[0], cur[1])
        if r_val < 0.16:
            # Check if a node sits just 1.0..2.6 px ahead along v_cur!
            if pin_tree is not None and len(pin_xy) > 0:
                ahead = cur + 1.2 * v_cur
                d_a, idx_a = pin_tree.query(ahead, k=1)
                if float(d_a) <= 2.3 and (int(idx_a) != start_pin_id or st >= 8):
                    pts.append(pin_xy[int(idx_a)].copy())
                    end_pin_id = int(idx_a)
            break

        # 1. Sub-pixel orthogonal centering WITHOUT bilinear integer-pixel tent snapping or Voronoi jumps!
        n_cur = np.array([-v_cur[1], v_cur[0]], dtype=np.float64)
        d_nearest_pin = float(pin_tree.query(cur, k=1)[0]) if (pin_tree is not None and len(pin_xy) > 0) else 99.0
        if d_nearest_pin > 2.2:
            off_c = _subpixel_crest_normal_offset(v4, b_cur, cur, n_cur)
            cur = cur + 0.65 * off_c * n_cur
        else:
            rm = _sample_bin_ridge(v4.ridge_bins, b_cur, cur[0] - 0.85 * n_cur[0], cur[1] - 0.85 * n_cur[1])
            rp = _sample_bin_ridge(v4.ridge_bins, b_cur, cur[0] + 0.85 * n_cur[0], cur[1] + 0.85 * n_cur[1])
            cur = cur + float(np.clip(0.22 * (rp - rm), -0.18, 0.18)) * n_cur

        pts.append(cur.copy())

        # 2. Update tangent direction (branch-cut-free nematic alignment!) + curvature vector `κ⃗`!
        kx_c = _sample_bilinear(v4.kx, cur[0], cur[1])
        ky_c = _sample_bilinear(v4.ky, cur[0], cur[1])
        k_vec = np.array([kx_c, ky_c], dtype=np.float64)

        if d_nearest_pin > 2.2:
            t_fld = _sample_director_aligned(v4.tx, v4.ty, cur[0], cur[1], v_cur)
            if float(t_fld @ v_cur) >= 0.72:
                v_cur = unit(0.42 * v_cur + 0.58 * t_fld)
        else:
            # Inside junction neighborhood: steer purely via smooth bin-ridge angle probe (±18°) so we NEVER jump onto a crossing wall!
            best_v = v_cur
            best_s = -1.0
            for da_deg in (-18.0, -9.0, 0.0, 9.0, 18.0):
                ra = math.radians(da_deg)
                ca, sa = math.cos(ra), math.sin(ra)
                vc = np.array([ca * v_cur[0] - sa * v_cur[1], sa * v_cur[0] + ca * v_cur[1]], dtype=np.float64)
                sc = _sample_bin_ridge(v4.ridge_bins, b_cur, cur[0] + step_h * vc[0], cur[1] + step_h * vc[1])
                if sc > best_s:
                    best_s = sc
                    best_v = vc
            v_cur = unit(0.6 * v_cur + 0.4 * best_v)

        # 3. Second-order curvature-guided predictor: `p_next = p + h*t + 0.5*h^2*k_vec`
        k_clamp = k_vec if float(np.hypot(*k_vec)) <= 0.35 else unit(k_vec) * 0.35
        cur = cur + step_h * v_cur + 0.5 * (step_h ** 2) * k_clamp
        v_cur = unit(v_cur + step_h * k_clamp)
        b_cur = _bin_from_vec(v_cur[0], v_cur[1])

    return np.asarray(pts, dtype=np.float64), end_pin_id, closed_loop


def _fit_closed_form_cubic(
    pts: np.ndarray,
    t0: np.ndarray,
    t3: np.ndarray,
    tol: float,
    depth: int = 0,
) -> tuple[list[BezierSegment], float]:
    """Closed-form `2x2` handle-length Cubic Bézier compiler with fixed endpoint tangents `(t0, t3)`."""
    p0, p3 = pts[0].copy(), pts[-1].copy()
    chord = p3 - p0
    c_len = float(np.hypot(chord[0], chord[1]))
    if len(pts) <= 2 or c_len < 0.3:
        return [BezierSegment("L", np.array([p0, p3], dtype=float))], 0.0

    cum = chord_lengths(pts)
    tot = max(float(cum[-1]), c_len)
    t_vec = np.clip(cum / max(float(cum[-1]), 1e-9), 0.0, 1.0)
    lim = min(0.85 * tot + 1.5, 1.20 * c_len + 2.0)

    al1 = 0.35 * c_len
    al2 = 0.35 * c_len
    dense_g = np.linspace(0.0, 1.0, 65)

    for it in range(2):
        b0 = ((1.0 - t_vec) ** 3) + 3.0 * ((1.0 - t_vec) ** 2) * t_vec
        b3 = 3.0 * (1.0 - t_vec) * (t_vec ** 2) + (t_vec ** 3)
        phi1 = 3.0 * ((1.0 - t_vec) ** 2) * t_vec
        phi2 = 3.0 * (1.0 - t_vec) * (t_vec ** 2)
        rem = pts - np.outer(b0, p0) - np.outer(b3, p3)
        a1 = np.outer(phi1, t0)
        a2 = np.outer(phi2, t3)
        c11 = float((a1 * a1).sum()) + 1e-8
        c12 = float((a1 * a2).sum())
        c22 = float((a2 * a2).sum()) + 1e-8
        r1 = float((a1 * rem).sum())
        r2 = float((a2 * rem).sum())
        det = c11 * c22 - c12 * c12
        if abs(det) > 1e-10:
            al1 = float(np.clip((r1 * c22 - r2 * c12) / det, 0.04 * c_len, lim))
            al2 = float(np.clip((c11 * r2 - c12 * r1) / det, 0.04 * c_len, lim))
        if it == 0:
            ctrl_tmp = np.array([p0, p0 + al1 * t0, p3 + al2 * t3, p3], dtype=float)
            _, nn_i = cKDTree(eval_cubic(ctrl_tmp, dense_g)).query(pts, k=1)
            t_proj = dense_g[nn_i]
            t_proj[0], t_proj[-1] = 0.0, 1.0
            t_vec = np.maximum.accumulate(0.20 * t_vec + 0.80 * t_proj)
            t_vec = np.clip(t_vec / max(float(t_vec[-1]), 1e-9), 0.0, 1.0)

    ctrl = np.array([p0, p0 + al1 * t0, p3 + al2 * t3, p3], dtype=float)
    b_dense = eval_cubic(ctrl, dense_g)
    d_p2b, _ = cKDTree(b_dense).query(pts, k=1)
    d_b2p, _ = cKDTree(pts).query(b_dense, k=1)
    err = max(float(np.max(d_p2b)), float(np.max(d_b2p)))
    if err <= tol or depth >= 4 or len(pts) < 6:
        return [BezierSegment("C", ctrl)], err

    # Split at max-error interior index and preserve G1 tangent continuity at the split point!
    mid_i = int(np.argmax(d_p2b[1:-1])) + 1
    mid_i = max(2, min(len(pts) - 3, mid_i))
    t_mid = unit(pts[min(len(pts) - 1, mid_i + 2)] - pts[max(0, mid_i - 2)])
    segs_l, err_l = _fit_closed_form_cubic(pts[: mid_i + 1], t0, -t_mid, tol, depth + 1)
    segs_r, err_r = _fit_closed_form_cubic(pts[mid_i:], t_mid, t3, tol, depth + 1)
    return segs_l + segs_r, max(err_l, err_r)


def _compile_traced_edge(edge: TracedEdge, bezier_tol: float = 0.34) -> CompiledBezierCurve:
    """Compile a traced edge into exact `L` or minimal `G1`-locked `C` segments."""
    if edge.is_closed_loop:
        work = edge.pts[:-1] if len(edge.pts) > 3 and np.allclose(edge.pts[0], edge.pts[-1], atol=0.8) else edge.pts
        work = _taubin_smooth(work, True, passes=3)
        edge.pts = work
        n = len(work)
        perim = float(chord_lengths(np.vstack([work, work[0]]))[-1])
        n_q = 4 if perim <= 220.0 else 6
        idxs = [int(round(q * n / n_q)) % n for q in range(n_q)]
        kw_l = max(2, min(4, n // 8))
        segs: list[BezierSegment] = []
        max_e = 0.0
        for q in range(n_q):
            i0 = idxs[q]
            i1 = idxs[(q + 1) % n_q]
            sub = work[i0 : i1 + 1] if i1 > i0 else np.vstack([work[i0:], work[: i1 + 1]])
            if len(sub) < 2:
                continue
            t_s = unit(work[(i0 + kw_l) % n] - work[(i0 - kw_l) % n])
            t_e = -unit(work[(i1 + kw_l) % n] - work[(i1 - kw_l) % n])
            q_segs, q_e = _fit_closed_form_cubic(sub, t_s, t_e, tol=bezier_tol, depth=0)
            segs.extend(q_segs)
            max_e = max(max_e, q_e)
        if segs:
            segs[0].ctrl[0] = work[idxs[0]].copy()
            segs[-1].ctrl[-1] = work[idxs[0]].copy()
        bp = BezierPath(start=work[idxs[0]].copy(), segments=segs, closed=True)
        return CompiledBezierCurve(edge.edge_id, -1, -1, bp, True, False, max_e, edge.mean_heat)

    pts = edge.pts
    p0, p3 = pts[0].copy(), pts[-1].copy()
    if edge.mode == "straight_line" or len(pts) <= 2:
        bp = BezierPath(start=p0, segments=[BezierSegment("L", np.array([p0, p3], dtype=float))], closed=False)
        return CompiledBezierCurve(edge.edge_id, edge.start_pin_id, edge.end_pin_id, bp, False, True, 0.0, edge.mean_heat)

    pts = _taubin_smooth(pts, False, passes=3)
    edge.pts = pts
    k_look = min(4, len(pts) - 1)
    t0 = edge.g1_tan_start.copy() if edge.g1_tan_start is not None else unit(pts[k_look] - pts[0])
    t3 = edge.g1_tan_end.copy() if edge.g1_tan_end is not None else unit(pts[max(0, len(pts) - 1 - k_look)] - pts[-1])
    segs, err = _fit_closed_form_cubic(pts, t0, t3, tol=bezier_tol, depth=0)
    segs[0].ctrl[0] = p0.copy()
    segs[-1].ctrl[-1] = p3.copy()
    bp = BezierPath(start=p0, segments=segs, closed=False)
    return CompiledBezierCurve(edge.edge_id, edge.start_pin_id, edge.end_pin_id, bp, False, len(segs) == 1, err, edge.mean_heat)


def build_v4_traced_canvas(
    v4: DecodedV4Field,
    bezier_tol: float = 0.34,
    *,
    use_cpp: bool = True,
) -> TranslationCanvas:
    """Build a `TranslationCanvas`-compatible graph strictly from v4's 21-channel structured neural field.

    Defaults to the native C++17 engine (`core/_field_tracer_cpp.dll`) for ~50-100x faster O(1) spatial-grid
    tracing and exact non-distorting K2/K3 handling, with automatic fallback to Python if `use_cpp=False`.
    """
    h, w = v4.boundary.shape[:2]
    w_f, h_f = float(w), float(h)

    pins, raw_c0_cnt = _extract_typed_nodes(v4)
    if use_cpp:
        from .field_tracer_cpp import is_cpp_available, trace_v4_canvas_cpp
        if is_cpp_available():
            return trace_v4_canvas_cpp(v4, pins, raw_c0_cnt, bezier_tol=bezier_tol)

    pin_xy = np.array([[p.x, p.y] for p in pins], dtype=np.float64) if pins else np.zeros((0, 2), dtype=np.float64)
    pin_tree = cKDTree(pin_xy) if len(pin_xy) > 0 else None

    # Per-orientation-bin visited bitmap `(8, H, W)` to prevent duplicate traces of the same branch!
    visited = np.zeros((V4_NUM_ORIENT_BINS, h, w), dtype=bool)

    def _mark_visited(pts: np.ndarray) -> None:
        if len(pts) < 2:
            return
        diffs = np.diff(pts, axis=0)
        for k in range(len(pts) - 1):
            b = _bin_from_vec(float(diffs[k, 0]), float(diffs[k, 1]))
            ix, iy = int(round(pts[k, 0] - 0.5)), int(round(pts[k, 1] - 0.5))
            if 0 <= ix < w and 0 <= iy < h:
                y0, y1 = max(0, iy - 1), min(h, iy + 2)
                x0, x1 = max(0, ix - 1), min(w, ix + 2)
                visited[b, y0:y1, x0:x1] = True
                visited[(b - 1) % V4_NUM_ORIENT_BINS, y0:y1, x0:x1] = True
                visited[(b + 1) % V4_NUM_ORIENT_BINS, y0:y1, x0:x1] = True

    def _find_or_add_pin(xy: np.ndarray, kind: str, is_c0: bool) -> int:
        px, py = float(np.clip(xy[0], 0.0, w_f)), float(np.clip(xy[1], 0.0, h_f))
        if px <= 1.2:
            px, kind, is_c0 = 0.0, "border", False
        elif px >= w_f - 1.2:
            px, kind, is_c0 = w_f, "border", False
        if py <= 1.2:
            py, kind, is_c0 = 0.0, "border", False
        elif py >= h_f - 1.2:
            py, kind, is_c0 = h_f, "border", False
        for p in pins:
            if math.hypot(p.x - px, p.y - py) <= 1.85:
                return p.pin_id
        pid = len(pins)
        pins.append(CanvasPin(pid, px, py, kind, is_c0_sharp=is_c0, corner_score=0.0))
        return pid

    edges: list[TracedEdge] = []
    # Deduplicate same-ridge traces via `(min_pid, max_pid)` + midpoint proximity check
    pair_midpoints: dict[tuple[int, int], list[np.ndarray]] = {}

    def _is_dup_edge(u_pid: int, v_pid: int, pts: np.ndarray) -> bool:
        key = (min(u_pid, v_pid), max(u_pid, v_pid))
        mid = pts[len(pts) // 2]
        for prev_mid in pair_midpoints.get(key, []):
            if float(np.hypot(*(mid - prev_mid))) <= 1.6:
                return True
        return False

    def _visited_interior_ratio(pts: np.ndarray) -> float:
        if len(pts) < 10:
            return 0.0
        diffs = np.diff(pts, axis=0)
        hits = 0
        total = 0
        for k in range(3, len(pts) - 3):
            b = _bin_from_vec(float(diffs[k, 0]), float(diffs[k, 1]))
            ix, iy = int(round(pts[k, 0] - 0.5)), int(round(pts[k, 1] - 0.5))
            if 0 <= ix < w and 0 <= iy < h:
                total += 1
                if visited[b, iy, ix]:
                    hits += 1
        return float(hits) / float(total) if total > 0 else 0.0

    def _register_edge(u_pid: int, v_pid: int, pts: np.ndarray, is_loop: bool) -> None:
        if len(pts) < 2:
            return
        if not is_loop and u_pid >= 0 and v_pid == u_pid:
            if len(pts) >= 8:
                is_loop = True
                u_pid, v_pid = -1, -1
            else:
                return
        if not is_loop and u_pid >= 0 and v_pid >= 0 and _is_dup_edge(u_pid, v_pid, pts):
            return
        if len(pts) >= 10 and _visited_interior_ratio(pts) >= 0.85:
            return
        xs = np.clip(pts[:, 0] - 0.5, 0.0, w - 1.0)
        ys = np.clip(pts[:, 1] - 0.5, 0.0, h - 1.0)
        km = map_coordinates(v4.kappa_mag, [ys, xs], order=1, mode="nearest")
        bh = float(np.mean(map_coordinates(v4.boundary, [ys, xs], order=1, mode="nearest")))
        eid = len(edges)
        edges.append(TracedEdge(eid, u_pid, v_pid, pts, km, bh, is_closed_loop=is_loop))
        if not is_loop and u_pid >= 0 and v_pid >= 0:
            key = (min(u_pid, v_pid), max(u_pid, v_pid))
            pair_midpoints.setdefault(key, []).append(pts[len(pts) // 2].copy())
            pins[u_pid].incident_curve_ids.append(eid)
            if v_pid != u_pid:
                pins[v_pid].incident_curve_ids.append(eid)
        _mark_visited(pts)

    # Stage 2A: Launch deterministic traces from every typed node (junction -> corner -> g1)
    n_initial_pins = len(pins)
    for pid in range(n_initial_pins):
        pin = pins[pid]
        rays = _probe_outgoing_rays(v4, pin, r_probe=2.1)
        for u_dir, b_init, _ in rays:
            # Skip if this exact outgoing ray was already traced from the opposite node!
            probe_pt = pin.xy + 2.4 * u_dir
            ix, iy = int(round(probe_pt[0] - 0.5)), int(round(probe_pt[1] - 0.5))
            if 0 <= ix < w and 0 <= iy < h and visited[b_init, iy, ix]:
                continue
            pts, end_pid, is_loop = _march_oriented_ridge(
                v4, pin.xy, u_dir, b_init, pid, pin_xy, pin_tree, step_h=0.80
            )
            if len(pts) < 3 and end_pid < 0:
                continue
            if end_pid < 0:
                end_pid = _find_or_add_pin(pts[-1], "t_snap", False)
                pts[-1] = pins[end_pid].xy.copy()
            if end_pid == pid:
                if len(pts) >= 8:
                    _register_edge(-1, -1, pts, is_loop=True)
                continue
            _register_edge(pid, end_pid, pts, is_loop=False)

    # Stage 2B: Short crowded node-to-node orientation-verified bridges (`1.4..4.8 px`, e.g. Hope's eye crotch & nose!)
    if n_initial_pins >= 2:
        init_xy = pin_xy[:n_initial_pins]
        init_tree = cKDTree(init_xy)
        for ia in range(n_initial_pins):
            pa = pins[ia]
            for ib in init_tree.query_ball_point(init_xy[ia], r=4.8):
                if ib <= ia:
                    continue
                pb = pins[int(ib)]
                d_ab = float(np.hypot(pa.x - pb.x, pa.y - pb.y))
                if d_ab < 1.3:
                    continue
                key = (ia, int(ib))
                if key in pair_midpoints:
                    continue
                b_ab = _bin_from_vec(pb.x - pa.x, pb.y - pa.y)
                ts = np.linspace(0.20, 0.80, 5)
                vals = [_sample_bin_ridge(v4.ridge_bins, b_ab, (1 - t) * pa.x + t * pb.x, (1 - t) * pa.y + t * pb.y) for t in ts]
                if min(vals) >= 0.36 and float(np.mean(vals)) >= 0.48:
                    pts_ab = np.vstack([pa.xy, 0.5 * (pa.xy + pb.xy), pb.xy])
                    _register_edge(ia, int(ib), pts_ab, is_loop=False)

    # Stage 2C: Trace unvisited cornerless closed loops (`Circle`, `Egg`, `Droplet`, smooth loops with 0 nodes)
    max_bin_val = np.max(v4.ridge_bins, axis=0)
    max_bin_idx = np.argmax(v4.ridge_bins, axis=0)
    seed_ys, seed_xs = np.nonzero(max_bin_val >= 0.50)
    if len(seed_ys) > 0:
        order = np.argsort(-max_bin_val[seed_ys, seed_xs])
        # Refresh pin_tree to include any t_snap pins
        pin_xy_all = np.array([[p.x, p.y] for p in pins], dtype=np.float64) if pins else np.zeros((0, 2), dtype=np.float64)
        pin_tree_all = cKDTree(pin_xy_all) if len(pin_xy_all) > 0 else None
        for idx_s in order[::3]:
            sy, sx = int(seed_ys[idx_s]), int(seed_xs[idx_s])
            sb = int(max_bin_idx[sy, sx])
            if visited[sb, sy, sx]:
                continue
            sx_f, sy_f = sx + 0.5 + float(v4.dx[sy, sx]), sy + 0.5 + float(v4.dy[sy, sx])
            seed_pt = np.array([sx_f, sy_f], dtype=np.float64)
            u_fwd = np.array([float(v4.tx[sy, sx]), float(v4.ty[sy, sx])], dtype=np.float64)
            if float(np.hypot(*u_fwd)) < 0.5:
                ang = sb * (math.pi / V4_NUM_ORIENT_BINS)
                u_fwd = np.array([math.cos(ang), math.sin(ang)], dtype=np.float64)
            else:
                u_fwd = unit(u_fwd)
            pts_f, ep_f, is_cl = _march_oriented_ridge(v4, seed_pt, u_fwd, sb, -1, pin_xy_all, pin_tree_all, step_h=0.80)
            if is_cl and len(pts_f) >= 8:
                _register_edge(-1, -1, pts_f, is_loop=True)
                continue
            pts_b, ep_b, _ = _march_oriented_ridge(v4, seed_pt, -u_fwd, sb, -1, pin_xy_all, pin_tree_all, step_h=0.80)
            full_pts = np.vstack([pts_b[::-1], pts_f[1:]]) if len(pts_b) > 1 else pts_f
            if len(full_pts) < 5:
                _mark_visited(full_pts)
                continue
            if ep_b < 0 and ep_f < 0 and float(np.hypot(*(full_pts[0] - full_pts[-1]))) <= 2.4:
                _register_edge(-1, -1, full_pts, is_loop=True)
            else:
                u_pid = ep_b if ep_b >= 0 else _find_or_add_pin(full_pts[0], "t_snap", False)
                v_pid = ep_f if ep_f >= 0 else _find_or_add_pin(full_pts[-1], "t_snap", False)
                full_pts[0] = pins[u_pid].xy.copy()
                full_pts[-1] = pins[v_pid].xy.copy()
                if u_pid == v_pid:
                    _register_edge(-1, -1, full_pts, is_loop=True)
                else:
                    _register_edge(u_pid, v_pid, full_pts, is_loop=False)

    # Step 3: Curvature-driven Straight-Line vs Curve classification!
    for e in edges:
        if e.is_closed_loop or (e.start_pin_id >= 0 and e.start_pin_id == e.end_pin_id):
            e.is_closed_loop = True
            e.mode = "closed_loop"
            continue
        p0, p3 = e.pts[0], e.pts[-1]
        chord = p3 - p0
        c_len = float(np.hypot(*chord))
        arc_len = float(np.sum(np.hypot(np.diff(e.pts[:, 0]), np.diff(e.pts[:, 1]))))
        if len(e.pts) <= 3 or (c_len < 2.0 and arc_len < 3.5):
            e.mode = "straight_line"
            continue
        if c_len < 1e-6:
            e.mode = "curve"
            continue
        u_c = chord / c_len
        n_c = np.array([-u_c[1], u_c[0]])
        max_dev = float(np.max(np.abs((e.pts - p0) @ n_c)))
        # Exclude 2 end samples where junction/G1 curvature blends slightly
        k_int = e.k_mag[2:-2] if len(e.k_mag) > 6 else e.k_mag
        k_med = float(np.median(k_int))
        if (k_med < 0.018 and max_dev <= 0.55) or max_dev <= 0.28:
            e.mode = "straight_line"
        else:
            e.mode = "curve"

    # Refine pins touching straight lines (exact line-line intersection & G1 axis projection!)
    st_axes: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for e in edges:
        if e.mode == "straight_line" and len(e.pts) >= 4:
            sp = e.pts[1:-1]
            mu = sp.mean(axis=0)
            c = sp - mu[None, :]
            _, vecs = np.linalg.eigh((c.T @ c) / float(len(sp)))
            d_ax = vecs[:, 1]
            if float(d_ax @ (e.pts[-1] - e.pts[0])) < 0.0:
                d_ax = -d_ax
            st_axes[e.edge_id] = (mu, d_ax)

    for p in pins:
        if p.kind == "border" or not p.incident_curve_ids:
            continue
        inc_st = [eid for eid in p.incident_curve_ids if eid in st_axes]
        if len(inc_st) == 2:
            mu1, d1 = st_axes[inc_st[0]]
            mu2, d2 = st_axes[inc_st[1]]
            am = np.column_stack([d1, -d2])
            det = float(am[0, 0] * am[1, 1] - am[0, 1] * am[1, 0])
            if abs(det) >= 0.18:
                sol = np.linalg.solve(am, mu2 - mu1)
                inter = mu1 + sol[0] * d1
                if float(np.hypot(*(inter - p.xy))) <= 1.8:
                    p.x, p.y = float(np.clip(inter[0], 0.0, w_f)), float(np.clip(inter[1], 0.0, h_f))
        elif len(inc_st) == 1 and p.kind == "g1_transition":
            mu1, d1 = st_axes[inc_st[0]]
            proj = mu1 + float((p.xy - mu1) @ d1) * d1
            if float(np.hypot(*(proj - p.xy))) <= 2.2:
                p.x, p.y = float(np.clip(proj[0], 0.0, w_f)), float(np.clip(proj[1], 0.0, h_f))

    # Sync endpoints & assign exact G1 tangent locks from incident straight_line edges!
    for e in edges:
        if not e.is_closed_loop:
            if e.start_pin_id >= 0:
                e.pts[0] = pins[e.start_pin_id].xy.copy()
            if e.end_pin_id >= 0:
                e.pts[-1] = pins[e.end_pin_id].xy.copy()

    for e in edges:
        if e.mode != "curve" or e.is_closed_loop:
            continue
        ch_v = e.pts[-1] - e.pts[0]
        if e.start_pin_id >= 0 and pins[e.start_pin_id].kind == "g1_transition":
            for eid_a in pins[e.start_pin_id].incident_curve_ids:
                if eid_a != e.edge_id and edges[eid_a].mode == "straight_line":
                    ea = edges[eid_a]
                    u_in = unit(ea.pts[-1] - ea.pts[0]) if ea.end_pin_id == e.start_pin_id else unit(ea.pts[0] - ea.pts[-1])
                    if float(u_in @ ch_v) > 0.10:
                        e.g1_tan_start = u_in
                        break
        if e.end_pin_id >= 0 and pins[e.end_pin_id].kind == "g1_transition":
            for eid_a in pins[e.end_pin_id].incident_curve_ids:
                if eid_a != e.edge_id and edges[eid_a].mode == "straight_line":
                    ea = edges[eid_a]
                    u_bk = unit(ea.pts[0] - ea.pts[-1]) if ea.start_pin_id == e.end_pin_id else unit(ea.pts[-1] - ea.pts[0])
                    if float(u_bk @ (-ch_v)) > 0.10:
                        e.g1_tan_end = u_bk
                        break

    # Step 4: Compile every traced edge to exact L / C and package as `TranslationCanvas` for seamless `cavity_vec` integration!
    fourier_stubs: list[FourierCanvasCurve] = []
    compiled: list[CompiledBezierCurve] = []
    for e in edges:
        cc = _compile_traced_edge(e, bezier_tol=bezier_tol)
        compiled.append(cc)
        fc_mode = "straight_line" if e.mode == "straight_line" else ("elliptic_fourier" if e.is_closed_loop else "pinned_sine")
        fourier_stubs.append(FourierCanvasCurve(
            curve_id=e.edge_id,
            mode=fc_mode,
            start_pin_id=e.start_pin_id,
            end_pin_id=e.end_pin_id,
            p_start=e.pts[0].copy(),
            p_end=e.pts[-1].copy(),
            coeffs_sin=np.zeros((0, 2), dtype=np.float64),
            efd_a0=None,
            efd_cos=None,
            scatter_pts=e.pts,
            scatter_wts=np.ones(len(e.pts), dtype=np.float64),
            fourier_fit_rmse_px=cc.max_compile_err_px,
            g1_tan_start=e.g1_tan_start,
            g1_tan_end=e.g1_tan_end,
        ))

    open_cc = [c for c in compiled if not c.is_closed_loop]
    single_ratio = float(sum(1 for c in open_cc if c.converted_in_single_segment)) / float(len(open_cc)) if open_cc else 1.0
    straight_cnt = sum(1 for e in edges if e.mode == "straight_line")

    return TranslationCanvas(
        width=w,
        height=h,
        pins=pins,
        fourier_curves=fourier_stubs,
        compiled_curves=compiled,
        cnn_breakpoint_count=raw_c0_cnt,
        single_segment_ratio=single_ratio,
        straight_line_count=straight_cnt,
    )


__all__ = [
    "TracedEdge",
    "build_v4_traced_canvas",
]
