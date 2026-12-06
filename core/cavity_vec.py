"""Translation-Canvas Powered Closed Line & Chamber Cavity Engine (`core/cavity_vec.py`).

Pipeline:
  1. `BoundaryContourNet` ONNX inference (`boundary, corner, dx, dy, tx, ty, fg_cov, slit, thickness`).
  2. `TranslationCanvas` (`core.translation_canvas:build_translation_canvas`):
     - Rigid `C0` Anchor Pins strictly from CNN `corner` peaks (`1-to-1` breakpoint alignment),
     - Directed float scatter clustering `(x, y, theta_dir)` via Mutual `(1-in, 1-out)` matching,
     - Analytic **Pinned Fourier Sine Series** (open curves) & **Elliptic Fourier Series** (closed loops),
     - Closed-form `SINE_TO_BEZIER_MATRIX` compilation to Cubic Bézier curves.
  3. Planar Cavity Assembly (`shapely.node` + `polygonize_full`) & Fourier-to-Bézier Ring Compilation:
     - Every closed cavity ring & wrapped hairline filament is compiled via Fourier -> Cubic Bézier
       with sharp corners locked strictly to Canvas `C0` Pins (`zero` direct scatter Bézier fitting!),
     - Colored purely with semantic audit palettes (`stroke_cavity` vs `chamber_cavity`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from shapely import MultiLineString, STRtree, node as shapely_node
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.ops import linemerge, polygonize_full
from shapely.validation import make_valid

from .bezier import BezierPath, BezierSegment, chord_lengths, fmt_coord, unit
from .bezier_stitch import BezierStitcher, sample_path_with_param
from .boundary_net import DecodedBoundaryField, infer_boundary_field_onnx
from .pipeline import DEFAULT_BOUNDARY_WEIGHTS, _normalize_input_rgb
from .translation_canvas import (
    TranslationCanvas,
    build_translation_canvas,
    compile_fourier_curve_to_bezier,
    fit_elliptic_fourier_loop,
    fit_pinned_sine_curve,
)

NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", NS)

STROKE_CAVITY_PALETTE = (
    "#1d4ed8",  # Royal Blue
    "#0f766e",  # Deep Teal
    "#6d28d9",  # Vivid Violet
    "#be123c",  # Crimson Rose
    "#0369a1",  # Ocean Cyan
    "#4338ca",  # Indigo
    "#b45309",  # Deep Amber
    "#15803d",  # Forest Emerald
)

CHAMBER_CAVITY_PALETTE = (
    "#fef3c7",  # Soft Amber
    "#dbeafe",  # Soft Sky
    "#dcfce7",  # Soft Mint
    "#fce7f3",  # Soft Pink
    "#ede9fe",  # Soft Lavender
    "#ffedd5",  # Soft Apricot
    "#cffafe",  # Soft Aqua
    "#f3e8ff",  # Soft Lilac
)


@dataclass
class LineMembershipTag:
    line_id: int
    role: str
    tangent_xy: tuple[float, float]


@dataclass
class HeatmapAnchor:
    anchor_id: int
    x: float
    y: float
    kind: str
    is_c0_sharp: bool
    corner_score: float = 0.0
    line_tags: list[LineMembershipTag] = field(default_factory=list)

    @property
    def xy(self) -> np.ndarray:
        return np.array([self.x, self.y], dtype=float)


@dataclass
class FittedHeatmapCurve:
    line_id: int
    start_anchor_id: int
    end_anchor_id: int
    bezier_path: BezierPath
    ridge_pts: np.ndarray
    mean_heat: float
    max_fit_err_px: float
    converted_single_seg: bool = True
    is_closed_loop: bool = False


@dataclass
class LineCavity:
    cavity_id: str
    semantic_role: str                  # "stroke_cavity" | "chamber_cavity"
    semantic_hex: str
    outer_path: BezierPath
    hole_paths: list[BezierPath]
    vis_poly: Polygon | MultiPolygon
    area_px: float
    slenderness_px: float
    c0_corners_xy: list[tuple[float, float]]
    boundary_line_ids: list[int]

    @property
    def uses_evenodd(self) -> bool:
        return len(self.hole_paths) > 0

    def to_svg_d(self) -> str:
        parts = [self.outer_path.to_svg_d()]
        for hp in self.hole_paths:
            parts.append(hp.to_svg_d())
        return " ".join(parts)


@dataclass
class FocusedRidgeField:
    scale: int
    ridge_2x: np.ndarray
    b_2x: np.ndarray


@dataclass
class CavityVectorOutput:
    width: int
    height: int
    translation_canvas: TranslationCanvas
    anchors: list[HeatmapAnchor]
    curves: list[FittedHeatmapCurve]
    cavities: list[LineCavity]
    cavity_svg: str
    wireframe_svg: str
    boundary_field: DecodedBoundaryField
    focused_field: FocusedRidgeField
    metrics: dict[str, float | int]
    open_centerlines: list[BezierPath] = field(default_factory=list)


def build_focused_ridge_2x(b_field: DecodedBoundaryField) -> FocusedRidgeField:
    """Build `2x` (`0.5 px`) sub-pixel focused heatmap for Panel-2 visual audit."""
    h, w = b_field.boundary.shape[:2]
    s = 2
    h2, w2 = h * s, w * s
    b2 = cv2.resize(b_field.boundary, (w2, h2), interpolation=cv2.INTER_LINEAR)
    dx2 = cv2.resize(b_field.dx, (w2, h2), interpolation=cv2.INTER_LINEAR)
    dy2 = cv2.resize(b_field.dy, (w2, h2), interpolation=cv2.INTER_LINEAR)

    gx_grid, gy_grid = np.meshgrid(np.arange(w2, dtype=np.float32), np.arange(h2, dtype=np.float32))
    yy, xx = np.nonzero(b2 >= 0.12)
    wt = (b2[yy, xx] ** 1.4) * 0.38
    exact_x = np.clip((gx_grid[yy, xx] + 0.5) / float(s) + dx2[yy, xx], 0.0, float(w))
    exact_y = np.clip((gy_grid[yy, xx] + 0.5) / float(s) + dy2[yy, xx], 0.0, float(h))

    px = exact_x * float(s) - 0.5
    py = exact_y * float(s) - 0.5
    ix, iy = np.floor(px).astype(np.int32), np.floor(py).astype(np.int32)
    fx, fy = px - ix, py - iy

    acc_w = np.zeros((h2, w2), dtype=np.float32)
    for ox, wx in ((0, 1.0 - fx), (1, fx)):
        for oy, wy in ((0, 1.0 - fy), (1, fy)):
            np.add.at(acc_w, (np.clip(iy + oy, 0, h2 - 1), np.clip(ix + ox, 0, w2 - 1)), wt * wx * wy)
    return FocusedRidgeField(scale=s, ridge_2x=acc_w, b_2x=b2)


def _reverse_bezier_path(bp: BezierPath) -> BezierPath:
    if not bp.segments:
        return BezierPath(start=bp.start.copy(), segments=[], closed=bp.closed)
    end_pt = bp.segments[-1].ctrl[-1].copy()
    rev_segs = [BezierSegment(seg.kind, seg.ctrl[::-1].copy()) for seg in reversed(bp.segments)]
    return BezierPath(start=end_pt, segments=rev_segs, closed=bp.closed)


def _compile_ring_via_fourier(
    ring_coords: np.ndarray,
    c0_pins_xy: np.ndarray,
    c0_tree: cKDTree | None,
    g1_pins_xy: np.ndarray | None = None,
    g1_tree: cKDTree | None = None,
    bezier_tol: float = 0.26,
) -> tuple[BezierPath, list[tuple[float, float]]]:
    """Compile a closed polygon ring into `M ... C/L ... Z` strictly via Fourier / Distribution Model Selection!

    - `0` C0 & `0` G1 stops on ring -> **Elliptic Fourier Series (EFD)** -> smooth closed `C` segments (`0` red dots!)
    - `>= 1` C0 or G1 stops on ring -> per-span **PCA Straight Line (`L`) vs Pinned Sine (`C`)** compilation
      (`only true C0 stops are recorded in c0_xy_list as red dots; G1 stops split straight walls from rounded arcs seamlessly!`).
    """
    work = np.asarray(ring_coords, dtype=float)
    if len(work) > 3 and np.allclose(work[0], work[-1], atol=1e-4):
        work = work[:-1]
    if len(work) >= 3:
        d = np.hypot(np.diff(work[:, 0]), np.diff(work[:, 1]))
        work = work[np.r_[True, d >= 0.05]]
    n = len(work)
    if n < 3:
        return BezierPath(start=work[0], segments=[BezierSegment("L", np.array([work[0], work[-1]]))], closed=True), []

    raw_work = work.copy()
    closed_poly = np.vstack([work, work[0]])
    s_cum = chord_lengths(closed_poly)
    perim = float(s_cum[-1])
    if perim >= 2.0:
        n_uni = max(10, int(round(perim / 0.55)))
        st = np.linspace(0.0, perim, n_uni + 1)[:-1]
        work = np.column_stack([np.interp(st, s_cum, closed_poly[:, 0]), np.interp(st, s_cum, closed_poly[:, 1])])
        n = len(work)

    wts = np.ones(n, dtype=np.float64)

    pin_hits: dict[int, tuple[float, int]] = {}
    if c0_tree is not None and len(c0_pins_xy) > 0:
        dists, pids = c0_tree.query(work, k=1)
        for r_idx in range(n):
            dp = float(dists[r_idx])
            if dp <= 1.75:
                pid = int(pids[r_idx])
                if pid not in pin_hits or dp < pin_hits[pid][0]:
                    pin_hits[pid] = (dp, r_idx)

    all_stops: list[tuple[int, np.ndarray, bool]] = []
    used_idx: set[int] = set()
    for pid, (_, r_idx) in pin_hits.items():
        if r_idx not in used_idx:
            used_idx.add(r_idx)
            all_stops.append((r_idx, c0_pins_xy[pid].copy(), True))

    if g1_tree is not None and g1_pins_xy is not None and len(g1_pins_xy) > 0:
        g_hits: dict[int, tuple[float, int]] = {}
        g_dists, g_pids = g1_tree.query(work, k=1)
        for r_idx in range(n):
            dp = float(g_dists[r_idx])
            if dp <= 1.55:
                gid = int(g_pids[r_idx])
                if gid not in g_hits or dp < g_hits[gid][0]:
                    g_hits[gid] = (dp, r_idx)
        for gid, (_, r_idx) in g_hits.items():
            # Keep at least 3 samples away from an existing stop
            if any(min(abs(r_idx - ui), n - abs(r_idx - ui)) <= 2 for ui in used_idx):
                continue
            used_idx.add(r_idx)
            all_stops.append((r_idx, g1_pins_xy[gid].copy(), False))

    # Also preserve exact sharp corners (`turn >= 32°` in one step) of the already-compiled noded polygon ring
    # (`e.g. inner Shield corners & 90° chamber corners offset 3.5px inside outer CNN pins!`)
    nr = len(raw_work)
    if nr >= 3 and n >= 6:
        w_tree = cKDTree(work)
        for kr in range(nr):
            vin = raw_work[kr] - raw_work[kr - 1]
            vout = raw_work[(kr + 1) % nr] - raw_work[kr]
            lin = float(np.hypot(vin[0], vin[1]))
            lout = float(np.hypot(vout[0], vout[1]))
            if lin < 0.12 or lout < 0.12:
                continue
            cos_v = float(np.clip((vin[0] * vout[0] + vin[1] * vout[1]) / (lin * lout), -1.0, 1.0))
            if cos_v <= math.cos(math.radians(32.0)):
                _, r_idx_v = w_tree.query(raw_work[kr], k=1)
                r_idx = int(r_idx_v)
                if any(min(abs(r_idx - ui), n - abs(r_idx - ui)) <= 2 for ui in used_idx):
                    continue
                used_idx.add(r_idx)
                all_stops.append((r_idx, raw_work[kr].copy(), False))

    all_stops.sort(key=lambda item: item[0])
    c0_xy_list = [(float(pt[0]), float(pt[1])) for _, pt, is_sharp in all_stops if is_sharp]

    if len(all_stops) == 0:
        # Pure cornerless closed loop -> Elliptic Fourier Series -> Smooth Cubic Béziers!
        fc_loop = fit_elliptic_fourier_loop(0, work, wts)
        compiled_loop = compile_fourier_curve_to_bezier(fc_loop, bezier_tol=bezier_tol)
        return compiled_loop.bezier_path, []

    if len(all_stops) == 1:
        r0, p_pin, _ = all_stops[0]
        mid_r = (r0 + n // 2) % n
        stops = sorted([(r0, p_pin), (mid_r, work[mid_r].copy())], key=lambda x: x[0])
    else:
        stops = [(r_idx, pt) for r_idx, pt, _ in all_stops]

    k_s = len(stops)
    segs: list[BezierSegment] = []
    start_xy = stops[0][1].copy()

    fc_spans = []
    for m in range(k_s):
        i0, p_a = stops[m]
        i1, p_b = stops[(m + 1) % k_s]
        if i1 > i0:
            sub_p = work[i0 : i1 + 1].copy()
            sub_w = wts[i0 : i1 + 1].copy()
        else:
            sub_p = np.vstack([work[i0:], work[: i1 + 1]])
            sub_w = np.concatenate([wts[i0:], wts[: i1 + 1]])

        interior_p = sub_p[1:-1] if len(sub_p) > 2 else np.zeros((0, 2), dtype=np.float64)
        interior_w = sub_w[1:-1] if len(sub_w) > 2 else np.ones((1,), dtype=np.float64)
        fc_span = fit_pinned_sine_curve(m, m, (m + 1) % k_s, p_a, p_b, interior_p, interior_w if len(interior_w) > 0 else np.ones((1,)))
        fc_spans.append(fc_span)

    # Lock `G1` tangents where a curved arc smoothly continues an adjacent `straight_line` (`local chord dot >= 0.93`)!
    if k_s >= 2:
        for m in range(k_s):
            fc_cur = fc_spans[m]
            if fc_cur.mode != "pinned_sine" or len(fc_cur.scatter_pts) < 4:
                continue
            fc_prev = fc_spans[(m - 1) % k_s]
            if fc_prev.mode == "straight_line":
                u_in = unit(fc_prev.p_end - fc_prev.p_start)
                t_raw0 = unit(fc_cur.scatter_pts[min(3, len(fc_cur.scatter_pts) - 1)] - fc_cur.scatter_pts[0])
                if float(u_in @ t_raw0) >= 0.93:
                    fc_cur.g1_tan_start = u_in
            fc_next = fc_spans[(m + 1) % k_s]
            if fc_next.mode == "straight_line":
                u_back = unit(fc_next.p_start - fc_next.p_end)
                t_raw1 = unit(fc_cur.scatter_pts[max(0, len(fc_cur.scatter_pts) - 4)] - fc_cur.scatter_pts[-1])
                if float(u_back @ t_raw1) >= 0.93:
                    fc_cur.g1_tan_end = u_back

    for fc_span in fc_spans:
        comp_span = compile_fourier_curve_to_bezier(fc_span, bezier_tol=bezier_tol)
        segs.extend(comp_span.bezier_path.segments)

    if segs:
        segs[0].ctrl[0] = start_xy.copy()
        segs[-1].ctrl[-1] = start_xy.copy()
    return BezierPath(start=start_xy, segments=segs, closed=True), c0_xy_list


def _extract_cavities_from_translation_canvas(
    tc: TranslationCanvas,
    b_field: DecodedBoundaryField,
    bezier_tol: float = 0.26,
    exact_stitch: bool = True,
) -> tuple:
    """Convert `TranslationCanvas` compiled curves into closed `LineCavity` faces + anchor/curve records.

    `exact_stitch=True` (v4): face rings are stitched from the exact traced Bézier segments (`BezierStitcher`).
    `exact_stitch=False` (v3 legacy): face rings are re-fitted via `_compile_ring_via_fourier` (original v3 behaviour).
    """
    width, height = tc.width, tc.height
    w_f, h_f = float(width), float(height)

    anchors: list[HeatmapAnchor] = [
        HeatmapAnchor(p.pin_id, p.x, p.y, p.kind, p.is_c0_sharp, p.corner_score)
        for p in tc.pins
    ]
    curves: list[FittedHeatmapCurve] = []
    line_geoms: list[LineString] = []
    curve_lines: list[LineString] = []
    curve_ids: list[int] = []
    stitch_paths: list[BezierPath] = []
    stitch_samples: list[tuple[np.ndarray, np.ndarray]] = []

    for fc, cc in zip(tc.fourier_curves, tc.compiled_curves):
        pts_dense, u_dense = sample_path_with_param(cc.bezier_path, step=0.50)
        lid = len(curves)
        curves.append(FittedHeatmapCurve(
            line_id=lid,
            start_anchor_id=cc.start_pin_id,
            end_anchor_id=cc.end_pin_id,
            bezier_path=cc.bezier_path,
            ridge_pts=fc.scatter_pts,
            mean_heat=cc.mean_heat,
            max_fit_err_px=cc.max_compile_err_px,
            converted_single_seg=cc.converted_in_single_segment,
            is_closed_loop=cc.is_closed_loop,
        ))
        if cc.start_pin_id >= 0 and len(pts_dense) >= 2:
            d_s = unit(pts_dense[min(2, len(pts_dense) - 1)] - pts_dense[0])
            anchors[cc.start_pin_id].line_tags.append(LineMembershipTag(lid, "start", (float(d_s[0]), float(d_s[1]))))
        if cc.end_pin_id >= 0 and cc.end_pin_id != cc.start_pin_id and len(pts_dense) >= 2:
            d_e = unit(pts_dense[max(0, len(pts_dense) - 3)] - pts_dense[-1])
            anchors[cc.end_pin_id].line_tags.append(LineMembershipTag(lid, "end", (float(d_e[0]), float(d_e[1]))))

        if len(pts_dense) >= 2 and float(chord_lengths(pts_dense)[-1]) >= 0.4:
            ls = LineString(pts_dense)
            line_geoms.append(ls)
            curve_lines.append(ls)
            curve_ids.append(lid)
            stitch_paths.append(cc.bezier_path)
            stitch_samples.append((pts_dense, u_dense))

    c0_pins = [a for a in anchors if a.is_c0_sharp and a.kind != "border" and len(a.line_tags) > 0]
    c0_pins_xy = np.array([[a.x, a.y] for a in c0_pins], dtype=float) if c0_pins else np.zeros((0, 2), dtype=float)
    c0_tree = cKDTree(c0_pins_xy) if len(c0_pins_xy) > 0 else None

    g1_pins = [a for a in anchors if (not a.is_c0_sharp) and a.kind in ("g1_transition", "t_snap") and len(a.line_tags) > 0]
    g1_pins_xy = np.array([[a.x, a.y] for a in g1_pins], dtype=float) if g1_pins else np.zeros((0, 2), dtype=float)
    g1_tree = cKDTree(g1_pins_xy) if len(g1_pins_xy) > 0 else None

    border_ring = LineString([(0.0, 0.0), (w_f, 0.0), (w_f, h_f), (0.0, h_f), (0.0, 0.0)])
    line_geoms.append(border_ring)
    corners_b = [np.array(p, dtype=float) for p in ((0.0, 0.0), (w_f, 0.0), (w_f, h_f), (0.0, h_f))]
    border_bp = BezierPath(
        start=corners_b[0].copy(),
        segments=[BezierSegment("L", np.array([corners_b[i], corners_b[(i + 1) % 4]])) for i in range(4)],
        closed=True,
    )
    stitch_paths.append(border_bp)
    stitch_samples.append(sample_path_with_param(border_bp, step=0.50))

    noded = shapely_node(MultiLineString(line_geoms))
    polys_gc, cuts_gc, dangles_gc, _ = polygonize_full(noded)
    curve_tree = STRtree(curve_lines) if curve_lines else None
    stitcher = BezierStitcher(stitch_paths, stitch_samples, list(getattr(noded, "geoms", [])))

    # Include exact planar graph junctions (`degree >= 3` in `noded`, e.g. T-junction where a divider meets an inner frame wall)
    # in `g1_pins_xy` so chamber faces split cleanly at 90° T-corners without adding fake red dots!
    deg_map: dict[tuple[int, int], list[float]] = {}
    for gm in getattr(noded, "geoms", []):
        if isinstance(gm, LineString) and len(gm.coords) >= 2:
            c_arr = gm.coords
            for end_xy in (c_arr[0], c_arr[-1]):
                if end_xy[0] <= 0.2 or end_xy[0] >= w_f - 0.2 or end_xy[1] <= 0.2 or end_xy[1] >= h_f - 0.2:
                    continue
                key = (int(round(end_xy[0] * 10.0)), int(round(end_xy[1] * 10.0)))
                if key not in deg_map:
                    deg_map[key] = [1.0, float(end_xy[0]), float(end_xy[1])]
                else:
                    deg_map[key][0] += 1.0
    topo_juncs = [[v[1], v[2]] for v in deg_map.values() if v[0] >= 3.0]
    if topo_juncs:
        tj_arr = np.array(topo_juncs, dtype=float)
        g1_pins_xy = np.vstack([g1_pins_xy, tj_arr]) if len(g1_pins_xy) > 0 else tj_arr
        g1_tree = cKDTree(g1_pins_xy)

    # Unclosed single-filament curves (`dangles + cut_edges`) are kept as EXACT open centerlines
    # (cut from the traced Bézier) -- NO buffered "sausage" rings offset from the ridge.
    open_centerlines: list[BezierPath] = []
    for gc in (dangles_gc, cuts_gc):
        for gm in getattr(gc, "geoms", []):
            if isinstance(gm, LineString) and gm.length >= 0.5:
                mid = gm.interpolate(0.5, normalized=True)
                if mid.x <= 0.15 or mid.x >= w_f - 0.15 or mid.y <= 0.15 or mid.y >= h_f - 0.15:
                    continue
                op = stitcher.open_path(gm.coords)
                if op is not None:
                    open_centerlines.append(op)

    face_polys = [p for p in getattr(polys_gc, "geoms", []) if isinstance(p, Polygon) and p.area >= 0.40]

    # Stroke rings for open filaments: CNN `thickness`-driven buffer around the merged centerline
    # (original v3/v4 behaviour, ~1 px offset from the ridge is accepted by design).
    ring_items: list[tuple[BezierPath, list[BezierPath], Polygon, dict]] = []
    raw_open_lines: list[LineString] = []
    for gc in (dangles_gc, cuts_gc):
        for gm in getattr(gc, "geoms", []):
            if isinstance(gm, LineString) and gm.length >= 0.5:
                mid = gm.interpolate(0.5, normalized=True)
                if mid.x <= 0.15 or mid.x >= w_f - 0.15 or mid.y <= 0.15 or mid.y >= h_f - 0.15:
                    continue
                raw_open_lines.append(gm)
    if raw_open_lines:
        merged_open = linemerge(raw_open_lines)
        open_list = [merged_open] if isinstance(merged_open, LineString) else list(getattr(merged_open, "geoms", []))
        for ols in open_list:
            if ols.length < 1.6:
                continue
            pts_o = np.asarray(ols.coords, dtype=float)
            xs_o = np.clip(pts_o[:, 0] - 0.5, 0.0, width - 1.0)
            ys_o = np.clip(pts_o[:, 1] - 0.5, 0.0, height - 1.0)
            b_vals = map_coordinates(b_field.boundary, [ys_o, xs_o], order=1, mode="nearest")
            if float(np.mean(b_vals)) < 0.16:
                continue
            thk = map_coordinates(b_field.thickness, [ys_o, xs_o], order=1, mode="nearest")
            half_w = float(np.clip(0.32 * np.median(thk), 0.62, 1.30))
            poly_fil = ols.buffer(half_w, cap_style="round", join_style="round", quad_segs=6)
            if poly_fil.is_empty or poly_fil.area < 1.6:
                continue
            if isinstance(poly_fil, MultiPolygon):
                poly_fil = max(poly_fil.geoms, key=lambda g: g.area)
            bp_fil, _ = _compile_ring_via_fourier(
                np.asarray(poly_fil.exterior.coords, dtype=float), c0_pins_xy, c0_tree, g1_pins_xy, g1_tree, bezier_tol=bezier_tol
            )
            fil_holes: list[BezierPath] = []
            for h_int in poly_fil.interiors:
                if Polygon(h_int).area >= 1.2:
                    h_bp_f, _ = _compile_ring_via_fourier(
                        np.asarray(h_int.coords, dtype=float), c0_pins_xy, c0_tree, g1_pins_xy, g1_tree, bezier_tol=bezier_tol
                    )
                    fil_holes.append(h_bp_f)
            ring_items.append((bp_fil, fil_holes, poly_fil, {"half_width_px": half_w}))
    rings_by_face: list[list[tuple[BezierPath, list[BezierPath], Polygon]]] = [[] for _ in face_polys]
    if face_polys and ring_items:
        f_tree = STRtree(face_polys)
        for r_bp, r_holes, r_poly, _ in ring_items:
            if r_holes:
                # Annular ring enclosing an inner chamber: render via its own `evenodd` hole, do not punch solid disc!
                continue
            rep_r = r_poly.representative_point()
            best_fi, best_area = None, 1e18
            for fi_c in f_tree.query(rep_r):
                fi_c = int(fi_c)
                fp = face_polys[fi_c]
                if fp.area > r_poly.area * 2.0 and fp.contains(rep_r) and fp.area < best_area:
                    best_fi, best_area = fi_c, fp.area
            if best_fi is not None:
                rings_by_face[best_fi].append((r_bp, r_holes, r_poly))

    def _ring_c0(bp: BezierPath) -> list[tuple[float, float]]:
        if c0_tree is None or not bp.segments:
            return []
        ends = np.array([s.ctrl[-1] for s in bp.segments], dtype=float)
        d_c, _ = c0_tree.query(ends, k=1)
        return [(float(p[0]), float(p[1])) for p, d in zip(ends, d_c) if d <= 1.75]

    def _ring_bp(coords) -> tuple[BezierPath, list[tuple[float, float]]]:
        bp = stitcher.stitch_ring(coords) if exact_stitch else None
        if bp is not None:
            return bp, _ring_c0(bp)
        if exact_stitch:
            stitcher.fallback_rings += 1
        return _compile_ring_via_fourier(
            np.asarray(coords, dtype=float), c0_pins_xy, c0_tree, g1_pins_xy, g1_tree, bezier_tol=bezier_tol
        )

    corner_probes = ((1.5, 1.5), (w_f - 1.5, 1.5), (w_f - 1.5, h_f - 1.5), (1.5, h_f - 1.5))
    cavities: list[LineCavity] = []
    stroke_idx = 0
    chamber_idx = 0

    for fi, f_poly in enumerate(face_polys):
        vis_poly: Polygon | MultiPolygon = f_poly
        rp = f_poly.representative_point()
        px = int(np.clip(round(rp.x - 0.5), 0, width - 1))
        py = int(np.clip(round(rp.y - 0.5), 0, height - 1))
        mean_fg = float(b_field.fg_cov[py, px])
        if f_poly.area < 1.6 and mean_fg < 0.32:
            continue

        hit_corner_fgs = [
            float(b_field.fg_cov[int(cy), int(cx)])
            for cx, cy in corner_probes
            if f_poly.distance(Point(cx, cy)) <= 2.0
        ]
        if len(hit_corner_fgs) >= 2 and float(np.median(hit_corner_fgs)) < 0.25:
            continue
        if len(hit_corner_fgs) >= 1 and float(np.min(hit_corner_fgs)) < 0.08 and f_poly.area > 0.10 * (w_f * h_f):
            continue

        outer_bp, c0_ext = _ring_bp(f_poly.exterior.coords)
        hole_bps: list[BezierPath] = []
        c0_all = list(c0_ext)
        for h_ring in f_poly.interiors:
            if Polygon(h_ring).area < 0.9:
                continue
            h_bp, c0_h = _ring_bp(h_ring.coords)
            hole_bps.append(h_bp)
            c0_all.extend(c0_h)

        # Punch fully-contained width-fitted stroke rings out of their host face (evenodd)
        for r_bp, _, r_poly in rings_by_face[fi]:
            hole_bps.append(_reverse_bezier_path(r_bp))
            try:
                vis_poly = vis_poly.difference(r_poly)
            except Exception:
                pass

        if vis_poly.is_empty or vis_poly.area < 0.40:
            continue
        if not vis_poly.is_valid:
            vis_poly = make_valid(vis_poly)

        net_area = float(vis_poly.area)
        net_perim = max(float(vis_poly.length), 1e-6)
        slenderness = 2.0 * net_area / net_perim
        elongation = (net_perim * net_perim) / max(net_area, 1e-6)

        lids_near = [curve_ids[int(ci)] for ci in curve_tree.query(f_poly.boundary.buffer(0.8))] if curve_tree is not None else []
        is_stroke = (
            (slenderness <= 6.8)
            or (len(hole_bps) >= 1 and slenderness <= 10.5)
            or (slenderness <= 16.0 and elongation >= 36.0 and len(hole_bps) == 0)
        )
        if is_stroke:
            role = "stroke_cavity"
            sem_hex = STROKE_CAVITY_PALETTE[stroke_idx % len(STROKE_CAVITY_PALETTE)]
            stroke_idx += 1
        else:
            role = "chamber_cavity"
            sem_hex = CHAMBER_CAVITY_PALETTE[chamber_idx % len(CHAMBER_CAVITY_PALETTE)]
            chamber_idx += 1

        cavities.append(LineCavity(
            cavity_id=f"cavity_{len(cavities):04d}",
            semantic_role=role,
            semantic_hex=sem_hex,
            outer_path=outer_bp,
            hole_paths=hole_bps,
            vis_poly=vis_poly,
            area_px=net_area,
            slenderness_px=slenderness,
            c0_corners_xy=c0_all,
            boundary_line_ids=sorted(set(lids_near)),
        ))

    cavities.sort(key=lambda c: (0 if c.semantic_role == "chamber_cavity" else 1, -c.area_px))
    # Width-fitted stroke rings are painted LAST so they always sit on top of their surroundings
    for r_bp, r_holes, r_poly, r_info in ring_items:
        cavities.append(LineCavity(
            cavity_id="",
            semantic_role="stroke_cavity",
            semantic_hex=STROKE_CAVITY_PALETTE[stroke_idx % len(STROKE_CAVITY_PALETTE)],
            outer_path=r_bp,
            hole_paths=r_holes,
            vis_poly=r_poly,
            area_px=float(r_poly.area),
            slenderness_px=2.0 * float(r_poly.area) / max(float(r_poly.length), 1e-6),
            c0_corners_xy=[],
            boundary_line_ids=[],
        ))
        stroke_idx += 1
    for idx, c in enumerate(cavities):
        c.cavity_id = f"cavity_{idx:04d}"
    return anchors, curves, cavities, open_centerlines, stitcher.fallback_rings, ring_items


def export_semantic_cavities_svg(cavities: list[LineCavity], width: int, height: int) -> str:
    root = ET.Element(f"{{{NS}}}svg", {
        "width": str(width),
        "height": str(height),
        "viewBox": f"0 0 {width} {height}",
    })
    bg_grp = ET.SubElement(root, f"{{{NS}}}g", {"id": "audit-canvas"})
    ET.SubElement(bg_grp, f"{{{NS}}}rect", {
        "x": "0", "y": "0", "width": str(width), "height": str(height), "fill": "#f8fafc",
    })
    grp = ET.SubElement(root, f"{{{NS}}}g", {"id": "filled-shapes"})
    for cav in cavities:
        attrs = {
            "id": cav.cavity_id,
            "data-semantic-role": cav.semantic_role,
            "data-lines": ",".join(str(i) for i in cav.boundary_line_ids[:32]),
            "d": cav.to_svg_d(),
            "fill": cav.semantic_hex,
        }
        if cav.uses_evenodd:
            attrs["fill-rule"] = "evenodd"
        ET.SubElement(grp, f"{{{NS}}}path", attrs)
    return ET.tostring(root, encoding="unicode", xml_declaration=True)


def export_anchor_locked_wireframe_svg(
    anchors: list[HeatmapAnchor],
    curves: list[FittedHeatmapCurve],
    cavities: list[LineCavity],
    width: int,
    height: int,
) -> str:
    root = ET.Element(f"{{{NS}}}svg", {
        "width": str(width),
        "height": str(height),
        "viewBox": f"0 0 {width} {height}",
    })
    bg_grp = ET.SubElement(root, f"{{{NS}}}g", {"id": "background-layer"})
    ET.SubElement(bg_grp, f"{{{NS}}}rect", {
        "x": "0", "y": "0", "width": str(width), "height": str(height), "fill": "#ffffff",
    })
    tint_grp = ET.SubElement(root, f"{{{NS}}}g", {"id": "cavity-tints", "opacity": "0.22"})
    for cav in cavities:
        attrs = {"d": cav.to_svg_d(), "fill": cav.semantic_hex}
        if cav.uses_evenodd:
            attrs["fill-rule"] = "evenodd"
        ET.SubElement(tint_grp, f"{{{NS}}}path", attrs)

    curve_grp = ET.SubElement(root, f"{{{NS}}}g", {"id": "compiled-bezier-curves", "fill": "none"})
    for c in curves:
        # Color single-segment direct conversions Royal Blue, multi-segment subdivisions Indigo, EFD loops Violet!
        stroke_col = "#7c3aed" if c.is_closed_loop else ("#0284c7" if c.converted_single_seg else "#0f766e")
        ET.SubElement(curve_grp, f"{{{NS}}}path", {
            "id": f"line_{c.line_id}",
            "data-single-seg": str(int(c.converted_single_seg)),
            "d": c.bezier_path.to_svg_d(),
            "stroke": stroke_col,
            "stroke-width": "1.35",
        })

    c0_grp = ET.SubElement(root, f"{{{NS}}}g", {"id": "c0-sharp-anchors"})
    for a in anchors:
        if (not a.is_c0_sharp) or a.kind == "border" or len(a.line_tags) == 0:
            continue
        tag_str = ";".join(f"{t.line_id}:{t.role}" for t in a.line_tags[:16])
        ET.SubElement(c0_grp, f"{{{NS}}}circle", {
            "id": f"anchor_{a.anchor_id}",
            "data-kind": a.kind,
            "data-line-tags": tag_str,
            "cx": fmt_coord(a.x),
            "cy": fmt_coord(a.y),
            "r": "2.4",
            "fill": "#ef4444",
        })

    return ET.tostring(root, encoding="unicode", xml_declaration=True)


def compute_cavity_alignment_metrics(
    tc: TranslationCanvas,
    anchors: list[HeatmapAnchor],
    curves: list[FittedHeatmapCurve],
    cavities: list[LineCavity],
    b_field: DecodedBoundaryField,
    open_lines: list[BezierPath] | None = None,
) -> dict[str, float | int]:
    bnd_pts_list: list[np.ndarray] = []
    for cav in cavities:
        bnd_pts_list.append(cav.outer_path.sample(step=0.45))
        for hp in cav.hole_paths:
            bnd_pts_list.append(hp.sample(step=0.45))
    n_ring_lists = len(bnd_pts_list)
    for op in open_lines or []:
        bnd_pts_list.append(op.sample(step=0.45))

    strong_y, strong_x = np.nonzero(b_field.boundary >= 0.38)
    cav_only_r1 = 0.0
    if len(strong_y) > 0 and bnd_pts_list:
        gt_ridge_xy = np.column_stack([
            strong_x.astype(float) + 0.5 + b_field.dx[strong_y, strong_x],
            strong_y.astype(float) + 0.5 + b_field.dy[strong_y, strong_x],
        ])
        svg_pts = np.vstack(bnd_pts_list)
        dists, _ = cKDTree(svg_pts).query(gt_ridge_xy, k=1)
        recall_1px = float(np.mean(dists <= 1.15))
        recall_2px = float(np.mean(dists <= 2.00))
        median_err = float(np.median(dists))
        if n_ring_lists > 0:
            d_c, _ = cKDTree(np.vstack(bnd_pts_list[:n_ring_lists])).query(gt_ridge_xy, k=1)
            cav_only_r1 = float(np.mean(d_c <= 1.15))
    else:
        recall_1px = 1.0 if len(strong_y) == 0 else 0.0
        recall_2px = recall_1px
        median_err = 0.0

    c0_cnt = sum(1 for a in anchors if a.is_c0_sharp and a.kind != "border" and len(a.line_tags) > 0)
    stroke_cavs = sum(1 for c in cavities if c.semantic_role == "stroke_cavity")
    chamber_cavs = sum(1 for c in cavities if c.semantic_role == "chamber_cavity")
    mean_fourier_rmse = float(np.mean([fc.fourier_fit_rmse_px for fc in tc.fourier_curves])) if tc.fourier_curves else 0.0
    mean_compile_err = float(np.mean([c.max_fit_err_px for c in curves])) if curves else 0.0

    return {
        "total_cavities": len(cavities),
        "stroke_cavities": stroke_cavs,
        "chamber_cavities": chamber_cavs,
        "fourier_curves": len(tc.fourier_curves),
        "efd_closed_loops": sum(1 for fc in tc.fourier_curves if fc.mode == "elliptic_fourier"),
        "single_seg_bezier_ratio": tc.single_segment_ratio,
        "cnn_breakpoint_peaks": tc.cnn_breakpoint_count,
        "c0_sharp_anchors": c0_cnt,
        "g1_smooth_anchors": 0,
        "heatmap_recall_1px": round(recall_1px, 4),
        "cavity_ring_recall_1px": round(cav_only_r1, 4),
        "heatmap_recall_2px": round(recall_2px, 4),
        "heatmap_median_dist_px": round(median_err, 4),
        "mean_fourier_rmse_px": round(mean_fourier_rmse, 4),
        "mean_curve_fit_err_px": round(mean_compile_err, 4),
        "all_valid_polygons": int(all(bool(c.vis_poly.is_valid and not c.vis_poly.is_empty) for c in cavities)),
    }


DEFAULT_V4_WEIGHTS = Path(__file__).resolve().parents[1] / "weights" / "boundary_contour_v4.onnx"


def vectorize_image_cavities(
    image_or_path: Path | str | np.ndarray | Image.Image,
    *,
    weights_path: Path | None = None,
    bezier_tol: float = 0.26,
    decoder: str = "v3",
) -> CavityVectorOutput:
    """End-to-end Closed Cavity pipeline supporting `decoder='v3'` (Translation Canvas) and `decoder='v4'` (21-ch Field Tracer)."""
    rgb = _normalize_input_rgb(image_or_path)
    h, w = rgb.shape[:2]

    if decoder == "v4":
        from .boundary_net_v4 import infer_v4_field_onnx
        from .field_tracer import build_v4_traced_canvas

        onnx_file = weights_path or DEFAULT_V4_WEIGHTS
        v4_field = infer_v4_field_onnx(rgb, onnx_file)
        b_field = DecodedBoundaryField(
            boundary=v4_field.boundary,
            fg_cov=v4_field.fg_cov,
            corner=np.maximum(v4_field.corner, v4_field.junction),
            slit=v4_field.slit,
            dx=v4_field.dx,
            dy=v4_field.dy,
            tx=v4_field.tx,
            ty=v4_field.ty,
            thickness=v4_field.thickness,
        )
        ff = build_focused_ridge_2x(b_field)
        tc = build_v4_traced_canvas(v4_field, bezier_tol=max(bezier_tol, 0.32))
    else:
        onnx_file = weights_path or DEFAULT_BOUNDARY_WEIGHTS
        b_field = infer_boundary_field_onnx(rgb, onnx_file)
        ff = build_focused_ridge_2x(b_field)
        tc = build_translation_canvas(rgb, b_field, bezier_tol=bezier_tol)

    anchors, curves, cavities, open_lines, n_fallback, ring_items = _extract_cavities_from_translation_canvas(
        tc, b_field, bezier_tol=bezier_tol, exact_stitch=(decoder == "v4")
    )

    cavity_svg = export_semantic_cavities_svg(cavities, w, h)
    wireframe_svg = export_anchor_locked_wireframe_svg(anchors, curves, cavities, w, h)
    metrics = compute_cavity_alignment_metrics(tc, anchors, curves, cavities, b_field, open_lines)
    metrics["stitch_fallback_rings"] = int(n_fallback)
    metrics["open_centerlines"] = len(open_lines)
    metrics["stroke_rings"] = len(ring_items)

    return CavityVectorOutput(
        width=w,
        height=h,
        translation_canvas=tc,
        anchors=anchors,
        curves=curves,
        cavities=cavities,
        cavity_svg=cavity_svg,
        wireframe_svg=wireframe_svg,
        boundary_field=b_field,
        focused_field=ff,
        metrics=metrics,
        open_centerlines=open_lines,
    )
