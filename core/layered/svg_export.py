"""Diagnostic V4 Heatmap Renderer & Cheat-Free Two-Layer SVG Serializer (`core/layered/svg_export.py`)."""
from __future__ import annotations

import copy
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image

from . import LayeredShapeRecord
from ..background import BackgroundAnalysis
from ..bezier import BezierPath, simplify_bezier_path_qc
from ..svg_io import NS

ET.register_namespace("", NS)

INK_STROKE_WIDTH = 0.36
COLOR_STROKE_WIDTH = 0.42


def _save_v4_diagnostic_heatmap(
    rgb: np.ndarray,
    v4_bnd: np.ndarray,
    v4_ink_edge: np.ndarray,
    v4_corner: np.ndarray,
    v4_junction: np.ndarray,
    out_path: Path,
    *,
    head_ink_valid: bool = True,
    target_size: tuple[int, int] | None = None,
) -> None:
    """Render a crisp 25-ch neural diagnostic map: darkened source + cyan ink_edge + amber cel_edge + magenta C0/junction peaks."""
    base = rgb.astype(np.float32) * 0.24 + 14.0
    eff_ink_e = v4_ink_edge if head_ink_valid else np.where(v4_bnd >= 0.20, v4_ink_edge, 0.0)
    cel_only = np.clip(v4_bnd - 0.75 * eff_ink_e, 0.0, 1.0)
    ink_e = np.clip(eff_ink_e, 0.0, 1.0)
    nodes = np.clip(np.maximum(v4_corner, v4_junction), 0.0, 1.0)
    nodes_dil = cv2.dilate(nodes.astype(np.float32), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

    canvas = base.copy()
    canvas[:, :, 0] += 34.0 * ink_e + 245.0 * cel_only
    canvas[:, :, 1] += 211.0 * ink_e + 158.0 * cel_only
    canvas[:, :, 2] += 238.0 * ink_e + 11.0 * cel_only

    pk = np.clip((nodes_dil - 0.26) / 0.45, 0.0, 1.0)[:, :, None]
    peak_rgb = np.array([255.0, 62.0, 138.0], dtype=np.float32)[None, None, :]
    canvas = canvas * (1.0 - 0.88 * pk) + peak_rgb * (0.88 * pk)

    out_u8 = np.clip(np.rint(canvas), 0, 255).astype(np.uint8)
    if target_size is not None and (out_u8.shape[1], out_u8.shape[0]) != target_size:
        out_u8 = cv2.resize(out_u8, target_size, interpolation=cv2.INTER_LINEAR)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out_u8).save(out_path, "PNG")


def scale_shapes_inplace(shapes: list[LayeredShapeRecord], sx: float, sy: float) -> None:
    """Affinely scale all closed Bézier control points and areas from working space back to native image dimensions."""
    s_vec = np.array([sx, sy], dtype=float)
    area_s = float(sx * sy)
    for sh in shapes:
        sh.area_px = round(float(sh.area_px) * area_s, 3)
        for bp in (sh.outer_path, *sh.hole_paths):
            bp.scale_inplace(s_vec)


def prune_stroke_occluded_shapes(
    shapes: list[LayeredShapeRecord],
    w: int,
    h: int,
) -> tuple[list[LayeredShapeRecord], int]:
    """Remove any vector shape whose entire fill+stroke footprint is 100% covered by upper stroked shapes."""
    if len(shapes) <= 1 or w <= 0 or h <= 0:
        return shapes, 0

    h2, w2 = h * 2, w * 2
    # First rasterize Layer-1 color shapes (bottom-to-top) so we can detect redundant same-color vivid ink slivers
    color_canvas = np.zeros((h2, w2, 3), dtype=np.uint8)
    color_cov = np.zeros((h2, w2), dtype=bool)

    def _hex_to_rgb_u8(hx: str) -> tuple[int, int, int] | None:
        s = (hx or "").strip()
        if s.startswith("#") and len(s) == 7:
            try:
                return (int(s[1:3], 16), int(s[3:5], 16), int(s[5:7], 16))
            except ValueError:
                return None
        return None

    for sh in shapes:
        if sh.layer != "color":
            continue
        rgb_c = _hex_to_rgb_u8(sh.fill_hex)
        if rgb_c is None:
            continue
        outer_pts = sh.outer_path.sample(step=1.0)
        if len(outer_pts) < 3:
            continue
        hole_pts_list = [hp.sample(step=1.0) for hp in sh.hole_paths]
        all_pts = [outer_pts] + [hp for hp in hole_pts_list if len(hp) >= 3]
        cat = np.vstack(all_pts)
        x0 = max(0, int(math.floor(float(cat[:, 0].min()) * 2.0)) - 2)
        y0 = max(0, int(math.floor(float(cat[:, 1].min()) * 2.0)) - 2)
        x1 = min(w2, int(math.ceil(float(cat[:, 0].max()) * 2.0)) + 3)
        y1 = min(h2, int(math.ceil(float(cat[:, 1].max()) * 2.0)) + 3)
        if x1 <= x0 or y1 <= y0:
            continue
        mh, mw = y1 - y0, x1 - x0
        mask = np.zeros((mh, mw), dtype=np.uint8)
        off = np.array([x0 * 0.5, y0 * 0.5], dtype=np.float64)
        cv2.fillPoly(mask, [np.rint((outer_pts - off) * 2.0).astype(np.int32)], 1)
        for hp in hole_pts_list:
            if len(hp) >= 3:
                cv2.fillPoly(mask, [np.rint((hp - off) * 2.0).astype(np.int32)], 0)
        m_b = mask > 0
        if np.any(m_b):
            sub_c = color_canvas[y0:y1, x0:x1]
            sub_c[m_b] = rgb_c
            color_cov[y0:y1, x0:x1] |= m_b

    from ..cavity_color import srgb_to_oklab
    from . import oklab_dist_w

    upper_cov = np.zeros((h2, w2), dtype=bool)
    k3 = np.ones((3, 3), dtype=np.uint8)
    kept_rev: list[LayeredShapeRecord] = []
    pruned = 0

    for sh in reversed(shapes):
        outer_pts = sh.outer_path.sample(step=1.0)
        if len(outer_pts) < 3:
            pruned += 1
            continue
        hole_pts_list = [hp.sample(step=1.0) for hp in sh.hole_paths]

        all_pts = [outer_pts] + [hp for hp in hole_pts_list if len(hp) >= 3]
        cat = np.vstack(all_pts)
        x0 = max(0, int(math.floor(float(cat[:, 0].min()) * 2.0)) - 2)
        y0 = max(0, int(math.floor(float(cat[:, 1].min()) * 2.0)) - 2)
        x1 = min(w2, int(math.ceil(float(cat[:, 0].max()) * 2.0)) + 3)
        y1 = min(h2, int(math.ceil(float(cat[:, 1].max()) * 2.0)) + 3)
        if x1 <= x0 or y1 <= y0:
            pruned += 1
            continue

        mh, mw = y1 - y0, x1 - x0
        mask = np.zeros((mh, mw), dtype=np.uint8)
        off = np.array([x0 * 0.5, y0 * 0.5], dtype=np.float64)
        ext_i = np.rint((outer_pts - off) * 2.0).astype(np.int32)
        cv2.fillPoly(mask, [ext_i], 1)
        for hp in hole_pts_list:
            if len(hp) >= 3:
                hi = np.rint((hp - off) * 2.0).astype(np.int32)
                cv2.fillPoly(mask, [hi], 0)

        fill_cov = mask > 0
        stroke_cov = cv2.dilate(mask, k3) > 0
        if not np.any(fill_cov):
            pruned += 1
            continue

        # Prune redundant small vivid ink slivers that sit on top of an already-complete same-color Layer-1 shape
        if sh.layer == "ink" and float(sh.area_px) < 24.0:
            rgb_i = _hex_to_rgb_u8(sh.fill_hex)
            if rgb_i is not None:
                lab_i = srgb_to_oklab(np.array([[rgb_i]], dtype=np.uint8))[0, 0]
                ch_i = float(math.hypot(float(lab_i[1]), float(lab_i[2])))
                if ch_i >= 0.045 and float(lab_i[0]) > 0.34:
                    c_sub_cov = color_cov[y0:y1, x0:x1][fill_cov]
                    if float(np.mean(c_sub_cov)) >= 0.80:
                        under_rgbs = color_canvas[y0:y1, x0:x1][fill_cov][c_sub_cov]
                        under_labs = srgb_to_oklab(under_rgbs[:, None, :])[:, 0, :]
                        de_u = oklab_dist_w(under_labs, lab_i[None, :], chroma_weight=2.0)
                        if float(np.median(de_u)) <= 0.14:
                            pruned += 1
                            continue

        u_sub = upper_cov[y0:y1, x0:x1]
        if np.all(u_sub[fill_cov]) or (sh.layer == "color" and int(np.sum(stroke_cov & (~u_sub))) <= 1):
            pruned += 1
            continue

        u_sub |= stroke_cov
        kept_rev.append(sh)

    kept_rev.reverse()
    return kept_rev, pruned


def serialize_layered_svg(
    w: int,
    h: int,
    bg_hex: str,
    bg_analysis: BackgroundAnalysis,
    all_shapes: list[LayeredShapeRecord],
    *,
    include_background: bool = True,
    work_size: tuple[int, int] | None = None,
) -> str:
    """Serialize cheat-free `<g id="background-layer">` + `<g id="filled-shapes">` + `<g id="lighting-overlay">`."""
    for k, sh in enumerate(all_shapes):
        sh.shape_id = f"shape_{k:04d}"

    scaled = work_size is not None and work_size != (w, h)
    tr_str = (
        f"scale({w / float(work_size[0]):.6f} {h / float(work_size[1]):.6f})"
        if scaled and work_size is not None
        else None
    )

    root = ET.Element(f"{{{NS}}}svg", {
        "width": str(w),
        "height": str(h),
        "viewBox": f"0 0 {w} {h}",
    })
    if include_background:
        if bg_analysis.svg_defs:
            defs_el = ET.SubElement(root, f"{{{NS}}}defs")
            for d_el in bg_analysis.svg_defs:
                defs_el.append(copy.deepcopy(d_el))

        if scaled and bg_analysis.mode == "uniform" and not bg_analysis.svg_defs:
            bg_grp = ET.SubElement(root, f"{{{NS}}}g", {"id": "background-layer"})
            ET.SubElement(bg_grp, f"{{{NS}}}rect", {"x": "0", "y": "0", "width": str(w), "height": str(h), "fill": bg_hex})
        else:
            bg_attrs = {"id": "background-layer"}
            if tr_str is not None:
                bg_attrs["transform"] = tr_str
            bg_grp = ET.SubElement(root, f"{{{NS}}}g", bg_attrs)
            if bg_analysis.svg_bg_elements:
                for b_el in bg_analysis.svg_bg_elements:
                    bg_grp.append(copy.deepcopy(b_el))
            else:
                ET.SubElement(bg_grp, f"{{{NS}}}rect", {"x": "0", "y": "0", "width": str(w), "height": str(h), "fill": bg_hex})

    fg_grp = ET.SubElement(root, f"{{{NS}}}g", {"id": "filled-shapes"})

    def _shape_bbox(sh: LayeredShapeRecord) -> tuple[float, float, float, float]:
        return sh.outer_path.bbox(pad=0.5)

    def _simplify_shape_d(sh: LayeredShapeRecord) -> tuple[str, bool]:
        allow_m = sh.layer == "ink"
        m_tol = 0.22 if allow_m else 0.05
        q_tol = 0.05 if allow_m else 0.02
        op = simplify_bezier_path_qc(sh.outer_path, merge_tol=m_tol, quad_tol=q_tol, allow_span_merge=allow_m)
        if not sh.hole_paths:
            return op.to_svg_d(), bool(sh.uses_evenodd)
        parts = [op.to_svg_d()]
        for hp in sh.hole_paths:
            parts.append(simplify_bezier_path_qc(hp, merge_tol=m_tol, quad_tol=q_tol, allow_span_merge=allow_m).to_svg_d())
        return " ".join(parts), True

    # Z-order-exact same-(layer, fill_hex) compound path merging
    # Each entry: [layer, fill_hex, list_of_d_strs, uses_evenodd, (min_x, min_y, max_x, max_y), list_of_bboxes]
    merged_groups: list[list] = []
    for sh in all_shapes:
        min_area = 0.85 if sh.layer == "color" else 0.40
        if float(sh.area_px) < min_area:
            continue
        d_str, use_eo = _simplify_shape_d(sh)
        bx0, by0, bx1, by1 = _shape_bbox(sh)
        min_dim = 0.55 if sh.layer == "color" else 0.45
        if (bx1 - bx0) < min_dim or (by1 - by0) < min_dim:
            continue
        key_layer, key_fill = sh.layer, sh.fill_hex

        target_grp = None
        for g in reversed(merged_groups):
            if g[0] == key_layer and g[1] == key_fill:
                # Never merge overlapping same-color shapes into an `evenodd` compound path
                # (overlapping subpaths under `evenodd` would XOR into transparent holes!)
                if not any(bx0 < ax1 and bx1 > ax0 and by0 < ay1 and by1 > ay0 for ax0, ay0, ax1, ay1 in g[5]):
                    target_grp = g
                break
            # Stop searching backwards if an intervening different-color/layer group overlaps this shape's bbox
            gx0, gy0, gx1, gy1 = g[4]
            if bx0 < gx1 and bx1 > gx0 and by0 < gy1 and by1 > gy0:
                if any(bx0 < ax1 and bx1 > ax0 and by0 < ay1 and by1 > ay0 for ax0, ay0, ax1, ay1 in g[5]):
                    break

        if target_grp is not None:
            target_grp[2].append(d_str)
            target_grp[3] = True
            gx0, gy0, gx1, gy1 = target_grp[4]
            target_grp[4] = (min(gx0, bx0), min(gy0, by0), max(gx1, bx1), max(gy1, by1))
            target_grp[5].append((bx0, by0, bx1, by1))
        else:
            merged_groups.append([key_layer, key_fill, [d_str], use_eo, (bx0, by0, bx1, by1), [(bx0, by0, bx1, by1)]])

    for idx_g, (layer_g, fill_g, d_list, use_eo, _, _) in enumerate(merged_groups):
        attrs = {
            "id": f"shape_{idx_g:04d}",
            "data-layer": layer_g,
            "d": " ".join(d_list),
            "fill": fill_g,
            "stroke": fill_g,
            "stroke-width": f"{INK_STROKE_WIDTH:.2f}" if layer_g == "ink" else f"{COLOR_STROKE_WIDTH:.2f}",
            "stroke-linejoin": "round" if layer_g == "ink" else "miter",
        }
        if layer_g == "ink":
            attrs["stroke-linecap"] = "round"
        else:
            attrs["stroke-miterlimit"] = "3"
        if use_eo:
            attrs["fill-rule"] = "evenodd"
        ET.SubElement(fg_grp, f"{{{NS}}}path", attrs)

    if include_background and bg_analysis.svg_lighting_elements:
        l_attrs = {"id": "lighting-overlay"}
        if tr_str is not None:
            l_attrs["transform"] = tr_str
        l_grp = ET.SubElement(root, f"{{{NS}}}g", l_attrs)
        for l_el in bg_analysis.svg_lighting_elements:
            l_grp.append(copy.deepcopy(l_el))

    return ET.tostring(root, encoding="unicode", xml_declaration=True)
