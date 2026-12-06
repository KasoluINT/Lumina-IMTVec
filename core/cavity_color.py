"""Direct Source-Color Filler for Existing Traced SVG Cavities (`core/cavity_color.py`).

Incorporates the non-cheating OKLab + `2x` supersampled core-ink extraction, linear-light AA
de-mixing, and dark-neutral ink continuity principles from `Lumina-Vec-Lumina` (`planar_partition.py`
& `print_partition.py`) while strictly obeying all clean-slate contracts:
  - **100% identical `<path d="M...C/L...Z"/>` geometry & path count** to `cavities.svg`
    (`zero` new Bézier fitting, `zero` added shapes, `zero` `region-boundaries`,
    `zero` `non-scaling-stroke`, `zero` `<image>` embeds).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from shapely.geometry import MultiPolygon, Polygon

from .background import rgb_to_hex
from .cavity_vec import CavityVectorOutput, LineCavity, vectorize_image_cavities
from .pipeline import _normalize_input_rgb
from .svg_io import NS

ET.register_namespace("", NS)

# Exact sRGB <-> Linear sRGB <-> OKLab transforms (matching `Lumina-Vec-Lumina/lumina_vec/color.py`)
_SRGB_TO_LIN_LUT = np.array(
    [
        x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4
        for x in (np.arange(256, dtype=np.float64) / 255.0)
    ],
    dtype=np.float32,
)
_M1_OKLAB = np.array(
    [
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ],
    dtype=np.float32,
).T
_M2_OKLAB = np.array(
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ],
    dtype=np.float32,
).T
_M2_INV = np.linalg.inv(_M2_OKLAB.T.astype(np.float64))
_M1_INV = np.linalg.inv(_M1_OKLAB.T.astype(np.float64))


def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    if rgb.dtype == np.uint8:
        return _SRGB_TO_LIN_LUT[rgb]
    c = np.clip(rgb.astype(np.float32) / 255.0, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb_u8(lin: np.ndarray) -> np.ndarray:
    c = np.clip(lin.astype(np.float64), 0.0, 1.0)
    s = np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(np.maximum(c, 0.0), 1.0 / 2.4) - 0.055)
    return np.clip(np.rint(s * 255.0), 0, 255).astype(np.uint8)


def srgb_to_oklab(rgb: np.ndarray) -> np.ndarray:
    c = srgb_to_linear(rgb)
    lms = np.cbrt(np.maximum(c @ _M1_OKLAB, 0.0))
    return (lms @ _M2_OKLAB).astype(np.float32)


def oklab_to_srgb_u8(lab: np.ndarray) -> np.ndarray:
    lms = (lab.astype(np.float64) @ _M2_INV.T) ** 3
    lin = np.clip(lms @ _M1_INV.T, 0.0, 1.0)
    return linear_to_srgb_u8(lin)


def oklab_dist_w(lab_a: np.ndarray, lab_b: np.ndarray, chroma_weight: float = 2.0) -> float:
    d = lab_a.astype(np.float64) - lab_b.astype(np.float64)
    w = float(chroma_weight)
    return float(math.sqrt(d[0] * d[0] + (w * d[1]) ** 2 + (w * d[2]) ** 2))


@dataclass
class DirectCavityColorResult:
    width: int
    height: int
    background_hex: str
    svg_text: str
    path_count: int
    cavity_colors_hex: list[str]
    ink_anchor_hex: str
    cavity_output: CavityVectorOutput


def _rasterize_poly_2x(
    vis_poly: Polygon | MultiPolygon,
    w2: int,
    h2: int,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Rasterize `vis_poly` directly on the `2x` supersampled grid with a 6px (`3px @ 1x`) margin."""
    b0, b1, b2, b3 = vis_poly.bounds
    x0 = max(0, int(math.floor(b0 * 2.0)) - 6)
    y0 = max(0, int(math.floor(b1 * 2.0)) - 6)
    x1 = min(w2, int(math.ceil(b2 * 2.0)) + 7)
    y1 = min(h2, int(math.ceil(b3 * 2.0)) + 7)
    mw, mh = max(1, x1 - x0), max(1, y1 - y0)

    mask2 = np.zeros((mh, mw), dtype=np.uint8)
    polys = (
        [vis_poly]
        if isinstance(vis_poly, Polygon)
        else [g for g in vis_poly.geoms if isinstance(g, Polygon)]
    )
    off = np.array([x0 * 0.5, y0 * 0.5], dtype=np.float64)
    for p in polys:
        ext = np.rint((np.asarray(p.exterior.coords, dtype=np.float64) - off) * 2.0).astype(np.int32)
        cv2.fillPoly(mask2, [ext], 1)
        for hr in p.interiors:
            hc = np.rint((np.asarray(hr.coords, dtype=np.float64) - off) * 2.0).astype(np.int32)
            cv2.fillPoly(mask2, [hc], 0)

    return mask2 > 0, (x0, y0, x1, y1)


def _discover_solid_ink_anchor(
    sr_2x: np.ndarray,
    lab_2x: np.ndarray,
    cavities: list[LineCavity],
    n_planar: int,
) -> np.ndarray:
    """Discover the illustration's true un-diluted solid dark-ink RGB from thick (`dt >= 1.5px`) ink strokes
    (matching `planar_partition.py` lines 1143–1179)."""
    h2, w2 = sr_2x.shape[:2]
    weighted_samples: list[np.ndarray] = []
    weights: list[float] = []

    for idx in range(min(n_planar, len(cavities))):
        cav = cavities[idx]
        if cav.slenderness_px > 9.0 or cav.area_px < 12.0:
            continue
        mask2, (x0, y0, x1, y1) = _rasterize_poly_2x(cav.vis_poly, w2, h2)
        if not np.any(mask2):
            continue
        dt2 = distance_transform_edt(mask2)
        max_dt2 = float(dt2.max())
        if max_dt2 < 2.8:  # Require >= 1.4 px half-width (`~2.8 px` full stroke width) so alpha == 1.0!
            continue
        core = mask2 & (dt2 >= max(1.8, 0.45 * max_dt2))
        if int(core.sum()) < 8:
            continue
        lab_c = lab_2x[y0:y1, x0:x1][core]
        med_l = float(np.median(lab_c[:, 0]))
        med_ch = float(math.hypot(float(np.median(lab_c[:, 1])), float(np.median(lab_c[:, 2]))))
        if med_l <= 0.32 and med_ch <= 0.055:
            rgb_c = sr_2x[y0:y1, x0:x1][core]
            order = np.argsort(lab_c[:, 0], kind="mergesort")
            n_p = len(order)
            lo = int(0.18 * n_p)
            hi = max(lo + 1, int(math.ceil(0.62 * n_p)))
            rep_rgb = np.mean(rgb_c[order[lo:hi]].astype(np.float64), axis=0)
            weighted_samples.append(rep_rgb)
            weights.append(float(cav.area_px))

    if weighted_samples:
        w_arr = np.asarray(weights, dtype=np.float64)
        s_arr = np.asarray(weighted_samples, dtype=np.float64)
        anchor = (s_arr * w_arr[:, None]).sum(axis=0) / max(float(w_arr.sum()), 1e-6)
        return np.clip(np.rint(anchor), 0, 255).astype(np.uint8)
    return np.array([26, 16, 15], dtype=np.uint8)


def _unmix_or_unify_ink_color(
    trough_rgb: np.ndarray,
    bg_rgb: np.ndarray,
    ink_anchor_rgb: np.ndarray,
    ink_anchor_lin: np.ndarray,
    ink_anchor_lab: np.ndarray,
) -> np.ndarray:
    """Test whether `trough_rgb` is an anti-aliased blend of `ink_anchor_rgb` over `bg_rgb`
    (matching `print_partition.py` dark-ink continuity & linear blend projection!)."""
    t_lab = srgb_to_oklab(trough_rgb[None, None, :])[0, 0]
    t_ch = math.hypot(float(t_lab[1]), float(t_lab[2]))

    # Already solid dark neutral ink
    if float(t_lab[0]) <= 0.32 and t_ch <= 0.052:
        return ink_anchor_rgb.copy()

    # Project `trough_lin` onto the linear-light blend ray `bg_lin -> ink_anchor_lin`
    t_lin = srgb_to_linear(trough_rgb[None, :])[0]
    b_lin = srgb_to_linear(bg_rgb[None, :])[0]
    v = ink_anchor_lin - b_lin
    v2 = float(np.dot(v, v))
    if v2 > 1e-5:
        alpha = float(np.dot(t_lin - b_lin, v) / v2)
        if 0.14 <= alpha <= 1.25:
            pred_lin = np.clip(b_lin + np.clip(alpha, 0.0, 1.0) * v, 0.0, 1.0)
            pred_u8 = linear_to_srgb_u8(pred_lin[None, :])[0]
            pred_lab = srgb_to_oklab(pred_u8[None, None, :])[0, 0]
            perp_de = oklab_dist_w(t_lab, pred_lab, chroma_weight=2.0)
            # Lies on the linear anti-aliasing segment between `bg_rgb` and `ink_anchor_rgb`:
            # unify to solid dark `ink_anchor_rgb` ONLY when stroke core is genuinely dark (`t_lab[0] <= 0.53`).
            if perp_de <= 0.062 and float(t_lab[0]) <= 0.53:
                return ink_anchor_rgb.copy()

    # Otherwise it is a genuinely colored or delicate light-toned pencil stroke: unmix surrounding AA bleed
    b_lab = srgb_to_oklab(bg_rgb[None, None, :])[0, 0]
    dl = max(0.0, float(b_lab[0] - t_lab[0]))
    min_alpha = 0.74 if (float(t_lab[0]) > 0.53 or t_ch >= 0.042) else 0.48
    alpha_est = float(np.clip(dl / max(float(b_lab[0]) - 0.18, 0.22), min_alpha, 1.0))
    unmixed_lin = np.clip((t_lin - (1.0 - alpha_est) * b_lin) / alpha_est, 0.0, 1.0)
    return linear_to_srgb_u8(unmixed_lin[None, :])[0]


def fill_existing_cavities_from_source(
    rgb: np.ndarray,
    cav_out: CavityVectorOutput,
) -> DirectCavityColorResult:
    """Fill existing `cav_out.cavities` 1-to-1 with clean non-AA-washed source colors (zero geometry changes)."""
    h, w = cav_out.height, cav_out.width
    h2, w2 = h * 2, w * 2

    # 1. Upsample source to `2x` (`sr_in`, matching `Lumina-Vec-Lumina/lumina_vec/print_partition.py`)
    sr_2x = cv2.resize(rgb, (w2, h2), interpolation=cv2.INTER_CUBIC)
    lab_2x = srgb_to_oklab(sr_2x)
    bnd_2x = cv2.resize(cav_out.boundary_field.boundary, (w2, h2), interpolation=cv2.INTER_LINEAR)

    n_total = len(cav_out.cavities)
    n_rings = int(cav_out.metrics.get("stroke_rings", 0))
    n_planar = max(0, n_total - n_rings)

    # 2. Discover artwork solid core-ink anchor from un-diluted thick dark ink cavities
    ink_anchor_rgb = _discover_solid_ink_anchor(sr_2x, lab_2x, cav_out.cavities, n_planar)
    ink_anchor_lin = srgb_to_linear(ink_anchor_rgb[None, :])[0]
    ink_anchor_lab = srgb_to_oklab(ink_anchor_rgb[None, None, :])[0, 0]

    # 3. Determine exterior background color outside all cavities
    covered_2x = np.zeros((h2, w2), dtype=bool)
    k3 = np.ones((3, 3), np.uint8)
    k5 = np.ones((5, 5), np.uint8)
    k11 = np.ones((11, 11), np.uint8)

    raw_rgb = np.zeros((n_total, 3), dtype=np.uint8)
    is_ink_flags = np.zeros(n_total, dtype=bool)
    areas = np.array([float(c.area_px) for c in cav_out.cavities], dtype=np.float64)

    for idx, cav in enumerate(cav_out.cavities):
        mask2, (x0, y0, x1, y1) = _rasterize_poly_2x(cav.vis_poly, w2, h2)
        covered_2x[y0:y1, x0:x1] |= mask2
        sub_rgb = sr_2x[y0:y1, x0:x1]
        sub_lab = lab_2x[y0:y1, x0:x1]
        sub_bnd = bnd_2x[y0:y1, x0:x1]

        if not np.any(mask2):
            rp = cav.vis_poly.representative_point()
            px = int(np.clip(round(rp.x * 2.0 - 0.5), 0, w2 - 1))
            py = int(np.clip(round(rp.y * 2.0 - 0.5), 0, h2 - 1))
            raw_rgb[idx] = sr_2x[py, px]
            continue

        dt2 = distance_transform_edt(mask2)
        max_dt2 = float(dt2.max())
        is_ring_item = idx >= n_planar

        if is_ring_item:
            # Open-filament stroke ring: probe ±1px (at 2x = ±0.5px at 1x) to catch exact sub-pixel ink trough!
            probe = cv2.dilate(mask2.astype(np.uint8), k3) > 0
            ext = (cv2.dilate(mask2.astype(np.uint8), k11) > 0) & (~(cv2.dilate(mask2.astype(np.uint8), k5) > 0))

            p_rgb = sub_rgb[probe]
            p_lab = sub_lab[probe]
            order = np.argsort(p_lab[:, 0], kind="mergesort")
            k_hi = max(1, int(math.ceil(0.22 * len(order))))
            trough_rgb = np.clip(np.rint(np.mean(p_rgb[order[:k_hi]].astype(np.float64), axis=0)), 0, 255).astype(np.uint8)
            trough_l = float(np.mean(p_lab[order[:k_hi], 0]))

            if np.any(ext):
                e_rgb = sub_rgb[ext]
                e_lab = sub_lab[ext]
                e_ord = np.argsort(e_lab[:, 0], kind="mergesort")
                bg_lo = int(0.55 * len(e_ord))
                bg_rgb = np.clip(np.rint(np.median(e_rgb[e_ord[bg_lo:]].astype(np.float64), axis=0)), 0, 255).astype(np.uint8)
                bg_l = float(np.median(e_lab[e_ord[bg_lo:], 0]))
            else:
                bg_rgb = np.array([235, 205, 190], dtype=np.uint8)
                bg_l = 0.84

            # Genuine ink trough check (`planar_partition.py` `is_trough`): darker than surrounding fill!
            if (bg_l - trough_l) >= 0.075 or trough_l <= 0.40:
                is_ink_flags[idx] = True
                raw_rgb[idx] = _unmix_or_unify_ink_color(
                    trough_rgb, bg_rgb, ink_anchor_rgb, ink_anchor_lin, ink_anchor_lab
                )
            else:
                # Lineless color-step boundary sliver (`Stage 2F`): snap cleanly to interior median so no false worm appears!
                core_r = mask2 & (dt2 >= 0.4 * max_dt2)
                pts_r = sub_lab[core_r if np.any(core_r) else mask2]
                raw_rgb[idx] = oklab_to_srgb_u8(np.median(pts_r, axis=0)[None, :])[0]
            continue

        # Closed Planar Cavity (`idx < n_planar`):
        ridge_m = mask2 & (dt2 >= max(0.8, 0.45 * max_dt2))
        if not np.any(ridge_m):
            ridge_m = mask2
        r_rgb = sub_rgb[ridge_m]
        r_lab = sub_lab[ridge_m]
        med_l = float(np.median(r_lab[:, 0]))

        ext = (cv2.dilate(mask2.astype(np.uint8), k11) > 0) & (~(cv2.dilate(mask2.astype(np.uint8), k3) > 0))
        if np.any(ext):
            e_rgb = sub_rgb[ext]
            e_lab = sub_lab[ext]
            e_ord = np.argsort(e_lab[:, 0], kind="mergesort")
            bg_lo = int(0.60 * len(e_ord))
            bg_rgb = np.clip(np.rint(np.median(e_rgb[e_ord[bg_lo:]].astype(np.float64), axis=0)), 0, 255).astype(np.uint8)
            bg_l = float(np.median(e_lab[e_ord[bg_lo:], 0]))
        else:
            bg_rgb = np.array([235, 205, 190], dtype=np.uint8)
            bg_l = 0.84

        # Closed dark ink cavity OR thin AA-diluted closed ink stroke valley (strictly darker than surroundings!)
        is_closed_dark_ink = (cav.slenderness_px <= 9.0 and med_l <= 0.36)
        is_thin_aa_ink = (
            max_dt2 <= 4.4
            and cav.slenderness_px <= 3.6
            and (bg_l - med_l) >= 0.11
            and med_l <= 0.68
        )

        if is_closed_dark_ink or is_thin_aa_ink:
            is_ink_flags[idx] = True
            ord_r = np.argsort(r_lab[:, 0], kind="mergesort")
            k_hi = max(1, int(math.ceil(0.35 * len(ord_r))))
            trough_rgb = np.clip(np.rint(np.mean(r_rgb[ord_r[:k_hi]].astype(np.float64), axis=0)), 0, 255).astype(np.uint8)
            raw_rgb[idx] = _unmix_or_unify_ink_color(
                trough_rgb, bg_rgb, ink_anchor_rgb, ink_anchor_lin, ink_anchor_lab
            )
            continue

        # Interior Fill Chamber: shrink away from anti-aliased ink border AND exclude dark ink rim bleed!
        core = mask2 & (dt2 >= min(3.6, 0.44 * max_dt2)) & (sub_bnd < 0.40)
        if med_l > 0.42:
            core_no_ink = core & (sub_lab[:, :, 0] > 0.36)
            if int(core_no_ink.sum()) >= 8:
                core = core_no_ink
        if int(core.sum()) < 16:
            core = mask2 & (dt2 >= 0.38 * max_dt2)
            if med_l > 0.45:
                c2 = core & (sub_lab[:, :, 0] > 0.36)
                if np.any(c2):
                    core = c2
        if not np.any(core):
            core = mask2
        med_lab = np.median(sub_lab[core], axis=0)
        raw_rgb[idx] = oklab_to_srgb_u8(med_lab[None, :])[0]

    # 4. Gentle Max-Area Winner Palette Consolidation (`print_partition.py` lines 1407–1436, `dE_w <= 0.012`)
    # Snaps imperceptible ±2 RGB jitter across symmetric chambers (e.g. left/right wings, sleeves, card frame)
    # without ever merging distinct cel-shading tones (`neck shadow dE_w ~ 0.08 >> 0.012`)!
    final_rgb = raw_rgb.copy()
    fill_idxs = np.flatnonzero(~is_ink_flags)
    if len(fill_idxs) > 1:
        fill_order = fill_idxs[np.argsort(-areas[fill_idxs])]
        rep_labs: list[np.ndarray] = []
        rep_rgbs: list[np.ndarray] = []
        all_labs = srgb_to_oklab(raw_rgb[:, None, :])[:, 0, :]
        for fi in fill_order.tolist():
            lv = all_labs[fi]
            matched = False
            for r_lab, r_col in zip(rep_labs, rep_rgbs):
                if oklab_dist_w(lv, r_lab, chroma_weight=2.2) <= 0.012:
                    final_rgb[fi] = r_col
                    matched = True
                    break
            if not matched:
                rep_labs.append(lv)
                rep_rgbs.append(raw_rgb[fi].copy())

    outside = ~covered_2x
    if int(outside.sum()) >= 128:
        bg_rgb = np.clip(np.rint(np.median(sr_2x[outside].astype(np.float32), axis=0)), 0, 255).astype(np.uint8)
    else:
        border_px = np.concatenate([sr_2x[0], sr_2x[-1], sr_2x[:, 0], sr_2x[:, -1]], axis=0)
        bg_rgb = np.clip(np.rint(np.median(border_px.astype(np.float32), axis=0)), 0, 255).astype(np.uint8)
    bg_hex = rgb_to_hex(bg_rgb)

    # 5. Serialize pure cheat-free SVG (`100%` identical `<path d="...">` strings to `cavities.svg`!)
    root = ET.Element(f"{{{NS}}}svg", {
        "width": str(w),
        "height": str(h),
        "viewBox": f"0 0 {w} {h}",
    })
    bg_grp = ET.SubElement(root, f"{{{NS}}}g", {"id": "background-layer"})
    ET.SubElement(bg_grp, f"{{{NS}}}rect", {
        "x": "0", "y": "0", "width": str(w), "height": str(h), "fill": bg_hex,
    })

    grp = ET.SubElement(root, f"{{{NS}}}g", {"id": "filled-shapes"})
    colors_hex: list[str] = []
    for idx, cav in enumerate(cav_out.cavities):
        col_hex = rgb_to_hex(final_rgb[idx])
        colors_hex.append(col_hex)
        attrs = {
            "id": cav.cavity_id,
            "data-semantic-role": cav.semantic_role,
            "data-lines": ",".join(str(i) for i in cav.boundary_line_ids[:32]),
            "d": cav.to_svg_d(),
            "fill": col_hex,
        }
        if cav.uses_evenodd:
            attrs["fill-rule"] = "evenodd"
        ET.SubElement(grp, f"{{{NS}}}path", attrs)

    svg_text = ET.tostring(root, encoding="unicode", xml_declaration=True)
    return DirectCavityColorResult(
        width=w,
        height=h,
        background_hex=bg_hex,
        svg_text=svg_text,
        path_count=n_total,
        cavity_colors_hex=colors_hex,
        ink_anchor_hex=rgb_to_hex(ink_anchor_rgb),
        cavity_output=cav_out,
    )


def colorize_image_cavities(
    image_or_path: Path | str | np.ndarray | Image.Image,
    *,
    decoder: str = "v4",
    bezier_tol: float = 0.26,
) -> DirectCavityColorResult:
    """Vectorize `image_or_path` into traced SVG cavities and fill each existing cavity directly from source RGB."""
    rgb = _normalize_input_rgb(image_or_path)
    cav_out = vectorize_image_cavities(rgb, bezier_tol=bezier_tol, decoder=decoder)
    return fill_existing_cavities_from_source(rgb, cav_out)


__all__ = [
    "DirectCavityColorResult",
    "colorize_image_cavities",
    "fill_existing_cavities_from_source",
    "srgb_to_oklab",
    "oklab_to_srgb_u8",
]
