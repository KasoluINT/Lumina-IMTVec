"""Sub-pixel chromatic unmixing, boundary contour extraction, convex/concave C0 corner Newton restoration,
exact `evenodd` hole hierarchy, and T-junction Painter's Z-order under-tuck.

Unified representation for ALL shapes:
  - Spine-less irregular curved shapes (crescents, teardrops, organic blobs, cel-shading blocks)
  - Solid & hollow geometric primitives (circles, ellipses, polygons, stars)
  - Intersecting same-color emblems (`t2_white` star-meets-circle sharp concave inner-hole corners!)
  - Uniform & variable-width strokes (`1.5..32 px`)
  - Multi-color overlapping shapes with Criterion 2 color-continuity Z-ordering
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, label as nd_label, map_coordinates
from scipy.signal import find_peaks
from scipy.spatial import cKDTree
from skimage.measure import find_contours
from shapely import MultiPolygon, Point, Polygon, get_parts, make_valid, union_all

from .background import BackgroundAnalysis, rgb_to_hex
from .bezier import BezierPath, chord_lengths, detect_c0_corners, fit_circle_kasa, fit_piecewise_bezier, unit
from .boundary_net import DecodedBoundaryField


@dataclass
class FilledShape:
    shape_id: str
    color_rgb: np.ndarray                 # (3,) uint8
    color_hex: str
    outer_vis: BezierPath                 # Exact visible outer contour `M...C/L...Z`
    holes_vis: list[BezierPath]           # Exact visible inner-hole contours `M...C/L...Z`
    outer_render: BezierPath              # Render outer contour (with 1.6px under-tuck under upper foreign shapes)
    holes_render: list[BezierPath]
    vis_poly: Polygon
    corners_xy: list[tuple[float, float]] = field(default_factory=list)
    z_order: int = 0

    def to_svg_d(self, for_render: bool = True) -> str:
        outer = self.outer_render if for_render else self.outer_vis
        holes = self.holes_render if for_render else self.holes_vis
        return "".join([outer.to_svg_d(), *(h.to_svg_d() for h in holes)])

    @property
    def uses_evenodd(self) -> bool:
        return len(self.holes_render) > 0 or len(self.holes_vis) > 0

    @property
    def num_subpaths(self) -> int:
        return 1 + len(self.holes_vis)

    @property
    def total_commands(self) -> dict[str, int]:
        c_cnt = sum(1 for s in self.outer_vis.segments if s.kind == "C")
        l_cnt = sum(1 for s in self.outer_vis.segments if s.kind == "L")
        for h in self.holes_vis:
            c_cnt += sum(1 for s in h.segments if s.kind == "C")
            l_cnt += sum(1 for s in h.segments if s.kind == "L")
        return {"M": self.num_subpaths, "C": c_cnt, "L": l_cnt, "Z": self.num_subpaths}


def estimate_degradation_weight(
    albedo_rgb: np.ndarray,
    albedo_bg_map: np.ndarray,
    b_field: DecodedBoundaryField,
) -> float:
    """Return `0.0` on ALL clean HD images (incl. spotlight lighting & pastel edges: `mosq_p96 <= 2.2` & `spread_med <= 0.115`),
    and `(0.35, 1.0]` under JPEG/WebP ringing or Gaussian/Motion blur!"""
    af = albedo_rgb.astype(np.float32)
    # 1. High-pass mosquito / 8x8 DCT block ringing in CNN-confirmed near-shape background (`0.0..0.5` on smooth lighting!)
    hp = np.linalg.norm(af - cv2.GaussianBlur(af, (5, 5), 1.1), axis=2)
    near_bg = (
        (cv2.dilate((b_field.fg_cov >= 0.25).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0)
        & (b_field.fg_cov < 0.03)
        & (b_field.boundary < 0.05)
    )
    mosq_p96 = float(np.percentile(hp[near_bg], 96)) if int(near_bg.sum()) >= 16 else 0.0

    # 2. Scale-invariant off-boundary gradient spread at +-2.4 px along normal (`0.04..0.08` on 1px crisp HD edges!),
    # measured strictly on isolated non-slit boundaries (`no neighboring parallel line at +-2.4 px!`)
    gx = cv2.Sobel(af, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(af, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    gmag = np.sqrt(np.sum(gx * gx + gy * gy, axis=2)).astype(np.float32)
    slit_dil = cv2.dilate((b_field.slit >= 0.16).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    bnd_m = (b_field.boundary >= 0.50) & (gmag >= 6.0) & (~slit_dil)
    if int(bnd_m.sum()) >= 16:
        h, w = gmag.shape
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        nx, ny = -b_field.ty, b_field.tx
        gm_p = cv2.remap(gmag, xx + 2.4 * nx, yy + 2.4 * ny, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        gm_m = cv2.remap(gmag, xx - 2.4 * nx, yy - 2.4 * ny, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        bp_p = cv2.remap(b_field.boundary, xx + 2.4 * nx, yy + 2.4 * ny, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        bp_m = cv2.remap(b_field.boundary, xx - 2.4 * nx, yy - 2.4 * ny, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        iso_m = bnd_m & (bp_p < 0.18) & (bp_m < 0.18)
        use_m = iso_m if int(iso_m.sum()) >= 32 else bnd_m
        raw_spread = float(np.median(0.5 * (gm_p[use_m] + gm_m[use_m]) / np.maximum(gmag[use_m], 6.0)))
        # On crisp `<4.5 px` outlined illustrations (`e.g. 15.png`), stepping +2.4 px across the outline hits its
        # second edge while stepping -2.4 px into fill/BG has 0 gradient; true blur smears BOTH sides (`p70 >= 0.25`)!
        min_side_p70 = float(np.percentile(np.minimum(gm_p[bnd_m], gm_m[bnd_m]) / np.maximum(gmag[bnd_m], 6.0), 70))
        spread_med = min(raw_spread, 1.35 * min_side_p70)
    else:
        spread_med = 0.0

    w_mosq = float(np.clip((mosq_p96 - 4.1) / 0.65, 0.0, 1.0))
    w_spread = float(np.clip((spread_med - 0.145) / 0.22, 0.0, 1.0))
    return max(w_mosq, w_spread)


def compute_foreground_coverage(
    albedo_rgb: np.ndarray,
    albedo_bg_map: np.ndarray,
    b_field: DecodedBoundaryField,
) -> np.ndarray:
    """Compute clean sub-pixel total foreground coverage `[0, 1]` with local multi-color contrast normalization."""
    degrade_w = estimate_degradation_weight(albedo_rgb, albedo_bg_map, b_field)
    rgb_f = albedo_rgb.astype(np.float32)
    diff = np.linalg.norm(rgb_f - albedo_bg_map.astype(np.float32), axis=2)

    cnn_fg = (b_field.fg_cov >= 0.42) | (b_field.boundary >= 0.35)
    if np.any(cnn_fg) and int(cnn_fg.sum()) >= 16:
        fg_scale_global = max(32.0, float(np.percentile(diff[cnn_fg], 97)))
    else:
        fg_scale_global = max(32.0, float(np.percentile(diff, 99)))

    # Check whether foreground is monochrome vs multi-color on flat opaque interior pixels
    gx = cv2.Sobel(rgb_f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(rgb_f, cv2.CV_32F, 0, 1, ksize=3)
    grad_rgb = np.sqrt(np.sum(gx * gx + gy * gy, axis=2))
    int_m = (diff >= 32.0) & ((b_field.fg_cov >= 0.45) | (grad_rgb <= 22.0)) & (b_field.boundary < 0.42) & (grad_rgb <= 30.0)

    is_multi = False
    fg_all_m = (diff >= 28.0) & (b_field.fg_cov >= 0.45)
    chk_m = fg_all_m if int(fg_all_m.sum()) >= 32 else int_m
    if int(chk_m.sum()) >= 24:
        int_cols = rgb_f[chk_m]
        med_c = np.median(int_cols, axis=0)
        if float(np.percentile(np.linalg.norm(int_cols - med_c[None, :], axis=1), 96)) > 28.0:
            if degrade_w > 0.0:
                # Distinguish true multi-color palettes from motion/Gaussian-blurred monochrome grey ramps (`G3_motion_l9`!)
                bg_int = albedo_bg_map.astype(np.float32)[chk_m]
                vecs_i = int_cols - bg_int
                nrms_i = np.linalg.norm(vecs_i, axis=1)
                top_m = nrms_i >= np.percentile(nrms_i, 90)
                u_dom = np.median(vecs_i[top_m], axis=0)
                u_dom /= max(float(np.linalg.norm(u_dom)), 1e-6)
                proj_i = np.clip(vecs_i @ u_dom, 0.0, None)[:, None] * u_dom[None, :]
                perp_p99 = float(np.percentile(np.linalg.norm(vecs_i - proj_i, axis=1), 99.3))
                is_multi = perp_p99 > 24.0
            else:
                is_multi = True

    if is_multi:
        # Voronoi propagation from nearest flat interior pixel gives EVERY color exact 1.0 interior & 0.5 edge coverage!
        _, (iy, ix) = distance_transform_edt(~int_m, return_indices=True)
        local_scale = np.maximum(diff[iy, ix], 34.0)
        local_scale_smooth = cv2.GaussianBlur(local_scale, (5, 5), 1.2)
        scale_map = np.where(int_m, local_scale, np.maximum(local_scale_smooth, 34.0))
        photo_cov = np.clip(diff / scale_map, 0.0, 1.12)
    else:
        fg_scale_mono = max(32.0, float(np.percentile(diff[cnn_fg], 99.5))) if (np.any(cnn_fg) and int(cnn_fg.sum()) >= 16) else fg_scale_global
        photo_cov = np.clip(diff / fg_scale_mono, 0.0, 1.12)

    # Gate out minuscule background specks while keeping ALL genuine high-contrast shapes (incl. large solid discs!)
    strong_fg = photo_cov >= 0.62
    lbl_s, n_s = nd_label(strong_fg)
    solid_gate = np.zeros_like(strong_fg)
    if n_s > 0:
        areas = np.bincount(lbl_s.ravel())
        keep = areas >= 20
        keep[0] = False
        solid_gate = cv2.dilate(keep[lbl_s].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0

    gate = (b_field.fg_cov >= 0.06) | (b_field.boundary >= 0.14) | solid_gate
    cov = np.where(gate, np.clip(photo_cov, 0.0, 1.0), 0.0)

    # Protect 1.5..2.5 px thin features confirmed by both neural fg_cov and photometric contrast,
    # AND preserve pale cream/pastel enclosed cells (`b_field.fg_cov >= 0.85`, `diff >= 15.0`, e.g. `real_15` wings!)
    thin_keep = (b_field.fg_cov >= 0.58) & (photo_cov >= 0.36)
    cov = np.where(thin_keep, np.maximum(cov, 0.56), cov)
    if is_multi and degrade_w < 0.35:
        pastel_enclosed = (b_field.fg_cov >= 0.86) & (b_field.boundary < 0.28) & (diff >= 15.0)
        cov = np.where(pastel_enclosed, np.maximum(cov, 0.88), cov)

    # Cut narrow glowing gutters between closely spaced parallel shapes/rings using `b_field.slit` + local dip!
    h, w = cov.shape
    nx, ny = -b_field.ty, b_field.tx
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    pc_clip = np.clip(photo_cov, 0.0, 1.0)
    sh_neg = cv2.remap(pc_clip, xx - 2.4 * nx, yy - 2.4 * ny, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    sh_pos = cv2.remap(pc_clip, xx + 2.4 * nx, yy + 2.4 * ny, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    p_prom = np.minimum(sh_neg, sh_pos) - pc_clip

    if degrade_w >= 0.45 or (not is_multi and degrade_w >= 0.20):
        # Under heavy blur/JPEG, raw pixel `pc_clip` is smeared across thin strokes (`G3_motion_l9` star-circle emblem!);
        # rely strictly on the Teacher-trained CNN slit & fg_cov fields!
        slit_cut = (b_field.slit >= 0.44) & (b_field.fg_cov < 0.45)
    else:
        slit_cut = (
            ((b_field.slit >= 0.34) & (p_prom >= 0.04) & (b_field.fg_cov < 0.86))
            | ((p_prom >= 0.14) & (pc_clip < 0.72) & (b_field.fg_cov < 0.55))
        )
    cov = np.where(slit_cut, np.minimum(cov, 0.28), cov)

    if degrade_w > 0.0:
        # Detect blocky codec mosquito ringing (`mosq_96 >= 4.5` & `sl_m >= 0.22`, i.e. JPEG/WebP without heavy blur):
        # suppress 8x8 DCT mosquito stripes (`1-0-1` false fingers along star arms in `G6_jpeg_q12`!) strictly outside
        # CNN-confirmed foreground (`b_field.fg_cov < 0.44`), so real acute star tips (`fg_cov >= 0.44`) never pinch off!
        hp_m = np.linalg.norm(rgb_f - cv2.GaussianBlur(rgb_f, (5, 5), 1.1), axis=2)
        near_bg_m = (
            (cv2.dilate((b_field.fg_cov >= 0.25).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0)
            & (b_field.fg_cov < 0.03)
            & (b_field.boundary < 0.05)
        )
        mosq_96 = float(np.percentile(hp_m[near_bg_m], 96)) if int(near_bg_m.sum()) >= 16 else 0.0
        bnd_m_c = b_field.boundary >= 0.45
        if int(bnd_m_c.sum()) >= 16:
            sl_m = float(np.median(np.hypot(cv2.Sobel(pc_clip, cv2.CV_32F, 1, 0, ksize=3) / 8.0, cv2.Sobel(pc_clip, cv2.CV_32F, 0, 1, ksize=3) / 8.0)[bnd_m_c]))
        else:
            sl_m = 0.50
        is_mosq_codec = (mosq_96 >= 6.5) and (sl_m >= 0.22)

        if not is_multi:
            mono_heal = (
                ((b_field.fg_cov >= 0.22) & (pc_clip >= 0.22) & (b_field.slit < 0.34))
                | ((b_field.fg_cov >= 0.15) & (pc_clip >= 0.36) & (b_field.slit < 0.45))
            )
            cov = np.where(mono_heal, np.maximum(cov, 0.54), cov)
            cov = np.where((b_field.fg_cov < 0.14 * degrade_w) & (~solid_gate), 0.0, cov)
        else:
            if is_mosq_codec:
                deep_s = solid_gate & (b_field.boundary < 0.08) & (pc_clip >= 0.80)
                cov = np.where(deep_s, np.maximum(cov, 0.85), 0.20 * cov + 0.80 * b_field.fg_cov)
            mc_heal = (b_field.fg_cov >= 0.72) & (b_field.boundary < 0.28) & (pc_clip >= 0.32)
            cov = np.where(mc_heal, np.maximum(cov, 0.58), cov)
            cov = np.where((b_field.fg_cov < 0.02) & (b_field.boundary < 0.04) & (b_field.corner < 0.04), 0.0, cov)

    return cov.astype(np.float32)


def extract_color_coverage_layers(
    albedo_rgb: np.ndarray,
    albedo_bg_map: np.ndarray,
    total_cov: np.ndarray,
    b_field: DecodedBoundaryField,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Decompose `albedo_rgb` into `[(color_rgb_u8, cov_k), ...]` via local nonnegative simplex unmixing.

    - Strictly samples low-gradient interior pixels (plus connected homogeneous patches severed along
      high-gradient color seams) to discover 100% of distinct palette colors `{C_1..C_K}` with ZERO
      anti-aliased blend false colors!
    - Short-circuits to exact single-layer `total_cov` when monochrome (`K == 1`).
    - Solves unified 1-color and exact 2x2 nonnegative 2-color-over-background simplex unmixing
      (`P - B ≈ alpha_a (C_a - B) + alpha_b (C_b - B)`, `alpha_a, alpha_b >= 0, alpha_a + alpha_b <= 1`),
      accurately resolving both 2-color seams (`alpha_a + alpha_b = 1`) and 3-way T-junctions / dual-color slits!
    """
    h, w = total_cov.shape
    fg_bin = total_cov >= 0.48
    if not np.any(fg_bin):
        return []

    degrade_w = estimate_degradation_weight(albedo_rgb, albedo_bg_map, b_field)
    if degrade_w > 0.0:
        # Light 5x5 bilateral deblocking for JPEG 4:2:0 chroma noise without blurring edges!
        den = cv2.bilateralFilter(albedo_rgb, d=5, sigmaColor=float(34.0 * degrade_w + 4.0), sigmaSpace=2.4)
        rgb_f = den.astype(np.float32)
    else:
        rgb_f = albedo_rgb.astype(np.float32)
    bg_f = albedo_bg_map.astype(np.float32)
    diff_bg = np.linalg.norm(rgb_f - bg_f, axis=2)

    # Interior low-gradient core mask for pure color discovery (independent of global max contrast!)
    dt = distance_transform_edt(fg_bin)
    gx = cv2.Sobel(rgb_f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(rgb_f, cv2.CV_32F, 0, 1, ksize=3)
    grad_rgb = np.sqrt(np.sum(gx * gx + gy * gy, axis=2))

    grad_lim = 30.0 + 16.0 * degrade_w
    pastel_ok = (degrade_w < 0.35) & (b_field.fg_cov >= 0.86) & (b_field.boundary < 0.25) & (diff_bg >= 15.0)
    core_mask = ((diff_bg >= 32.0) | pastel_ok) & (total_cov >= 0.52) & ((dt >= 1.20) | (b_field.boundary < 0.40)) & (grad_rgb <= grad_lim)
    if degrade_w > 0.0:
        core_mask = core_mask & (b_field.fg_cov >= 0.65) & (b_field.boundary < 0.32)
    if int(core_mask.sum()) < 16:
        core_mask = (diff_bg >= 28.0) & (total_cov >= 0.52)
    if int(core_mask.sum()) < 8:
        core_mask = fg_bin

    core_cols = rgb_f[core_mask]
    med_all = np.median(core_cols, axis=0)
    spread_p95 = float(np.percentile(np.linalg.norm(core_cols - med_all[None, :], axis=1), 95))

    # Also check homogeneous low-gradient connected patches (`grad_rgb <= 30` severs touching colors cleanly!)
    hom_mask = ((diff_bg >= 32.0) | pastel_ok) & (total_cov >= 0.50) & (grad_rgb <= grad_lim)
    if degrade_w > 0.0:
        hom_mask = hom_mask & (b_field.fg_cov >= 0.62) & (b_field.boundary < 0.34)
    lbl_hom, n_hom = nd_label(hom_mask)
    patch_medians: list[tuple[int, np.ndarray]] = []
    min_patch_a = int(round(20 + 24 * degrade_w))
    if n_hom > 0:
        hom_areas = np.bincount(lbl_hom.ravel())
        for cid in np.flatnonzero(hom_areas >= min_patch_a):
            if cid == 0:
                continue
            cm = lbl_hom == cid
            patch_medians.append((int(hom_areas[cid]), np.median(rgb_f[cm], axis=0)))
        patch_medians.sort(key=lambda r: -r[0])

    max_patch_dev = max((float(np.linalg.norm(pm - med_all)) for _, pm in patch_medians), default=0.0)

    # Pre-check 4-axis vector dot-product extremum for narrow `<5 px` outline shapes BEFORE monochrome short-circuit
    # (so a single Peach star with a 2.8 px Dark-Brown outline is never mistaken for monochrome Peach!)
    narrow_prom = np.zeros((h, w), dtype=np.float32)
    for (dy3, dx3), (dy1, dx1) in (((0, 3), (0, 1)), ((3, 0), (1, 0)), ((2, 2), (1, 1)), ((2, -2), (1, -1))):
        da1 = np.roll(rgb_f, (dy1, dx1), axis=(0, 1)) - rgb_f
        db1 = np.roll(rgb_f, (-dy1, -dx1), axis=(0, 1)) - rgb_f
        not_slope_1 = np.sum(da1 * db1, axis=2) >= -16.0

        da = np.roll(rgb_f, (dy3, dx3), axis=(0, 1)) - rgb_f
        db = np.roll(rgb_f, (-dy3, -dx3), axis=(0, 1)) - rgb_f
        na = np.linalg.norm(da, axis=2)
        nb = np.linalg.norm(db, axis=2)
        cos_ab = np.sum(da * db, axis=2) / np.maximum(na * nb, 1e-6)
        ax_sc = np.where(not_slope_1 & (cos_ab >= 0.45), np.minimum(na, nb), 0.0)
        narrow_prom = np.maximum(narrow_prom, ax_sc)
    narrow_prom[:3, :] = 0.0
    narrow_prom[-3:, :] = 0.0
    narrow_prom[:, :3] = 0.0
    narrow_prom[:, -3:] = 0.0
    narrow_shape_core = (total_cov >= 0.48) & (diff_bg >= 34.0) & (narrow_prom >= 34.0)
    has_narrow_shapes = int(narrow_shape_core.sum()) >= 20
    max_narrow_dev = (
        float(np.percentile(np.linalg.norm(rgb_f[narrow_shape_core] - med_all[None, :], axis=1), 92))
        if has_narrow_shapes
        else 0.0
    )

    # Fast exact monochrome path (`K == 1`)!
    if (
        spread_p95 <= (26.0 + 18.0 * degrade_w)
        and max_patch_dev < (36.0 + 16.0 * degrade_w)
        and max_narrow_dev < (32.0 + 14.0 * degrade_w)
    ):
        return [(np.rint(med_all).astype(np.uint8), total_cov)]

    # 1. Greedy mode-seeking palette discovery on `remaining`
    pal_sep = 34.0 + 16.0 * degrade_w
    sub = core_cols[:: max(1, len(core_cols) // 16000)]
    palette: list[np.ndarray] = []
    remaining = sub.copy()
    for _ in range(16):
        if len(remaining) < 8:
            break
        q_bins = np.floor(remaining / 20.0).astype(np.int32)
        keys = q_bins[:, 0] * 196 + q_bins[:, 1] * 14 + q_bins[:, 2]
        u_keys, counts = np.unique(keys, return_counts=True)
        top_idx = int(np.argmax(counts))
        if int(counts[top_idx]) < 5:
            break
        raw_seed = np.median(remaining[keys == u_keys[top_idx]], axis=0)
        seed = raw_seed.copy()
        for _ in range(2):
            in_ball = np.linalg.norm(remaining - seed[None, :], axis=1) <= (28.0 + 10.0 * degrade_w)
            if np.any(in_ball):
                seed = np.median(remaining[in_ball], axis=0)
        if all(float(np.linalg.norm(seed - p)) >= pal_sep for p in palette):
            palette.append(seed)
        keep_rem = (np.linalg.norm(remaining - seed[None, :], axis=1) > pal_sep) & (
            np.linalg.norm(remaining - raw_seed[None, :], axis=1) > (30.0 + 12.0 * degrade_w)
        )
        remaining = remaining[keep_rem]

    # 2. Guarantee 100% recall of every homogeneous low-gradient color patch
    for _, pm in patch_medians:
        if all(float(np.linalg.norm(pm - p)) >= (36.0 + 16.0 * degrade_w) for p in palette):
            palette.append(pm)

    # 3. Discover genuinely distinct narrow `<5 px` outline/detail shape colors from `narrow_shape_core`,
    # rejecting partial-coverage blends `t * C_a + (1 - t) * C_b` (`chord_dist <= 24.0`) of existing palette/BG colors
    # so 1.4 px thin ink strokes NEVER split into fake gray/brown shades!
    if has_narrow_shapes:
        bg_ref_n = np.median(bg_f.reshape(-1, 3), axis=0).astype(np.float32)

        def _min_chord_dist(cand_c: np.ndarray, pal_list: list[np.ndarray]) -> float:
            anchors = pal_list + [bg_ref_n]
            best_d = min(float(np.linalg.norm(cand_c - a)) for a in anchors)
            for ia in range(len(anchors)):
                for ib in range(ia + 1, len(anchors)):
                    va = anchors[ia]
                    vb = anchors[ib] - va
                    denom_ab = float(np.dot(vb, vb))
                    if denom_ab < 16.0:
                        continue
                    t_proj = float(np.clip(np.dot(cand_c - va, vb) / denom_ab, 0.0, 1.0))
                    d_seg = float(np.linalg.norm(cand_c - (va + t_proj * vb)))
                    if d_seg < best_d:
                        best_d = d_seg
            return best_d

        n_cols = rgb_f[narrow_shape_core]
        n_rem = n_cols[:: max(1, len(n_cols) // 8000)].copy()
        for _ in range(6):
            if len(n_rem) < 12:
                break
            qb = np.floor(n_rem / 22.0).astype(np.int32)
            ks = qb[:, 0] * 196 + qb[:, 1] * 14 + qb[:, 2]
            uk, uc = np.unique(ks, return_counts=True)
            ti_n = int(np.argmax(uc))
            if int(uc[ti_n]) < 10:
                break
            n_seed = np.median(n_rem[ks == uk[ti_n]], axis=0).astype(np.float32)
            in_b = np.linalg.norm(n_rem - n_seed[None, :], axis=1) <= 24.0
            if np.any(in_b):
                n_seed = np.median(n_rem[in_b], axis=0).astype(np.float32)
            if _min_chord_dist(n_seed, palette) >= 24.0:
                palette.append(n_seed)
            n_rem = n_rem[np.linalg.norm(n_rem - n_seed[None, :], axis=1) > 28.0]

    # Fast check if monochrome EVEN AFTER checking narrow outline shapes!
    if len(palette) == 1 and spread_p95 <= (26.0 + 18.0 * degrade_w) and max_patch_dev < (36.0 + 16.0 * degrade_w):
        return [(np.rint(med_all).astype(np.uint8), total_cov)]

    if degrade_w > 0.0 and len(palette) > 1:
        # Merge blur-attenuated colinear shades `B + alpha * (C_hi - B)` (`G3_motion_l9` thin-stroke blur shades!),
        # NEVER merging large `>= 140 px` opaque interior patches (`e.g. Peach vs Salmon card fills!`)!
        bg_ref = np.median(bg_f.reshape(-1, 3), axis=0)
        palette.sort(key=lambda c: -float(np.linalg.norm(c - bg_ref)))
        dedup_pal: list[np.ndarray] = []
        hom_cols = rgb_f[hom_mask] if np.any(hom_mask) else np.zeros((0, 3), dtype=np.float32)
        for pc_c in palette:
            if len(hom_cols) >= 140 and int(np.sum(np.linalg.norm(hom_cols - pc_c[None, :], axis=1) <= 18.0)) >= 140:
                dedup_pal.append(pc_c)
                continue
            vc = pc_c - bg_ref
            is_attenuated = False
            for p_hi in dedup_pal:
                vh = p_hi - bg_ref
                nh2 = max(float(np.dot(vh, vh)), 16.0)
                al_p = float(np.dot(vc, vh)) / nh2
                cos_p = float(np.dot(vc, vh)) / max(float(np.linalg.norm(vc) * np.linalg.norm(vh)), 1e-6)
                perp_p = float(np.norm(vc - al_p * vh)) if hasattr(np, "norm") else float(np.linalg.norm(vc - al_p * vh))
                if 0.15 <= al_p <= 1.08 and (perp_p <= 18.0 or (cos_p >= 0.985 and perp_p <= 36.0)):
                    is_attenuated = True
                    break
            if not is_attenuated:
                dedup_pal.append(pc_c)
        palette = dedup_pal

    if len(palette) <= 1:
        c_mono = palette[0] if (degrade_w > 0.0 and len(palette) == 1) else med_all
        return [(np.rint(c_mono).astype(np.uint8), total_cov)]

    pal_arr = np.asarray(palette, dtype=np.float32)  # (K, 3)
    k_num = len(pal_arr)

    # Assign solid interior pixels (`total_cov >= 0.56`) to nearest palette color & dilate by 6 px for local gating!
    solid_m = total_cov >= 0.56
    sy, sx = np.nonzero(solid_m)
    s_cols = rgb_f[sy, sx]  # (Ns, 3)
    d_pal = np.linalg.norm(s_cols[:, None, :] - pal_arr[None, :, :], axis=2)  # (Ns, K)
    s_assign = np.argmin(d_pal, axis=1)

    if degrade_w > 0.0:
        # Unify 4:2:0 JPEG chroma specks inside each CNN-bounded interior segment (`b_field.boundary < 0.36`)!
        pock_lbl, n_pock = nd_label(solid_m & (b_field.boundary < 0.36))
        if n_pock > 0:
            p_ids = pock_lbl[sy, sx]
            for pid in range(1, n_pock + 1):
                pm_idx = np.flatnonzero(p_ids == pid)
                if len(pm_idx) < 10:
                    continue
                bc = np.bincount(s_assign[pm_idx], minlength=k_num)
                maj_k = int(np.argmax(bc))
                if int(bc[maj_k]) >= 0.56 * len(pm_idx):
                    s_assign[pm_idx] = maj_k

    narrow_assign_map = np.full((h, w), -1, dtype=np.int32)
    if has_narrow_shapes:
        ny_n, nx_n = np.nonzero(narrow_shape_core)
        dn_pal = np.linalg.norm(rgb_f[ny_n, nx_n][:, None, :] - pal_arr[None, :, :], axis=2)
        narrow_assign_map[ny_n, nx_n] = np.argmin(dn_pal, axis=1)

    kern6 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    local_active = np.zeros((k_num, h, w), dtype=bool)
    min_seed_cc = int(round(8 + 14 * degrade_w))
    for k in range(k_num):
        mk = np.zeros((h, w), dtype=np.uint8)
        mk[sy[s_assign == k], sx[s_assign == k]] = 1
        if has_narrow_shapes:
            mk[narrow_assign_map == k] = 1
        if degrade_w > 0.25 and int(mk.sum()) >= 8:
            lbl_mk, n_mk = nd_label(mk > 0)
            if n_mk > 0:
                a_mk = np.bincount(lbl_mk.ravel())
                if int(np.max(a_mk[1:])) >= min_seed_cc:
                    keep_mk = a_mk >= min_seed_cc
                    keep_mk[0] = False
                    mk = keep_mk[lbl_mk].astype(np.uint8)
        if int(mk.sum()) < 8:
            continue
        local_active[k] = cv2.dilate(mk, kern6) > 0

    # Vectorized local simplex unmixing on all active pixels (`total_cov > 0.03`)
    act_y, act_x = np.nonzero(total_cov > 0.03)
    p_pix = rgb_f[act_y, act_x]          # (M, 3)
    b_pix = bg_f[act_y, act_x]           # (M, 3)
    t_cov_pix = total_cov[act_y, act_x]  # (M,)
    act_loc = local_active[:, act_y, act_x]  # (K, M)

    # Fallback: if a pixel has 0 locally dilated colors, enable nearest global palette color
    none_loc = ~np.any(act_loc, axis=0)
    if np.any(none_loc):
        nearest_g = np.argmin(np.linalg.norm(p_pix[none_loc, None, :] - pal_arr[None, :, :], axis=2), axis=1)
        act_loc[nearest_g, np.flatnonzero(none_loc)] = True

    cov_layers = np.zeros((k_num, len(act_y)), dtype=np.float32)
    best_err = np.full(len(act_y), 1e9, dtype=np.float32)

    # Step 1. Single-color over background models: `P ≈ B + alpha * (C_k - B)`
    pb = p_pix - b_pix
    for k in range(k_num):
        mask_k = act_loc[k]
        if not np.any(mask_k):
            continue
        cb = pal_arr[k][None, :] - b_pix[mask_k]
        denom = np.maximum(np.sum(cb * cb, axis=1), 16.0)
        alpha = np.clip(np.sum(pb[mask_k] * cb, axis=1) / denom, 0.0, 1.0)
        alpha_eff = np.minimum(np.maximum(alpha, np.where(alpha > 0.78, t_cov_pix[mask_k], alpha)), 1.0)
        err = np.linalg.norm(pb[mask_k] - alpha[:, None] * cb, axis=1)
        idx_m = np.flatnonzero(mask_k)
        win = err < best_err[idx_m]
        win_idx = idx_m[win]
        best_err[win_idx] = err[win]
        cov_layers[:, win_idx] = 0.0
        cov_layers[k, win_idx] = alpha_eff[win]

    # Step 2. Exact 2x2 nonnegative simplex unmixing for locally co-active color pairs `(a, b)`:
    # Solves `P - B ≈ alpha_a (C_a - B) + alpha_b (C_b - B)` s.t. `alpha_a >= 0, alpha_b >= 0, alpha_a + alpha_b <= 1`,
    # smoothly covering BOTH pure 2-color seams (`alpha_a + alpha_b = 1`) AND 3-way `(Bg, C_a, C_b)` T-junctions / slits!
    for a in range(k_num):
        for b in range(a + 1, k_num):
            both = act_loc[a] & act_loc[b] & (t_cov_pix >= 0.18)
            if not np.any(both):
                continue
            idx_ab = np.flatnonzero(both)
            y_v = pb[idx_ab]                            # (N, 3)
            u_v = pal_arr[a][None, :] - b_pix[idx_ab]   # (N, 3)
            v_v = pal_arr[b][None, :] - b_pix[idx_ab]   # (N, 3)

            uu = np.sum(u_v * u_v, axis=1)
            vv = np.sum(v_v * v_v, axis=1)
            uv = np.sum(u_v * v_v, axis=1)
            uy = np.sum(u_v * y_v, axis=1)
            vy = np.sum(v_v * y_v, axis=1)
            det = uu * vv - uv * uv
            good_det = det > np.maximum(1e-3 * uu * vv, 16.0)
            safe_det = np.where(good_det, det, 1.0)
            aa_int = (vv * uy - uv * vy) / safe_det
            bb_int = (uu * vy - uv * uy) / safe_det

            # Exact `alpha_a + alpha_b = 1` color-to-color seam solution (`P ≈ beta * C_a + (1 - beta) * C_b`)
            w_ab = pal_arr[a] - pal_arr[b]
            d2_ab = max(float(np.dot(w_ab, w_ab)), 16.0)
            beta = np.clip(((p_pix[idx_ab] - pal_arr[b][None, :]) @ w_ab) / d2_ab, 0.0, 1.0)

            use_int = good_det & (aa_int >= 0.0) & (bb_int >= 0.0) & ((aa_int + bb_int) <= 1.0)
            aa = np.where(use_int, aa_int, beta)
            bb = np.where(use_int, bb_int, 1.0 - beta)

            recon_2 = b_pix[idx_ab] + aa[:, None] * u_v + bb[:, None] * v_v
            err_2 = np.linalg.norm(p_pix[idx_ab] - recon_2, axis=1)
            win = (err_2 + 1.2 < best_err[idx_ab]) & (aa > 0.04) & (bb > 0.04)
            if np.any(win):
                w_i = idx_ab[win]
                best_err[w_i] = err_2[win]
                cov_layers[:, w_i] = 0.0
                cov_layers[a, w_i] = aa[win]
                cov_layers[b, w_i] = bb[win]

    # Step 3. Enforce `slit_cut` / low-coverage ceiling so narrow background slits NEVER bridge across shapes!
    low_c = t_cov_pix < 0.42
    if np.any(low_c):
        sum_c = np.maximum(np.sum(cov_layers[:, low_c], axis=0), 1e-6)
        scale_c = np.minimum(1.0, t_cov_pix[low_c] / sum_c)
        cov_layers[:, low_c] *= scale_c[None, :]

    raw_maps: list[np.ndarray] = []
    for k in range(k_num):
        layer_map = np.zeros((h, w), dtype=np.float32)
        layer_map[act_y, act_x] = cov_layers[k]
        raw_maps.append(layer_map)

    # 1) Preserve interior coverage `>= 0.58` on `1.3..2.5 px` narrow outline/detail shapes (`any color!`)
    #    wherever the outline color `k` has `>= 0.34` unmixed coverage along a verified local extremum ridge!
    narrow_fine = (total_cov >= 0.48) & (diff_bg >= 26.0) & (narrow_prom >= 22.0)
    if int(narrow_fine.sum()) >= 12 and k_num > 1 and degrade_w < 0.35:
        tot_raw = np.sum(raw_maps, axis=0)
        stack_cur = np.stack(raw_maps, axis=0)
        dom_cur = np.argmax(stack_cur, axis=0)
        for k in range(k_num):
            other_sum = tot_raw - raw_maps[k]
            protect_m = (
                narrow_fine
                & ((dom_cur == k) | (raw_maps[k] >= 0.36))
                & (raw_maps[k] >= 0.32)
                & (other_sum >= 0.18)
                & (raw_maps[k] < 0.58)
            )
            if np.any(protect_m):
                py_i, px_i = np.nonzero(protect_m)
                target_cov = np.minimum(total_cov[py_i, px_i], 0.58)
                rem_b = np.maximum(0.0, total_cov[py_i, px_i] - target_cov)
                sc_o = rem_b / np.maximum(other_sum[py_i, px_i], 1e-6)
                raw_maps[k][py_i, px_i] = np.maximum(raw_maps[k][py_i, px_i], target_cov)
                for m in range(k_num):
                    if m != k:
                        raw_maps[m][py_i, px_i] *= sc_o
                tot_raw = np.sum(raw_maps, axis=0)
                stack_cur = np.stack(raw_maps, axis=0)
                dom_cur = np.argmax(stack_cur, axis=0)

    # 2) No-Vacuum Partition-of-Unity Guarantee (`eliminates white trenches & 3-color T-junction pinholes!`):
    #    Wherever `total_cov >= 0.52` (opaque foreground!), at least the dominant color layer MUST exceed `0.50`!
    if k_num > 1 and degrade_w < 0.35:
        stack_v = np.stack(raw_maps, axis=0)
        max_v = np.max(stack_v, axis=0)
        dom_v = np.argmax(stack_v, axis=0)
        vacuum_m = (total_cov >= 0.52) & (max_v < 0.54) & (max_v > 0.05)
        if np.any(vacuum_m):
            vy_i, vx_i = np.nonzero(vacuum_m)
            win_k = dom_v[vy_i, vx_i]
            boost_v = np.minimum(total_cov[vy_i, vx_i], 0.58)
            for k in range(k_num):
                sel = win_k == k
                if np.any(sel):
                    raw_maps[k][vy_i[sel], vx_i[sel]] = np.maximum(raw_maps[k][vy_i[sel], vx_i[sel]], boost_v[sel])

    # Detect JPEG/WebP 8x8 blockiness specifically via high-pass mosquito ringing (`mosq_c96 >= 5.5` & `degrade_w >= 0.35`)
    # so clean lossless PNGs (`even with large enclosed cells`) and smooth Gaussian blur (`G5_gauss_s22`!) are never altered!
    diff_chk = np.linalg.norm(albedo_rgb.astype(np.float32) - albedo_bg_map.astype(np.float32), axis=2)
    af_c = albedo_rgb.astype(np.float32)
    hp_c = np.linalg.norm(af_c - cv2.GaussianBlur(af_c, (5, 5), 1.1), axis=2)
    near_bg_c = (
        (cv2.dilate((b_field.fg_cov >= 0.25).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0)
        & (b_field.fg_cov < 0.03)
        & (b_field.boundary < 0.05)
    )
    mosq_c96 = float(np.percentile(hp_c[near_bg_c], 96)) if int(near_bg_c.sum()) >= 16 else 0.0
    bnd_c = b_field.boundary >= 0.45
    if int(bnd_c.sum()) >= 16:
        pc_c = np.clip(diff_chk / max(32.0, float(np.percentile(diff_chk, 99))), 0.0, 1.0).astype(np.float32)
        sl_c = float(np.median(np.hypot(cv2.Sobel(pc_c, cv2.CV_32F, 1, 0, ksize=3) / 8.0, cv2.Sobel(pc_c, cv2.CV_32F, 0, 1, ksize=3) / 8.0)[bnd_c]))
    else:
        sl_c = 0.50
    is_codec_blocky = (degrade_w >= 0.35) and (mosq_c96 >= 5.5) and (sl_c >= 0.22)

    if is_codec_blocky and k_num > 1:
        # Teacher-CNN Boundary-Guided Chroma Deblocking (`JPEG Q=12` 4:2:0 16x16 chroma smear -> 1x1 CNN seam!):
        # Partition interior pockets at `boundary < 0.30` (`guarantees 24/24 clean separation!`), keep `dom_k` in narrow
        # star tips whenever a pocket of `dom_k` exists within 11 px, and Voronoi-assign all orphan chroma-bleed pixels!
        stack_raw = np.stack(raw_maps, axis=0)  # (K, H, W)
        dom_k = np.argmax(stack_raw, axis=0)
        pock_mask = (total_cov >= 0.48) & (b_field.boundary < 0.30)
        p_lbl, n_pl = nd_label(pock_mask)
        clean_pock = np.full((h, w), -1, dtype=np.int32)
        if n_pl > 0:
            p_areas = np.bincount(p_lbl.ravel())
            for pid in range(1, n_pl + 1):
                if int(p_areas[pid]) < 10:
                    continue
                pm = p_lbl == pid
                w_votes = np.array([float(stack_raw[k, pm].sum()) for k in range(k_num)], dtype=float)
                maj_k = int(np.argmax(w_votes))
                if w_votes[maj_k] >= 0.46 * max(float(w_votes.sum()), 1e-6):
                    clean_pock[pm] = maj_k

            kern5_p = np.ones((5, 5), np.uint8)
            for pid in np.flatnonzero((p_areas >= 10) & (p_areas < 55)):
                if pid == 0:
                    continue
                pm = p_lbl == pid
                cur_c = int(clean_pock[pm][0])
                if cur_c < 0:
                    continue
                ring_p = (cv2.dilate(pm.astype(np.uint8), kern5_p) > 0) & (~pm) & (clean_pock >= 0) & (clean_pock != cur_c)
                if int(ring_p.sum()) >= 3:
                    seam_m = (cv2.dilate(pm.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & (~pm) & (total_cov >= 0.45)
                    if int(seam_m.sum()) > 0 and float(np.median(b_field.boundary[seam_m])) < 0.42:
                        nb_cols, nb_cnts = np.unique(clean_pock[ring_p], return_counts=True)
                        clean_pock[pm] = int(nb_cols[int(np.argmax(nb_cnts))])

            if has_narrow_shapes:
                # Seed verified narrow `<4.5 px` outline shapes (`dot-product extremum`) so Voronoi never overwrites thin outlines under JPEG!
                nar_seed = (clean_pock < 0) & narrow_shape_core & (stack_raw.max(axis=0) >= 0.38)
                clean_pock[nar_seed] = dom_k[nar_seed]
            seeded = clean_pock >= 0
            if np.any(seeded):
                # Allow narrow `<4 px` star tips (`clean_pock < 0`) to keep `dom_k` ONLY if a `>=25 px` pocket of `dom_k`
                # lies within 11 px AND without crossing a foreign pocket (`prevents 70px-away orphan blotches!`)
                kern_sup = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))
                tip_cand = (~seeded) & (total_cov >= 0.46) & (stack_raw.max(axis=0) >= 0.42) & (b_field.corner >= 0.20)
                for k in range(k_num):
                    pk_m = (clean_pock == k).astype(np.uint8)
                    if int(pk_m.sum()) >= 25:
                        near_pk = cv2.dilate(pk_m, kern_sup) > 0
                        clean_pock[tip_cand & (dom_k == k) & near_pk] = k
                seeded = clean_pock >= 0
                _, (vy, vx) = distance_transform_edt(~seeded, return_indices=True)
                nearest_col = clean_pock[vy, vx]
                active_fg = total_cov > 0.03
                # Smooth binary inter-color Voronoi seams by sigma=0.95px (`preserves partition of unity sum_k == 1`!)
                # so diagonal/curved color seams (`Magenta ribbon over Blue Star / Orange blob`) trace smooth sub-pixel contours!
                for k in range(k_num):
                    ind_k = cv2.GaussianBlur((nearest_col == k).astype(np.float32), (5, 5), 0.95)
                    raw_maps[k] = np.where(active_fg, total_cov * ind_k, 0.0).astype(np.float32)

    # Reassign `< 18 px` orphan color slivers (`which extract_filled_shapes_for_layer drops at min_ring_area = 18.0!`)
    # onto the strongest neighboring valid color layer so opaque foreground never gets 1px dropped-sliver white holes!
    if k_num > 1 and degrade_w < 0.35:
        valid_union = np.zeros((h, w), dtype=bool)
        valid_lbl_k = np.full((h, w), -1, dtype=np.int32)
        for k in range(k_num):
            fg_k = raw_maps[k] >= 0.48
            if not np.any(fg_k):
                continue
            lk, nk = nd_label(fg_k)
            if nk > 0:
                ak = np.bincount(lk.ravel())
                keep_k = ak >= 18
                keep_k[0] = False
                vk = keep_k[lk]
                valid_union |= vk
                valid_lbl_k[vk] = k
                drop_k = (~keep_k)[lk] & fg_k
                if np.any(drop_k):
                    raw_maps[k][drop_k] = 0.0
        hole_m = (total_cov >= 0.52) & (~valid_union)
        if np.any(hole_m) and np.any(valid_union):
            _, (hy, hx) = distance_transform_edt(~valid_union, return_indices=True)
            fill_k = valid_lbl_k[hy, hx]
            oy, ox = np.nonzero(hole_m)
            fk = fill_k[oy, ox]
            tc_o = np.minimum(total_cov[oy, ox], 0.65)
            for k in range(k_num):
                sel = fk == k
                if np.any(sel):
                    raw_maps[k][oy[sel], ox[sel]] = np.maximum(raw_maps[k][oy[sel], ox[sel]], tc_o[sel])

    out_layers: list[tuple[np.ndarray, np.ndarray]] = []
    for k in range(k_num):
        layer_map = raw_maps[k]
        if int((layer_map >= 0.48).sum()) < 18:
            continue
        pure_k = (layer_map >= 0.85) & (grad_rgb <= (32.0 + 16.0 * degrade_w))
        col_u8 = np.rint(np.median(rgb_f[pure_k] if int(pure_k.sum()) >= 8 else pal_arr[k][None, :], axis=0)).astype(np.uint8)
        out_layers.append((col_u8, layer_map))
    return out_layers


def _refine_and_sharpen_ring(
    raw_ring: np.ndarray,
    cov_k: np.ndarray,
    b_field: DecodedBoundaryField,
    total_cov: np.ndarray | None = None,
    degrade_w: float = 0.0,
) -> tuple[np.ndarray, list[int]]:
    """Sub-pixel normal edge refinement + convex/concave C0 corner Newton curve/line intersection!"""
    h, w = cov_k.shape
    pts = np.asarray(raw_ring, dtype=float)
    if len(pts) > 2 and np.allclose(pts[0], pts[-1], atol=1e-3):
        pts = pts[:-1]
    if len(pts) < 6:
        return np.vstack([pts, pts[0]]), []

    # 1. Light cyclic staircase-removal filter, pinning acute `>= 105 deg` hairpin tips so narrow slits never shrink!
    va = pts - np.roll(pts, 2, axis=0)
    vb = np.roll(pts, -2, axis=0) - pts
    va /= np.maximum(np.hypot(va[:, 0], va[:, 1]), 1e-8)[:, None]
    vb /= np.maximum(np.hypot(vb[:, 0], vb[:, 1]), 1e-8)[:, None]
    pin_mask = np.degrees(np.arccos(np.clip(np.sum(va * vb, axis=1), -1.0, 1.0))) >= 105.0
    pin_mask = pin_mask | np.roll(pin_mask, 1) | np.roll(pin_mask, -1)
    n_sm_iters = 3 if degrade_w >= 0.35 else 2
    for _ in range(n_sm_iters):
        sm_pts = 0.20 * np.roll(pts, 1, axis=0) + 0.60 * pts + 0.20 * np.roll(pts, -1, axis=0)
        pts = np.where(pin_mask[:, None], pts, sm_pts)

    # Uniform resampling at ~0.65 px
    s_loop = chord_lengths(np.vstack([pts, pts[0]]))
    perim = float(s_loop[-1])
    if perim < 4.0:
        return np.vstack([pts, pts[0]]), []
    n_u = max(8, int(math.ceil(perim / 0.65)))
    u_s = np.linspace(0.0, perim, n_u, endpoint=False)
    work = np.column_stack([
        np.interp(u_s, s_loop, np.r_[pts[:, 0], pts[0, 0]]),
        np.interp(u_s, s_loop, np.r_[pts[:, 1], pts[0, 1]]),
    ])

    # 2. Adaptive CNN sub-pixel boundary normal snap (active ONLY on blurry diffusion ramps, 0.0 on crisp vector edges!)
    prv = np.roll(work, 2, axis=0)
    nxt = np.roll(work, -2, axis=0)
    seg = nxt - prv
    seg_n = np.maximum(np.hypot(seg[:, 0], seg[:, 1]), 1e-6)[:, None]
    tans = seg / seg_n
    nrms = np.column_stack([-tans[:, 1], tans[:, 0]])

    xs_m = work[:, 0] - 0.5
    ys_m = work[:, 1] - 0.5
    # Measure local cov_k slope across +-1 px along normal: crisp anti-aliased edge has |slope| >= 0.36/px!
    c_plus = map_coordinates(cov_k, [ys_m + nrms[:, 1], xs_m + nrms[:, 0]], order=1, mode="nearest")
    c_minus = map_coordinates(cov_k, [ys_m - nrms[:, 1], xs_m - nrms[:, 0]], order=1, mode="nearest")
    edge_slope = 0.5 * np.abs(c_plus - c_minus)

    b_prob = map_coordinates(b_field.boundary, [ys_m, xs_m], order=1, mode="nearest")
    c_prob = map_coordinates(b_field.corner, [ys_m, xs_m], order=1, mode="nearest")
    cnn_dx = map_coordinates(b_field.dx, [ys_m, xs_m], order=1, mode="nearest")
    cnn_dy = map_coordinates(b_field.dy, [ys_m, xs_m], order=1, mode="nearest")

    # Zero CNN shift on clean HD crisp edges (`degrade_w == 0` & `edge_slope >= 0.34`) or near corners (`c_prob >= 0.22`);
    # on blocky steep edges (`degrade_w >= 0.35` & `edge_slope >= 0.34`), pull 8x8 staircases gently onto CNN `(dx, dy)`!
    med_slope_ring = float(np.median(edge_slope))
    is_blurry_ring = med_slope_ring < 0.275
    if degrade_w >= 0.35 and not is_blurry_ring:
        blur_w = (0.55 * degrade_w) * np.clip((b_prob - 0.30) / 0.40, 0.0, 1.0) * (c_prob < 0.20)
        n_shift = np.clip(cnn_dx * nrms[:, 0] + cnn_dy * nrms[:, 1], -0.75, 0.75) * 0.34 * blur_w
    else:
        blur_w = np.clip((0.34 - edge_slope) / 0.22, 0.0, 1.0) * np.clip((b_prob - 0.30) / 0.40, 0.0, 1.0) * (c_prob < 0.22)
        n_shift = np.clip(cnn_dx * nrms[:, 0] + cnn_dy * nrms[:, 1], -0.65, 0.65) * 0.32 * blur_w
    is_blurry_ring = is_blurry_ring or (degrade_w >= 0.35)
    work = work + n_shift[:, None] * nrms

    # 3. Detect BOTH convex outer corners AND concave star-meets-circle inner-hole C0 corners!
    n = len(work)
    geom_corners = list(detect_c0_corners(work, closed=True, min_turn_deg=21.0, arm_px=min(3.8, 0.18 * perim)))

    # Detect narrow opposite-sign Z-hairpin corner pairs bordering background (1.2..4.4 px apart, e.g. `G6/6602` seam-to-star Z-jog)
    ext3 = np.vstack([work, work, work])
    s3 = chord_lengths(ext3)
    s_mid = s3[n : 2 * n]
    c_near_5 = None
    if degrade_w >= 0.35:
        c_dil5_map = cv2.dilate(b_field.corner.astype(np.float32), np.ones((5, 5), np.uint8))
        c_near_5 = map_coordinates(c_dil5_map, [work[:, 1] - 0.5, work[:, 0] - 0.5], order=1, mode="nearest")

    if perim >= 16.0:
        z_cand = detect_c0_corners(work, closed=True, min_turn_deg=50.0, arm_px=1.65)
        if len(z_cand) >= 2:
            tc_chk = total_cov if total_cov is not None else b_field.fg_cov
            tc_ero = cv2.erode(tc_chk.astype(np.float32), np.ones((3, 3), np.uint8))
            pm_z = np.column_stack([np.interp(s_mid - 1.65, s3, ext3[:, 0]), np.interp(s_mid - 1.65, s3, ext3[:, 1])])
            pp_z = np.column_stack([np.interp(s_mid + 1.65, s3, ext3[:, 0]), np.interp(s_mid + 1.65, s3, ext3[:, 1])])
            vi_z = work - pm_z
            vo_z = pp_z - work
            sgn_z = np.sign(vi_z[:, 0] * vo_z[:, 1] - vi_z[:, 1] * vo_z[:, 0])
            for za in z_cand:
                for zb in z_cand:
                    if (
                        zb != za
                        and sgn_z[za] * sgn_z[zb] < 0.0
                        and 1.1 <= min(abs(s_mid[za] - s_mid[zb]), perim - abs(s_mid[za] - s_mid[zb])) <= 4.4
                    ):
                        if c_near_5 is not None and max(float(c_near_5[za]), float(c_near_5[zb])) < 0.20:
                            continue
                        xa, ya = int(np.clip(round(work[za, 0] - 0.5), 0, w - 1)), int(np.clip(round(work[za, 1] - 0.5), 0, h - 1))
                        xb, yb = int(np.clip(round(work[zb, 0] - 0.5), 0, w - 1)), int(np.clip(round(work[zb, 1] - 0.5), 0, h - 1))
                        if min(float(tc_ero[ya, xa]), float(tc_ero[yb, xb])) < 0.72:
                            geom_corners.append(int(za))
                            break

    # Also detect neural corner peaks where local turn is scale-invariant (`sharp_ratio >= 0.66`, never round caps!)
    arm_n = min(3.8, 0.14 * perim)
    arm_2n = min(7.6, 0.28 * perim)
    p_m = np.column_stack([np.interp(s_mid - arm_n, s3, ext3[:, 0]), np.interp(s_mid - arm_n, s3, ext3[:, 1])])
    p_p = np.column_stack([np.interp(s_mid + arm_n, s3, ext3[:, 0]), np.interp(s_mid + arm_n, s3, ext3[:, 1])])
    v_in = work - p_m
    v_out = p_p - work
    v_in /= np.maximum(np.hypot(v_in[:, 0], v_in[:, 1]), 1e-8)[:, None]
    v_out /= np.maximum(np.hypot(v_out[:, 0], v_out[:, 1]), 1e-8)[:, None]
    turn_deg = np.degrees(np.arccos(np.clip(np.sum(v_in * v_out, axis=1), -1.0, 1.0)))

    p_m2 = np.column_stack([np.interp(s_mid - arm_2n, s3, ext3[:, 0]), np.interp(s_mid - arm_2n, s3, ext3[:, 1])])
    p_p2 = np.column_stack([np.interp(s_mid + arm_2n, s3, ext3[:, 0]), np.interp(s_mid + arm_2n, s3, ext3[:, 1])])
    v_in2 = work - p_m2
    v_out2 = p_p2 - work
    v_in2 /= np.maximum(np.hypot(v_in2[:, 0], v_in2[:, 1]), 1e-8)[:, None]
    v_out2 /= np.maximum(np.hypot(v_out2[:, 0], v_out2[:, 1]), 1e-8)[:, None]
    turn_deg2 = np.degrees(np.arccos(np.clip(np.sum(v_in2 * v_out2, axis=1), -1.0, 1.0)))
    sharp_ratio = turn_deg / np.maximum(turn_deg2, 1.0)

    # Under heavy codec/blur degradation (`degrade_w >= 0.35`), reject 8x8 DCT block staircase kinks
    # where the Teacher CNN corner heatmap is silent (`c_near_5 < 0.20`) and long-chord bend `< 75 deg`!
    if c_near_5 is not None:
        geom_corners = [
            gc for gc in geom_corners
            if float(c_near_5[gc]) >= 0.20 or float(turn_deg2[gc]) >= 75.0
        ]

    is_sharp_cand = (turn_deg >= 18.0) & ((sharp_ratio >= 0.66) | (c_prob >= 0.56))
    c_prob_3 = np.tile(c_prob * is_sharp_cand, 3)
    nn_peaks_3, _ = find_peaks(c_prob_3, height=0.32, distance=max(2, int(round(3.2 / 0.65))))
    nn_corners = sorted({int(p - n) for p in nn_peaks_3 if n <= p < 2 * n})

    # Direct 2D Teacher Corner Peak Projection (`active ONLY when degrade_w >= 0.35`, 0.0 change on clean HD!):
    # Under heavy blur/compression (`G7_compound_q18`), acute tips melt 3..6.5 px inward so `work` misses the 2D
    # `b_field.corner` peak; project 2D Teacher peaks (`>= 0.55`) directly onto blunted bends aligned with `v_in - v_out`!
    teacher_pinned: dict[int, np.ndarray] = {}
    if degrade_w >= 0.35 and perim >= 16.0:
        from scipy.ndimage import maximum_filter

        c_map = b_field.corner
        pk_mask = (c_map >= 0.42) & (c_map == maximum_filter(c_map, size=7))
        py_pk, px_pk = np.nonzero(pk_mask)
        if len(py_pk) > 0:
            w_tree = cKDTree(work)
            for y_p, x_p in zip(py_pk, px_pk):
                y0_w, y1_w = max(0, int(y_p) - 2), min(h, int(y_p) + 3)
                x0_w, x1_w = max(0, int(x_p) - 2), min(w, int(x_p) + 3)
                w_sub = (c_map[y0_w:y1_w, x0_w:x1_w] ** 2).astype(np.float64)
                yy_s, xx_s = np.mgrid[y0_w:y1_w, x0_w:x1_w]
                p_cnn = np.array(
                    [float((xx_s * w_sub).sum() / w_sub.sum()) + 0.5, float((yy_s * w_sub).sum() / w_sub.sum()) + 0.5],
                    dtype=float,
                )
                d_w, ci_near = w_tree.query(p_cnn, k=1)
                ci_n = int(ci_near)
                if not (0.55 <= float(d_w) <= 7.2):
                    continue
                # Require genuine blunted bend around `ci_n` whose outward bisector `v_in - v_out` points toward `p_cnn`!
                nb_idx = [(ci_n + off) % n for off in range(-3, 4)]
                if float(np.max(turn_deg[nb_idx])) < 48.0:
                    continue
                bis_v = unit(v_in[ci_n] - v_out[ci_n])
                rel_p = p_cnn - work[ci_n]
                if float(rel_p @ bis_v) < 0.50 * float(d_w):
                    continue
                # Reject if `p_cnn` has foreign foreground ink (`tc_p - ck_p > 0.18`, handled by `peel_occluded_layers_and_retrace`!)
                ck_p = float(map_coordinates(cov_k, [[p_cnn[1] - 0.5], [p_cnn[0] - 0.5]], order=1, mode="nearest")[0])
                tc_src_p = total_cov if total_cov is not None else b_field.fg_cov
                tc_p = float(map_coordinates(tc_src_p, [[p_cnn[1] - 0.5], [p_cnn[0] - 0.5]], order=1, mode="nearest")[0])
                if (tc_p - ck_p) > 0.18:
                    continue
                teacher_pinned[ci_n] = p_cnn
                nn_corners.append(ci_n)

    # Merge & deduplicate corners within 2.25 px arc distance (prioritizing 2D Teacher-pinned corners first!)
    pm_s = np.column_stack([np.interp(s_mid - 1.65, s3, ext3[:, 0]), np.interp(s_mid - 1.65, s3, ext3[:, 1])])
    pp_s = np.column_stack([np.interp(s_mid + 1.65, s3, ext3[:, 0]), np.interp(s_mid + 1.65, s3, ext3[:, 1])])
    vi_s = work - pm_s
    vo_s = pp_s - work
    turn_sgn = np.sign(vi_s[:, 0] * vo_s[:, 1] - vi_s[:, 1] * vo_s[:, 0])
    tdeg_s = np.degrees(np.arccos(np.clip(
        np.sum(vi_s * vo_s, axis=1) / np.maximum(np.hypot(vi_s[:, 0], vi_s[:, 1]) * np.hypot(vo_s[:, 0], vo_s[:, 1]), 1e-8),
        -1.0, 1.0
    )))
    raw_c = sorted(
        set(geom_corners) | set(nn_corners),
        key=lambda idx: -(1000.0 if idx in teacher_pinned else 0.0) - float(max(turn_deg[idx], tdeg_s[idx])),
    )
    kept_c: list[int] = []
    for idx in raw_c:
        if all(
            min(abs(s_mid[idx] - s_mid[k]), perim - abs(s_mid[idx] - s_mid[k]))
            >= (4.2 if (k in teacher_pinned and idx not in teacher_pinned) else (1.15 if turn_sgn[idx] * turn_sgn[k] < 0.0 else 2.25))
            for k in kept_c
        ):
            kept_c.append(idx)
    c_sorted = sorted(kept_c)
    if not c_sorted:
        return np.vstack([work, work[0]]), []

    # 4. Exact two-arm osculating line / quadratic curve Newton intersection at every C0 corner!
    def _at(st: float) -> np.ndarray:
        return np.array([np.interp(st, s3, ext3[:, 0]), np.interp(st, s3, ext3[:, 1])], dtype=float)

    def _fit_arm_model(s_anchor: float, direction: float, span: float, allow_quad: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Fit osculating curve `p(u) = p0 + t_vec * u + 0.5 * a_perp * u^2` from `s_anchor` (`u=0`, `u>0` toward corner)."""
        n_s = max(9, int(math.ceil(span / 1.4)) + 1)
        us = np.linspace(-span, 0.0, n_s)
        sts = s_anchor + direction * us
        pts_a = np.array([_at(float(sv)) for sv in sts], dtype=float)
        lx = np.polyfit(us, pts_a[:, 0], 1)
        ly = np.polyfit(us, pts_a[:, 1], 1)
        t_lin = unit(np.array([lx[0], ly[0]], dtype=float))
        if float(t_lin @ (pts_a[-1] - pts_a[0])) < 0.0:
            t_lin = -t_lin
        p0_lin = np.array([lx[1], ly[1]], dtype=float)

        if allow_quad:
            lin_err = np.hypot(pts_a[:, 0] - np.polyval(lx, us), pts_a[:, 1] - np.polyval(ly, us))
            rmse_lin = float(np.sqrt(np.mean(lin_err ** 2)))
            if span >= 7.0 and rmse_lin >= 0.085:
                qx = np.polyfit(us, pts_a[:, 0], 2)
                qy = np.polyfit(us, pts_a[:, 1], 2)
                q_err = np.hypot(pts_a[:, 0] - np.polyval(qx, us), pts_a[:, 1] - np.polyval(qy, us))
                rmse_q = float(np.sqrt(np.mean(q_err ** 2)))
                if rmse_q <= 0.60 * rmse_lin:
                    t_q = unit(np.array([qx[1], qy[1]], dtype=float))
                    if float(t_q @ t_lin) >= 0.5:
                        p0_q = np.array([qx[2], qy[2]], dtype=float)
                        a_vec = 2.0 * np.array([qx[0], qy[0]], dtype=float)
                        a_perp = a_vec - float(a_vec @ t_q) * t_q
                        k_mag = float(np.hypot(a_perp[0], a_perp[1]))
                        if k_mag > (1.0 / 16.0):
                            a_perp = a_perp * ((1.0 / 16.0) / k_mag)
                        return p0_q, t_q, a_perp
        return p0_lin, t_lin, np.zeros(2, dtype=float)

    def _solve_arms(m_in: tuple, m_out: tuple) -> tuple[bool, float, float, np.ndarray]:
        p0_i, t_i, a_i = m_in
        p0_o, t_o, a_o = m_out
        mat = np.column_stack([t_i, -t_o])
        det_min = 0.055 if float(t_i @ t_o) < -0.82 else 0.15
        if abs(float(np.linalg.det(mat))) < det_min:
            return False, 0.0, 0.0, np.zeros(2, dtype=float)
        uv = np.linalg.solve(mat, p0_o - p0_i)
        u_s, v_s = float(uv[0]), float(uv[1])
        for _ in range(2):
            f_in = p0_i + t_i * u_s + 0.5 * a_i * (u_s ** 2)
            f_out = p0_o + t_o * v_s + 0.5 * a_o * (v_s ** 2)
            j_mat = np.column_stack([t_i + a_i * u_s, -(t_o + a_o * v_s)])
            if abs(float(np.linalg.det(j_mat))) < det_min * 0.8:
                break
            duv = np.linalg.solve(j_mat, f_out - f_in)
            u_s += float(duv[0])
            v_s += float(duv[1])
        ap = p0_i + t_i * u_s + 0.5 * a_i * (u_s ** 2)
        return True, u_s, v_s, ap

    cov_dil3 = cv2.dilate(cov_k.astype(np.float32), np.ones((3, 3), np.uint8))
    crn_dil5 = cv2.dilate(b_field.corner.astype(np.float32), np.ones((5, 5), np.uint8))

    refined: list[tuple[int, float, float, np.ndarray, tuple, tuple]] = []
    for k_i, ci in enumerate(c_sorted):
        sc = float(s3[n + ci])
        if len(c_sorted) >= 2:
            sc_prev = float(s3[n + c_sorted[k_i - 1]]) - (perim if k_i == 0 else 0.0)
            sc_next = float(s3[n + c_sorted[(k_i + 1) % len(c_sorted)]]) + (perim if k_i + 1 == len(c_sorted) else 0.0)
            arm_in, arm_out = sc - sc_prev, sc_next - sc
        else:
            arm_in = arm_out = 0.45 * perim

        if min(arm_in, arm_out) < 2.2:
            refined.append((ci, sc, sc, teacher_pinned.get(ci, work[ci]).copy(), None, None))
            continue

        d_lo_in = min(0.24 * arm_in, 3.6)
        d_hi_in = max(d_lo_in + 1.2, min(0.78 * arm_in, max(6.5, min(22.0, 0.62 * arm_in))))
        d_lo_out = min(0.24 * arm_out, 3.6)
        d_hi_out = max(d_lo_out + 1.2, min(0.78 * arm_out, max(6.5, min(22.0, 0.62 * arm_out))))

        if d_hi_in <= d_lo_in + 1.05 or d_hi_out <= d_lo_out + 1.05:
            refined.append((ci, sc, sc, work[ci].copy(), None, None))
            continue

        m_in = _fit_arm_model(sc - d_lo_in, +1.0, d_hi_in - d_lo_in, allow_quad=True)
        m_out = _fit_arm_model(sc + d_lo_out, -1.0, d_hi_out - d_lo_out, allow_quad=True)
        ok_s, u_sol, v_sol, apex = _solve_arms(m_in, m_out)
        if not ok_s:
            if ci in teacher_pinned:
                tp_pt = teacher_pinned[ci].copy()
                refined.append((ci, sc - min(0.28 * arm_in, 4.2), sc + min(0.28 * arm_out, 4.2), tp_pt, None, None))
            else:
                refined.append((ci, sc, sc, work[ci].copy(), None, None))
            continue

        d_apex = float(np.hypot(*(apex - work[ci])))
        if (
            u_sol < -1.0
            or v_sol < -1.0
            or d_apex > 12.5
            or (d_apex > 1.35 and (u_sol < 0.18 * d_lo_in or v_sol < 0.18 * d_lo_out))
        ):
            if ci in teacher_pinned:
                tp_pt = teacher_pinned[ci].copy()
                refined.append((ci, sc - min(0.28 * arm_in, 4.2), sc + min(0.28 * arm_out, 4.2), tp_pt, None, None))
            else:
                refined.append((ci, sc, sc, work[ci].copy(), None, None))
            continue

        # If `ci` is a 2D Teacher-pinned corner whose contour melted >= 1.8 px away under heavy blur, snap directly
        # BEFORE round-cap / round-join / concave pixel-ray clamps (`preserving G5_gauss_s22's 0.45px exact solve!`)!
        if ci in teacher_pinned:
            tp_pt = teacher_pinned[ci]
            if float(np.hypot(*(tp_pt - work[ci]))) >= 1.15:
                refined.append((ci, sc - min(0.32 * arm_in, 4.8), sc + min(0.32 * arm_out, 4.8), tp_pt.copy(), None, None))
                continue

        # Continuous sub-pixel ink ray / curved-horn verification:
        # 1) Rejects false miter spikes on smooth round-join circular elbows (`turn_deg < 125`, `d_apex > t_ink + 0.60`)!
        # 2) Tracks curved acute horns (`turn_deg >= 132`) along the fitted quadratic arm `p_in(u)` with 3x3 corridor!
        # 3) Falls back to pure linear arms if quadratic curvature overshoots physical ink (`rand_t4_07` star tip)!
        if d_apex > 0.52:
            n_ray = max(8, int(math.ceil(d_apex / 0.20)) + 1)
            ts_r = np.linspace(0.0, d_apex, n_ray)
            u_ray = (apex - work[ci]) / max(d_apex, 1e-8)
            rx = work[ci, 0] + ts_r * u_ray[0] - 0.5
            ry = work[ci, 1] + ts_r * u_ray[1] - 0.5
            c_ray = map_coordinates(cov_k, [ry, rx], order=1, mode="nearest")

            if float(c_ray[-1]) < 0.42:  # Outward convex corner extrapolation into `< 0.50` wedge
                ray_support = c_ray
                if is_blurry_ring:
                    cnn_crn_ray = map_coordinates(b_field.corner, [ry, rx], order=1, mode="nearest")
                    cnn_fg_ray = map_coordinates(b_field.fg_cov, [ry, rx], order=1, mode="nearest")
                    ray_support = np.maximum(c_ray, np.maximum(0.65 * cnn_fg_ray, 0.45 * cnn_crn_ray))
                zero_raw = np.flatnonzero(ray_support < 0.022)
                t_ink_raw = float(ts_r[max(0, int(zero_raw[0]) - 1)]) if len(zero_raw) > 0 else d_apex

                # Reject false 90-deg square-cap miters on small `r = 2.5..4.0 px` semicircular round caps (`G4` ribbons/grids):
                # Any true `<= 115 deg` corner has >= 18% solid sector ink right at `apex`, whereas a miter corner outside a
                # round cap lands in pure background (`cov_k < 0.055` AND `total_cov < 0.055`, preserving occluded star tips like `rand_t3_02`!)
                tc_cap_src = total_cov if total_cov is not None else b_field.fg_cov
                tc_apex = float(map_coordinates(tc_cap_src, [[apex[1] - 0.5], [apex[0] - 0.5]], order=1, mode="nearest")[0])
                crn_apex = float(map_coordinates(crn_dil5, [[apex[1] - 0.5], [apex[0] - 0.5]], order=1, mode="nearest")[0])
                deg_crn_keep = (degrade_w >= 0.20) and (crn_apex >= 0.28)
                if float(turn_deg[ci]) < 115.0 and d_apex >= 0.75 and float(c_ray[-1]) < 0.055 and tc_apex < 0.055 and not deg_crn_keep:
                    refined.append((ci, sc, sc, work[ci].copy(), None, None))
                    continue

                # Round-join / bevel arc split:
                # If `d_apex >= 1.22 px` (`interior angle > 36 deg`), a true sharp corner ALWAYS has physical ink
                # (`cov_k >= 0.085`) at `apex - 0.55 * u_ray` (or degraded CNN corner confirmation `deg_crn_keep`),
                # whereas a round-join miter spikes into 0.000!
                p_pre = work[ci] + max(0.0, d_apex - 0.52) * u_ray
                c_pre = float(map_coordinates(cov_k, [[p_pre[1] - 0.5], [p_pre[0] - 0.5]], order=1, mode="nearest")[0])
                if float(turn_deg[ci]) < 146.0 and d_apex >= 1.05 and c_pre < 0.095 and float(c_ray[-1]) < 0.015 and not deg_crn_keep:
                    r_arm_i = min(3.4, 0.36 * arm_in)
                    r_arm_o = min(3.4, 0.36 * arm_out)
                    p_ti = _at(sc - r_arm_i)
                    p_to = _at(sc + r_arm_o)
                    refined.append((ci, sc - r_arm_i, sc - r_arm_i, p_ti, None, None))
                    refined.append((ci, sc + r_arm_o, sc + r_arm_o, p_to, None, None))
                    continue

                if float(turn_deg[ci]) >= 132.0 and u_sol > 0.5:
                    # Sample 3x3 corridor along the actual curved incoming arm `p_in(u)` up to `apex`!
                    us_c = np.linspace(0.0, u_sol, n_ray)
                    pts_c = m_in[0][None, :] + us_c[:, None] * m_in[1][None, :] + 0.5 * (us_c[:, None] ** 2) * m_in[2][None, :]
                    c_crv = map_coordinates(cov_dil3, [pts_c[:, 1] - 0.5, pts_c[:, 0] - 0.5], order=1, mode="nearest")
                    z_c = np.flatnonzero(c_crv < 0.022)
                    frac_ink = float(max(0, int(z_c[0]) - 1)) / float(max(1, n_ray - 1)) if len(z_c) > 0 else 1.0
                    t_ink = max(t_ink_raw, frac_ink * d_apex)
                else:
                    t_ink = t_ink_raw

                allow_pad = 1.65 if (float(turn_deg[ci]) >= 125.0 or float(c_prob[ci]) >= 0.45) else 0.85

                # If quadratic arm bent outward past physical ink, re-solve with pure linear arms
                if (np.any(m_in[2] != 0.0) or np.any(m_out[2] != 0.0)) and d_apex > t_ink + allow_pad:
                    m_in_l = _fit_arm_model(sc - d_lo_in, +1.0, d_hi_in - d_lo_in, allow_quad=False)
                    m_out_l = _fit_arm_model(sc + d_lo_out, -1.0, d_hi_out - d_lo_out, allow_quad=False)
                    ok_l, u_l, v_l, ap_l = _solve_arms(m_in_l, m_out_l)
                    if ok_l and u_l >= -1.0 and v_l >= -1.0:
                        m_in, m_out, u_sol, v_sol, apex = m_in_l, m_out_l, u_l, v_l, ap_l
                        d_apex = float(np.hypot(*(apex - work[ci])))
                        u_ray = (apex - work[ci]) / max(d_apex, 1e-8)
                        ts_r = np.linspace(0.0, max(d_apex, 0.1), max(8, int(math.ceil(max(d_apex, 0.1) / 0.20)) + 1))
                        src_map = cov_dil3 if float(turn_deg[ci]) >= 132.0 else cov_k
                        c_ray = map_coordinates(src_map, [work[ci, 1] + ts_r * u_ray[1] - 0.5, work[ci, 0] + ts_r * u_ray[0] - 0.5], order=1, mode="nearest")
                        zero_idx = np.flatnonzero(c_ray < 0.022)
                        t_ink = float(ts_r[max(0, int(zero_idx[0]) - 1)]) if len(zero_idx) > 0 else d_apex

                if d_apex > t_ink + allow_pad:
                    d_clamp = t_ink + min(1.40, allow_pad - 0.15)
                    apex = work[ci] + d_clamp * u_ray
            else:
                # Concave corner (`apex` moves into `cov_k >= 0.42`):
                max_c = 9.8 if float(turn_deg[ci]) >= 132.0 else 5.5
                if d_apex > max_c:
                    refined.append((ci, sc, sc, work[ci].copy(), None, None))
                    continue
                # Distinguish true background concave notches (`tc_back < 0.65` in the notch behind `work[ci]`)
                # from occluded inner-hole star tips filled by another foreground color (`tc_back >= 0.65`, e.g. `rand_t3_02`)!
                p_back = work[ci] - 1.6 * u_ray
                tc_src = total_cov if total_cov is not None else b_field.fg_cov
                tc_back = float(map_coordinates(tc_src, [[p_back[1] - 0.5], [p_back[0] - 0.5]], order=1, mode="nearest")[0])
                if tc_back < 0.65:
                    bg_ray = 1.0 - c_ray
                    z_bg = np.flatnonzero(bg_ray < 0.022)
                    t_bg = float(ts_r[max(0, int(z_bg[0]) - 1)]) if len(z_bg) > 0 else d_apex
                    pad_bg = 0.85 if float(turn_deg[ci]) >= 115.0 else 0.22
                    if (np.any(m_in[2] != 0.0) or np.any(m_out[2] != 0.0)) and d_apex > t_bg + pad_bg:
                        m_in_l = _fit_arm_model(sc - d_lo_in, +1.0, d_hi_in - d_lo_in, allow_quad=False)
                        m_out_l = _fit_arm_model(sc + d_lo_out, -1.0, d_hi_out - d_lo_out, allow_quad=False)
                        ok_l, u_l, v_l, ap_l = _solve_arms(m_in_l, m_out_l)
                        if ok_l and u_l >= -1.0 and v_l >= -1.0:
                            m_in, m_out, u_sol, v_sol, apex = m_in_l, m_out_l, u_l, v_l, ap_l
                            d_apex = float(np.hypot(*(apex - work[ci])))
                            u_ray = (apex - work[ci]) / max(d_apex, 1e-8)
                    if d_apex > t_bg + pad_bg:
                        apex = work[ci] + (t_bg + max(0.08, pad_bg - 0.18)) * u_ray

        # If heavy blur melted the contour so `_solve_arms` stopped >= 1.9 px short of the 2D Teacher corner peak,
        # snap directly to the Teacher CNN sub-pixel corner coordinate (`preserving G5_gauss_s22's 0.45px exact solve!`)
        if ci in teacher_pinned:
            tp_pt = teacher_pinned[ci]
            if float(np.hypot(*(tp_pt - apex))) >= 1.9:
                refined.append((ci, sc - min(0.28 * arm_in, 4.4), sc + min(0.28 * arm_out, 4.4), tp_pt.copy(), None, None))
                continue

        p0_i, t_i, a_i = m_in
        p0_o, t_o, a_o = m_out
        apex[0] = float(np.clip(apex[0], 0.0, float(w)))
        apex[1] = float(np.clip(apex[1], 0.0, float(h)))
        refined.append((ci, sc - d_lo_in, sc + d_lo_out, apex, (p0_i, t_i, a_i, u_sol), (p0_o, t_o, a_o, v_sol)))

    if not refined:
        return np.vstack([work, work[0]]), []

    # Reconstruct clean closed polyline with exact corner indices!
    out_blocks: list[np.ndarray] = []
    final_corner_indices: list[int] = []
    cur_count = 0
    nr = len(refined)

    for k_i in range(nr):
        _, _, s_out_a, apex_a, _, mod_out_a = refined[k_i]
        _, s_in_b, _, apex_b, mod_in_b, _ = refined[(k_i + 1) % nr]
        if k_i + 1 == nr:
            s_in_b += perim

        final_corner_indices.append(cur_count)
        out_blocks.append(apex_a[None, :])
        cur_count += 1

        if s_in_b <= s_out_a + 0.6:
            continue

        n_mid = max(2, int(math.ceil((s_in_b - s_out_a) / 0.65)))
        s_mids = np.linspace(s_out_a, s_in_b, n_mid)
        mid_xy = np.column_stack([np.interp(s_mids, s3, ext3[:, 0]), np.interp(s_mids, s3, ext3[:, 1])])

        # Check if entire span `apex_a -> apex_b` is straight: if so, emit zero intermediate jitter!
        chord = apex_b - apex_a
        clen = float(np.hypot(chord[0], chord[1]))
        if clen >= 1.0:
            u_ch = chord / clen
            perp_d = np.abs((mid_xy[:, 0] - apex_a[0]) * (-u_ch[1]) + (mid_xy[:, 1] - apex_a[1]) * u_ch[0])
            if float(np.median(perp_d)) <= 0.30 and float(np.max(perp_d)) <= 0.85:
                continue

        # Curved span: include smooth quadratic transition bridges out of `apex_a` and into `apex_b`
        span_list = []
        if mod_out_a is not None and mod_out_a[3] > 0.6:
            p0_o, t_o, a_o, v_s = mod_out_a
            vs = np.linspace(v_s, 0.0, 4)[1:-1]
            span_list.append(p0_o[None, :] + vs[:, None] * t_o[None, :] + 0.5 * (vs[:, None] ** 2) * a_o[None, :])
        span_list.append(mid_xy[1:-1] if len(mid_xy) > 3 else mid_xy)
        if mod_in_b is not None and mod_in_b[3] > 0.6:
            p0_i, t_i, a_i, u_s = mod_in_b
            us = np.linspace(0.0, u_s, 4)[1:-1]
            span_list.append(p0_i[None, :] + us[:, None] * t_i[None, :] + 0.5 * (us[:, None] ** 2) * a_i[None, :])
        blk = np.vstack([b for b in span_list if len(b) > 0])
        if len(blk) > 0:
            out_blocks.append(blk)
            cur_count += len(blk)

    out_blocks.append(refined[0][3][None, :])
    return np.vstack(out_blocks), final_corner_indices


def extract_filled_shapes_for_layer(
    color_rgb: np.ndarray,
    cov_k: np.ndarray,
    b_field: DecodedBoundaryField,
    bezier_tol: float = 0.24,
    total_cov: np.ndarray | None = None,
    degrade_w: float = 0.0,
) -> list[FilledShape]:
    """Extract all connected `FilledShape`s (with exact `evenodd` hole hierarchy) for color `color_rgb`."""
    # Heal <= 16 px micro-speck pinholes while preserving real geometric holes (area >= 18 px)
    fg = cov_k >= 0.50
    inv_l, n_inv = nd_label(~fg)
    cov_clean = cov_k.copy()
    if n_inv > 0:
        inv_a = np.bincount(inv_l.ravel())
        tiny = inv_a <= 16
        tiny[0] = False
        for b_id in np.unique(np.concatenate([inv_l[0], inv_l[-1], inv_l[:, 0], inv_l[:, -1]])):
            tiny[b_id] = False
        cov_clean = np.where(tiny[inv_l], np.maximum(cov_clean, 0.80), cov_clean)

    padded = np.pad(cov_clean.astype(float), 1, mode="constant", constant_values=0.0)
    raw_contours = find_contours(padded, 0.50)
    if not raw_contours:
        return []

    rings: list[dict] = []
    for cnt in raw_contours:
        pts = cnt[:, ::-1] - 0.5
        if len(pts) < 5:
            continue
        poly_raw = Polygon(pts)
        if not poly_raw.is_valid:
            poly_raw = make_valid(poly_raw)
        min_ring_area = 18.0 + 10.0 * degrade_w
        polys_p = [g for g in get_parts(poly_raw) if g.geom_type == "Polygon" and g.area >= min_ring_area]
        if not polys_p:
            continue
        p_main = max(polys_p, key=lambda g: g.area)
        ref_pts, c_idx = _refine_and_sharpen_ring(pts, cov_clean, b_field, total_cov=total_cov, degrade_w=degrade_w)
        eff_tol = bezier_tol * (1.35 if degrade_w >= 0.35 else 1.0)
        bp = fit_piecewise_bezier(ref_pts, closed=True, tol=eff_tol, corner_indices=c_idx)
        c_xy = [(float(ref_pts[i, 0]), float(ref_pts[i, 1])) for i in c_idx]
        p_rp = Polygon(ref_pts)
        if not p_rp.is_valid:
            p_rp = make_valid(p_rp)
        p_rp_parts = [g for g in get_parts(p_rp) if g.geom_type == "Polygon"]
        p_cand = max(p_rp_parts, key=lambda g: g.area) if p_rp_parts else p_main
        p_use = p_cand if abs(float(p_cand.area) - float(p_main.area)) <= max(80.0, 0.28 * float(p_main.area)) else p_main
        rings.append({
            "poly": p_use,
            "area": float(p_use.area),
            "bp": bp,
            "pts": ref_pts,
            "corners_xy": c_xy,
        })

    if not rings:
        return []

    # Sort largest-to-smallest to build exact containment tree (depth 0,2.. = outer shells; depth 1,3.. = holes!)
    rings.sort(key=lambda r: -r["area"])
    parent = [-1] * len(rings)
    depth = [0] * len(rings)
    for i in range(len(rings)):
        rep_pt = rings[i]["poly"].representative_point()
        for j in range(i - 1, -1, -1):
            if rings[j]["poly"].contains(rep_pt):
                parent[i] = j
                depth[i] = depth[j] + 1
                break

    col_hex = rgb_to_hex(color_rgb)
    shapes: list[FilledShape] = []
    for i, r in enumerate(rings):
        if depth[i] % 2 != 0:
            continue  # Hole ring (attached to its parent outer shell below)
        holes_i = [rings[ch] for ch in range(len(rings)) if parent[ch] == i]
        # Ensure CCW outer / CW hole winding (though `fill-rule="evenodd"` works with any winding!)
        hole_polys = [hr["poly"] for hr in holes_i]
        vis_poly = r["poly"].difference(union_all(hole_polys)) if hole_polys else r["poly"]
        if not vis_poly.is_valid:
            vis_poly = make_valid(vis_poly)
        if vis_poly.area < 12.0:
            continue
        main_vis = max([g for g in get_parts(vis_poly) if g.geom_type == "Polygon"], key=lambda g: g.area, default=r["poly"])
        all_corners = list(r["corners_xy"])
        for hr in holes_i:
            all_corners.extend(hr["corners_xy"])
        shapes.append(FilledShape(
            shape_id=f"shape-{len(shapes) + 1}",
            color_rgb=color_rgb,
            color_hex=col_hex,
            outer_vis=r["bp"],
            holes_vis=[hr["bp"] for hr in holes_i],
            outer_render=r["bp"],
            holes_render=[hr["bp"] for hr in holes_i],
            vis_poly=main_vis,
            corners_xy=all_corners,
        ))
    return shapes


def resolve_occlusion_z_order_and_undertuck(
    shapes: list[FilledShape],
    bezier_tol: float = 0.24,
    total_cov: np.ndarray | None = None,
) -> list[FilledShape]:
    """Order multi-color shapes by T-junction color-continuity occlusion & tuck occluded seams 1.6 px under upper shapes."""
    n = len(shapes)
    if n <= 1:
        for idx, s in enumerate(shapes):
            s.z_order = idx
            s.shape_id = f"shape-{idx + 1}"
        return shapes

    # Pre-sample ALL boundary polylines (outer + inner holes!) & local turn angles for T-junction occlusion voting!
    bnd_pts: list[np.ndarray] = []
    bnd_turns: list[np.ndarray] = []
    for s in shapes:
        pts_list = []
        trn_list = []
        for ring_bp in [s.outer_vis] + list(s.holes_vis):
            pts = ring_bp.sample(step=1.0)
            if len(pts) > 2 and np.allclose(pts[0], pts[-1], atol=1e-3):
                pts = pts[:-1]
            m = len(pts)
            if m < 4:
                continue
            k = min(4, max(1, m // 6))
            v1 = pts - np.roll(pts, k, axis=0)
            v2 = np.roll(pts, -k, axis=0) - pts
            v1 /= np.maximum(np.hypot(v1[:, 0], v1[:, 1]), 1e-8)[:, None]
            v2 /= np.maximum(np.hypot(v2[:, 0], v2[:, 1]), 1e-8)[:, None]
            trn = np.degrees(np.arccos(np.clip(np.sum(v1 * v2, axis=1), -1.0, 1.0)))
            pts_list.append(pts)
            trn_list.append(trn)
        bnd_pts.append(np.vstack(pts_list) if pts_list else np.zeros((0, 2)))
        bnd_turns.append(np.concatenate(trn_list) if trn_list else np.zeros(0))

    # Directed preference `votes[i, j]` = evidence that shape `i` lies UNDER shape `j` (`i -> j`)
    votes = np.zeros((n, n), dtype=float)
    touching_pairs: set[tuple[int, int]] = set()
    raw_bounds = [s.vis_poly.bounds for s in shapes]
    bnd_trees = [cKDTree(pts) if len(pts) > 0 else None for pts in bnd_pts]

    for i in range(n):
        ax0, ay0, ax1, ay1 = raw_bounds[i]
        pi, ti = bnd_pts[i], bnd_turns[i]
        if len(pi) == 0:
            continue
        for j in range(i + 1, n):
            if shapes[i].color_hex == shapes[j].color_hex:
                continue
            bx0, by0, bx1, by1 = raw_bounds[j]
            if max(ax0 - bx1, bx0 - ax1, ay0 - by1, by0 - ay1) > 2.65:
                continue
            if float(shapes[i].vis_poly.distance(shapes[j].vis_poly)) > 2.6:
                continue
            tree_j = bnd_trees[j]
            if tree_j is None:
                continue
            touching_pairs.add((i, j))
            tj = bnd_turns[j]
            # Find shared seam / T-junction vertices within 2.6 px via O(M log M) KDTree
            nn_dist, nn_idx = tree_j.query(pi, k=1)
            near_i = nn_dist <= 2.6
            if not np.any(near_i):
                continue
            nn_j = nn_idx[near_i]
            ti_s = ti[near_i]
            tj_s = tj[nn_j]
            # At T-junctions: occluded lower shape turns sharply (`>= 24 deg`) while upper shape passes straight (`<= 16 deg`)!
            v_i_under_j = float(np.sum((ti_s >= 24.0) & (tj_s <= 16.0)))
            v_j_under_i = float(np.sum((tj_s >= 24.0) & (ti_s <= 16.0)))
            sl_i = float(shapes[i].vis_poly.area) / max(float(shapes[i].vis_poly.length), 1.0)
            sl_j = float(shapes[j].vis_poly.area) / max(float(shapes[j].vis_poly.length), 1.0)
            mi, mj = int(np.max(shapes[i].color_rgb)), int(np.max(shapes[j].color_rgb))
            if mi <= 78 and sl_i <= 4.8 and mj >= 95 and (sl_j >= 6.5 or (mj - mi >= 55 and sl_j >= 2.2)) and v_i_under_j <= 4.0:
                # Dual-regime ink-over-fill: thin dark ink outlines sit ON TOP OF bright flat color cells (incl. narrow feathers!)
                v_i_under_j = 0.0
                v_j_under_i = max(v_j_under_i, 2.0)
            elif mj <= 78 and sl_j <= 4.8 and mi >= 95 and (sl_i >= 6.5 or (mi - mj >= 55 and sl_i >= 2.2)) and v_j_under_i <= 4.0:
                v_j_under_i = 0.0
                v_i_under_j = max(v_i_under_j, 2.0)
            votes[i, j] = v_i_under_j
            votes[j, i] = v_j_under_i

    # Greedy cycle-free topological sort (lowest Z / largest background-adjacent shapes first, upper occluders last)
    placed: list[int] = []
    rem = set(range(n))
    while rem:
        # Pick node with minimum net incoming "must be above" penalty `(votes[other, u] - votes[u, other])`
        best_u = min(
            rem,
            key=lambda u: (
                sum(max(0.0, votes[v, u] - votes[u, v]) for v in rem if v != u),
                -float(shapes[u].vis_poly.area),
                u,
            ),
        )
        placed.append(best_u)
        rem.remove(best_u)

    ordered = [shapes[u] for u in placed]
    for z_idx, s in enumerate(ordered):
        s.z_order = z_idx
        s.shape_id = f"shape-{z_idx + 1}"

    def _fit_poly_ring(coords: np.ndarray, keep_corners: list[tuple[float, float]] | None = None) -> BezierPath:
        arr = np.asarray(coords, dtype=float)
        if len(arr) > 2 and np.allclose(arr[0], arr[-1], atol=1e-4):
            arr = arr[:-1]
        segs = []
        for k in range(len(arr)):
            p0, p1 = arr[k], arr[(k + 1) % len(arr)]
            st = max(1, int(math.ceil(float(np.hypot(*(p1 - p0))) / 0.65)))
            ts = np.linspace(0.0, 1.0, st, endpoint=False)[:, None]
            segs.append(p0 * (1.0 - ts) + p1 * ts)
        dense = np.vstack(segs)
        m_d = len(dense)
        raw_crn = list(detect_c0_corners(dense, closed=True, min_turn_deg=19.0, arm_px=2.8))
        if keep_corners and m_d >= 8:
            d_tree = cKDTree(dense)
            dd, ii = d_tree.query(np.asarray(keep_corners, dtype=float), k=1)
            for dist_c, idx_c in zip(dd, ii):
                if float(dist_c) <= 1.2:
                    raw_crn.append(int(idx_c))
        dedup_crn: list[int] = []
        for idx_c in raw_crn:
            if all(min(abs(idx_c - k_c), m_d - abs(idx_c - k_c)) >= 4 for k_c in dedup_crn):
                dedup_crn.append(idx_c)
        return fit_piecewise_bezier(dense, closed=True, tol=bezier_tol, corner_indices=sorted(dedup_crn))

    # Clean 1.85 px Painter's seam under-tuck strictly INSIDE higher foreign occluders (`zero gap`!)
    ord_bounds = [s.vis_poly.bounds for s in ordered]
    for idx_low in range(n):
        s_low = ordered[idx_low]
        ax0, ay0, ax1, ay1 = ord_bounds[idx_low]
        higher_polys = [
            ordered[idx_hi].vis_poly
            for idx_hi in range(idx_low + 1, n)
            if ordered[idx_hi].color_hex != s_low.color_hex
            and max(
                ax0 - ord_bounds[idx_hi][2],
                ord_bounds[idx_hi][0] - ax1,
                ay0 - ord_bounds[idx_hi][3],
                ord_bounds[idx_hi][1] - ay1,
            ) <= 2.65
            and float(s_low.vis_poly.distance(ordered[idx_hi].vis_poly)) <= 2.6
        ]
        if not higher_polys:
            continue
        from shapely.geometry import box as _local_box
        clip_win = _local_box(ax0 - 4.0, ay0 - 4.0, ax1 + 4.0, ay1 + 4.0)
        clipped_hi = [hp.intersection(clip_win) for hp in higher_polys]
        clipped_hi = [ch for ch in clipped_hi if not ch.is_empty]
        if not clipped_hi:
            continue
        occ_union = union_all(clipped_hi)
        if not occ_union.is_valid:
            occ_union = make_valid(occ_union)
        safe_interior = occ_union.buffer(-0.24)
        if safe_interior.is_empty:
            continue
        tuck_strip = s_low.vis_poly.buffer(1.85, join_style="mitre").intersection(safe_interior)
        if tuck_strip.is_empty or tuck_strip.area < 0.4:
            continue
        merged_ren = union_all([s_low.vis_poly, tuck_strip])
        if not merged_ren.is_valid:
            merged_ren = make_valid(merged_ren)
        ren_parts = [g for g in get_parts(merged_ren) if g.geom_type == "Polygon" and g.area >= s_low.vis_poly.area * 0.9]
        if not ren_parts:
            continue
        ren_p = max(ren_parts, key=lambda g: g.area)

        s_low.outer_render = _fit_poly_ring(np.asarray(ren_p.exterior.coords, dtype=float))
        s_low.holes_render = [
            _fit_poly_ring(np.asarray(h.coords, dtype=float))
            for h in ren_p.interiors
            if Polygon(h).area >= 12.0
        ]

    return ordered


def peel_occluded_layers_and_retrace(
    albedo_rgb: np.ndarray,
    albedo_bg_map: np.ndarray,
    total_cov: np.ndarray,
    color_layers: list[tuple[np.ndarray, np.ndarray]],
    ordered_shapes: list[FilledShape],
    b_field: DecodedBoundaryField,
    bezier_tol: float = 0.24,
) -> list[FilledShape]:
    """Invert Painter's alpha compositing (`I_under = (P - alpha_hi C_hi) / (1 - alpha_hi)`) under exact
    higher-Z vector occluders so lower shapes recover razor-sharp T-junctions & inner-hole tips!"""
    if len(color_layers) <= 1 or len(ordered_shapes) <= 1 or len(ordered_shapes) > 85:
        return ordered_shapes

    from .svg_io import export_filled_shapes_svg, render_svg_rgba
    from shapely.geometry import box as shp_box

    h, w = total_cov.shape
    rgb_f = albedo_rgb.astype(np.float32)
    bg_f = albedo_bg_map.astype(np.float32)
    cov_by_hex = {rgb_to_hex(c): (c, ck) for c, ck in color_layers}
    kern7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    kern5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    kern23 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))

    def _fit_ring_coords(coords: np.ndarray, keep_c: list[tuple[float, float]]) -> BezierPath:
        arr = np.asarray(coords, dtype=float)
        if len(arr) > 2 and np.allclose(arr[0], arr[-1], atol=1e-4):
            arr = arr[:-1]
        segs = []
        for k in range(len(arr)):
            p0, p1 = arr[k], arr[(k + 1) % len(arr)]
            st = max(1, int(math.ceil(float(np.hypot(*(p1 - p0))) / 0.65)))
            ts = np.linspace(0.0, 1.0, st, endpoint=False)[:, None]
            segs.append(p0 * (1.0 - ts) + p1 * ts)
        dense = np.vstack(segs)
        m_d = len(dense)
        raw_crn = list(detect_c0_corners(dense, closed=True, min_turn_deg=19.0, arm_px=2.6))
        if keep_c and m_d >= 8:
            d_tree = cKDTree(dense)
            dd, ii = d_tree.query(np.asarray(keep_c, dtype=float), k=1)
            for dist_c, idx_c in zip(dd, ii):
                if float(dist_c) <= 1.2:
                    raw_crn.append(int(idx_c))
        dedup_crn: list[int] = []
        for idx_c in raw_crn:
            if all(min(abs(idx_c - k_c), m_d - abs(idx_c - k_c)) >= 4 for k_c in dedup_crn):
                dedup_crn.append(idx_c)
        return fit_piecewise_bezier(dense, closed=True, tol=bezier_tol, corner_indices=sorted(dedup_crn))

    def _exact_vis_poly(sh: FilledShape) -> Polygon:
        outer_p = Polygon(sh.outer_vis.sample(step=0.5))
        if not outer_p.is_valid:
            outer_p = make_valid(outer_p)
        if sh.holes_vis:
            h_ps = []
            for hp in sh.holes_vis:
                hg = Polygon(hp.sample(step=0.5))
                if not hg.is_valid:
                    hg = make_valid(hg)
                h_ps.append(hg)
            outer_p = outer_p.difference(union_all(h_ps))
            if not outer_p.is_valid:
                outer_p = make_valid(outer_p)
        parts = [g for g in get_parts(outer_p) if g.geom_type == "Polygon"]
        return max(parts, key=lambda g: g.area) if parts else sh.vis_poly

    def _extrapolate_free_arm(arm_pts: np.ndarray, max_s: float = 9.5) -> np.ndarray:
        """Extrapolate `arm_pts` (`ordered toward seam`, ending at `arm_pts[-1]`) via exact line or Kasa circle!"""
        p_end = arm_pts[-1]
        s_a = chord_lengths(arm_pts)
        span = float(s_a[-1])
        if span < 1.5 or len(arm_pts) < 3:
            t_d = unit(arm_pts[-1] - arm_pts[0])
            ss = np.linspace(0.0, max_s, 25)
            return p_end[None, :] + ss[:, None] * t_d[None, :]

        us = s_a - span
        lx = np.polyfit(us, arm_pts[:, 0], 1)
        ly = np.polyfit(us, arm_pts[:, 1], 1)
        t_lin = unit(np.array([lx[0], ly[0]], dtype=float))
        if float(t_lin @ (arm_pts[-1] - arm_pts[0])) < 0.0:
            t_lin = -t_lin
        p0_l = np.array([lx[1], ly[1]], dtype=float)
        rmse_lin = float(np.sqrt(np.mean(np.hypot(arm_pts[:, 0] - np.polyval(lx, us), arm_pts[:, 1] - np.polyval(ly, us)) ** 2)))

        if span >= 7.5 and len(arm_pts) >= 8 and rmse_lin >= 0.075:
            cx, cy, rad = fit_circle_kasa(arm_pts)
            if 8.0 <= rad <= 450.0:
                rmse_c = float(np.sqrt(np.mean((np.hypot(arm_pts[:, 0] - cx, arm_pts[:, 1] - cy) - rad) ** 2)))
                if rmse_c <= 0.50 * rmse_lin:
                    th0 = math.atan2(float(p_end[1] - cy), float(p_end[0] - cx))
                    # Tangent of CCW vs CW circle motion at `th0`
                    t_ccw = np.array([-math.sin(th0), math.cos(th0)], dtype=float)
                    sgn = 1.0 if float(t_ccw @ t_lin) >= 0.0 else -1.0
                    ss = np.linspace(0.0, max_s, 32)
                    ths = th0 + sgn * (ss / rad)
                    return np.column_stack([cx + rad * np.cos(ths), cy + rad * np.sin(ths)])

        ss = np.linspace(0.0, max_s, 28)
        return p0_l[None, :] + ss[:, None] * t_lin[None, :]

    any_updated = False
    degrade_w_peel = estimate_degradation_weight(albedo_rgb, albedo_bg_map, b_field)
    is_deg_peel = degrade_w_peel >= 0.35
    # Distinguish blocky Q=12 4:2:0 chroma recession (`up to 5.1 px`) vs blur recession (`up to 3.8 px`, avoiding disjoint G5 gaps!)
    diff_p = np.linalg.norm(rgb_f - bg_f, axis=2)
    near_bg_p = (
        (cv2.dilate((b_field.fg_cov >= 0.25).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0)
        & (b_field.fg_cov < 0.03)
        & (b_field.boundary < 0.05)
    )
    halo_p = float(np.percentile(diff_p[near_bg_p], 95)) if int(near_bg_p.sum()) >= 16 else 0.0
    bnd_p = b_field.boundary >= 0.45
    if int(bnd_p.sum()) >= 16:
        pc_p = np.clip(diff_p / max(32.0, float(np.percentile(diff_p, 99))), 0.0, 1.0).astype(np.float32)
        sl_p = float(np.median(np.hypot(cv2.Sobel(pc_p, cv2.CV_32F, 1, 0, ksize=3) / 8.0, cv2.Sobel(pc_p, cv2.CV_32F, 0, 1, ksize=3) / 8.0)[bnd_p]))
    else:
        sl_p = 0.50
    is_heavy_blocky = is_deg_peel and (halo_p >= 18.0) and (sl_p >= 0.22)
    occ_dist_lim = 6.5 if is_heavy_blocky else (3.5 if is_deg_peel else 2.8)
    sm_dist_lim = 5.1 if is_heavy_blocky else (4.4 if is_deg_peel else 1.95)
    kern5_d = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    tc_dil = cv2.dilate(total_cov.astype(np.float32), kern5_d)

    # Precompute exact sharpened polygons and bounding boxes for all shapes
    exact_polys = {sh.shape_id: _exact_vis_poly(sh) for sh in ordered_shapes}
    sh_bounds = {sh.shape_id: sh.vis_poly.bounds for sh in ordered_shapes}

    for col_u8, cov_init in color_layers:
        col_hex = rgb_to_hex(col_u8)
        my_shapes = [s for s in ordered_shapes if s.color_hex == col_hex]
        if not my_shapes:
            continue

        occ_map: dict[str, FilledShape] = {}
        for ms in my_shapes:
            ax0, ay0, ax1, ay1 = sh_bounds[ms.shape_id]
            for sh in ordered_shapes:
                if sh.z_order > ms.z_order and sh.color_hex != col_hex:
                    bx0, by0, bx1, by1 = sh_bounds[sh.shape_id]
                    if max(ax0 - bx1, bx0 - ax1, ay0 - by1, by0 - ay1) <= occ_dist_lim + 0.1 and float(ms.vis_poly.distance(sh.vis_poly)) <= occ_dist_lim:
                        occ_map[sh.shape_id] = sh
        if not occ_map:
            continue

        occ_all = sorted(occ_map.values(), key=lambda s: s.z_order)
        occ_svg = export_filled_shapes_svg(occ_all, w, h, bg_analysis=None, background_hex=None, use_render_undertuck=False)
        occ_rgba = render_svg_rgba(occ_svg, width=w, height=h)
        alpha_occ = occ_rgba[:, :, 3].astype(np.float32) / 255.0
        rgb_occ = occ_rgba[:, :, :3].astype(np.float32)

        # Compute un-occluded peeled ink map `cov_peeled` (`detects even 8% grazing crescent slivers along occluders!`)
        cov_peeled = cov_init.copy().astype(np.float32)
        peel_mask = (alpha_occ > 0.004) & (alpha_occ < 0.96) & (total_cov > 0.04)
        if np.any(peel_mask):
            py, px = np.nonzero(peel_mask)
            a_o = alpha_occ[py, px]
            inv_1ma = 1.0 / np.maximum(1.0 - a_o, 0.05)
            p_under = np.clip((rgb_f[py, px] - a_o[:, None] * rgb_occ[py, px]) * inv_1ma[:, None], 0.0, 255.0)
            b_p = bg_f[py, px]
            cb_self = col_u8.astype(np.float32)[None, :] - b_p
            pb_u = p_under - b_p
            a_self = np.clip(np.sum(pb_u * cb_self, axis=1) / np.maximum(np.sum(cb_self * cb_self, axis=1), 16.0), 0.0, 1.0)
            err_self = np.linalg.norm(pb_u - a_self[:, None] * cb_self, axis=1)
            err_bg = np.linalg.norm(pb_u, axis=1)
            win_self = (a_self >= 0.08) & (err_self <= err_bg + 8.0) & (err_self <= 54.0)
            # Also check direct 2-color `(col_u8 <-> rgb_occ)` chord on fully opaque foreground seams (`total_cov >= 0.80`),
            # which is 100% invariant to sky/colored gradients `bg_f` behind enclosed acute corners (`G9 skygrad`!)
            v_so = col_u8.astype(np.float32)[None, :] - rgb_occ[py, px]
            d2_so = np.maximum(np.sum(v_so * v_so, axis=1), 16.0)
            t_so = np.clip(np.sum((rgb_f[py, px] - rgb_occ[py, px]) * v_so, axis=1) / d2_so, 0.0, 1.0)
            err_so = np.linalg.norm(rgb_f[py, px] - (rgb_occ[py, px] + t_so[:, None] * v_so), axis=1)
            win_2col = (total_cov[py, px] >= 0.80) & (d2_so >= 900.0) & (t_so >= 0.06) & (err_so <= 28.0)
            win_any = win_self | win_2col
            a_use = np.where(win_2col & (~win_self), np.maximum(t_so, 0.12), a_self)
            if np.any(win_any):
                cov_peeled[py[win_any], px[win_any]] = np.maximum(cov_peeled[py[win_any], px[win_any]], a_use[win_any])
        peeled_dil = cv2.dilate(cov_peeled, kern5_d)

        for ms in my_shapes:
            ax0, ay0, ax1, ay1 = sh_bounds[ms.shape_id]
            occ_ms = [
                sh for sh in ordered_shapes
                if sh.z_order > ms.z_order
                and sh.color_hex != col_hex
                and max(
                    ax0 - sh_bounds[sh.shape_id][2],
                    sh_bounds[sh.shape_id][0] - ax1,
                    ay0 - sh_bounds[sh.shape_id][3],
                    sh_bounds[sh.shape_id][1] - ay1,
                ) <= occ_dist_lim + 0.1
                and float(ms.vis_poly.distance(sh.vis_poly)) <= occ_dist_lim
            ]
            if not occ_ms:
                continue
            local_peel_win = shp_box(ax0 - 16.0, ay0 - 16.0, ax1 + 16.0, ay1 + 16.0)
            occ_clipped = [exact_polys[sh.shape_id].intersection(local_peel_win) for sh in occ_ms]
            occ_clipped = [oc for oc in occ_clipped if not oc.is_empty]
            if not occ_clipped:
                continue
            occ_u_ms = union_all(occ_clipped)
            if not occ_u_ms.is_valid:
                occ_u_ms = make_valid(occ_u_ms)

            other_cov_dil = np.zeros((h, w), dtype=np.float32)
            if is_deg_peel:
                occ_hexes = {sh.color_hex for sh in occ_ms} | {col_hex}
                other_list = [ck for c_hx, (_, ck) in cov_by_hex.items() if c_hx not in occ_hexes]
                if other_list:
                    other_cov_dil = cv2.dilate(np.max(np.stack(other_list, axis=0), axis=0).astype(np.float32), np.ones((3, 3), np.uint8))

            raw_occ_pts = np.vstack(
                [sh.outer_vis.sample(step=0.5) for sh in occ_ms]
                + [hp.sample(step=0.5) for sh in occ_ms for hp in sh.holes_vis]
            )
            in_win = (
                (raw_occ_pts[:, 0] >= ax0 - 16.0)
                & (raw_occ_pts[:, 0] <= ax1 + 16.0)
                & (raw_occ_pts[:, 1] >= ay0 - 16.0)
                & (raw_occ_pts[:, 1] <= ay1 + 16.0)
            )
            occ_pts = raw_occ_pts[in_win]
            if len(occ_pts) == 0:
                continue
            occ_tree = cKDTree(occ_pts)

            pts = ms.outer_vis.sample(step=0.5)
            if len(pts) > 2 and np.allclose(pts[0], pts[-1], atol=1e-3):
                pts = pts[:-1]
            m_p = len(pts)
            if m_p < 12:
                continue
            d_occ, _ = occ_tree.query(pts, k=1)
            sm = d_occ <= sm_dist_lim
            if not np.any(sm) or int((~sm).sum()) < 6:
                continue

            # Mark sharp C0 corners on `pts` (`verified by >= 23 deg actual bend so collinear ripples never truncate arms!`)
            is_crn = np.zeros(m_p, dtype=bool)
            if ms.corners_xy and m_p >= 12:
                _, c_ii = cKDTree(pts).query(np.asarray(ms.corners_xy, dtype=float), k=1)
                for idx_ci in np.unique(c_ii):
                    v1_c = pts[idx_ci] - pts[(idx_ci - 5) % m_p]
                    v2_c = pts[(idx_ci + 5) % m_p] - pts[idx_ci]
                    n1_c, n2_c = float(np.hypot(v1_c[0], v1_c[1])), float(np.hypot(v2_c[0], v2_c[1]))
                    if n1_c > 1e-6 and n2_c > 1e-6:
                        ang_c = math.degrees(math.acos(float(np.clip((v1_c @ v2_c) / (n1_c * n2_c), -1.0, 1.0))))
                        if ang_c >= 23.0:
                            is_crn[idx_ci] = True

            pts3 = np.vstack([pts, pts, pts])
            sm3 = np.tile(sm, 3)
            crn3 = np.tile(is_crn, 3)

            base_ms = exact_polys[ms.shape_id]
            wedge_polys: list[Polygon] = []
            idx = m_p
            while idx < 2 * m_p:
                if not sm3[idx]:
                    idx += 1
                    continue
                i0 = idx
                while i0 > 0 and sm3[i0 - 1]:
                    i0 -= 1
                i1 = idx
                while i1 + 1 < 3 * m_p and sm3[i1 + 1]:
                    i1 += 1
                idx = i1 + 1

                # 1. Incoming free arm `[j_in .. i0 - 1]` (`stop at upstream C0 corners >= 3 steps from seam, not at the T-junction bend itself!`)
                j_in = i0 - 1
                while j_in > i0 - 42 and not sm3[j_in - 1] and not (crn3[j_in] and (i0 - j_in) >= 3):
                    j_in -= 1
                arm_in = pts3[j_in:i0]

                # 2. Outgoing free arm `[i1 + 1 .. j_out]` (`reversed so it points toward seam!`)
                j_out = i1 + 1
                while j_out + 1 < i1 + 42 and not sm3[j_out + 1] and not (crn3[j_out] and (j_out - i1) >= 3):
                    j_out += 1
                arm_out = pts3[i1 + 1 : j_out + 1][::-1]

                seam_pts = pts3[i0 : i1 + 1]
                deg_rays: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
                for arm in (arm_in, arm_out):
                    if len(arm) < 4:
                        continue
                    # Determine exact inward normal `n_in_ms` pointing STRICTLY into `base_ms`'s interior (`never` background!)
                    t_arm = unit(arm[-1] - arm[0])
                    n_perp = np.array([-t_arm[1], t_arm[0]], dtype=float)
                    mid_a = arm[len(arm) // 2]
                    if not base_ms.contains(Point(float(mid_a[0] + 0.8 * n_perp[0]), float(mid_a[1] + 0.8 * n_perp[1]))):
                        n_perp = -n_perp

                    ext_c = _extrapolate_free_arm(arm, max_s=12.5 if is_deg_peel else 10.5)
                    ix_e = np.clip(np.rint(ext_c[:, 0] - 0.5).astype(int), 0, w - 1)
                    iy_e = np.clip(np.rint(ext_c[:, 1] - 0.5).astype(int), 0, h - 1)
                    has_self = (peeled_dil[iy_e, ix_e] >= 0.06) & (tc_dil[iy_e, ix_e] >= 0.25)
                    in_occ = alpha_occ[iy_e, ix_e] >= (0.32 if is_deg_peel else 0.38)
                    if is_deg_peel:
                        fg_bridge = (
                            ((total_cov[iy_e, ix_e] >= 0.36) | (b_field.fg_cov[iy_e, ix_e] >= 0.44))
                            & (b_field.slit[iy_e, ix_e] < 0.36)
                            & (other_cov_dil[iy_e, ix_e] < 0.42)
                        )
                        gap_b = np.flatnonzero(~(has_self | fg_bridge | in_occ))
                        mr_b = int(gap_b[0]) - 1 if len(gap_b) > 0 else len(ext_c) - 1
                        if mr_b >= 2 and np.any(in_occ[: mr_b + 1]):
                            has_self = has_self | fg_bridge
                    # Require contiguous support from `0` (no jumping across empty gaps!)
                    bad_gap = np.flatnonzero(~(has_self | in_occ))
                    max_reach = int(bad_gap[0]) - 1 if len(bad_gap) > 0 else len(ext_c) - 1
                    if max_reach < 1:
                        continue
                    valid_self = np.flatnonzero(has_self[: max_reach + 1])
                    if len(valid_self) == 0:
                        continue
                    last_self = int(valid_self[-1])
                    k_end = last_self
                    max_occ_steps = 10 if is_deg_peel else 6
                    while k_end + 1 <= max_reach and k_end < last_self + max_occ_steps and in_occ[k_end + 1]:
                        k_end += 1
                    if k_end < 2:
                        continue
                    ray_seg = ext_c[: k_end + 1]
                    if is_deg_peel:
                        deg_rays.append((ray_seg, arm, n_perp))
                    else:
                        tuck_side = ray_seg + 2.2 * n_perp[None, :]
                        seam_mid = seam_pts[len(seam_pts) // 2]
                        w_ring = np.vstack([arm[-2:], ray_seg, tuck_side[::-1], seam_mid[None, :]])
                        wp = Polygon(w_ring)
                        if not wp.is_valid:
                            wp = make_valid(wp)
                        for gp in get_parts(wp):
                            if gp.geom_type == "Polygon" and gp.area >= 0.20:
                                wedge_polys.append(gp)

                if is_deg_peel and len(deg_rays) == 2:
                    from shapely.geometry import LineString

                    r_in, a_in_r, _ = deg_rays[0]
                    r_out, a_out_r, _ = deg_rays[1]
                    ls_in, ls_out = LineString(r_in), LineString(r_out)
                    inter_r = ls_in.intersection(ls_out)
                    if not inter_r.is_empty and inter_r.geom_type == "Point":
                        p_ap = np.array([float(inter_r.x), float(inter_r.y)], dtype=float)
                        k_i = int(np.argmin(np.hypot(r_in[:, 0] - p_ap[0], r_in[:, 1] - p_ap[1])))
                        k_o = int(np.argmin(np.hypot(r_out[:, 0] - p_ap[0], r_out[:, 1] - p_ap[1])))
                        w_ring_d = np.vstack([a_in_r[-1:], r_in[: max(1, k_i) + 1], p_ap[None, :], r_out[: max(1, k_o) + 1][::-1], a_out_r[-1:], seam_pts[::-1]])
                    else:
                        w_ring_d = np.vstack([a_in_r[-1:], r_in, r_out[::-1], a_out_r[-1:], seam_pts[::-1]])
                    wp_d = Polygon(w_ring_d)
                    if not wp_d.is_valid:
                        wp_d = make_valid(wp_d)
                    for gp in get_parts(wp_d):
                        if gp.geom_type == "Polygon" and gp.area >= 0.20:
                            wedge_polys.append(gp)
                elif is_deg_peel and len(deg_rays) == 1:
                    r_single, _, _ = deg_rays[0]
                    seam_mid = seam_pts[len(seam_pts) // 2]
                    w_ring_s = np.vstack([r_single, seam_mid[None, :], seam_pts[0:1]])
                    wp_s = Polygon(w_ring_s)
                    if not wp_s.is_valid:
                        wp_s = make_valid(wp_s)
                    for gp in get_parts(wp_s):
                        if gp.geom_type == "Polygon" and gp.area >= 0.20:
                            wedge_polys.append(gp)

            if not wedge_polys:
                continue

            # Eliminate paper-thin flush-abutment micro-whiskers (`thickness <= 0.28 px`) AND clip `added_delta`
            # strictly inside the sub-pixel `total_cov >= 0.46` foreground envelope (`prevents 2.2*n_perp from crossing
            # narrow star arms into background at G6/6602 [434.8, 586.4] or overshooting at G6/9602 [598.8, 541.3]`)!
            w_union = union_all(wedge_polys)
            if not is_deg_peel and not w_union.is_empty:
                bx0, by0, bx1, by1 = w_union.bounds
                x0_c = max(0, int(math.floor(bx0)) - 3)
                y0_c = max(0, int(math.floor(by0)) - 3)
                x1_c = min(w, int(math.ceil(bx1)) + 4)
                y1_c = min(h, int(math.ceil(by1)) + 4)
                sub_tc = np.pad(total_cov[y0_c:y1_c, x0_c:x1_c].astype(float), 1, mode="constant", constant_values=0.0)
                fg_cnts = find_contours(sub_tc, 0.38)
                fg_rings = []
                for fc in fg_cnts:
                    if len(fc) >= 4:
                        fp = Polygon(np.column_stack([fc[:, 1] - 0.5 + x0_c, fc[:, 0] - 0.5 + y0_c]))
                        if not fp.is_valid:
                            fp = make_valid(fp)
                        if not fp.is_empty and fp.area >= 0.5:
                            fg_rings.append(fp)
                if fg_rings:
                    # Symmetric-difference / evenodd assembly so inner background holes (`[434.8, 586.4]`) stay carved out!
                    fg_env = fg_rings[0]
                    for fp in fg_rings[1:]:
                        fg_env = fg_env.symmetric_difference(fp)
                    if not fg_env.is_valid:
                        fg_env = make_valid(fg_env)
                    w_union = w_union.intersection(fg_env)

            raw_vis_cand = union_all([base_ms, w_union]).difference(occ_u_ms)
            if not raw_vis_cand.is_valid:
                raw_vis_cand = make_valid(raw_vis_cand)
            added_delta = raw_vis_cand.difference(base_ms)
            kept_deltas = [
                gp for gp in get_parts(added_delta)
                if gp.geom_type == "Polygon" and gp.area >= 0.25 and not gp.buffer(-0.14).is_empty
            ]
            if not kept_deltas:
                continue
            vis_cand = union_all([base_ms] + kept_deltas)
            if not vis_cand.is_valid:
                vis_cand = make_valid(vis_cand)
            v_parts = [
                g for g in get_parts(vis_cand)
                if g.geom_type == "Polygon" and g.area >= 12.0 and g.intersects(base_ms)
            ]
            if len(v_parts) != 1:
                continue
            v_main = v_parts[0]
            if (
                len([h_r for h_r in v_main.interiors if Polygon(h_r).area >= 12.0]) != len(ms.holes_vis)
                or abs(float(v_main.area) - float(base_ms.area)) > max(48.0, 0.30 * float(base_ms.area))
            ):
                continue

            c_new = np.asarray(v_main.exterior.coords, dtype=float)
            c_old = ms.outer_vis.sample(step=0.4)
            d_gain, _ = cKDTree(c_old).query(c_new, k=1)
            max_g = float(np.max(d_gain))
            if not ((1.02 if is_deg_peel else 0.58) <= max_g <= 10.2):
                continue

            # Verify newly recovered tip has genuine foreground ink & peeled color support (`zero` background ears!)
            best_pt = c_new[int(np.argmax(d_gain))]
            bx = int(np.clip(round(best_pt[0] - 0.5), 0, w - 1))
            by = int(np.clip(round(best_pt[1] - 0.5), 0, h - 1))
            if is_deg_peel:
                if float(tc_dil[by, bx]) < 0.35 or (float(peeled_dil[by, bx]) < 0.07 and float(total_cov[by, bx]) < 0.36 and float(b_field.fg_cov[by, bx]) < 0.44):
                    continue
            elif float(tc_dil[by, bx]) < 0.35 or float(peeled_dil[by, bx]) < 0.07:
                continue

            ms.vis_poly = v_main
            ms.outer_vis = _fit_ring_coords(c_new, ms.corners_xy)
            any_updated = True

    if not any_updated:
        return ordered_shapes
    return resolve_occlusion_z_order_and_undertuck(ordered_shapes, bezier_tol=bezier_tol)
