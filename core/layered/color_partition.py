"""Layer 1 Planar Disjoint Color Region Partition Orchestrator (`core/layered/color_partition.py`)."""
from __future__ import annotations

from collections.abc import Callable
import math

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, find_objects
from skimage.measure import label as sk_label
from skimage.segmentation import watershed

from . import LayeredShapeRecord, _bridge_diagonal_4conn, _union_find_merge_2x, oklab_dist_w
from ..background import BackgroundAnalysis, rgb_to_hex
from ..cavity_color import oklab_to_srgb_u8, srgb_to_oklab
from ..v4_schema import DecodedV4Field
from .color_compartments import (
    _band_gradients_disjoint_2x,
    _denoise_color_with_v4_boundary_2x,
    _refine_cel_bevel_tips_2x,
    _split_localized_color_islands_2x,
)
from .color_seams import (
    _extend_bevel_seams_into_acute_tips_2x,
    _prune_weak_heatmap_color_seams_2x,
    _underfill_ink_along_heatmap_walls_2x,
)
from .halfedge_compiler import _compile_disjoint_planar_color_shapes
from .ink_extract import InkLayerBundle, _seal_t_junctions_for_partition_2x
from .source_accents import source_colour_accent_ids


def build_disjoint_color_layer_2x(
    rgb: np.ndarray,
    sr_2x: np.ndarray,
    sr_2x_override: np.ndarray | None,
    v4: DecodedV4Field,
    bg_analysis: BackgroundAnalysis,
    ink_bundle: InkLayerBundle,
    w: int,
    h: int,
    *,
    bezier_tol: float,
    enable_gradients: bool,
    enable_islands: bool,
    head_ink_valid: bool = True,
    target_colors: int = 128,
    prog_cb: Callable[[float, str], None],
) -> tuple[list[LayeredShapeRecord], int, int, int]:
    """Build strictly disjoint, edge-flush planar color regions and compile via shared half-edges."""
    h2, w2 = h * 2, w * 2
    s_res = max(1.0, min(2.2, math.hypot(float(w), float(h)) / 1400.0))
    s_area = s_res * s_res

    bg_map_2x = cv2.resize(bg_analysis.bg_map, (w2, h2), interpolation=cv2.INTER_LINEAR)
    bnd_2x = ink_bundle.bnd_2x
    ink_edge_2x = ink_bundle.ink_edge_2x
    fg_cov_2x = ink_bundle.fg_cov_2x
    ink_mask_2x = ink_bundle.ink_mask_2x
    cnn_ink_sup = ink_bundle.cnn_ink_sup
    trough_2x = ink_bundle.trough_2x
    is_sep_ridge_2x = ink_bundle.is_sep_ridge_2x
    alpha_srgb_2x = ink_bundle.alpha_srgb_2x
    ink_anchor_rgb = ink_bundle.ink_anchor_rgb
    ink_anchor_lab = ink_bundle.ink_anchor_lab
    slit_2x = cv2.resize(v4.slit, (w2, h2), interpolation=cv2.INTER_LINEAR)

    # Precompute oriented `ridge_bins` (`ch 9..16`) horizontal (`bin 0±1`) & vertical (`bin 4±1`) envelopes
    rb_h_1x = np.max(v4.ridge_bins[[7, 0, 1]], axis=0).astype(np.float32)
    rb_v_1x = np.max(v4.ridge_bins[[3, 4, 5]], axis=0).astype(np.float32)
    rb_h_2x = (np.clip((cv2.resize(rb_h_1x, (w2, h2), interpolation=cv2.INTER_LINEAR) - 0.04) / 0.72, 0.0, 1.0) ** 0.80).astype(np.float32)
    rb_v_2x = (np.clip((cv2.resize(rb_v_1x, (w2, h2), interpolation=cv2.INTER_LINEAR) - 0.04) / 0.72, 0.0, 1.0) ** 0.80).astype(np.float32)

    prog_cb(0.58, "构建赛璐珞色块分区与无重叠分阶渐变")
    hm_env_1x = np.clip(np.maximum(v4.boundary, v4.ink_edge), 0.0, 1.0).astype(np.float32)
    hm_env_2x = np.clip(np.maximum(bnd_2x, ink_edge_2x), 0.0, 1.0).astype(np.float32)
    hm_alpha_2x = (np.clip((hm_env_2x - 0.04) / 0.72, 0.0, 1.0) ** 0.80).astype(np.float32)

    sealed_ink_2x = _seal_t_junctions_for_partition_2x(ink_mask_2x, cnn_ink_sup, trough_2x, max_step=13)
    # `ch 3 (slit)` + `ch 1 (fg_cov)`: keep narrow double-outline interior corridors open without breaching `bnd >= 0.46` cel walls!
    is_open_slit_2x = (slit_2x >= 0.62) & (~ink_mask_2x) & (ink_edge_2x < 0.24) & (bnd_2x < 0.46) & (fg_cov_2x >= 0.72)

    lab_den_2x = _denoise_color_with_v4_boundary_2x(
        rgb, v4.boundary, v4.ink_cov, w2, h2, sr_2x_override=sr_2x_override,
    )
    lab_w_2x = np.stack([lab_den_2x[:, :, 0], 2.0 * lab_den_2x[:, :, 1], 2.0 * lab_den_2x[:, :, 2]], axis=-1)
    chroma_den_2x = np.hypot(lab_den_2x[:, :, 1], lab_den_2x[:, :, 2])
    vivid_den_2x = chroma_den_2x >= 0.115
    dt_from_vivid_2x = (
        cv2.distanceTransform((~vivid_den_2x).astype(np.uint8), cv2.DIST_L2, 5)
        if (np.any(vivid_den_2x) and np.any(~vivid_den_2x))
        else np.full((h2, w2), 999.0, dtype=np.float32)
    )

    gx = np.zeros((h2, w2), dtype=np.float32)
    gy = np.zeros((h2, w2), dtype=np.float32)
    gh = np.sqrt(((lab_w_2x[:, 1:, :] - lab_w_2x[:, :-1, :]) ** 2).sum(axis=2))
    gv = np.sqrt(((lab_w_2x[1:, :, :] - lab_w_2x[:-1, :, :]) ** 2).sum(axis=2))
    gx[:, :-1] = np.maximum(gx[:, :-1], gh)
    gx[:, 1:] = np.maximum(gx[:, 1:], gh)
    gy[:-1, :] = np.maximum(gy[:-1, :], gv)
    gy[1:, :] = np.maximum(gy[1:, :], gv)
    grad_E = np.hypot(gx, gy)
    l_loc11 = cv2.boxFilter(lab_den_2x[:, :, 0], -1, (11, 11), normalize=True)
    bright_vein_core = (~sealed_ink_2x) & (
        ((lab_den_2x[:, :, 0] >= 0.64) & (lab_den_2x[:, :, 0] > l_loc11 + 0.08))
        | ((lab_den_2x[:, :, 0] >= 0.78) & (lab_den_2x[:, :, 0] > l_loc11 + 0.035))
    )
    step_k = 4
    grad_E2 = np.zeros((h2, w2), dtype=np.float32)
    is_step_ridge = np.zeros((h2, w2), dtype=bool)
    for dy, dx in ((step_k, 0), (0, step_k), (step_k, step_k), (step_k, -step_k)):
        p1 = np.roll(np.roll(lab_w_2x, -dy, axis=0), -dx, axis=1)
        p2 = np.roll(np.roll(lab_w_2x, dy, axis=0), dx, axis=1)
        d_near = np.sqrt(((p1 - p2) ** 2).sum(axis=2))
        q1 = np.roll(np.roll(lab_w_2x, -2 * dy, axis=0), -2 * dx, axis=1)
        q2 = np.roll(np.roll(lab_w_2x, 2 * dy, axis=0), 2 * dx, axis=1)
        d_far = np.sqrt(((q1 - q2) ** 2).sum(axis=2))
        dy1, dx1 = int(np.sign(dy)), int(np.sign(dx))
        d_prev = np.roll(np.roll(d_near, dy1, axis=0), dx1, axis=1)
        d_next = np.roll(np.roll(d_near, -dy1, axis=0), -dx1, axis=1)
        is_peak = (d_near >= d_prev - 0.002) & (d_near >= d_next - 0.002)
        grad_E2 = np.maximum(grad_E2, d_near)
        is_step_ridge |= (d_near >= 0.028) & (d_near > 0.58 * d_far) & is_peak

    # Thin `cel_fence_2x` to 1-2px boundary ridge peaks so narrow 2-3px colored stripes stay open for watershed
    ridge_score = grad_E * (0.5 + bnd_2x)
    is_grad_ridge = np.zeros((h2, w2), dtype=bool)
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        sp = np.roll(np.roll(ridge_score, dy, axis=0), dx, axis=1)
        sn = np.roll(np.roll(ridge_score, -dy, axis=0), -dx, axis=1)
        is_grad_ridge |= (ridge_score >= sp) & (ridge_score >= sn) & ((ridge_score > sp) | (ridge_score > sn))
    cel_fence_2x = (
        (bnd_2x >= 0.34)
        & (grad_E >= 0.028)
        & (~is_sep_ridge_2x)
        & (~is_open_slit_2x)
        & (~bright_vein_core)
        & (is_grad_ridge | is_step_ridge)
    )
    sealed_fence_2x = _bridge_diagonal_4conn(sealed_ink_2x | cel_fence_2x, bnd_2x + cnn_ink_sup)

    cel_cnn_2x = np.clip(bnd_2x - 0.70 * ink_edge_2x, 0.0, 1.0)
    dt_from_ink_2x = cv2.distanceTransform((~sealed_fence_2x).astype(np.uint8), cv2.DIST_L2, 5)

    dt_gx = cv2.Sobel(dt_from_ink_2x, cv2.CV_32F, 1, 0, ksize=3)
    dt_gy = cv2.Sobel(dt_from_ink_2x, cv2.CV_32F, 0, 1, ksize=3)
    dt_gn = np.maximum(np.hypot(dt_gx, dt_gy), 1e-5)
    nx_ink = dt_gx / dt_gn
    ny_ink = dt_gy / dt_gn
    dlab_dx = np.zeros_like(lab_w_2x)
    dlab_dy = np.zeros_like(lab_w_2x)
    dlab_dx[:, 1:-1, :] = 0.5 * (lab_w_2x[:, 2:, :] - lab_w_2x[:, :-2, :])
    dlab_dy[1:-1, :, :] = 0.5 * (lab_w_2x[2:, :, :] - lab_w_2x[:-2, :, :])
    dlab_tang = dlab_dx * (-ny_ink[:, :, None]) + dlab_dy * (nx_ink[:, :, None])
    grad_tang_E = np.sqrt((dlab_tang ** 2).sum(axis=2))

    outside_ink_aa = dt_from_ink_2x > 4.2
    w_out_aa = np.clip((dt_from_ink_2x - 1.4) / 2.6, 0.0, 1.0)
    cos_tang = np.clip(grad_tang_E / np.maximum(grad_E, 1e-4), 0.0, 1.0) * (dt_from_ink_2x > 0.6)
    w_wall_aa = np.maximum(w_out_aa, cos_tang)
    w_elev_aa = np.maximum(0.52, w_wall_aa)

    cel_wall_2x = (
        ((cel_cnn_2x >= 0.22) & (grad_E >= 0.022))
        | ((w_wall_aa >= 0.38) & (is_step_ridge | (grad_E >= 0.044)))
    )
    line_aa_skirt = (~sealed_fence_2x) & (dt_from_ink_2x <= 1.8)
    flat_open = (~sealed_fence_2x) & (~cel_wall_2x) & (~line_aa_skirt) & (grad_E < 0.032)

    f_cc = sk_label(flat_open, connectivity=1)
    f_areas = np.bincount(f_cc.ravel())
    valid_seed = f_areas >= 2
    valid_seed[0] = False
    remap_s = np.zeros(len(f_areas), dtype=np.int32)
    remap_s[valid_seed] = np.arange(1, int(valid_seed.sum()) + 1, dtype=np.int32)
    markers = remap_s[f_cc]
    n_seeds = int(valid_seed.sum())

    nonink_cc = sk_label(~sealed_fence_2x, connectivity=1)
    has_seed = np.zeros(int(nonink_cc.max()) + 1, dtype=bool)
    nz_m = markers > 0
    has_seed[nonink_cc[nz_m]] = True
    nl_areas = np.bincount(nonink_cc.ravel())
    need_ids = np.flatnonzero((~has_seed) & (nl_areas >= 6))
    need_ids = need_ids[need_ids > 0]
    if len(need_ids) > 0:
        objs_nl = find_objects(nonink_cc)
        for nid in need_ids.tolist():
            sl = objs_nl[nid - 1]
            if sl is not None:
                markers[sl][nonink_cc[sl] == nid] = n_seeds + 1
                n_seeds += 1

    elev = (grad_E * w_elev_aa + 0.42 * cel_cnn_2x + 0.38 * grad_E2 * w_elev_aa).astype(np.float32)
    fill_labels = watershed(elev, markers=markers, mask=(~sealed_fence_2x), watershed_line=False)

    dt_clean_fill = cv2.distanceTransform(((~sealed_fence_2x) & outside_ink_aa & (grad_E < 0.024)).astype(np.uint8), cv2.DIST_L2, 5)
    c_cnt = int(fill_labels.max()) + 1
    core_f = (fill_labels > 0) & (dt_clean_fill >= 1.2)
    has_cf = np.zeros(c_cnt, dtype=bool)
    has_cf[fill_labels[core_f]] = True
    samp_f = np.where(has_cf[fill_labels], core_f, fill_labels > 0)
    w_f_cnt = np.bincount(fill_labels[samp_f], minlength=c_cnt).astype(np.float32)
    fill_lab_init = np.stack([
        np.bincount(fill_labels[samp_f], weights=lab_den_2x[samp_f, ch], minlength=c_cnt) / np.maximum(w_f_cnt, 1.0)
        for ch in range(3)
    ], axis=1).astype(np.float32)

    fill_labels = _union_find_merge_2x(
        fill_labels, fill_lab_init, ~sealed_fence_2x,
        dE_always=0.022,
        area_sm=int(round(96 * s_area)), dE_sm=0.045,
        area_tiny=int(round(28 * s_area)), dE_tiny=0.078,
        min_tiny_abs=10,
        chroma_weight=2.0,
    )
    _, fill_inv = np.unique(fill_labels, return_inverse=True)
    fill_labels = fill_inv.reshape(h2, w2).astype(np.int32)

    fill_labels = _refine_cel_bevel_tips_2x(
        fill_labels, sr_2x, lab_den_2x, sealed_fence_2x, dt_from_ink_2x, alpha_srgb_2x, ink_anchor_rgb, grad_E,
    )

    bg_lab_vec = srgb_to_oklab(bg_analysis.base_rgb[None, None, :])[0, 0].astype(np.float32)
    bg_lab_l = float(bg_lab_vec[0])

    n_color_islands = 0
    island_cids: set[int] = set()
    if enable_islands:
        fill_labels, n_color_islands, island_cids = _split_localized_color_islands_2x(
            fill_labels, lab_den_2x, elev, dt_from_ink_2x, bg_lab_l=bg_lab_l, dt_from_vivid_2x=dt_from_vivid_2x,
        )

    n_comp_pre = int(fill_labels.max())
    objs_pre = find_objects(fill_labels)
    corner_pts_2x = ((2, 2), (2, w2 - 3), (h2 - 3, 2), (h2 - 3, w2 - 3))
    corner_cids = {int(fill_labels[cy, cx]) for cy, cx in corner_pts_2x if fill_labels[cy, cx] > 0}

    is_bg_pre = np.zeros(n_comp_pre + 1, dtype=bool)
    for cid in range(1, n_comp_pre + 1):
        sl = objs_pre[cid - 1]
        if sl is None:
            continue
        m_sub = fill_labels[sl] == cid
        area_2x = int(m_sub.sum())
        touches_border = (
            sl[0].start <= 1 or sl[1].start <= 1 or sl[0].stop >= h2 - 1 or sl[1].stop >= w2 - 1
        )
        if area_2x < 10 and touches_border:
            is_bg_pre[cid] = True
            continue
        if touches_border:
            fg_med = float(np.median(fg_cov_2x[sl][m_sub]))
            bg_diff = float(np.median(np.linalg.norm(sr_2x[sl][m_sub].astype(np.float32) - bg_map_2x[sl][m_sub], axis=1)))
            if (cid in corner_cids and fg_med < 0.28 and bg_diff <= 18.0) or (fg_med < 0.18 and bg_diff <= 13.0):
                is_bg_pre[cid] = True
                continue
            if cid in corner_cids and area_2x > int(0.06 * h2 * w2) and bg_diff <= 18.0:
                is_bg_pre[cid] = True
                continue
        elif area_2x >= 16 and bg_analysis.mode == "uniform" and (not bg_analysis.has_lighting_overlay):
            # `ch 1 (fg_cov)` + `ch 0 (boundary)`: recognize enclosed interior canvas-background holes
            # ONLY on uniform unlit single-color canvases (never cutting partitioned or lighting backgrounds!)
            fg_med = float(np.median(fg_cov_2x[sl][m_sub]))
            if fg_med < 0.14 and float(np.median(cnn_ink_sup[sl][m_sub])) < 0.14:
                bg_diff = float(np.median(np.linalg.norm(sr_2x[sl][m_sub].astype(np.float32) - bg_map_2x[sl][m_sub], axis=1)))
                if bg_diff <= 14.0:
                    rim_m = (cv2.dilate(m_sub.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & (~m_sub)
                    if np.any(rim_m) and float(np.median(bnd_2x[sl][rim_m])) >= 0.38:
                        is_bg_pre[cid] = True
                        continue

    if np.any(is_bg_pre):
        for _ in range(2):
            added_bg = False
            for ca_b, cb_b, ha_b, hb_b in (
                (fill_labels[:, :-1], fill_labels[:, 1:], hm_alpha_2x[:, :-1], hm_alpha_2x[:, 1:]),
                (fill_labels[:-1, :], fill_labels[1:, :], hm_alpha_2x[:-1, :], hm_alpha_2x[1:, :]),
            ):
                m_ab = (ca_b != cb_b) & (ca_b > 0) & (cb_b > 0) & (is_bg_pre[ca_b] != is_bg_pre[cb_b])
                if not np.any(m_ab):
                    continue
                cand_c = np.where(is_bg_pre[ca_b[m_ab]], cb_b[m_ab], ca_b[m_ab])
                hm_ab = np.maximum(ha_b[m_ab], hb_b[m_ab])
                for u_cid in np.unique(cand_c).tolist():
                    if is_bg_pre[u_cid] or (u_cid in island_cids):
                        continue
                    sl_u = objs_pre[u_cid - 1]
                    if sl_u is None:
                        continue
                    if float(np.median(hm_ab[cand_c == u_cid])) >= 0.55:
                        continue
                    m_u = fill_labels[sl_u] == u_cid
                    fg_u = float(np.median(fg_cov_2x[sl_u][m_u]))
                    bg_d_u = float(np.median(np.linalg.norm(sr_2x[sl_u][m_u].astype(np.float32) - bg_map_2x[sl_u][m_u], axis=1)))
                    if fg_u < 0.16 and bg_d_u <= 10.0:
                        is_bg_pre[u_cid] = True
                        added_bg = True
            if not added_bg:
                break

    n_grad_bands = 0
    grad_cids: set[int] = set()
    if enable_gradients:
        fill_labels, n_grad_bands, grad_cids = _band_gradients_disjoint_2x(
            fill_labels, lab_den_2x, dt_from_ink_2x, is_bg_pre, bg_lab_l=bg_lab_l,
        )

    n_comp = int(fill_labels.max())
    is_bg_comp = np.zeros(n_comp + 1, dtype=bool)
    is_bg_comp[: len(is_bg_pre)] = is_bg_pre
    objs_fill = find_objects(fill_labels)
    comp_areas_2x = np.bincount(fill_labels.ravel(), minlength=n_comp + 1)

    base_comp_labs = np.zeros((n_comp + 1, 3), dtype=np.float32)
    has_clean_core = np.zeros(n_comp + 1, dtype=bool)
    med_dt_vivid = np.full(n_comp + 1, 999.0, dtype=np.float32)
    active_cids: list[int] = []
    dark_ink_scene = float(ink_anchor_lab[0]) < 0.45

    for cid in range(1, n_comp + 1):
        if is_bg_comp[cid] or comp_areas_2x[cid] <= 0:
            continue
        sl = objs_fill[cid - 1]
        if sl is None:
            continue
        m_sub = fill_labels[sl] == cid
        if int(m_sub.sum()) < 8:
            fill_labels[sl][m_sub] = 0
            continue
        dt_sub = cv2.distanceTransform(m_sub.astype(np.uint8), cv2.DIST_L2, 5)
        dt_ink_sub = dt_from_ink_2x[sl]
        dt_viv_sub = dt_from_vivid_2x[sl]
        med_dt_vivid[cid] = float(np.median(dt_viv_sub[m_sub]))
        clean = m_sub & (dt_sub >= 2.2) & (dt_ink_sub >= 4.2)
        if int(clean.sum()) >= 12:
            has_clean_core[cid] = True
            raw_med_c = float(np.hypot(np.median(lab_den_2x[sl][clean, 1]), np.median(lab_den_2x[sl][clean, 2])))
            clean_no_bleed = clean & (dt_viv_sub >= 7.5)
            if raw_med_c < 0.105 and int(clean_no_bleed.sum()) >= 10:
                base_comp_labs[cid] = np.median(lab_den_2x[sl][clean_no_bleed], axis=0).astype(np.float32)
            else:
                base_comp_labs[cid] = np.median(lab_den_2x[sl][clean], axis=0).astype(np.float32)
        else:
            pts_l = lab_den_2x[sl][m_sub]
            pts_d = dt_ink_sub[m_sub]
            pts_v = np.minimum(dt_viv_sub[m_sub], 10.0)
            raw_c = float(np.hypot(np.median(pts_l[:, 1]), np.median(pts_l[:, 2])))
            is_bright_thin = float(np.percentile(pts_l[:, 0], 80)) >= 0.68
            purity = pts_d + (2.8 * pts_l[:, 0] if (dark_ink_scene and is_bright_thin) else 0.0) + (0.45 * pts_v if raw_c < 0.105 else 0.0)
            ord_p = np.argsort(purity, kind="mergesort")
            lo_q = int((0.78 if is_bright_thin else 0.72) * len(ord_p))
            base_comp_labs[cid] = np.median(pts_l[ord_p[lo_q:]], axis=0).astype(np.float32)
            if dark_ink_scene and comp_areas_2x[cid] < 600 and float(base_comp_labs[cid, 0]) <= 0.28:
                fill_labels[sl][m_sub] = 0
                continue
        active_cids.append(cid)

    if np.any(fill_labels > 0):
        _, (vy_f, vx_f) = distance_transform_edt(fill_labels == 0, return_indices=True)
        filled_canvas = fill_labels[vy_f, vx_f]
    else:
        filled_canvas = fill_labels.copy()

    adj_pairs: list[np.ndarray] = []
    for dh, dw in ((0, 1), (1, 0)):
        ca = filled_canvas[:-1 if dh else None, :-1 if dw else None]
        cb = filled_canvas[1 if dh else 0 :, 1 if dw else 0 :]
        df = (ca != cb) & (ca > 0) & (cb > 0)
        if np.any(df):
            pa, pb = ca[df], cb[df]
            lo, hi = np.minimum(pa, pb), np.maximum(pa, pb)
            adj_pairs.append((lo.astype(np.int64) << 32) | hi.astype(np.int64))
    if adj_pairs:
        ue = np.unique(np.concatenate(adj_pairs))
        ea_v = (ue >> 32).astype(np.int32)
        eb_v = (ue & 0xFFFFFFFF).astype(np.int32)
        all_fg_nbrs: dict[int, list[int]] = {}
        clean_nbrs: dict[int, list[int]] = {}
        for u_c, v_c in zip(ea_v.tolist(), eb_v.tolist()):
            if (not is_bg_comp[u_c]) and (not is_bg_comp[v_c]):
                all_fg_nbrs.setdefault(u_c, []).append(v_c)
                all_fg_nbrs.setdefault(v_c, []).append(u_c)
                if (not has_clean_core[u_c]) and has_clean_core[v_c]:
                    clean_nbrs.setdefault(u_c, []).append(v_c)
                elif (not has_clean_core[v_c]) and has_clean_core[u_c]:
                    clean_nbrs.setdefault(v_c, []).append(u_c)
        island_cids.update(source_colour_accent_ids(
            fill_labels, lab_den_2x, base_comp_labs, comp_areas_2x, all_fg_nbrs,
            objects=objs_fill,
        ))
        for cid, nbs in clean_nbrs.items():
            if cid in island_cids or comp_areas_2x[cid] >= 480:
                continue
            best_nb = min(nbs, key=lambda nb: float(oklab_dist_w(base_comp_labs[cid], base_comp_labs[nb], chroma_weight=2.0)))
            if float(oklab_dist_w(base_comp_labs[cid], base_comp_labs[best_nb], chroma_weight=2.0)) <= 0.068:
                base_comp_labs[cid] = base_comp_labs[best_nb]

        comp_chroma = np.hypot(base_comp_labs[:, 1], base_comp_labs[:, 2])
        max_w_area = int(round(1500 * s_area))
        max_w_dt = 10.5 * s_res
        for cid, nbs in all_fg_nbrs.items():
            if cid in island_cids:
                continue
            if comp_areas_2x[cid] >= max_w_area or comp_chroma[cid] >= 0.105 or med_dt_vivid[cid] > max_w_dt:
                continue
            vivid_nbs = [nb for nb in nbs if comp_chroma[nb] >= 0.115 and comp_areas_2x[nb] >= comp_areas_2x[cid]]
            ref_nbs = [
                nb for nb in nbs
                if comp_chroma[nb] < 0.095
                and comp_areas_2x[nb] >= int(1.6 * comp_areas_2x[cid])
                and abs(float(base_comp_labs[cid, 0] - base_comp_labs[nb, 0])) <= 0.082
            ]
            if not vivid_nbs or not ref_nbs:
                continue
            v_nb = max(vivid_nbs, key=lambda nb: int(comp_areas_2x[nb]))
            r_nb = min(ref_nbs, key=lambda nb: abs(float(base_comp_labs[cid, 0] - base_comp_labs[nb, 0])))
            vec_bleed = base_comp_labs[cid, 1:3] - base_comp_labs[r_nb, 1:3]
            vec_viv = base_comp_labs[v_nb, 1:3] - base_comp_labs[r_nb, 1:3]
            nb_len = float(np.hypot(vec_bleed[0], vec_bleed[1]))
            nv_len = float(np.hypot(vec_viv[0], vec_viv[1]))
            if nb_len >= 0.008 and nv_len >= 0.04:
                cos_pull = float((vec_bleed[0] * vec_viv[0] + vec_bleed[1] * vec_viv[1]) / (nb_len * nv_len))
                if cos_pull >= 0.55:
                    if abs(float(base_comp_labs[cid, 0] - base_comp_labs[r_nb, 0])) <= 0.045:
                        base_comp_labs[cid] = base_comp_labs[r_nb].copy()
                    else:
                        base_comp_labs[cid, 1:3] = base_comp_labs[r_nb, 1:3].copy()

    # Unify visually continuous thin color lines/veins split at 0-distance weak watershed cuts
    if len(active_cids) > 1 and adj_pairs:
        # Compute 4-connected shared seam length & median hm_alpha per (ra, rb) edge in filled_canvas
        edge_tot: dict[tuple[int, int], int] = {}
        edge_hm: dict[tuple[int, int], list[float]] = {}
        for dh, dw in ((0, 1), (1, 0)):
            ca = filled_canvas[:-1 if dh else None, :-1 if dw else None]
            cb = filled_canvas[1 if dh else 0 :, 1 if dw else 0 :]
            ha = hm_alpha_2x[:-1 if dh else None, :-1 if dw else None]
            hb = hm_alpha_2x[1 if dh else 0 :, 1 if dw else 0 :]
            df = (ca != cb) & (ca > 0) & (cb > 0)
            if np.any(df):
                pa, pb = ca[df], cb[df]
                lo = np.minimum(pa, pb)
                hi = np.maximum(pa, pb)
                hm_e = np.maximum(ha[df], hb[df])
                keys = (lo.astype(np.int64) << 32) | hi.astype(np.int64)
                ord_k = np.argsort(keys, kind="mergesort")
                sk = keys[ord_k]
                sh_hm = hm_e[ord_k]
                chg = np.flatnonzero(np.concatenate([[True], sk[1:] != sk[:-1], [True]]))
                for idx_c in range(len(chg) - 1):
                    s0, s1 = int(chg[idx_c]), int(chg[idx_c + 1])
                    ra, rb = int(sk[s0] >> 32), int(sk[s0] & 0xFFFFFFFF)
                    edge_tot[(ra, rb)] = edge_tot.get((ra, rb), 0) + (s1 - s0)
                    edge_hm.setdefault((ra, rb), []).append(float(np.median(sh_hm[s0:s1])))

        uf_p = np.arange(n_comp + 1, dtype=np.int32)
        def _uf_find(x: int) -> int:
            while uf_p[x] != x:
                uf_p[x] = uf_p[uf_p[x]]
                x = int(uf_p[x])
            return x

        active_set = set(active_cids)
        for (ra, rb), slen in edge_tot.items():
            if ra not in active_set or rb not in active_set:
                continue
            r0, r1 = _uf_find(ra), _uf_find(rb)
            if r0 == r1 or is_bg_comp[r0] or is_bg_comp[r1]:
                continue
            # Narrow cross-section (<= 10 px @ 2x, i.e. <= 5 px line width) and weak internal cut
            if slen > 10 or min(int(comp_areas_2x[r0]), int(comp_areas_2x[r1])) > 2400:
                continue
            hm_m = float(np.median(edge_hm[(ra, rb)]))
            if hm_m >= 0.42:
                continue
            la, lb = base_comp_labs[r0], base_comp_labs[r1]
            de_w = float(oklab_dist_w(la, lb, chroma_weight=2.0))
            de_c = float(math.hypot(float(la[1] - lb[1]), float(la[2] - lb[2])))
            de_l = abs(float(la[0] - lb[0]))
            if de_w <= 0.12 and de_l <= 0.10 and de_c < 0.048:
                keep_r, drop_r = (r0, r1) if comp_areas_2x[r0] >= comp_areas_2x[r1] else (r1, r0)
                uf_p[drop_r] = keep_r
                comp_areas_2x[keep_r] += comp_areas_2x[drop_r]

        # Remap fill_labels and active_cids after thin-line unification
        if any(_uf_find(c) != c for c in active_cids):
            remap_uf = np.arange(n_comp + 1, dtype=np.int32)
            new_active: list[int] = []
            for c in active_cids:
                rc = _uf_find(c)
                remap_uf[c] = rc
                if rc == c:
                    new_active.append(c)
            fill_labels = remap_uf[fill_labels]
            active_cids = new_active

    active_cids.sort(key=lambda c: -int(comp_areas_2x[c]))

    from ..field_tracer_cpp import consolidate_lab_palette_cpp
    cid_to_pal = np.full(n_comp + 1, -1, dtype=np.int32)
    if active_cids:
        active_arr = np.array(active_cids, dtype=np.int32)
        labs_act = base_comp_labs[active_arr]
        areas_act = comp_areas_2x[active_arr].astype(np.float64)
        tc = max(48, min(256, int(target_colors)))
        color_cap = max(32, min(208, int(round(tc * 0.78))))
        color_floor = max(24, min(color_cap - 4, int(round(tc * 0.38))))

        # Stage 1: fine perceptual pre-merge (dE <= 0.014) so identical regions group first
        cw = 3.2
        pal_idx_arr, _ = consolidate_lab_palette_cpp(labs_act, chroma_weight=cw, tol=0.014)
        n_fine = int(pal_idx_arr.max()) + 1
        fine_w = np.bincount(pal_idx_arr, weights=areas_act, minlength=n_fine).astype(np.float64)
        fine_labs = np.zeros((n_fine, 3), dtype=np.float64)
        for ch in range(3):
            fine_labs[:, ch] = np.bincount(pal_idx_arr, weights=areas_act * labs_act[:, ch], minlength=n_fine)
        fine_labs /= np.maximum(fine_w[:, None], 1e-6)

        if n_fine <= color_cap:
            pal_labs_arr = fine_labs.astype(np.float32)
            # If too few colors and we have enough distinct regions, split down to fine tol=0.008
            if n_fine < color_floor and len(active_cids) >= color_floor:
                pal_idx_arr, pal_labs_arr = consolidate_lab_palette_cpp(labs_act, chroma_weight=cw, tol=0.008)
        else:
            # Stage 2: Hue-preserving area-weighted K-means (boosts chroma sensitivity on bright skin/pastels)
            l_boost = 1.0 + 0.85 * np.clip((fine_labs[:, 0] - 0.75) / 0.25, 0.0, 1.0)
            pts = np.column_stack([fine_labs[:, 0], fine_labs[:, 1] * cw * l_boost, fine_labs[:, 2] * cw * l_boost])
            sqrt_w = np.sqrt(np.maximum(fine_w, 1.0))

            # Farthest-point seeding weighted by sqrt(area), starting from largest region
            centers_idx = [int(np.argmax(fine_w))]
            min_d2 = np.sum((pts - pts[centers_idx[0]]) ** 2, axis=1)
            for _ in range(1, color_cap):
                score = min_d2 * sqrt_w
                nxt = int(np.argmax(score))
                centers_idx.append(nxt)
                d2_nxt = np.sum((pts - pts[nxt]) ** 2, axis=1)
                min_d2 = np.minimum(min_d2, d2_nxt)
            centers = pts[centers_idx].copy()
            c_labs_orig = fine_labs[centers_idx].copy()

            # 8 iterations of area-weighted K-means with near-white vs tinted separation
            fine_chroma = np.hypot(fine_labs[:, 1], fine_labs[:, 2])
            is_tinted = fine_chroma >= 0.008
            assign = np.zeros(n_fine, dtype=np.int32)
            for _ in range(8):
                # (n_fine, k) squared distance
                d2_mat = (
                    np.sum(pts ** 2, axis=1, keepdims=True)
                    + np.sum(centers ** 2, axis=1)[None, :]
                    - 2.0 * (pts @ centers.T)
                )
                # Guard: near-white achromatic centers (L>=0.96, C<0.006) get penalty against tinted regions (e.g. skin/blush)
                c_chroma = np.hypot(c_labs_orig[:, 1], c_labs_orig[:, 2])
                c_white = (c_labs_orig[:, 0] >= 0.96) & (c_chroma < 0.006)
                if np.any(c_white) and np.any(is_tinted):
                    d2_mat[np.ix_(is_tinted, c_white)] += 0.050
                assign = np.argmin(d2_mat, axis=1).astype(np.int32)
                for k_id in range(color_cap):
                    m_k = assign == k_id
                    if np.any(m_k):
                        wk = fine_w[m_k]
                        w_sum_k = max(float(wk.sum()), 1e-6)
                        centers[k_id] = np.sum(pts[m_k] * wk[:, None], axis=0) / w_sum_k
                        c_labs_orig[k_id] = np.sum(fine_labs[m_k] * wk[:, None], axis=0) / w_sum_k

            # Compact unused clusters and map active_cids -> final palette indices
            used_k, inv_k = np.unique(assign, return_inverse=True)
            pal_labs_arr = c_labs_orig[used_k].astype(np.float32)
            pal_idx_arr = inv_k[pal_idx_arr].astype(np.int32)

        cid_to_pal[active_arr] = pal_idx_arr
        pal_labs = [pal_labs_arr[k] for k in range(len(pal_labs_arr))]
        pal_rgbs = oklab_to_srgb_u8(pal_labs_arr)
        pal_hexes = [rgb_to_hex(pal_rgbs[k]) for k in range(len(pal_rgbs))]
    else:
        pal_labs = []
        pal_hexes = []

    has_known_2x = fill_labels > 0
    pal_known_2x = np.where(has_known_2x, cid_to_pal[fill_labels], -1)
    white_pal_lut = np.array([float(lv[0]) >= 0.93 for lv in pal_labs], dtype=bool) if pal_labs else None
    thk_dil_1x = cv2.dilate(v4.thickness, np.ones((9, 9), np.uint8))
    thk_2x = cv2.resize(thk_dil_1x, (w2, h2), interpolation=cv2.INTER_LINEAR)
    pal_grid = _underfill_ink_along_heatmap_walls_2x(
        pal_known_2x, has_known_2x, ink_mask_2x, hm_alpha_2x, len(pal_hexes),
        fg_cov_2x=fg_cov_2x, dark_bg_scene=(bg_lab_l <= 0.32),
        white_pal_lut=white_pal_lut, l_2x=lab_den_2x[:, :, 0],
        cnn_ink_sup=cnn_ink_sup, thk_2x=thk_2x,
        lab_den_2x=lab_den_2x, pal_labs=pal_labs,
    )

    grad_lut = np.zeros(n_comp + 1, dtype=bool)
    for gcid in grad_cids:
        if 0 <= gcid <= n_comp:
            grad_lut[gcid] = True
    grad_band_mask_2x = grad_lut[filled_canvas]

    isl_lut = np.zeros(n_comp + 1, dtype=bool)
    for icid in island_cids:
        if 0 <= icid <= n_comp:
            isl_lut[icid] = True
    island_mask_2x = isl_lut[filled_canvas]

    pal_grid = _prune_weak_heatmap_color_seams_2x(
        pal_grid, pal_labs, hm_alpha_2x, grad_band_mask_2x, bg_lab=bg_lab_vec,
        island_mask_2x=island_mask_2x, ridge_h_2x=rb_h_2x, ridge_v_2x=rb_v_2x,
    )

    # Remove only isolated 1-px 4-neighbor spikes without eroding 1-2 px thin color filaments
    c0 = pal_grid[1:-1, 1:-1]
    u, d = pal_grid[:-2, 1:-1], pal_grid[2:, 1:-1]
    lf, rt = pal_grid[1:-1, :-2], pal_grid[1:-1, 2:]
    pal_grid[1:-1, 1:-1] = np.where((u == d) & (u == lf) & (u == rt), u, c0)

    bg_cc = sk_label(pal_grid < 0, connectivity=1)
    if int(bg_cc.max()) > 0 and np.any(pal_grid >= 0):
        bg_a = np.bincount(bg_cc.ravel())
        border_bg = (
            set(bg_cc[0, :].tolist())
            | set(bg_cc[-1, :].tolist())
            | set(bg_cc[:, 0].tolist())
            | set(bg_cc[:, -1].tolist())
        )
        pin_lut = (bg_a > 0) & (bg_a < 16)
        for bid in border_bg:
            if 0 <= bid < len(pin_lut):
                pin_lut[bid] = False
        pin_m = pin_lut[bg_cc]
        if np.any(pin_m):
            _, (vy_p, vx_p) = distance_transform_edt(pal_grid < 0, return_indices=True)
            pal_grid[pin_m] = pal_grid[vy_p[pin_m], vx_p[pin_m]]

    for _ in range(2):
        cc_fg = sk_label(pal_grid + 1, connectivity=1)
        cc_fg[pal_grid < 0] = 0
        n_fg = int(cc_fg.max())
        if n_fg <= 0:
            break
        fg_a = np.bincount(cc_fg.ravel(), minlength=n_fg + 1)
        tiny_lut = (fg_a > 0) & (fg_a < 16)
        tiny_lut[0] = False
        tiny_m = tiny_lut[cc_fg]
        if not np.any(tiny_m):
            break
        valid_fg = (pal_grid >= 0) & (~tiny_m)
        if np.any(valid_fg):
            dt_vf, (vy_t, vx_t) = distance_transform_edt(~valid_fg, return_indices=True)
            touch_vf = tiny_m & (dt_vf <= 6.5)
            pal_grid[touch_vf] = pal_grid[vy_t[touch_vf], vx_t[touch_vf]]
            rem_tiny = tiny_m & (~touch_vf)
            if np.any(rem_tiny):
                drop_iso = rem_tiny & (fg_a[cc_fg] < 12)
                pal_grid[drop_iso] = -1
        else:
            pal_grid[tiny_m] = -1

    pal_grid = _extend_bevel_seams_into_acute_tips_2x(
        pal_grid, pal_labs, ink_mask_2x, hm_alpha_2x=hm_alpha_2x, lab_den_2x=lab_den_2x,
    )
    pal_grid = _prune_weak_heatmap_color_seams_2x(
        pal_grid, pal_labs, hm_alpha_2x, grad_band_mask_2x, bg_lab=bg_lab_vec,
        island_mask_2x=island_mask_2x, ridge_h_2x=rb_h_2x, ridge_v_2x=rb_v_2x,
        ink_mask_2x=ink_mask_2x,
    )

    cc_final = sk_label(pal_grid + 1, connectivity=1)
    cc_final[pal_grid < 0] = 0
    n_final_fg = int(cc_final.max())
    if n_final_fg > 0:
        pal_per_reg = np.zeros(n_final_fg + 1, dtype=np.int32)
        fg_nz = cc_final > 0
        pal_per_reg[cc_final[fg_nz]] = pal_grid[fg_nz]
        reg_hexes = [pal_hexes[int(pal_per_reg[rid])] for rid in range(1, n_final_fg + 1)]
        planar_reg = cc_final.astype(np.int32) - 1
    else:
        reg_hexes = []
        planar_reg = np.full((h2, w2), -1, dtype=np.int32)

    prog_cb(0.80, "共享半边拓扑单次拟合零重叠贴合色块")
    v4_c_color = v4.corner * 0.85
    bg_luma = float(
        0.299 * float(bg_analysis.base_rgb[0])
        + 0.587 * float(bg_analysis.base_rgb[1])
        + 0.114 * float(bg_analysis.base_rgb[2])
    )
    color_shapes, n_vec_snapped = _compile_disjoint_planar_color_shapes(
        planar_reg, reg_hexes, v4_c_color, w, h, tol=min(bezier_tol, 0.28),
        hm_1x=hm_env_1x, v4=v4, bg_luma=bg_luma, head_ink_valid=head_ink_valid,
    )
    return color_shapes, n_color_islands, n_grad_bands, n_vec_snapped
