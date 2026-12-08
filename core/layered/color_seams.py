"""Acute Tip Seam Projection, Wall-Hugging Ink Underfill & Weak-Heatmap Seam Pruning (`core/layered/color_seams.py`)."""
from __future__ import annotations

import math

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, find_objects
from skimage.measure import label as sk_label
from skimage.morphology import skeletonize
from skimage.segmentation import watershed

from . import _bridge_diagonal_4conn, oklab_dist_w


def _extend_bevel_seams_into_acute_tips_2x(
    pal_grid: np.ndarray,
    pal_labs: list[np.ndarray],
    ink_mask_2x: np.ndarray,
    hm_alpha_2x: np.ndarray | None = None,
    lab_den_2x: np.ndarray | None = None,
) -> np.ndarray:
    """Eliminate premature sideways hooks when a straight cel-bevel seam approaches an acute
    ink-outlined polygon vertex (e.g. all 5 tips of a faceted 5-pointed star)."""
    n_pal = len(pal_labs)
    if n_pal < 2:
        return pal_grid

    h2, w2 = pal_grid.shape
    out = pal_grid.copy()

    labs_arr = np.asarray(pal_labs, dtype=np.float32)
    diff_mat = labs_arr[:, None, :] - labs_arr[None, :, :]
    de_mat = np.sqrt(diff_mat[:, :, 0] ** 2 + (2.0 * diff_mat[:, :, 1]) ** 2 + (2.0 * diff_mat[:, :, 2]) ** 2)
    valid_pair_lut = np.triu(de_mat >= 0.045, k=1)
    if not np.any(valid_pair_lut):
        return out

    TILE = 32
    gh = (h2 + TILE - 1) // TILE
    gw = (w2 + TILE - 1) // TILE

    orth_keys: list[np.ndarray] = []
    orth_gy0: list[np.ndarray] = []
    orth_gx0: list[np.ndarray] = []
    orth_gy1: list[np.ndarray] = []
    orth_gx1: list[np.ndarray] = []
    for dh, dw in ((0, 1), (1, 0)):
        a = out[:-1 if dh else None, :-1 if dw else None]
        b = out[1 if dh else 0 :, 1 if dw else 0 :]
        df = (a != b) & (a >= 0) & (b >= 0)
        if np.any(df):
            ly, lx = np.nonzero(df)
            pa, pb = a[ly, lx], b[ly, lx]
            lo, hi = np.minimum(pa, pb), np.maximum(pa, pb)
            keep_v = valid_pair_lut[lo, hi]
            if np.any(keep_v):
                ly_k, lx_k = ly[keep_v], lx[keep_v]
                orth_keys.append((lo[keep_v].astype(np.int64) << 32) | hi[keep_v].astype(np.int64))
                orth_gy0.append(ly_k // TILE)
                orth_gx0.append(lx_k // TILE)
                orth_gy1.append((ly_k + dh) // TILE)
                orth_gx1.append((lx_k + dw) // TILE)
    if not orth_keys:
        return out

    valid_keys_arr, inv_vp = np.unique(np.concatenate(orth_keys), return_inverse=True)
    ea = (valid_keys_arr >> 32).astype(np.int32)
    eb = (valid_keys_arr & 0xFFFFFFFF).astype(np.int32)
    n_vp = len(valid_keys_arr)

    pair_idx_lut = np.full((n_pal, n_pal), -1, dtype=np.int32)
    pair_idx_lut[ea, eb] = np.arange(n_vp, dtype=np.int32)
    pair_idx_lut[eb, ea] = np.arange(n_vp, dtype=np.int32)
    pair_tiles = np.zeros((n_vp, gh, gw), dtype=np.uint8)
    pair_tiles[inv_vp, np.concatenate(orth_gy0), np.concatenate(orth_gx0)] = 1
    pair_tiles[inv_vp, np.concatenate(orth_gy1), np.concatenate(orth_gx1)] = 1

    def _record_contacts_patch(patch: np.ndarray, y_off: int, x_off: int) -> None:
        ph, pw = patch.shape
        for dh, dw in ((0, 1), (1, 0)):
            if ph <= dh or pw <= dw:
                continue
            a_p = patch[:-1 if dh else None, :-1 if dw else None]
            b_p = patch[1 if dh else 0 :, 1 if dw else 0 :]
            df_p = (a_p != b_p) & (a_p >= 0) & (b_p >= 0)
            if not np.any(df_p):
                continue
            ly, lx = np.nonzero(df_p)
            vi = pair_idx_lut[a_p[ly, lx], b_p[ly, lx]]
            hit = vi >= 0
            if np.any(hit):
                vi_h, ly_h, lx_h = vi[hit], ly[hit], lx[hit]
                pair_tiles[vi_h, ((ly_h + y_off) // TILE).clip(0, gh - 1), ((lx_h + x_off) // TILE).clip(0, gw - 1)] = 1
                pair_tiles[vi_h, ((ly_h + dh + y_off) // TILE).clip(0, gh - 1), ((lx_h + dw + x_off) // TILE).clip(0, gw - 1)] = 1

    ink_dil = cv2.dilate(ink_mask_2x.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    k3 = np.ones((3, 3), np.uint8)
    ink_skirt_2x = cv2.dilate(ink_mask_2x.astype(np.uint8), k3) > 0
    k_tile_dil = np.ones((5, 5), np.uint8)
    nbr8 = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))

    ACTIVE_PAD = 62
    EDT_MARGIN = 14

    for vp_idx, (pu, pv) in enumerate(zip(ea.tolist(), eb.tolist())):
        t_occ = pair_tiles[vp_idx]
        if not np.any(t_occ):
            continue
        t_dil = cv2.dilate(t_occ, k_tile_dil)
        _, t_cc = cv2.connectedComponents((t_dil > 0).astype(np.uint8), connectivity=8)
        t_objs = find_objects(t_cc)

        for t_cid, t_sl in enumerate(t_objs, start=1):
            if t_sl is None:
                continue
            c_mask = (t_cc[t_sl] == t_cid) & (t_occ[t_sl] > 0)
            c_ys, c_xs = np.nonzero(c_mask)
            if len(c_ys) == 0:
                continue
            sy0 = max(0, (int(t_sl[0].start) + int(c_ys.min())) * TILE - 2)
            sy1 = min(h2, (int(t_sl[0].start) + int(c_ys.max()) + 1) * TILE + 2)
            sx0 = max(0, (int(t_sl[1].start) + int(c_xs.min())) * TILE - 2)
            sx1 = min(w2, (int(t_sl[1].start) + int(c_xs.max()) + 1) * TILE + 2)

            ay0 = max(0, sy0 - ACTIVE_PAD)
            ay1 = min(h2, sy1 + ACTIVE_PAD)
            ax0 = max(0, sx0 - ACTIVE_PAD)
            ax1 = min(w2, sx1 + ACTIVE_PAD)

            wy0 = max(0, ay0 - EDT_MARGIN)
            wy1 = min(h2, ay1 + EDT_MARGIN)
            wx0 = max(0, ax0 - EDT_MARGIN)
            wx1 = min(w2, ax1 + EDT_MARGIN)

            sub_w = out[wy0:wy1, wx0:wx1]
            muv_w = (sub_w == pu) | (sub_w == pv)
            if int(muv_w.sum()) < 80:
                continue

            _, cc_uv = cv2.connectedComponents(muv_w.astype(np.uint8), connectivity=4)
            objs_uv = find_objects(cc_uv)

            for comp_id, sl in enumerate(objs_uv, start=1):
                if sl is None:
                    continue
                cy0 = max(0, sl[0].start - 2)
                cy1 = min(wy1 - wy0, sl[0].stop + 2)
                cx0 = max(0, sl[1].start - 2)
                cx1 = min(wx1 - wx0, sl[1].stop + 2)
                m_work = cc_uv[cy0:cy1, cx0:cx1] == comp_id

                gy0, gy1 = wy0 + cy0, wy0 + cy1
                gx0, gx1 = wx0 + cx0, wx0 + cx1

                y0 = max(gy0, ay0)
                y1 = min(gy1, ay1)
                x0 = max(gx0, ax0)
                x1 = min(gx1, ax1)
                if y1 <= y0 or x1 <= x0:
                    continue

                touches_work_crop = (
                    (gy0 <= wy0 and wy0 > 0 and np.any(m_work[0, :]))
                    or (gy1 >= wy1 and wy1 < h2 and np.any(m_work[-1, :]))
                    or (gx0 <= wx0 and wx0 > 0 and np.any(m_work[:, 0]))
                    or (gx1 >= wx1 and wx1 < w2 and np.any(m_work[:, -1]))
                )
                if (not touches_work_crop) and int(m_work.sum()) < 80:
                    continue

                m_comp = m_work[y0 - gy0 : y1 - gy0, x0 - gx0 : x1 - gx0]
                sh, sw = m_comp.shape
                cs_y0 = max(0, sy0 - y0)
                cs_y1 = min(sh, sy1 - y0)
                cs_x0 = max(0, sx0 - x0)
                cs_x1 = min(sw, sx1 - x0)
                if cs_y1 <= cs_y0 or cs_x1 <= cs_x0:
                    continue

                s_win_y0 = max(0, cs_y0 - 46)
                s_win_y1 = min(sh, cs_y1 + 46)
                s_win_x0 = max(0, cs_x0 - 46)
                s_win_x1 = min(sw, cs_x1 + 46)

                sub = out[y0:y1, x0:x1]
                m_sw = m_comp[s_win_y0:s_win_y1, s_win_x0:s_win_x1]
                sub_sw = sub[s_win_y0:s_win_y1, s_win_x0:s_win_x1]
                mu_sw = m_sw & (sub_sw == pu)
                mv_sw = m_sw & (sub_sw == pv)
                if not (np.any(mu_sw) and np.any(mv_sw)):
                    continue

                seam_sw = m_sw & (
                    ((cv2.dilate(mu_sw.astype(np.uint8), k3) > 0) & mv_sw)
                    | ((cv2.dilate(mv_sw.astype(np.uint8), k3) > 0) & mu_sw)
                )
                if not np.any(seam_sw[cs_y0 - s_win_y0 : cs_y1 - s_win_y0, cs_x0 - s_win_x0 : cs_x1 - s_win_x0]):
                    continue
                if int(seam_sw.sum()) < 10:
                    continue
                skirt_sw = ink_skirt_2x[y0:y1, x0:x1][s_win_y0:s_win_y1, s_win_x0:s_win_x1]
                if int((seam_sw & (~skirt_sw)).sum()) < 8:
                    continue

                sb_rows = np.flatnonzero(np.any(seam_sw, axis=1))
                sb_cols = np.flatnonzero(np.any(seam_sw, axis=0))
                sby0 = max(0, int(sb_rows[0]) - 1)
                sby1 = min(seam_sw.shape[0], int(sb_rows[-1]) + 2)
                sbx0 = max(0, int(sb_cols[0]) - 1)
                sbx1 = min(seam_sw.shape[1], int(sb_cols[-1]) + 2)
                skel_sub = skeletonize(seam_sw[sby0:sby1, sbx0:sbx1])
                if int(skel_sub.sum()) < 10:
                    continue

                sk_u8_sub = skel_sub.astype(np.uint8)
                deg_sub = cv2.filter2D(sk_u8_sub, -1, k3, borderType=cv2.BORDER_CONSTANT) - sk_u8_sub
                raw_ey, raw_ex = np.where(skel_sub & (deg_sub <= 1))
                if len(raw_ey) == 0:
                    continue
                sk_off_y = s_win_y0 + sby0
                sk_off_x = s_win_x0 + sbx0
                raw_ey = raw_ey + sk_off_y
                raw_ex = raw_ex + sk_off_x
                in_clus = (raw_ey >= cs_y0) & (raw_ey < cs_y1) & (raw_ex >= cs_x0) & (raw_ex < cs_x1)
                if not np.any(in_clus):
                    continue

                ey_c = raw_ey[in_clus] + (y0 - gy0)
                ex_c = raw_ex[in_clus] + (x0 - gx0)
                edy0 = max(0, int(ey_c.min()) - 106)
                edy1 = min(m_work.shape[0], int(ey_c.max()) + 107)
                edx0 = max(0, int(ex_c.min()) - 106)
                edx1 = min(m_work.shape[1], int(ex_c.max()) + 107)
                p_sub = np.pad(m_work[edy0:edy1, edx0:edx1], 1, mode="constant", constant_values=True)
                if np.all(p_sub):
                    dt_sub_e = np.full((edy1 - edy0, edx1 - edx0), 12.5, dtype=np.float32)
                else:
                    dt_sub_e = np.minimum(
                        cv2.distanceTransform(p_sub.astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1],
                        12.5,
                    )

                dt_off_y = edy0 - (y0 - gy0)
                dt_off_x = edx0 - (x0 - gx0)
                ep_c_ey = raw_ey[in_clus]
                ep_c_ex = raw_ex[in_clus]
                ep_dt = dt_sub_e[ep_c_ey - dt_off_y, ep_c_ex - dt_off_x]
                ep_keep = ep_dt <= 7.0
                if not np.any(ep_keep):
                    continue
                ep_ys = ep_c_ey[ep_keep]
                ep_xs = ep_c_ex[ep_keep]

                ink_sub = ink_dil[y0:y1, x0:x1]
                raw_ink_sub = ink_mask_2x[y0:y1, x0:x1]
                ink_skirt_sub = ink_skirt_2x[y0:y1, x0:x1]
                lab_den_sub = lab_den_2x[y0:y1, x0:x1] if lab_den_2x is not None else None
                lab_uv = np.concatenate([labs_arr[pu], labs_arr[pv]]).astype(np.float32)
                hm_sub = hm_alpha_2x[y0:y1, x0:x1] if hm_alpha_2x is not None else None
                from ..field_tracer_cpp import extend_bevel_seams_component_cpp
                any_mod, (b_y0, b_y1, b_x0, b_x1) = extend_bevel_seams_component_cpp(
                    sub, m_comp, dt_sub_e, dt_off_y, dt_off_x,
                    ink_sub, hm_sub, skel_sub, sk_off_y, sk_off_x,
                    ep_ys, ep_xs, pu, pv,
                    (y0 > gy0) or (gy0 > wy0 and wy0 > 0),
                    (y1 < gy1) or (gy1 < wy1 and wy1 < h2),
                    (x0 > gx0) or (gx0 > wx0 and wx0 > 0),
                    (x1 < gx1) or (gx1 < wx1 and wx1 < w2),
                    raw_ink_sub=raw_ink_sub,
                    ink_skirt_sub=ink_skirt_sub,
                    lab_den_sub=lab_den_sub,
                    lab_uv=lab_uv,
                )
                if any_mod:
                    my0 = max(0, y0 + b_y0)
                    my1 = min(h2, y0 + b_y1)
                    mx0 = max(0, x0 + b_x0)
                    mx1 = min(w2, x0 + b_x1)
                    _record_contacts_patch(out[my0:my1, mx0:mx1], my0, mx0)

    return out


def _underfill_ink_along_heatmap_walls_2x(
    pal_known_2x: np.ndarray,
    has_known_2x: np.ndarray,
    ink_mask_2x: np.ndarray,
    hm_alpha_2x: np.ndarray,
    n_pal: int,
    *,
    fg_cov_2x: np.ndarray | None = None,
    dark_bg_scene: bool = False,
    white_pal_lut: np.ndarray | None = None,
    l_2x: np.ndarray | None = None,
    cnn_ink_sup: np.ndarray | None = None,
    thk_2x: np.ndarray | None = None,
    lab_den_2x: np.ndarray | None = None,
    pal_labs: list[np.ndarray] | None = None,
) -> np.ndarray:
    """Extend non-ink palette regions across `~has_known_2x` (`sealed_fence_2x`)."""
    _ = hm_alpha_2x, n_pal
    if not np.any(has_known_2x):
        return pal_known_2x.copy()

    _, (vy_k, vx_k) = distance_transform_edt(~has_known_2x, return_indices=True)
    out = pal_known_2x[vy_k, vx_k].copy()

    if fg_cov_2x is not None:
        # 1) On dark-canvas scenes (`dark_bg_scene`), place `#ffffff`-vs-dark `cel_fence_2x`
        #    at the exact 50% linear-light AA iso-level (`OKLab L = 0.794`), preventing Voronoi halo bloat.
        if dark_bg_scene and white_pal_lut is not None and np.any(white_pal_lut):
            is_white_out = (out >= 0) & white_pal_lut[np.maximum(out, 0)]
            if l_2x is not None and cnn_ink_sup is not None and np.any(is_white_out):
                dt_w = distance_transform_edt(is_white_out)
                w_cc = sk_label(is_white_out, connectivity=2)
                is_wide_lut = np.zeros(int(w_cc.max()) + 1, dtype=bool)
                for wid, w_sl in enumerate(find_objects(w_cc), start=1):
                    if w_sl is not None:
                        wm = w_cc[w_sl] == wid
                        if float(np.percentile(dt_w[w_sl][wm], 75.0)) >= 7.5:
                            is_wide_lut[wid] = True
                is_wide_white = is_wide_lut[w_cc]
                bleed_out = (~has_known_2x) & (~ink_mask_2x) & is_white_out & np.where(
                    is_wide_white,
                    fg_cov_2x < 0.455,
                    (fg_cov_2x < 0.58) | (l_2x < 0.90),
                )
            else:
                bleed_out = (~has_known_2x) & (~ink_mask_2x) & is_white_out & (fg_cov_2x < 0.49)
            if np.any(bleed_out):
                out[bleed_out] = -1

        # 2) Cross-ink background barrier: prevent exterior `-1` background from jumping across an
        #    actual outer ink outline (`dt_to_ink <= 2.2`) into narrow interior foreground slits.
        if np.any(ink_mask_2x):
            bg_seeds = has_known_2x & (pal_known_2x < 0)
            fg_seeds = has_known_2x & (pal_known_2x >= 0)
            if np.any(bg_seeds) and np.any(fg_seeds):
                cand_jump = (~has_known_2x) & (~ink_mask_2x) & (out < 0) & (fg_cov_2x >= 0.80)
                if np.any(cand_jump):
                    dt_to_ink = distance_transform_edt(~ink_mask_2x)
                    dt_to_bg = distance_transform_edt(~bg_seeds)
                    cross_ink_bg = cand_jump & (dt_to_ink <= 2.0) & (dt_to_bg >= dt_to_ink + 2.8)
                    if np.any(cross_ink_bg):
                        dt_fg, (vy_fg, vx_fg) = distance_transform_edt(~fg_seeds, return_indices=True)
                        rescue_m = cross_ink_bg & (dt_fg <= 10.0)
                        if np.any(rescue_m):
                            out[rescue_m] = pal_known_2x[vy_fg[rescue_m], vx_fg[rescue_m]]

    # 3) Cross-ink foreground barrier (near ink) + 8-ray ink-blocked color-mismatch guard for non-ink pixels
    cand_fg = (~has_known_2x) & (~ink_mask_2x) & (out >= 0)
    valid_fg = has_known_2x & (pal_known_2x >= 0)
    if np.any(cand_fg) and np.any(valid_fg):
        if np.any(ink_mask_2x):
            dt_fg_ink = distance_transform_edt(~ink_mask_2x)
            near_ink_cand = cand_fg & (dt_fg_ink <= 10.0)
            if np.any(near_ink_cand):
                ws_markers = np.where(valid_fg, pal_known_2x + 1, 0).astype(np.int32)
                ws = watershed(
                    hm_alpha_2x.astype(np.float32),
                    markers=ws_markers,
                    mask=(~ink_mask_2x),
                    connectivity=1,
                    watershed_line=False,
                )
                upd = near_ink_cand & (ws > 0) & (out != (ws - 1))
                out[upd] = ws[upd] - 1

        if lab_den_2x is not None and pal_labs is not None and len(pal_labs) >= 2:
            p_labs = np.asarray(pal_labs, dtype=np.float32)
            cy_all, cx_all = np.nonzero(cand_fg)
            l_cur = p_labs[out[cy_all, cx_all]] - lab_den_2x[cy_all, cx_all]
            d_cur = np.sqrt(l_cur[:, 0] ** 2 + 4.0 * (l_cur[:, 1] ** 2 + l_cur[:, 2] ** 2))
            bad = d_cur >= 0.08
            if np.any(bad):
                cy, cx = cy_all[bad], cx_all[bad]
                best_k = out[cy, cx].copy()
                best_d = d_cur[bad] - 0.03
                h2_u, w2_u = out.shape
                for dy, dx in (
                    (-1, 0), (1, 0), (0, -1), (0, 1),
                    (-1, -1), (-1, 1), (1, -1), (1, 1),
                    (-2, -1), (-2, 1), (2, -1), (2, 1),
                    (-1, -2), (1, -2), (-1, 2), (1, 2),
                ):
                    blocked = np.zeros(len(cy), dtype=bool)
                    step_norm = math.hypot(dy, dx)
                    for step in (2, 4, 6, 9, 13):
                        s_i = max(1, int(round(step / step_norm)))
                        ry = np.clip(cy + dy * s_i, 0, h2_u - 1)
                        rx = np.clip(cx + dx * s_i, 0, w2_u - 1)
                        blocked |= ink_mask_2x[ry, rx]
                        hit = (~blocked) & valid_fg[ry, rx]
                        if not np.any(hit):
                            continue
                        rk = pal_known_2x[ry[hit], rx[hit]]
                        kl = p_labs[rk] - lab_den_2x[cy[hit], cx[hit]]
                        dr = np.sqrt(kl[:, 0] ** 2 + 4.0 * (kl[:, 1] ** 2 + kl[:, 2] ** 2))
                        imp = dr < best_d[hit]
                        if np.any(imp):
                            h_idx = np.flatnonzero(hit)[imp]
                            best_d[h_idx] = dr[imp]
                            best_k[h_idx] = rk[imp]
                changed = best_k != out[cy, cx]
                out[cy[changed], cx[changed]] = best_k[changed]

    # Cover ALL unfilled ink-slot pixels (including the 1-px rim where Voronoi can otherwise
    # pull bright background/hair into a dark eyelash tip as a white needle).
    deep_hollow = (~has_known_2x) & ink_mask_2x
    if not np.any(deep_hollow):
        return out

    # Rank foreground palette indices by ascending lightness (darker adjacent color wins over bright white)
    # and place background (`-1`) strictly below all foreground colors so ink slots never flood with white/bg.
    BIG_PRIO = np.uint16(65535)
    BG_PRIO = np.uint16(65534)
    if pal_labs is not None and len(pal_labs) > 0:
        l_order = np.argsort(np.array([float(lv[0]) for lv in pal_labs], dtype=np.float32), kind="mergesort")
        pal_to_rank = np.empty(len(pal_labs), dtype=np.uint16)
        pal_to_rank[l_order] = np.arange(len(pal_labs), dtype=np.uint16)
        rank_to_pal = l_order.astype(np.int32)
        prio = np.where(deep_hollow, BIG_PRIO, np.where(out >= 0, pal_to_rank[np.maximum(out, 0)], BG_PRIO))
    else:
        rank_to_pal = None
        prio = np.where(deep_hollow, BIG_PRIO, np.where(out >= 0, out.astype(np.uint16), BG_PRIO))

    k_loc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    min_prio = cv2.erode(prio, k_loc)
    still_unset = deep_hollow & (min_prio == BIG_PRIO)
    if np.any(still_unset):
        min_prio2 = cv2.erode(min_prio, k_loc)
        min_prio = np.where(still_unset, min_prio2, min_prio)

    valid_fg_upd = deep_hollow & (min_prio < BG_PRIO)
    if np.any(valid_fg_upd):
        if rank_to_pal is not None:
            out[valid_fg_upd] = rank_to_pal[min_prio[valid_fg_upd]]
        else:
            out[valid_fg_upd] = min_prio[valid_fg_upd].astype(np.int32)
    return out


def _prune_weak_heatmap_color_seams_2x(
    pal_grid: np.ndarray,
    pal_labs: list[np.ndarray],
    hm_alpha_2x: np.ndarray,
    grad_band_mask_2x: np.ndarray,
    bg_lab: np.ndarray | None = None,
    *,
    island_mask_2x: np.ndarray | None = None,
    ridge_h_2x: np.ndarray | None = None,
    ridge_v_2x: np.ndarray | None = None,
    ink_mask_2x: np.ndarray | None = None,
) -> np.ndarray:
    """Eliminate hallucinated color-block boundaries that protrude outside the neural heatmap band."""
    if len(pal_labs) < 1 or not np.any(pal_grid >= 0):
        return pal_grid

    out = pal_grid.copy()
    hm_f = hm_alpha_2x.astype(np.float32)
    hm_v_dir = hm_f
    hm_h_dir = hm_f
    _ = ridge_v_2x, ridge_h_2x
    hm_max3 = cv2.dilate(hm_f, np.ones((3, 3), np.uint8))

    # Single-pass Region Adjacency Graph (RAG) + Union-Find instead of 8 full-frame relabel/edge-scan passes
    cc_in = (out >= 0).astype(np.int32)
    # Use OpenCV C++ connectedComponents per distinct palette color? No: `out` has small connected components
    # separated by different palette IDs, so sk_label(out + 1, connectivity=1) or fast C++/numpy labeling:
    cc = sk_label(out + 1, connectivity=1)
    cc[out < 0] = 0
    n_reg = int(cc.max())
    if n_reg <= 0:
        return out

    areas = np.bincount(cc.ravel(), minlength=n_reg + 1).astype(np.int64)
    pal_of_reg = np.full(n_reg + 1, -1, dtype=np.int32)
    nz = cc > 0
    pal_of_reg[cc[nz]] = out[nz]

    if island_mask_2x is not None:
        isl_pix_cnt = np.bincount(cc.ravel(), weights=island_mask_2x.astype(np.float32).ravel(), minlength=n_reg + 1).astype(np.float64)
    else:
        isl_pix_cnt = np.zeros(n_reg + 1, dtype=np.float64)
    grad_pix_cnt = np.bincount(cc.ravel(), weights=grad_band_mask_2x.astype(np.float32).ravel(), minlength=n_reg + 1).astype(np.float64)

    # Background contact stats (only needed once if bg_lab is provided)
    bg_tot = np.zeros(n_reg + 1, dtype=np.int64)
    bg_wk = np.zeros(n_reg + 1, dtype=np.int64)
    has_bg_pix = bg_lab is not None and np.any(cc == 0)
    if has_bg_pix:
        for ca_s, cb_s, ha_s, hb_s in (
            (cc[:, :-1], cc[:, 1:], hm_f[:, :-1], hm_f[:, 1:]),
            (cc[:-1, :], cc[1:, :], hm_f[:-1, :], hm_f[1:, :]),
        ):
            m01 = (ca_s > 0) & (cb_s == 0)
            if np.any(m01):
                r_ids = ca_s[m01]
                wk = (np.maximum(ha_s[m01], hb_s[m01]) < 0.72).astype(np.int64)
                np.add.at(bg_tot, r_ids, 1)
                np.add.at(bg_wk, r_ids, wk)
            m10 = (cb_s > 0) & (ca_s == 0)
            if np.any(m10):
                r_ids = cb_s[m10]
                wk = (np.maximum(ha_s[m10], hb_s[m10]) < 0.72).astype(np.int64)
                np.add.at(bg_tot, r_ids, 1)
                np.add.at(bg_wk, r_ids, wk)

    # Build initial RAG edge table ONCE from 4-neighbor transitions
    edge_keys: list[np.ndarray] = []
    edge_weak: list[np.ndarray] = []
    edge_vweak: list[np.ndarray] = []

    ink_guard = cv2.dilate(ink_mask_2x.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0 if ink_mask_2x is not None else None
    ca_h, cb_h = cc[:, :-1], cc[:, 1:]
    df_h = (ca_h != cb_h) & (ca_h > 0) & (cb_h > 0)
    if np.any(df_h):
        u_h = np.minimum(ca_h[df_h], cb_h[df_h]).astype(np.int64)
        v_h = np.maximum(ca_h[df_h], cb_h[df_h]).astype(np.int64)
        hm_h = np.maximum(hm_v_dir[:, :-1][df_h], hm_v_dir[:, 1:][df_h])
        hm3_h = np.maximum(hm_max3[:, :-1][df_h], hm_max3[:, 1:][df_h])
        not_ink_h = ~(ink_guard[:, :-1][df_h] | ink_guard[:, 1:][df_h]) if ink_guard is not None else True
        edge_keys.append((u_h << 32) | v_h)
        edge_weak.append((hm_h < 0.76) & not_ink_h)
        edge_vweak.append((hm3_h < 0.50) & not_ink_h)

    ca_v, cb_v = cc[:-1, :], cc[1:, :]
    df_v = (ca_v != cb_v) & (ca_v > 0) & (cb_v > 0)
    if np.any(df_v):
        u_v = np.minimum(ca_v[df_v], cb_v[df_v]).astype(np.int64)
        v_v = np.maximum(ca_v[df_v], cb_v[df_v]).astype(np.int64)
        hm_v = np.maximum(hm_h_dir[:-1, :][df_v], hm_h_dir[1:, :][df_v])
        hm3_v = np.maximum(hm_max3[:-1, :][df_v], hm_max3[1:, :][df_v])
        not_ink_v = ~(ink_guard[:-1, :][df_v] | ink_guard[1:, :][df_v]) if ink_guard is not None else True
        edge_keys.append((u_v << 32) | v_v)
        edge_weak.append((hm_v < 0.76) & not_ink_v)
        edge_vweak.append((hm3_v < 0.50) & not_ink_v)

    # Initial edge dict: (ra, rb) -> [tot_cnt, weak_cnt, vweak_cnt]
    rag_edges: dict[tuple[int, int], list[int]] = {}
    if edge_keys:
        all_k = np.concatenate(edge_keys)
        all_w = np.concatenate(edge_weak).astype(np.int64)
        all_vw = np.concatenate(edge_vweak).astype(np.int64)
        uniq_k, inv_k, tot_cnt = np.unique(all_k, return_inverse=True, return_counts=True)
        weak_cnt = np.bincount(inv_k, weights=all_w, minlength=len(uniq_k))
        vweak_cnt = np.bincount(inv_k, weights=all_vw, minlength=len(uniq_k))
        for idx_k in range(len(uniq_k)):
            ra = int(uniq_k[idx_k] >> 32)
            rb = int(uniq_k[idx_k] & 0xFFFFFFFF)
            rag_edges[(ra, rb)] = [int(tot_cnt[idx_k]), int(weak_cnt[idx_k]), int(vweak_cnt[idx_k])]

    # Drop background-adjacent weak fragments first (same logic as before, updating RAG)
    dropped = np.zeros(n_reg + 1, dtype=bool)
    if has_bg_pix:
        for rid in range(1, n_reg + 1):
            if isl_pix_cnt[rid] >= 0.45 * max(areas[rid], 1):
                continue
            if bg_wk[rid] >= 4 and areas[rid] < 1600 and bg_wk[rid] >= 0.30 * max(bg_tot[rid], 1):
                de_bg = float(oklab_dist_w(pal_labs[int(pal_of_reg[rid])], bg_lab, chroma_weight=2.0))
                if de_bg <= 0.045:
                    dropped[rid] = True
                    pal_of_reg[rid] = -1

    # Pure-graph Union-Find iterations (up to 8 rounds, zero image scans!)
    parent = np.arange(n_reg + 1, dtype=np.int32)

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    if n_reg > 1 and len(pal_labs) >= 2 and rag_edges:
        for _ in range(8):
            merges: dict[int, tuple[float, float, int]] = {}
            for (ea, eb), (tc, wc, vwc) in rag_edges.items():
                ra, rb = _find(ea), _find(eb)
                if ra == rb or dropped[ra] or dropped[rb]:
                    continue
                if wc < 4 and vwc < 3:
                    continue
                pa, pb = int(pal_of_reg[ra]), int(pal_of_reg[rb])
                if pa < 0 or pb < 0 or pa == pb:
                    continue
                if grad_pix_cnt[ra] >= 0.45 * max(areas[ra], 1) and grad_pix_cnt[rb] >= 0.45 * max(areas[rb], 1):
                    continue
                if isl_pix_cnt[ra] >= 0.45 * max(areas[ra], 1) or isl_pix_cnt[rb] >= 0.45 * max(areas[rb], 1):
                    continue

                w_frac = float(wc) / max(float(tc), 1.0)
                la, lb = pal_labs[pa], pal_labs[pb]
                de_w = float(oklab_dist_w(la, lb, chroma_weight=2.0))
                de_c = float(math.hypot(float(la[1] - lb[1]), float(la[2] - lb[2])))
                de_l = abs(float(la[0] - lb[0]))
                min_a = min(int(areas[ra]), int(areas[rb]))

                if (
                    (de_c >= 0.055 and de_w >= 0.150 and min_a >= 72)
                    or (de_c >= 0.068 and de_w >= 0.175 and min_a >= 24)
                    or (de_l >= 0.115 and min_a >= 48)
                    or (de_l >= 0.200 and min_a >= 14)
                    or (de_w >= 0.145 and min_a >= 64)
                ):
                    continue

                if (
                    (wc >= 6 and w_frac >= 0.45 and de_l < 0.085 and de_w < 0.095 and de_c < 0.036)
                    or (vwc >= 8 and w_frac >= 0.35 and de_c < 0.034 and de_l < 0.075)
                    or (min_a < 320 and w_frac >= 0.35 and de_l < 0.075 and de_w < 0.085)
                ):
                    sm_r, lg_r = (ra, rb) if areas[ra] <= areas[rb] else (rb, ra)
                    score = (float(wc + 2 * vwc), -de_w, lg_r)
                    prev = merges.get(sm_r)
                    if prev is None or (score[0], score[1]) > (prev[0], prev[1]):
                        merges[sm_r] = score

            if not merges:
                break

            # Union merged pairs and collapse RAG edges
            for sm_r, (_, _, lg_r) in merges.items():
                r_sm, r_lg = _find(sm_r), _find(lg_r)
                if r_sm == r_lg:
                    continue
                parent[r_sm] = r_lg
                areas[r_lg] += areas[r_sm]
                isl_pix_cnt[r_lg] += isl_pix_cnt[r_sm]
                grad_pix_cnt[r_lg] += grad_pix_cnt[r_sm]

            new_rag: dict[tuple[int, int], list[int]] = {}
            for (ea, eb), cnts in rag_edges.items():
                ra, rb = _find(ea), _find(eb)
                if ra == rb or dropped[ra] or dropped[rb]:
                    continue
                key = (ra, rb) if ra < rb else (rb, ra)
                acc = new_rag.get(key)
                if acc is None:
                    new_rag[key] = [cnts[0], cnts[1], cnts[2]]
                else:
                    acc[0] += cnts[0]
                    acc[1] += cnts[1]
                    acc[2] += cnts[2]
            rag_edges = new_rag

    final_pal = np.full(n_reg + 1, -1, dtype=np.int32)
    for rid in range(1, n_reg + 1):
        root = _find(rid)
        final_pal[rid] = -1 if dropped[root] else pal_of_reg[root]
    return np.where(cc > 0, final_pal[cc], -1)
