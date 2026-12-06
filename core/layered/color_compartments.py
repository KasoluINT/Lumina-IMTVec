"""Boundary-Stopped Color Denoising, Bevel Refinement, Color Islands & Disjoint Gradient Banding (`core/layered/color_compartments.py`)."""
from __future__ import annotations

import math

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, find_objects
from skimage.measure import label as sk_label
from skimage.segmentation import watershed

from . import oklab_dist_w
from ..cavity_color import srgb_to_oklab


def _denoise_color_with_v4_boundary_2x(
    rgb_1x: np.ndarray,
    v4_bnd_1x: np.ndarray,
    v4_ink_cov_1x: np.ndarray,
    w2: int,
    h2: int,
    sr_2x_override: np.ndarray | None = None,
) -> np.ndarray:
    """Boundary-stopped pre-denoising in OKLab at `1x` before `2x` upsampling."""
    h1, w1 = rgb_1x.shape[:2]
    s_res = max(1.0, min(2.2, math.hypot(float(w1), float(h1)) / 1400.0))
    lab_1x = srgb_to_oklab(rgb_1x).astype(np.float32)
    edge_stop = np.clip(1.0 - np.maximum(v4_bnd_1x, 0.85 * v4_ink_cov_1x) / 0.22, 0.0, 1.0) ** 2

    chroma_1x = np.hypot(lab_1x[:, :, 1], lab_1x[:, :, 2])
    vivid_1x = chroma_1x >= 0.115
    if np.any(vivid_1x) and np.any(~vivid_1x):
        dt_viv_1x = distance_transform_edt(~vivid_1x)
        w_clean = np.where(vivid_1x, 1.0, np.clip((dt_viv_1x - 0.8 * s_res) / (3.4 * s_res), 0.10, 1.0)).astype(np.float32)
    else:
        w_clean = np.ones((h1, w1), dtype=np.float32)

    d_l = int(round(7 * s_res)) | 1
    d_ab = int(round(11 * s_res)) | 1
    l_bil = cv2.bilateralFilter(lab_1x[:, :, 0], d_l, 0.032, 3.2 * s_res)
    a_bil = cv2.bilateralFilter(lab_1x[:, :, 1], d_ab, 0.045, 5.4 * s_res)
    b_bil = cv2.bilateralFilter(lab_1x[:, :, 2], d_ab, 0.045, 5.4 * s_res)

    lab_work = lab_1x.copy()
    lab_work[:, :, 0] = lab_1x[:, :, 0] + edge_stop * (l_bil - lab_1x[:, :, 0])
    lab_work[:, :, 1] = lab_1x[:, :, 1] + edge_stop * (a_bil - lab_1x[:, :, 1])
    lab_work[:, :, 2] = lab_1x[:, :, 2] + edge_stop * (b_bil - lab_1x[:, :, 2])

    sig_c = 2.8 * s_res
    w_cond = (edge_stop * w_clean + 1e-4).astype(np.float32)
    den_w = cv2.GaussianBlur(w_cond, (0, 0), sig_c)
    l_ref = cv2.GaussianBlur(lab_work[:, :, 0] * w_cond, (0, 0), sig_c) / np.maximum(den_w, 1e-4)
    same_tone = np.clip(1.0 - np.abs(lab_work[:, :, 0] - l_ref) / 0.058, 0.0, 1.0) * edge_stop
    for ch in (1, 2):
        ch_sm = cv2.GaussianBlur(lab_work[:, :, ch] * w_cond, (0, 0), sig_c) / np.maximum(den_w, 1e-4)
        lab_work[:, :, ch] = lab_work[:, :, ch] + same_tone * (ch_sm - lab_work[:, :, ch])

    lab_2x = cv2.resize(lab_work, (w2, h2), interpolation=cv2.INTER_CUBIC)
    if sr_2x_override is not None:
        lab_sr_2x = srgb_to_oklab(sr_2x_override).astype(np.float32)
        lab_2x[:, :, 0] = 0.92 * lab_sr_2x[:, :, 0] + 0.08 * lab_2x[:, :, 0]
        edge_2x = cv2.resize(1.0 - edge_stop, (w2, h2), interpolation=cv2.INTER_LINEAR)
        w_sr_c = np.clip(0.45 + 0.55 * edge_2x, 0.0, 1.0)
        lab_2x[:, :, 1] = w_sr_c * lab_sr_2x[:, :, 1] + (1.0 - w_sr_c) * lab_2x[:, :, 1]
        lab_2x[:, :, 2] = w_sr_c * lab_sr_2x[:, :, 2] + (1.0 - w_sr_c) * lab_2x[:, :, 2]
        for ch in range(3):
            lab_2x[:, :, ch] = cv2.bilateralFilter(lab_2x[:, :, ch], 3, 0.020, 1.0)
    else:
        for ch in range(3):
            lab_2x[:, :, ch] = cv2.bilateralFilter(lab_2x[:, :, ch], 5, 0.028, 1.6)
    return lab_2x.astype(np.float32)


def _refine_cel_bevel_tips_2x(
    fill_labels: np.ndarray,
    sr_2x: np.ndarray,
    lab_den_2x: np.ndarray,
    sealed_fence_2x: np.ndarray,
    dt_from_ink_2x: np.ndarray,
    alpha_srgb_2x: np.ndarray,
    ink_anchor_rgb: np.ndarray,
    grad_E: np.ndarray,
) -> np.ndarray:
    """Refine sharp cel-bevel boundaries right into acute ink-bounded tips and sharp interior V-noses."""
    n_comp = int(fill_labels.max())
    if n_comp <= 1:
        return fill_labels

    objs = find_objects(fill_labels)
    comp_labs = np.zeros((n_comp + 1, 3), dtype=np.float32)
    comp_areas = np.bincount(fill_labels.ravel(), minlength=n_comp + 1)
    valid_c = np.zeros(n_comp + 1, dtype=bool)
    for cid in range(1, n_comp + 1):
        if comp_areas[cid] < 20:
            continue
        sl = objs[cid - 1]
        if sl is None:
            continue
        m_sub = fill_labels[sl] == cid
        dt_sub = cv2.distanceTransform(m_sub.astype(np.uint8), cv2.DIST_L2, 5)
        core = m_sub & (dt_sub >= 2.0) & (dt_from_ink_2x[sl] >= 4.0)
        pts = lab_den_2x[sl][core] if int(core.sum()) >= 12 else lab_den_2x[sl][m_sub]
        if len(pts) > 8192:
            pts = pts[:: max(1, len(pts) // 8192)]
        comp_labs[cid] = np.median(pts, axis=0).astype(np.float32)
        valid_c[cid] = True

    pairs_list: list[np.ndarray] = []
    for dh, dw in ((0, 1), (1, 0)):
        a = fill_labels[:-1 if dh else None, :-1 if dw else None]
        b = fill_labels[1 if dh else 0 :, 1 if dw else 0 :]
        diff = (a != b) & (a > 0) & (b > 0)
        if np.any(diff):
            pa, pb = a[diff], b[diff]
            lo, hi = np.minimum(pa, pb), np.maximum(pa, pb)
            pairs_list.append((lo.astype(np.int64) << 32) | hi.astype(np.int64))
    if not pairs_list:
        return fill_labels

    all_edges = np.unique(np.concatenate(pairs_list))
    ea = (all_edges >> 32).astype(np.int32)
    eb = (all_edges & 0xFFFFFFFF).astype(np.int32)

    bevel_pairs: list[tuple[int, int]] = []
    for u, v in zip(ea.tolist(), eb.tolist()):
        if not (valid_c[u] and valid_c[v]):
            continue
        de = float(oklab_dist_w(comp_labs[u], comp_labs[v], chroma_weight=2.0))
        if de >= 0.052:
            bevel_pairs.append((u, v))
    if not bevel_pairs:
        return fill_labels

    out = fill_labels.copy()
    h2, w2 = out.shape
    near_ink = (~sealed_fence_2x) & (dt_from_ink_2x <= 4.5)
    lab_ref = lab_den_2x.copy()
    if np.any(near_ink):
        w_unmix = np.clip((4.5 - dt_from_ink_2x[near_ink]) / 3.2, 0.0, 1.0)
        a_est = np.clip(alpha_srgb_2x[near_ink] * 0.88, 0.0, 0.72) * w_unmix
        ink_f = ink_anchor_rgb.astype(np.float32)[None, :]
        obs_f = sr_2x[near_ink].astype(np.float32)
        clean_rgb = np.clip((obs_f - a_est[:, None] * ink_f) / np.maximum(1.0 - a_est[:, None], 0.28), 0.0, 255.0).astype(np.uint8)
        unmix_lab = srgb_to_oklab(clean_rgb[:, None, :])[:, 0, :].astype(np.float32)
        blend_u = (w_unmix * 0.85)[:, None]
        lab_ref[near_ink] = blend_u * unmix_lab + (1.0 - blend_u) * lab_den_2x[near_ink]

    k_seam = np.ones((3, 3), np.uint8)
    k_tip_zone = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (49, 49))
    k_nose_zone = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))

    for u, v in bevel_pairs:
        slu, slv = objs[u - 1], objs[v - 1]
        if slu is None or slv is None:
            continue
        y0 = max(0, min(slu[0].start, slv[0].start) - 4)
        y1 = min(h2, max(slu[0].stop, slv[0].stop) + 4)
        x0 = max(0, min(slu[1].start, slv[1].start) - 4)
        x1 = min(w2, max(slu[1].stop, slv[1].stop) + 4)

        sub = out[y0:y1, x0:x1]
        mu = sub == u
        mv = sub == v
        if not (np.any(mu) and np.any(mv)):
            continue
        seam = (cv2.dilate(mu.astype(np.uint8), k_seam) > 0) & mv
        if int(seam.sum()) < 3:
            continue
        if float(np.percentile(grad_E[y0:y1, x0:x1][seam], 75)) < 0.020:
            continue

        dt_ink_sub = dt_from_ink_2x[y0:y1, x0:x1]
        muv = mu | mv
        near_seam_tip = (cv2.dilate(seam.astype(np.uint8), k_tip_zone) > 0) & (dt_ink_sub <= 9.5)
        near_seam_nose = cv2.dilate(seam.astype(np.uint8), k_nose_zone) > 0
        contest = muv & (near_seam_tip | near_seam_nose)
        if not np.any(contest):
            continue

        lab_sub = lab_ref[y0:y1, x0:x1]
        du = oklab_dist_w(lab_sub, comp_labs[u], chroma_weight=2.0)
        dv = oklab_dist_w(lab_sub, comp_labs[v], chroma_weight=2.0)
        aff = (dv - du).astype(np.float32)

        m_f = muv.astype(np.float32)
        w_sm = cv2.GaussianBlur(m_f, (3, 3), 0.42)
        aff_sm = cv2.GaussianBlur(aff * m_f, (3, 3), 0.42) / np.maximum(w_sm, 1e-4)

        new_u = np.where(contest, aff_sm >= 0.0, mu)
        new_v = muv & (~new_u)
        if not (np.any(new_u) and np.any(new_v)):
            continue

        for flag_u, target_m in ((True, new_u), (False, new_v)):
            cc = sk_label(target_m, connectivity=1)
            n_cc = int(cc.max())
            if n_cc > 1:
                areas_cc = np.bincount(cc.ravel())
                areas_cc[0] = 0
                best_k = int(np.argmax(areas_cc))
                drop_m = target_m & (areas_cc[cc] < 8) & (cc != best_k)
                if np.any(drop_m):
                    if flag_u:
                        new_u = new_u & (~drop_m)
                        new_v = muv & (~new_u)
                    else:
                        new_v = new_v & (~drop_m)
                        new_u = muv & (~new_v)

        sub[new_u] = u
        sub[new_v] = v

    return out


def _split_localized_color_islands_2x(
    fill_labels: np.ndarray,
    lab_2x: np.ndarray,
    elev: np.ndarray,
    dt_from_ink_2x: np.ndarray,
    bg_lab_l: float = 1.0,
    dt_from_vivid_2x: np.ndarray | None = None,
) -> tuple[np.ndarray, int, set[int]]:
    """Carve out localized chroma/value islands inside macro fill compartments."""
    n_macro = int(fill_labels.max())
    if n_macro <= 0:
        return fill_labels, 0, set()

    out = fill_labels.copy()
    f_areas = np.bincount(out.ravel(), minlength=n_macro + 1)
    objs = find_objects(out)
    next_id = n_macro + 1
    added = 0
    island_cids: set[int] = set()
    k3 = np.ones((3, 3), np.uint8)

    for cid in range(1, n_macro + 1):
        area_2x = int(f_areas[cid])
        if area_2x < 160:
            continue
        sl = objs[cid - 1]
        if sl is None:
            continue

        mask_sub = out[sl] == cid
        lab_sub = lab_2x[sl]
        dt_ink_sub = dt_from_ink_2x[sl]
        dt_viv_sub = dt_from_vivid_2x[sl] if dt_from_vivid_2x is not None else None
        dt_sub = cv2.distanceTransform(mask_sub.astype(np.uint8), cv2.DIST_L2, 5)
        core_m = mask_sub & (dt_sub >= 2.4) & (dt_ink_sub >= 4.2)
        if dt_viv_sub is not None and float(np.hypot(np.median(lab_sub[mask_sub, 1]), np.median(lab_sub[mask_sub, 2]))) < 0.105:
            core_clean_v = core_m & (dt_viv_sub >= 7.0)
            if int(core_clean_v.sum()) >= 24:
                core_m = core_clean_v
        pts_ref = lab_sub[core_m] if int(core_m.sum()) >= 24 else lab_sub[mask_sub]
        if len(pts_ref) > 16384:
            pts_ref = pts_ref[:: max(1, len(pts_ref) // 16384)]
        med_lab = np.median(pts_ref, axis=0).astype(np.float32)
        med_chroma = float(math.hypot(float(med_lab[1]), float(med_lab[2])))

        diff = lab_sub - med_lab[None, None, :]
        d_c_raw = np.hypot(diff[:, :, 1], diff[:, :, 2])
        d_raw = np.sqrt(diff[:, :, 0] ** 2 + (2.2 * diff[:, :, 1]) ** 2 + (2.2 * diff[:, :, 2]) ** 2)
        away_ink = mask_sub & (dt_ink_sub >= 4.2)
        if not np.any(away_ink) or float(d_raw[away_ink].max()) < 0.062:
            continue

        m_f = mask_sub.astype(np.float32)
        w3 = cv2.GaussianBlur(m_f, (3, 3), 0.8)
        d_w = cv2.GaussianBlur(d_raw * m_f, (3, 3), 0.8) / np.maximum(w3, 1e-4)
        d_c = cv2.GaussianBlur(d_c_raw * m_f, (3, 3), 0.8) / np.maximum(w3, 1e-4)

        cand = away_ink & ((d_w >= 0.078) | ((d_w >= 0.062) & (d_c >= 0.028)))
        if not np.any(cand):
            continue

        o_cc = sk_label(cand, connectivity=2)
        n_occ = int(o_cc.max())
        if n_occ == 0:
            continue
        o_areas = np.bincount(o_cc.ravel(), minlength=n_occ + 1)
        o_objs = find_objects(o_cc)

        valid_ids: list[int] = []
        for oid in range(1, n_occ + 1):
            ao = int(o_areas[oid])
            if ao < 32 or ao > int(0.45 * area_2x):
                continue
            osl = o_objs[oid - 1]
            if osl is None:
                continue
            om = o_cc[osl] == oid
            dt_om = cv2.distanceTransform(om.astype(np.uint8), cv2.DIST_L2, 5)
            if float(dt_om.max()) < 2.4 or float(dt_sub[osl][om].max()) < 3.0:
                continue
            p75_w = float(np.percentile(d_w[osl][om], 75))
            p75_c = float(np.percentile(d_c[osl][om], 75))
            if float(np.median(dt_ink_sub[osl][om])) < 5.4 and p75_w < 0.115:
                continue
            if dt_viv_sub is not None and med_chroma < 0.105:
                if float(np.median(dt_viv_sub[osl][om])) <= 11.5 and abs(float(np.median(lab_sub[osl][om, 0]) - med_lab[0])) < 0.075 and p75_w < 0.145:
                    continue
            if med_chroma >= 0.105 and float(np.median(dt_ink_sub[osl][om])) < 7.5 and p75_w < 0.135:
                continue
            if bg_lab_l < 0.35 and float(med_lab[0]) > 0.78 and p75_w < 0.110:
                continue
            if p75_w < 0.082 and not (p75_w >= 0.066 and p75_c >= 0.030):
                continue
            valid_ids.append(oid)

        if not valid_ids:
            continue

        vmap = np.zeros(n_occ + 1, dtype=np.int32)
        for idx_v, oid in enumerate(valid_ids, start=2):
            vmap[oid] = idx_v
        seeds = vmap[o_cc]
        near_is = cv2.dilate((seeds > 0).astype(np.uint8), k3) > 0
        bg_seed = mask_sub & (d_w <= 0.018) & (~near_is)
        if not np.any(bg_seed):
            bg_seed = mask_sub & (d_w <= 0.025) & (~near_is)
        if not np.any(bg_seed):
            continue

        markers = np.where(seeds > 0, seeds, np.where(bg_seed, 1, 0)).astype(np.int32)
        gx_d = cv2.Sobel(d_w, cv2.CV_32F, 1, 0, ksize=3) / 8.0
        gy_d = cv2.Sobel(d_w, cv2.CV_32F, 0, 1, ksize=3) / 8.0
        elev_loc = (elev[sl] + 0.38 * np.hypot(gx_d, gy_d)).astype(np.float32)
        ws_loc = watershed(elev_loc, markers=markers, mask=mask_sub, watershed_line=False)

        for idx_v in range(2, len(valid_ids) + 2):
            im = mask_sub & (ws_loc == idx_v)
            if int(im.sum()) >= 18:
                out[sl][im] = next_id
                island_cids.add(next_id)
                next_id += 1
                added += 1

    return out, added, island_cids


def _band_gradients_disjoint_2x(
    fill_labels: np.ndarray,
    lab_den_2x: np.ndarray,
    dt_from_ink_2x: np.ndarray,
    is_bg_comp: np.ndarray,
    bg_lab_l: float = 1.0,
) -> tuple[np.ndarray, int, set[int]]:
    """Partition genuine smooth gradient compartments in-place into strictly disjoint tonal bands."""
    n_init = int(fill_labels.max())
    if n_init <= 0:
        return fill_labels, 0, set()

    out = fill_labels.copy()
    objs = find_objects(out)
    next_id = n_init + 1
    added_bands = 0
    grad_cids: set[int] = set()

    for cid in range(1, n_init + 1):
        if cid < len(is_bg_comp) and is_bg_comp[cid]:
            continue
        sl = objs[cid - 1]
        if sl is None:
            continue
        mask_sub = out[sl] == cid
        area_2x = int(mask_sub.sum())
        if area_2x < 520:
            continue

        dt_sub = cv2.distanceTransform(mask_sub.astype(np.uint8), cv2.DIST_L2, 5)
        max_r = float(dt_sub.max())
        if max_r < 7.6:
            continue

        dt_ink_sub = dt_from_ink_2x[sl]
        inner = mask_sub & (dt_sub >= 2.8) & (dt_ink_sub >= 4.4)
        if int(inner.sum()) < 180:
            continue

        lab_sub = lab_den_2x[sl]
        pts_in = lab_sub[inner]
        base_med = np.median(pts_in, axis=0).astype(np.float32)

        pts_w = np.column_stack([pts_in[:, 0], 2.0 * pts_in[:, 1], 2.0 * pts_in[:, 2]])
        p95 = np.percentile(pts_w, 95, axis=0)
        p05 = np.percentile(pts_w, 5, axis=0)
        span_w = float(np.linalg.norm(p95 - p05))

        mean_l = float(base_med[0])
        mean_c = float(math.hypot(float(base_med[1]), float(base_med[2])))
        pale_on_dark_bg = (bg_lab_l < 0.35) and (mean_l > 0.78) and (mean_c < 0.08)

        is_pale_blush = (
            (not pale_on_dark_bg)
            and area_2x >= 2400
            and mean_l > 0.83
            and float(np.percentile(pts_in[:, 1], 98) - np.percentile(pts_in[:, 1], 8)) > 0.014
        )
        if span_w < 0.050 and not is_pale_blush:
            continue

        sigma_g = max(4.5, min(16.0, max_r * 0.25))
        m_f = mask_sub.astype(np.float32)
        w_sm = cv2.GaussianBlur(m_f, (0, 0), sigma_g)
        lab_sm = np.zeros_like(lab_sub)
        for ch in range(3):
            lab_sm[:, :, ch] = cv2.GaussianBlur(lab_sub[:, :, ch] * m_f, (0, 0), sigma_g) / np.maximum(w_sm, 1e-4)

        pts_sm = lab_sm[inner]
        pts_sm_w = np.column_stack([pts_sm[:, 0], 2.0 * pts_sm[:, 1], 2.0 * pts_sm[:, 2]])
        mean_w = pts_sm_w.mean(axis=0)
        centered = pts_sm_w - mean_w
        _, eigvecs = np.linalg.eigh((centered.T @ centered) / max(1, len(centered)))
        axis1 = eigvecs[:, -1]

        raw_proj = (pts_w - pts_w.mean(axis=0)) @ axis1
        rq_lo, rq_hi = np.percentile(raw_proj, [4, 96])
        if rq_hi - rq_lo > 1e-4 and not is_pale_blush:
            u_raw = np.clip((raw_proj - rq_lo) / (rq_hi - rq_lo), 0.0, 1.0)
            mid_frac = float(np.mean((u_raw >= 0.28) & (u_raw <= 0.72)))
            end_frac = float(np.mean((u_raw <= 0.20) | (u_raw >= 0.80)))
            if mid_frac < 0.21 and end_frac > 0.56 and area_2x < 6500:
                continue

        proj_in = centered @ axis1
        p_lo, p_hi = np.percentile(proj_in, [2, 98])
        p_span = float(p_hi - p_lo)
        if p_span < 0.028 and not is_pale_blush:
            continue

        is_skin_or_eye = (mean_l > 0.72 and mean_c < 0.11) or mean_c >= 0.085
        err_budget = 0.016 if is_skin_or_eye else 0.022
        if (not is_pale_blush) and float(np.percentile(np.abs(proj_in), 90)) <= 0.018:
            continue

        t_in = np.clip((proj_in - p_lo) / max(p_span, 1e-5), 0.0, 0.9999)
        n_bands = 5
        for k_try in range(2, 6):
            b_idx = np.floor(t_in * k_try).astype(np.int32)
            cnt_b = np.bincount(b_idx, minlength=k_try).astype(np.float64)
            sum_b = np.bincount(b_idx, weights=proj_in, minlength=k_try)
            mu_b = np.where(cnt_b > 0, sum_b / np.maximum(cnt_b, 1.0), 0.0)
            p90_err = float(np.percentile(np.abs(proj_in - mu_b[b_idx]), 90))
            if p90_err <= err_budget:
                n_bands = k_try
                break

        lab_all_w = np.stack([lab_sm[:, :, 0], 2.0 * lab_sm[:, :, 1], 2.0 * lab_sm[:, :, 2]], axis=-1)
        proj_all = (lab_all_w - mean_w) @ axis1
        t_norm = np.clip((proj_all - p_lo) / max(p_span, 1e-5), 0.0, 0.9999)
        band_raw = np.floor(t_norm * n_bands).astype(np.int32)

        k_mbo = int(max(5, round(sigma_g * 0.85)) | 1)
        probs = np.zeros((n_bands, mask_sub.shape[0], mask_sub.shape[1]), dtype=np.float32)
        for bi in range(n_bands):
            ind = ((band_raw == bi) & mask_sub).astype(np.float32)
            probs[bi] = cv2.GaussianBlur(ind, (k_mbo, k_mbo), sigma_g * 0.45) / np.maximum(w_sm, 1e-4)
        band_sm = np.argmax(probs, axis=0).astype(np.int32)

        valid_raw: list[int] = []
        raw_labs: dict[int, np.ndarray] = {}
        for bi in range(n_bands):
            bm_tot = mask_sub & (band_sm == bi)
            if int(bm_tot.sum()) < 48:
                continue
            bm_in = inner & (band_sm == bi)
            samp = bm_in if int(bm_in.sum()) >= 20 else bm_tot
            raw_labs[bi] = np.median(lab_sub[samp], axis=0).astype(np.float32)
            valid_raw.append(bi)

        if len(valid_raw) < 2:
            continue

        min_band_de = 0.048 if pale_on_dark_bg else 0.024
        merged_groups: list[list[int]] = [[valid_raw[0]]]
        last_lab = raw_labs[valid_raw[0]]
        for bi in valid_raw[1:]:
            if float(oklab_dist_w(raw_labs[bi], last_lab, chroma_weight=2.0)) < min_band_de:
                merged_groups[-1].append(bi)
            else:
                merged_groups.append([bi])
                last_lab = raw_labs[bi]

        if len(merged_groups) < 2:
            continue

        lut = np.zeros(n_bands, dtype=np.int32)
        raw_to_grp: dict[int, int] = {}
        for g_idx, grp in enumerate(merged_groups):
            for bi in grp:
                raw_to_grp[bi] = g_idx
        for bi in range(n_bands):
            if bi in raw_to_grp:
                lut[bi] = raw_to_grp[bi]
            else:
                nearest_bi = min(valid_raw, key=lambda v: abs(v - bi))
                lut[bi] = raw_to_grp[nearest_bi]

        b_map = lut[band_sm]

        cc_sub = sk_label(np.where(mask_sub, b_map + 1, 0), connectivity=1)
        if int(cc_sub.max()) > 0:
            cc_areas = np.bincount(cc_sub.ravel())
            keep_pix = mask_sub & (cc_areas[cc_sub] >= 56)
            if np.any(keep_pix) and np.any(mask_sub & (~keep_pix)):
                _, (vy_b, vx_b) = distance_transform_edt(~keep_pix, return_indices=True)
                b_map = b_map[vy_b, vx_b]

        present_grps = [g for g in range(len(merged_groups)) if int(np.sum(mask_sub & (b_map == g))) >= 56]
        if len(present_grps) < 2:
            continue

        for g in range(len(merged_groups)):
            if g not in present_grps:
                nearest_g = min(present_grps, key=lambda pg: abs(pg - g))
                b_map = np.where(b_map == g, nearest_g, b_map)

        grad_cids.add(cid)
        for g in present_grps[1:]:
            gm = mask_sub & (b_map == g)
            if int(gm.sum()) >= 48:
                out[sl][gm] = next_id
                grad_cids.add(next_id)
                next_id += 1
                added_bands += 1

    return out, added_bands, grad_cids
