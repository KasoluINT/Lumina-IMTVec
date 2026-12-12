"""Pure Flare-Adapted CIEDE2000 Spatial-CSF JND Active Face Merger & Optical AA Cleaner.

Replaces area-based Rate-Distortion deletion (F2) and global 128-color compression (F3) with
perceptual viewing-distance active color merging in clean, readable Python:
  1. Viewing-distance JND (`jnd_base`, IEC ambient screen flare `y_flare = 0.025`, CIEDE2000):
     merges adjacent faces whose perceptual color difference is invisible at normal viewing distance.
  2. Spatial-CSF small-area threshold (`tau(area) = jnd_base * (1 + c_eff / sqrt(area))`):
     cleans sub-pixel edge crumbs while strictly protecting V4-confirmed dark lines AND pale
     tapering hairline tips (`c_eff = 0.0` whenever a darker face sits on a V4 ridge or boundary!).
  3. Along-ridge stroke continuity: when two touching faces are BOTH thin V4 ink ridges, allows
     slightly wider along-stroke tonal unification so tapering diagonal hairlines stay smooth and
     continuous instead of fragmenting into dozens of mid-stroke T-junction beads.
  4. Pure optical colinear 1-px AA-sliver split: removes strictly colinear 1-2 px AA transition
     dots between two larger faces with zero shape loss.
"""
from __future__ import annotations

import math
import numpy as np

from .jnd_color import ciede2000_pairs, ciede2000_scalar, rgb_to_flare_cielab, rgb_to_flare_cielab_scalar


def extract_rag_edges(cc: np.ndarray, n_reg: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized 4-connected Region-Adjacency Graph (RAG) edge list & per-region perimeter."""
    dh = cc[:-1, :] != cc[1:, :]
    ra_h, rb_h = cc[:-1, :][dh], cc[1:, :][dh]
    dv = cc[:, :-1] != cc[:, 1:]
    ra_v, rb_v = cc[:, :-1][dv], cc[:, 1:][dv]
    ra = np.concatenate([ra_h, ra_v]).astype(np.int64)
    rb = np.concatenate([rb_h, rb_v]).astype(np.int64)
    if len(ra) == 0:
        z = np.empty(0, dtype=np.int32)
        return z, z, z, np.zeros(n_reg, dtype=np.int32)

    lo = np.minimum(ra, rb)
    hi = np.maximum(ra, rb)
    keys = (lo << 32) | hi
    uk, w_cnt = np.unique(keys, return_counts=True)
    ea = (uk >> 32).astype(np.int32)
    eb = (uk & 0xFFFFFFFF).astype(np.int32)
    ew = w_cnt.astype(np.int32)
    perim = np.bincount(ea, weights=ew, minlength=n_reg).astype(np.int32)
    perim += np.bincount(eb, weights=ew, minlength=n_reg).astype(np.int32)
    return ea, eb, ew, perim


def jnd_active_merge_2x(
    face_id: np.ndarray,
    sr_clean_u8: np.ndarray,
    ic_2x: np.ndarray | None,
    n_faces: int,
    *,
    bnd_2x: np.ndarray | None = None,
    jnd_base: float = 3.2,
    csf_small_gain: float = 8.0,
    y_flare: float = 0.025,
    span_mult: float = 1.45,
    ridge_jnd_mult: float = 1.65,
    ridge_span_mult: float = 2.30,
    n_iters: int = 8,
) -> tuple[np.ndarray, int]:
    """Greedy Spatial-CSF CIEDE2000 JND active face merger with V4 hairline & gradient-span guards."""
    if n_faces <= 1:
        return face_id, n_faces

    h2, w2 = face_id.shape
    cur_fid = face_id.copy()
    cur_n = int(n_faces)
    rgb_flat = sr_clean_u8.reshape(-1, 3).astype(np.float64)
    ic_flat = ic_2x.ravel().astype(np.float64) if ic_2x is not None else None
    bnd_flat = bnd_2x.ravel().astype(np.float64) if bnd_2x is not None else None

    jnd_b = float(jnd_base)
    csf_g = float(csf_small_gain)
    yf = float(y_flare)
    max_span = jnd_b * float(span_mult)
    ridge_thr = jnd_b * float(ridge_jnd_mult)
    ridge_span = jnd_b * float(ridge_span_mult)
    max_possible_jnd = max(jnd_b * (1.0 + csf_g), ridge_thr)
    sqrt = math.sqrt

    for _ in range(int(n_iters)):
        if cur_n < 2:
            break
        fl = cur_fid.ravel()
        area = np.bincount(fl, minlength=cur_n).astype(np.int64)
        sum_r = np.bincount(fl, weights=rgb_flat[:, 0], minlength=cur_n)
        sum_g = np.bincount(fl, weights=rgb_flat[:, 1], minlength=cur_n)
        sum_b = np.bincount(fl, weights=rgb_flat[:, 2], minlength=cur_n)
        sum_ic = np.bincount(fl, weights=ic_flat, minlength=cur_n) if ic_flat is not None else np.zeros(cur_n)
        sum_bnd = np.bincount(fl, weights=bnd_flat, minlength=cur_n) if bnd_flat is not None else np.zeros(cur_n)

        inv_a = 1.0 / np.maximum(area.astype(np.float64), 1.0)
        mean_rgb = np.stack([sum_r * inv_a, sum_g * inv_a, sum_b * inv_a], axis=1)
        c_lab_np = rgb_to_flare_cielab(mean_rgb, y_flare=yf)

        ea, eb, ew, _ = extract_rag_edges(cur_fid, cur_n)
        if len(ea) == 0:
            break

        # Minimum lightness L among each face's 8-connected touching neighbors (including diagonals!):
        # distinguishes a true standalone pale hairline tip from a 1-3 px corner AA/bicubic bleed
        # touching a thick black outline diagonally.
        min_nb_L_arr = np.full(cur_n, 1e9, dtype=np.float32)
        np.minimum.at(min_nb_L_arr, ea, c_lab_np[eb, 0])
        np.minimum.at(min_nb_L_arr, eb, c_lab_np[ea, 0])
        for dy_d, dx_d in ((1, 1), (1, -1)):
            if dy_d < h2 and abs(dx_d) < w2:
                if dx_d > 0:
                    f_a, f_b = cur_fid[:-1, :-1], cur_fid[1:, 1:]
                else:
                    f_a, f_b = cur_fid[:-1, 1:], cur_fid[1:, :-1]
                diff_d = f_a != f_b
                if np.any(diff_d):
                    da_d, db_d = f_a[diff_d], f_b[diff_d]
                    np.minimum.at(min_nb_L_arr, da_d, c_lab_np[db_d, 0])
                    np.minimum.at(min_nb_L_arr, db_d, c_lab_np[da_d, 0])
        min_nb_L = min_nb_L_arr.tolist()

        de_all = ciede2000_pairs(c_lab_np[ea], c_lab_np[eb])
        keep = de_all <= max_possible_jnd
        if not np.any(keep):
            break
        ea_k, eb_k, ew_k, de_k = ea[keep], eb[keep], ew[keep], de_all[keep]
        order = np.lexsort((-ew_k, de_k))

        # Python lists give ~10x faster scalar access inside the greedy Union-Find pass
        a_l = area.tolist()
        sr_l, sg_l, sb_l = sum_r.tolist(), sum_g.tolist(), sum_b.tolist()
        sic_l = sum_ic.tolist()
        sbnd_l = sum_bnd.tolist()
        mic_l = (sum_ic * inv_a).tolist()
        mbnd_l = (sum_bnd * inv_a).tolist()
        cL = c_lab_np[:, 0].tolist()
        ca = c_lab_np[:, 1].tolist()
        cb = c_lab_np[:, 2].tolist()
        minL, mina, minb = cL[:], ca[:], cb[:]
        maxL, maxa, maxb = cL[:], ca[:], cb[:]
        dirty = [False] * cur_n
        par = list(range(cur_n))

        merged_any = False
        ea_ord = ea_k[order].tolist()
        eb_ord = eb_k[order].tolist()
        de_ord = de_k[order].tolist()

        for a0, b0, de0 in zip(ea_ord, eb_ord, de_ord):
            ra = a0
            while par[ra] != ra:
                par[ra] = par[par[ra]]
                ra = par[ra]
            rb = b0
            while par[rb] != rb:
                par[rb] = par[par[rb]]
                rb = par[rb]
            if ra == rb:
                continue

            sm, lg = (ra, rb) if a_l[ra] <= a_l[rb] else (rb, ra)
            d_now = ciede2000_scalar(cL[ra], ca[ra], cb[ra], cL[rb], ca[rb], cb[rb]) if (dirty[ra] or dirty[rb]) else de0

            # Rule A: Are BOTH faces consecutive segments along the same V4 ink stroke?
            both_ridges = (mic_l[ra] >= 0.22) and (mic_l[rb] >= 0.22)

            if both_ridges:
                # Smooth tonal unification along a tapering stroke (cuts mid-stroke T-junction zippers!)
                thr = max(ridge_thr, jnd_b * (1.0 + 0.5 * csf_g / sqrt(float(a_l[sm] if a_l[sm] > 1 else 1))))
                span_cap = ridge_span
            else:
                # Rule B: Protect BOTH strong dark ink ridges AND true local-dark pale tapering hairline tips!
                # - Require `area >= 4` (>= 1 px^2 @ 1x) so 1-2 px corner bleeds (`#eaeaeb` on `#ffffff`)
                #   are NEVER mistaken for standalone strokes, while dark 1-2 px ink tips still survive
                #   naturally because their ΔE00 (50-80 JND) far exceeds Spatial-CSF threshold (~28 JND).
                # - Require `min_nb_L >= cL - 5.0` across all 8-connected neighbors so gray AA side-crusts
                #   clinging orthogonally or diagonally to a much darker black outline merge cleanly!
                is_local_dark = (a_l[sm] >= 4) and (min_nb_L[sm] >= (cL[sm] - 5.0))
                is_strong_ridge = is_local_dark and (mic_l[sm] >= 0.28) and (mic_l[sm] > mic_l[lg] + 0.10)
                is_pale_hair_tip = (
                    (bnd_flat is not None)
                    and is_local_dark
                    and (mic_l[sm] >= 0.12)
                    and (mbnd_l[sm] >= 0.42)
                    and (mbnd_l[sm] > mbnd_l[lg] + 0.18)
                )
                is_dark_stroke_into_bg = (is_strong_ridge or is_pale_hair_tip) and (cL[sm] < cL[lg] - 1.5)
                c_eff = 0.0 if is_dark_stroke_into_bg else csf_g
                thr = jnd_b * (1.0 + c_eff / sqrt(float(a_l[sm] if a_l[sm] > 1 else 1)))
                span_cap = max_span

            if d_now > thr:
                continue

            n_minL = minL[ra] if minL[ra] < minL[rb] else minL[rb]
            n_mina = mina[ra] if mina[ra] < mina[rb] else mina[rb]
            n_minb = minb[ra] if minb[ra] < minb[rb] else minb[rb]
            n_maxL = maxL[ra] if maxL[ra] > maxL[rb] else maxL[rb]
            n_maxa = maxa[ra] if maxa[ra] > maxa[rb] else maxa[rb]
            n_maxb = maxb[ra] if maxb[ra] > maxb[rb] else maxb[rb]

            if a_l[sm] >= 8:
                if ciede2000_scalar(n_minL, n_mina, n_minb, n_maxL, n_maxa, n_maxb) > span_cap:
                    continue

            # Merge sm -> lg and refresh exact mean color + V4 stats
            par[sm] = lg
            a_sm = a_l[sm]
            a_lg = a_l[lg] + a_sm
            a_l[lg] = a_lg
            sr_l[lg] += sr_l[sm]
            sg_l[lg] += sg_l[sm]
            sb_l[lg] += sb_l[sm]
            sic_l[lg] += sic_l[sm]
            sbnd_l[lg] += sbnd_l[sm]
            inv = 1.0 / float(a_lg)
            cL[lg], ca[lg], cb[lg] = rgb_to_flare_cielab_scalar(sr_l[lg] * inv, sg_l[lg] * inv, sb_l[lg] * inv, yf)
            mic_l[lg] = sic_l[lg] * inv
            mbnd_l[lg] = sbnd_l[lg] * inv
            if min_nb_L[sm] < min_nb_L[lg]:
                min_nb_L[lg] = min_nb_L[sm]
            dirty[lg] = True
            if a_sm >= 8:
                minL[lg], mina[lg], minb[lg] = n_minL, n_mina, n_minb
                maxL[lg], maxa[lg], maxb[lg] = n_maxL, n_maxa, n_maxb
            merged_any = True

        if not merged_any:
            break

        roots = np.empty(cur_n, dtype=np.int32)
        for f in range(cur_n):
            r = f
            while par[r] != r:
                par[r] = par[par[r]]
                r = par[r]
            roots[f] = r
        uniq_r, inv_r = np.unique(roots, return_inverse=True)
        cur_fid = inv_r[cur_fid].reshape(h2, w2).astype(np.int32)
        cur_n = len(uniq_r)

    return cur_fid, cur_n


def collapse_colinear_aa_faces_2x(
    cur_fid: np.ndarray,
    n_f: int,
    sr_clean: np.ndarray,
    sr_srgb: np.ndarray,
    ic_2x: np.ndarray | None,
    *,
    max_passes: int = 3,
) -> tuple[np.ndarray, int]:
    """Pure optical AA transition cleaner: splits ONLY thin faces whose color is a strict convex
    linear blend of their two bordering larger faces (`0.05 < alpha < 0.95`, `perp2 <= 0.020 * v2`,
    `0.045 * v2` for 1-2 px corners). Never touches V4 dark ridges or distinct-hue ribbons.
    """
    h2, w2 = cur_fid.shape
    fid = cur_fid.copy()
    rf = sr_clean.reshape(-1, 3).astype(np.float64)
    ic_flat = ic_2x.ravel() if ic_2x is not None else None

    for _ in range(max(1, int(max_passes))):
        if n_f < 3:
            break
        fl = fid.ravel()
        areas = np.bincount(fl, minlength=n_f)
        frgb = np.zeros((n_f, 3), dtype=np.float32)
        for c in range(3):
            frgb[:, c] = (np.bincount(fl, weights=rf[:, c], minlength=n_f) / np.maximum(areas, 1)) * (1.0 / 255.0)
        fic = (
            (np.bincount(fl, weights=ic_flat, minlength=n_f) / np.maximum(areas, 1)).astype(np.float32)
            if ic_flat is not None
            else None
        )

        ea, eb, ew, perim = extract_rag_edges(fid, n_f)
        if len(ea) == 0:
            break
        src = np.concatenate([ea, eb])
        dst = np.concatenate([eb, ea])
        wgt = np.concatenate([ew, ew])
        order = np.lexsort((-wgt, src))
        ss, ds, ws = src[order], dst[order], wgt[order]
        deg = np.bincount(ss, minlength=n_f)
        starts = np.zeros(n_f, dtype=np.int64)
        starts[1:] = np.cumsum(deg[:-1])

        cand = np.flatnonzero((areas < 180) & (deg >= 2) & (areas <= 1.35 * np.maximum(perim, 1)))
        if len(cand) == 0:
            break
        s0 = starts[cand]
        nb1, w1, nb2, w2_c = ds[s0], ws[s0], ds[s0 + 1], ws[s0 + 1]
        ok = (
            ((w1 + w2_c) >= 0.65 * np.maximum(perim[cand], 1))
            & (areas[nb1] > areas[cand])
            & (areas[nb2] > areas[cand])
        )
        if fic is not None:
            ok &= ~((fic[cand] >= 0.24) & (fic[cand] > np.maximum(fic[nb1], fic[nb2]) + 0.07))
        if not np.any(ok):
            break

        cand, nb1, nb2 = cand[ok], nb1[ok], nb2[ok]
        va, vb, vc = frgb[nb1], frgb[nb2], frgb[cand]
        v = vb - va
        v2 = np.sum(v * v, axis=1)
        al = np.sum((vc - va) * v, axis=1) / np.maximum(v2, 1e-6)
        perp2 = np.sum((vc - (va + np.clip(al, 0.0, 1.0)[:, None] * v)) ** 2, axis=1)
        p_thr = np.where(areas[cand] <= 2, 0.045, 0.020)
        colin = (v2 >= 0.008) & (al > 0.05) & (al < 0.95) & (perp2 <= p_thr * v2)
        if not np.any(colin):
            break

        sl_r, sl_a, sl_b = cand[colin], nb1[colin], nb2[colin]
        la_lut = np.full(n_f, -1, dtype=np.int32)
        lb_lut = np.full(n_f, -1, dtype=np.int32)
        la_lut[sl_r] = sl_a
        lb_lut[sl_r] = sl_b
        pa_m = la_lut[fid]
        mpx = pa_m >= 0
        if not np.any(mpx):
            break

        py, px = np.nonzero(mpx)
        pa_p, pb_p = pa_m[py, px], lb_lut[fid[py, px]]
        sp_x = sr_srgb[py, px]
        da2 = np.sum((sp_x - frgb[pa_p]) ** 2, axis=1)
        db2 = np.sum((sp_x - frgb[pb_p]) ** 2, axis=1)
        fid[py, px] = np.where(da2 <= db2, pa_p, pb_p)
        u, iv = np.unique(fid, return_inverse=True)
        fid = iv.reshape(h2, w2).astype(np.int32)
        n_f = len(u)

    return fid, n_f
