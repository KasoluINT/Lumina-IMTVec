"""Plan A Stage-3 Pure Color Reconstruction & Perceptual Palette Consolidation.

1. `solve_inverse_psf_colors_2x`:
   Matrix-free Landweber / Tikhonov inverse-PSF deconvolution:
       min_{c_r}  0.5 * || K * (sum_r c_r * 1_{R_r}) - I_obs ||_2^2
                + 0.5 * gamma * sum_r |R_r| * || c_r - c_r^(0) ||_2^2
   Recovers crisp, un-blurred true flat artist colors for tiny dots, thin lines, and narrow rims
   instead of anti-aliasing-muddied pixel means, using only fast separable `cv2.GaussianBlur`.

2. `consolidate_palette_jnd`:
   Global O(P) 3D-voxel-hashed perceptual palette consolidation in IEC-flare + Hunt-mesopic
   CIEDE2000: area-dominant bounded-diameter clustering merges visually indistinguishable
   disconnected colors while strictly protecting long shared smooth-gradient seams preserved
   by Mumford-Shah.
"""
from __future__ import annotations

import math
import cv2
import numpy as np
from skimage.measure import label as sk_label

from .cavity_color import oklab_to_srgb_u8, srgb_to_oklab, srgb_to_toe_oklab
from .jnd_color import ciede2000_scalar
from .scielab import rgb_to_mesopic_cielab


def solve_inverse_psf_colors_2x(
    face_id: np.ndarray,
    n_faces: int,
    sr_obs_2x: np.ndarray,
    sr_clean_2x: np.ndarray,
    *,
    skel_2x: np.ndarray | None = None,
    sigma_psf_2x: float = 0.70,
    gamma: float = 0.35,
    n_iters: int = 5,
    step_size: float = 0.70,
    max_delta_rgb: float = 12.0,
    debleed_scale: float = 1.0,
) -> np.ndarray:
    """Recover un-blurred true flat RGB `(n_faces, 3)` uint8 via matrix-free inverse-PSF solve.

    For First-Class thin stroke faces containing confirmed CNN skeleton pixels (`skel_2x`), weights
    spine pixels 3x in the initial anchor `c0` so thin lines recover crisp, un-muddied core ink color.
    """
    fl = face_id.ravel()
    obs_f = sr_obs_2x.astype(np.float32)
    cln_f = sr_clean_2x.reshape(-1, 3).astype(np.float64)
    areas = np.bincount(fl, minlength=n_faces).astype(np.float64)
    inv_a = 1.0 / np.maximum(areas, 1.0)

    if skel_2x is not None:
        w_pix = np.where(skel_2x.ravel(), 3.0, 1.0)
        w_sum = np.maximum(np.bincount(fl, weights=w_pix, minlength=n_faces), 1.0)
        inv_w = 1.0 / w_sum
        c0 = np.zeros((n_faces, 3), dtype=np.float32)
        for ch in range(3):
            c0[:, ch] = (np.bincount(fl, weights=cln_f[:, ch] * w_pix, minlength=n_faces) * inv_w).astype(np.float32)
    else:
        c0 = np.zeros((n_faces, 3), dtype=np.float32)
        for ch in range(3):
            c0[:, ch] = (np.bincount(fl, weights=cln_f[:, ch], minlength=n_faces) * inv_a).astype(np.float32)

    if n_iters <= 0 or sigma_psf_2x < 0.25 or n_faces < 2:
        return np.clip(np.rint(c0), 0, 255).astype(np.uint8)

    obs_flat = obs_f.reshape(-1, 3)
    c_lo = np.full((n_faces, 3), 255.0, dtype=np.float32)
    c_hi = np.full((n_faces, 3), 0.0, dtype=np.float32)
    for ch in range(3):
        np.minimum.at(c_lo[:, ch], fl, obs_flat[:, ch])
        np.maximum.at(c_hi[:, ch], fl, obs_flat[:, ch])

    lim_lo = np.maximum(0.0, np.minimum(c_lo, c0) - float(max_delta_rgb))
    lim_hi = np.minimum(255.0, np.maximum(c_hi, c0) + float(max_delta_rgb))
    lim_lo = np.maximum(lim_lo, c0 - float(max_delta_rgb) * 1.25)
    lim_hi = np.minimum(lim_hi, c0 + float(max_delta_rgb) * 1.25)

    c = c0.copy()
    sig = float(sigma_psf_2x)
    gam = float(gamma)
    eta = float(step_size)

    for _ in range(int(n_iters)):
        pred = c[face_id]
        blur_pred = cv2.GaussianBlur(pred, (0, 0), sig, borderType=cv2.BORDER_REPLICATE)
        res = blur_pred - obs_f
        adj_res = cv2.GaussianBlur(res, (0, 0), sig, borderType=cv2.BORDER_REPLICATE).reshape(-1, 3)

        grad = np.empty_like(c)
        for ch in range(3):
            grad[:, ch] = (np.bincount(fl, weights=adj_res[:, ch], minlength=n_faces) * inv_a).astype(np.float32)
        grad += gam * (c - c0)
        c = np.clip(c - eta * grad, lim_lo, lim_hi)

    out_rgbs = np.clip(np.rint(c), 0, 255).astype(np.uint8)

    # --- Closed-Form `4:2:0` Compression Crosstalk De-Mixing on Narrow Rims, Strokes & Enclosed Dots ---
    # Repairs YCbCr 4:2:0 chroma bleeding from vivid flanking fills (e.g. yellow bleeding into pink/crimson/cyan
    # rims, or cyan bleeding into enclosed yellow dots) while leaving neutral-background art 100% untouched.
    h2, w2 = face_id.shape
    dh_all = face_id[:-1, :] != face_id[1:, :]
    dv_all = face_id[:, :-1] != face_id[:, 1:]
    ra_all = np.concatenate([face_id[:-1, :][dh_all], face_id[:, :-1][dv_all]]).astype(np.int64)
    rb_all = np.concatenate([face_id[1:, :][dh_all], face_id[:, 1:][dv_all]]).astype(np.int64)
    if len(ra_all) > 0:
        perim_all = np.zeros(n_faces, dtype=np.int64)
        perim_all += np.bincount(face_id[0, :], minlength=n_faces)
        perim_all += np.bincount(face_id[-1, :], minlength=n_faces)
        perim_all += np.bincount(face_id[:, 0], minlength=n_faces)
        perim_all += np.bincount(face_id[:, -1], minlength=n_faces)
        perim_all += np.bincount(ra_all, minlength=n_faces)
        perim_all += np.bincount(rb_all, minlength=n_faces)
        perim_all = np.maximum(perim_all, 4)
        rm_all = areas / perim_all.astype(np.float64)

        lo_e = np.minimum(ra_all, rb_all)
        hi_e = np.maximum(ra_all, rb_all)
        uk_e, cnt_e = np.unique((lo_e << 32) | hi_e, return_counts=True)
        ea_e = (uk_e >> 32).astype(np.int32)
        eb_e = (uk_e & 0xFFFFFFFF).astype(np.int32)
        adj_w: list[list[tuple[int, int]]] = [[] for _ in range(n_faces)]
        for u_e, v_e, w_e in zip(ea_e.tolist(), eb_e.tolist(), cnt_e.tolist()):
            adj_w[u_e].append((v_e, w_e))
            adj_w[v_e].append((u_e, w_e))

        face_ok = srgb_to_oklab(out_rgbs[:, None, :]).reshape(n_faces, 3).astype(np.float64)
        face_okC = np.hypot(face_ok[:, 1], face_ok[:, 2])
        max_rgb_f = np.max(out_rgbs, axis=1)

        is_dark_bg_pre = (
            (face_ok[:, 0] <= 0.25)
            & (max_rgb_f <= 32)
            & (areas >= 1200.0)
            & (rm_all >= 4.2)
        )

        # Pre-index pixel indices for narrow/small candidate faces so healed outer dark-bg rims sample their cleanest core top-40%
        is_debleed_cand = (
            (areas >= 4)
            & (face_ok[:, 0] >= 0.46)
            & (max_rgb_f >= 105)
            & ((rm_all <= 2.55) | (areas <= 520))
        )
        cand_ids = np.nonzero(is_debleed_cand)[0]
        if len(cand_ids) > 0:
            c_lut = np.full(n_faces, -1, dtype=np.int32)
            c_lut[cand_ids] = np.arange(len(cand_ids), dtype=np.int32)
            p_hit_c = np.nonzero(c_lut[fl] >= 0)[0]
            cid_hit = c_lut[fl[p_hit_c]]
            ord_c = np.argsort(cid_hit, kind="mergesort")
            p_hit_c = p_hit_c[ord_c]
            cid_hit = cid_hit[ord_c]
            sp_c = np.searchsorted(cid_hit, np.arange(len(cand_ids) + 1))
            cln_u8_flat = sr_clean_2x.reshape(-1, 3)

            for ci_idx, r_id in enumerate(cand_ids.tolist()):
                ar = float(areas[r_id])
                rm_r = float(rm_all[r_id])
                flks = [
                    (nb, w_rn)
                    for nb, w_rn in adj_w[r_id]
                    if areas[nb] >= max(160.0, 2.2 * ar)
                    or (rm_r <= 2.45 and float(areas[nb]) >= 280.0 and float(rm_all[nb]) >= max(2.45, 1.85 * rm_r))
                ]
                if not flks:
                    continue
                flk_w_tot = sum(w_rn for _, w_rn in flks)
                if rm_r > 2.55 and flk_w_tot < 0.72 * float(perim_all[r_id]):
                    continue
                f_ids = [nb for nb, _ in flks]
                max_fc = float(np.max(face_okC[f_ids]))
                viv_gate = float(np.clip((max_fc - 0.042) / 0.085, 0.0, 1.0))
                if viv_gate <= 1e-4:
                    continue

                f_ws = np.array([w_rn for _, w_rn in flks], dtype=np.float64)
                f_ws /= f_ws.sum()
                f_ok = face_ok[f_ids]
                f_a = float(np.sum(f_ws * f_ok[:, 1]))
                f_b = float(np.sum(f_ws * f_ok[:, 2]))
                f_L = float(np.sum(f_ws * f_ok[:, 0]))

                # On healed elongated OUTER rims hugging a solid dark background (`area >= 48, rm <= 2.4`),
                # anchor on the top-40% pixels furthest from vivid flank chroma (never shift interior strokes!).
                L_o, a_o, b_o = float(face_ok[r_id, 0]), float(face_ok[r_id, 1]), float(face_ok[r_id, 2])
                touches_dark_bg = any(is_dark_bg_pre[nb] for nb, _ in adj_w[r_id])
                p_slice = p_hit_c[sp_c[ci_idx] : sp_c[ci_idx + 1]]
                if touches_dark_bg and len(p_slice) >= 32 and rm_r <= 2.45:
                    pix_u8 = cln_u8_flat[p_slice]
                    # Exclude dark outer halo pixels when bright rim core exists
                    p_mrgb = np.max(pix_u8, axis=1)
                    bright_sel = p_mrgb >= 64
                    if int(bright_sel.sum()) >= 16:
                        pix_u8 = pix_u8[bright_sel]
                    pix_ok = srgb_to_oklab(pix_u8[:, None, :]).reshape(-1, 3).astype(np.float64)
                    viv_f = max(f_ids, key=lambda nb: float(face_okC[nb]))
                    d_flk = np.hypot(pix_ok[:, 1] - face_ok[viv_f, 1], pix_ok[:, 2] - face_ok[viv_f, 2])
                    q_cut = float(np.percentile(d_flk, 50.0))
                    top_sel = (d_flk >= q_cut) & (d_flk <= float(np.percentile(d_flk, 90.0)))
                    if int(top_sel.sum()) >= 6:
                        med_ok = np.median(pix_ok[top_sel], axis=0)
                        L_o, a_o, b_o = float(med_ok[0]), float(med_ok[1]), float(med_ok[2])

                # Protect true dark ink strokes (`L < min(flank_L) - 0.25` with low intrinsic chroma) from false color boost,
                # and smoothly attenuate flank subtraction on low-chroma neutral/slate strokes (`C_o < 0.068`, e.g. grey stroke inside yellow 'e')
                # so neutral grey never hallucinates complementary neon blue/purple!
                C_o = math.hypot(a_o, b_o)
                if L_o < float(np.min(f_ok[:, 0])) - 0.26 and C_o < 0.055 and L_o < 0.42:
                    continue
                if (not touches_dark_bg) and L_o < 0.48 and C_o < 0.105 and f_L > L_o + 0.16:
                    continue
                # True pink/magenta/crimson rims have `a_o > 1.55 * b_o` (or touch a dark bg); interior warm
                # brown/terracotta lines (`b_o > 0.035, a_o <= 1.55 * b_o` flanked by yellow/orange `f_b > 0.04`)
                # must stay natural warm brown instead of having yellow subtracted into neon magenta/crimson!
                if (not touches_dark_bg) and b_o > 0.035 and f_b > 0.04 and a_o <= 1.55 * b_o:
                    continue
                chroma_gate = 1.0 if (a_o > 0.045 and a_o > 1.55 * b_o) else float(np.clip((C_o - 0.058) / 0.035, 0.0, 1.0))
                if chroma_gate <= 1e-4:
                    continue

                # Preserve intentional warm spring-green rims (`a < -0.075, b > +0.025`) next to yellow (`b > +0.10`):
                # gentle attenuation so `#7df060` / `#55eb85` stays natural green instead of shifting to neon blue-cyan!
                db_s = float(np.clip(debleed_scale, 0.0, 1.5))
                if db_s <= 0.02:
                    continue
                same_warm_green = (a_o < -0.070 and b_o > 0.025 and f_b > 0.10)
                bleed_cap = (0.14 if same_warm_green else 0.35) * db_s
                beta_ab = viv_gate * chroma_gate * min(bleed_cap, (0.46 * db_s) / (max(rm_r, 0.35) + 0.65))
                alpha_ab = max(0.55, 1.0 - beta_ab)
                a_u = (a_o - beta_ab * f_a) / alpha_ab
                b_u = (b_o - beta_ab * f_b) / alpha_ab

                C_u = math.hypot(a_u, b_u)
                # Warm/pink rims need a strong chroma restore; cool green/teal/cyan rims stay natural (no neon overshoot)
                if a_o > 0.03:
                    max_C = min(0.225, max(C_o * (1.0 + 0.85 * db_s), C_o + 0.075 * db_s))
                else:
                    max_C = min(0.180, max(C_o * (1.0 + 0.30 * db_s), C_o + 0.035 * db_s))
                if C_u > max_C and C_u > 1e-6:
                    sc_c = max_C / C_u
                    a_u *= sc_c
                    b_u *= sc_c

                beta_L = viv_gate * min(0.10 * db_s, (0.12 * db_s) / (max(rm_r, 0.35) + 0.85))
                L_u = float(np.clip((L_o - beta_L * f_L) / (1.0 - beta_L), 0.02, 0.995))
                out_rgbs[r_id] = oklab_to_srgb_u8(np.array([[[L_u, a_u, b_u]]], dtype=np.float32))[0, 0]

            # Spatial Same-Context Sibling-Rim Crosstalk Propagation:
            # Disconnected neighbor letters/glyphs in the same word (e.g. 'F','r','o','m' <= 16 px @ 1x apart on the
            # same background `bg` with identical vivid letter fill color `F_viv`) suffer heavier `4:2:0` chroma bleed
            # on thinner glyphs ('r','o') than thicker anchor glyphs ('F','m'). Propagate the clean vivid anchor rim
            # color onto spatially-adjacent thinner sibling rims whose chroma lies inside `[oklab(anchor), oklab(F_viv)]`!
            post_ok = srgb_to_oklab(out_rgbs[:, None, :]).reshape(n_faces, 3).astype(np.float64)
            post_C = np.hypot(post_ok[:, 1], post_ok[:, 2])
            raw_ok = face_ok  # pre-debleed OKLab
            sib_rims = [
                int(r_id)
                for r_id in cand_ids.tolist()
                if 16.0 <= float(areas[r_id]) <= 3200.0
                and float(rm_all[r_id]) <= 2.45
                and float(post_ok[r_id, 0]) >= 0.44
                and int(np.max(out_rgbs[r_id])) >= 105
            ]
            if len(sib_rims) >= 2:
                # Bounding boxes & `(bg_id, vivid_fill_oklab)` context for each candidate rim
                s_lut = np.full(n_faces, -1, dtype=np.int32)
                s_lut[sib_rims] = np.arange(len(sib_rims), dtype=np.int32)
                p_s = np.nonzero(s_lut[fl] >= 0)[0]
                sid_s = s_lut[fl[p_s]]
                ys_s = (p_s // w2).astype(np.int32)
                xs_s = (p_s - ys_s * w2).astype(np.int32)
                x0_s = np.full(len(sib_rims), w2, dtype=np.int32)
                y0_s = np.full(len(sib_rims), h2, dtype=np.int32)
                x1_s = np.zeros(len(sib_rims), dtype=np.int32)
                y1_s = np.zeros(len(sib_rims), dtype=np.int32)
                np.minimum.at(x0_s, sid_s, xs_s)
                np.minimum.at(y0_s, sid_s, ys_s)
                np.maximum.at(x1_s, sid_s, xs_s)
                np.maximum.at(y1_s, sid_s, ys_s)

                ctx_bg = [-1] * len(sib_rims)
                ctx_viv_ok: list[np.ndarray | None] = [None] * len(sib_rims)
                for idx_s, r_id in enumerate(sib_rims):
                    rm_s = float(rm_all[r_id])
                    flks = [
                        nb for nb, _ in adj_w[r_id]
                        if areas[nb] >= max(300.0, 2.5 * float(areas[r_id]))
                        or (rm_s <= 2.45 and float(areas[nb]) >= 300.0 and float(rm_all[nb]) >= max(2.5, 1.85 * rm_s))
                    ]
                    if len(flks) < 2:
                        continue
                    bg_nb = max(flks, key=lambda nb: float(areas[nb]))
                    # Sibling-rim crosstalk propagation applies STRICTLY to neon/colored letter rims on a
                    # solid dark background (e.g. STAR), never between a red bubble rim & dark-brown pillar line!
                    if not (
                        float(post_ok[bg_nb, 0]) <= 0.25
                        and int(np.max(out_rgbs[bg_nb])) <= 32
                        and float(rm_all[bg_nb]) >= 4.2
                    ):
                        continue
                    viv_nbs = [nb for nb in flks if nb != bg_nb and float(post_C[nb]) >= 0.095]
                    if not viv_nbs:
                        continue
                    v_nb = max(viv_nbs, key=lambda nb: float(post_C[nb]))
                    ctx_bg[idx_s] = bg_nb
                    ctx_viv_ok[idx_s] = post_ok[v_nb]

                # Rank potential anchors by distance FROM the polluting vivid flank chroma (not raw `post_C`,
                # since yellow bleed into pink->coral or green->yellow-green artificially inflates OKLab `C`!)
                flk_dist_s = [0.0] * len(sib_rims)
                for idx_s, r_id in enumerate(sib_rims):
                    f_vs = ctx_viv_ok[idx_s]
                    if f_vs is not None:
                        flk_dist_s[idx_s] = math.hypot(
                            float(post_ok[r_id, 1]) - float(f_vs[1]),
                            float(post_ok[r_id, 2]) - float(f_vs[2]),
                        )

                anc_order = sorted(
                    range(len(sib_rims)),
                    key=lambda i: flk_dist_s[i] * (1.0 + 0.12 * min(float(rm_all[sib_rims[i]]), 2.2)),
                    reverse=True,
                )
                for ia in anc_order:
                    ra = sib_rims[ia]
                    if ctx_bg[ia] < 0 or ctx_viv_ok[ia] is None or float(post_C[ra]) < 0.125 or flk_dist_s[ia] < 0.11:
                        continue
                    f_va = ctx_viv_ok[ia]
                    au_c, bu_c = float(post_ok[ra, 1]), float(post_ok[ra, 2])
                    dx = float(f_va[1]) - au_c
                    dy = float(f_va[2]) - bu_c
                    d2 = dx * dx + dy * dy
                    if d2 < 0.006:
                        continue
                    for iv in range(len(sib_rims)):
                        if iv == ia or ctx_bg[iv] < 0 or ctx_viv_ok[iv] is None:
                            continue
                        # Allow distinct dark-background face IDs when both represent the same background color (`d_ok <= 0.08`)
                        if ctx_bg[iv] != ctx_bg[ia] and float(np.linalg.norm(post_ok[ctx_bg[iv]] - post_ok[ctx_bg[ia]])) > 0.080:
                            continue
                        rv = sib_rims[iv]
                        if flk_dist_s[iv] >= flk_dist_s[ia] - 0.022:
                            continue
                        # Must flank an identical-color sibling vivid fill (`d_ok <= 0.035`, e.g. same yellow word!)
                        f_vv = ctx_viv_ok[iv]
                        if float(np.linalg.norm(f_vv - f_va)) > 0.040:
                            continue
                        # Bounding-box gap <= 34 px @ 2x (`<= 17 px @ 1x` between neighboring glyphs in one word)
                        gx = max(0, int(max(x0_s[ia] - x1_s[iv], x0_s[iv] - x1_s[ia])))
                        gy = max(0, int(max(y0_s[ia] - y1_s[iv], y0_s[iv] - y1_s[ia])))
                        if gx * gx + gy * gy > 34 * 34:
                            continue
                        # Verify `rv`'s raw observed chroma sits inside `[anchor(ra), vivid_fill]` crosstalk cone!
                        av_r, bv_r = float(raw_ok[rv, 1]), float(raw_ok[rv, 2])
                        t = ((av_r - au_c) * dx + (bv_r - bu_c) * dy) / d2
                        if 0.08 <= t <= 0.82:
                            perp = math.hypot(av_r - (au_c + t * dx), bv_r - (bu_c + t * dy))
                            if perp <= 0.046 and abs(float(raw_ok[rv, 0]) - float(post_ok[ra, 0])) <= 0.18:
                                out_rgbs[rv] = out_rgbs[ra]
                                post_ok[rv] = post_ok[ra]
                                post_C[rv] = post_C[ra]

            # Per-Fill Dominant Rim Color Unification (post-debleed, immune to `sk_label` disconnection):
            # Around any single bright fill `f_id` (e.g. letter 'F', 'k', 't', 'h'), unify minor foreign-glow-bleed
            # rim segments (`area <= 280`, e.g. 'S' green glow contaminating 'F' bottom tip, or cyan/teal scraps on 'k'/'h')
            # and slightly shifted sibling segments into `f_id`'s single clean dominant rim color!
            is_dark_ic = (
                (post_ok[:, 0] <= 0.25)
                & (np.max(out_rgbs, axis=1) <= 28)
                & (areas >= 1200.0)
                & (rm_all >= 4.2)
            )
            is_rim_ic = (
                (areas >= 6.0)
                & (areas <= 1800.0)
                & (rm_all <= 2.75)
                & (post_ok[:, 0] >= 0.42)
                & (np.max(out_rgbs, axis=1) >= 95)
                & (~is_dark_ic)
            )
            post_H = np.degrees(np.arctan2(post_ok[:, 2], post_ok[:, 1])) % 360.0
            bright_fills_ic = np.nonzero((areas >= 350.0) & (post_ok[:, 0] >= 0.74) & (rm_all >= 2.3))[0].tolist()
            for f_id in bright_fills_ic:
                compact_g = float(areas[f_id]) <= 2600.0
                h_thr_g = 50.0 if compact_g else 40.0
                # Outer rims ONLY: must touch `dark_bg` or splice into an outer rim touching `dark_bg` (protects enclosed inner ovals!)
                c_set = {
                    nb for nb, _ in adj_w[f_id]
                    if is_rim_ic[nb] and any(is_dark_ic[nb2] for nb2, _ in adj_w[nb])
                }
                for nb, _ in adj_w[f_id]:
                    if is_rim_ic[nb] and nb not in c_set:
                        if any(nb2 in c_set for nb2, _ in adj_w[nb]):
                            c_set.add(nb)
                if len(c_set) < 2:
                    continue
                rims_ic: list[tuple[int, int]] = []
                for nb, w_fn in adj_w[f_id]:
                    if nb not in c_set:
                        continue
                    p_nb = float(perim_all[nb])
                    w_dk = sum(w_2 for nb2, w_2 in adj_w[nb] if is_dark_ic[nb2])
                    w_sb = sum(w_2 for nb2, w_2 in adj_w[nb] if nb2 in c_set)
                    if w_fn >= 0.18 * p_nb and (
                        (w_fn + w_dk) >= 0.48 * p_nb or (compact_g and (w_fn + w_dk + w_sb) >= 0.58 * p_nb)
                    ):
                        rims_ic.append((nb, w_fn))
                if len(rims_ic) < 2:
                    continue
                tot_wf = float(sum(w_fn for _, w_fn in rims_ic))
                if tot_wf < 42.0:
                    continue

                used_ic = [False] * len(rims_ic)
                grps_ic: list[tuple[float, list[tuple[int, int]]]] = []
                for i_r in range(len(rims_ic)):
                    if used_ic[i_r]:
                        continue
                    hs = float(post_H[rims_ic[i_r][0]])
                    g_cur = [rims_ic[i_r]]
                    used_ic[i_r] = True
                    for j_r in range(i_r + 1, len(rims_ic)):
                        if used_ic[j_r]:
                            continue
                        dhr = abs(float(post_H[rims_ic[j_r][0]]) - hs)
                        if dhr > 180.0:
                            dhr = 360.0 - dhr
                        if dhr <= h_thr_g:
                            g_cur.append(rims_ic[j_r])
                            used_ic[j_r] = True
                    grps_ic.append((float(sum(x[1] for x in g_cur)), g_cur))
                grps_ic.sort(key=lambda t: -t[0])
                dom_wf, dom_g = grps_ic[0]
                if dom_wf < (0.55 if compact_g else 0.60) * tot_wf:
                    continue
                # Anchor = the MAIN rim (longest contact with the fill), never an outlier far from the fill colour
                w_to_f = dict(rims_ic)
                dom_anc = max(
                    (x[0] for x in dom_g),
                    key=lambda rid: float(w_to_f.get(rid, 0)) * (1.0 + 0.10 * math.log1p(float(areas[rid]))),
                )
                # Unify all dominant-group rims of `f_id` to `dom_anc` so one letter's rim never splits into 2 shades!
                if compact_g or dom_wf >= 0.68 * tot_wf:
                    for rid_d, _ in dom_g:
                        if rid_d != dom_anc and (
                            float(areas[rid_d]) <= 850.0
                            or float(np.linalg.norm(post_ok[rid_d] - post_ok[dom_anc])) <= 0.09
                        ):
                            out_rgbs[rid_d] = out_rgbs[dom_anc]
                            post_ok[rid_d] = post_ok[dom_anc]
                            post_C[rid_d] = post_C[dom_anc]
                # Unify minor foreign-contaminated rim tips/scraps (e.g. 'F' bottom tip `A~283-361`, 'k'/'h' cyan scraps)
                for _, min_g in grps_ic[1:]:
                    for r_min, w_min in min_g:
                        if w_min <= (0.45 if compact_g else 0.36) * tot_wf and float(areas[r_min]) <= (450.0 if compact_g else 480.0):
                            # Skip leftovers of ANOTHER bright paint (e.g. yellow blob edge inside cyan 'y'): they belong to that paint
                            # Only true OUTER rim scraps (touching dark bg) are recoloured; enclosed dots/islands keep their colour
                            if not any(is_dark_ic[nb2] for nb2, _ in adj_w[r_min]):
                                continue
                            own_paint = False
                            for nb2, w_2 in adj_w[r_min]:
                                if nb2 == f_id or not (float(areas[nb2]) >= 200.0 and float(post_ok[nb2, 0]) >= 0.70):
                                    continue
                                dh_p = abs(float(post_H[r_min]) - float(post_H[nb2]))
                                if dh_p > 180.0:
                                    dh_p = 360.0 - dh_p
                                if w_2 >= 0.20 * float(perim_all[r_min]) and dh_p <= 35.0:
                                    own_paint = True
                                    break
                            if own_paint:
                                continue
                            out_rgbs[r_min] = out_rgbs[dom_anc]
                            post_ok[r_min] = post_ok[dom_anc]
                            post_C[r_min] = post_C[dom_anc]

            # Snap tiny shaded same-hue rim-waist beads (`area <= 90, rm <= 1.25`) onto an adjacent >=5x larger bright rim
            for r_sm in np.nonzero((areas >= 6.0) & (areas <= 90.0) & (rm_all <= 1.25) & (~is_dark_ic) & (post_ok[:, 0] >= 0.34))[0].tolist():
                if not any(is_dark_ic[nb2] for nb2, _ in adj_w[r_sm]):
                    continue
                big_rims = [
                    nb2 for nb2, _ in adj_w[r_sm]
                    if is_rim_ic[nb2] and float(areas[nb2]) >= max(240.0, 5.0 * float(areas[r_sm])) and float(post_C[nb2]) >= 0.11
                ]
                if not big_rims:
                    continue
                best_br = max(big_rims, key=lambda nb2: float(areas[nb2]))
                dh_br = abs(float(post_H[r_sm]) - float(post_H[best_br]))
                if dh_br > 180.0:
                    dh_br = 360.0 - dh_br
                if dh_br <= 36.0:
                    out_rgbs[r_sm] = out_rgbs[best_br]
                    post_ok[r_sm] = post_ok[best_br]
                    post_C[r_sm] = post_C[best_br]

    # Unify nearby tiny enclosed sibling arcs/dots (`area <= 44 px @ 2x`, `<= 14 px @ 2x` apart inside the
    # same large host background `H`) so split 2-arc beauty marks / colon dots share 1 crisp core color!
    h2, w2 = face_id.shape
    tiny_mask = (areas >= 1) & (areas <= 44)
    if int(np.sum(tiny_mask)) >= 2:
        dh = face_id[:-1, :] != face_id[1:, :]
        dv = face_id[:, :-1] != face_id[:, 1:]
        ra = np.concatenate([face_id[:-1, :][dh], face_id[:, :-1][dv]]).astype(np.int64)
        rb = np.concatenate([face_id[1:, :][dh], face_id[:, 1:][dv]]).astype(np.int64)
        if len(ra) > 0:
            lo = np.minimum(ra, rb)
            hi = np.maximum(ra, rb)
            uk = np.unique((lo << 32) | hi)
            ea = (uk >> 32).astype(np.int32)
            eb = (uk & 0xFFFFFFFF).astype(np.int32)
            nb_sets: list[set[int]] = [set() for _ in range(n_faces)]
            for u, v in zip(ea.tolist(), eb.tolist()):
                nb_sets[u].add(v)
                nb_sets[v].add(u)
            # exclude faces touching canvas border
            on_bdr = np.zeros(n_faces, dtype=bool)
            on_bdr[face_id[0, :]] = True
            on_bdr[face_id[-1, :]] = True
            on_bdr[face_id[:, 0]] = True
            on_bdr[face_id[:, -1]] = True

            host_to_tinies: dict[int, list[int]] = {}
            pinpoint_ok = srgb_to_oklab(out_rgbs[:, None, :]).reshape(n_faces, 3).astype(np.float64)
            for u in np.nonzero(tiny_mask & (~on_bdr))[0].tolist():
                if len(nb_sets[u]) == 1:
                    h_id = next(iter(nb_sets[u]))
                    if areas[h_id] >= 400:
                        host_to_tinies.setdefault(h_id, []).append(u)
                        # De-bleach isolated 1px dark pinpoint ink dots (`area <= 24`, e.g. nose dot) inside bright skin/fills
                        if areas[u] <= 24 and float(pinpoint_ok[h_id, 0]) >= 0.72 and float(pinpoint_ok[u, 0]) <= float(pinpoint_ok[h_id, 0]) - 0.16:
                            b_pin = 0.42
                            Lu_p = float(np.clip((pinpoint_ok[u, 0] - b_pin * pinpoint_ok[h_id, 0]) / (1.0 - b_pin), 0.10, 0.99))
                            au_p = float((pinpoint_ok[u, 1] - 0.30 * pinpoint_ok[h_id, 1]) / 0.70)
                            bu_p = float((pinpoint_ok[u, 2] - 0.30 * pinpoint_ok[h_id, 2]) / 0.70)
                            out_rgbs[u] = oklab_to_srgb_u8(np.array([[[Lu_p, au_p, bu_p]]], dtype=np.float32))[0, 0]

            groups = [ (h_id, lst) for h_id, lst in host_to_tinies.items() if len(lst) >= 2 ]
            if groups:
                cand_u = sorted({u for _, lst in groups for u in lst})
                u_lut = np.full(n_faces, -1, dtype=np.int32)
                u_lut[cand_u] = np.arange(len(cand_u), dtype=np.int32)
                p_hit = np.nonzero(u_lut[fl] >= 0)[0]
                u_ids = fl[p_hit]
                ys_p = (p_hit // w2).astype(np.float64)
                xs_p = (p_hit - (p_hit // w2) * w2).astype(np.float64)
                cx_u = np.bincount(u_lut[u_ids], weights=xs_p, minlength=len(cand_u)) / np.maximum(areas[cand_u], 1)
                cy_u = np.bincount(u_lut[u_ids], weights=ys_p, minlength=len(cand_u)) / np.maximum(areas[cand_u], 1)
                mlab_all = rgb_to_mesopic_cielab(out_rgbs).astype(np.float64)

                for h_id, lst in groups:
                    lh = float(mlab_all[h_id, 0])
                    n_l = len(lst)
                    par = list(range(n_l))
                    for i in range(n_l):
                        ui = lst[i]
                        xi, yi = float(cx_u[u_lut[ui]]), float(cy_u[u_lut[ui]])
                        for j in range(i + 1, n_l):
                            uj = lst[j]
                            xj, yj = float(cx_u[u_lut[uj]]), float(cy_u[u_lut[uj]])
                            if (xi - xj) ** 2 + (yi - yj) ** 2 <= 14.0 * 14.0:
                                if (mlab_all[ui, 0] - lh) * (mlab_all[uj, 0] - lh) > 0.0:
                                    if ciede2000_scalar(*mlab_all[ui], *mlab_all[uj]) <= 28.0:
                                        ri, rj = i, j
                                        while par[ri] != ri:
                                            ri = par[ri]
                                        while par[rj] != rj:
                                            rj = par[rj]
                                        if ri != rj:
                                            par[rj] = ri
                    comp_g: dict[int, list[int]] = {}
                    for i in range(n_l):
                        r = i
                        while par[r] != r:
                            r = par[r]
                        comp_g.setdefault(r, []).append(lst[i])
                    for mems in comp_g.values():
                        if len(mems) >= 2:
                            u_best = max(mems, key=lambda u: ciede2000_scalar(*mlab_all[u], *mlab_all[h_id]))
                            for u in mems:
                                out_rgbs[u] = out_rgbs[u_best]

    return out_rgbs


def _palette_hue_compatible(
    L1: float,
    a1: float,
    b1: float,
    C1: float,
    H1: float,
    maxrgb1: int,
    L2: float,
    a2: float,
    b2: float,
    C2: float,
    H2: float,
    maxrgb2: int,
    *,
    strict: bool = False,
    vivid_chroma_ratio: float = 0.72,
) -> bool:
    """Opponent-axis, anti-bleach & pastel-aware hue compatibility in Mesopic CIELAB.

    1. Forbids cross-polarity merges across neutral white/gray (e.g. cool pale lavender `b* < 0`
       merging into warm cream/peach `b* > 0`).
    2. Anti-bleach guard: forbids bleaching a clearly tinted pastel shadow (`max_C >= 7.5`) into a
       near-neutral white/gray highlight (`min_C < 0.56 * max_C` when `min_C < 6.5`).
    3. Chroma-tiered hue angle guard keyed on `max_C` whenever both swatches carry tint (`min_C >= 3.2`).
    """
    if maxrgb1 <= 28 and maxrgb2 <= 28:
        return True
    # Near-black dark ink unification (e.g. `#080a08` vs `#262e16` / `#102924`) stays minimal-color across all tiers
    if (
        max(L1, L2) <= 27.5
        and min(maxrgb1, maxrgb2) <= 24
        and max(maxrgb1, maxrgb2) <= 44
        and min(C1, C2) <= 14.0
        and max(C1, C2) <= 20.0
    ):
        return True
    min_c = min(C1, C2)
    max_c = max(C1, C2)
    if max(L1, L2) > 30.0:
        if (a1 * a2 < -9.0) or (b1 * b2 < -9.0):
            return False
        if min_c >= 5.0 and (a1 * a2 + b1 * b2) < -4.0:
            return False
        if max_c >= 7.5 and min_c < 6.5 and min_c < (0.58 if strict else 0.54) * max_c:
            return False
        # Vivid vs muted guard: never collapse a vivid paint (e.g. bright iris green C~65) into a muted
        # swatch of similar hue (collar sage C~43); CIEDE2000 compresses high-chroma gaps and hides this.
        if max_c >= 30.0 and min_c < float(vivid_chroma_ratio) * max_c and abs(L1 - L2) < 12.0:
            return False
    if min_c >= 3.2:
        dh = abs(H1 - H2)
        if dh > 180.0:
            dh = 360.0 - dh
        if max_c >= 16.0:
            lim_h = 24.0 if strict else 30.0
        elif max_c >= 8.0:
            lim_h = 26.0 if strict else 31.0
        else:
            lim_h = 38.0 if strict else 44.0
        if dh > lim_h:
            return False
    return True


def consolidate_palette_jnd(
    face_id: np.ndarray,
    n_faces: int,
    face_rgbs: np.ndarray,
    *,
    bnd_2x: np.ndarray | None = None,
    pal_merge_jnd: float = 2.8,
    target_colors: int | None = None,
    protect_shared_seam: int = 48,
    protect_min_area: int = 180,
    small_boost: float = 1.90,
    small_a_ref_1x: float = 95.0,
    disconnected_mult: float = 1.90,
    enable_pass2: bool = True,
    vivid_chroma_ratio: float = 0.72,
    y_flare: float = 0.025,
    y_mesopic: float = 0.020,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Topology-safe area-aware perceptual palette consolidation in Mesopic CIEDE2000.

    1. **True Multi-Step Gradient Component Protection (`bnd_2x < 0.30` soft seams)**:
       Protects ONLY genuine soft-boundary multi-band gradient ramps (`>= 3` soft-connected bands
       with ramp span `>= 12.0`, plus transitive component closure to prevent 1-skip zebra banding),
       never mistaking hard-edge pinch contacts (e.g. `#020107/#170e1b` or dark-navy panels) for gradients.
    2. **Opponent-Axis & Pastel Hue Protection (`min_C >= 4.2`) + Contact-Fraction (`touch_frac`) Regimes**:
       - Cool vs warm pastels (`b1*b2 < -9` or `a1*a2 < -9`, e.g. pale lavender vs warm cream) are strictly
         isolated so distinct pastel hues never collapse into skin/background cream.
       - Embedded CNN-walled features (`touch_frac >= 0.24` & `mean_bnd >= 0.45`): conservative local JND.
       - Split cel flats (`mean_bnd < 0.45`) & disconnected swatches (`touch_frac < 0.24`): consolidated
         under simultaneous-contrast JND (`disconnected_mult = 1.90x`).
    3. **Pass-2 Secondary/Rare Anchor Consolidation + Optional Pass-3 Exact `target_colors` Cap**:
       Snaps hue-compatible minor variants onto `>= 3x` dominant anchors, and when `target_colors` is
       specified, hierarchically merges lowest-distortion compatible pairs down to `target_colors`.
    """
    fl = face_id.ravel()
    tot_canvas_px = len(fl)
    face_areas = np.bincount(fl, minlength=n_faces).astype(np.int64)

    rgb_keys = (
        (face_rgbs[:, 0].astype(np.int32) << 16)
        | (face_rgbs[:, 1].astype(np.int32) << 8)
        | face_rgbs[:, 2].astype(np.int32)
    )
    uniq_k, inv_k = np.unique(rgb_keys, return_inverse=True)
    n_pal = len(uniq_k)
    raw_rgbs = np.stack([(uniq_k >> 16) & 255, (uniq_k >> 8) & 255, uniq_k & 255], axis=1).astype(np.uint8)
    pal_grid = inv_k[face_id].astype(np.int32)

    if n_pal >= 2 and (pal_merge_jnd > 0.0 or (target_colors is not None and n_pal > target_colors)):
        base_thr = max(0.0, float(pal_merge_jnd))
        _de00 = ciede2000_scalar
        pal_areas = np.bincount(inv_k, weights=face_areas, minlength=n_pal).astype(np.int64)
        pal_reg_cnt = np.bincount(inv_k[face_areas > 0], minlength=n_pal).astype(np.int32)
        pal_mlab = rgb_to_mesopic_cielab(raw_rgbs, y_flare=y_flare, y_mesopic=y_mesopic).astype(np.float64)

        # Extract exact inter-palette seam length, soft-seam pixel count (`bnd < 0.30`), and mean CNN boundary
        pair_w: list[dict[int, int]] = [{} for _ in range(n_pal)]
        pair_bnd: list[dict[int, float]] = [{} for _ in range(n_pal)]
        pal_perim = np.zeros(n_pal, dtype=np.int64)
        pal_perim += np.bincount(pal_grid[0, :], minlength=n_pal)
        pal_perim += np.bincount(pal_grid[-1, :], minlength=n_pal)
        pal_perim += np.bincount(pal_grid[:, 0], minlength=n_pal)
        pal_perim += np.bincount(pal_grid[:, -1], minlength=n_pal)

        dh = pal_grid[:-1, :] != pal_grid[1:, :]
        dv = pal_grid[:, :-1] != pal_grid[:, 1:]
        pa = np.concatenate([pal_grid[:-1, :][dh], pal_grid[:, :-1][dv]]).astype(np.int64)
        pb = np.concatenate([pal_grid[1:, :][dh], pal_grid[:, 1:][dv]]).astype(np.int64)

        soft_adj_raw: list[set[int]] = [set() for _ in range(n_pal)]
        if len(pa) > 0:
            pal_perim += np.bincount(pa, minlength=n_pal)
            pal_perim += np.bincount(pb, minlength=n_pal)
            if bnd_2x is not None and bnd_2x.shape == pal_grid.shape:
                bh = np.maximum(bnd_2x[:-1, :][dh], bnd_2x[1:, :][dh])
                bv = np.maximum(bnd_2x[:, :-1][dv], bnd_2x[:, 1:][dv])
                sb_arr = np.concatenate([bh, bv]).astype(np.float64)
            else:
                sb_arr = np.zeros(len(pa), dtype=np.float64)

            lo = np.minimum(pa, pb)
            hi = np.maximum(pa, pb)
            keys = (lo << 32) | hi
            uk, inv_e, cnt = np.unique(keys, return_inverse=True, return_counts=True)
            bsum = np.bincount(inv_e, weights=sb_arr, minlength=len(uk))
            soft_cnt = np.bincount(inv_e, weights=(sb_arr < 0.30).astype(np.float64), minlength=len(uk))
            pa_u = (uk >> 32).astype(np.int32)
            pb_u = (uk & 0xFFFFFFFF).astype(np.int32)

            for a_p, b_p, c_v, b_s, s_c in zip(
                pa_u.tolist(), pb_u.tolist(), cnt.tolist(), bsum.tolist(), soft_cnt.tolist()
            ):
                mb = float(b_s) / max(float(c_v), 1.0)
                pair_w[a_p][b_p] = c_v
                pair_w[b_p][a_p] = c_v
                pair_bnd[a_p][b_p] = mb
                pair_bnd[b_p][a_p] = mb
                if (
                    protect_shared_seam > 0
                    and s_c >= float(protect_shared_seam)
                    and mb < 0.34
                    and pal_areas[a_p] >= int(protect_min_area)
                    and pal_areas[b_p] >= int(protect_min_area)
                ):
                    de_ab = _de00(*pal_mlab[a_p], *pal_mlab[b_p])
                    if de_ab >= max(2.2, 0.80 * base_thr) and de_ab <= 24.0:
                        soft_adj_raw[a_p].add(b_p)
                        soft_adj_raw[b_p].add(a_p)

        pal_perim = np.maximum(pal_perim, 4)

        # Keep ONLY true multi-step gradient components (`>= 3` soft-linked bands with total span >= 12.0)
        # and take component closure so 1-skip gradient steps (`B1` vs `B3`) never zebra-merge!
        protected_adj: list[set[int]] = [set() for _ in range(n_pal)]
        visited_g = [False] * n_pal
        for s_p in range(n_pal):
            if visited_g[s_p] or not soft_adj_raw[s_p]:
                continue
            comp_g: list[int] = []
            stack = [s_p]
            visited_g[s_p] = True
            while stack:
                cur_p = stack.pop()
                comp_g.append(cur_p)
                for nxt_p in soft_adj_raw[cur_p]:
                    if not visited_g[nxt_p]:
                        visited_g[nxt_p] = True
                        stack.append(nxt_p)
            if len(comp_g) >= 3:
                max_g_span = 0.0
                for i_g in range(len(comp_g)):
                    for j_g in range(i_g + 1, len(comp_g)):
                        d_g = _de00(*pal_mlab[comp_g[i_g]], *pal_mlab[comp_g[j_g]])
                        if d_g > max_g_span:
                            max_g_span = d_g
                        if max_g_span >= 12.0:
                            break
                    if max_g_span >= 12.0:
                        break
                if max_g_span >= 12.0:
                    cset = set(comp_g)
                    for m_p in comp_g:
                        protected_adj[m_p].update(cset - {m_p})

        order = np.argsort(-pal_areas).tolist()
        sb = max(0.0, float(small_boost))
        aref = max(1.0, float(small_a_ref_1x))
        d_mult = max(1.0, float(disconnected_mult))
        max_possible_thr = (max(base_thr, 2.8) if base_thr > 0.0 else 0.0) * (d_mult + sb)
        cell_size = max(2.85 * max_possible_thr, 1.0)
        inv_cell = 1.0 / cell_size

        grid: dict[tuple[int, int, int], list[int]] = {}
        cl_seed_L: list[float] = []
        cl_seed_a: list[float] = []
        cl_seed_b: list[float] = []
        cl_seed_C: list[float] = []
        cl_seed_H: list[float] = []
        cl_seed_maxrgb: list[int] = []
        cl_blocked_pals: list[set[int]] = []
        cl_members: list[list[int]] = []
        cl_sum_rgb: list[list[float]] = []
        cl_area: list[int] = []
        cl_reg_cnt: list[int] = []
        pal_to_cl = [-1] * n_pal

        _floor = math.floor
        mlab_L = pal_mlab[:, 0].tolist()
        mlab_a = pal_mlab[:, 1].tolist()
        mlab_b = pal_mlab[:, 2].tolist()
        pal_C = np.hypot(pal_mlab[:, 1], pal_mlab[:, 2]).tolist()
        pal_H = (np.degrees(np.arctan2(pal_mlab[:, 2], pal_mlab[:, 1])) % 360.0).tolist()
        rgbs_l = raw_rgbs.tolist()
        areas_l = pal_areas.tolist()
        perims_l = pal_perim.tolist()
        rcnt_l = pal_reg_cnt.tolist()

        for pid in order:
            a_p = areas_l[pid]
            p_perim = float(perims_l[pid])
            a1x = 0.25 * a_p
            # Thin-line swatches (`r_m <= 1.35`) never weaken palette consolidation on `ultra` ("细线应该保持最少颜色")
            p_rm = a_p / max(p_perim, 1.0)
            p_base = max(base_thr, 2.8) if (base_thr > 0.0 and p_rm <= 1.35) else base_thr
            thr_walled_embed = p_base * (1.0 + 0.50 * (20.0 / (a1x + 20.0)))
            thr_soft_flat = p_base * d_mult
            thr_disc = p_base * (d_mult + sb * (aref / (a1x + aref)))
            euclid2_max = (2.85 * thr_disc) * (2.85 * thr_disc)

            r_p, g_p, b_p = rgbs_l[pid]
            max_rgb_p = max(r_p, g_p, b_p)
            pL = mlab_L[pid]
            pa_c = mlab_a[pid]
            pb_c = mlab_b[pid]
            pC = pal_C[pid]
            pH = pal_H[pid]
            pw_map = pair_w[pid]
            pb_map = pair_bnd[pid]
            ix = _floor(pL * inv_cell)
            iy = _floor(pa_c * inv_cell)
            iz = _floor(pb_c * inv_cell)

            best_c = -1
            best_de = thr_disc + 1.0
            if base_thr > 0.0:
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        for dz in (-1, 0, 1):
                            bucket = grid.get((ix + dx, iy + dy, iz + dz))
                            if bucket is None:
                                continue
                            for cid in bucket:
                                if pid in cl_blocked_pals[cid]:
                                    continue
                                dL = pL - cl_seed_L[cid]
                                da = pa_c - cl_seed_a[cid]
                                db = pb_c - cl_seed_b[cid]
                                if dL * dL + da * da + db * db > euclid2_max:
                                    continue

                                if not _palette_hue_compatible(
                                    pL, pa_c, pb_c, pC, pH, max_rgb_p,
                                    cl_seed_L[cid], cl_seed_a[cid], cl_seed_b[cid],
                                    cl_seed_C[cid], cl_seed_H[cid], cl_seed_maxrgb[cid],
                                    strict=False,
                                    vivid_chroma_ratio=vivid_chroma_ratio,
                                ):
                                    continue

                                sh_w = 0
                                sh_bsum = 0.0
                                for m_c in cl_members[cid]:
                                    w_mc = pw_map.get(m_c, 0)
                                    if w_mc > 0:
                                        sh_w += w_mc
                                        sh_bsum += w_mc * pb_map[m_c]

                                if max_rgb_p <= 28 and cl_seed_maxrgb[cid] <= 16:
                                    lim = max(thr_soft_flat, min(6.5, 2.3 * base_thr))
                                elif max_rgb_p <= 44 and cl_seed_maxrgb[cid] <= 24 and pL <= 27.5 and pC <= 20.0 and sh_w == 0:
                                    # Unify disconnected near-black dark-ink shades into the fewest ink colors regardless of tier
                                    lim = max(thr_soft_flat, 6.8)
                                elif sh_w == 0:
                                    lim = thr_disc
                                else:
                                    t_frac = sh_w / p_perim
                                    mean_sb = sh_bsum / float(sh_w)
                                    if t_frac >= 0.24 and mean_sb >= 0.45:
                                        lim = thr_walled_embed
                                    elif t_frac >= 0.24:
                                        lim = thr_soft_flat
                                    else:
                                        lim = thr_disc

                                de = _de00(pL, pa_c, pb_c, cl_seed_L[cid], cl_seed_a[cid], cl_seed_b[cid])
                                if de <= lim and de < best_de:
                                    best_de = de
                                    best_c = cid

            if best_c >= 0:
                pal_to_cl[pid] = best_c
                cl_blocked_pals[best_c].update(protected_adj[pid])
                cl_members[best_c].append(pid)
                cl_area[best_c] += a_p
                cl_reg_cnt[best_c] += rcnt_l[pid]
                cl_sum_rgb[best_c][0] += r_p * a_p
                cl_sum_rgb[best_c][1] += g_p * a_p
                cl_sum_rgb[best_c][2] += b_p * a_p
            else:
                cid = len(cl_seed_L)
                pal_to_cl[pid] = cid
                cl_seed_L.append(pL)
                cl_seed_a.append(pa_c)
                cl_seed_b.append(pb_c)
                cl_seed_C.append(pC)
                cl_seed_H.append(pH)
                cl_seed_maxrgb.append(max_rgb_p)
                cl_blocked_pals.append(set(protected_adj[pid]))
                cl_members.append([pid])
                cl_area.append(a_p)
                cl_reg_cnt.append(rcnt_l[pid])
                cl_sum_rgb.append([float(r_p) * a_p, float(g_p) * a_p, float(b_p) * a_p])
                grid.setdefault((ix, iy, iz), []).append(cid)

        # --- Pass 2: Hue-Safe Secondary & Rare-Tail Anchor Consolidation ---
        n_cl_raw = len(cl_seed_L)
        cl_remap = list(range(n_cl_raw))
        if enable_pass2 and base_thr > 0.0 and n_cl_raw >= 10:
            anchor_min_a = max(320, int(0.00012 * tot_canvas_px))
            sec_max_a = max(1200, int(0.0017 * tot_canvas_px))
            rare_max_a = 360
            candidates = [
                c for c in range(n_cl_raw)
                if cl_area[c] <= sec_max_a or (cl_reg_cnt[c] <= 2 and cl_area[c] <= rare_max_a)
            ]
            if candidates:
                candidates.sort(key=lambda c: (cl_area[c], cl_reg_cnt[c]))
                merged_into_anchor = [False] * n_cl_raw

                for rc in candidates:
                    if merged_into_anchor[rc]:
                        continue
                    if target_colors is not None and len({cl_remap[c] for c in range(n_cl_raw)}) <= int(target_colors):
                        break
                    rc_mems = cl_members[rc]
                    rc_perim = float(sum(perims_l[m] for m in rc_mems))
                    rc_rm = cl_area[rc] / max(rc_perim, 1.0)
                    rc_base = max(base_thr, 2.8) if rc_rm <= 1.35 else base_thr
                    is_tiny_single = cl_reg_cnt[rc] <= 1 and cl_area[rc] <= 160
                    is_rare = cl_reg_cnt[rc] <= 2 and cl_area[rc] <= rare_max_a

                    if is_tiny_single:
                        lim_disc = min(16.0, 5.2 * rc_base)
                    elif is_rare:
                        lim_disc = min(12.0, 4.0 * rc_base)
                    else:
                        lim_disc = min(9.2, 2.80 * rc_base)
                    lim_walled = min(3.9, 1.30 * rc_base)

                    best_anc = -1
                    best_anc_de = 1e9
                    for ac in range(n_cl_raw):
                        if ac == rc or cl_remap[ac] != ac:
                            continue
                        if cl_area[ac] < max(anchor_min_a, 3 * cl_area[rc]):
                            continue
                        if any(m in cl_blocked_pals[ac] for m in rc_mems):
                            continue
                        if not _palette_hue_compatible(
                            cl_seed_L[rc], cl_seed_a[rc], cl_seed_b[rc],
                            cl_seed_C[rc], cl_seed_H[rc], cl_seed_maxrgb[rc],
                            cl_seed_L[ac], cl_seed_a[ac], cl_seed_b[ac],
                            cl_seed_C[ac], cl_seed_H[ac], cl_seed_maxrgb[ac],
                            strict=True,
                            vivid_chroma_ratio=vivid_chroma_ratio,
                        ):
                            continue

                        sh_w = 0
                        sh_bsum = 0.0
                        for m_r in rc_mems:
                            pw_r = pair_w[m_r]
                            pb_r = pair_bnd[m_r]
                            for m_a in cl_members[ac]:
                                w_ra = pw_r.get(m_a, 0)
                                if w_ra > 0:
                                    sh_w += w_ra
                                    sh_bsum += w_ra * pb_r[m_a]

                        t_frac = sh_w / max(rc_perim, 4.0)
                        mean_sb = (sh_bsum / float(sh_w)) if sh_w > 0 else 0.0
                        if t_frac >= 0.22 and mean_sb >= 0.44:
                            lim_a = lim_walled
                        elif t_frac >= 0.22:
                            lim_a = min(lim_disc, 2.40 * base_thr)
                        else:
                            lim_a = lim_disc

                        de_a = _de00(
                            cl_seed_L[rc], cl_seed_a[rc], cl_seed_b[rc],
                            cl_seed_L[ac], cl_seed_a[ac], cl_seed_b[ac],
                        )
                        if de_a <= lim_a and de_a < best_anc_de:
                            best_anc_de = de_a
                            best_anc = ac

                    if best_anc >= 0:
                        cl_remap[rc] = best_anc
                        merged_into_anchor[best_anc] = True
                        cl_blocked_pals[best_anc].update(cl_blocked_pals[rc])
                        cl_members[best_anc].extend(rc_mems)
                        cl_area[best_anc] += cl_area[rc]
                        cl_reg_cnt[best_anc] += cl_reg_cnt[rc]
                        cl_sum_rgb[best_anc][0] += cl_sum_rgb[rc][0]
                        cl_sum_rgb[best_anc][1] += cl_sum_rgb[rc][1]
                        cl_sum_rgb[best_anc][2] += cl_sum_rgb[rc][2]

        alive_set = {cl_remap[c] for c in range(n_cl_raw)}

        # --- Optional Pass 3: Exact `target_colors` O(M^2) Incremental Heap Agglomerative Cap ---
        if target_colors is not None and len(alive_set) > int(target_colors):
            import heapq

            tgt_k = max(2, int(target_colors))
            al_init = sorted(alive_set)

            # Map each raw palette id to its current alive cluster id
            pid_to_cur_cl = [cl_remap[pal_to_cl[p]] for p in range(n_pal)]
            cl_perim_p3: dict[int, float] = {
                c: float(sum(perims_l[m] for m in cl_members[c])) for c in al_init
            }
            cl_adj_w: dict[int, dict[int, int]] = {c: {} for c in al_init}
            for p_a in range(n_pal):
                ca = pid_to_cur_cl[p_a]
                adj_ca = cl_adj_w[ca]
                for p_b, w_ab in pair_w[p_a].items():
                    cb = pid_to_cur_cl[p_b]
                    if cb != ca:
                        adj_ca[cb] = adj_ca.get(cb, 0) + w_ab

            # Precompute cluster-level blocked set (symmetric) for O(1) strict check
            cl_blocked_cls: dict[int, set[int]] = {c: set() for c in al_init}
            for c in al_init:
                bset = cl_blocked_cls[c]
                for m_blk in cl_blocked_pals[c]:
                    cb = pid_to_cur_cl[m_blk]
                    if cb != c:
                        bset.add(cb)
                        cl_blocked_cls[cb].add(c)

            init_rgbs = np.array(
                [
                    [int(min(255, max(0, round(cl_sum_rgb[c][k] / max(cl_area[c], 1))))) for k in range(3)]
                    for c in al_init
                ],
                dtype=np.uint8,
            )
            init_labs = rgb_to_mesopic_cielab(init_rgbs, y_flare=y_flare, y_mesopic=y_mesopic).astype(np.float64)
            cl_lab: dict[int, tuple[float, float, float]] = {}
            cl_C_p3: dict[int, float] = {}
            cl_H_p3: dict[int, float] = {}
            cl_mrgb_p3: dict[int, int] = {}
            cl_ver: dict[int, int] = {c: 0 for c in al_init}
            for idx_c, c in enumerate(al_init):
                Lc, ac_v, bc_v = float(init_labs[idx_c, 0]), float(init_labs[idx_c, 1]), float(init_labs[idx_c, 2])
                cl_lab[c] = (Lc, ac_v, bc_v)
                cl_C_p3[c] = math.hypot(ac_v, bc_v)
                cl_H_p3[c] = math.degrees(math.atan2(bc_v, ac_v)) % 360.0
                cl_mrgb_p3[c] = int(max(init_rgbs[idx_c, 0], init_rgbs[idx_c, 1], init_rgbs[idx_c, 2]))

            strict_heap: list[tuple[float, int, int, int, int]] = []
            relax_heap: list[tuple[float, int, int, int, int]] = []

            def _push_pair(ci: int, cj: int) -> None:
                Li, ai, bi = cl_lab[ci]
                Lj, aj, bj = cl_lab[cj]
                de_ij = _de00(Li, ai, bi, Lj, aj, bj)
                sc_p, bc_p = (ci, cj) if cl_area[ci] <= cl_area[cj] else (cj, ci)
                cost = de_ij * (1.0 + 0.35 * math.log1p(cl_area[sc_p] / 120.0))
                sh_w = cl_adj_w[sc_p].get(bc_p, 0)
                if sh_w >= 0.24 * max(cl_perim_p3[sc_p], 4.0):
                    cost *= 2.6
                vi, vj = cl_ver[ci], cl_ver[cj]
                is_strict = (cj not in cl_blocked_cls[ci]) and _palette_hue_compatible(
                    Li, ai, bi, cl_C_p3[ci], cl_H_p3[ci], cl_mrgb_p3[ci],
                    Lj, aj, bj, cl_C_p3[cj], cl_H_p3[cj], cl_mrgb_p3[cj],
                    strict=False,
                    vivid_chroma_ratio=vivid_chroma_ratio,
                )
                if is_strict:
                    heapq.heappush(strict_heap, (cost, sc_p, bc_p, cl_ver[sc_p], cl_ver[bc_p]))
                else:
                    heapq.heappush(relax_heap, (cost, sc_p, bc_p, cl_ver[sc_p], cl_ver[bc_p]))

            for i in range(len(al_init)):
                ci = al_init[i]
                for j in range(i + 1, len(al_init)):
                    _push_pair(ci, al_init[j])

            def _pop_valid(h_arr: list[tuple[float, int, int, int, int]]) -> tuple[int, int] | None:
                while h_arr:
                    _, sc_p, bc_p, vs, vb = heapq.heappop(h_arr)
                    if sc_p not in alive_set or bc_p not in alive_set:
                        continue
                    if cl_ver[sc_p] != vs or cl_ver[bc_p] != vb:
                        continue
                    return sc_p, bc_p
                return None

            while len(alive_set) > tgt_k:
                pair = _pop_valid(strict_heap)
                if pair is None:
                    pair = _pop_valid(relax_heap)
                if pair is None:
                    break
                sc, bc = pair
                if cl_area[sc] > cl_area[bc]:
                    sc, bc = bc, sc
                alive_set.remove(sc)
                for c in range(n_cl_raw):
                    if cl_remap[c] == sc:
                        cl_remap[c] = bc
                cl_blocked_pals[bc].update(cl_blocked_pals[sc])
                cl_members[bc].extend(cl_members[sc])
                cl_area[bc] += cl_area[sc]
                cl_reg_cnt[bc] += cl_reg_cnt[sc]
                cl_sum_rgb[bc][0] += cl_sum_rgb[sc][0]
                cl_sum_rgb[bc][1] += cl_sum_rgb[sc][1]
                cl_sum_rgb[bc][2] += cl_sum_rgb[sc][2]
                cl_perim_p3[bc] += cl_perim_p3[sc]

                # Merge adjacency weights incrementally
                cl_adj_w[bc].pop(sc, None)
                for nb, w_nb in cl_adj_w[sc].items():
                    if nb == bc or nb not in alive_set:
                        continue
                    cl_adj_w[bc][nb] = cl_adj_w[bc].get(nb, 0) + w_nb
                    cl_adj_w[nb].pop(sc, None)
                    cl_adj_w[nb][bc] = cl_adj_w[nb].get(bc, 0) + w_nb
                cl_adj_w[sc].clear()

                # Merge blocked cluster relations
                cl_blocked_cls[bc].discard(sc)
                for nb_blk in list(cl_blocked_cls[sc]):
                    if nb_blk == bc or nb_blk not in alive_set:
                        continue
                    cl_blocked_cls[bc].add(nb_blk)
                    cl_blocked_cls[nb_blk].discard(sc)
                    cl_blocked_cls[nb_blk].add(bc)
                cl_blocked_cls[sc].clear()

                # Recompute single merged cluster Lab + push updated pairs
                inv_a = 1.0 / max(cl_area[bc], 1)
                m_rgb = np.array(
                    [[int(min(255, max(0, round(cl_sum_rgb[bc][k] * inv_a)))) for k in range(3)]],
                    dtype=np.uint8,
                )
                m_lab = rgb_to_mesopic_cielab(m_rgb, y_flare=y_flare, y_mesopic=y_mesopic).astype(np.float64)[0]
                Lc, ac_v, bc_v = float(m_lab[0]), float(m_lab[1]), float(m_lab[2])
                cl_lab[bc] = (Lc, ac_v, bc_v)
                cl_C_p3[bc] = math.hypot(ac_v, bc_v)
                cl_H_p3[bc] = math.degrees(math.atan2(bc_v, ac_v)) % 360.0
                cl_mrgb_p3[bc] = int(max(m_rgb[0, 0], m_rgb[0, 1], m_rgb[0, 2]))
                cl_ver[bc] += 1

                for other in alive_set:
                    if other != bc:
                        _push_pair(bc, other)

        alive_cls = sorted(alive_set)
        old_to_new = {old_c: new_i for new_i, old_c in enumerate(alive_cls)}
        for pid in range(n_pal):
            pal_to_cl[pid] = old_to_new[cl_remap[pal_to_cl[pid]]]
        cl_area = [cl_area[old_c] for old_c in alive_cls]
        cl_sum_rgb = [cl_sum_rgb[old_c] for old_c in alive_cls]

        n_cl = len(cl_area)
        pal_rgbs = np.zeros((n_cl, 3), dtype=np.uint8)
        for cid in range(n_cl):
            inv_ca = 1.0 / max(cl_area[cid], 1)
            pal_rgbs[cid, 0] = int(min(255, max(0, round(cl_sum_rgb[cid][0] * inv_ca))))
            pal_rgbs[cid, 1] = int(min(255, max(0, round(cl_sum_rgb[cid][1] * inv_ca))))
            pal_rgbs[cid, 2] = int(min(255, max(0, round(cl_sum_rgb[cid][2] * inv_ca))))

        remap_arr = np.asarray(pal_to_cl, dtype=np.int32)
        pal_grid = remap_arr[pal_grid]
    else:
        pal_rgbs = raw_rgbs

    pal_labs = srgb_to_toe_oklab(pal_rgbs)
    reg_2x = (sk_label(pal_grid + 1, connectivity=1) - 1).astype(np.int32)
    n_reg = int(reg_2x.max()) + 1
    reg_pal = np.zeros(n_reg, dtype=np.int32)
    reg_pal[reg_2x.ravel()] = pal_grid.ravel()
    return reg_2x, reg_pal, pal_rgbs, pal_labs
