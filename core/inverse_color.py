"""Plan A Stage-3 Pure Color Reconstruction & Perceptual Palette Consolidation.

1. `solve_inverse_psf_colors_2x`:
   Core-eroded + spine-weighted robust anchor followed by matrix-free Landweber / Tikhonov
   inverse-PSF deconvolution:
       min_{c_r}  0.5 * || K * (sum_r c_r * 1_{R_r}) - I_obs ||_2^2
                + 0.5 * gamma * sum_r |R_r| * || c_r - c_r^(0) ||_2^2
   Wide compartments anchor on interior-core pixels (`>= 1..2 subpx` away from region seams,
   naturally immune to AA and `4:2:0` edge bleed), while thin strokes anchor on their V5
   skeleton spine (`skel_2x`) to recover crisp dark & colored ink without fragile crosstalk hacks.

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

from .cavity_color import srgb_to_toe_oklab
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
    """Recover un-blurred true flat RGB `(n_faces, 3)` uint8 via core-eroded spine-weighted inverse-PSF."""
    del debleed_scale  # Retired legacy 4:2:0 crosstalk heuristic; kept in signature for caller compatibility
    h2, w2 = face_id.shape
    fl = face_id.ravel()
    obs_f = sr_obs_2x.astype(np.float32)
    cln_f = sr_clean_2x.reshape(-1, 3).astype(np.float64)
    areas = np.bincount(fl, minlength=n_faces).astype(np.float64)
    inv_a = 1.0 / np.maximum(areas, 1.0)

    # Interior core weighting: pixels strictly away from region boundaries (`>= 1..2 subpx`)
    # carry 2.5x..4.0x weight so compartment anchors naturally ignore boundary AA / 4:2:0 fringes.
    core1 = np.ones((h2, w2), dtype=bool)
    if h2 >= 3 and w2 >= 3:
        core1[1:, :] &= face_id[1:, :] == face_id[:-1, :]
        core1[:-1, :] &= face_id[:-1, :] == face_id[1:, :]
        core1[:, 1:] &= face_id[:, 1:] == face_id[:, :-1]
        core1[:, :-1] &= face_id[:, :-1] == face_id[:, 1:]
        core2 = core1.copy()
        core2[1:, :] &= core1[:-1, :]
        core2[:-1, :] &= core1[1:, :]
        core2[:, 1:] &= core1[:, :-1]
        core2[:, :-1] &= core1[:, 1:]
    else:
        core1[:] = False
        core2 = core1

    w_pix = np.ones((h2, w2), dtype=np.float64)
    w_pix[core1] = 2.5
    w_pix[core2] = 4.0
    if skel_2x is not None and skel_2x.shape == (h2, w2):
        # First-Class thin stroke spine pixels anchor on crisp ridge crest (both dark & colored lines)
        w_pix = np.where(skel_2x, np.maximum(w_pix, 4.0), w_pix)

    w_flat = w_pix.ravel()
    w_sum = np.maximum(np.bincount(fl, weights=w_flat, minlength=n_faces), 1.0)
    inv_w = 1.0 / w_sum
    c0 = np.zeros((n_faces, 3), dtype=np.float32)
    for ch in range(3):
        c0[:, ch] = (np.bincount(fl, weights=cln_f[:, ch] * w_flat, minlength=n_faces) * inv_w).astype(np.float32)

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

    return np.clip(np.rint(c), 0, 255).astype(np.uint8)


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
