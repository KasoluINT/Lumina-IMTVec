"""Sub-Pixel Neural Crest Projection & Foldover-Safe Half-Edge Junction Pinning (`core/layered/vector_snap.py`)."""
from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import gaussian_filter1d

from ..bezier import unit
from ..field_tracer_primitives import (
    bin_from_vec,
    sample_bilinear,
    sample_bin_ridge,
    sample_director_aligned,
    subpixel_boundary_dxdy_offset,
    subpixel_crest_normal_offset,
)
from ..v4_schema import DecodedV4Field


def _project_samples_onto_v4_crest(
    pts: np.ndarray,
    locked_mask: np.ndarray,
    v4: DecodedV4Field | None,
    w_1x: int,
    h_1x: int,
    *,
    is_closed: bool,
    is_ink_layer: bool,
    is_outer_ring: bool = True,
    touches_bg: bool = False,
    rf_luma: float = 128.0,
    lf_luma: float = 128.0,
    head_ink_valid: bool = True,
) -> tuple[np.ndarray, bool]:
    """Sub-pixel normal crest projection using `ridge_bins` (`ch 9..16`), `(dx, dy)` (`ch 4..5`),
    and nematic director `(tx, ty)` (`ch 6..7`) while preserving locked breakpoints & non-crossing.
    When `head_ink_valid == False`, disables `ridge_bins` orientation voting and proxy `ch 21..24`
    gates, retaining only damped `boundary`-weighted `(dx, dy)` offsets (`<= 0.25 px`).
    """
    if v4 is None or len(pts) < 7:
        return pts, False

    n = len(pts)
    normals = np.zeros((n, 2), dtype=np.float64)
    raw_off = np.zeros(n, dtype=np.float64)
    active = 0

    forbid_pos = (lf_luma >= 230.0) and (rf_luma <= 224.0)
    forbid_neg = (rf_luma >= 230.0) and (lf_luma <= 224.0)
    white_on_dark_bg = touches_bg and (min(rf_luma, lf_luma) <= 55.0) and (max(rf_luma, lf_luma) >= 238.0)

    for i in range(n):
        if locked_mask[i]:
            continue
        p_cur = pts[i]
        x0, y0 = float(p_cur[0]), float(p_cur[1])
        if x0 <= 0.35 or x0 >= w_1x - 0.35 or y0 <= 0.35 or y0 >= h_1x - 0.35:
            continue

        ic_val = 0.0
        bnd_val = 0.0
        if head_ink_valid:
            ic_val = sample_bilinear(v4.ink_cov, x0, y0)
            if is_ink_layer:
                if sample_bilinear(v4.ink_half_w, x0, y0) < 1.80:
                    continue
            else:
                if touches_bg and min(rf_luma, lf_luma) > 55.0 and ic_val >= 0.20:
                    continue
                if (not touches_bg) and ic_val >= 0.34 and sample_bilinear(v4.ink_half_w, x0, y0) < 1.65:
                    continue
        else:
            bnd_val = sample_bilinear(v4.boundary, x0, y0)
            if bnd_val < (0.48 if is_ink_layer else 0.38):
                continue

        if is_closed:
            v_geom = unit(pts[(i + 2) % n] - pts[(i - 2) % n])
        else:
            v_geom = unit(pts[min(n - 1, i + 2)] - pts[max(0, i - 2)])

        t_dir = sample_director_aligned(v4.tx, v4.ty, x0, y0, v_geom)
        v_tan = unit(0.45 * v_geom + 0.55 * t_dir) if float(t_dir @ v_geom) >= 0.78 else v_geom
        n_cur = np.array([-v_tan[1], v_tan[0]], dtype=np.float64)

        if head_ink_valid:
            b_cur = bin_from_vec(float(v_tan[0]), float(v_tan[1]))
            rb_min = 0.38 if is_ink_layer else 0.28
            if sample_bin_ridge(v4.ridge_bins, b_cur, x0, y0) < rb_min:
                continue
            off_c = subpixel_crest_normal_offset(v4, b_cur, p_cur, n_cur)
        else:
            off_c = subpixel_boundary_dxdy_offset(v4, p_cur, n_cur)

        if white_on_dark_bg:
            fg_0 = sample_bilinear(v4.fg_cov, x0, y0)
            fg_p = sample_bilinear(v4.fg_cov, x0 + 0.65 * n_cur[0], y0 + 0.65 * n_cur[1])
            fg_m = sample_bilinear(v4.fg_cov, x0 - 0.65 * n_cur[0], y0 - 0.65 * n_cur[1])
            dfg_dn = (fg_p - fg_m) / 1.30
            if abs(dfg_dn) >= 0.18:
                off_fg = float(np.clip((0.50 - fg_0) / dfg_dn, -0.35, 0.35))
                off_c = 0.45 * off_c + 0.55 * off_fg

        if abs(off_c) < 1e-4:
            continue

        if head_ink_valid:
            gain = 0.50 if is_ink_layer else 0.72
            max_lim = 0.20 if is_ink_layer else 0.35
        else:
            gain = 0.35 if is_ink_layer else 0.45
            max_lim = 0.18 if is_ink_layer else 0.25
        step_n = float(np.clip(gain * off_c, -max_lim, max_lim))

        if is_ink_layer and is_outer_ring:
            nx_p, ny_p = x0 + step_n * n_cur[0], y0 + step_n * n_cur[1]
            if head_ink_valid:
                if sample_bilinear(v4.ink_cov, nx_p, ny_p) > ic_val + 0.008:
                    continue
            else:
                if sample_bilinear(v4.boundary, nx_p, ny_p) < bnd_val - 0.04:
                    continue
        elif not is_ink_layer:
            if (forbid_pos and step_n > 0.0) or (forbid_neg and step_n < 0.0):
                if white_on_dark_bg:
                    in_sign = -1.0 if step_n > 0.0 else 1.0
                    fg_in = sample_bilinear(v4.fg_cov, x0 + in_sign * 2.8 * n_cur[0], y0 + in_sign * 2.8 * n_cur[1])
                    nx_p, ny_p = x0 + step_n * n_cur[0], y0 + step_n * n_cur[1]
                    if fg_in < 0.88 or sample_bilinear(v4.fg_cov, nx_p, ny_p) < 0.515:
                        continue
                else:
                    continue
            if touches_bg and min(rf_luma, lf_luma) >= 238.0 and max(rf_luma, lf_luma) >= 238.0:
                pass
            elif touches_bg and (rf_luma >= 238.0 or lf_luma >= 238.0) and min(rf_luma, lf_luma) > 55.0:
                # Dark shape on white canvas (`bg >= 238`): never shrink dark shape inward to expose white bg
                if (rf_luma >= 238.0 and lf_luma <= 218.0 and step_n < 0.0) or (lf_luma >= 238.0 and rf_luma <= 218.0 and step_n > 0.0):
                    continue

        normals[i] = n_cur
        raw_off[i] = step_n
        active += 1

    if active < 3:
        return pts, False

    mode_g = "wrap" if is_closed else "nearest"
    sm_off = gaussian_filter1d(raw_off, sigma=1.25, mode=mode_g)
    if np.any(locked_mask):
        taper = gaussian_filter1d((~locked_mask).astype(np.float64), sigma=1.8, mode=mode_g)
        taper[locked_mask] = 0.0
        sm_off = sm_off * taper

    if not is_closed:
        sm_off[0] = 0.0
        sm_off[-1] = 0.0

    max_shift = float(np.max(np.abs(sm_off)))
    if max_shift < 0.018:
        return pts, False

    out = pts + sm_off[:, None] * normals
    out[:, 0] = np.clip(out[:, 0], 0.0, float(w_1x))
    out[:, 1] = np.clip(out[:, 1], 0.0, float(h_1x))
    out[locked_mask] = pts[locked_mask]
    return out, True


def _pin_planar_junctions_subpixel(
    junc_vids: list[int],
    chains: list[tuple[list[int], int, int, bool]],
    stride: int,
    w_1x: int,
    h_1x: int,
    v4: DecodedV4Field | None,
) -> tuple[dict[int, np.ndarray], set[int]]:
    """Pin shared topological half-edge junctions onto sub-pixel `(x + 0.5 + dx, y + 0.5 + dy)`
    neural crests (`ch 4..5 dx, dy` + `ch 2 corner` + `ch 20 junction`) with foldover & lip guards."""
    junc_xy: dict[int, np.ndarray] = {}
    pinned_vids: set[int] = set()
    for jv in junc_vids:
        junc_xy[jv] = np.array([(jv % stride) * 0.5, (jv // stride) * 0.5], dtype=np.float64)

    if v4 is None or not junc_vids:
        return junc_xy, pinned_vids

    inc_info: dict[int, list[tuple[np.ndarray, bool]]] = {}
    for vids, rf, lf, is_free_loop in chains:
        if is_free_loop or len(vids) < 2:
            continue
        t_bg = (rf < 0) or (lf < 0)
        k_look = min(3, len(vids) - 1)
        v_s = vids[0]
        v_e = vids[-1]
        p_s_nb = np.array([(vids[k_look] % stride) * 0.5, (vids[k_look] // stride) * 0.5], dtype=np.float64)
        p_e_nb = np.array([(vids[-1 - k_look] % stride) * 0.5, (vids[-1 - k_look] // stride) * 0.5], dtype=np.float64)
        if v_s in junc_xy:
            inc_info.setdefault(v_s, []).append((p_s_nb, t_bg))
        if v_e in junc_xy and v_e != v_s:
            inc_info.setdefault(v_e, []).append((p_e_nb, t_bg))

    h, w = v4.boundary.shape[:2]
    for jv in junc_vids:
        p0 = junc_xy[jv]
        x0, y0 = float(p0[0]), float(p0[1])
        if x0 <= 0.35 or x0 >= w_1x - 0.35 or y0 <= 0.35 or y0 >= h_1x - 0.35:
            continue
        inc = inc_info.get(jv, [])
        if len(inc) < 2:
            continue
        if any(tb for _, tb in inc):
            continue

        sc_node = max(sample_bilinear(v4.junction, x0, y0), sample_bilinear(v4.corner, x0, y0))
        if sc_node < 0.24 or sample_bilinear(v4.boundary, x0, y0) < 0.24:
            continue

        cx = int(np.clip(math.floor(x0), 0, w - 1))
        cy = int(np.clip(math.floor(y0), 0, h - 1))
        w_sum = 0.0
        acc = np.zeros(2, dtype=np.float64)
        for oy in (-1, 0, 1):
            iy = cy + oy
            if iy < 0 or iy >= h:
                continue
            for ox in (-1, 0, 1):
                ix = cx + ox
                if ix < 0 or ix >= w:
                    continue
                nw = float(v4.junction[iy, ix]) + float(v4.corner[iy, ix]) + 0.35 * float(v4.boundary[iy, ix])
                if nw < 0.25:
                    continue
                px, py = ix + 0.5, iy + 0.5
                d2 = (px - x0) ** 2 + (py - y0) ** 2
                wt = nw * math.exp(-0.95 * d2)
                p_c = np.array([px + float(v4.dx[iy, ix]), py + float(v4.dy[iy, ix])], dtype=np.float64)
                w_sum += wt
                acc += wt * p_c
        if w_sum <= 1e-6:
            continue

        min_len = min(float(np.hypot(*(nb - p0))) for nb, _ in inc)
        if min_len < 0.65:
            continue
        max_r = min(0.42, 0.25 * min_len)
        delta = (acc / w_sum) - p0
        d_norm = float(np.hypot(delta[0], delta[1]))
        if d_norm < 0.02:
            continue
        if d_norm > max_r:
            delta = delta * (max_r / d_norm)
        p_new = np.array([
            float(np.clip(x0 + delta[0], 0.05, w_1x - 0.05)),
            float(np.clip(y0 + delta[1], 0.05, h_1x - 0.05)),
        ], dtype=np.float64)

        fold_ok = True
        old_angs: list[float] = []
        new_angs: list[float] = []
        for nb, _ in inc:
            vo = nb - p0
            vn = nb - p_new
            lo_v, ln_v = float(np.hypot(*vo)), float(np.hypot(*vn))
            if ln_v < 0.35 or float((vo @ vn) / max(lo_v * ln_v, 1e-9)) < 0.86:
                fold_ok = False
                break
            old_angs.append(math.atan2(float(vo[1]), float(vo[0])))
            new_angs.append(math.atan2(float(vn[1]), float(vn[0])))
        if not fold_ok:
            continue
        if len(inc) >= 3:
            ord_old = sorted(range(len(inc)), key=lambda k: old_angs[k])
            ord_new = sorted(range(len(inc)), key=lambda k: new_angs[k])
            n_i = len(inc)
            if not any(ord_new == ord_old[sh:] + ord_old[:sh] for sh in range(n_i)):
                continue

        junc_xy[jv] = p_new
        pinned_vids.add(jv)

    return junc_xy, pinned_vids
