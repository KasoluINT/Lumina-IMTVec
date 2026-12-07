"""Layer 2 Continuous `2x` sRGB Ink Field Extraction & Multi-Color Ribbon Compilation (`core/layered/ink_extract.py`)."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, find_objects, gaussian_filter1d
from skimage.measure import label as sk_label
from skimage.morphology import skeletonize

from . import (
    LayeredShapeRecord,
    _bfs_near_skel,
    _bridge_diagonal_4conn,
    _trace_skel_tangent,
    _union_find_merge_2x,
    oklab_dist_w,
)
from ..background import rgb_to_hex
from ..cavity_color import linear_to_srgb_u8, oklab_to_srgb_u8, srgb_to_linear, srgb_to_oklab
from ..v4_schema import DecodedV4Field
from .halfedge_compiler import _extract_component_bezier_shapes
from .source_ink import recover_source_ink_colour, source_dark_line_support


@dataclass
class InkLayerBundle:
    ink_anchor_rgb: np.ndarray
    ink_anchor_lin: np.ndarray
    ink_anchor_lab: np.ndarray
    ink_anchor_hex: str
    bnd_2x: np.ndarray
    ink_edge_2x: np.ndarray
    fg_cov_2x: np.ndarray
    alpha_srgb_2x: np.ndarray
    trough_2x: np.ndarray
    is_sep_ridge_2x: np.ndarray
    cnn_ink_sup: np.ndarray
    ink_mask_2x: np.ndarray
    n_healed_gaps: int
    ink_shapes: list[LayeredShapeRecord]
    vector_snapped_rings: int = 0
    source_guard_rejected_pixels: int = 0


def _heal_colinear_ink_gaps_2x(
    f_ink_2x: np.ndarray,
    trough_2x: np.ndarray,
    cnn_sup_2x: np.ndarray,
    l_2x: np.ndarray,
    forbid_mask: np.ndarray | None = None,
    max_gap: int = 8,
    bnd_2x: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    """Bridge short colinear AA dips strictly endpoint-to-endpoint along broken hairlines,
    never bridging stroke tips/hooks sideways across separation ridges."""
    h, w = f_ink_2x.shape
    out = f_ink_2x.copy()
    strong = out >= 0.46
    if not np.any(strong):
        return out, 0

    skel = skeletonize(strong)
    s_u8 = skel.astype(np.uint8)
    nbr = cv2.filter2D(s_u8, -1, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT) - s_u8
    ep_ys, ep_xs = np.where(skel & (nbr == 1))
    if len(ep_ys) == 0:
        return out, 0

    tangents: dict[tuple[int, int], tuple[float, float]] = {}
    for ey, ex in zip(ep_ys.tolist(), ep_xs.tolist()):
        t = _trace_skel_tangent(skel, ey, ex, max_steps=8)
        if t is not None:
            tangents[(ey, ex)] = t

    repaired_pairs: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    n_healed = 0
    for (ey, ex), (uy, ux) in tangents.items():
        y0, y1 = max(0, ey - max_gap), min(h, ey + max_gap + 1)
        x0, x1 = max(0, ex - max_gap), min(w, ex + max_gap + 1)
        sy_arr, sx_arr = np.where(skel[y0:y1, x0:x1])
        if len(sy_arr) == 0:
            continue
        near_same = _bfs_near_skel(skel, ey, ex, max_depth=max_gap + 6)

        best_cand = None
        best_sc = 1e9
        for ry, rx in zip(sy_arr.tolist(), sx_arr.tolist()):
            qy, qx = y0 + ry, x0 + rx
            if (qy, qx) in near_same or (qy, qx) not in tangents:
                continue
            dy, dx = float(qy - ey), float(qx - ex)
            dist = float(math.hypot(dy, dx))
            if dist < 2.0 or dist > float(max_gap):
                continue
            cos_a = (dy * uy + dx * ux) / dist
            cos_min = 0.90 if dist > 9.0 else 0.84
            turn_min = 0.80 if dist > 9.0 else 0.62
            if cos_a < cos_min:
                continue
            uqy, uqx = tangents[(qy, qx)]
            cos_b = -(dy * uqy + dx * uqx) / dist
            if cos_b < cos_min or -(uy * uqy + ux * uqx) < turn_min:
                continue
            sc = dist * (1.0 - 0.35 * min(cos_a, cos_b))
            if sc < best_sc:
                best_sc = sc
                best_cand = (qy, qx, dist)

        if best_cand is None:
            continue
        qy, qx, dist = best_cand
        pk = tuple(sorted(((ey, ex), (qy, qx))))
        if pk in repaired_pairs:
            continue

        dy, dx = float(qy - ey), float(qx - ex)
        ud_y, ud_x = dy / dist, dx / dist
        ny_p, nx_p = -ud_x, ud_y
        n_steps = max(4, int(math.ceil(dist * 1.4)))
        pts_b: list[tuple[int, int]] = []
        valid = True
        for k in range(1, n_steps):
            tf = k / float(n_steps)
            by, bx = ey + tf * dy, ex + tf * dx
            best_pt = None
            best_v = -1e9
            for off in (0.0, -1.0, 1.0):
                py = int(np.clip(round(by + off * ny_p), 0, h - 1))
                px = int(np.clip(round(bx + off * nx_p), 0, w - 1))
                if forbid_mask is not None and forbid_mask[py, px]:
                    continue
                if l_2x[py, px] > 0.82 and cnn_sup_2x[py, px] < 0.14 and (float(bnd_2x[py, px]) if bnd_2x is not None else 0.0) < 0.48:
                    continue
                b_val = float(bnd_2x[py, px]) if bnd_2x is not None else 0.0
                v = float(cnn_sup_2x[py, px]) + 1.8 * float(trough_2x[py, px]) + 0.45 * b_val - 0.05 * abs(off)
                if v > best_v:
                    best_v = v
                    best_pt = (py, px)
            if best_pt is None:
                valid = False
                break
            pts_b.append(best_pt)

        if not valid or not pts_b:
            continue
        pys = np.array([p[0] for p in pts_b], dtype=np.intp)
        pxs = np.array([p[1] for p in pts_b], dtype=np.intp)
        mean_cnn = float(np.mean(cnn_sup_2x[pys, pxs]))
        mean_tr = float(np.mean(trough_2x[pys, pxs]))
        mean_bnd = float(np.mean(bnd_2x[pys, pxs])) if bnd_2x is not None else 0.0
        ok_short = (dist <= 9.0) and (mean_cnn >= 0.16) and (mean_tr >= 0.045 or mean_cnn >= 0.26)
        ok_bnd = (mean_bnd >= 0.52) and (mean_cnn >= 0.06 or mean_tr >= 0.015)
        if not (ok_short or ok_bnd):
            continue

        for py, px in pts_b:
            for oy in (-1, 0, 1):
                for ox in (-1, 0, 1):
                    yy, xx = py + oy, px + ox
                    if 0 <= yy < h and 0 <= xx < w:
                        if forbid_mask is not None and forbid_mask[yy, xx]:
                            continue
                        w_r = 0.78 if (oy == 0 and ox == 0) else 0.54
                        if out[yy, xx] < w_r:
                            out[yy, xx] = w_r
        repaired_pairs.add(pk)
        n_healed += 1
    return out, n_healed


def _seal_t_junctions_for_partition_2x(
    ink_mask_2x: np.ndarray,
    cnn_sup_2x: np.ndarray,
    trough_2x: np.ndarray,
    max_step: int = 9,
) -> np.ndarray:
    """Close tiny <= 4.5 px (1x) open T-junction gaps in the partition fence so colors never leak."""
    h, w = ink_mask_2x.shape
    out = ink_mask_2x.copy()
    skel = skeletonize(out)
    s_u8 = skel.astype(np.uint8)
    nbr = cv2.filter2D(s_u8, -1, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT) - s_u8
    ep_ys, ep_xs = np.where(skel & (nbr == 1))
    for ey, ex in zip(ep_ys.tolist(), ep_xs.tolist()):
        t = _trace_skel_tangent(skel, ey, ex, max_steps=6)
        if t is None:
            continue
        vy, vx = t
        pts_gap = []
        hit = False
        for s in range(1, max_step + 1):
            py = int(round(ey + vy * s))
            px = int(round(ex + vx * s))
            if py < 0 or py >= h or px < 0 or px >= w:
                break
            if out[py, px]:
                if s >= 2:
                    hit = True
                break
            found_lat = False
            for oy, ox in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ly, lx = py + oy, px + ox
                if 0 <= ly < h and 0 <= lx < w and out[ly, lx] and s >= 2:
                    hit = True
                    found_lat = True
                    break
            if found_lat:
                break
            pts_gap.append((py, px))
        if hit and pts_gap:
            pys = [p[0] for p in pts_gap]
            pxs = [p[1] for p in pts_gap]
            req = 0.08 if len(pts_gap) <= 4 else 0.15
            if float(np.mean(cnn_sup_2x[pys, pxs])) >= req or float(np.mean(trough_2x[pys, pxs])) >= 0.04:
                for py, px in pts_gap:
                    out[py, px] = True
    return _bridge_diagonal_4conn(out, cnn_sup_2x + trough_2x)


def _discover_ink_anchor_from_v4(
    sr_2x: np.ndarray,
    lab_2x: np.ndarray,
    ink_cov_2x: np.ndarray,
) -> np.ndarray:
    solid = ink_cov_2x >= 0.70
    if np.any(solid):
        dt = distance_transform_edt(solid)
        core = solid & (dt >= 2.0)
        if int(core.sum()) < 24:
            core = solid & (dt >= 1.0)
        if int(core.sum()) >= 12:
            lab_c = lab_2x[core]
            rgb_c = sr_2x[core]
            dark_m = (lab_c[:, 0] <= 0.36) & (np.hypot(lab_c[:, 1], lab_c[:, 2]) <= 0.065)
            if int(dark_m.sum()) >= 12:
                rgb_d = rgb_c[dark_m]
                lab_d = lab_c[dark_m]
                ord_i = np.argsort(lab_d[:, 0], kind="mergesort")
                lo = int(0.15 * len(ord_i))
                hi = max(lo + 1, int(math.ceil(0.60 * len(ord_i))))
                return np.clip(np.rint(np.mean(rgb_d[ord_i[lo:hi]].astype(np.float64), axis=0)), 0, 255).astype(np.uint8)
    return np.array([24, 16, 16], dtype=np.uint8)


def _partition_ink_ribbons_by_color_2x(
    ink_mask_2x: np.ndarray,
    f_ink_2x: np.ndarray,
    sr_2x: np.ndarray,
    lab_2x: np.ndarray,
    ink_anchor_rgb: np.ndarray,
    ink_anchor_lin: np.ndarray,
    ink_anchor_lab: np.ndarray,
    base_bg_rgb: np.ndarray,
) -> tuple[np.ndarray, dict[int, np.ndarray], set[int]]:
    """Keep monochrome ink networks as unified ribbons, splitting ONLY at real ink-color transitions."""
    h2, w2 = ink_mask_2x.shape
    if not np.any(ink_mask_2x):
        return np.zeros((h2, w2), dtype=np.int32), {}, set()

    skel = skeletonize(ink_mask_2x)
    lm_cc = sk_label(ink_mask_2x, connectivity=2)
    has_sk = np.zeros(int(lm_cc.max()) + 1, dtype=bool)
    has_sk[lm_cc[skel]] = True
    if np.any(~has_sk[1:]):
        skel |= (~has_sk[lm_cc]) & ink_mask_2x

    sk_u8 = skel.astype(np.uint8)
    sk_deg = cv2.filter2D(sk_u8, -1, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT) - sk_u8
    br_mask = skel & (sk_deg < 3)
    br_cc = sk_label(br_mask, connectivity=2)
    n_br = int(br_cc.max())
    sk_seg = br_cc.astype(np.int32)
    next_id = n_br + 1

    if n_br > 0:
        br_areas = np.bincount(br_cc.ravel(), minlength=n_br + 1)
        br_objs = find_objects(br_cc)
        win = 11
        nbr8 = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
        for bid in range(1, n_br + 1):
            if int(br_areas[bid]) < 24:
                continue
            sl = br_objs[bid - 1]
            if sl is None:
                continue
            ys_l, xs_l = np.where(br_cc[sl] == bid)
            y_off, x_off = int(sl[0].start), int(sl[1].start)
            pix = {(int(y) + y_off, int(x) + x_off) for y, x in zip(ys_l, xs_l)}
            if len(pix) <= 2 * win + 2:
                continue
            adj_b = {p: [(p[0] + dy, p[1] + dx) for dy, dx in nbr8 if (p[0] + dy, p[1] + dx) in pix] for p in pix}
            ends = [p for p, nbs in adj_b.items() if len(nbs) <= 1]
            start_p = min(ends) if ends else min(pix)
            is_closed = len(ends) == 0
            ord_pts = [start_p]
            vis_p = {start_p}
            cur = start_p
            while True:
                nxt = next((q for q in adj_b[cur] if q not in vis_p), None)
                if nxt is None:
                    break
                vis_p.add(nxt)
                ord_pts.append(nxt)
                cur = nxt
            if len(ord_pts) <= 2 * win + 2:
                continue
            oy = np.array([p[0] for p in ord_pts], dtype=np.intp)
            ox = np.array([p[1] for p in ord_pts], dtype=np.intp)
            c_sm = gaussian_filter1d(lab_2x[oy, ox], 6.0, axis=0, mode="wrap" if is_closed else "nearest")
            d_w = oklab_dist_w(c_sm[2 * win :], c_sm[: -2 * win], chroma_weight=2.0)
            d_ab = np.hypot(c_sm[2 * win :, 1] - c_sm[: -2 * win, 1], c_sm[2 * win :, 2] - c_sm[: -2 * win, 2])
            max_ch = np.maximum(
                np.hypot(c_sm[2 * win :, 1], c_sm[2 * win :, 2]),
                np.hypot(c_sm[: -2 * win, 1], c_sm[: -2 * win, 2]),
            )
            cand_k = [
                k + win
                for k in range(1, len(d_w) - 1)
                if d_w[k] >= 0.42
                and (d_ab[k] >= 0.045 or max_ch[k] >= 0.058 or d_w[k] >= 0.72)
                and d_w[k] >= d_w[k - 1]
                and d_w[k] >= d_w[k + 1]
            ]
            if cand_k:
                cand_k.sort(key=lambda k: -float(d_w[k - win]))
                cuts: list[int] = []
                for k in cand_k:
                    if all(abs(k - c0) >= 2 * win for c0 in cuts):
                        cuts.append(k)
                if cuts:
                    cuts.sort()
                    bounds = [0] + cuts + [len(ord_pts)]
                    for p_i in range(1, len(bounds) - 1):
                        for py, px in ord_pts[bounds[p_i] : bounds[p_i + 1]]:
                            sk_seg[py, px] = next_id
                        next_id += 1

    only_j = skel & (sk_seg == 0)
    if np.any(only_j):
        j_cc = sk_label(only_j, connectivity=2)
        sk_seg[only_j] = j_cc[only_j] + (next_id - 1)

    _, (ny, nx) = distance_transform_edt(~(sk_seg > 0), return_indices=True)
    comp = np.zeros((h2, w2), dtype=np.int32)
    comp[ink_mask_2x] = sk_seg[ny[ink_mask_2x], nx[ink_mask_2x]]
    comp = sk_label(comp, connectivity=1)
    comp[~ink_mask_2x] = 0

    n_c = int(comp.max()) + 1
    w_px = np.where(skel, 8.0, 1.0).astype(np.float32) * np.maximum(f_ink_2x, 0.15) * ink_mask_2x
    w_sum = np.bincount(comp.ravel(), weights=w_px.ravel(), minlength=n_c)
    c_lab = np.stack([
        np.bincount(comp.ravel(), weights=(lab_2x[:, :, ch] * w_px).ravel(), minlength=n_c) / np.maximum(w_sum, 1e-6)
        for ch in range(3)
    ], axis=1).astype(np.float32)

    # Root-color-guarded union-find merge for ink ribbons:
    # 1) Merge real branches (>= 12 px) using LIVE weighted root colors so tiny junction
    #    pixels cannot act as stepping stones chaining vivid colored strokes into black ink.
    # 2) Attach remaining tiny (< 12 px) junction slivers to their single closest-color neighbor.
    areas_c = np.bincount(comp.ravel(), minlength=n_c).astype(np.int64)
    pairs_c: list[np.ndarray] = []
    for ca_s, cb_s in ((comp[:, :-1], comp[:, 1:]), (comp[:-1, :], comp[1:, :])):
        df_s = (ca_s != cb_s) & (ca_s > 0) & (cb_s > 0)
        if np.any(df_s):
            ua = np.minimum(ca_s[df_s], cb_s[df_s]).astype(np.int64)
            ub = np.maximum(ca_s[df_s], cb_s[df_s]).astype(np.int64)
            pairs_c.append((ua << 32) | ub)
    if pairs_c:
        edges_c = np.unique(np.concatenate(pairs_c))
        ea_c = (edges_c >> 32).astype(np.int32)
        eb_c = (edges_c & 0xFFFFFFFF).astype(np.int32)
        de_init = oklab_dist_w(c_lab[ea_c], c_lab[eb_c], chroma_weight=2.0)

        parent_c = np.arange(n_c, dtype=np.int32)
        area_cur = areas_c.copy()
        w_cur = np.maximum(w_sum.astype(np.float64), 1e-6)
        lab_cur = c_lab.astype(np.float64).copy()

        def _find_c(x: int) -> int:
            while parent_c[x] != x:
                parent_c[x] = parent_c[parent_c[x]]
                x = int(parent_c[x])
            return x

        def _unite_c(ru: int, rv: int) -> None:
            if area_cur[ru] < area_cur[rv]:
                ru, rv = rv, ru
            wt = w_cur[ru] + w_cur[rv]
            lab_cur[ru] = (w_cur[ru] * lab_cur[ru] + w_cur[rv] * lab_cur[rv]) / wt
            w_cur[ru] = wt
            area_cur[ru] += area_cur[rv]
            parent_c[rv] = ru

        min_tiny_abs = 12
        for idx in np.argsort(de_init):
            ru = _find_c(int(ea_c[idx]))
            rv = _find_c(int(eb_c[idx]))
            if ru == rv:
                continue
            min_a = min(int(area_cur[ru]), int(area_cur[rv]))
            if min_a < min_tiny_abs:
                continue
            lu, au, bu = float(lab_cur[ru, 0]), float(lab_cur[ru, 1]), float(lab_cur[ru, 2])
            lv_, av, bv = float(lab_cur[rv, 0]), float(lab_cur[rv, 1]), float(lab_cur[rv, 2])
            d_ab = math.hypot(au - av, bu - bv)
            de_root = math.hypot(lu - lv_, 2.0 * d_ab)
            ch_u = math.hypot(au, bu)
            ch_v = math.hypot(av, bv)
            # Never merge a vivid chromatic ribbon into a dark/neutral ink network
            if max(ch_u, ch_v) >= 0.085 and min(ch_u, ch_v) < 0.055 and (abs(lu - lv_) >= 0.16 or d_ab >= 0.085):
                continue
            if (
                (de_root < 0.22 and d_ab < 0.095)
                or (min_a < 900 and de_root < 0.28 and d_ab < 0.105)
                or (min_a < 260 and de_root < 0.36 and d_ab < 0.12)
            ):
                _unite_c(ru, rv)

        # Pass 2: attach tiny (< 12 px) junction slivers to their single closest-color neighbor root
        tiny_best: dict[int, tuple[float, int]] = {}
        for u_raw, v_raw in zip(ea_c.tolist(), eb_c.tolist()):
            ru = _find_c(u_raw)
            rv = _find_c(v_raw)
            if ru == rv:
                continue
            lu, au, bu = float(lab_cur[ru, 0]), float(lab_cur[ru, 1]), float(lab_cur[ru, 2])
            lv_, av, bv = float(lab_cur[rv, 0]), float(lab_cur[rv, 1]), float(lab_cur[rv, 2])
            de_root = math.hypot(lu - lv_, 2.0 * math.hypot(au - av, bu - bv))
            if area_cur[ru] < min_tiny_abs and area_cur[rv] >= min_tiny_abs:
                prev = tiny_best.get(ru)
                if prev is None or de_root < prev[0]:
                    tiny_best[ru] = (de_root, rv)
            elif area_cur[rv] < min_tiny_abs and area_cur[ru] >= min_tiny_abs:
                prev = tiny_best.get(rv)
                if prev is None or de_root < prev[0]:
                    tiny_best[rv] = (de_root, ru)
        for tiny_r, (_, target_r) in tiny_best.items():
            rt = _find_c(target_r)
            if tiny_r != rt:
                parent_c[tiny_r] = rt

        lut_c = np.array([_find_c(k) for k in range(n_c)], dtype=np.int32)
        comp = np.where(ink_mask_2x, lut_c[comp], 0)
    # Reconnect 4-adjacent low-chroma monochrome fragments separated only by AA tapering `dL` across junctions
    n_c2 = int(comp.max()) + 1
    if n_c2 > 2:
        w_sum2 = np.bincount(comp.ravel(), weights=w_px.ravel(), minlength=n_c2)
        c_lab2 = np.stack([
            np.bincount(comp.ravel(), weights=(lab_2x[:, :, ch] * w_px).ravel(), minlength=n_c2) / np.maximum(w_sum2, 1e-6)
            for ch in range(3)
        ], axis=1).astype(np.float32)
        c_ch2 = np.hypot(c_lab2[:, 1], c_lab2[:, 2])
        adj_pairs: list[np.ndarray] = []
        for ca_s, cb_s in ((comp[:, :-1], comp[:, 1:]), (comp[:-1, :], comp[1:, :])):
            df_s = (ca_s != cb_s) & (ca_s > 0) & (cb_s > 0)
            if np.any(df_s):
                ua = np.minimum(ca_s[df_s], cb_s[df_s]).astype(np.int64)
                ub = np.maximum(ca_s[df_s], cb_s[df_s]).astype(np.int64)
                adj_pairs.append((ua << 32) | ub)
        if adj_pairs:
            u_edges = np.unique(np.concatenate(adj_pairs))
            parent_m = np.arange(n_c2, dtype=np.int32)
            def _find_m(x: int) -> int:
                while parent_m[x] != x:
                    parent_m[x] = parent_m[parent_m[x]]
                    x = int(parent_m[x])
                return x
            for ek in u_edges.tolist():
                ru = _find_m(int(ek >> 32))
                rv = _find_m(int(ek & 0xFFFFFFFF))
                if ru == rv:
                    continue
                if c_ch2[ru] < 0.048 and c_ch2[rv] < 0.048:
                    dab = math.hypot(float(c_lab2[ru, 1] - c_lab2[rv, 1]), float(c_lab2[ru, 2] - c_lab2[rv, 2]))
                    dl = abs(float(c_lab2[ru, 0] - c_lab2[rv, 0]))
                    if dab < 0.028 and dl <= 0.18:
                        parent_m[max(ru, rv)] = min(ru, rv)
            lut_m = np.array([_find_m(k) for k in range(n_c2)], dtype=np.int32)
            comp = np.where(ink_mask_2x, lut_m[comp], 0)
    _, inv = np.unique(comp[ink_mask_2x], return_inverse=True)
    comp_clean = np.zeros((h2, w2), dtype=np.int32)
    comp_clean[ink_mask_2x] = inv + 1
    n_final = int(comp_clean.max())

    dt_ink = distance_transform_edt(ink_mask_2x)
    objs = find_objects(comp_clean)
    k9 = np.ones((9, 9), np.uint8)
    k3 = np.ones((3, 3), np.uint8)
    ink_rgbs: dict[int, np.ndarray] = {}
    aa_anchor_cids: set[int] = set()

    for cid in range(1, n_final + 1):
        sl = objs[cid - 1]
        if sl is None:
            continue
        y0 = max(0, sl[0].start - 5)
        y1 = min(h2, sl[0].stop + 5)
        x0 = max(0, sl[1].start - 5)
        x1 = min(w2, sl[1].stop + 5)
        m_c = comp_clean[y0:y1, x0:x1] == cid
        if not np.any(m_c):
            continue
        dt_sub = dt_ink[y0:y1, x0:x1]
        max_dt_c = float(dt_sub[m_c].max())
        core = m_c & (dt_sub >= min(2.4, max(1.0, 0.45 * max_dt_c)))
        if int(core.sum()) < 6:
            core = m_c & skel[y0:y1, x0:x1]
        if int(core.sum()) < 3:
            core = m_c

        ring = (cv2.dilate(m_c.astype(np.uint8), k9) > 0) & (~(cv2.dilate(m_c.astype(np.uint8), k3) > 0)) & (~ink_mask_2x[y0:y1, x0:x1])
        if np.any(ring):
            r_rgb = sr_2x[y0:y1, x0:x1][ring]
            r_lab = lab_2x[y0:y1, x0:x1][ring]
            r_ord = np.argsort(r_lab[:, 0], kind="mergesort")
            sur_rgb = np.clip(np.rint(np.median(r_rgb[r_ord[len(r_ord) // 2 :]].astype(np.float64), axis=0)), 0, 255).astype(np.uint8)
            sur_l = float(np.median(r_lab[r_ord[len(r_ord) // 2 :], 0]))
        else:
            sur_rgb = base_bg_rgb.copy()
            sur_l = float(srgb_to_oklab(sur_rgb[None, None, :])[0, 0, 0])

        rgb_pts = sr_2x[y0:y1, x0:x1][core]
        lab_pts = lab_2x[y0:y1, x0:x1][core]
        med_l = float(np.median(lab_pts[:, 0]))
        ord_l = np.argsort(lab_pts[:, 0], kind="mergesort")
        ch_pts = np.hypot(lab_pts[:, 1], lab_pts[:, 2])
        med_ch = float(np.median(ch_pts))
        p75_ch = float(np.percentile(ch_pts, 75))
        if med_ch >= 0.045 or p75_ch >= 0.065:
            # Chromatic ink stroke: extract its most prominent/salient core color
            # (top 40% highest-chroma core pixels) rather than forcing it to global black.
            ord_ch = np.argsort(ch_pts, kind="mergesort")
            lo_ch = min(len(ord_ch) - 1, int(0.60 * len(ord_ch)))
            ink_rgbs[cid] = np.clip(
                np.rint(np.median(rgb_pts[ord_ch[lo_ch:]].astype(np.float64), axis=0)), 0, 255
            ).astype(np.uint8)
        elif med_l > 0.24 and not (sur_l <= 0.36 and med_l > sur_l + 0.12):
            # Medium/light grey or slate-blue ink stroke (e.g. satin fold lines):
            # sample its actual core color directly instead of snapping to global black.
            ink_rgbs[cid] = np.clip(
                np.rint(np.median(rgb_pts.astype(np.float64), axis=0)), 0, 255
            ).astype(np.uint8)
        elif sur_l <= 0.36 and med_l > sur_l + 0.12:
            lo_k = int(0.68 * len(ord_l))
            tr_rgb = np.clip(np.rint(np.mean(rgb_pts[ord_l[lo_k:]].astype(np.float64), axis=0)), 0, 255).astype(np.uint8)
            ink_rgbs[cid] = recover_source_ink_colour(tr_rgb, sur_rgb, ink_anchor_rgb, ink_anchor_lin, ink_anchor_lab, lab_pts)
        else:
            hi_k = max(1, int(math.ceil(0.32 * len(ord_l))))
            tr_rgb = np.clip(np.rint(np.mean(rgb_pts[ord_l[:hi_k]].astype(np.float64), axis=0)), 0, 255).astype(np.uint8)
            res_rgb = recover_source_ink_colour(tr_rgb, sur_rgb, ink_anchor_rgb, ink_anchor_lin, ink_anchor_lab, lab_pts)
            sur_lab = srgb_to_oklab(sur_rgb[None, None, :])[0, 0]
            tr_lab = srgb_to_oklab(tr_rgb[None, None, :])[0, 0]
            d_ab_sur = math.hypot(float(tr_lab[1] - sur_lab[1]), float(tr_lab[2] - sur_lab[2]))
            tr_ch = math.hypot(float(tr_lab[1]), float(tr_lab[2]))
            if d_ab_sur <= 0.028 and tr_ch <= 0.045:
                is_aa_ray = False
                if float(ink_anchor_lab[0]) <= 0.26 and max_dt_c <= 2.3 and sur_l >= 0.58 and (sur_l - float(tr_lab[0])) >= 0.11:
                    t_lin = srgb_to_linear(tr_rgb[None, :])[0]
                    b_lin = srgb_to_linear(sur_rgb[None, :])[0]
                    v_lin = ink_anchor_lin - b_lin
                    v2 = float(np.dot(v_lin, v_lin))
                    if v2 > 1e-6:
                        alpha_ray = float(np.dot(t_lin - b_lin, v_lin) / v2)
                        if 0.08 <= alpha_ray <= 1.20:
                            pred_lin = np.clip(b_lin + np.clip(alpha_ray, 0.0, 1.0) * v_lin, 0.0, 1.0)
                            pred_u8 = linear_to_srgb_u8(pred_lin[None, :])[0]
                            pred_lab = srgb_to_oklab(pred_u8[None, None, :])[0, 0]
                            if float(oklab_dist_w(tr_lab, pred_lab, chroma_weight=2.0)) <= 0.045:
                                aa_anchor_cids.add(cid)
                                is_aa_ray = True
                if not is_aa_ray:
                    res_lab = srgb_to_oklab(res_rgb[None, None, :])[0, 0].copy()
                    res_lab[1] = float(ink_anchor_lab[1])
                    res_lab[2] = float(ink_anchor_lab[2])
                    res_rgb = oklab_to_srgb_u8(res_lab[None, :])[0]
            ink_rgbs[cid] = res_rgb

    return comp_clean, ink_rgbs, aa_anchor_cids


def _sample_f32(img: np.ndarray, y: np.ndarray, x: np.ndarray) -> np.ndarray:
    return cv2.remap(img, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _heal_1d_skeleton_gaps_2x(
    skel: np.ndarray,
    ctr_2x: np.ndarray,
    bnd_2x: np.ndarray,
    forbid_mask: np.ndarray,
    *,
    max_ee_gap: int = 22,
    max_et_gap: int = 14,
) -> tuple[np.ndarray, int]:
    """Heal broken 1D skeleton gaps (endpoint-to-endpoint smooth Hermite & endpoint-to-trunk T-close)
    BEFORE width expansion, strictly forbidding bridges across `forbid_mask` (e.g. highlights)."""
    h2, w2 = skel.shape
    out = skel.copy()
    if not np.any(out):
        return out, 0

    sk_u8 = out.astype(np.uint8)
    deg = cv2.filter2D(sk_u8, -1, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT) - sk_u8
    ey, ex = np.where(out & (deg == 1))
    if len(ey) == 0:
        return out, 0

    nbr8 = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
    endpoints: list[tuple[int, int, float, float]] = []
    for y0, x0 in zip(ey.tolist(), ex.tolist()):
        cur = (y0, x0)
        vis = {cur}
        chain = [cur]
        for _ in range(8):
            nxt = None
            for dy, dx in nbr8:
                ny, nx = cur[0] + dy, cur[1] + dx
                if 0 <= ny < h2 and 0 <= nx < w2 and out[ny, nx] and (ny, nx) not in vis:
                    nxt = (ny, nx)
                    break
            if nxt is None:
                break
            vis.add(nxt)
            chain.append(nxt)
            cur = nxt
            if deg[ny, nx] >= 3:
                break
        if len(chain) < 3:
            continue
        ty = float(chain[0][0] - chain[-1][0])
        tx = float(chain[0][1] - chain[-1][1])
        tn = math.hypot(tx, ty)
        if tn < 1e-4:
            continue
        endpoints.append((y0, x0, ty / tn, tx / tn))

    n_ep = len(endpoints)
    used_ep = [False] * n_ep
    n_healed = 0

    def _draw_hermite(y0: int, x0: int, ty0: float, tx0: float, y1: int, x1: int, ty1: float, tx1: float) -> list[tuple[int, int]]:
        dist = math.hypot(x1 - x0, y1 - y0)
        steps = max(4, int(math.ceil(dist * 2.0)))
        hl = dist * 0.45
        pts = []
        seen = set()
        for k in range(1, steps):
            u = k / float(steps)
            u2 = u * u
            u3 = u2 * u
            h00 = 2 * u3 - 3 * u2 + 1
            h10 = u3 - 2 * u2 + u
            h01 = -2 * u3 + 3 * u2
            h11 = u3 - u2
            py = int(round(h00 * y0 + h10 * (hl * ty0) + h01 * y1 + h11 * (hl * (-ty1))))
            px = int(round(h00 * x0 + h10 * (hl * tx0) + h01 * x1 + h11 * (hl * (-tx1))))
            if 0 <= py < h2 and 0 <= px < w2 and (py, px) not in seen:
                seen.add((py, px))
                pts.append((py, px))
        return pts

    cands = []
    for i in range(n_ep):
        y0, x0, ty0, tx0 = endpoints[i]
        for j in range(i + 1, n_ep):
            y1, x1, ty1, tx1 = endpoints[j]
            dy, dx = float(y1 - y0), float(x1 - x0)
            dist = math.hypot(dx, dy)
            if dist < 2.0 or dist > max_ee_gap:
                continue
            uy, ux = dy / dist, dx / dist
            c0 = ty0 * uy + tx0 * ux
            c1 = -(ty1 * uy + tx1 * ux)
            if c0 >= 0.78 and c1 >= 0.78:
                cands.append((dist / max(0.5 * (c0 + c1), 0.1), i, j))
    cands.sort(key=lambda t: t[0])

    for _, i, j in cands:
        if used_ep[i] or used_ep[j]:
            continue
        y0, x0, ty0, tx0 = endpoints[i]
        y1, x1, ty1, tx1 = endpoints[j]
        pts = _draw_hermite(y0, x0, ty0, tx0, y1, x1, ty1, tx1)
        if not pts:
            continue
        pys = [p[0] for p in pts]
        pxs = [p[1] for p in pts]
        if np.any(forbid_mask[pys, pxs]):
            continue
        if float(np.mean(bnd_2x[pys, pxs])) >= 0.30 or float(np.mean(ctr_2x[pys, pxs])) >= 0.10:
            for py, px in pts:
                out[py, px] = True
            used_ep[i] = True
            used_ep[j] = True
            n_healed += 1

    for i in range(n_ep):
        if used_ep[i]:
            continue
        y0, x0, ty0, tx0 = endpoints[i]
        hit = None
        pts = []
        for s in range(2, max_et_gap + 1):
            py = int(round(y0 + ty0 * s))
            px = int(round(x0 + tx0 * s))
            if not (0 <= py < h2 and 0 <= px < w2):
                break
            if forbid_mask[py, px]:
                pts = []
                break
            if out[py, px] and s >= 3:
                hit = (py, px)
                break
            pts.append((py, px))
        if hit is not None and pts:
            pys = [p[0] for p in pts]
            pxs = [p[1] for p in pts]
            if float(np.mean(bnd_2x[pys, pxs])) >= 0.32 or float(np.mean(ctr_2x[pys, pxs])) >= 0.12:
                for py, px in pts:
                    out[py, px] = True
                used_ep[i] = True
                n_healed += 1

    return skeletonize(out), n_healed


def _measure_2c_smooth_halfwidth_2x(
    skel: np.ndarray,
    ink_edge_2x: np.ndarray,
    nx2: np.ndarray,
    ny2: np.ndarray,
    hw_min_1x: float,
    hw_max_1x: float,
    weak_weight: float = 0.65,
    smooth_sigma_s: float = 9.0,
    max_slope_per_px: float = 0.035,
) -> np.ndarray:
    """Measure stroke half-width weakly guided by `2c (v4.ink_edge)` along the normal `(-ty, tx)`,
    clamped to `[hw_min_1x, hw_max_1x]`, then smoothed strictly along 1D skeleton arclength with
    slope clamping so ZERO staircase width jumps can ever occur."""
    h2, w2 = skel.shape
    hw_min_2x = hw_min_1x * 2.0
    hw_max_2x = hw_max_1x * 2.0
    hw_mid_2x = 0.5 * (hw_min_2x + hw_max_2x)
    hw_map = np.full((h2, w2), hw_mid_2x, dtype=np.float32)
    if not np.any(skel):
        return hw_map

    sy, sx = np.where(skel)
    snx = nx2[sy, sx]
    sny = ny2[sy, sx]
    edge_sm = cv2.GaussianBlur(ink_edge_2x, (0, 0), 0.8)

    r_min = max(1.0, hw_min_2x * 0.75)
    r_max = min(14.0, hw_max_2x * 1.45)
    radii = np.linspace(r_min, r_max, 18, dtype=np.float32)

    best_ep = np.full(len(sy), -1.0, dtype=np.float32)
    best_rp = np.full(len(sy), hw_mid_2x, dtype=np.float32)
    best_em = np.full(len(sy), -1.0, dtype=np.float32)
    best_rm = np.full(len(sy), hw_mid_2x, dtype=np.float32)

    sy_f = sy.astype(np.float32)
    sx_f = sx.astype(np.float32)
    for r in radii.tolist():
        yp = np.clip(np.rint(sy_f + sny * r).astype(np.intp), 0, h2 - 1)
        xp = np.clip(np.rint(sx_f + snx * r).astype(np.intp), 0, w2 - 1)
        vp = edge_sm[yp, xp]
        mp = vp > best_ep
        best_ep[mp] = vp[mp]
        best_rp[mp] = r

        ym = np.clip(np.rint(sy_f - sny * r).astype(np.intp), 0, h2 - 1)
        xm = np.clip(np.rint(sx_f - snx * r).astype(np.intp), 0, w2 - 1)
        vm = edge_sm[ym, xm]
        mm = vm > best_em
        best_em[mm] = vm[mm]
        best_rm[mm] = r

    conf_2c = np.clip(np.minimum(best_ep, best_em) / 0.65, 0.0, 1.0) * weak_weight
    raw_2c_hw = 0.5 * (best_rp + best_rm)
    hw_raw_pts = np.clip((1.0 - conf_2c) * hw_mid_2x + conf_2c * raw_2c_hw, hw_min_2x, hw_max_2x)
    hw_map[sy, sx] = hw_raw_pts

    sk_u8 = skel.astype(np.uint8)
    deg = cv2.filter2D(sk_u8, -1, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT) - sk_u8
    br_mask = skel & (deg < 3)
    br_cc = sk_label(br_mask, connectivity=2)
    n_br = int(br_cc.max())
    nbr8 = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
    if n_br > 0:
        objs = find_objects(br_cc)
        for bid in range(1, n_br + 1):
            sl = objs[bid - 1]
            if sl is None:
                continue
            ys_l, xs_l = np.where(br_cc[sl] == bid)
            if len(ys_l) < 4:
                continue
            y_off, x_off = int(sl[0].start), int(sl[1].start)
            pix = {(int(y) + y_off, int(x) + x_off) for y, x in zip(ys_l, xs_l)}
            adj = {p: [(p[0] + dy, p[1] + dx) for dy, dx in nbr8 if (p[0] + dy, p[1] + dx) in pix] for p in pix}
            ends = [p for p, nbs in adj.items() if len(nbs) <= 1]
            start_p = min(ends) if ends else min(pix)
            is_closed = len(ends) == 0
            ord_pts = [start_p]
            vis = {start_p}
            cur = start_p
            while True:
                nxt = next((q for q in adj[cur] if q not in vis), None)
                if nxt is None:
                    break
                vis.add(nxt)
                ord_pts.append(nxt)
                cur = nxt
            oy = np.array([p[0] for p in ord_pts], dtype=np.intp)
            ox = np.array([p[1] for p in ord_pts], dtype=np.intp)
            vals = hw_map[oy, ox].astype(np.float64)
            sm = gaussian_filter1d(vals, sigma=smooth_sigma_s, mode="wrap" if is_closed else "nearest")
            for k in range(1, len(sm)):
                sm[k] = min(sm[k], sm[k - 1] + max_slope_per_px)
                sm[k] = max(sm[k], sm[k - 1] - max_slope_per_px)
            for k in range(len(sm) - 2, -1, -1):
                sm[k] = min(sm[k], sm[k + 1] + max_slope_per_px)
                sm[k] = max(sm[k], sm[k + 1] - max_slope_per_px)
            hw_map[oy, ox] = np.clip(sm, hw_min_2x, hw_max_2x).astype(np.float32)

    jy, jx = np.where(skel & (deg >= 3))
    for yj, xj in zip(jy.tolist(), jx.tolist()):
        nb_v = [float(hw_map[yj + dy, xj + dx]) for dy, dx in nbr8 if 0 <= yj + dy < h2 and 0 <= xj + dx < w2 and br_mask[yj + dy, xj + dx]]
        if nb_v:
            hw_map[yj, xj] = float(np.mean(nb_v))

    return hw_map


def build_continuous_ink_layer_2x(
    sr_2x: np.ndarray,
    lab_2x: np.ndarray,
    v4: DecodedV4Field,
    base_bg_rgb: np.ndarray,
    w: int,
    h: int,
    *,
    bezier_tol: float,
    head_ink_valid: bool,
    force_21ch_fallback: bool,
    target_colors: int = 128,
    grad_mask_2x: np.ndarray | None = None,
    ink_width_range: tuple[float, float] | None = (1.4, 3.3),
    prog_cb: Callable[[float, str], None],
) -> InkLayerBundle:
    """Build the continuous `2x` sRGB-calibrated ink field and compile Layer-2 closed ink shapes."""
    h2, w2 = h * 2, w * 2
    l_2x = lab_2x[:, :, 0]

    bnd_2x = cv2.resize(v4.boundary, (w2, h2), interpolation=cv2.INTER_LINEAR)
    ink_cov_2x = cv2.resize(v4.ink_cov, (w2, h2), interpolation=cv2.INTER_LINEAR)
    ink_edge_2x = cv2.resize(v4.ink_edge, (w2, h2), interpolation=cv2.INTER_LINEAR)
    ink_ctr_2x = cv2.resize(v4.ink_center, (w2, h2), interpolation=cv2.INTER_LINEAR)
    fg_cov_2x = cv2.resize(v4.fg_cov, (w2, h2), interpolation=cv2.INTER_LINEAR)
    slit_2x = cv2.resize(v4.slit, (w2, h2), interpolation=cv2.INTER_LINEAR)
    ink_hw_2x = cv2.resize(v4.ink_half_w, (w2, h2), interpolation=cv2.INTER_LINEAR)
    thk_2x = cv2.resize(v4.thickness, (w2, h2), interpolation=cv2.INTER_LINEAR)

    ink_anchor_rgb = _discover_ink_anchor_from_v4(sr_2x, lab_2x, ink_cov_2x)
    ink_anchor_lin = srgb_to_linear(ink_anchor_rgb[None, :])[0]
    ink_anchor_lab = srgb_to_oklab(ink_anchor_rgb[None, None, :])[0, 0]
    ink_anchor_hex = rgb_to_hex(ink_anchor_rgb)

    y_srgb_2x = (
        0.299 * sr_2x[:, :, 0].astype(np.float32)
        + 0.587 * sr_2x[:, :, 1].astype(np.float32)
        + 0.114 * sr_2x[:, :, 2].astype(np.float32)
    ) / 255.0
    y_ink_ref = float(
        0.299 * float(ink_anchor_rgb[0]) + 0.587 * float(ink_anchor_rgb[1]) + 0.114 * float(ink_anchor_rgb[2])
    ) / 255.0
    chroma_2x = np.hypot(lab_2x[:, :, 1], lab_2x[:, :, 2])

    s_res = max(1.0, min(2.2, math.hypot(float(w), float(h)) / 1400.0))
    r_max_2x = max(10.0, float(round(16.0 * s_res)))
    kw_wide = int(round(33 * s_res)) | 1
    k_close_tight = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    k_close_med = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
    k_close_wide = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kw_wide, kw_wide))

    l_open_med = cv2.morphologyEx(l_2x, cv2.MORPH_OPEN, k_close_med)
    ridge_pos_2x = np.maximum(0.0, l_2x - l_open_med)

    y_sur_tight = cv2.morphologyEx(y_srgb_2x, cv2.MORPH_CLOSE, k_close_tight)
    y_sur_med = cv2.morphologyEx(y_srgb_2x, cv2.MORPH_CLOSE, k_close_med)
    y_sur_wide = cv2.morphologyEx(y_srgb_2x, cv2.MORPH_CLOSE, k_close_wide)

    # Couple `ch 24 (ink_half_w)` + `ch 8 (thickness)` into §3.1 dynamic local closing radius:
    # `r_close_2x = clip(ceil(2.0 * p90_local(ink_half_w) + 2.0), 6, round(16 * s_res))`
    if head_ink_valid and (not force_21ch_fallback):
        k_hw_loc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
        hw_eff = np.maximum(ink_hw_2x, np.where(ink_cov_2x >= 0.16, 0.55 * np.minimum(thk_2x, 28.0), 0.0))
        hw_p90_loc = cv2.dilate((hw_eff * (ink_cov_2x >= 0.14)).astype(np.float32), k_hw_loc)
        r_close_2x = np.clip(np.ceil(2.0 * hw_p90_loc + 2.0), 6.0, r_max_2x)
        t_med = np.clip((r_close_2x - 6.0) / 2.5, 0.0, 1.0)
        t_wide = np.clip((r_close_2x - 8.5) / max(r_max_2x - 8.5, 1.0), 0.0, 1.0)
        y_sur_dyn = (1.0 - t_med) * y_sur_tight + t_med * np.maximum(y_sur_tight, y_sur_med)
        y_sur_dyn = (1.0 - t_wide) * y_sur_dyn + t_wide * np.maximum(y_sur_dyn, y_sur_wide)
    else:
        y_sur_dyn = np.maximum(y_sur_tight, y_sur_wide)

    w_wide_ink = np.clip(
        np.maximum(
            (ink_cov_2x - 0.40) / 0.25,
            np.where(
                (ink_cov_2x >= 0.16) & (y_srgb_2x <= 0.22) & (chroma_2x <= 0.085),
                (np.maximum(y_sur_dyn, y_sur_wide) - y_sur_tight - 0.08) / 0.16,
                0.0,
            ),
        ),
        0.0,
        1.0,
    )
    y_sur_target = np.where((ink_cov_2x >= 0.36) | (y_srgb_2x <= 0.22), np.maximum(y_sur_tight, y_sur_wide), y_sur_dyn)
    y_sur_2x = y_sur_tight * (1.0 - w_wide_ink) + np.maximum(y_sur_tight, y_sur_target) * w_wide_ink

    l_sur_tight = cv2.morphologyEx(l_2x, cv2.MORPH_CLOSE, k_close_tight)
    l_sur_med = cv2.morphologyEx(l_2x, cv2.MORPH_CLOSE, k_close_med)
    trough_2x = np.maximum(0.0, l_sur_tight - l_2x)
    trough_med_2x = np.maximum(0.0, l_sur_med - l_2x)

    # Full 3D OKLab 2-sided color-difference valley along normal (-ty, tx):
    # measure distance from center pixel `lab_2x` to the linear transition segment `[lab_p, lab_m]`
    # in chroma-weighted OKLab space -> ~0 on anti-aliased 1-sided step edges, large on genuine colored lines!
    tx_2x = cv2.resize(v4.tx, (w2, h2), interpolation=cv2.INTER_LINEAR)
    ty_2x = cv2.resize(v4.ty, (w2, h2), interpolation=cv2.INTER_LINEAR)
    t_norm = np.maximum(np.hypot(tx_2x, ty_2x), 1e-4)
    nx_2x = (-ty_2x / t_norm)
    ny_2x = (tx_2x / t_norm)
    yy_g, xx_g = np.meshgrid(np.arange(h2, dtype=np.float32), np.arange(w2, dtype=np.float32), indexing="ij")
    step_n = np.clip(np.maximum(ink_hw_2x * 1.4, 2.5), 2.5, 7.0)
    x_p = np.clip(np.rint(xx_g + nx_2x * step_n), 0, w2 - 1).astype(np.intp)
    y_p = np.clip(np.rint(yy_g + ny_2x * step_n), 0, h2 - 1).astype(np.intp)
    x_m = np.clip(np.rint(xx_g - nx_2x * step_n), 0, w2 - 1).astype(np.intp)
    y_m = np.clip(np.rint(yy_g - ny_2x * step_n), 0, h2 - 1).astype(np.intp)
    lab_p = lab_2x[y_p, x_p]
    lab_m = lab_2x[y_m, x_m]
    cw_vec = np.array([1.0, 2.0, 2.0], dtype=np.float32)
    vp = (lab_m - lab_p) * cw_vec
    dp = (lab_2x - lab_p) * cw_vec
    vv = np.sum(vp * vp, axis=-1, keepdims=True)
    t_seg = np.clip(np.sum(dp * vp, axis=-1, keepdims=True) / np.maximum(vv, 1e-6), 0.0, 1.0)
    seg_proj = lab_p + t_seg * (lab_m - lab_p)
    color_valley_2x = oklab_dist_w(lab_2x, seg_proj, chroma_weight=2.0).astype(np.float32)
    trough_2x = np.maximum(trough_2x, 0.55 * color_valley_2x)

    alpha_srgb_2x = np.clip((y_sur_2x - y_srgb_2x) / np.maximum(y_sur_2x - min(y_ink_ref, 0.12), 0.16), 0.0, 1.0)
    alpha_cal_2x = np.clip((alpha_srgb_2x - 0.07) / 0.93, 0.0, 1.0)

    y_loc7 = cv2.boxFilter(y_srgb_2x, -1, (7, 7), normalize=True)
    y_min3 = cv2.erode(y_srgb_2x, np.ones((3, 3), np.uint8))
    is_sep_ridge_2x = np.zeros((h2, w2), dtype=bool)
    for dy_s, dx_s in ((0, 1), (1, 0), (1, 1), (1, -1)):
        ym1 = np.roll(np.roll(y_srgb_2x, dy_s, axis=0), dx_s, axis=1)
        yp1 = np.roll(np.roll(y_srgb_2x, -dy_s, axis=0), -dx_s, axis=1)
        py_s, px_s = -dx_s, dy_s
        v_lat_m = np.roll(np.roll(y_srgb_2x, 2 * py_s, axis=0), 2 * px_s, axis=1)
        v_lat_p = np.roll(np.roll(y_srgb_2x, -2 * py_s, axis=0), -2 * px_s, axis=1)
        is_crest_1d = (
            (y_srgb_2x >= 0.28)
            & (y_min3 >= 0.14)
            & (np.minimum(v_lat_m, v_lat_p) >= 0.22)
            & (ink_ctr_2x < 0.36)
            & (y_srgb_2x >= np.maximum(ym1, yp1) - 0.002)
        )
        for r_s in (2, 3, 4, 5):
            ry, rx = r_s * dy_s, r_s * dx_s
            vm = np.roll(np.roll(y_srgb_2x, ry, axis=0), rx, axis=1)
            vp = np.roll(np.roll(y_srgb_2x, -ry, axis=0), -rx, axis=1)
            is_sep_ridge_2x |= is_crest_1d & (np.maximum(vm, vp) <= 0.20) & (np.minimum(y_srgb_2x - vm, y_srgb_2x - vp) >= 0.11)
    is_sep_ridge_2x[:6, :] = False
    is_sep_ridge_2x[-6:, :] = False
    is_sep_ridge_2x[:, :6] = False
    is_sep_ridge_2x[:, -6:] = False
    is_slit_gap_2x = (
        (slit_2x >= 0.62)
        & (ink_ctr_2x < 0.20)
        & (ink_cov_2x < 0.22)
        & (y_srgb_2x >= 0.46)
        & (y_srgb_2x > y_loc7 + 0.024)
        & (y_min3 >= 0.20)
    )
    is_slit_gap_2x[:6, :] = False
    is_slit_gap_2x[-6:, :] = False
    is_slit_gap_2x[:, :6] = False
    is_slit_gap_2x[:, -6:] = False
    is_bright_slit = (y_srgb_2x >= 0.52) & (y_srgb_2x > y_loc7 + 0.10) & (ink_ctr_2x < 0.32)
    is_bright_pocket = (((y_srgb_2x >= 0.35) & (y_srgb_2x > y_loc7 + 0.024) & (y_min3 >= 0.14)) & (ink_ctr_2x < 0.28) & (ink_cov_2x < 0.42)) | is_bright_slit | is_sep_ridge_2x | is_slit_gap_2x

    cel_excess = bnd_2x - ink_edge_2x
    cnn_ink_sup = np.maximum.reduce([
        ink_cov_2x,
        0.92 * ink_ctr_2x,
        np.where(cel_excess < 0.30, 0.82 * ink_edge_2x, 0.0),
    ])

    not_vivid_fill = (chroma_2x < 0.088) | (l_2x <= 0.39)

    base_bg_l = float(srgb_to_oklab(base_bg_rgb[None, None, :])[0, 0, 0])
    dark_bg_scene = base_bg_l <= 0.32
    l_macro_2x = cv2.boxFilter(l_2x, -1, (45, 45), normalize=True)
    dark_blob = (l_2x <= 0.44) & (trough_med_2x >= 0.22) & (~is_bright_pocket) & ((chroma_2x <= 0.165) & ((l_2x <= 0.36) | (chroma_2x <= 0.085)))
    if force_21ch_fallback or (not head_ink_valid):
        dark_blob &= fg_cov_2x >= 0.14
    elif dark_bg_scene:
        # `ch 1 (fg_cov)` interlock: reject exterior dark canvas bays (`fg_cov < 0.22` & no real dark trough),
        # while preserving genuine dark strokes inside bright emblem/card interiors (`l_macro_2x >= 0.48 & trough >= 0.22`).
        dark_blob &= (fg_cov_2x >= 0.22) | ((l_macro_2x >= 0.48) & (trough_2x >= 0.22))
    slender_dark_rescue = np.zeros((h2, w2), dtype=bool)
    if np.any(dark_blob):
        db_cc = sk_label(dark_blob, connectivity=2)
        dt_db = distance_transform_edt(dark_blob)
        n_db = int(db_cc.max())
        max_dt_per_cc = np.zeros(n_db + 1, dtype=np.float32)
        np.maximum.at(max_dt_per_cc, db_cc[dark_blob], dt_db[dark_blob])
        bnd_sum_cc = np.bincount(db_cc.ravel(), weights=bnd_2x.ravel(), minlength=n_db + 1)
        ictr_sum_cc = np.bincount(db_cc.ravel(), weights=cnn_ink_sup.ravel(), minlength=n_db + 1)
        db_area_cc = np.bincount(db_cc.ravel(), minlength=n_db + 1)
        mean_bnd_cc = bnd_sum_cc / np.maximum(db_area_cc, 1)
        mean_ink_cc = ictr_sum_cc / np.maximum(db_area_cc, 1)
        valid_rescue = (max_dt_per_cc <= 14.5) & (mean_bnd_cc >= 0.16)
        if head_ink_valid and (not force_21ch_fallback):
            valid_rescue &= (mean_ink_cc >= 0.24)
        valid_rescue[0] = False
        slender_dark_rescue = valid_rescue[db_cc]

    k3_ell = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k9_ell = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

    dark_ink_max_l = 0.36 if float(ink_anchor_lab[0]) < 0.22 else 0.54
    dark_core_l = max(0.16, min(0.24, float(ink_anchor_lab[0]) + 0.05))
    rescue_max_l = 0.28 if float(ink_anchor_lab[0]) < 0.22 else 0.45
    real_trough_or_black = (l_2x <= 0.28) | ((l_open_med - l_2x) >= 0.035)
    gate_cnn_ink = (cnn_ink_sup >= 0.24) & ((ink_ctr_2x >= 0.22) | (l_2x <= dark_core_l) | (not head_ink_valid) | force_21ch_fallback) & (l_2x <= dark_ink_max_l) & real_trough_or_black & not_vivid_fill & (~is_bright_pocket)
    gate_cnn_dil = cv2.dilate(gate_cnn_ink.astype(np.uint8), k3_ell) > 0

    f_dark_cal_base = np.minimum(alpha_cal_2x, np.clip((cnn_ink_sup - 0.12) / 0.32, 0.0, 1.0)) if (head_ink_valid and not force_21ch_fallback) else alpha_cal_2x
    # Allow the 1-px (2x) AA rim `gate_cnn_dil` around confirmed dark ink seeds to cross the true 50% sRGB boundary
    # (OKLab L ~ 0.60 at sRGB Y=0.50) instead of hard-clamping at L<=0.36 which shrinks thick dark rings by ~0.5px.
    aa_rim_ok = gate_cnn_dil & (cnn_ink_sup >= 0.28) & (l_2x <= max(dark_ink_max_l, 0.66)) & (trough_med_2x >= 0.08) & (chroma_2x < 0.088)
    f_dark_cal = np.where(
        (((gate_cnn_dil & (cnn_ink_sup >= 0.16) & (l_2x <= dark_ink_max_l) & real_trough_or_black & not_vivid_fill) | aa_rim_ok) | (slender_dark_rescue & (l_2x <= rescue_max_l))) & (~is_bright_pocket),
        np.maximum(f_dark_cal_base, np.where(slender_dark_rescue & (l_2x <= min(0.36, rescue_max_l)), 0.65, 0.0)),
        0.0,
    )

    blur_tr = cv2.GaussianBlur(trough_2x, (5, 5), 1.0)
    source_support = source_dark_line_support(lab_2x, v4.tx, v4.ty, v4.ink_half_w)
    # Two-sided dark valleys (e.g. mouth/eyelashes on bright skin) keep full L<=0.64 range;
    # one-sided step edges without source_support are capped at L<=0.42 to avoid false black strokes.
    step_guard_ok = source_support | (l_2x <= 0.42) | (float(ink_anchor_lab[0]) >= 0.22)
    is_thin_crest = (
        (cnn_ink_sup >= 0.26)
        & (cel_excess < 0.26)
        & (trough_2x >= 0.080)
        & (trough_2x >= blur_tr - 0.002)
        & (l_2x <= 0.64)
        & step_guard_ok
        & real_trough_or_black
        & (alpha_cal_2x < 0.52)
        & not_vivid_fill
        & (~is_bright_pocket)
    )
    if head_ink_valid and (not force_21ch_fallback):
        # On dark-ink scenes, bright chromatic color-fill seams (L>=0.46 & C>=0.065, e.g. pink/cyan/yellow stripes)
        # belong to the planar color layer, NOT to `ink_mask_2x` (where broken detections shatter watershed fences).
        not_bright_color_seam = (~((chroma_2x >= 0.065) & (l_2x >= 0.46))) if (float(ink_anchor_lab[0]) < 0.25) else True
        two_sided_thin_seed = (
            source_support
            & (bnd_2x >= 0.78)
            & (ink_cov_2x >= 0.20)
            & (ink_ctr_2x >= 0.24)
            & (trough_2x >= 0.030)
            & (chroma_2x < 0.065)
        )
        v4_pale_seed = (
            (
                (ink_cov_2x >= 0.28)
                & (ink_ctr_2x >= 0.38)
                & (cel_excess < 0.26)
                & (trough_2x >= 0.012)
                & (chroma_2x < 0.16)
                & not_bright_color_seam
            )
            | two_sided_thin_seed
        ) & step_guard_ok & (~is_bright_pocket)
        two_sided_thin_track = (
            source_support
            & (bnd_2x >= 0.68)
            & ((ink_ctr_2x >= 0.14) | (ink_cov_2x >= 0.14))
            & (trough_2x >= 0.018)
            & (chroma_2x < 0.075)
        )
        v4_pale_track = v4_pale_seed | (
            (
                (((bnd_2x >= 0.34) | (ink_ctr_2x >= 0.28)) & (cel_excess < 0.28) & (trough_2x >= 0.012) & (chroma_2x < 0.16) & not_bright_color_seam)
                | two_sided_thin_track
            )
            & step_guard_ok
            & (~is_bright_pocket)
        )
        if np.any(v4_pale_seed):
            pt_cc = sk_label(v4_pale_track, connectivity=2)
            has_pseed = np.zeros(int(pt_cc.max()) + 1, dtype=bool)
            has_pseed[pt_cc[v4_pale_seed]] = True
            has_pseed[0] = False
            is_thin_crest = is_thin_crest | has_pseed[pt_cc]
    thin_collar = (cv2.dilate(is_thin_crest.astype(np.uint8), k3_ell) > 0) & (~is_bright_pocket) & (trough_2x >= 0.010)
    f_thin_spine = np.where(
        is_thin_crest,
        np.clip(alpha_srgb_2x * 1.35 + 0.36, 0.74, 0.86),
        np.where(thin_collar, 0.52, 0.0),
    )

    dark_card_macro_2x = cv2.boxFilter(((l_2x <= 0.32) & (ink_cov_2x <= 0.34)).astype(np.float32), -1, (45, 45), normalize=True)
    gate_light_card = (
        (l_macro_2x <= 0.30) & (dark_card_macro_2x >= 0.32) & (l_open_med <= 0.30)
        & (ink_cov_2x >= 0.52) & (ink_ctr_2x >= 0.28) & (cel_excess < 0.20) & (ridge_pos_2x >= 0.14)
    )
    gate_lc_dil = cv2.dilate(gate_light_card.astype(np.uint8), k3_ell) > 0
    ridge_pk_card = cv2.dilate((ridge_pos_2x * gate_light_card).astype(np.float32), k9_ell)
    f_light_card = np.where(
        gate_lc_dil & (ridge_pk_card >= 0.14),
        ridge_pos_2x / np.maximum(ridge_pk_card, 0.14),
        0.0,
    )
    if dark_bg_scene:
        gate_white_on_dark = (
            (l_2x >= 0.68)
            & (ridge_pos_2x >= 0.28)
            & (l_open_med <= 0.42)
            & ((bnd_2x >= 0.52) | (ink_ctr_2x >= 0.24))
            & (chroma_2x < 0.085)
        )
        if np.any(gate_white_on_dark):
            f_white_dark = np.where(gate_white_on_dark, np.clip(0.55 + 0.55 * ridge_pos_2x, 0.62, 0.92), 0.0).astype(np.float32)
            f_light_card = np.maximum(f_light_card, f_white_dark)

    dark_deep_ok = ((fg_cov_2x >= 0.22) | ((l_macro_2x >= 0.48) & (trough_2x >= 0.22))) if dark_bg_scene else True
    f_deep_cnn = np.where(
        (((ink_cov_2x >= 0.44) & (l_2x <= 0.26) & ((ink_ctr_2x >= 0.22) | (l_2x <= 0.16) | (not head_ink_valid) | force_21ch_fallback)) | ((ink_cov_2x >= 0.20) & (l_2x <= 0.20) & (y_sur_wide >= 0.34)))
        & (~is_bright_pocket)
        & dark_deep_ok,
        np.maximum(np.clip((ink_cov_2x - 0.08) / 0.58, 0.0, 1.0), 0.78),
        0.0,
    )

    f_dark_base = np.where(is_bright_pocket, 0.0, np.maximum.reduce([f_dark_cal, f_thin_spine, f_deep_cnn]))
    thin_cnn_support = is_thin_crest & (ink_ctr_2x >= 0.38) & (trough_2x >= 0.035) & (~is_bright_pocket)
    color_valley_support = (color_valley_2x >= 0.11) & ((ink_ctr_2x >= 0.30) | (bnd_2x >= 0.42)) & (~is_bright_pocket)
    eff_support = source_support | thin_cnn_support | color_valley_support | aa_rim_ok
    not_bright_vivid_stripe = (
        ~((chroma_2x >= 0.065) & (l_2x >= 0.46))
        if (float(ink_anchor_lab[0]) < 0.25)
        else ~((chroma_2x >= 0.14) & (l_2x >= 0.48))
    )
    stage2_vivid_rescue = np.zeros((h2, w2), dtype=np.float32)
    if head_ink_valid and (not force_21ch_fallback):
        # Never pull bright colored fill stripes/seams into `ink_mask_2x`, where they shatter watershed fences
        # or create black needle spikes when touching dark outlines.
        s2_ok = (
            (ink_ctr_2x >= 0.42)
            & (~is_bright_pocket)
            & not_bright_vivid_stripe
            & (source_support | (color_valley_2x >= 0.08) | ((ink_ctr_2x >= 0.46) & (l_open_med - l_2x >= 0.025) & (l_2x <= 0.58)))
        )
        stage2_vivid_rescue = np.where(s2_ok, np.clip(0.18 + 0.85 * ink_ctr_2x, 0.52, 0.92), 0.0).astype(np.float32)
    # Outside gradient regions locked by the gradient CNN (~grad_mask_2x), v4.boundary is completely usable
    # for recalling colored/rainbow dividing lines that have 2-sided valley or color-difference support!
    non_grad_2x = (~grad_mask_2x) if grad_mask_2x is not None else np.ones((h2, w2), dtype=bool)
    # Never graft wide v4.boundary side-lobes/thorns onto arcs already cleanly detected by f_dark_base / stage2;
    # only rescue genuine missing colored dividing lines (bnd_2x >= 0.65) away from existing ink walls.
    existing_ink_halo = cv2.dilate(((f_dark_base >= 0.40) | (stage2_vivid_rescue >= 0.40)).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    bnd_valley_ok = (
        non_grad_2x
        & (~existing_ink_halo)
        & (bnd_2x >= 0.65)
        & (~is_bright_pocket)
        & not_bright_vivid_stripe
        & (color_valley_2x >= 0.115)
    )
    if np.any(bnd_valley_ok):
        # Only introduce boundary-only colored/dividing lines that form continuous strokes >= 50px (100px in 2x),
        # rejecting short stray highlight/noise dashes inside stripes.
        bnd_bridge = cv2.dilate(bnd_valley_ok.astype(np.uint8), np.ones((3, 3), np.uint8))
        n_bcc, bcc_map, bstats, _ = cv2.connectedComponentsWithStats(bnd_bridge, connectivity=8)
        b_keep = np.zeros(n_bcc + 1, dtype=bool)
        for bid in range(1, n_bcc):
            bw_b = float(bstats[bid, cv2.CC_STAT_WIDTH])
            bh_b = float(bstats[bid, cv2.CC_STAT_HEIGHT])
            if float(math.hypot(bw_b, bh_b)) >= 100.0:
                b_keep[bid] = True
        bnd_valley_ok = bnd_valley_ok & b_keep[bcc_map]
    bnd_line_rescue = np.where(bnd_valley_ok, np.clip(0.42 + 0.55 * bnd_2x, 0.62, 0.90), 0.0).astype(np.float32)
    source_guard_rejected = int(np.count_nonzero((f_dark_base >= 0.50) & ~eff_support))
    # Strict `ink - highlight` set difference on dark-ink scenes (never touching white lines on dark backgrounds):
    # Specular / bright highlight color blocks are unconditionally subtracted from `ink_mask_2x` and forbidden from
    # colinear gap-healing so ink strokes never swallow, bleed into, or bridge across highlights.
    if (not dark_bg_scene) and float(ink_anchor_lab[0]) < 0.45:
        if v4.highlight is not None:
            hi_cnn_2x = cv2.resize(v4.highlight.astype(np.float32), (w2, h2), interpolation=cv2.INTER_LINEAR)
            highlight_mask_2x = (hi_cnn_2x >= 0.42) & (y_min3 >= 0.30) & (ink_ctr_2x < 0.40)
        else:
            l_loc11_h = cv2.boxFilter(l_2x, -1, (11, 11), normalize=True)
            highlight_mask_2x = (
                (
                    ((l_2x >= 0.78) & (l_2x > l_loc11_h + 0.045) & (y_min3 >= 0.35))
                    | ((l_2x >= 0.88) & (chroma_2x < 0.055) & (y_min3 >= 0.50))
                )
                & (ink_ctr_2x < 0.40)
            )
    else:
        highlight_mask_2x = np.zeros((h2, w2), dtype=bool)

    use_2b2c_adaptive = (
        ink_width_range is not None
        and head_ink_valid
        and (not force_21ch_fallback)
        and float(ink_anchor_lab[0]) < 0.45
        and float(ink_ctr_2x.max()) >= 0.30
    )
    if use_2b2c_adaptive:
        w_min_px = max(0.6, float(ink_width_range[0]))
        w_max_px = max(w_min_px, float(ink_width_range[1]))
        hw_min_1x, hw_max_1x = 0.5 * w_min_px, 0.5 * w_max_px

        tx2 = cv2.resize(v4.tx.astype(np.float32), (w2, h2), interpolation=cv2.INTER_LINEAR)
        ty2 = cv2.resize(v4.ty.astype(np.float32), (w2, h2), interpolation=cv2.INTER_LINEAR)
        tlen = np.maximum(np.hypot(tx2, ty2), 1e-6)
        nx2 = -ty2 / tlen
        ny2 = tx2 / tlen

        # Normal-direction 1D NMS on 2b (`ink_ctr_2x`) — relies directly on the retrained V4 CNN
        # without heuristic two-sided OKLab cloud gating.
        yy_g, xx_g = np.mgrid[0:h2, 0:w2].astype(np.float32)
        ctr_sm = cv2.GaussianBlur(ink_ctr_2x, (0, 0), 0.75)
        cm1 = _sample_f32(ctr_sm, yy_g - 1.5 * ny2, xx_g - 1.5 * nx2)
        cp1 = _sample_f32(ctr_sm, yy_g + 1.5 * ny2, xx_g + 1.5 * nx2)
        cm3 = _sample_f32(ctr_sm, yy_g - 4.0 * ny2, xx_g - 4.0 * nx2)
        cp3 = _sample_f32(ctr_sm, yy_g + 4.0 * ny2, xx_g + 4.0 * nx2)

        is_crest = (ctr_sm >= cm1 - 0.004) & (ctr_sm >= cp1 - 0.004)
        prom = ctr_sm - 0.5 * (cm3 + cp3)
        min_flank_drop = ctr_sm - np.maximum(cm3, cp3)

        valid_domain = (~highlight_mask_2x) & ((bnd_2x >= 0.35) | (ctr_sm >= 0.45))
        hi_ridge = valid_domain & is_crest & (ctr_sm >= 0.45) & (prom >= 0.14)
        lo_ridge = valid_domain & is_crest & (ctr_sm >= 0.26) & (prom >= 0.08) & (min_flank_drop >= 0.04)

        # True hysteresis: only keep `lo_ridge` pixels that connect to a high-confidence `hi_ridge` seed,
        # rejecting isolated low-confidence purple haze inside flat/highlighted bands.
        cand_ridge = cv2.morphologyEx((hi_ridge | lo_ridge).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
        cand_ridge &= valid_domain
        if np.any(hi_ridge):
            cr_cc = sk_label(cand_ridge, connectivity=2)
            has_hi = np.zeros(int(cr_cc.max()) + 1, dtype=bool)
            has_hi[cr_cc[hi_ridge]] = True
            has_hi[0] = False
            comb = has_hi[cr_cc]
        else:
            comb = np.zeros((h2, w2), dtype=bool)
        skel_raw = skeletonize(comb)

        sk_cc = sk_label(skel_raw, connectivity=2)
        n_sk = int(sk_cc.max())
        skel = np.zeros((h2, w2), dtype=bool)
        if n_sk > 0:
            sk_a = np.bincount(sk_cc.ravel(), minlength=n_sk + 1)
            sk_ctr = np.bincount(sk_cc.ravel(), weights=ctr_sm.ravel(), minlength=n_sk + 1) / np.maximum(sk_a, 1)
            sk_prom = np.bincount(sk_cc.ravel(), weights=prom.ravel(), minlength=n_sk + 1) / np.maximum(sk_a, 1)
            sk_hi = np.bincount(sk_cc.ravel(), weights=hi_ridge.astype(np.float32).ravel(), minlength=n_sk + 1)
            keep_sk = (
                ((sk_a >= 10) & (sk_ctr >= 0.44) & (sk_prom >= 0.12))
                | ((sk_a >= 12) & (sk_hi >= 6) & (sk_ctr >= 0.36))
            )
            keep_sk[0] = False
            skel = keep_sk[sk_cc]

        # Filter out overly wide strokes/color bands so they are vectorized cleanly as
        # exact-width color blocks instead of being thinned into center-ridge ink lines.
        if np.any(skel):
            sk_u8_w = skel.astype(np.uint8)
            sk_deg_w = cv2.filter2D(sk_u8_w, -1, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT) - sk_u8_w
            br_cc_w = sk_label(skel & (sk_deg_w < 3), connectivity=2)
            n_br_w = int(br_cc_w.max())
            if n_br_w > 0:
                v4_w1x = 2.0 * ink_hw_2x
                br_a_w = np.bincount(br_cc_w.ravel(), minlength=n_br_w + 1)
                br_w_w = np.bincount(br_cc_w.ravel(), weights=v4_w1x.ravel(), minlength=n_br_w + 1) / np.maximum(br_a_w, 1)
                br_l_w = np.bincount(br_cc_w.ravel(), weights=l_2x.ravel(), minlength=n_br_w + 1) / np.maximum(br_a_w, 1)
                br_ch_w = np.bincount(br_cc_w.ravel(), weights=chroma_2x.ravel(), minlength=n_br_w + 1) / np.maximum(br_a_w, 1)
                is_bright_col = (br_ch_w >= 0.085) & (br_l_w >= 0.42)
                drop_br = (is_bright_col & (br_w_w >= 0.90 * w_max_px)) | (br_w_w >= 2.0 * w_max_px)
                drop_br[0] = False
                if np.any(drop_br):
                    skel = skel & (~drop_br[br_cc_w])
                    # Prune orphaned junction dots / tiny stubs (< 10 px) left behind by dropped wide branches
                    sk_cc_post = sk_label(skel, connectivity=2)
                    n_post = int(sk_cc_post.max())
                    if n_post > 0:
                        post_a = np.bincount(sk_cc_post.ravel(), minlength=n_post + 1)
                        keep_post = post_a >= 10
                        keep_post[0] = False
                        skel = keep_post[sk_cc_post]

        # 1D skeleton gap healing BEFORE smooth adaptive width expansion
        skel, n_healed_gaps = _heal_1d_skeleton_gaps_2x(
            skel, ctr_sm, bnd_2x, forbid_mask=highlight_mask_2x, max_ee_gap=22, max_et_gap=14,
        )
        hw_map_2x = _measure_2c_smooth_halfwidth_2x(
            skel, ink_edge_2x, nx2, ny2, hw_min_1x=hw_min_1x, hw_max_1x=hw_max_1x,
            weak_weight=0.65, smooth_sigma_s=9.0, max_slope_per_px=0.035,
        )
        if np.any(skel):
            dist_sk, (ny_sk, nx_sk) = distance_transform_edt(~skel, return_indices=True)
            local_hw = hw_map_2x[ny_sk, nx_sk]
            f_smooth_2x = np.clip(0.5 + (local_hw - dist_sk) / 1.4, 0.0, 1.0).astype(np.float32)
            f_smooth_2x = np.where(highlight_mask_2x, 0.0, f_smooth_2x)
        else:
            f_smooth_2x = np.zeros((h2, w2), dtype=np.float32)
        ink_bin_raw = f_smooth_2x >= 0.50
    else:
        f_core_raw = np.clip(np.where(is_bright_pocket | highlight_mask_2x, 0.0, np.maximum.reduce([
            np.where(eff_support, f_dark_base, 0.0), f_light_card, stage2_vivid_rescue, bnd_line_rescue])), 0.0, 1.0).astype(np.float32)
        retained_support = (eff_support | (f_light_card > 0.10) | (stage2_vivid_rescue > 0.10) | (bnd_line_rescue > 0.10)) & (~highlight_mask_2x)
        ink_edge_2x = np.where(retained_support, ink_edge_2x, 0.0).astype(np.float32)
        cnn_ink_sup = np.where(retained_support, cnn_ink_sup, 0.0).astype(np.float32)
        f_healed_2x, n_healed_gaps = _heal_colinear_ink_gaps_2x(
            f_core_raw, trough_2x, cnn_ink_sup, l_2x,
            forbid_mask=(is_sep_ridge_2x | is_slit_gap_2x | highlight_mask_2x), max_gap=24, bnd_2x=bnd_2x,
        )
        f_healed_2x = np.where(is_sep_ridge_2x | highlight_mask_2x, 0.0, f_healed_2x)
        f_smooth_2x = cv2.GaussianBlur(f_healed_2x, (0, 0), 0.72)
        if np.any(highlight_mask_2x):
            f_smooth_2x = np.where(highlight_mask_2x, 0.0, f_smooth_2x)
        ink_bin_raw = f_smooth_2x >= 0.50
    if (not use_2b2c_adaptive) and float(ink_anchor_lab[0]) < 0.45 and np.any(~ink_bin_raw):
        hole_cc = sk_label(~ink_bin_raw, connectivity=1)
        n_hc = int(hole_cc.max())
        if n_hc > 0:
            h_areas = np.bincount(hole_cc.ravel(), minlength=n_hc + 1)
            border_h = (
                set(hole_cc[0, :].tolist())
                | set(hole_cc[-1, :].tolist())
                | set(hole_cc[:, 0].tolist())
                | set(hole_cc[:, -1].tolist())
            )
            hm_hole_2x = np.maximum(bnd_2x, ink_edge_2x)
            k_rim = np.ones((3, 3), np.uint8)
            h_objs = find_objects(hole_cc)
            for hid in range(1, n_hc + 1):
                if hid in border_h or h_areas[hid] <= 0:
                    continue
                hsl = h_objs[hid - 1]
                if hsl is None:
                    continue
                hm_sub = hole_cc[hsl] == hid
                l_vals = l_2x[hsl][hm_sub]
                if h_areas[hid] < 1600:
                    if float(np.median(l_vals)) <= 0.28 and float(np.percentile(l_vals, 90)) <= 0.38:
                        f_smooth_2x[hsl][hm_sub] = np.maximum(f_smooth_2x[hsl][hm_sub], 0.85)
                elif float(np.median(l_vals)) <= 0.20 and float(np.percentile(l_vals, 92)) <= 0.26:
                    # Large uniform solid-black interior cavity (`>= 1600` @ 2x) with ZERO neural inner boundary!
                    er = cv2.erode(hm_sub.astype(np.uint8), k_rim) > 0
                    rim = hm_sub & (~er)
                    if np.any(rim) and float(np.percentile(hm_hole_2x[hsl][rim], 75)) < 0.20:
                        f_smooth_2x[hsl][hm_sub] = np.maximum(f_smooth_2x[hsl][hm_sub], 0.85)
            ink_bin_raw = f_smooth_2x >= 0.50

    ic_lbl = sk_label(ink_bin_raw, connectivity=2)
    if int(ic_lbl.max()) > 0:
        ic_areas = np.bincount(ic_lbl.ravel())
        ic_trough = np.bincount(ic_lbl.ravel(), weights=trough_2x.ravel()) / np.maximum(ic_areas, 1)
        ic_cnn = np.bincount(ic_lbl.ravel(), weights=cnn_ink_sup.ravel()) / np.maximum(ic_areas, 1)
        keep_ic = (ic_areas >= 12) | ((ic_areas >= 7) & ((ic_trough >= 0.16) | (ic_cnn >= 0.48)))
        keep_ic[0] = False
        drop_ic = ink_bin_raw & (~keep_ic[ic_lbl])
        if np.any(drop_ic):
            f_smooth_2x = np.where(drop_ic, 0.0, f_smooth_2x)

    ink_mask_2x = f_smooth_2x >= 0.50
    ink_comp_2x, ink_comp_rgbs, aa_anchor_cids = _partition_ink_ribbons_by_color_2x(
        ink_mask_2x, f_smooth_2x, sr_2x, lab_2x,
        ink_anchor_rgb, ink_anchor_lin, ink_anchor_lab, base_bg_rgb,
    )

    prog_cb(0.42, "编译顶层 G1 连续闭合三次贝塞尔墨线")
    ink_shapes: list[LayeredShapeRecord] = []
    n_snapped_rings = 0
    n_ink_ribbons = int(ink_comp_2x.max())
    if n_ink_ribbons > 0:
        ic_objs = find_objects(ink_comp_2x)
        ic_cnts = np.bincount(ink_comp_2x.ravel(), minlength=n_ink_ribbons + 1)
        from ..field_tracer_cpp import consolidate_lab_palette_cpp
        sorted_cids = sorted(ink_comp_rgbs, key=lambda c: -int(ic_cnts[c]))
        hex_to_cids: dict[str, list[int]] = {}
        if sorted_cids:
            rgb_arr = np.asarray([ink_comp_rgbs[c] for c in sorted_cids], dtype=np.uint8)
            labs_ink = srgb_to_oklab(rgb_arr[:, None, :])[:, 0, :]
            ink_chroma = np.hypot(labs_ink[:, 1], labs_ink[:, 2])
            if not dark_bg_scene:
                keep_pos = [pos for pos in range(len(sorted_cids)) if not (float(labs_ink[pos, 0]) >= 0.80 and float(ink_chroma[pos]) < 0.045)]
                sorted_cids = [sorted_cids[pos] for pos in keep_pos]
            else:
                bg_lab_1 = srgb_to_oklab(base_bg_rgb[None, None, :])[0, 0]
                de_bg_ink = oklab_dist_w(labs_ink, bg_lab_1[None, :], chroma_weight=2.0)
                keep_pos = []
                for pos, cid in enumerate(sorted_cids):
                    if float(de_bg_ink[pos]) <= 0.055:
                        sl_c = ic_objs[cid - 1]
                        if sl_c is None:
                            continue
                        m_c = ink_comp_2x[sl_c] == cid
                        if float(np.median(fg_cov_2x[sl_c][m_c])) < 0.35:
                            continue
                    keep_pos.append(pos)
                sorted_cids = [sorted_cids[pos] for pos in keep_pos]
            if sorted_cids:
                tc = max(48, min(256, int(target_colors)))
                ink_cap = max(8, min(32, tc - int(round(tc * 0.78))))
                rgb_arr = np.asarray([ink_comp_rgbs[c] for c in sorted_cids], dtype=np.uint8)
                labs_ink = srgb_to_oklab(rgb_arr[:, None, :])[:, 0, :]
                de_anchor = oklab_dist_w(labs_ink, ink_anchor_lab[None, :], chroma_weight=2.0)
                ink_chroma = np.hypot(labs_ink[:, 1], labs_ink[:, 2])
                anchor_mask = (de_anchor <= 0.12) | ((ink_chroma < 0.032) & (labs_ink[:, 0] <= 0.32))

                tot_area = max(sum(int(ic_cnts[c]) for c in sorted_cids), 1)
                solid_area = sum(int(ic_cnts[c]) for pos, c in enumerate(sorted_cids) if anchor_mask[pos])
                if aa_anchor_cids and solid_area >= 0.40 * tot_area and np.any(anchor_mask):
                    anc_lut = np.zeros(n_ink_ribbons + 1, dtype=np.uint8)
                    for pos, cid in enumerate(sorted_cids):
                        if anchor_mask[pos]:
                            anc_lut[cid] = 1
                    solid_anchor_mask_2x = anc_lut[ink_comp_2x]
                    k_near = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (57, 57))
                    near_solid = cv2.dilate(solid_anchor_mask_2x, k_near) > 0
                    for pos, cid in enumerate(sorted_cids):
                        if (not anchor_mask[pos]) and (cid in aa_anchor_cids):
                            sl_c = ic_objs[cid - 1]
                            if sl_c is not None and np.any(near_solid[sl_c][ink_comp_2x[sl_c] == cid]):
                                anchor_mask[pos] = True

                for pos, cid in enumerate(sorted_cids):
                    if anchor_mask[pos]:
                        hex_to_cids.setdefault(ink_anchor_hex, []).append(cid)

                def _consolidate_group(indices: np.ndarray, tol0: float, tol_steps: tuple[float, ...], cap_k: int) -> None:
                    if len(indices) == 0:
                        return
                    sub_labs = labs_ink[indices].astype(np.float32)
                    p_idx, p_centers = consolidate_lab_palette_cpp(sub_labs, chroma_weight=2.2, tol=tol0)
                    for t_up in tol_steps:
                        if len(p_centers) <= cap_k:
                            break
                        p_idx, p_centers = consolidate_lab_palette_cpp(sub_labs, chroma_weight=2.2, tol=t_up)
                    # Area-weighted mean OKLab per cluster
                    w_arr = np.asarray([max(1, int(ic_cnts[sorted_cids[i]])) for i in indices], dtype=np.float64)
                    n_cl = int(p_idx.max()) + 1 if len(p_idx) > 0 else 0
                    cl_hex: dict[int, str] = {}
                    for cl in range(n_cl):
                        m_cl = p_idx == cl
                        if np.any(m_cl):
                            wm = w_arr[m_cl][:, None]
                            mean_lab = np.sum(sub_labs[m_cl].astype(np.float64) * wm, axis=0) / float(wm.sum())
                            cl_hex[cl] = rgb_to_hex(oklab_to_srgb_u8(mean_lab[None, :].astype(np.float32))[0])
                    for loc_i, pos_i in enumerate(indices.tolist()):
                        hx = cl_hex[int(p_idx[loc_i])]
                        hex_to_cids.setdefault(hx, []).append(sorted_cids[pos_i])

                low_idx = np.flatnonzero((~anchor_mask) & (ink_chroma < 0.042))
                viv_idx_raw = np.flatnonzero((~anchor_mask) & (ink_chroma >= 0.042))
                # Drop tiny isolated vivid AA specks (< 9 px^2 @ 1x = 36 px @ 2x) from layer="ink"
                viv_idx = np.array(
                    [pos for pos in viv_idx_raw.tolist() if int(ic_cnts[sorted_cids[pos]]) >= 36],
                    dtype=np.intp,
                )
                low_cap = max(2, min(6, ink_cap // 3))
                viv_cap = max(4, ink_cap - low_cap)
                _consolidate_group(low_idx, 0.08, (0.10, 0.12), low_cap)
                _consolidate_group(viv_idx, 0.14, (0.17, 0.20), viv_cap)

        k_join = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        v4_c_comb = np.maximum(v4.corner, 0.75 * v4.junction)
        lut = np.zeros(n_ink_ribbons + 1, dtype=bool)
        for hx, cids in hex_to_cids.items():
            sls = [ic_objs[c - 1] for c in cids if 0 < c <= len(ic_objs) and ic_objs[c - 1] is not None]
            if not sls:
                continue
            by0 = max(0, min(int(s[0].start) for s in sls) - 4)
            by1 = min(h2, max(int(s[0].stop) for s in sls) + 4)
            bx0 = max(0, min(int(s[1].start) for s in sls) - 4)
            bx1 = min(w2, max(int(s[1].stop) for s in sls) + 4)
            lut[cids] = True
            hx_mask = lut[ink_comp_2x[by0:by1, bx0:bx1]]
            lut[cids] = False
            ink_box = ink_mask_2x[by0:by1, bx0:bx1]
            f_box = f_smooth_2x[by0:by1, bx0:bx1]
            other_ink = ink_box & (~hx_mask)
            added_seam = np.zeros_like(hx_mask)
            if np.any(other_ink):
                added_seam = (cv2.dilate(hx_mask.astype(np.uint8), k_join) > 0) & other_ink & (f_box >= 0.52)
                hx_mask = hx_mask | added_seam

            hx_cc = sk_label(hx_mask, connectivity=2)
            comp_records: list[tuple[float, LayeredShapeRecord]] = []
            for sub_id, sl in enumerate(find_objects(hx_cc), start=1):
                if sl is None:
                    continue
                y0, y1 = max(0, sl[0].start - 2), min(by1 - by0, sl[0].stop + 2)
                x0, x1 = max(0, sl[1].start - 2), min(bx1 - bx0, sl[1].stop + 2)
                m_sub = hx_cc[y0:y1, x0:x1] == sub_id
                if int(m_sub.sum()) < 5:
                    continue
                f_sub = f_box[y0:y1, x0:x1]
                field_local = np.where(ink_box[y0:y1, x0:x1] & (~m_sub), 0.0, f_sub)
                seam_sub = added_seam[y0:y1, x0:x1] & m_sub
                if np.any(seam_sub):
                    field_local = np.where(seam_sub, np.maximum(field_local, 0.54), field_local)
                compiled_parts, sn_cnt = _extract_component_bezier_shapes(
                    field_local, bx0 + x0, by0 + y0, v4_c_comb, w, h, level=0.50,
                    min_outer_area_1x=1.25, min_hole_area_1x=0.85, tol=min(bezier_tol, 0.32),
                    fair_iters=8, ink_hole_check_sub=f_sub, v4=v4,
                    head_ink_valid=(head_ink_valid and (not force_21ch_fallback)),
                )
                n_snapped_rings += sn_cnt
                for obp, hbps, area_1x in compiled_parts:
                    comp_records.append((area_1x, LayeredShapeRecord("", "ink", hx, obp, hbps, area_1x)))
            comp_records.sort(key=lambda it: -it[0])
            ink_shapes.extend(rec for _, rec in comp_records)

    return InkLayerBundle(
        ink_anchor_rgb=ink_anchor_rgb, ink_anchor_lin=ink_anchor_lin, ink_anchor_lab=ink_anchor_lab,
        ink_anchor_hex=ink_anchor_hex, bnd_2x=bnd_2x, ink_edge_2x=ink_edge_2x, fg_cov_2x=fg_cov_2x,
        alpha_srgb_2x=alpha_srgb_2x, trough_2x=trough_2x, is_sep_ridge_2x=is_sep_ridge_2x,
        cnn_ink_sup=cnn_ink_sup, ink_mask_2x=ink_mask_2x, n_healed_gaps=n_healed_gaps,
        ink_shapes=ink_shapes, vector_snapped_rings=n_snapped_rings,
        source_guard_rejected_pixels=source_guard_rejected,
    )
