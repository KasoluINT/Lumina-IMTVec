"""Plan A Stage-3 Perceptual Segmentation: First-Class CNN Skeleton Protection + Bayesian S-CIELAB Mumford-Shah.

Treats CNN-skeleton-extracted lines, hairlines, and outlines (`core/line_skeleton.py`) as
"First-Class Citizens" while keeping ONE single viewing-distance perceptual functional (`jnd_base`):

  1. First-Class Line Status (`is_line[u]`):
     Tracked in O(1) via exact per-face skeleton pixel count (`skel_cnt[u] >= 2`) and stroke-body
     coverage (`body_cnt[u] >= 0.45 * area[u]` and `area[u] >= 6`).
  2. Three clean, symmetric physical edge cases in `mumford_shah_scielab_merge_2x`:
     - Case 1 (First-Class Stroke threatened by larger Non-Stroke fill):
       Uses 1D sharp foveal summation (`d_1x / (d_1x + R_fovea)` — NEVER 2D speck decay), sharp
       stroke CSF (`sigma_L=0.18, sigma_C=0.90`), and a strong First-Class barrier (`bnd_fac ~ 0.25`)
       -> hairlines, fine outlines, and pale grid lines stay 100% continuous from root to tip!
     - Case 2 (Stroke <-> Stroke unification along the same line):
       Zero V4 self-wall (`bnd_fac = 1.0`) + gentle along-stroke unity (`along_stroke_mult = 0.55`)
       -> unifies patchy multi-tone lines (e.g. `SPOT2` brown lines, shaded hairlines) into ONE
       pure continuous stroke while keeping distinct-color crossing strokes (black vs red) separate.
     - Case 3 (Non-Stroke <-> Non-Stroke, or tiny Non-Stroke AA speck absorbed into a Stroke):
       Mesopic S-CIELAB + combined 1D foveal (`R_fovea = 2.5 px`) & 2D Ricco optical resolution
       (`A_ricco = 4.0 px² @ 1x`) -> wipes out tens of thousands of sub-pixel boundary specks,
       collapses outer ghost halos into pure black, unifies tiny dot patchwork, AND preserves
       silky smooth painterly gradients (`Reg1` blush)!
  3. Move 2 (`split_aa_slivers_energy_2x`):
     First-Class strokes (`is_line == True`) are 100% IMMUNE to splitting; non-stroke 1-px colinear
     AA dust pixels sitting beside strokes or edges split cleanly so Stage-4 iso-contour pull
     reconstructs razor-sharp curves.
"""
from __future__ import annotations

import heapq
import math
import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.measure import label as sk_label

from .cavity_color import oklab_to_srgb_u8, srgb_to_oklab
from .jnd_color import ciede2000_scalar
from .scielab import (
    ciede2000_scsf_sq_scalar,
    rgb_to_mesopic_cielab,
    rgb_to_mesopic_cielab_scalar,
)

_POW25_7 = 6103515625.0


def _ciede2000_scsf_sq_vec(
    lab1: np.ndarray,
    lab2: np.ndarray,
    eta_L2: np.ndarray,
    eta_C2: np.ndarray,
) -> np.ndarray:
    """Vectorized exact squared Spatial-CSF-weighted CIEDE2000 (`ΔE_S^2`) for batch RAG scoring."""
    L1 = lab1[:, 0].astype(np.float64)
    a1 = lab1[:, 1].astype(np.float64)
    b1 = lab1[:, 2].astype(np.float64)
    L2 = lab2[:, 0].astype(np.float64)
    a2 = lab2[:, 1].astype(np.float64)
    b2 = lab2[:, 2].astype(np.float64)

    C1 = np.hypot(a1, b1)
    C2 = np.hypot(a2, b2)
    C_bar = 0.5 * (C1 + C2)
    C_bar7 = np.power(C_bar, 7)
    G = 0.5 * (1.0 - np.sqrt(C_bar7 / (C_bar7 + _POW25_7)))

    a1p = (1.0 + G) * a1
    a2p = (1.0 + G) * a2
    C1p = np.hypot(a1p, b1)
    C2p = np.hypot(a2p, b2)

    h1p = np.mod(np.degrees(np.arctan2(b1, a1p)), 360.0)
    h2p = np.mod(np.degrees(np.arctan2(b2, a2p)), 360.0)
    h1p = np.where((b1 == 0.0) & (a1p == 0.0), 0.0, h1p)
    h2p = np.where((b2 == 0.0) & (a2p == 0.0), 0.0, h2p)

    dLp = L2 - L1
    dCp = C2p - C1p
    Cprod = C1p * C2p
    raw_dh = h2p - h1p
    dhp = np.where(
        Cprod == 0.0,
        0.0,
        np.where(
            np.abs(raw_dh) <= 180.0,
            raw_dh,
            np.where(raw_dh > 180.0, raw_dh - 360.0, raw_dh + 360.0),
        ),
    )
    dHp = 2.0 * np.sqrt(np.maximum(Cprod, 0.0)) * np.sin(np.radians(0.5 * dhp))

    Lbp = 0.5 * (L1 + L2)
    Cbp = 0.5 * (C1p + C2p)
    hsum = h1p + h2p
    hbp = np.where(
        Cprod == 0.0,
        hsum,
        np.where(
            np.abs(h1p - h2p) <= 180.0,
            0.5 * hsum,
            np.where(hsum < 360.0, 0.5 * (hsum + 360.0), 0.5 * (hsum - 360.0)),
        ),
    )

    T = (
        1.0
        - 0.17 * np.cos(np.radians(hbp - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * hbp))
        + 0.32 * np.cos(np.radians(3.0 * hbp + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * hbp - 63.0))
    )
    dtheta = 30.0 * np.exp(-(((hbp - 275.0) / 25.0) ** 2))
    Cbp7 = np.power(Cbp, 7)
    RC = 2.0 * np.sqrt(Cbp7 / (Cbp7 + _POW25_7))
    L50 = Lbp - 50.0
    SL = 1.0 + (0.015 * L50 * L50) / np.sqrt(20.0 + L50 * L50)
    SC = 1.0 + 0.045 * Cbp
    SH = 1.0 + 0.015 * Cbp * T
    RT = -np.sin(np.radians(2.0 * dtheta)) * RC

    tL = dLp / SL
    tC = dCp / SC
    tH = dHp / SH
    chr_sq = np.maximum(tC * tC + tH * tH + RT * tC * tH, 0.0)
    return eta_L2 * (tL * tL) + eta_C2 * chr_sq


def _extract_rag_and_perim(
    face_id: np.ndarray,
    v4_edge: np.ndarray,
    n_faces: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract 4-connected RAG edges `(ea, eb, w_uv, b_sum_uv)` and exact per-face perimeter `perim`."""
    from .subpixel_accel_cpp import extract_rag_and_perim_cpp

    res_cpp = extract_rag_and_perim_cpp(face_id, v4_edge, n_faces)
    if res_cpp is not None:
        return res_cpp

    dh = face_id[:-1, :] != face_id[1:, :]
    ra_h = face_id[:-1, :][dh]
    rb_h = face_id[1:, :][dh]
    bh = np.maximum(v4_edge[:-1, :][dh], v4_edge[1:, :][dh])

    dv = face_id[:, :-1] != face_id[:, 1:]
    ra_v = face_id[:, :-1][dv]
    rb_v = face_id[:, 1:][dv]
    bv = np.maximum(v4_edge[:, :-1][dv], v4_edge[:, 1:][dv])

    ra = np.concatenate([ra_h, ra_v]).astype(np.int64)
    rb = np.concatenate([rb_h, rb_v]).astype(np.int64)
    sb = np.concatenate([bh, bv]).astype(np.float64)

    perim = np.zeros(n_faces, dtype=np.int64)
    if len(ra) > 0:
        perim += np.bincount(ra, minlength=n_faces)
        perim += np.bincount(rb, minlength=n_faces)
    perim += np.bincount(face_id[0, :], minlength=n_faces)
    perim += np.bincount(face_id[-1, :], minlength=n_faces)
    perim += np.bincount(face_id[:, 0], minlength=n_faces)
    perim += np.bincount(face_id[:, -1], minlength=n_faces)
    perim = np.maximum(perim, 4)

    if len(ra) == 0:
        empty_i = np.empty(0, dtype=np.int32)
        empty_f = np.empty(0, dtype=np.float64)
        return empty_i, empty_i, empty_i, empty_f, perim

    lo = np.minimum(ra, rb)
    hi = np.maximum(ra, rb)
    keys = (lo << 32) | hi
    uk, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
    b_sum = np.bincount(inv, weights=sb, minlength=len(uk))
    ea = (uk >> 32).astype(np.int32)
    eb = (uk & 0xFFFFFFFF).astype(np.int32)
    return ea, eb, cnt.astype(np.int32), b_sum, perim


def _compute_line_flags_vec(
    area_arr: np.ndarray,
    skel_cnt: np.ndarray,
    body_cnt: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """First-Class Citizen predicates: `(has_skel, is_line)`.

    `has_skel` anchors genuine CNN centerlines (including 1-3 px pure-skeleton micro-fragments
    so thin diagonal strokes always merge along-stroke instead of being swallowed by background).
    `is_line` additionally covers dense stroke-body cores of bold outlines (`body_cnt >= 0.45 * area`).
    """
    has_skel = (
        ((skel_cnt >= 2) & (skel_cnt >= 0.10 * area_arr))
        | ((area_arr <= 3) & (skel_cnt >= 1) & (skel_cnt >= 0.50 * area_arr))
    )
    is_line = has_skel | ((area_arr >= 6) & (body_cnt >= 0.45 * area_arr))
    return has_skel, is_line


def _score_edges_vec(
    ea: np.ndarray,
    eb: np.ndarray,
    w_arr: np.ndarray,
    bsum_arr: np.ndarray,
    area_arr: np.ndarray,
    perim_arr: np.ndarray,
    lab_arr: np.ndarray,
    is_line_arr: np.ndarray,
    has_skel_arr: np.ndarray,
    *,
    alpha: float,
    sig_L2: float,
    sig_C2: float,
    rfov: float,
    a_ricco: float,
    along_stroke_mult: float,
) -> np.ndarray:
    """Vectorized exact First-Class-Line + Bayesian S-CIELAB Mumford-Shah edge score (`ΔE_JND^2`)."""
    au = area_arr[ea].astype(np.float64)
    av = area_arr[eb].astype(np.float64)
    inv_s = 1.0 / (au + av)
    ru = au / perim_arr[ea].astype(np.float64)
    rv = av / perim_arr[eb].astype(np.float64)
    r_eff = (av * ru + au * rv) * inv_s
    r2 = r_eff * r_eff

    lu_flag = is_line_arr[ea]
    lv_flag = is_line_arr[eb]
    both_line = lu_flag & lv_flag
    # Threat to a First-Class stroke = stroke face is the smaller (or comparable <=2x) absorbed face
    raw_threat = (lu_flag & (~lv_flag) & (au <= 2.0 * av)) | (lv_flag & (~lu_flag) & (av <= 2.0 * au))
    threat_has_skel = np.where(lu_flag & (~lv_flag), has_skel_arr[ea], has_skel_arr[eb])

    # Sharp acuity for First-Class strokes threatened by background; normal S-CSF elsewhere
    eff_sig_L2 = np.where(raw_threat, 0.18 * 0.18, sig_L2)
    eff_sig_C2 = np.where(raw_threat, 0.90 * 0.90, sig_C2)
    de2 = _ciede2000_scsf_sq_vec(lab_arr[ea], lab_arr[eb], r2 / (r2 + eff_sig_L2), r2 / (r2 + eff_sig_C2))

    # Drop First-Class barrier on low-contrast body-only halo spillover (`~has_skel` and `dE < 6.0`)
    # so fill-edge glow fringes merge cleanly into their parent fill while all real strokes stay protected.
    line_threatened = raw_threat & (threat_has_skel | (de2 >= 36.0))

    w_f = w_arr.astype(np.float64)
    d1x = (0.5 * au * av * inv_s) / w_f
    sum_1d = d1x / (d1x + rfov)
    # Verified 1D CNN centerlines (`threat_has_skel`) must never suffer 12x 2D-blob foveal decay on 0.5-px hairlines
    sum_1d_threat = np.where(threat_has_skel, np.maximum(0.34, d1x / (d1x + 0.45)), sum_1d)

    # 2D Ricco optical resolution decay (`A_1x / (A_1x + A_ricco)`) applies ONLY to non-threatened faces
    # (wipes out non-stroke sub-pixel AA dust while NEVER decaying First-Class lines/hairlines!)
    a1x = 0.25 * (au * av * inv_s)
    sum_2d = a1x / (a1x + a_ricco)
    sum_fac = np.where(line_threatened, sum_1d_threat, np.minimum(sum_1d, sum_2d))

    # Bayesian V4 boundary prior across the 3 edge types
    b_uv = bsum_arr / w_f
    min_a = np.minimum(au, av)
    # High-contrast (`de2 >= 144`) CNN-walled (`b_uv >= 0.62`) features of `>= 4 px @ 2x` (e.g. thin colored
    # rims, enclosed dots, catchlights) must never suffer 2D Ricco speck collapse across their CNN wall
    walled_hi_contrast = (~both_line) & (~line_threatened) & (min_a >= 4.0) & (b_uv >= 0.62) & (de2 >= 144.0)
    sum_fac = np.where(walled_hi_contrast, np.maximum(sum_fac, 0.34), sum_fac)

    v4_trust = np.clip((min_a - 2.0) * (1.0 / 6.0), 0.0, 1.0)
    bfac_non = np.maximum(0.25, 1.0 - alpha * v4_trust * b_uv)
    bfac_threat = np.maximum(0.18, 1.0 - 0.80 * np.maximum(b_uv, 0.72))

    bfac = np.where(both_line, 1.0, np.where(line_threatened, bfac_threat, bfac_non))
    score = (sum_fac * de2) / bfac
    score = np.where(both_line, score * float(along_stroke_mult), score)
    return score


def _boruvka_batch_coarsen(
    face_id: np.ndarray,
    sr_clean: np.ndarray,
    v4_edge: np.ndarray,
    skel_u8: np.ndarray,
    body_u8: np.ndarray,
    n_faces: int,
    *,
    thr_sq: float,
    alpha: float,
    sig_L2: float,
    sig_C2: float,
    rfov: float,
    a_ricco: float,
    along_stroke_mult: float,
    yf: float,
    ym: float,
    heap_target_faces: int = 35000,
) -> tuple[np.ndarray, int]:
    """Fast vectorized ascending-energy batch coarsening until `n_faces <= heap_target_faces`."""
    cur = face_id
    cur_n = int(n_faces)
    rf = sr_clean.reshape(-1, 3).astype(np.float64)
    sk_f = skel_u8.ravel()
    bd_f = body_u8.ravel()

    schedule = (0.25, 0.55, 0.82, 0.96)
    for frac in schedule:
        if cur_n <= heap_target_faces:
            break
        thr = thr_sq * frac
        ea, eb, w_arr, bsum_arr, perim_arr = _extract_rag_and_perim(cur, v4_edge, cur_n)
        if len(ea) == 0:
            break

        fl = cur.ravel()
        area_arr = np.bincount(fl, minlength=cur_n).astype(np.int64)
        skel_cnt = np.bincount(fl, weights=sk_f, minlength=cur_n).astype(np.int64)
        body_cnt = np.bincount(fl, weights=bd_f, minlength=cur_n).astype(np.int64)
        has_skel_arr, is_line_arr = _compute_line_flags_vec(area_arr, skel_cnt, body_cnt)

        inv_a = 1.0 / np.maximum(area_arr, 1)
        mean_rgb = np.stack(
            [
                np.bincount(fl, weights=rf[:, 0], minlength=cur_n) * inv_a,
                np.bincount(fl, weights=rf[:, 1], minlength=cur_n) * inv_a,
                np.bincount(fl, weights=rf[:, 2], minlength=cur_n) * inv_a,
            ],
            axis=1,
        )
        lab_arr = rgb_to_mesopic_cielab(mean_rgb, y_flare=yf, y_mesopic=ym)
        scores = _score_edges_vec(
            ea, eb, w_arr, bsum_arr, area_arr, perim_arr, lab_arr, is_line_arr, has_skel_arr,
            alpha=alpha, sig_L2=sig_L2, sig_C2=sig_C2, rfov=rfov, a_ricco=a_ricco,
            along_stroke_mult=along_stroke_mult,
        )

        hit = np.nonzero(scores < thr)[0]
        if len(hit) == 0:
            continue

        order = hit[np.argsort(scores[hit], kind="mergesort")]
        ea_o = ea[order].tolist()
        eb_o = eb[order].tolist()
        areas = area_arr.tolist()

        parent = list(range(cur_n))
        locked = bytearray(cur_n)
        absorbed_budget = [0] * cur_n
        n_merged = 0

        for u, v in zip(ea_o, eb_o):
            if locked[u] or locked[v]:
                if locked[u] and locked[v]:
                    continue
                if locked[u]:
                    u, v = v, u
                if parent[v] != v:
                    continue
                au = areas[u]
                av = areas[v]
                if au * 20 > av or absorbed_budget[v] + au > max(1, av // 12):
                    continue
                parent[u] = v
                locked[u] = 1
                absorbed_budget[v] += au
                n_merged += 1
                continue

            au = areas[u]
            av = areas[v]
            if au < av:
                u, v = v, u
                au, av = av, au
            parent[v] = u
            locked[v] = 1
            if av * 20 <= au:
                absorbed_budget[u] += av
                if absorbed_budget[u] >= max(1, au // 12):
                    locked[u] = 1
            else:
                locked[u] = 1
            n_merged += 1

        if n_merged == 0:
            continue

        for i in range(cur_n):
            r = i
            while parent[r] != r:
                r = parent[r]
            parent[i] = r
        root_arr = np.asarray(parent, dtype=np.int32)
        _, compact = np.unique(root_arr, return_inverse=True)
        cur = compact[cur].astype(np.int32)
        cur_n = int(compact.max()) + 1

    return cur, cur_n


def mumford_shah_scielab_merge_2x(
    face_id: np.ndarray,
    sr_clean: np.ndarray,
    bnd_2x: np.ndarray,
    n_faces: int,
    *,
    ic_2x: np.ndarray | None = None,
    skel_2x: np.ndarray | None = None,
    stroke_body_2x: np.ndarray | None = None,
    jnd_base: float = 3.0,
    r_fovea: float = 2.5,
    a_ricco: float = 16.0,
    bnd_alpha: float = 0.60,
    along_stroke_mult: float = 1.0,
    sigma_L: float = 0.22,
    sigma_C: float = 1.25,
    y_flare: float = 0.025,
    y_mesopic: float = 0.020,
) -> tuple[np.ndarray, int]:
    """Global First-Class-Line + Bayesian S-CIELAB Mumford-Shah greedy energy minimization."""
    if n_faces < 2 or jnd_base <= 0.0:
        return face_id, n_faces

    thr_sq = float(jnd_base) * float(jnd_base)
    alpha = float(bnd_alpha)
    sig_L2 = float(sigma_L) * float(sigma_L)
    sig_C2 = float(sigma_C) * float(sigma_C)
    rfov = float(r_fovea)
    aric = float(a_ricco)
    asm = float(along_stroke_mult)
    yf = float(y_flare)
    ym = float(y_mesopic)

    h2, w2 = face_id.shape
    skel_u8 = skel_2x.astype(np.uint8) if skel_2x is not None else np.zeros((h2, w2), dtype=np.uint8)
    body_u8 = stroke_body_2x.astype(np.uint8) if stroke_body_2x is not None else skel_u8
    v4_edge = np.maximum(bnd_2x, 0.85 * ic_2x) if ic_2x is not None else bnd_2x

    from .subpixel_accel_cpp import mumford_shah_scielab_merge_cpp

    res_cpp = mumford_shah_scielab_merge_cpp(
        face_id,
        sr_clean,
        v4_edge,
        skel_u8,
        body_u8,
        n_faces,
        jnd_base=float(jnd_base),
        r_fovea=rfov,
        a_ricco=aric,
        bnd_alpha=alpha,
        along_stroke_mult=asm,
        sigma_L=float(sigma_L),
        sigma_C=float(sigma_C),
        y_flare=yf,
        y_mesopic=ym,
    )
    if res_cpp is not None:
        return res_cpp

    if n_faces > 35000:
        face_id, n_faces = _boruvka_batch_coarsen(
            face_id, sr_clean, v4_edge, skel_u8, body_u8, n_faces,
            thr_sq=thr_sq, alpha=alpha, sig_L2=sig_L2, sig_C2=sig_C2, rfov=rfov,
            a_ricco=aric, along_stroke_mult=asm, yf=yf, ym=ym,
            heap_target_faces=35000,
        )
        if n_faces < 2:
            return face_id, n_faces

    ea, eb, w_arr, bsum_arr, perim_arr = _extract_rag_and_perim(face_id, v4_edge, n_faces)
    if len(ea) == 0:
        return face_id, n_faces

    fl = face_id.ravel()
    rf = sr_clean.reshape(-1, 3).astype(np.float64)
    area_arr = np.bincount(fl, minlength=n_faces).astype(np.int64)
    skel_arr = np.bincount(fl, weights=skel_u8.ravel(), minlength=n_faces).astype(np.int64)
    body_arr = np.bincount(fl, weights=body_u8.ravel(), minlength=n_faces).astype(np.int64)
    has_skel_arr, is_line_arr = _compute_line_flags_vec(area_arr, skel_arr, body_arr)

    sum_r_arr = np.bincount(fl, weights=rf[:, 0], minlength=n_faces)
    sum_g_arr = np.bincount(fl, weights=rf[:, 1], minlength=n_faces)
    sum_b_arr = np.bincount(fl, weights=rf[:, 2], minlength=n_faces)

    inv_a = 1.0 / np.maximum(area_arr, 1)
    mean_rgb = np.stack([sum_r_arr * inv_a, sum_g_arr * inv_a, sum_b_arr * inv_a], axis=1)
    init_lab = rgb_to_mesopic_cielab(mean_rgb, y_flare=yf, y_mesopic=ym)
    init_scores = _score_edges_vec(
        ea, eb, w_arr, bsum_arr, area_arr, perim_arr, init_lab, is_line_arr, has_skel_arr,
        alpha=alpha, sig_L2=sig_L2, sig_C2=sig_C2, rfov=rfov, a_ricco=aric,
        along_stroke_mult=asm,
    )

    cand_idx = np.nonzero(init_scores < thr_sq)[0]
    if len(cand_idx) == 0:
        return face_id, n_faces

    area = area_arr.tolist()
    perim = perim_arr.tolist()
    skel_c = skel_arr.tolist()
    body_c = body_arr.tolist()
    has_skel = has_skel_arr.tolist()
    is_line = is_line_arr.tolist()
    sum_r = sum_r_arr.tolist()
    sum_g = sum_g_arr.tolist()
    sum_b = sum_b_arr.tolist()
    lab_L = init_lab[:, 0].astype(np.float64).tolist()
    lab_a = init_lab[:, 1].astype(np.float64).tolist()
    lab_b = init_lab[:, 2].astype(np.float64).tolist()

    snap_area = area[:]
    snap_L = lab_L[:]
    snap_a = lab_a[:]
    snap_b = lab_b[:]

    parent = list(range(n_faces))
    alive = [True] * n_faces

    adj: list[dict[int, list[float]]] = [{} for _ in range(n_faces)]
    for u, v, w_uv, b_uv_s in zip(ea.tolist(), eb.tolist(), w_arr.astype(np.float64).tolist(), bsum_arr.tolist()):
        adj[u][v] = [w_uv, b_uv_s]
        adj[v][u] = [w_uv, b_uv_s]

    _scsf_sq = ciede2000_scsf_sq_scalar
    _rgb2lab = rgb_to_mesopic_cielab_scalar
    _heappush = heapq.heappush
    _heappop = heapq.heappop
    inv6 = 1.0 / 6.0
    st_L2 = 0.18 * 0.18
    st_C2 = 0.90 * 0.90

    def _edge_score(u: int, v: int, w_uv: float, b_sum_uv: float) -> float:
        au = area[u]
        av = area[v]
        inv_s = 1.0 / (au + av)
        ru = au / perim[u]
        rv = av / perim[v]
        r_eff = (av * ru + au * rv) * inv_s
        r2 = r_eff * r_eff

        lu_f = is_line[u]
        lv_f = is_line[v]
        both_l = lu_f and lv_f
        raw_threat = (lu_f and (not lv_f) and au <= 2 * av) or (lv_f and (not lu_f) and av <= 2 * au)

        if raw_threat:
            eta_L2 = r2 / (r2 + st_L2)
            eta_C2 = r2 / (r2 + st_C2)
        else:
            eta_L2 = r2 / (r2 + sig_L2)
            eta_C2 = r2 / (r2 + sig_C2)

        de2 = _scsf_sq(lab_L[u], lab_a[u], lab_b[u], lab_L[v], lab_a[v], lab_b[v], eta_L2, eta_C2)
        t_has_sk = has_skel[u] if (lu_f and not lv_f) else has_skel[v]
        threat = raw_threat and (t_has_sk or de2 >= 36.0)
        d_1x = (0.5 * au * av * inv_s) / w_uv
        sum_1d = d_1x / (d_1x + rfov)

        if threat:
            if t_has_sk:
                s_sk = d_1x / (d_1x + 0.45)
                sum_fac = s_sk if s_sk > 0.34 else 0.34
            else:
                sum_fac = sum_1d
            b_uv = b_sum_uv / w_uv
            b_eff = b_uv if b_uv > 0.72 else 0.72
            bnd_fac = 1.0 - 0.80 * b_eff
            if bnd_fac < 0.18:
                bnd_fac = 0.18
            return (sum_fac * de2) / bnd_fac

        a1x = 0.25 * (au * av * inv_s)
        sum_2d = a1x / (a1x + aric)
        sum_fac = sum_1d if sum_1d < sum_2d else sum_2d

        if both_l:
            return (sum_fac * de2) * asm

        min_a = au if au < av else av
        b_uv = b_sum_uv / w_uv
        if min_a >= 4 and b_uv >= 0.62 and de2 >= 144.0 and sum_fac < 0.34:
            sum_fac = 0.34
        if min_a <= 2:
            bnd_fac = 1.0
        elif min_a < 8:
            bnd_fac = 1.0 - alpha * ((min_a - 2) * inv6) * b_uv
        else:
            bnd_fac = 1.0 - alpha * b_uv
        if bnd_fac < 0.25:
            bnd_fac = 0.25
        return (sum_fac * de2) / bnd_fac

    heap: list[tuple[float, int, int]] = [
        (float(init_scores[i]), int(ea[i]), int(eb[i])) for i in cand_idx.tolist()
    ]
    heapq.heapify(heap)

    def _drain_heap() -> None:
        while heap:
            sc_old, u, v = _heappop(heap)
            if sc_old >= thr_sq:
                break
            if not alive[u] or not alive[v]:
                continue
            edge_uv = adj[u].get(v)
            if edge_uv is None:
                continue

            sc_now = _edge_score(u, v, edge_uv[0], edge_uv[1])
            if sc_now >= thr_sq:
                continue
            if sc_now > sc_old * 1.0005:
                _heappush(heap, (sc_now, u, v))
                continue

            if len(adj[u]) < len(adj[v]):
                u, v = v, u
                edge_uv = adj[u][v]

            w_uv = edge_uv[0]
            adj[u].pop(v, None)
            adj[v].pop(u, None)

            parent[v] = u
            alive[v] = False
            new_a = area[u] + area[v]
            area[u] = new_a
            new_p = perim[u] + perim[v] - int(2 * w_uv)
            perim[u] = new_p if new_p >= 4 else 4

            new_sk = skel_c[u] + skel_c[v]
            new_bd = body_c[u] + body_c[v]
            skel_c[u] = new_sk
            body_c[u] = new_bd
            old_line_u = is_line[u]
            old_skel_u = has_skel[u]
            new_skel_u = (new_sk >= 2 and new_sk >= 0.10 * new_a) or (
                new_a <= 3 and new_sk >= 1 and new_sk >= 0.50 * new_a
            )
            new_line_u = new_skel_u or (new_a >= 6 and new_bd >= 0.45 * new_a)
            has_skel[u] = new_skel_u
            is_line[u] = new_line_u

            sr_u = sum_r[u] + sum_r[v]
            sg_u = sum_g[u] + sum_g[v]
            sb_u = sum_b[u] + sum_b[v]
            sum_r[u] = sr_u
            sum_g[u] = sg_u
            sum_b[u] = sb_u

            inv_na = 1.0 / new_a
            lu, au_c, bu_c = _rgb2lab(sr_u * inv_na, sg_u * inv_na, sb_u * inv_na, yf, ym)
            lab_L[u] = lu
            lab_a[u] = au_c
            lab_b[u] = bu_c

            adj_u = adj[u]
            touched: list[int] = []
            for nb, evn in adj[v].items():
                adj[nb].pop(v, None)
                if nb == u or not alive[nb]:
                    continue
                existing = adj_u.get(nb)
                if existing is not None:
                    nw = existing[0] + evn[0]
                    nb_s = existing[1] + evn[1]
                    existing[0] = nw
                    existing[1] = nb_s
                    adj[nb][u][0] = nw
                    adj[nb][u][1] = nb_s
                else:
                    adj_u[nb] = [evn[0], evn[1]]
                    adj[nb][u] = [evn[0], evn[1]]
                touched.append(nb)
            adj[v].clear()

            drifted = (
                len(adj_u) <= 24
                or (new_line_u != old_line_u)
                or (new_skel_u != old_skel_u)
                or new_a >= snap_area[u] * 1.35
                or (abs(lu - snap_L[u]) + abs(au_c - snap_a[u]) + abs(bu_c - snap_b[u])) >= 0.75
            )
            if drifted:
                snap_area[u] = new_a
                snap_L[u] = lu
                snap_a[u] = au_c
                snap_b[u] = bu_c
                for nb, eun in adj_u.items():
                    sc_n = _edge_score(u, nb, eun[0], eun[1])
                    if sc_n < thr_sq:
                        _heappush(heap, (sc_n, u, nb))
            else:
                for nb in touched:
                    eun = adj_u[nb]
                    sc_n = _edge_score(u, nb, eun[0], eun[1])
                    if sc_n < thr_sq:
                        _heappush(heap, (sc_n, u, nb))

    _drain_heap()

    for _ in range(3):
        live_u: list[int] = []
        live_v: list[int] = []
        live_w: list[float] = []
        live_b: list[float] = []
        for u in range(n_faces):
            if not alive[u]:
                continue
            for v, euv in adj[u].items():
                if u < v and alive[v]:
                    live_u.append(u)
                    live_v.append(v)
                    live_w.append(euv[0])
                    live_b.append(euv[1])
        if not live_u:
            break
        ua = np.asarray(live_u, dtype=np.int32)
        va = np.asarray(live_v, dtype=np.int32)
        wa = np.asarray(live_w, dtype=np.float64)
        ba = np.asarray(live_b, dtype=np.float64)
        sc_rem = _score_edges_vec(
            ua, va, wa, ba,
            np.asarray(area, dtype=np.int64),
            np.asarray(perim, dtype=np.int64),
            np.column_stack([lab_L, lab_a, lab_b]),
            np.asarray(is_line, dtype=bool),
            np.asarray(has_skel, dtype=bool),
            alpha=alpha, sig_L2=sig_L2, sig_C2=sig_C2, rfov=rfov, a_ricco=aric,
            along_stroke_mult=asm,
        )
        hit = np.nonzero(sc_rem < thr_sq)[0]
        if len(hit) == 0:
            break
        heap = [(float(sc_rem[i]), int(ua[i]), int(va[i])) for i in hit.tolist()]
        heapq.heapify(heap)
        _drain_heap()

    roots = [0] * n_faces
    for i in range(n_faces):
        r = i
        while parent[r] != r:
            r = parent[r]
        curr = i
        while parent[curr] != r:
            nxt = parent[curr]
            parent[curr] = r
            curr = nxt
        roots[i] = r

    root_arr = np.asarray(roots, dtype=np.int32)
    _, compact = np.unique(root_arr, return_inverse=True)
    new_face_id = compact[face_id].astype(np.int32)
    return new_face_id, int(compact.max()) + 1


def _srgb_to_lin_vec(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.04045, c / 12.92, np.power(np.maximum((c + 0.055) / 1.055, 0.0), 2.4))


def _lin_to_srgb_vec(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(np.maximum(c, 0.0), 1.0 / 2.4) - 0.055)


def _enforce_connected_split_2x(
    cur_2d: np.ndarray,
    p_idx: np.ndarray,
    go_a: np.ndarray,
    a: int,
    b: int,
    w2: int,
    h2: int,
) -> np.ndarray:
    """Guarantee every split piece stays 4-connected to its target flank (zero detached micro-islands)."""
    if len(p_idx) <= 1 or bool(np.all(go_a)) or not bool(np.any(go_a)):
        return go_a
    ys = p_idx // w2
    xs = p_idx - ys * w2
    y0 = max(0, int(ys.min()) - 1)
    y1 = min(h2, int(ys.max()) + 2)
    x0 = max(0, int(xs.min()) - 1)
    x1 = min(w2, int(xs.max()) + 2)
    bh, bw = y1 - y0, x1 - x0
    ly = ys - y0
    lx = xs - x0

    patch = cur_2d[y0:y1, x0:x1]
    out_go_a = go_a.copy()

    # Check A-assigned sub-components: any component not 4-touching existing `a` flips to `b`
    for target_is_a, target_lbl in ((True, a), (False, b)):
        sel = out_go_a if target_is_a else (~out_go_a)
        if not np.any(sel):
            continue
        mask_p = np.zeros((bh, bw), dtype=np.uint8)
        mask_p[ly[sel], lx[sel]] = 1
        cc = sk_label(mask_p, connectivity=1)
        n_cc = int(cc.max())
        if n_cc == 0:
            continue
        touch_lbl = patch == target_lbl
        adj_t = np.zeros((bh, bw), dtype=bool)
        adj_t[1:, :] |= touch_lbl[:-1, :]
        adj_t[:-1, :] |= touch_lbl[1:, :]
        adj_t[:, 1:] |= touch_lbl[:, :-1]
        adj_t[:, :-1] |= touch_lbl[:, 1:]

        valid_cc = np.zeros(n_cc + 1, dtype=bool)
        hit_cc = cc[mask_p.astype(bool) & adj_t]
        if len(hit_cc) > 0:
            valid_cc[hit_cc] = True
        pix_cc = cc[ly, lx]
        detached = sel & (pix_cc > 0) & (~valid_cc[pix_cc])
        if np.any(detached):
            out_go_a[detached] = not target_is_a

    return out_go_a


def split_aa_slivers_energy_2x(
    face_id: np.ndarray,
    n_faces: int,
    sr_clean: np.ndarray,
    bnd_2x: np.ndarray,
    *,
    ic_2x: np.ndarray | None = None,
    skel_2x: np.ndarray | None = None,
    stroke_body_2x: np.ndarray | None = None,
    jnd_base: float = 3.2,
    r_fovea: float = 2.5,
    sigma_L: float = 0.22,
    sigma_C: float = 1.25,
    y_flare: float = 0.025,
    y_mesopic: float = 0.020,
    max_passes: int = 5,
) -> tuple[np.ndarray, int]:
    """Move 2: Parallel disjoint optical-AA sliver split (sRGB + Linear light) with exact stroke protection."""
    cur = face_id.copy()
    cur_n = int(n_faces)
    if cur_n < 3 or jnd_base <= 0.0:
        return cur, cur_n

    h2, w2 = cur.shape
    skel_u8 = skel_2x.astype(np.uint8) if skel_2x is not None else np.zeros((h2, w2), dtype=np.uint8)
    body_u8 = stroke_body_2x.astype(np.uint8) if stroke_body_2x is not None else skel_u8
    v4_edge = np.maximum(bnd_2x, 0.85 * ic_2x) if ic_2x is not None else bnd_2x

    sr_f = sr_clean.astype(np.float32)
    sr_srgb = sr_f * (1.0 / 255.0)
    sig_L2 = float(sigma_L) * float(sigma_L)
    sig_C2 = float(sigma_C) * float(sigma_C)
    lam_energy = float(r_fovea) * float(jnd_base) * float(jnd_base)
    yf = float(y_flare)
    ym = float(y_mesopic)

    for _ in range(max(1, int(max_passes))):
        ea, eb, w_arr, _, perim_arr = _extract_rag_and_perim(cur, v4_edge, cur_n)
        if len(ea) == 0:
            break

        fl = cur.ravel()
        rf = sr_clean.reshape(-1, 3).astype(np.float64)
        areas = np.bincount(fl, minlength=cur_n).astype(np.int64)
        skel_cnt = np.bincount(fl, weights=skel_u8.ravel(), minlength=cur_n).astype(np.int64)
        body_cnt = np.bincount(fl, weights=body_u8.ravel(), minlength=cur_n).astype(np.int64)
        skel_frac = skel_cnt / np.maximum(areas, 1)
        body_frac = body_cnt / np.maximum(areas, 1)

        inv_a = 1.0 / np.maximum(areas, 1)
        mean_rgb = np.stack(
            [
                np.bincount(fl, weights=rf[:, 0], minlength=cur_n) * inv_a,
                np.bincount(fl, weights=rf[:, 1], minlength=cur_n) * inv_a,
                np.bincount(fl, weights=rf[:, 2], minlength=cur_n) * inv_a,
            ],
            axis=1,
        )
        mean_srgb = mean_rgb * (1.0 / 255.0)
        mean_lin = _srgb_to_lin_vec(mean_srgb)
        mean_lab = rgb_to_mesopic_cielab(mean_rgb, y_flare=yf, y_mesopic=ym).astype(np.float64)

        top1_id = np.full(cur_n, -1, dtype=np.int32)
        top1_w = np.zeros(cur_n, dtype=np.int32)
        top2_id = np.full(cur_n, -1, dtype=np.int32)
        top2_w = np.zeros(cur_n, dtype=np.int32)
        top3_id = np.full(cur_n, -1, dtype=np.int32)
        top3_w = np.zeros(cur_n, dtype=np.int32)

        for u, v, w_uv in zip(ea.tolist(), eb.tolist(), w_arr.tolist()):
            if w_uv > top1_w[u]:
                top3_id[u], top3_w[u] = top2_id[u], top2_w[u]
                top2_id[u], top2_w[u] = top1_id[u], top1_w[u]
                top1_id[u], top1_w[u] = v, w_uv
            elif w_uv > top2_w[u]:
                top3_id[u], top3_w[u] = top2_id[u], top2_w[u]
                top2_id[u], top2_w[u] = v, w_uv
            elif w_uv > top3_w[u]:
                top3_id[u], top3_w[u] = v, w_uv
            if w_uv > top1_w[v]:
                top3_id[v], top3_w[v] = top2_id[v], top2_w[v]
                top2_id[v], top2_w[v] = top1_id[v], top1_w[v]
                top1_id[v], top1_w[v] = u, w_uv
            elif w_uv > top2_w[v]:
                top3_id[v], top3_w[v] = top2_id[v], top2_w[v]
                top2_id[v], top2_w[v] = u, w_uv
            elif w_uv > top3_w[v]:
                top3_id[v], top3_w[v] = u, w_uv

        # If top1 and top2 are two disconnected faces with nearly identical color (e.g. AA cap wedged between
        # two same-color strokes + contrasting background), promote top3 as the true second contrasting flank!
        has123 = (top1_id >= 0) & (top2_id >= 0) & (top3_id >= 0)
        if np.any(has123):
            idx123 = np.nonzero(has123)[0]
            d12_sq = np.sum((mean_srgb[top1_id[idx123]] - mean_srgb[top2_id[idx123]]) ** 2, axis=1)
            d13_sq = np.sum((mean_srgb[top1_id[idx123]] - mean_srgb[top3_id[idx123]]) ** 2, axis=1)
            swap = (d12_sq < 0.008) & (d13_sq >= 0.020)
            if np.any(swap):
                si = idx123[swap]
                # Combine same-color flank weights into top1_w while keeping top1_id as receiving region
                top1_w[si] = top1_w[si] + top2_w[si]
                top2_id[si] = top3_id[si]
                top2_w[si] = top3_w[si]

        perim_f = perim_arr.astype(np.float64)
        r_m = areas / perim_f
        both_cov = (top1_w + top2_w) >= 0.55 * perim_f
        full_enc = (areas <= 24) & (r_m <= 0.75) & ((top1_w + top2_w) >= 0.90 * perim_f)
        cand_mask = (
            (top1_id >= 0)
            & (top2_id >= 0)
            & (areas >= 1)
            & (r_m <= 2.0)
            & (
                ((top2_w >= 0.18 * perim_f) & both_cov)
                | (full_enc & (top2_w >= 0.10 * perim_f))
            )
        )
        cands = np.nonzero(cand_mask)[0]
        if len(cands) == 0:
            break

        a_ids = top1_id[cands]
        b_ids = top2_id[cands]
        dom_ok = (areas[a_ids] > areas[cands]) & (areas[b_ids] > areas[cands])
        cands, a_ids, b_ids = cands[dom_ok], a_ids[dom_ok], b_ids[dom_ok]
        if len(cands) == 0:
            break

        # Optical colinearity in BOTH sRGB and linear light (physical anti-aliasing occurs in linear light)
        ca, cb, cm = mean_srgb[a_ids], mean_srgb[b_ids], mean_srgb[cands]
        v_ab = cb - ca
        v2 = np.sum(v_ab * v_ab, axis=1)
        t_s = np.sum((cm - ca) * v_ab, axis=1) / np.maximum(v2, 1e-6)
        proj_s = ca + np.clip(t_s, 0.0, 1.0)[:, None] * v_ab
        perp2_s = np.sum((cm - proj_s) ** 2, axis=1)

        la_, lb_, lm_ = mean_lin[a_ids], mean_lin[b_ids], mean_lin[cands]
        vl = lb_ - la_
        vl2 = np.sum(vl * vl, axis=1)
        t_l = np.sum((lm_ - la_) * vl, axis=1) / np.maximum(vl2, 1e-6)
        proj_l = la_ + np.clip(t_l, 0.0, 1.0)[:, None] * vl
        perp2_l = np.sum((cm - _lin_to_srgb_vec(proj_l)) ** 2, axis=1)

        perp2 = np.minimum(perp2_s, perp2_l)
        perp_srgb = np.sqrt(perp2)
        t_eff = np.where(perp2_l < perp2_s, t_l, t_s)

        # Protect smooth gradients (v2 small) & distinct-hue rims (perp_srgb large) while cleaning AA dust & caps
        a_c = areas[cands]
        rm_c = r_m[cands]
        full_sand = (
            ((a_c <= 18) & (rm_c <= 0.78) & ((top1_w[cands] + top2_w[cands]) >= 0.90 * perim_f[cands]))
            | ((a_c <= 28) & (rm_c <= 0.65) & (skel_cnt[cands] <= 2) & ((top1_w[cands] + top2_w[cands]) >= 0.92 * perim_f[cands]))
        )
        p_thr = np.where(a_c <= 2, 0.050, np.where(full_sand, 0.045, 0.022))
        max_perp = np.where(a_c <= 4, 0.11, np.where(full_sand, 0.185, 0.072))
        min_v2 = np.where(rm_c <= 0.85, 0.010, 0.024)

        colin_ok = (
            (v2 >= min_v2)
            & (t_eff > 0.04)
            & (t_eff < 0.96)
            & (perp2 <= p_thr * v2)
            & (perp_srgb <= max_perp)
        )
        cands, a_ids, b_ids, v2_c, perp2_c, perp_c = (
            cands[colin_ok],
            a_ids[colin_ok],
            b_ids[colin_ok],
            v2[colin_ok],
            perp2[colin_ok],
            perp_srgb[colin_ok],
        )
        if len(cands) == 0:
            break

        cand_lut = np.full(cur_n, -1, dtype=np.int32)
        cand_lut[cands] = np.arange(len(cands), dtype=np.int32)
        pix_c = cand_lut[fl]
        hit_idx = np.nonzero(pix_c >= 0)[0]
        if len(hit_idx) == 0:
            break
        hit_cid = pix_c[hit_idx]
        order = np.argsort(hit_cid, kind="mergesort")
        hit_idx = hit_idx[order]
        hit_cid = hit_cid[order]
        splits = np.searchsorted(hit_cid, np.arange(len(cands) + 1))

        # Track deleted vs receiving faces separately so ALL disjoint slivers touching a large background split in 1 pass!
        deleted: set[int] = set()
        receivers: set[int] = set()
        fl_out = fl.copy()
        n_split = 0
        sr_srgb_flat = sr_srgb.reshape(-1, 3)
        sr_flat = sr_f.reshape(-1, 3)

        adj_sets: list[set[int]] = [set() for _ in range(cur_n)]
        for u_e, v_e in zip(ea.tolist(), eb.tolist()):
            adj_sets[u_e].add(v_e)
            adj_sets[v_e].add(u_e)
        mean_C_all = np.hypot(mean_lab[:, 1], mean_lab[:, 2])

        # Connected-component area of chromatic rim beads (`C >= 16, r_m <= 3.5`) so fragmented multi-bead
        # colored rims between two genuine fills (`min_r_m >= 2.5, min_area >= 300`) are never eaten bead-by-bead,
        # while parallel 2nd fringes sitting outside an existing thin rim (`min_r_m < 2.5`) still split cleanly!
        is_rim_bead = (areas >= 2) & (r_m <= 3.5) & (mean_C_all >= 16.0) & (mean_lab[:, 0] >= 42.0)
        rim_par = list(range(cur_n))

        def _rim_find(x: int) -> int:
            while rim_par[x] != x:
                rim_par[x] = rim_par[rim_par[x]]
                x = rim_par[x]
            return x

        for u_e, v_e in zip(ea.tolist(), eb.tolist()):
            if is_rim_bead[u_e] and is_rim_bead[v_e]:
                ru_e, rv_e = _rim_find(u_e), _rim_find(v_e)
                if ru_e != rv_e:
                    rim_par[rv_e] = ru_e
        rim_comp_area = np.zeros(cur_n, dtype=np.int64)
        for idx_r in np.nonzero(is_rim_bead)[0].tolist():
            rim_comp_area[_rim_find(idx_r)] += areas[idx_r]

        for ci in np.argsort(r_m[cands]).tolist():
            m = int(cands[ci])
            a = int(a_ids[ci])
            b = int(b_ids[ci])
            if m in deleted or m in receivers or a in deleted or b in deleted:
                continue

            rm_val = float(r_m[m])
            min_comp_req = 120 if (rm_val < 0.88 and float(perp_c[ci]) < 0.095) else 24
            # Rim chain-link protection: a dim/pinched rim bead bridging >= 2 other rim beads is a chain link
            # (e.g. 'F' stem rim pinched by neighbouring glow) and must never be split away (would break the rim).
            if is_rim_bead[m] and sum(1 for nb_r in adj_sets[m] if nb_r != a and nb_r != b and is_rim_bead[nb_r]) >= 2:
                continue
            if (
                is_rim_bead[m]
                and areas[a] >= 300
                and areas[b] >= 300
                and float(r_m[a]) >= 2.5
                and float(r_m[b]) >= 2.5
                and rim_comp_area[_rim_find(m)] >= min_comp_req
            ):
                continue
            # Guard genuine CNN spines & full-body painted ribbons sitting between distinct flanks
            if (
                (skel_frac[m] >= 0.28 and (rm_val >= 0.62 or skel_cnt[m] >= 3))
                or (body_frac[m] >= 0.78 and skel_cnt[m] >= 3 and rm_val >= 0.62)
            ):
                de_ma = ciede2000_scalar(*mean_lab[m], *mean_lab[a])
                de_mb = ciede2000_scalar(*mean_lab[m], *mean_lab[b])
                if min(de_ma, de_mb) > 10.0:
                    continue

            p_idx = hit_idx[splits[ci] : splits[ci + 1]]
            if len(p_idx) == 0:
                continue

            pix_srgb = sr_srgb_flat[p_idx]
            da2 = np.sum((pix_srgb - mean_srgb[a]) ** 2, axis=1)
            db2 = np.sum((pix_srgb - mean_srgb[b]) ** 2, axis=1)
            go_a = da2 <= db2

            if rm_val <= 1.15:
                accept = True
            elif (
                rm_val <= 1.45
                and float(v2_c[ci]) >= 0.045
                and float(perp2_c[ci]) <= 0.014 * float(v2_c[ci])
                and float(perp_c[ci]) <= 0.068
                and (top1_w[m] + top2_w[m]) >= 0.62 * perim_f[m]
            ):
                accept = True
            else:
                n_a = int(np.sum(go_a))
                n_b = len(p_idx) - n_a
                r2 = rm_val * rm_val
                eta_L2 = r2 / (r2 + sig_L2)
                eta_C2 = r2 / (r2 + sig_C2)
                dD = 0.0
                if n_a > 0:
                    ma_rgb = sr_flat[p_idx[go_a]].mean(axis=0)
                    la_m = rgb_to_mesopic_cielab_scalar(float(ma_rgb[0]), float(ma_rgb[1]), float(ma_rgb[2]), yf, ym)
                    la_t = mean_lab[a]
                    dD += n_a * ciede2000_scsf_sq_scalar(la_m[0], la_m[1], la_m[2], la_t[0], la_t[1], la_t[2], eta_L2, eta_C2)
                if n_b > 0:
                    mb_rgb = sr_flat[p_idx[~go_a]].mean(axis=0)
                    lb_m = rgb_to_mesopic_cielab_scalar(float(mb_rgb[0]), float(mb_rgb[1]), float(mb_rgb[2]), yf, ym)
                    lb_t = mean_lab[b]
                    dD += n_b * ciede2000_scsf_sq_scalar(lb_m[0], lb_m[1], lb_m[2], lb_t[0], lb_t[1], lb_t[2], eta_L2, eta_C2)
                dL = 2.0 * lam_energy * float(top2_w[m])
                accept = dD < dL

            if accept:
                go_a = _enforce_connected_split_2x(cur, p_idx, go_a, a, b, w2, h2)
                fl_out[p_idx[go_a]] = a
                fl_out[p_idx[~go_a]] = b
                deleted.add(m)
                receivers.add(a)
                receivers.add(b)
                n_split += 1

        if n_split == 0:
            break
        cur = (sk_label(fl_out.reshape(cur.shape) + 1, connectivity=1) - 1).astype(np.int32)
        cur_n = int(cur.max()) + 1

    return cur, cur_n


def prune_cnn_boundary_slivers_2x(
    face_id: np.ndarray,
    n_faces: int,
    sr_clean: np.ndarray,
    bnd_2x: np.ndarray,
    ic_2x: np.ndarray | None,
    *,
    max_passes: int = 4,
    y_flare: float = 0.025,
    y_mesopic: float = 0.020,
) -> tuple[np.ndarray, int]:
    """CNN Boundary-Constrained Color Filter.

    Uses V5 `boundary` (0-thickness step edge) vs `line_center` (real painted stroke) to eliminate:
      1. Pure 0-thickness boundary transition slivers (`bnd >= 0.50, lc < 0.32`) where CNN explicitly
         confirms NO painted line exists, even when chroma bleed shifts them off the exact RGB chord.
      2. Desaturated warm-vs-cool hue-clash mud beads along strong step boundaries (`bnd >= 0.62`,
         luminance non-extremum `dL_gap <= 9.5`, chroma strictly below flanking regions) where weak
         line response was triggered by muted gray/taupe/lavender seam artifacts.
    Strictly protects dark ink outlines, hairlines on uniform fills, smooth gradients, and vivid colored rims.
    """
    cur = face_id.copy()
    cur_n = int(n_faces)
    if cur_n < 3 or ic_2x is None:
        return cur, cur_n

    h2, w2 = cur.shape
    sr_srgb_flat = (sr_clean.astype(np.float32) * (1.0 / 255.0)).reshape(-1, 3)
    bnd_flat = bnd_2x.ravel().astype(np.float64)
    ic_flat = ic_2x.ravel().astype(np.float64)
    v4_edge = np.maximum(bnd_2x, 0.85 * ic_2x)

    for _ in range(max(1, int(max_passes))):
        ea, eb, w_arr, _, perim_arr = _extract_rag_and_perim(cur, v4_edge, cur_n)
        if len(ea) == 0:
            break

        fl = cur.ravel()
        rf = sr_clean.reshape(-1, 3).astype(np.float64)
        areas = np.bincount(fl, minlength=cur_n).astype(np.int64)
        inv_a = 1.0 / np.maximum(areas, 1)

        bnd_mean = np.bincount(fl, weights=bnd_flat, minlength=cur_n) * inv_a
        lc_mean = np.bincount(fl, weights=ic_flat, minlength=cur_n) * inv_a

        mean_rgb = np.stack(
            [
                np.bincount(fl, weights=rf[:, 0], minlength=cur_n) * inv_a,
                np.bincount(fl, weights=rf[:, 1], minlength=cur_n) * inv_a,
                np.bincount(fl, weights=rf[:, 2], minlength=cur_n) * inv_a,
            ],
            axis=1,
        )
        mean_srgb = mean_rgb * (1.0 / 255.0)
        mean_lab = rgb_to_mesopic_cielab(mean_rgb, y_flare=y_flare, y_mesopic=y_mesopic).astype(np.float64)
        mean_L = mean_lab[:, 0]
        mean_C = np.hypot(mean_lab[:, 1], mean_lab[:, 2])

        top1_id = np.full(cur_n, -1, dtype=np.int32)
        top1_w = np.zeros(cur_n, dtype=np.int32)
        top2_id = np.full(cur_n, -1, dtype=np.int32)
        top2_w = np.zeros(cur_n, dtype=np.int32)
        for u, v, w_uv in zip(ea.tolist(), eb.tolist(), w_arr.tolist()):
            if w_uv > top1_w[u]:
                top2_id[u], top2_w[u] = top1_id[u], top1_w[u]
                top1_id[u], top1_w[u] = v, w_uv
            elif w_uv > top2_w[u]:
                top2_id[u], top2_w[u] = v, w_uv
            if w_uv > top1_w[v]:
                top2_id[v], top2_w[v] = top1_id[v], top1_w[v]
                top1_id[v], top1_w[v] = u, w_uv
            elif w_uv > top2_w[v]:
                top2_id[v], top2_w[v] = u, w_uv

        perim_f = perim_arr.astype(np.float64)
        r_m = areas / perim_f
        cand_mask = (
            (top1_id >= 0)
            & (top2_id >= 0)
            & (areas >= 1)
            & (areas <= 260)
            & (r_m <= 1.15)
            & (bnd_mean >= 0.50)
            & (top2_w >= 0.18 * perim_f)
            & ((top1_w + top2_w) >= 0.52 * perim_f)
        )
        cands = np.nonzero(cand_mask)[0]
        if len(cands) == 0:
            break

        a_ids = top1_id[cands]
        b_ids = top2_id[cands]
        dom_ok = (areas[a_ids] > areas[cands]) & (areas[b_ids] > areas[cands])
        cands, a_ids, b_ids = cands[dom_ok], a_ids[dom_ok], b_ids[dom_ok]
        if len(cands) == 0:
            break

        ca, cb, cm = mean_srgb[a_ids], mean_srgb[b_ids], mean_srgb[cands]
        v_ab = cb - ca
        v2 = np.sum(v_ab * v_ab, axis=1)
        t_s = np.sum((cm - ca) * v_ab, axis=1) / np.maximum(v2, 1e-6)
        proj_s = ca + np.clip(t_s, 0.0, 1.0)[:, None] * v_ab
        p_rgb = np.sqrt(np.sum((cm - proj_s) ** 2, axis=1))

        la, lb, lm = mean_L[a_ids], mean_L[b_ids], mean_L[cands]
        l_min = np.minimum(la, lb)
        l_max = np.maximum(la, lb)
        dl_gap = np.where(lm < l_min, l_min - lm, np.where(lm > l_max, lm - l_max, 0.0))

        c_max_ab = np.maximum(mean_C[a_ids], mean_C[b_ids])
        cm_c = mean_C[cands]
        bm_c = bnd_mean[cands]
        lc_c = lc_mean[cands]
        rm_c = r_m[cands]
        a_c = areas[cands]

        de_ab = np.array(
            [ciede2000_scalar(*mean_lab[a], *mean_lab[b]) for a, b in zip(a_ids.tolist(), b_ids.tolist())],
            dtype=np.float64,
        )

        # Case 1A: Pure CNN 0-thickness step boundary (bnd >= 0.50, lc < 0.32)
        case_zero_thick = (
            (lc_c < 0.32)
            & (de_ab >= 14.0)
            & (t_s >= 0.00)
            & (t_s <= 1.00)
            & (dl_gap <= 7.0)
            & (p_rgb <= 0.24)
            & (cm_c <= c_max_ab + 6.0)
        )

        # Case 1B: Desaturated warm-vs-cool hue-clash mud beads along strong boundaries
        case_mud_seam = (
            (bm_c >= 0.62)
            & (rm_c <= 1.06)
            & (a_c <= 180)
            & (de_ab >= 18.0)
            & (t_s >= 0.02)
            & (t_s <= 0.98)
            & (dl_gap <= 9.5)
            & (l_min >= 35.0)
            & (lm >= 45.0)
            & (cm_c <= c_max_ab - 3.0)
            & (p_rgb <= 0.34)
        )

        hit_mask = case_zero_thick | case_mud_seam
        cands, a_ids, b_ids, p_rgb_c = cands[hit_mask], a_ids[hit_mask], b_ids[hit_mask], p_rgb[hit_mask]
        if len(cands) == 0:
            break

        cand_lut = np.full(cur_n, -1, dtype=np.int32)
        cand_lut[cands] = np.arange(len(cands), dtype=np.int32)
        pix_c = cand_lut[fl]
        hit_idx = np.nonzero(pix_c >= 0)[0]
        if len(hit_idx) == 0:
            break
        hit_cid = pix_c[hit_idx]
        order = np.argsort(hit_cid, kind="mergesort")
        hit_idx = hit_idx[order]
        hit_cid = hit_cid[order]
        splits = np.searchsorted(hit_cid, np.arange(len(cands) + 1))

        deleted: set[int] = set()
        receivers: set[int] = set()
        fl_out = fl.copy()
        n_split = 0

        is_rim_bead_p = (areas >= 2) & (r_m <= 3.5) & (mean_C >= 16.0) & (mean_L >= 42.0)
        rim_par_p = list(range(cur_n))

        def _rim_find_p(x: int) -> int:
            while rim_par_p[x] != x:
                rim_par_p[x] = rim_par_p[rim_par_p[x]]
                x = rim_par_p[x]
            return x

        adj_sets_p: list[set[int]] = [set() for _ in range(cur_n)]
        for u_e, v_e in zip(ea.tolist(), eb.tolist()):
            adj_sets_p[u_e].add(v_e)
            adj_sets_p[v_e].add(u_e)
        for u_e, v_e in zip(ea.tolist(), eb.tolist()):
            if is_rim_bead_p[u_e] and is_rim_bead_p[v_e]:
                ru_e, rv_e = _rim_find_p(u_e), _rim_find_p(v_e)
                if ru_e != rv_e:
                    rim_par_p[rv_e] = ru_e
        rim_comp_area_p = np.zeros(cur_n, dtype=np.int64)
        for idx_r in np.nonzero(is_rim_bead_p)[0].tolist():
            rim_comp_area_p[_rim_find_p(idx_r)] += areas[idx_r]

        for ci in np.argsort(r_m[cands]).tolist():
            m = int(cands[ci])
            a = int(a_ids[ci])
            b = int(b_ids[ci])
            if m in deleted or m in receivers or a in deleted or b in deleted:
                continue
            min_comp_p = 120 if (float(r_m[m]) < 0.88 and float(p_rgb_c[ci]) < 0.095) else 24
            if is_rim_bead_p[m] and sum(1 for nb_r in adj_sets_p[m] if nb_r != a and nb_r != b and is_rim_bead_p[nb_r]) >= 2:
                continue
            if (
                is_rim_bead_p[m]
                and areas[a] >= 300
                and areas[b] >= 300
                and float(r_m[a]) >= 2.5
                and float(r_m[b]) >= 2.5
                and rim_comp_area_p[_rim_find_p(m)] >= min_comp_p
            ):
                continue
            p_idx = hit_idx[splits[ci] : splits[ci + 1]]
            if len(p_idx) == 0:
                continue

            pix_srgb = sr_srgb_flat[p_idx]
            da2 = np.sum((pix_srgb - mean_srgb[a]) ** 2, axis=1)
            db2 = np.sum((pix_srgb - mean_srgb[b]) ** 2, axis=1)
            go_a = _enforce_connected_split_2x(cur, p_idx, da2 <= db2, a, b, w2, h2)
            fl_out[p_idx[go_a]] = a
            fl_out[p_idx[~go_a]] = b
            deleted.add(m)
            receivers.add(a)
            receivers.add(b)
            n_split += 1

        if n_split == 0:
            break
        cur = (sk_label(fl_out.reshape(cur.shape) + 1, connectivity=1) - 1).astype(np.int32)
        cur_n = int(cur.max()) + 1

    return cur, cur_n


def unify_same_stroke_colors_2x(
    face_id: np.ndarray,
    n_faces: int,
    sr_clean: np.ndarray,
    bnd_2x: np.ndarray,
    skel_2x: np.ndarray | None,
    stroke_body_2x: np.ndarray | None,
    *,
    max_stroke_de: float = 19.5,
    max_hue_deg: float = 30.0,
    min_body_frac: float = 0.60,
    min_shared_flank_cov: float = 0.58,
    max_anchor_r: float = 3.2,
    max_frag_r: float = 2.2,
    max_frag_area: int = 600,
    max_passes: int = 2,
    y_flare: float = 0.025,
    y_mesopic: float = 0.020,
) -> tuple[np.ndarray, int]:
    """Same-Flank CNN Stroke Color Unification.

    Unifies adjacent shade/tint segments belonging to the SAME painted CNN stroke:
      1. Both segments are confirmed high-confidence CNN strokes (`skel_cnt >= 2`, `body_frac >= 0.70`,
         `r_anchor <= 3.2`, `r_frag <= 2.2`, `area_frag <= 600`).
      2. Shared-flank embedding (`cov_v >= 0.58`): the smaller stroke segment sits embedded inside the
         EXACT SAME flanking background region(s) as the anchor stroke — cleanly distinguishing one
         continuous brush stroke (e.g. red->orange heart stroke, green letter/star rim, brown crease)
         from side-by-side parallel color bands or 2D mosaic textures (`cov_v ~ 0.10-0.45`).
      3. End-to-end splice geometry (`w/P <= 0.28`, or tightly same-flank dual-tone `cov_v >= 0.80 & w/P <= 0.48`)
         and bounded-diameter CIEDE2000 + hue-angle consistency (`dH <= 30 deg`, zero chain drift).
    """
    cur = face_id.copy()
    cur_n = int(n_faces)
    if cur_n < 2 or max_stroke_de <= 0.0 or skel_2x is None:
        return cur, cur_n

    rf = sr_clean.reshape(-1, 3).astype(np.float64)
    skel_u8 = skel_2x.astype(np.uint8).ravel()
    body_u8 = (stroke_body_2x.astype(np.uint8) if stroke_body_2x is not None else skel_2x.astype(np.uint8)).ravel()
    thr = float(max_stroke_de)
    h_thr = float(max_hue_deg)
    min_cov = float(min_shared_flank_cov)

    for _ in range(max(1, int(max_passes))):
        if cur_n < 2:
            break
        ea, eb, w_arr, _, perim_arr = _extract_rag_and_perim(cur, bnd_2x, cur_n)
        if len(ea) == 0:
            break

        fl = cur.ravel()
        areas = np.bincount(fl, minlength=cur_n).astype(np.int64)
        skel_cnt = np.bincount(fl, weights=skel_u8, minlength=cur_n).astype(np.int64)
        body_cnt = np.bincount(fl, weights=body_u8, minlength=cur_n).astype(np.int64)

        inv_a = 1.0 / np.maximum(areas, 1)
        bd_frac = body_cnt * inv_a
        perim_f = perim_arr.astype(np.float64)
        r_m = areas / perim_f

        mean_rgb = np.stack(
            [
                np.bincount(fl, weights=rf[:, 0], minlength=cur_n) * inv_a,
                np.bincount(fl, weights=rf[:, 1], minlength=cur_n) * inv_a,
                np.bincount(fl, weights=rf[:, 2], minlength=cur_n) * inv_a,
            ],
            axis=1,
        )
        mean_lab = rgb_to_mesopic_cielab(mean_rgb, y_flare=y_flare, y_mesopic=y_mesopic).astype(np.float64)
        mean_C = np.hypot(mean_lab[:, 1], mean_lab[:, 2])
        mean_H = np.degrees(np.arctan2(mean_lab[:, 2], mean_lab[:, 1])) % 360.0
        mean_ok = srgb_to_oklab(np.clip(np.rint(mean_rgb), 0, 255).astype(np.uint8)[:, None, :]).reshape(cur_n, 3).astype(np.float64)
        mean_okC = np.hypot(mean_ok[:, 1], mean_ok[:, 2])
        mean_okH = np.degrees(np.arctan2(mean_ok[:, 2], mean_ok[:, 1])) % 360.0

        adj: list[dict[int, int]] = [{} for _ in range(cur_n)]
        for u, v, w_uv in zip(ea.tolist(), eb.tolist(), w_arr.tolist()):
            adj[u][v] = w_uv
            adj[v][u] = w_uv

        is_core_stroke = (skel_cnt >= 2) & (bd_frac >= float(min_body_frac)) & (r_m <= float(max_anchor_r))
        cand_mask = is_core_stroke[ea] & is_core_stroke[eb]
        idxs = np.nonzero(cand_mask)[0]
        if len(idxs) == 0:
            break

        def _strokes_color_ok(
            lu_m: np.ndarray, lv_m: np.ndarray,
            cu: float, cv: float, hu: float, hv: float,
            oku: np.ndarray, okv: np.ndarray,
            okcu: float, okcv: float, okhu: float, okhv: float,
            rgbu: np.ndarray, rgbv: np.ndarray,
            w_rat: float, cov_val: float,
        ) -> tuple[bool, float]:
            min_c = min(cu, cv)
            max_c = max(cu, cv)
            dh = abs(hu - hv)
            if dh > 180.0:
                dh = 360.0 - dh
            # Guard 1: Mesopic chroma contrast — vivid crimson rim (C~42..58) must never swallow muted brown/black line (C~9..24)
            if max_c >= 36.0 and (max_c - min_c) > 15.0 and (min_c / max(max_c, 1e-6)) < 0.66:
                return False, 0.0
            # Guard 2: Dark low-chroma ink stroke vs brighter vivid colored rim
            lu_ok, lv_ok = float(oku[0]), float(okv[0])
            min_okl, max_okl = min(lu_ok, lv_ok), max(lu_ok, lv_ok)
            min_okc, max_okc = min(okcu, okcv), max(okcu, okcv)
            if min_okl < 0.42 and (max_okl - min_okl) > 0.085 and max_okc >= 0.125 and min_okc < 0.82 * max_okc:
                return False, 0.0
            # Guard 2b: Warm golden/olive-brown pupil/iris core (OKLab b* >= 0.030, G - B >= 14) must
            # never collapse into a darker cool/neutral black eyelash or hair outline (b* <= 0.012,
            # G - B <= 4, dL_ok >= 0.08), keeping the upper eyelash arch clean and the round pupil distinct.
            if (
                max_okc >= 0.042
                and abs(lu_ok - lv_ok) >= 0.08
                and (
                    (
                        float(oku[2]) >= 0.030
                        and (float(rgbu[1]) - float(rgbu[2])) >= 14.0
                        and float(okv[2]) <= 0.012
                        and (float(rgbv[1]) - float(rgbv[2])) <= 4.0
                    )
                    or (
                        float(okv[2]) >= 0.030
                        and (float(rgbv[1]) - float(rgbv[2])) >= 14.0
                        and float(oku[2]) <= 0.012
                        and (float(rgbu[1]) - float(rgbu[2])) <= 4.0
                    )
                )
            ):
                return False, 0.0
            def _is_vivid_red(ok_v: np.ndarray, rgb_v: np.ndarray) -> bool:
                return (
                    float(ok_v[1]) >= 0.125
                    and float(ok_v[1]) > 1.35 * max(float(ok_v[2]), 0.0)
                    and float(rgb_v[0]) >= 145.0
                    and float(rgb_v[1]) <= max(52.0, 0.32 * float(rgb_v[0]))
                )
            def _is_warm_brown_or_dark(ok_v: np.ndarray, rgb_v: np.ndarray) -> bool:
                return (
                    float(ok_v[0]) < 0.40
                    or (float(ok_v[2]) > 0.035 and float(ok_v[1]) <= 1.22 * float(ok_v[2]))
                    or (float(rgb_v[0]) > 40.0 and float(rgb_v[1]) >= 0.36 * float(rgb_v[0]))
                )
            if (_is_vivid_red(oku, rgbu) and _is_warm_brown_or_dark(okv, rgbv)) or (
                _is_vivid_red(okv, rgbv) and _is_warm_brown_or_dark(oku, rgbu)
            ):
                return False, 0.0
            # Guard 4: Perceptually uniform OKLab hue angle guard (blocks CIELAB red-orange compression)
            if min_okc >= 0.055:
                ok_dh = abs(okhu - okhv)
                if ok_dh > 180.0:
                    ok_dh = 360.0 - ok_dh
                ok_lim = min(14.0, h_thr)
                if max_okc >= 0.125 and (abs(lu_ok - lv_ok) > 0.06 or max_okc > 1.25 * max(min_okc, 1e-6)):
                    ok_lim = min(ok_lim, 10.5)
                if ok_dh > ok_lim:
                    return False, 0.0
            if min_c >= 12.0:
                if dh > h_thr:
                    return False, 0.0
                if w_rat > 0.28 and dh > (22.0 if cov_val >= 0.95 else 16.0):
                    return False, 0.0
                eff_thr = thr
            else:
                eff_thr = thr * 0.82
            return True, eff_thr

        pairs: list[tuple[float, int, int]] = []
        for ei in idxs.tolist():
            u, v = int(ea[ei]), int(eb[ei])
            w_uv = int(w_arr[ei])
            if areas[u] < areas[v]:
                u, v = v, u
            if areas[v] > int(max_frag_area) or r_m[v] > float(max_frag_r):
                continue

            rem_pv = max(int(perim_arr[v]) - w_uv, 1)
            rem_pu = max(int(perim_arr[u]) - w_uv, 1)
            w_ratio = w_uv / max(float(perim_arr[v]), 4.0)
            adj_u = adj[u]
            adj_v = adj[v]
            shared_w = 0
            for nb, w_vn in adj_v.items():
                if nb != u and nb in adj_u:
                    shared_w += w_vn
            cov_v = shared_w / rem_pv
            if cov_v < min_cov:
                continue

            # Symmetric T-junction foreign-flank guard: if anchor `u` predominantly wraps a large foreign fill
            # (e.g. a bright red rim wrapping a cream arch >= 30% of `u`'s perimeter) that `v` barely touches (< 8%),
            # then `u` and `v` meet at a perpendicular T-junction rather than continuing the same stroke!
            shared_u_fill_w = 0
            foreign_u_fill_w = 0
            max_foreign_u = 0
            for nb, w_un in adj_u.items():
                if nb == v or is_core_stroke[nb]:
                    continue
                w_vn = adj_v.get(nb, 0)
                if w_vn >= max(4, int(0.08 * rem_pv)):
                    shared_u_fill_w += w_un
                else:
                    foreign_u_fill_w += w_un
                    if w_un > max_foreign_u:
                        max_foreign_u = w_un
            if max_foreign_u >= int(0.30 * rem_pu) and foreign_u_fill_w > 1.5 * max(shared_u_fill_w, 1):
                continue

            if w_ratio > 0.28 and not (cov_v >= 0.80 and w_ratio <= 0.48):
                continue
            # Never swallow a compact round/oval enclosed dot or eye pupil (`P^2 / (4*pi*A) < 2.05`) into a
            # surrounding stroke arm or large dark eyelash/hair region unless they are nearly identical color.
            circ_inv_v = float(perim_arr[v] * perim_arr[v]) / max(12.56637 * float(areas[v]), 1.0)
            if w_ratio >= 0.24 and circ_inv_v < 1.65:
                continue
            if int(areas[v]) <= 240 and circ_inv_v < 2.05 and int(areas[u]) >= 4 * int(areas[v]):
                if ciede2000_scalar(*mean_lab[u], *mean_lab[v]) > 7.0:
                    continue

            ok_pair, eff_thr = _strokes_color_ok(
                mean_lab[u], mean_lab[v],
                float(mean_C[u]), float(mean_C[v]), float(mean_H[u]), float(mean_H[v]),
                mean_ok[u], mean_ok[v],
                float(mean_okC[u]), float(mean_okC[v]), float(mean_okH[u]), float(mean_okH[v]),
                mean_rgb[u], mean_rgb[v],
                w_ratio, cov_v,
            )
            if not ok_pair:
                continue

            de = ciede2000_scalar(*mean_lab[u], *mean_lab[v])
            if de <= eff_thr:
                pairs.append((de, u, v))

        if not pairs:
            break
        pairs.sort()

        parent = list(range(cur_n))
        comp_a = areas.tolist()
        seed_lab = [mean_lab[i] for i in range(cur_n)]
        seed_C = mean_C.tolist()
        seed_H = mean_H.tolist()
        seed_ok = [mean_ok[i] for i in range(cur_n)]
        seed_okC = mean_okC.tolist()
        seed_okH = mean_okH.tolist()
        seed_rgb = [mean_rgb[i] for i in range(cur_n)]

        def _find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        merged = 0
        for _, u, v in pairs:
            ru, rv = _find(u), _find(v)
            if ru == rv:
                continue
            if comp_a[ru] < comp_a[rv]:
                ru, rv = rv, ru
            ok_root, lim_de = _strokes_color_ok(
                seed_lab[ru], seed_lab[rv],
                seed_C[ru], seed_C[rv], seed_H[ru], seed_H[rv],
                seed_ok[ru], seed_ok[rv],
                seed_okC[ru], seed_okC[rv], seed_okH[ru], seed_okH[rv],
                seed_rgb[ru], seed_rgb[rv],
                0.0, 1.0,
            )
            if not ok_root:
                continue
            if ciede2000_scalar(*seed_lab[ru], *seed_lab[rv]) > lim_de:
                continue
            parent[rv] = ru
            comp_a[ru] += comp_a[rv]
            merged += 1

        if merged == 0:
            break

        roots = np.array([_find(i) for i in range(cur_n)], dtype=np.int32)
        _, compact = np.unique(roots, return_inverse=True)
        cur = compact[cur].astype(np.int32)
        cur_n = int(compact.max()) + 1

    return cur, cur_n


def absorb_dark_glow_clouds_2x(
    face_id: np.ndarray,
    n_faces: int,
    sr_clean: np.ndarray,
    bnd_2x: np.ndarray,
    ic_2x: np.ndarray | None,
    skel_2x: np.ndarray | None,
    stroke_body_2x: np.ndarray | None,
    *,
    max_glow_de: float = 13.5,
    max_cloud_L: float = 31.5,
    max_cloud_rgb: float = 68.0,
    max_bg_L: float = 21.5,
    max_bg_rgb: float = 22.0,
    max_seam_edge: float = 0.40,
    min_w_ratio: float = 0.12,
    max_cloud_area: int = 3000,
    valley_max_L: float = 44.5,
    valley_max_rgb: float = 116.0,
    max_passes: int = 3,
    y_flare: float = 0.025,
    y_mesopic: float = 0.020,
) -> tuple[np.ndarray, int]:
    """Absorb wall-free outer dark glow clouds into dominant pure-black backgrounds.

    Note on mesopic luminance floor: with `y_flare = 0.025`, pure `#000000` black has mesopic
    `L* = 17.9` (not `0.0`), so true near-black backgrounds satisfy `L* <= 21.5` & `maxRGB <= 22`.
    Absorbing only low-CNN-edge (`mean_edge < 0.40`), low-luminance clouds (`L* <= 31.5`,
    `maxRGB <= 68`) into a >=4x larger pure-black background wipes out diffuse dark-green/maroon
    outer glow halos while 100% protecting painted dark rims, dark hair, and dark navy clothing
    (which all carry strong CNN boundary walls `mean_edge >= 0.70`).
    """
    cur = face_id.copy()
    cur_n = int(n_faces)
    if cur_n < 2 or max_glow_de <= 0.0:
        return cur, cur_n

    h2, w2 = cur.shape
    v4_edge = np.maximum(bnd_2x, 0.85 * ic_2x) if ic_2x is not None else bnd_2x
    skel_u8 = skel_2x.astype(np.uint8) if skel_2x is not None else np.zeros((h2, w2), dtype=np.uint8)
    body_u8 = stroke_body_2x.astype(np.uint8) if stroke_body_2x is not None else skel_u8
    rf = sr_clean.reshape(-1, 3).astype(np.float64)
    pix_mrgb_flat = np.max(sr_clean, axis=2).ravel()
    pix_bright92 = (pix_mrgb_flat >= 92).astype(np.int32)
    pix_bright128 = (pix_mrgb_flat >= 128).astype(np.int32)

    for _ in range(max(1, int(max_passes))):
        ea, eb, w_arr, bsum_arr, perim_arr = _extract_rag_and_perim(cur, v4_edge, cur_n)
        if len(ea) == 0:
            break
        _, _, _, bnd_only_sum, _ = _extract_rag_and_perim(cur, bnd_2x, cur_n)

        fl = cur.ravel()
        areas = np.bincount(fl, minlength=cur_n).astype(np.int64)
        skel_cnt = np.bincount(fl, weights=skel_u8.ravel(), minlength=cur_n).astype(np.int64)
        body_cnt = np.bincount(fl, weights=body_u8.ravel(), minlength=cur_n).astype(np.int64)
        b92_cnt = np.bincount(fl, weights=pix_bright92, minlength=cur_n).astype(np.int64)
        b128_cnt = np.bincount(fl, weights=pix_bright128, minlength=cur_n).astype(np.int64)
        has_bright_rim_px = (b92_cnt >= 4) | (b92_cnt >= 0.12 * areas)
        inv_a = 1.0 / np.maximum(areas, 1)

        mean_rgb = np.stack(
            [
                np.bincount(fl, weights=rf[:, 0], minlength=cur_n) * inv_a,
                np.bincount(fl, weights=rf[:, 1], minlength=cur_n) * inv_a,
                np.bincount(fl, weights=rf[:, 2], minlength=cur_n) * inv_a,
            ],
            axis=1,
        )
        max_rgb = np.max(mean_rgb, axis=1)
        mean_lab = rgb_to_mesopic_cielab(mean_rgb, y_flare=y_flare, y_mesopic=y_mesopic).astype(np.float64)
        mean_L = mean_lab[:, 0]

        r_m_bg = areas / np.maximum(perim_arr.astype(np.float64), 1.0)
        is_dark_bg = (mean_L <= float(max_bg_L)) & (max_rgb <= float(max_bg_rgb)) & (areas >= 100)
        # Open dark background canvas (excludes thin black ink outlines like eye/collar strokes `r_m ~ 2.0-3.0`)
        is_open_dark_bg = is_dark_bg & (areas >= 1200) & (r_m_bg >= 4.2) & (body_cnt < 0.25 * areas)
        if not np.any(is_dark_bg):
            break

        # Track whether a face touches any bright glowing source (`L >= L_m + 15` & `maxRGB >= 125`)
        # and record its strongest CNN `bnd_2x` wall against a bright neighbor
        has_bright_src = np.zeros(cur_n, dtype=bool)
        max_bright_bnd = np.zeros(cur_n, dtype=np.float64)
        for u_e, v_e, w_e, bo_e in zip(ea.tolist(), eb.tolist(), w_arr.tolist(), bnd_only_sum.tolist()):
            me_bo = float(bo_e) / max(float(w_e), 1.0)
            if max_rgb[v_e] >= 125.0 and mean_L[v_e] >= mean_L[u_e] + 15.0:
                has_bright_src[u_e] = True
                if me_bo > max_bright_bnd[u_e]:
                    max_bright_bnd[u_e] = me_bo
            if max_rgb[u_e] >= 125.0 and mean_L[u_e] >= mean_L[v_e] + 15.0:
                has_bright_src[v_e] = True
                if me_bo > max_bright_bnd[v_e]:
                    max_bright_bnd[v_e] = me_bo

        # Primary: wall-free non-stroke diffuse glow cloud (must NOT contain bright colored rim pixels!)
        is_diffuse_cloud = (
            (~is_dark_bg)
            & (~has_bright_rim_px)
            & (areas >= 1)
            & (areas <= int(max_cloud_area))
            & (mean_L <= float(max_cloud_L))
            & (max_rgb <= float(max_cloud_rgb))
            & (body_cnt < 0.28 * areas)
            & (skel_cnt < 0.08 * areas)
        )
        # Secondary: compact pinched dark glow bridge between close glowing shapes
        is_dark_bridge = (
            (~is_dark_bg)
            & (~has_bright_rim_px)
            & (areas >= 1)
            & (areas <= 650)
            & (mean_L <= float(max_cloud_L) + 2.0)
            & (max_rgb <= float(max_cloud_rgb) + 6.0)
            & (body_cnt < 0.35 * areas)
            & (skel_cnt < 0.08 * areas)
        )
        # Tertiary: concavity dark-glow pocket / outer 2nd-layer dark fringe (`max_rgb <= 116`, `L <= 44.5`)
        # radiating from an adjacent bright letter/rim into `dark_bg` across a soft `bnd_2x < 0.58` outer edge!
        is_valley_web = (
            (~is_dark_bg)
            & has_bright_src
            & (b128_cnt <= np.maximum(2, (0.05 * areas).astype(np.int64)))
            & (areas >= 1)
            & (areas <= int(max(600, round(0.4 * max_cloud_area))))
            & (mean_L <= float(valley_max_L))
            & (max_rgb <= float(valley_max_rgb))
        )
        is_cloud = is_diffuse_cloud | is_dark_bridge | is_valley_web
        if not np.any(is_cloud):
            break

        edge_mask = (is_cloud[ea] & is_dark_bg[eb]) | (is_cloud[eb] & is_dark_bg[ea])
        idxs = np.nonzero(edge_mask)[0]
        if len(idxs) == 0:
            break

        best_bg = np.full(cur_n, -1, dtype=np.int32)
        best_w = np.zeros(cur_n, dtype=np.int32)
        thr_de = float(max_glow_de)
        thr_edge = float(max_seam_edge)
        w_min_f = float(min_w_ratio)

        for ei in idxs.tolist():
            u, v = int(ea[ei]), int(eb[ei])
            if is_cloud[u]:
                m, bg = u, v
            else:
                m, bg = v, u
            if areas[bg] < 3 * areas[m]:
                continue
            w_uv = int(w_arr[ei])
            me_bnd_bg = float(bnd_only_sum[ei]) / max(float(w_uv), 1.0)
            accept_m = False

            # Standard diffuse / dark-bridge check against any `is_dark_bg`
            if is_diffuse_cloud[m] or is_dark_bridge[m]:
                req_w = w_min_f if is_diffuse_cloud[m] else max(0.24, w_min_f)
                if w_uv >= req_w * float(perim_arr[m]):
                    zero_skel_pocket = (skel_cnt[m] == 0) and (body_cnt[m] < 0.15 * areas[m])
                    req_edge = max(0.60, thr_edge) if zero_skel_pocket else (thr_edge if is_diffuse_cloud[m] else max(0.56, thr_edge))
                    if (float(bsum_arr[ei]) / max(float(w_uv), 1.0)) < req_edge:
                        eff_de_thr = (thr_de + 3.5) if zero_skel_pocket else (thr_de if is_diffuse_cloud[m] else (thr_de + 2.5))
                        if ciede2000_scalar(*mean_lab[m], *mean_lab[bg]) <= eff_de_thr:
                            accept_m = True

            # Concavity dark-glow pocket / outer 2nd-layer dark fringe check against an OPEN dark background canvas
            if (not accept_m) and is_valley_web[m] and is_open_dark_bg[bg]:
                if w_uv >= 0.08 * float(perim_arr[m]) and ciede2000_scalar(*mean_lab[m], *mean_lab[bg]) <= 28.5:
                    if me_bnd_bg < 0.64:
                        accept_m = True
                    elif (
                        areas[m] <= 320
                        and r_m_bg[m] <= 2.05
                        and (skel_cnt[m] < 0.12 * areas[m] or (areas[m] <= 120 and r_m_bg[m] <= 1.05))
                        and w_uv >= 0.28 * float(perim_arr[m])
                        and me_bnd_bg <= min(0.83, float(max_bright_bnd[m]) - 0.05)
                    ):
                        accept_m = True

            if not accept_m:
                continue
            if w_uv > best_w[m]:
                best_w[m] = w_uv
                best_bg[m] = bg

        hit_m = np.nonzero(best_bg >= 0)[0]
        if len(hit_m) == 0:
            break

        remap = np.arange(cur_n, dtype=np.int32)
        remap[hit_m] = best_bg[hit_m]
        _, compact = np.unique(remap, return_inverse=True)
        cur = compact[cur].astype(np.int32)
        cur_n = int(compact.max()) + 1

    return cur, cur_n


def flatten_soft_inner_glow_bands_2x(
    face_id: np.ndarray,
    n_faces: int,
    sr_clean: np.ndarray,
    bnd_2x: np.ndarray,
    ic_2x: np.ndarray | None,
    *,
    skel_2x: np.ndarray | None = None,
    max_inner_de: float = 15.5,
    max_inner_dl: float = 10.0,
    max_inner_dh: float = 28.0,
    max_inner_edge: float = 0.44,
    min_outer_edge: float = 0.72,
    min_outer_de: float = 28.0,
    min_outer_dl: float = 25.0,
    min_rim_edge: float = 0.65,
    min_rim_de: float = 11.0,
    min_chroma: float = 35.0,
    max_band_r: float = 1.80,
    max_band_area: int = 900,
    y_flare: float = 0.025,
    y_mesopic: float = 0.020,
) -> tuple[np.ndarray, int]:
    """Boundary-guided flat-fill unification for wall-free inner glow & rim-bleed skirts.

    Eliminates redundant multi-layer subpixel boundaries where soft optical glow or colored-rim
    bleed creates a thin non-skeleton skirt `M` (`skel_frac < 0.15`, `C_M >= 35`) inside a flat
    bright fill `F` with NO CNN `boundary` wall separating `M` from `F` (`mean_edge(M, F) < 0.44`):
      - Case A (dark drop): `M` is backed by a hard-walled much-darker exterior (`me >= 0.72`,
        `dL >= 22`, `dE >= 28`, covering `>= 32%` of `P_M`).
      - Case B (colored rim bleed): `M` is a thin sub-pixel bleed skirt (`r_m <= 1.15`) inside a
        much larger flat plateau (`area_F >= 3 * area_M`, `r_m(F) >= 2.2 * r_m(M)`) backed by a
        hard-walled painted rim/stroke `W` (`me >= 0.65`, `dE >= 11`) with `M` lying optically
        between `F` and `W` (`t in [0.05, 0.80]`, `perp <= 0.16`).
    Strictly protects smooth multi-band gradients (low chroma or comparable band widths `r_m(F) ~ r_m(M)`),
    CNN-skeleton strokes (`skel_frac >= 0.15`), and hard-walled painted rims (`me >= 0.65`).
    """
    cur = face_id.copy()
    cur_n = int(n_faces)
    if cur_n < 3 or max_inner_de <= 0.0:
        return cur, cur_n

    v4_edge = np.maximum(bnd_2x, 0.85 * ic_2x) if ic_2x is not None else bnd_2x
    ea, eb, w_arr, bsum_arr, perim_arr = _extract_rag_and_perim(cur, v4_edge, cur_n)
    if len(ea) == 0:
        return cur, cur_n

    fl = cur.ravel()
    rf = sr_clean.reshape(-1, 3).astype(np.float64)
    areas = np.bincount(fl, minlength=cur_n).astype(np.int64)
    skel_cnt = (
        np.bincount(fl, weights=skel_2x.astype(np.uint8).ravel(), minlength=cur_n).astype(np.int64)
        if skel_2x is not None
        else np.zeros(cur_n, dtype=np.int64)
    )
    inv_a = 1.0 / np.maximum(areas, 1)
    perim_f = perim_arr.astype(np.float64)
    r_m = areas / perim_f

    mean_rgb = np.stack(
        [
            np.bincount(fl, weights=rf[:, 0], minlength=cur_n) * inv_a,
            np.bincount(fl, weights=rf[:, 1], minlength=cur_n) * inv_a,
            np.bincount(fl, weights=rf[:, 2], minlength=cur_n) * inv_a,
        ],
        axis=1,
    )
    mean_srgb = mean_rgb * (1.0 / 255.0)
    mean_lab = rgb_to_mesopic_cielab(mean_rgb, y_flare=y_flare, y_mesopic=y_mesopic).astype(np.float64)
    mean_L = mean_lab[:, 0]
    mean_C = np.hypot(mean_lab[:, 1], mean_lab[:, 2])
    mean_H = np.degrees(np.arctan2(mean_lab[:, 2], mean_lab[:, 1])) % 360.0

    cand_mask = (
        (areas >= 12)
        & (areas <= int(max_band_area))
        & (r_m <= float(max_band_r))
        & (mean_C >= float(min_chroma))
        & (skel_cnt < 0.15 * areas)
    )
    cands = np.nonzero(cand_mask)[0]
    if len(cands) == 0:
        return cur, cur_n

    adj: list[list[tuple[int, int, float]]] = [[] for _ in range(cur_n)]
    for u, v, w_uv, bs in zip(ea.tolist(), eb.tolist(), w_arr.tolist(), bsum_arr.tolist()):
        me = float(bs) / max(float(w_uv), 1.0)
        adj[u].append((v, w_uv, me))
        adj[v].append((u, w_uv, me))

    remap = np.arange(cur_n, dtype=np.int32)
    merged = 0
    for m in cands.tolist():
        am = int(areas[m])
        pm = float(perim_f[m])
        rm_m = float(r_m[m])
        lm = float(mean_L[m])
        hm = float(mean_H[m])
        cm = mean_srgb[m]
        best_f = -1
        best_wf = 0
        hard_dark_w = 0

        for nb, w_mn, me in adj[m]:
            # Check hard-walled much-darker outer neighbor (black bg or dark outer rim)
            if me >= float(min_outer_edge) and (lm - float(mean_L[nb])) >= float(min_outer_dl):
                if ciede2000_scalar(*mean_lab[m], *mean_lab[nb]) >= float(min_outer_de):
                    hard_dark_w += w_mn
                    continue
            # Check wall-free larger parent bright fill `F`
            if (
                not cand_mask[nb]
                and me < float(max_inner_edge)
                and int(areas[nb]) >= int(1.5 * am)
                and w_mn >= 0.32 * pm
            ):
                if abs(lm - float(mean_L[nb])) <= float(max_inner_dl):
                    dh = abs(hm - float(mean_H[nb]))
                    if dh > 180.0:
                        dh = 360.0 - dh
                    if dh <= float(max_inner_dh):
                        if ciede2000_scalar(*mean_lab[m], *mean_lab[nb]) <= float(max_inner_de):
                            if w_mn > best_wf:
                                best_wf = w_mn
                                best_f = nb

        if best_f < 0:
            continue

        # Case A: dark drop backing — strictly same-hue dimmed edge skirts (`dh <= 11.5 deg`) with no adjacent distinct-hue rim!
        dh_best_f = abs(hm - float(mean_H[best_f]))
        if dh_best_f > 180.0:
            dh_best_f = 360.0 - dh_best_f
        ok = (hard_dark_w >= 0.32 * pm) and ((best_wf + hard_dark_w) >= 0.78 * pm) and (dh_best_f <= 11.5)

        # Case B: hard-walled painted rim/stroke backing on a thin bleed skirt inside a flat plateau
        if (
            not ok
            and rm_m <= 1.15
            and int(areas[best_f]) >= 3 * am
            and float(r_m[best_f]) >= 2.2 * rm_m
        ):
            cf = mean_srgb[best_f]
            hard_rim_w = 0
            for nb, w_mn, me in adj[m]:
                if nb == best_f or me < float(min_rim_edge):
                    continue
                if ciede2000_scalar(*mean_lab[m], *mean_lab[nb]) < float(min_rim_de):
                    continue
                v = mean_srgb[nb] - cf
                v2 = float(np.sum(v * v))
                if v2 < 0.04:
                    continue
                t = float(np.sum((cm - cf) * v) / v2)
                if 0.05 <= t <= 0.80:
                    perp = float(np.sqrt(np.sum((cm - (cf + t * v)) ** 2)))
                    if perp <= 0.16:
                        hard_rim_w += w_mn
            tot_hard = hard_dark_w + hard_rim_w
            if tot_hard >= 0.32 * pm and (best_wf + tot_hard) >= 0.78 * pm:
                ok = True

        if ok:
            remap[m] = best_f
            merged += 1

    if merged == 0:
        return cur, cur_n

    _, compact = np.unique(remap, return_inverse=True)
    cur = compact[cur].astype(np.int32)
    return cur, int(compact.max()) + 1


def _is_pastel_hue_compatible_lab(
    L1: float,
    a1: float,
    b1: float,
    L2: float,
    a2: float,
    b2: float,
    *,
    strict: bool = False,
) -> bool:
    """Opponent-axis, anti-bleach & chroma-tiered hue compatibility in Mesopic CIELAB."""
    if max(L1, L2) <= 26.0:
        return True
    if (a1 * a2 < -9.0) or (b1 * b2 < -9.0):
        return False
    c1 = math.hypot(a1, b1)
    c2 = math.hypot(a2, b2)
    min_c = min(c1, c2)
    max_c = max(c1, c2)
    if min_c >= 5.0 and (a1 * a2 + b1 * b2) < -4.0:
        return False
    if max_c >= 7.5 and min_c < 6.5 and min_c < (0.58 if strict else 0.54) * max_c:
        return False
    if min_c >= 3.2:
        h1 = math.degrees(math.atan2(b1, a1)) % 360.0
        h2 = math.degrees(math.atan2(b2, a2)) % 360.0
        dh = abs(h1 - h2)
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


def absorb_same_hue_shadow_terminator_rims_2x(
    face_id: np.ndarray,
    n_faces: int,
    sr_clean: np.ndarray,
    bnd_2x: np.ndarray,
    *,
    max_rim_area: int = 200,
    max_rim_r: float = 1.00,
    min_rim_L: float = 60.0,
    min_rim_C: float = 7.0,
    max_same_dh: float = 18.5,
    max_same_de: float = 13.0,
    min_opp_de: float = 19.0,
    min_opp_ratio: float = 1.85,
    y_flare: float = 0.025,
    y_mesopic: float = 0.020,
) -> tuple[np.ndarray, int]:
    """Unify sub-pixel non-dark colored shadow-terminator rims into their same-hue shadow fill.

    In cel/watercolor anime shading, a pastel shadow block `F_same` (e.g. pale lavender `#d9d4e7`)
    meeting a contrasting lit block `F_opp` (e.g. warm cream `#ffedd8` or black outline) often has
    a `< 0.5 px @ 1x` (`r_m <= 1.0 @ 2x`) slightly deeper same-hue terminator line `m` (`#b7a8c2`).
    Unifying `m` into `F_same` fills the shadow region + its colored border line with one faithful
    unified hue up to the shared boundary with `F_opp`, without touching dark ink lines (`L < 60`)
    or hairlines separating similar-hue regions (`dH(F_same, F_opp) < 40 deg`).
    """
    cur = face_id.copy()
    cur_n = int(n_faces)
    if cur_n < 3:
        return cur, cur_n

    ea, eb, w_arr, _, perim_arr = _extract_rag_and_perim(cur, bnd_2x, cur_n)
    if len(ea) == 0:
        return cur, cur_n

    fl = cur.ravel()
    rf = sr_clean.reshape(-1, 3).astype(np.float64)
    areas = np.bincount(fl, minlength=cur_n).astype(np.int64)
    inv_a = 1.0 / np.maximum(areas, 1)
    mean_rgb = np.stack(
        [
            np.bincount(fl, weights=rf[:, 0], minlength=cur_n) * inv_a,
            np.bincount(fl, weights=rf[:, 1], minlength=cur_n) * inv_a,
            np.bincount(fl, weights=rf[:, 2], minlength=cur_n) * inv_a,
        ],
        axis=1,
    )
    mean_lab = rgb_to_mesopic_cielab(mean_rgb, y_flare=y_flare, y_mesopic=y_mesopic).astype(np.float64)
    mL = mean_lab[:, 0]
    mC = np.hypot(mean_lab[:, 1], mean_lab[:, 2])
    mH = np.degrees(np.arctan2(mean_lab[:, 2], mean_lab[:, 1])) % 360.0

    adj: list[list[tuple[int, int]]] = [[] for _ in range(cur_n)]
    for u, v, w_uv in zip(ea.tolist(), eb.tolist(), w_arr.tolist()):
        adj[u].append((w_uv, v))
        adj[v].append((w_uv, u))

    remap = np.arange(cur_n, dtype=np.int32)
    merged = 0
    for m in range(cur_n):
        am = int(areas[m])
        pm = float(perim_arr[m])
        if am < 12 or am > int(max_rim_area) or pm <= 0.0:
            continue
        if (am / pm) > float(max_rim_r) or float(mL[m]) < float(min_rim_L) or float(mC[m]) < float(min_rim_C):
            continue

        nbrs = sorted(adj[m], reverse=True)
        target_fs = -1
        for ws, fs in nbrs:
            if ws < 0.34 * pm or int(areas[fs]) < max(280, 5 * am) or float(mC[fs]) < 6.0:
                continue
            if not _is_pastel_hue_compatible_lab(*mean_lab[m], *mean_lab[fs], strict=True):
                continue
            dh_ms = abs(float(mH[m] - mH[fs]))
            if dh_ms > 180.0:
                dh_ms = 360.0 - dh_ms
            if dh_ms > float(max_same_dh):
                continue
            de_ms = ciede2000_scalar(*mean_lab[m], *mean_lab[fs])
            if de_ms > float(max_same_de):
                continue
            for wo, fo in nbrs:
                if fo == fs or wo < 0.30 * pm or int(areas[fo]) < max(280, 5 * am):
                    continue
                if (ws + wo) < 0.78 * pm:
                    continue
                de_mo = ciede2000_scalar(*mean_lab[m], *mean_lab[fo])
                de_so = ciede2000_scalar(*mean_lab[fs], *mean_lab[fo])
                dh_so = abs(float(mH[fs] - mH[fo]))
                if dh_so > 180.0:
                    dh_so = 360.0 - dh_so
                if (
                    de_mo >= max(float(min_opp_de), float(min_opp_ratio) * de_ms)
                    and de_so >= 13.0
                    and (dh_so >= 40.0 or float(mC[fo]) < 4.0)
                ):
                    target_fs = fs
                    break
            if target_fs >= 0:
                break

        if target_fs >= 0:
            remap[m] = target_fs
            merged += 1

    if merged == 0:
        return cur, cur_n

    for i in range(cur_n):
        r = int(remap[i])
        while remap[r] != r:
            r = int(remap[r])
        remap[i] = r
    _, compact = np.unique(remap, return_inverse=True)
    cur = compact[cur].astype(np.int32)
    return cur, int(compact.max()) + 1


def flatten_low_span_soft_compartments_2x(
    face_id: np.ndarray,
    n_faces: int,
    sr_clean: np.ndarray,
    bnd_2x: np.ndarray,
    ic_2x: np.ndarray | None,
    *,
    skel_2x: np.ndarray | None = None,
    jnd_base: float = 3.0,
    max_soft_edge: float = 0.26,
    y_flare: float = 0.025,
    y_mesopic: float = 0.020,
) -> tuple[np.ndarray, int]:
    """Unify wall-free low-span cel-shading wobbles & corner smudges while preserving multi-step gradients.

    1. **Wall-Free Corner Smudge Absorption**: non-skeleton small patches (`area <= 360`) sharing a
       zero-CNN-wall seam (`mean_edge < 0.22`, `w >= 0.28 * perim`) with a `>= 6x` larger non-stroke
       host within `CIEDE2000 <= 3.6 * jnd_base` (and same hue polarity) dissolve cleanly into the host fill.
    2. **Low-Span Soft-Compartment Unification**: connected components of non-stroke faces linked by
       wall-free seams (`mean_edge < 0.26`) that have only `2..4` pieces and a total CIEDE2000 span
       `<= 2.55 * jnd_base` (and pairwise hue compatibility) collapse into a single clean flat color.
    """
    cur = face_id.copy()
    cur_n = int(n_faces)
    if cur_n < 2 or jnd_base <= 0.0:
        return cur, cur_n

    v4_edge = np.maximum(bnd_2x, 0.85 * ic_2x) if ic_2x is not None else bnd_2x
    skel_u8 = skel_2x.astype(np.uint8).ravel() if skel_2x is not None else np.zeros(cur.size, dtype=np.uint8)
    rf = sr_clean.reshape(-1, 3).astype(np.float64)

    # Pass A: Wall-free small corner/fold smudge absorption into >=6x larger flat host
    ea, eb, w_arr, bsum_arr, perim_arr = _extract_rag_and_perim(cur, v4_edge, cur_n)
    if len(ea) == 0:
        return cur, cur_n

    fl = cur.ravel()
    areas = np.bincount(fl, minlength=cur_n).astype(np.int64)
    skel_cnt = np.bincount(fl, weights=skel_u8, minlength=cur_n).astype(np.int64)
    is_skel_stroke = (skel_cnt >= 2) & (skel_cnt >= 0.08 * areas)
    inv_a = 1.0 / np.maximum(areas, 1)
    mean_rgb = np.stack(
        [
            np.bincount(fl, weights=rf[:, 0], minlength=cur_n) * inv_a,
            np.bincount(fl, weights=rf[:, 1], minlength=cur_n) * inv_a,
            np.bincount(fl, weights=rf[:, 2], minlength=cur_n) * inv_a,
        ],
        axis=1,
    )
    mean_lab = rgb_to_mesopic_cielab(mean_rgb, y_flare=y_flare, y_mesopic=y_mesopic).astype(np.float64)

    smudge_lim = 3.6 * float(jnd_base)
    remap = np.arange(cur_n, dtype=np.int32)
    best_host = np.full(cur_n, -1, dtype=np.int32)
    best_w = np.zeros(cur_n, dtype=np.int32)
    for u, v, w_uv, bs in zip(ea.tolist(), eb.tolist(), w_arr.tolist(), bsum_arr.tolist()):
        me = float(bs) / max(float(w_uv), 1.0)
        if me >= 0.22 or is_skel_stroke[u] or is_skel_stroke[v]:
            continue
        if not _is_pastel_hue_compatible_lab(*mean_lab[u], *mean_lab[v], strict=True):
            continue
        if areas[u] <= 360 and areas[v] >= 6 * areas[u] and w_uv >= 0.28 * float(perim_arr[u]):
            if ciede2000_scalar(*mean_lab[u], *mean_lab[v]) <= smudge_lim and w_uv > best_w[u]:
                best_w[u] = w_uv
                best_host[u] = v
        elif areas[v] <= 360 and areas[u] >= 6 * areas[v] and w_uv >= 0.28 * float(perim_arr[v]):
            if ciede2000_scalar(*mean_lab[v], *mean_lab[u]) <= smudge_lim and w_uv > best_w[v]:
                best_w[v] = w_uv
                best_host[v] = u

    hit_s = np.nonzero(best_host >= 0)[0]
    if len(hit_s) > 0:
        remap[hit_s] = best_host[hit_s]
        for i in range(cur_n):
            r = int(remap[i])
            while remap[r] != r:
                r = int(remap[r])
            remap[i] = r
        _, compact = np.unique(remap, return_inverse=True)
        cur = compact[cur].astype(np.int32)
        cur_n = int(compact.max()) + 1
        ea, eb, w_arr, bsum_arr, perim_arr = _extract_rag_and_perim(cur, v4_edge, cur_n)
        if len(ea) == 0:
            return cur, cur_n
        fl = cur.ravel()
        areas = np.bincount(fl, minlength=cur_n).astype(np.int64)
        skel_cnt = np.bincount(fl, weights=skel_u8, minlength=cur_n).astype(np.int64)
        is_skel_stroke = (skel_cnt >= 2) & (skel_cnt >= 0.08 * areas)
        inv_a = 1.0 / np.maximum(areas, 1)
        mean_rgb = np.stack(
            [
                np.bincount(fl, weights=rf[:, 0], minlength=cur_n) * inv_a,
                np.bincount(fl, weights=rf[:, 1], minlength=cur_n) * inv_a,
                np.bincount(fl, weights=rf[:, 2], minlength=cur_n) * inv_a,
            ],
            axis=1,
        )
        mean_lab = rgb_to_mesopic_cielab(mean_rgb, y_flare=y_flare, y_mesopic=y_mesopic).astype(np.float64)

    # Pass B: Low-span wall-free soft compartment unification (2..4 pieces, span <= 2.55 * jnd_base)
    span_lim = 2.55 * float(jnd_base)
    par = list(range(cur_n))

    def _dfind(x: int) -> int:
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    for u, v, w_uv, bs in zip(ea.tolist(), eb.tolist(), w_arr.tolist(), bsum_arr.tolist()):
        if is_skel_stroke[u] or is_skel_stroke[v]:
            continue
        me = float(bs) / max(float(w_uv), 1.0)
        if me < float(max_soft_edge) and w_uv >= 6:
            if not _is_pastel_hue_compatible_lab(*mean_lab[u], *mean_lab[v], strict=True):
                continue
            if ciede2000_scalar(*mean_lab[u], *mean_lab[v]) <= span_lim * 1.15:
                ru, rv = _dfind(u), _dfind(v)
                if ru != rv:
                    par[rv] = ru

    comps: dict[int, list[int]] = {}
    for i in range(cur_n):
        comps.setdefault(_dfind(i), []).append(i)

    remap2 = np.arange(cur_n, dtype=np.int32)
    merged_any = False
    for mems in comps.values():
        if len(mems) < 2 or len(mems) > 4:
            continue
        max_span = 0.0
        hue_ok = True
        for i in range(len(mems)):
            for j in range(i + 1, len(mems)):
                if not _is_pastel_hue_compatible_lab(*mean_lab[mems[i]], *mean_lab[mems[j]], strict=True):
                    hue_ok = False
                    break
                de_ij = ciede2000_scalar(*mean_lab[mems[i]], *mean_lab[mems[j]])
                if de_ij > max_span:
                    max_span = de_ij
            if not hue_ok:
                break
        if hue_ok and max_span <= span_lim:
            anchor = max(mems, key=lambda u: int(areas[u]))
            for u in mems:
                remap2[u] = anchor
            merged_any = True

    if merged_any:
        _, compact2 = np.unique(remap2, return_inverse=True)
        cur = compact2[cur].astype(np.int32)
        cur_n = int(compact2.max()) + 1

    return cur, cur_n


def merge_parallel_optical_split_bands_2x(
    face_id: np.ndarray,
    n_faces: int,
    sr_clean: np.ndarray,
    bnd_2x: np.ndarray,
    stroke_body_2x: np.ndarray | None,
    *,
    max_band_de: float = 14.5,
    max_hue_deg: float = 32.0,
    min_body_frac: float = 0.58,
    max_band_r: float = 2.3,
    max_band_area: int = 2400,
    min_flank_de: float = 20.0,
    max_perp_srgb: float = 0.095,
    max_passes: int = 2,
    y_flare: float = 0.025,
    y_mesopic: float = 0.020,
) -> tuple[np.ndarray, int]:
    """Three-Body Optical Parallel-Split Band Consolidation.

    Eliminates multi-layer stacked color fringes where soft brush anti-aliasing splits ONE thin painted
    colored rim/stroke `S` lengthwise into two or more parallel adjacent ribbons `(S, m)` against a
    contrasting background `B`:
      1. Both `S` and `m` are thin CNN-supported bands (`r_m <= 2.3`, `body_frac >= 0.58`) sharing a
         long parallel seam (`w(S, m) >= 0.20 * min(perim_S, perim_m)`).
      2. `S` and `m` belong to the same close hue family (`dE00 <= 14.5`, `dH <= 32 deg`; or for
         high-contrast dark/bright backgrounds `dE(S, B) >= 50`, a thin outer half-skirt `r_m <= 1.05,
         area <= 240` with tight same hue `dH <= 22 deg`, monotone luminance `L_m` between `S` & `B`,
         and `dE(S, m) <= min(26.5, 0.42 * dE(S, B))`).
      3. `m` sits optically between `S` and a contrasting flanking region `B` (`w(m, B) >= 0.30 * perim_m`,
         `area_B > area_m`, `dE00(S, B) >= 20.0`, `t in [0.08, 0.72]`) — proving `m` is the optical blur
         half-skirt of `S` bleeding into `B` rather than a separate color stripe.
    Merging `(S, m)` collapses multi-layer stacked edges into ONE single pure band while keeping
    continuing thin rims 100% continuous and unbroken.
    """
    cur = face_id.copy()
    cur_n = int(n_faces)
    if cur_n < 3 or max_band_de <= 0.0 or stroke_body_2x is None:
        return cur, cur_n

    rf = sr_clean.reshape(-1, 3).astype(np.float64)
    body_u8 = stroke_body_2x.astype(np.uint8).ravel()
    thr = float(max_band_de)
    h_thr = float(max_hue_deg)
    flank_de_thr = float(min_flank_de)
    perp_thr = float(max_perp_srgb)

    for _ in range(max(1, int(max_passes))):
        if cur_n < 3:
            break
        ea, eb, w_arr, _, perim_arr = _extract_rag_and_perim(cur, bnd_2x, cur_n)
        if len(ea) == 0:
            break

        fl = cur.ravel()
        areas = np.bincount(fl, minlength=cur_n).astype(np.int64)
        body_cnt = np.bincount(fl, weights=body_u8, minlength=cur_n).astype(np.int64)

        inv_a = 1.0 / np.maximum(areas, 1)
        bd_frac = body_cnt * inv_a
        perim_f = perim_arr.astype(np.float64)
        r_m = areas / perim_f

        mean_rgb = np.stack(
            [
                np.bincount(fl, weights=rf[:, 0], minlength=cur_n) * inv_a,
                np.bincount(fl, weights=rf[:, 1], minlength=cur_n) * inv_a,
                np.bincount(fl, weights=rf[:, 2], minlength=cur_n) * inv_a,
            ],
            axis=1,
        )
        mean_srgb = mean_rgb * (1.0 / 255.0)
        mean_lab = rgb_to_mesopic_cielab(mean_rgb, y_flare=y_flare, y_mesopic=y_mesopic).astype(np.float64)
        mean_L = mean_lab[:, 0]
        mean_C = np.hypot(mean_lab[:, 1], mean_lab[:, 2])
        mean_H = np.degrees(np.arctan2(mean_lab[:, 2], mean_lab[:, 1])) % 360.0

        adj: list[list[tuple[int, int]]] = [[] for _ in range(cur_n)]
        for u, v, w_uv in zip(ea.tolist(), eb.tolist(), w_arr.tolist()):
            adj[u].append((w_uv, v))
            adj[v].append((w_uv, u))

        is_anchor = (
            (bd_frac >= float(min_body_frac))
            & (r_m <= float(max_band_r))
            & (areas >= 12)
            & (areas <= int(max_band_area))
        )
        # Optical blur half-skirt bleeding from anchor stroke `S` into fill `B` can have lower body coverage (`>= 0.15`)
        is_skirt_cand = (
            (bd_frac >= 0.15)
            & (r_m <= min(1.65, float(max_band_r)))
            & (areas >= 8)
            & (areas <= min(900, int(max_band_area)))
        )
        cand_mask = (is_anchor[ea] & (is_anchor[eb] | is_skirt_cand[eb])) | (
            is_anchor[eb] & (is_anchor[ea] | is_skirt_cand[ea])
        )
        idxs = np.nonzero(cand_mask)[0]
        if len(idxs) == 0:
            break

        def _is_optical_skirt(m: int, s: int, w_ms: int, perp_lim: float, de_sm: float, dh_sm: float) -> tuple[bool, float]:
            cm = mean_srgb[m]
            cs = mean_srgb[s]
            pm = perim_f[m]
            am = int(areas[m])
            a_s = int(areas[s])
            # Only protect genuine 2D pupil/iris cores where BOTH adjacent bands are thick (`r_m >= 1.55`)
            # and compact (`areas <= 400`), so thin/medium eyelash & outline AA skirts (`r_m < 1.55`) stay
            # 100% as smooth and cleanly unified as v3.3.0!
            if float(r_m[m]) >= 1.55 and float(r_m[s]) >= 1.55 and am <= 400 and a_s <= 400:
                return False, thr
            if am > int(1.35 * a_s):
                return False, thr
            lm = float(mean_L[m])
            ls = float(mean_L[s])
            for w_mb, b in adj[m]:
                if b == s or w_mb < 0.30 * pm or int(areas[b]) <= am:
                    continue
                de_sb = ciede2000_scalar(*mean_lab[s], *mean_lab[b])
                if de_sb < flank_de_thr:
                    continue
                cb = mean_srgb[b]
                v = cb - cs
                v2 = float(np.sum(v * v))
                if v2 < 0.03:
                    continue
                t = float(np.sum((cm - cs) * v) / v2)
                if t < 0.08 or t > 0.72:
                    continue
                proj = cs + t * v
                perp = float(np.sqrt(np.sum((cm - proj) ** 2)))
                if de_sm <= thr and perp <= perp_lim:
                    return True, thr
                # High-contrast dark/bright background half-skirt (e.g. neon rim on pure black, dE(S,B) >= 50):
                # optical 50% mix naturally has dE(S,m) ~ 0.35-0.42 * dE(S,B) (~22-26) with identical hue!
                if (
                    de_sb >= 50.0
                    and float(r_m[m]) <= 1.05
                    and am <= 240
                    and float(bd_frac[m]) >= 0.15
                    and float(min(mean_C[m], mean_C[s])) >= 16.0
                    and dh_sm <= 28.0
                    and (w_ms + w_mb) >= 0.72 * pm
                    and min(ls, float(mean_L[b])) < lm < max(ls, float(mean_L[b]))
                    and 0.12 <= t <= 0.75
                    and perp <= 0.26
                ):
                    hi_thr = min(26.5, 0.42 * de_sb)
                    if de_sm <= hi_thr:
                        return True, hi_thr
            return False, thr

        pairs: list[tuple[float, float, int, int]] = []
        for ei in idxs.tolist():
            u, v = int(ea[ei]), int(eb[ei])
            w_uv = int(w_arr[ei])
            min_p = min(perim_f[u], perim_f[v])
            if w_uv < 0.20 * min_p:
                continue
            min_c = min(float(mean_C[u]), float(mean_C[v]))
            dh = 0.0
            if min_c >= 10.0:
                dh = abs(float(mean_H[u]) - float(mean_H[v]))
                if dh > 180.0:
                    dh = 360.0 - dh
                if dh > h_thr:
                    continue
            de = ciede2000_scalar(*mean_lab[u], *mean_lab[v])
            if de > max(thr, 26.5):
                continue
            p_lim = max(perp_thr, 0.155) if dh <= 15.0 else perp_thr
            ok_u, lim_u = _is_optical_skirt(u, v, w_uv, p_lim, de, dh) if is_anchor[v] else (False, thr)
            ok_v, lim_v = _is_optical_skirt(v, u, w_uv, p_lim, de, dh) if (not ok_u and is_anchor[u]) else (False, thr)
            if ok_u:
                pairs.append((de, lim_u, u, v))
            elif ok_v:
                pairs.append((de, lim_v, u, v))

        if not pairs:
            break
        pairs.sort()

        parent = list(range(cur_n))
        comp_a = areas.tolist()
        seed_lab = [mean_lab[i] for i in range(cur_n)]

        def _find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        merged = 0
        for _, lim_uv, u, v in pairs:
            ru, rv = _find(u), _find(v)
            if ru == rv:
                continue
            if comp_a[ru] < comp_a[rv]:
                ru, rv = rv, ru
            if ciede2000_scalar(*seed_lab[ru], *seed_lab[rv]) > lim_uv:
                continue
            parent[rv] = ru
            comp_a[ru] += comp_a[rv]
            merged += 1

        if merged == 0:
            break

        roots = np.array([_find(i) for i in range(cur_n)], dtype=np.int32)
        _, compact = np.unique(roots, return_inverse=True)
        cur = compact[cur].astype(np.int32)
        cur_n = int(compact.max()) + 1

    return cur, cur_n


def clean_micro_islands_and_specks_2x(
    face_id: np.ndarray,
    n_faces: int,
    sr_clean: np.ndarray,
    bnd_2x: np.ndarray,
    skel_2x: np.ndarray | None = None,
    *,
    jnd_base: float = 3.0,
    max_cluster_area: int = 110,
    max_sub_area: int = 80,
    y_flare: float = 0.025,
    y_mesopic: float = 0.020,
) -> tuple[np.ndarray, int]:
    """Purify enclosed multi-piece dirty dot clusters & eliminate sub-pixel micro-crumbs.

    1. **Enclosed Small Dot / Mark Cluster Purification (`A_cluster <= 110 px @ 2x`, `>= 92%` enclosed by one host `H`)**:
       - Low-contrast JPEG/AA smudge clusters (`max dE(u, H) < max(7.5, 2.5 * jnd_base)` with no skeleton)
         dissolve cleanly into host `H`.
       - Multi-piece small beauty marks / dots (where AA splits a 4-5 px dot into 3-5 dirty concentric/adjacent
         colors + a tiny trapped off-white center speck `<= 36 px @ 2x`) unify cleanly: background-like trapped
         specks & outer AA pixels rejoin host `H`, while all remaining dot fragments unify into the single crisp
         highest-contrast core `u_core`.
    2. **Degenerate Sub-Pixel Crumb Absorption (`area <= 6 px @ 2x`, or non-skeleton `area <= 14 px @ 2x` with `dE <= 24`)**:
       - Eliminates unprintable `< 1.5 px^2` SVG micro-paths (`M x y Q ... Z`) by merging each crumb into its
         closest-color 4-connected neighbor while preserving high-contrast pinpoint catchlights (`area >= 4, dE >= 42`).
    """
    cur = face_id.copy()
    cur_n = int(n_faces)
    if cur_n < 2:
        return cur, cur_n

    h2, w2 = cur.shape
    skel_u8 = skel_2x.astype(np.uint8).ravel() if skel_2x is not None else np.zeros(h2 * w2, dtype=np.uint8)
    sr_srgb_flat = (sr_clean.astype(np.float32) * (1.0 / 255.0)).reshape(-1, 3)

    # --- Phase 1: Enclosed Small Multi-Piece Dot / Mark Cluster Purification ---
    ea, eb, w_arr, _, perim_arr = _extract_rag_and_perim(cur, bnd_2x, cur_n)
    if len(ea) > 0:
        fl = cur.ravel()
        rf = sr_clean.reshape(-1, 3).astype(np.float64)
        areas = np.bincount(fl, minlength=cur_n).astype(np.int64)
        skel_cnt = np.bincount(fl, weights=skel_u8, minlength=cur_n).astype(np.int64)
        inv_a = 1.0 / np.maximum(areas, 1)
        mean_rgb = np.stack(
            [
                np.bincount(fl, weights=rf[:, 0], minlength=cur_n) * inv_a,
                np.bincount(fl, weights=rf[:, 1], minlength=cur_n) * inv_a,
                np.bincount(fl, weights=rf[:, 2], minlength=cur_n) * inv_a,
            ],
            axis=1,
        )
        mean_srgb = mean_rgb * (1.0 / 255.0)
        mean_lab = rgb_to_mesopic_cielab(mean_rgb, y_flare=y_flare, y_mesopic=y_mesopic).astype(np.float64)

        small_mask = (areas >= 1) & (areas <= int(max_sub_area))
        if np.any(small_mask):
            adj_all: list[list[tuple[int, int]]] = [[] for _ in range(cur_n)]
            par = list(range(cur_n))

            def _cfind(x: int) -> int:
                while par[x] != x:
                    par[x] = par[par[x]]
                    x = par[x]
                return x

            for u, v, w_uv in zip(ea.tolist(), eb.tolist(), w_arr.tolist()):
                adj_all[u].append((v, w_uv))
                adj_all[v].append((u, w_uv))
                if small_mask[u] and small_mask[v]:
                    ru, rv = _cfind(u), _cfind(v)
                    if ru != rv:
                        par[rv] = ru

            clusters: dict[int, list[int]] = {}
            for u in np.nonzero(small_mask)[0].tolist():
                clusters.setdefault(_cfind(u), []).append(u)

            fl_out = fl.copy()
            any_cluster_change = False
            smudge_thr = max(7.5, 2.5 * float(jnd_base))

            # Pre-index pixel positions ONLY for faces inside candidate small clusters
            cand_members: list[int] = []
            valid_clusters: list[tuple[list[int], int, int]] = []
            for members in clusters.values():
                tot_a = sum(int(areas[u]) for u in members)
                if tot_a > int(max_cluster_area):
                    continue
                mset = set(members)
                ext_w: dict[int, int] = {}
                tot_internal_w = 0
                for u in members:
                    for nb, w_un in adj_all[u]:
                        if nb in mset:
                            tot_internal_w += w_un
                        else:
                            ext_w[nb] = ext_w.get(nb, 0) + w_un
                # Subtract internal seams from total perimeter (includes frame border contacts automatically!)
                tot_ext_perim = sum(int(perim_arr[u]) for u in members) - tot_internal_w
                if tot_ext_perim <= 0 or not ext_w:
                    continue
                host_id, host_w = max(ext_w.items(), key=lambda kv: kv[1])
                if int(areas[host_id]) < max(320, 6 * tot_a):
                    continue
                if host_w < 0.92 * tot_ext_perim:
                    continue
                valid_clusters.append((members, host_id, tot_a))
                cand_members.extend(members)

            if valid_clusters:
                m_lut = np.full(cur_n, -1, dtype=np.int32)
                uniq_m = np.array(sorted(set(cand_members)), dtype=np.int32)
                m_lut[uniq_m] = np.arange(len(uniq_m), dtype=np.int32)
                pix_m = m_lut[fl]
                hit_p = np.nonzero(pix_m >= 0)[0]
                hit_mc = pix_m[hit_p]
                ord_p = np.argsort(hit_mc, kind="mergesort")
                hit_p = hit_p[ord_p]
                hit_mc = hit_mc[ord_p]
                sp_m = np.searchsorted(hit_mc, np.arange(len(uniq_m) + 1))

                def _face_pixels(fid: int) -> np.ndarray:
                    k = int(m_lut[fid])
                    return hit_p[sp_m[k] : sp_m[k + 1]]

                for members, host_id, tot_a in valid_clusters:
                    de_h = {u: ciede2000_scalar(*mean_lab[u], *mean_lab[host_id]) for u in members}
                    u_core = max(members, key=lambda u: de_h[u] * (1.0 + 0.12 * np.log1p(float(areas[u]))))
                    max_de = de_h[u_core]
                    tot_sk = sum(int(skel_cnt[u]) for u in members)

                    # Subcase 1a: Low-contrast enclosed non-skeleton smudge/JPEG fleck -> dissolve into host
                    if max_de < smudge_thr and tot_sk == 0:
                        for u in members:
                            fl_out[_face_pixels(u)] = host_id
                        any_cluster_change = True
                        continue

                    # Subcase 1b: Multi-piece small dot/mark (`len >= 2`) -> purify trapped AA holes/skirts into 1 crisp dot
                    if len(members) >= 2 and max_de >= smudge_thr:
                        l_host = float(mean_lab[host_id, 0])
                        l_core = float(mean_lab[u_core, 0])
                        c_host = mean_srgb[host_id]
                        c_core = mean_srgb[u_core]
                        v_hc = c_core - c_host
                        v2_hc = float(np.sum(v_hc * v_hc))

                        for u in members:
                            if u == u_core:
                                continue
                            p_u = _face_pixels(u)
                            if len(p_u) == 0:
                                continue
                            au = int(areas[u])
                            de_uh = de_h[u]
                            de_uc = ciede2000_scalar(*mean_lab[u], *mean_lab[u_core])

                            # Tiny trapped background-like center speck (e.g. `#ece2e7` 17px inside 73px dot)
                            if au <= 36 and de_uh <= min(20.0, 0.45 * max_de) and de_uh < de_uc:
                                fl_out[p_u] = host_id
                                any_cluster_change = True
                                continue

                            # Intermediate optical AA halo skirt sitting between host and core (e.g. `#bc98a8`)
                            if v2_hc >= 0.02:
                                cu = mean_srgb[u]
                                t_u = float(np.sum((cu - c_host) * v_hc) / v2_hc)
                                perp_u = float(np.sqrt(np.sum((cu - (c_host + np.clip(t_u, 0.0, 1.0) * v_hc)) ** 2)))
                                if 0.08 < t_u < 0.85 and perp_u <= 0.14 and de_uc > 14.0:
                                    pix_c = sr_srgb_flat[p_u]
                                    dh2 = np.sum((pix_c - c_host) ** 2, axis=1)
                                    dc2 = np.sum((pix_c - c_core) ** 2, axis=1)
                                    go_h = _enforce_connected_split_2x(cur, p_u, dh2 < dc2, host_id, u_core, w2, h2)
                                    fl_out[p_u[go_h]] = host_id
                                    fl_out[p_u[~go_h]] = u_core
                                    any_cluster_change = True
                                    continue

                            # Same-polarity dot fragment -> unify into `u_core`
                            l_u = float(mean_lab[u, 0])
                            if de_uc <= 34.0 or ((l_u - l_host) * (l_core - l_host) > 0.0 and abs(l_core - l_host) >= 12.0):
                                fl_out[p_u] = u_core
                                any_cluster_change = True

            if any_cluster_change:
                cur = (sk_label(fl_out.reshape(h2, w2) + 1, connectivity=1) - 1).astype(np.int32)
                cur_n = int(cur.max()) + 1

    # --- Phase 2: Degenerate Sub-Pixel Crumb Absorption (`<= 6 px @ 2x`, or non-skel `<= 14 px @ 2x`) ---
    for _ in range(2):
        if cur_n < 2:
            break
        ea, eb, w_arr, _, _ = _extract_rag_and_perim(cur, bnd_2x, cur_n)
        if len(ea) == 0:
            break
        fl = cur.ravel()
        rf = sr_clean.reshape(-1, 3).astype(np.float64)
        areas = np.bincount(fl, minlength=cur_n).astype(np.int64)
        skel_cnt = np.bincount(fl, weights=skel_u8, minlength=cur_n).astype(np.int64)
        inv_a = 1.0 / np.maximum(areas, 1)
        mean_rgb = np.stack(
            [
                np.bincount(fl, weights=rf[:, 0], minlength=cur_n) * inv_a,
                np.bincount(fl, weights=rf[:, 1], minlength=cur_n) * inv_a,
                np.bincount(fl, weights=rf[:, 2], minlength=cur_n) * inv_a,
            ],
            axis=1,
        )
        mean_lab = rgb_to_mesopic_cielab(mean_rgb, y_flare=y_flare, y_mesopic=y_mesopic).astype(np.float64)

        is_crumb = (areas <= 6) | ((areas <= 14) & (skel_cnt == 0))
        if not np.any(is_crumb):
            break

        best_nb = np.full(cur_n, -1, dtype=np.int32)
        best_score = np.full(cur_n, 1e18, dtype=np.float64)
        best_de = np.full(cur_n, 1e18, dtype=np.float64)

        for u, v, w_uv in zip(ea.tolist(), eb.tolist(), w_arr.tolist()):
            if is_crumb[u] and (areas[v] > areas[u] or (areas[v] == areas[u] and v < u)):
                de = ciede2000_scalar(*mean_lab[u], *mean_lab[v])
                sc = de - 0.15 * float(w_uv)
                if sc < best_score[u]:
                    best_score[u] = sc
                    best_de[u] = de
                    best_nb[u] = v
            if is_crumb[v] and (areas[u] > areas[v] or (areas[u] == areas[v] and u < v)):
                de = ciede2000_scalar(*mean_lab[v], *mean_lab[u])
                sc = de - 0.15 * float(w_uv)
                if sc < best_score[v]:
                    best_score[v] = sc
                    best_de[v] = de
                    best_nb[v] = u

        remap = np.arange(cur_n, dtype=np.int32)
        n_abs = 0
        for u in np.nonzero(is_crumb)[0].tolist():
            nb = int(best_nb[u])
            if nb < 0:
                continue
            au = int(areas[u])
            de = float(best_de[u])
            # Preserve genuine high-contrast pinpoint catchlights (`area >= 4`, `dE >= 42`); absorb all sub-pixel crumbs
            if au <= 3 or (au <= 6 and de < 42.0) or (au <= 14 and skel_cnt[u] == 0 and de <= 24.0):
                remap[u] = nb
                n_abs += 1

        if n_abs == 0:
            break
        for i in range(cur_n):
            r = int(remap[i])
            while remap[r] != r:
                r = int(remap[r])
            remap[i] = r
        _, compact = np.unique(remap, return_inverse=True)
        cur = compact[cur].astype(np.int32)
        cur_n = int(compact.max()) + 1

    return cur, cur_n


def _debleed_face_oklab(
    oklab_r: np.ndarray,
    flank_oklabs: np.ndarray,
    flank_weights: np.ndarray,
    rm: float,
) -> tuple[float, float, float]:
    """Closed-form 3-body OKLab `4:2:0` flank-chroma de-mixing for a single narrow face."""
    L_o, a_o, b_o = float(oklab_r[0]), float(oklab_r[1]), float(oklab_r[2])
    if len(flank_weights) == 0:
        return L_o, a_o, b_o
    ws = flank_weights.astype(np.float64)
    w_sum = float(ws.sum())
    if w_sum <= 1e-6:
        return L_o, a_o, b_o
    ws = ws / w_sum
    f_C = np.hypot(flank_oklabs[:, 1], flank_oklabs[:, 2])
    viv_gate = float(np.clip((float(np.max(f_C)) - 0.040) / 0.085, 0.0, 1.0))
    if viv_gate <= 1e-4:
        return L_o, a_o, b_o

    C_o = math.hypot(a_o, b_o)
    f_L = float(np.sum(ws * flank_oklabs[:, 0]))
    # Protect genuine dark ink strokes (`L_o < 0.42, C_o < 0.095` flanked by brighter fills) so subtracting
    # orange/yellow flank chroma never hallucinates a fake complementary crimson/magenta rim!
    if L_o < 0.42 and C_o < 0.095 and f_L > L_o + 0.22:
        return L_o, a_o, b_o
    dark_damp = float(np.clip((L_o - 0.36) / 0.12, 0.0, 1.0)) if (C_o < 0.105 and f_L > L_o + 0.18) else 1.0
    if dark_damp <= 1e-4:
        return L_o, a_o, b_o

    beta_ab = viv_gate * dark_damp * min(0.52, 0.64 / (max(rm, 0.35) + 0.58))
    f_a = float(np.sum(ws * flank_oklabs[:, 1]))
    f_b = float(np.sum(ws * flank_oklabs[:, 2]))
    alpha_ab = max(0.40, 1.0 - beta_ab)
    a_u = (a_o - beta_ab * f_a) / alpha_ab
    b_u = (b_o - beta_ab * f_b) / alpha_ab
    # Prevent warm dark-brown/ochre strokes (`b_o > 0.025, a_o <= 1.25 * b_o`) from flipping sign to magenta (`b_u < 0`)
    if b_o > 0.025 and a_o <= 1.25 * b_o and b_u < 0.35 * b_o:
        b_u = 0.35 * b_o

    C_u = math.hypot(a_u, b_u)
    max_C = min(0.27, max(C_o * 2.5, C_o + 0.115))
    if L_o < 0.44:
        max_C = min(max_C, max(C_o * 1.45, C_o + 0.035))
    if C_u > max_C and C_u > 1e-6:
        scale = max_C / C_u
        a_u *= scale
        b_u *= scale

    beta_L = viv_gate * dark_damp * min(0.14, 0.16 / (max(rm, 0.35) + 0.80))
    L_u = float(np.clip((L_o - beta_L * f_L) / (1.0 - beta_L), 0.02, 0.995))
    return L_u, a_u, b_u


def complete_stroke_and_rim_paths_2x(
    face_id: np.ndarray,
    n_faces: int,
    sr_clean: np.ndarray,
    bnd_2x: np.ndarray,
    ic_2x: np.ndarray | None,
    skel_2x: np.ndarray | None = None,
    *,
    max_passes: int = 3,
    max_sandwich_w: float = 6.5,
    dist_dark_rim: float = 3.6,
    interior_max_w: float = 18.0,
    y_flare: float = 0.025,
    y_mesopic: float = 0.020,
) -> tuple[np.ndarray, int]:
    """Topological Stroke & Colored-Rim Path Completion under Compression Crosstalk.

    1. **Dark Ink Outline Bleached-Pinch Closure**:
       Repairs 1-3 px breaks in dark outlines (e.g. lower eye outline under bright iris/catchlight)
       where optical + `4:2:0` bleed from two bright flanking fills (`L >= 66`) lifts a narrow
       CNN-supported bridge `m` (`area <= 140, r_m <= 1.45, max(bnd, ic) >= 0.62`) above black,
       provided `m` still sits strictly in a luminance valley (`L_m <= min(L_bright) - 15`) and
       bridges two dark-ink contacts (`>= 2` dark faces or `>= 2` disconnected boundary arcs with one dark outline).
    2. **Along-Rim `4:2:0` Crosstalk-Cone Healing**:
       Unifies narrow elongated colored-rim pinches `v` (`r_m <= 1.65, area <= 1450, P^2/(4*pi*A) >= 1.60`)
       into their connected same-flank rim anchor `u` (`cov_v >= 0.54`) whenever `v`'s OKLab chroma lies
       inside the convex `4:2:0` bleed cone `[debleeded_ab(u), flank_ab(F_vivid)]` (`t in [0.02, 0.78]`,
       `perp_ab <= 0.046`), healing broken/muddy letter & character rims without merging distinct-hue strokes.
    """
    cur = face_id.copy()
    cur_n = int(n_faces)
    if cur_n < 3:
        return cur, cur_n

    h2, w2 = cur.shape
    v4_edge = np.maximum(bnd_2x, 0.85 * ic_2x) if ic_2x is not None else bnd_2x
    bnd_flat = bnd_2x.ravel().astype(np.float64)
    ic_flat = ic_2x.ravel().astype(np.float64) if ic_2x is not None else np.zeros(h2 * w2, dtype=np.float64)
    rf = sr_clean.reshape(-1, 3).astype(np.float64)

    # --- Phase 1: Dark Ink Outline Bleached-Pinch & Subpixel-Phase Continuation Closure ---
    skel_flat_p1 = skel_2x.astype(np.uint8).ravel() if skel_2x is not None else np.zeros(h2 * w2, dtype=np.uint8)
    dark_core_w: np.ndarray | None = None
    for p1_iter in range(5):
        ea, eb, w_arr, _, perim_arr = _extract_rag_and_perim(cur, v4_edge, cur_n)
        if len(ea) == 0:
            break
        fl = cur.ravel()
        areas = np.bincount(fl, minlength=cur_n).astype(np.int64)
        inv_a = 1.0 / np.maximum(areas, 1)
        bnd_m = np.bincount(fl, weights=bnd_flat, minlength=cur_n) * inv_a
        ic_m = np.bincount(fl, weights=ic_flat, minlength=cur_n) * inv_a
        sk_m = np.bincount(fl, weights=skel_flat_p1, minlength=cur_n) * inv_a
        mean_rgb = np.stack(
            [
                np.bincount(fl, weights=rf[:, 0], minlength=cur_n) * inv_a,
                np.bincount(fl, weights=rf[:, 1], minlength=cur_n) * inv_a,
                np.bincount(fl, weights=rf[:, 2], minlength=cur_n) * inv_a,
            ],
            axis=1,
        )
        max_rgb = np.max(mean_rgb, axis=1)
        mean_lab = rgb_to_mesopic_cielab(mean_rgb, y_flare=y_flare, y_mesopic=y_mesopic).astype(np.float64)
        mean_L = mean_lab[:, 0]
        r_m = areas / perim_arr.astype(np.float64)

        raw_dark_ink = (mean_L <= 28.0) & (max_rgb <= 46.0) & (areas >= 12)
        if p1_iter == 0:
            dark_core_w = raw_dark_ink[fl].astype(np.float64)
            is_dark_ink = raw_dark_ink
            core_rgb = mean_rgb
        else:
            core_cnt = np.bincount(fl, weights=dark_core_w, minlength=cur_n)
            has_core = core_cnt >= 12.0
            is_dark_ink = raw_dark_ink | has_core
            inv_c = 1.0 / np.maximum(core_cnt, 1.0)
            core_rgb = np.where(
                has_core[:, None],
                np.stack(
                    [
                        np.bincount(fl, weights=rf[:, 0] * dark_core_w, minlength=cur_n) * inv_c,
                        np.bincount(fl, weights=rf[:, 1] * dark_core_w, minlength=cur_n) * inv_c,
                        np.bincount(fl, weights=rf[:, 2] * dark_core_w, minlength=cur_n) * inv_c,
                    ],
                    axis=1,
                ),
                mean_rgb,
            )
        if not np.any(is_dark_ink):
            break

        adj: list[list[tuple[int, int]]] = [[] for _ in range(cur_n)]
        for u, v, w_uv in zip(ea.tolist(), eb.tolist(), w_arr.tolist()):
            adj[u].append((v, w_uv))
            adj[v].append((u, w_uv))

        cand_m = np.nonzero(
            (~is_dark_ink)
            & (areas >= 1)
            & (areas <= 360)
            & (r_m <= 1.50)
            & (np.maximum(bnd_m, ic_m) >= 0.56)
            & (mean_L <= 74.0)
        )[0]
        if len(cand_m) == 0:
            break

        remap = np.arange(cur_n, dtype=np.int32)
        n_closed = 0
        boxes_p1 = None
        for m in cand_m.tolist():
            dark_nbs = [(nb, w_mn) for nb, w_mn in adj[m] if is_dark_ink[nb]]
            if not dark_nbs:
                continue
            bright_nbs = [
                (nb, w_mn)
                for nb, w_mn in adj[m]
                if (not is_dark_ink[nb]) and areas[nb] > areas[m] and float(mean_L[nb]) > float(mean_L[m]) + 2.0
            ]
            if not bright_nbs:
                continue
            pm_f = max(float(perim_arr[m]), 1.0)
            bright_w = sum(w_mn for _, w_mn in bright_nbs)
            dark_w = sum(w_mn for _, w_mn in dark_nbs)
            if bright_w < 0.38 * pm_f:
                continue

            # Prefer the dark anchor sharing bright flanks with `m` (same ink stroke network), then area/contact
            bright_set = {nb for nb, _ in bright_nbs}
            best_d = max(
                dark_nbs,
                key=lambda t: (
                    1 if any(dnb in bright_set for dnb, _ in adj[t[0]]) else 0,
                    int(areas[t[0]]),
                    t[1],
                ),
            )[0]
            lm = float(mean_L[m])
            min_bright_L = min(float(mean_L[nb]) for nb, _ in bright_nbs)

            # Linear-RGB convex bleach-cone residual: measures how purely `m` is an optical subpixel-coverage mix
            # `C_m^lin = (1 - sum c_i) C_D^lin + sum c_i C_Fi^lin` of dark ink `D` and its bright flanks!
            d_lin = _srgb_to_lin_vec(core_rgb[[best_d]] / 255.0)[0]
            m_lin = _srgb_to_lin_vec(mean_rgb[[m]] / 255.0)[0] - d_lin
            f_lin = _srgb_to_lin_vec(mean_rgb[[nb for nb, _ in bright_nbs]] / 255.0) - d_lin[None, :]
            m_norm = max(float(np.linalg.norm(m_lin)), 0.02)
            best_res = 1e9
            best_sumc = 0.0
            for i_f in range(len(f_lin)):
                for j_f in range(i_f, len(f_lin)):
                    basis = f_lin[[i_f, j_f]] if j_f != i_f else f_lin[[i_f]]
                    coef, *_ = np.linalg.lstsq(basis.T, m_lin, rcond=None)
                    coef = np.clip(coef, 0.0, None)
                    sc = float(coef.sum())
                    if sc > 0.94:
                        coef = coef * (0.94 / sc)
                        sc = 0.94
                    res_v = float(np.linalg.norm(m_lin - basis.T @ coef)) / m_norm
                    if res_v < best_res:
                        best_res = res_v
                        best_sumc = sc

            # Path A: 2-end dark-ink bridge closure (repairs bleached pinches between two dark-ink contacts)
            is_bridge_cand = (
                int(areas[m]) <= 260
                and np.maximum(bnd_m[m], ic_m[m]) >= 0.60
                and ((min_bright_L >= 65.0 and lm <= min_bright_L - 12.0) or (lm <= 48.0 and float(ic_m[m]) >= 0.30))
                and (lm <= 40.0 or best_res <= 0.16)
            )
            bridges_dark = False
            if is_bridge_cand:
                bridges_dark = len(dark_nbs) >= 2
                if not bridges_dark and areas[best_d] >= 80:
                    if boxes_p1 is None:
                        boxes_p1 = ndi.find_objects(cur + 1)
                    sl_m = boxes_p1[m] if m < len(boxes_p1) else None
                    if sl_m is not None:
                        y0 = max(0, sl_m[0].start - 1)
                        y1 = min(h2, sl_m[0].stop + 1)
                        x0 = max(0, sl_m[1].start - 1)
                        x1 = min(w2, sl_m[1].stop + 1)
                        sub = cur[y0:y1, x0:x1]
                        m_sub = sub == m
                        d_sub = sub == best_d
                        touch_d = d_sub & (
                            np.pad(m_sub[1:, :], ((0, 1), (0, 0)), constant_values=False)
                            | np.pad(m_sub[:-1, :], ((1, 0), (0, 0)), constant_values=False)
                            | np.pad(m_sub[:, 1:], ((0, 0), (0, 1)), constant_values=False)
                            | np.pad(m_sub[:, :-1], ((0, 0), (1, 0)), constant_values=False)
                        )
                        if int(touch_d.sum()) >= 2:
                            n_arc = int(sk_label(touch_d.astype(np.uint8), connectivity=2).max())
                            bridges_dark = n_arc >= 2

            # Path B: Subpixel-phase / tapering bleached-ink continuation (unifies 50%-coverage olive/brown
            # segments of a thin black stroke back into its dark-ink anchor, eliminating dashed multi-color
            # fragmentation while strictly protecting genuine colored lines & outer rims via res <= 0.048!).
            is_bleached_cont = (
                (not bridges_dark)
                and float(r_m[m]) <= 1.12
                and float(sk_m[m]) >= 0.20
                and float(ic_m[m]) >= 0.52
                and lm <= 68.0
                and lm <= min_bright_L - 5.5
                and best_res <= 0.048
                and 0.04 <= best_sumc <= 0.85
                and (
                    (bright_w >= 0.54 * pm_f and dark_w <= 0.38 * pm_f)
                    or (lm <= 46.0 and float(sk_m[m]) >= 0.30 and best_res <= 0.030 and bright_w >= 0.44 * pm_f)
                )
            )

            if bridges_dark or is_bleached_cont:
                remap[m] = best_d
                n_closed += 1

        if n_closed == 0:
            break
        for i in range(cur_n):
            r = int(remap[i])
            while remap[r] != r:
                r = int(remap[r])
            remap[i] = r
        _, compact = np.unique(remap, return_inverse=True)
        cur = compact[cur].astype(np.int32)
        cur_n = int(compact.max()) + 1

    # --- Phase 2: Along-Rim `4:2:0` Crosstalk-Cone Healing ---
    for _ in range(max(1, int(max_passes))):
        ea, eb, w_arr, _, perim_arr = _extract_rag_and_perim(cur, v4_edge, cur_n)
        if len(ea) == 0:
            break
        fl = cur.ravel()
        areas = np.bincount(fl, minlength=cur_n).astype(np.int64)
        inv_a = 1.0 / np.maximum(areas, 1)
        mean_rgb = np.clip(
            np.rint(
                np.stack(
                    [
                        np.bincount(fl, weights=rf[:, 0], minlength=cur_n) * inv_a,
                        np.bincount(fl, weights=rf[:, 1], minlength=cur_n) * inv_a,
                        np.bincount(fl, weights=rf[:, 2], minlength=cur_n) * inv_a,
                    ],
                    axis=1,
                )
            ),
            0,
            255,
        ).astype(np.uint8)
        oklabs = srgb_to_oklab(mean_rgb[:, None, :]).reshape(cur_n, 3).astype(np.float64)
        ok_C = np.hypot(oklabs[:, 1], oklabs[:, 2])
        perim_f = perim_arr.astype(np.float64)
        r_m = areas / perim_f
        circ_inv = (perim_f * perim_f) / np.maximum(12.56637 * areas.astype(np.float64), 1.0)

        adj_map: list[dict[int, int]] = [{} for _ in range(cur_n)]
        for u, v, w_uv in zip(ea.tolist(), eb.tolist(), w_arr.tolist()):
            adj_map[u][v] = w_uv
            adj_map[v][u] = w_uv

        max_rgb_p2 = np.max(mean_rgb, axis=1)
        is_dark_p2 = (oklabs[:, 0] <= 0.25) & (max_rgb_p2 <= 28) & (areas >= 120)
        touches_dark_p2 = np.zeros(cur_n, dtype=bool)
        for u_e, v_e in zip(ea.tolist(), eb.tolist()):
            if is_dark_p2[v_e]:
                touches_dark_p2[u_e] = True
            if is_dark_p2[u_e]:
                touches_dark_p2[v_e] = True

        # Outer rims touching `dark_bg` require bright `L_ok >= 0.44 & maxRGB >= 100` so dark glow halos never heal;
        # interior colored outlines between two bright fills (e.g. dark-maroon mouth outline `L_ok ~ 0.38`) allow `L_ok >= 0.30`!
        is_rim = (areas >= 4) & (r_m <= 3.1) & (
            ((oklabs[:, 0] >= 0.44) & (max_rgb_p2 >= 100))
            | ((~touches_dark_p2) & (oklabs[:, 0] >= 0.30) & (max_rgb_p2 >= 72))
        )
        cand_edges = np.nonzero(is_rim[ea] & is_rim[eb])[0]
        if len(cand_edges) == 0:
            break

        # Precompute de-bleeded OKLab chroma for every rim face against its larger flanking fills
        debleed_ok = oklabs.copy()
        flank_lists: list[list[tuple[int, int]]] = [[] for _ in range(cur_n)]
        for r in np.nonzero(is_rim)[0].tolist():
            flks = [(nb, w_rn) for nb, w_rn in adj_map[r].items() if areas[nb] >= max(200, 2 * int(areas[r]))]
            flank_lists[r] = flks
            if flks:
                f_ids = [nb for nb, _ in flks]
                f_ws = np.array([w_rn for _, w_rn in flks], dtype=np.float64)
                debleed_ok[r] = _debleed_face_oklab(oklabs[r], oklabs[f_ids], f_ws, float(r_m[r]))

        merges: list[tuple[float, int, int]] = []
        for ei in cand_edges.tolist():
            u0, v0 = int(ea[ei]), int(eb[ei])
            w_uv = int(w_arr[ei])
            # Determineshared flanks for this pair first so anchor selection picks the rim FURTHER from flank chroma!
            shared_all = [
                nb for nb in adj_map[u0]
                if nb != v0 and nb in adj_map[v0] and areas[nb] > min(int(areas[u0]), int(areas[v0]))
            ]
            if not shared_all:
                continue
            viv_shared = [f for f in shared_all if float(ok_C[f]) >= 0.080]
            ref_flanks = viv_shared if viv_shared else [f for f in shared_all if float(oklabs[f, 0]) >= 0.65]
            if not ref_flanks:
                continue

            def _flank_dist_score(rid: int) -> float:
                d_min = min(
                    math.hypot(
                        float(debleed_ok[rid, 1]) - float(oklabs[fv, 1]),
                        float(debleed_ok[rid, 2]) - float(oklabs[fv, 2]),
                    )
                    + 0.35 * max(0.0, float(oklabs[fv, 0]) - float(debleed_ok[rid, 0]))
                    for fv in ref_flanks
                )
                return d_min * (1.0 + 0.14 * min(float(r_m[rid]), 2.5) + 0.06 * math.log1p(float(areas[rid])))

            # Try primary anchor (further from flank color/lightness), with reverse fallback if primary is small
            cand_dirs = [(u0, v0), (v0, u0)] if _flank_dist_score(u0) >= _flank_dist_score(v0) else [(v0, u0), (u0, v0)]
            for u, v in cand_dirs:
                if areas[v] > 1450 or float(r_m[v]) > 1.70 or float(circ_inv[v]) < 1.60:
                    continue
                if areas[u] < int(0.45 * areas[v]):
                    continue
                w_ratio = w_uv / max(float(perim_arr[v]), 4.0)
                if w_ratio > 0.34:
                    continue

                rem_pv = max(int(perim_arr[v]) - w_uv, 1)
                rem_pu = max(int(perim_arr[u]) - w_uv, 1)
                shared_flanks: list[int] = []
                shared_w = 0
                for nb, w_vn in adj_map[v].items():
                    if nb != u and nb in adj_map[u] and areas[nb] > areas[v]:
                        shared_w += w_vn
                        shared_flanks.append(nb)
                cov_v = shared_w / float(rem_pv)
                if cov_v < 0.54 or not shared_flanks:
                    continue

                # Symmetric T-junction foreign-flank guard: never swallow a perpendicular structural stroke
                # into a rim `u` that predominantly wraps a different large fill (`>= 30%` of `u`'s perimeter,
                # `< 8%` of `v`'s perimeter)!
                sh_u_fw = 0
                for_u_fw = 0
                max_for_u = 0
                for nb, w_un in adj_map[u].items():
                    if nb == v or is_rim[nb]:
                        continue
                    w_vn = adj_map[v].get(nb, 0)
                    if w_vn >= max(4, int(0.08 * rem_pv)):
                        sh_u_fw += w_un
                    else:
                        for_u_fw += w_un
                        if w_un > max_for_u:
                            max_for_u = w_un
                if max_for_u >= int(0.30 * rem_pu) and for_u_fw > 1.5 * max(sh_u_fw, 1):
                    continue

                au_ok, bu_ok = float(debleed_ok[u, 1]), float(debleed_ok[u, 2])
                lu_ok = float(debleed_ok[u, 0])
                lu_obs = float(oklabs[u, 0])
                cu_obs = float(ok_C[u])
                av_obs, bv_obs = float(oklabs[v, 1]), float(oklabs[v, 2])
                lv_obs = float(oklabs[v, 0])
                cv_obs = float(ok_C[v])
                av_deb, bv_deb = float(debleed_ok[v, 1]), float(debleed_ok[v, 2])

                # Physical optical-bleed monotonicity & dark-ink protection:
                # 1. A dark low-chroma ink stroke (`lv_obs < 0.40, cv_obs < 0.095`) must NEVER be swallowed into a
                #    brighter vivid colored rim (`lu_obs >= 0.43, cu_obs >= 0.125`)!
                if lv_obs < 0.40 and cv_obs < 0.095 and lu_obs >= 0.43 and cu_obs >= 0.125:
                    continue
                # 2. Optical/4:2:0 bleeding from brighter flanking fills (`min(L_F) > lu_obs + 0.04`) can ONLY
                #    lighten `u` (`lv_obs >= lu_obs`), NEVER darken a vivid rim by `> 0.075` while dropping chroma!
                min_sh_L = min(float(oklabs[fv, 0]) for fv in shared_flanks)
                if lv_obs < lu_obs - 0.075 and cv_obs < 0.80 * max(cu_obs, 1e-6) and min_sh_L > lu_obs + 0.04:
                    continue
                # 3. Guard vivid crimson/red rims from swallowing warm dark-brown structural lines
                if (
                    float(oklabs[u, 1]) >= 0.125
                    and float(oklabs[u, 1]) > 1.35 * max(float(oklabs[u, 2]), 0.0)
                    and (lv_obs < 0.41 or (bv_obs > 0.035 and av_obs <= 1.22 * bv_obs))
                ):
                    continue

                # Check 1: Direct de-bleeded chroma proximity (`v` unmixed right onto `u`!)
                d_deb = math.hypot(av_deb - au_ok, bv_deb - bu_ok)
                dL_deb = abs(float(debleed_ok[v, 0]) - lu_ok)
                cone_ok = (d_deb <= 0.052 and dL_deb <= 0.15)
                best_perp = d_deb

                # Check 2: Observed `v` sits inside convex `4:2:0` crosstalk segment `[debleed(u), F_flank]` (including flank mean!)
                if not cone_ok and abs(lv_obs - float(oklabs[u, 0])) <= 0.26:
                    targets_ok = [oklabs[fv] for fv in shared_flanks if float(ok_C[fv]) >= 0.080 or float(oklabs[fv, 0]) >= 0.65]
                    if len(shared_flanks) >= 2:
                        f_ws_s = np.array([adj_map[v][fv] for fv in shared_flanks], dtype=np.float64)
                        f_ws_s /= max(float(f_ws_s.sum()), 1.0)
                        targets_ok.append(np.sum(oklabs[shared_flanks] * f_ws_s[:, None], axis=0))
                    for f_tgt in targets_ok:
                        fl_tgt = float(f_tgt[0])
                        dx = float(f_tgt[1]) - au_ok
                        dy = float(f_tgt[2]) - bu_ok
                        d2 = dx * dx + dy * dy
                        if d2 >= 0.0035:
                            t = ((av_obs - au_ok) * dx + (bv_obs - bu_ok) * dy) / d2
                            if 0.02 <= t <= 0.88:
                                px = au_ok + t * dx
                                py = bu_ok + t * dy
                                perp = math.hypot(av_obs - px, bv_obs - py)
                                l_lo = min(lu_ok, fl_tgt) - 0.10
                                l_hi = max(lu_ok, fl_tgt) + 0.10
                                if (
                                    perp <= 0.052
                                    and (l_lo <= lv_obs <= l_hi)
                                    and abs(lv_obs - (lu_ok + t * (fl_tgt - lu_ok))) <= 0.16
                                ):
                                    cone_ok = True
                                    if perp < best_perp:
                                        best_perp = perp
                                    break
                        # 3D (L, a, b) optical bleach cone for dark colored outlines between two bright fills (e.g. mouth outline!)
                        if (not touches_dark_p2[u]) and (not touches_dark_p2[v]):
                            dL3 = float(f_tgt[0]) - lu_ok
                            d3_sq = dL3 * dL3 + d2
                            if d3_sq >= 0.035:
                                t3 = ((lv_obs - lu_ok) * dL3 + (av_obs - au_ok) * dx + (bv_obs - bu_ok) * dy) / d3_sq
                                if 0.05 <= t3 <= 0.78:
                                    pL = lu_ok + t3 * dL3
                                    pa = au_ok + t3 * dx
                                    pb = bu_ok + t3 * dy
                                    perp3 = math.hypot(av_obs - pa, bv_obs - pb) + 0.35 * abs(lv_obs - pL)
                                    if perp3 <= 0.048:
                                        cone_ok = True
                                        if perp3 < best_perp:
                                            best_perp = perp3
                                        break

                if cone_ok:
                    merges.append((best_perp, u, v))
                    break

        if not merges:
            break
        merges.sort()
        par = list(range(cur_n))
        anchor_ok = debleed_ok.copy()

        def _rfind(x: int) -> int:
            while par[x] != x:
                par[x] = par[par[x]]
                x = par[x]
            return x

        did_merge = 0
        for _, u, v in merges:
            ru, rv = _rfind(u), _rfind(v)
            if ru == rv:
                continue
            # Never allow a non-thin / compact root (e.g. bright pearl `r_m > 1.70`) to be transitively hijacked
            # through a tiny shared AA sliver `v` into an unrelated dark rim!
            if rv != v and (areas[rv] > 1450 or float(r_m[rv]) > 1.70 or float(circ_inv[rv]) < 1.60):
                continue
            # Prevent transitive lightness or chroma drift between distinct-color anchors
            if areas[rv] >= 36 and abs(float(oklabs[ru, 0]) - float(oklabs[rv, 0])) > 0.22:
                continue
            if (
                float(oklabs[rv, 0]) < 0.40
                and float(ok_C[rv]) < 0.095
                and float(oklabs[ru, 0]) >= 0.43
                and float(ok_C[ru]) >= 0.125
            ):
                continue
            if (
                float(oklabs[ru, 1]) >= 0.125
                and float(oklabs[ru, 1]) > 1.35 * max(float(oklabs[ru, 2]), 0.0)
                and (float(oklabs[rv, 0]) < 0.41 or (float(oklabs[rv, 2]) > 0.035 and float(oklabs[rv, 1]) <= 1.22 * float(oklabs[rv, 2])))
            ):
                continue
            if math.hypot(anchor_ok[ru, 1] - anchor_ok[rv, 1], anchor_ok[ru, 2] - anchor_ok[rv, 2]) > 0.095:
                if areas[rv] >= 100 and float(r_m[rv]) >= 1.35:
                    continue
            par[rv] = ru
            did_merge += 1

        if did_merge == 0:
            break
        roots = np.array([_rfind(i) for i in range(cur_n)], dtype=np.int32)
        _, compact = np.unique(roots, return_inverse=True)
        cur = compact[cur].astype(np.int32)
        cur_n = int(compact.max()) + 1

    # --- Phase 3: Per-Fill Dominant Rim Unification & Foreign-Tip / Outer-Band Cleanup ---
    # 1. Around any single bright fill `F` (e.g. letter 'F', 't', 'h', 'k'), if one dominant rim hue covers
    #    >= 62% of `F`'s rim perimeter, minor foreign-hue rim scraps (`<= 24%`, `area <= 260`, such as
    #    neighboring 'S' green glow bleeding onto 'F' bottom tip, or stray blue/teal crumbs on 't'/'k')
    #    unify cleanly into `F`'s dominant rim!
    # 2. On vivid rounded arms (e.g. 'y' cyan arm), thin outer yellow-bleed bands (`r_m <= 1.65, area <= 360`)
    #    sandwiched between the vivid arm and dark background unify into the arm for a single crisp contour.
    ea, eb, w_arr, _, perim_arr = _extract_rag_and_perim(cur, v4_edge, cur_n)
    if len(ea) > 0:
        fl = cur.ravel()
        areas = np.bincount(fl, minlength=cur_n).astype(np.int64)
        inv_a = 1.0 / np.maximum(areas, 1)
        mean_rgb = np.clip(
            np.rint(
                np.stack(
                    [
                        np.bincount(fl, weights=rf[:, 0], minlength=cur_n) * inv_a,
                        np.bincount(fl, weights=rf[:, 1], minlength=cur_n) * inv_a,
                        np.bincount(fl, weights=rf[:, 2], minlength=cur_n) * inv_a,
                    ],
                    axis=1,
                )
            ),
            0,
            255,
        ).astype(np.uint8)
        oklabs = srgb_to_oklab(mean_rgb[:, None, :]).reshape(cur_n, 3).astype(np.float64)
        ok_C = np.hypot(oklabs[:, 1], oklabs[:, 2])
        ok_H = np.degrees(np.arctan2(oklabs[:, 2], oklabs[:, 1])) % 360.0
        perim_f = perim_arr.astype(np.float64)
        r_m = areas / perim_f
        circ_inv3 = (perim_f * perim_f) / np.maximum(12.56637 * areas.astype(np.float64), 1.0)
        # Solid dark background ONLY (`r_m >= 4.2, areas >= 1200`) — never confuse thin black ink lineart
        # networks (`r_m ~ 1.3..3.0`, e.g. cel-shaded illustrations) with solid dark space backgrounds (`STAR`)!
        is_dark = (oklabs[:, 0] <= 0.25) & (np.max(mean_rgb, axis=1) <= 28) & (areas >= 1200) & (r_m >= 4.2)

        adj_map3: list[dict[int, int]] = [{} for _ in range(cur_n)]
        for u, v, w_uv in zip(ea.tolist(), eb.tolist(), w_arr.tolist()):
            adj_map3[u][v] = w_uv
            adj_map3[v][u] = w_uv

        remap3 = np.arange(cur_n, dtype=np.int32)
        changed3 = False

        # 3A: Per-fill dominant rim cleanup — group using DE-BLEEDED OKLab hue (plus spatial sibling anchor cone)
        # so yellow-bled pink rims (e.g. 'F' lower stem) group with 'F''s hot-pink rim rather than 'S''s green glow!
        # Require elongated ribbon geometry (`circ_inv >= 1.45`) so compact circular pearls/studs/highlights are never touched.
        is_cand_rim = (
            (areas >= 6)
            & (areas <= 1600)
            & (r_m <= 2.65)
            & (circ_inv3 >= 1.45)
            & (oklabs[:, 0] >= 0.42)
            & (~is_dark)
        )
        deb_ok3 = oklabs.copy()
        for r3 in np.nonzero(is_cand_rim)[0].tolist():
            flks3 = [(nb, w_rn) for nb, w_rn in adj_map3[r3].items() if areas[nb] >= max(200, 2 * int(areas[r3]))]
            if flks3:
                f_ids3 = [nb for nb, _ in flks3]
                f_ws3 = np.array([w_rn for _, w_rn in flks3], dtype=np.float64)
                deb_ok3[r3] = _debleed_face_oklab(oklabs[r3], oklabs[f_ids3], f_ws3, float(r_m[r3]))
        deb_C3 = np.hypot(deb_ok3[:, 1], deb_ok3[:, 2])

        # Propagate clean anchor rim hue onto heavily yellow-bled rims around the SAME bright fill `f_id` before grouping!
        bright_fills = np.nonzero((areas >= 350) & (oklabs[:, 0] >= 0.74) & (r_m >= 2.3))[0].tolist()
        for f_id in bright_fills:
            cand_nbs = [nb for nb in adj_map3[f_id] if is_cand_rim[nb]]
            if len(cand_nbs) >= 2 and float(ok_C[f_id]) >= 0.095:
                anc_f = max(cand_nbs, key=lambda rid: float(deb_C3[rid]) * (1.0 + 0.15 * min(float(r_m[rid]), 2.2)))
                if float(deb_C3[anc_f]) >= 0.135:
                    au3, bu3 = float(deb_ok3[anc_f, 1]), float(deb_ok3[anc_f, 2])
                    dx3 = float(oklabs[f_id, 1]) - au3
                    dy3 = float(oklabs[f_id, 2]) - bu3
                    d2_3 = dx3 * dx3 + dy3 * dy3
                    if d2_3 >= 0.006:
                        for rv3 in cand_nbs:
                            if rv3 == anc_f:
                                continue
                            t3 = ((float(oklabs[rv3, 1]) - au3) * dx3 + (float(oklabs[rv3, 2]) - bu3) * dy3) / d2_3
                            if 0.05 <= t3 <= 0.85:
                                perp3 = math.hypot(float(oklabs[rv3, 1]) - (au3 + t3 * dx3), float(oklabs[rv3, 2]) - (bu3 + t3 * dy3))
                                if perp3 <= 0.050:
                                    deb_ok3[rv3] = deb_ok3[anc_f]
                                    deb_C3[rv3] = deb_C3[anc_f]

        deb_H3 = np.degrees(np.arctan2(deb_ok3[:, 2], deb_ok3[:, 1])) % 360.0

        for f_id in bright_fills:
            is_compact_glyph = int(areas[f_id]) <= 2600
            hue_grp_thr = 78.0 if is_compact_glyph else 42.0
            rims_f: list[tuple[int, int]] = []
            cand_set_f = {
                nb for nb in adj_map3[f_id]
                if is_cand_rim[nb] and sum(w_nb for nb2, w_nb in adj_map3[nb].items() if is_dark[nb2]) > 0
            }
            # Also include rim fragments that connect directly to an outer dark-touching rim of `f_id` (excludes enclosed ovals!)
            for nb in list(adj_map3[f_id].keys()):
                if is_cand_rim[nb] and nb not in cand_set_f:
                    if any(nb2 in cand_set_f for nb2 in adj_map3[nb]):
                        cand_set_f.add(nb)
            for nb in cand_set_f:
                w_fn = adj_map3[f_id][nb]
                w_dark = sum(w_nb for nb2, w_nb in adj_map3[nb].items() if is_dark[nb2])
                w_sib_rim = sum(w_nb for nb2, w_nb in adj_map3[nb].items() if nb2 in cand_set_f)
                if w_fn >= 0.18 * perim_f[nb] and (
                    (w_fn + w_dark) >= 0.48 * perim_f[nb]
                    or (is_compact_glyph and (w_fn + w_dark + w_sib_rim) >= 0.58 * perim_f[nb])
                ):
                    rims_f.append((nb, w_fn))
            if not rims_f:
                continue
            tot_w_f = float(sum(w_fn for _, w_fn in rims_f))
            if tot_w_f < 42.0:
                continue

            used_g = [False] * len(rims_f)
            groups_f: list[tuple[float, list[tuple[int, int]]]] = []
            for i_r in range(len(rims_f)):
                if used_g[i_r]:
                    continue
                h_seed = float(deb_H3[rims_f[i_r][0]])
                grp = [rims_f[i_r]]
                used_g[i_r] = True
                for j_r in range(i_r + 1, len(rims_f)):
                    if used_g[j_r]:
                        continue
                    dh_r = abs(float(deb_H3[rims_f[j_r][0]]) - h_seed)
                    if dh_r > 180.0:
                        dh_r = 360.0 - dh_r
                    if dh_r <= hue_grp_thr:
                        grp.append(rims_f[j_r])
                        used_g[j_r] = True
                groups_f.append((float(sum(x[1] for x in grp)), grp))
            groups_f.sort(key=lambda t: -t[0])
            dom_w, dom_grp = groups_f[0]
            dom_ids = [x[0] for x in dom_grp]
            dom_main = max(dom_ids, key=lambda rid: (float(deb_C3[rid]) >= 0.12, int(areas[rid])))

            # Unify connected same-dominant-group rim pieces around `f_id` so one letter rim doesn't split into 2 shades
            if len(dom_ids) >= 2 and (is_compact_glyph or dom_w >= 0.72 * tot_w_f):
                dom_set = set(dom_ids)
                for d_id in dom_ids:
                    if d_id == dom_main:
                        continue
                    if abs(float(oklabs[d_id, 0]) - float(oklabs[dom_main, 0])) > 0.24:
                        continue
                    adj_dom_d = [nb_d for nb_d in dom_set if nb_d != d_id and nb_d in adj_map3[d_id]]
                    if adj_dom_d:
                        remap3[d_id] = dom_main
                        changed3 = True

            req_dom = 0.48 if is_compact_glyph else 0.60
            if dom_w < req_dom * tot_w_f:
                continue

            for _, min_grp in groups_f[1:]:
                for r_min, w_min in min_grp:
                    max_min_a = 360 if is_compact_glyph else 260
                    max_min_w = 0.45 if is_compact_glyph else 0.25
                    # Never swallow bright specular highlights/pearls brighter than the fill or wildly different in L
                    if float(oklabs[r_min, 0]) > float(oklabs[f_id, 0]) + 0.05:
                        continue
                    if w_min <= max_min_w * tot_w_f and areas[r_min] <= max_min_a:
                        adj_dom = [
                            d_id for d_id in dom_ids
                            if d_id in adj_map3[r_min]
                            and abs(float(oklabs[r_min, 0]) - float(oklabs[d_id, 0])) <= 0.24
                        ]
                        if adj_dom:
                            target_d = max(adj_dom, key=lambda rid: adj_map3[r_min][rid])
                            remap3[r_min] = target_d
                            changed3 = True

        # 3B: Thin outer bleed band on UN-RIMMED vivid shapes directly bordering dark_bg (e.g. cyan 'y' arm, NEVER rimmed yellow letters!)
        for r_min in np.nonzero((areas >= 12) & (areas <= 360) & (r_m <= 1.68) & (oklabs[:, 0] >= 0.50) & (~is_dark))[0].tolist():
            if remap3[r_min] != r_min:
                continue
            w_dark = sum(w_nb for nb2, w_nb in adj_map3[r_min].items() if is_dark[nb2])
            if w_dark < 0.32 * perim_f[r_min]:
                continue
            for nb, w_rn in adj_map3[r_min].items():
                if is_dark[nb] or areas[nb] < max(450, 3 * int(areas[r_min])) or float(ok_C[nb]) < 0.085:
                    continue
                # `nb` MUST be an un-rimmed shape that already touches `dark_bg` directly along >= 34% of `nb`'s perimeter!
                w_nb_dark = sum(w_nb for nb2, w_nb in adj_map3[nb].items() if is_dark[nb2])
                if w_nb_dark < 0.34 * perim_f[nb]:
                    continue
                if (w_rn + w_dark) < 0.78 * perim_f[r_min]:
                    continue
                dh_nb = abs(float(ok_H[r_min]) - float(ok_H[nb]))
                if dh_nb > 180.0:
                    dh_nb = 360.0 - dh_nb
                if dh_nb <= 46.0 and abs(float(oklabs[r_min, 0]) - float(oklabs[nb, 0])) <= 0.095:
                    remap3[r_min] = nb
                    changed3 = True
                    break

        if changed3:
            for i in range(cur_n):
                r = int(remap3[i])
                while remap3[r] != r:
                    r = int(remap3[r])
                remap3[i] = r
            _, compact3 = np.unique(remap3, return_inverse=True)
            cur = compact3[cur].astype(np.int32)
            cur_n = int(compact3.max()) + 1

    # --- Phase 4: Distance-Capped Rim Thickness Regularization (Trims Fat Inner-Corner / Armpit Glow Fillets) ---
    ea4, eb4, w_arr4, _, perim_arr4 = _extract_rag_and_perim(cur, v4_edge, cur_n)
    if len(ea4) > 0:
        fl4 = cur.ravel()
        areas4 = np.bincount(fl4, minlength=cur_n).astype(np.int64)
        inv_a4 = 1.0 / np.maximum(areas4, 1)
        mrgb4 = np.clip(
            np.rint(
                np.stack(
                    [
                        np.bincount(fl4, weights=rf[:, 0], minlength=cur_n) * inv_a4,
                        np.bincount(fl4, weights=rf[:, 1], minlength=cur_n) * inv_a4,
                        np.bincount(fl4, weights=rf[:, 2], minlength=cur_n) * inv_a4,
                    ],
                    axis=1,
                )
            ),
            0,
            255,
        ).astype(np.uint8)
        ok4 = srgb_to_oklab(mrgb4[:, None, :]).reshape(cur_n, 3).astype(np.float64)
        rm4 = areas4 / perim_arr4.astype(np.float64)
        is_dark4 = (ok4[:, 0] <= 0.25) & (np.max(mrgb4, axis=1) <= 28) & (areas4 >= 1200) & (rm4 >= 4.2)
        is_bright_fill4 = (ok4[:, 0] >= 0.74) & (areas4 >= 250) & (rm4 >= 2.2)

        if bool(np.any(is_dark4)) and bool(np.any(is_bright_fill4)):
            adj4: list[dict[int, int]] = [{} for _ in range(cur_n)]
            for u, v, w_uv in zip(ea4.tolist(), eb4.tolist(), w_arr4.tolist()):
                adj4[u][v] = w_uv
                adj4[v][u] = w_uv

            bright_pix = is_bright_fill4[cur]
            dist_fill = cv2.distanceTransform((~bright_pix).astype(np.uint8), cv2.DIST_L2, 5)
            skel_mask = skel_2x if skel_2x is not None else np.zeros((h2, w2), dtype=bool)
            pix_mrgb4 = np.max(sr_clean, axis=2).astype(np.float32)
            trimmed_any = False
            boxes4 = None

            for r in range(cur_n):
                if is_dark4[r] or is_bright_fill4[r] or areas4[r] < 60 or float(rm4[r]) > 3.1 or float(ok4[r, 0]) < 0.40:
                    continue
                dark_nbs = [nb for nb in adj4[r] if is_dark4[nb]]
                fill_nbs = [nb for nb in adj4[r] if is_bright_fill4[nb]]
                if not dark_nbs or not fill_nbs:
                    continue
                best_bg4 = max(dark_nbs, key=lambda nb: adj4[r][nb])
                if boxes4 is None:
                    boxes4 = ndi.find_objects(cur + 1)
                sl4 = boxes4[r] if r < len(boxes4) else None
                if sl4 is None:
                    continue
                y0 = max(0, sl4[0].start - 2)
                y1 = min(h2, sl4[0].stop + 2)
                x0 = max(0, sl4[1].start - 2)
                x1 = min(w2, sl4[1].stop + 2)
                sub4 = cur[y0:y1, x0:x1]
                mask_r = sub4 == r
                d_sub = dist_fill[y0:y1, x0:x1]
                d_vals = d_sub[mask_r]
                if len(d_vals) == 0 or float(d_vals.max()) <= 3.7:
                    continue
                d_cap = max(3.5, min(4.4, float(np.percentile(d_vals, 62.0)) + 1.25))
                # Only trim DIM outer glow pixels (`maxRGB <= 0.62 x rim core`); bright rim/fill pixels are never cut to black
                mrgb_sub = pix_mrgb4[y0:y1, x0:x1]
                core_mrgb = float(np.percentile(mrgb_sub[mask_r], 75.0))
                bulge = mask_r & (d_sub > d_cap) & (~skel_mask[y0:y1, x0:x1]) & (mrgb_sub <= 0.62 * core_mrgb)
                if not bool(np.any(bulge)):
                    continue
                # Trim only outer bulge components directly adjacent to `best_bg4` so `best_bg4` stays connected
                bg_dil = cv2.dilate((sub4 == best_bg4).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                cc_b = sk_label(bulge.astype(np.uint8), connectivity=1)
                n_cb = int(cc_b.max())
                if n_cb > 0:
                    touch_ids = np.unique(cc_b[bulge & bg_dil])
                    touch_ids = touch_ids[touch_ids > 0]
                    if len(touch_ids) > 0:
                        trim_m = np.isin(cc_b, touch_ids)
                        if int(trim_m.sum()) < int(areas4[r]) - 12:
                            sub4[trim_m] = best_bg4
                            trimmed_any = True

            if trimmed_any:
                cur = (sk_label(cur + 1, connectivity=1) - 1).astype(np.int32)
                cur_n = int(cur.max()) + 1

    # --- Phase 5: Sandwiched Mixture-Band Split (pixel level, physics-exact & V5-line protected) ---
    cur, cur_n = _split_sandwiched_mixture_bands_2x(
        cur,
        cur_n,
        sr_clean,
        ic_2x=ic_2x,
        skel_2x=skel_2x,
        max_sandwich_w=float(max_sandwich_w),
        dist_dark_rim=float(dist_dark_rim),
        interior_max_w=float(interior_max_w),
        y_flare=y_flare,
        y_mesopic=y_mesopic,
    )
    return cur, cur_n


def _split_sandwiched_mixture_bands_2x(
    face_id: np.ndarray,
    n_faces: int,
    sr_clean: np.ndarray,
    *,
    ic_2x: np.ndarray | None = None,
    skel_2x: np.ndarray | None = None,
    max_sandwich_w: float = 6.5,
    dist_dark_rim: float = 3.6,
    interior_max_w: float = 18.0,
    max_perp_frac: float = 0.24,
    y_flare: float = 0.025,
    y_mesopic: float = 0.020,
) -> tuple[np.ndarray, int]:
    """Pixel-level split of thin colored-band portions sandwiched between two DIFFERENT bright neighbours.

    A rim face `R` (e.g. the green outline of 'S') may continue into the interior seam where two bright
    paints meet (yellow over cyan). There `R`'s pixels are just the optical/`4:2:0` mixture of the two
    paints (yellow + cyan = green) and form a spurious 3rd colour band. Only pixels that are (1) within
    `max_sandwich_w` px of BOTH bright neighbours `F1`, `F2` (both non-dark), (2) strictly inside the
    convex `F1`-`F2` colour chord (`t in [-0.05, 1.05]`, NEVER a dark luminance valley below both flanks),
    and (3) not a V5 CNN-verified interior painted line (`skel_2x` / `ic_2x`) are handed to the nearer paint;
    genuine thin dark/colored lineart and outer rims against dark backgrounds are untouched.
    """
    cur = face_id
    cur_n = int(n_faces)
    if cur_n < 3:
        return cur, cur_n
    h2, w2 = cur.shape
    ea, eb, w_arr, _, perim_arr = _extract_rag_and_perim(cur, np.zeros((h2, w2), dtype=np.float32), cur_n)
    if len(ea) == 0:
        return cur, cur_n
    fl = cur.ravel()
    rf = sr_clean.reshape(-1, 3).astype(np.float64)
    areas = np.bincount(fl, minlength=cur_n).astype(np.int64)
    inv_a = 1.0 / np.maximum(areas, 1)
    mean_rgb = np.stack([np.bincount(fl, weights=rf[:, c], minlength=cur_n) * inv_a for c in range(3)], axis=1)
    max_rgb = np.max(mean_rgb, axis=1)
    mean_luma = 0.299 * mean_rgb[:, 0] + 0.587 * mean_rgb[:, 1] + 0.114 * mean_rgb[:, 2]
    r_m = areas / np.maximum(perim_arr.astype(np.float64), 1.0)
    is_dark = max_rgb <= 60.0

    skel_mask_full = skel_2x if skel_2x is not None else np.zeros((h2, w2), dtype=bool)
    ic_full = ic_2x.astype(np.float32, copy=False) if ic_2x is not None else np.zeros((h2, w2), dtype=np.float32)
    skel_frac = (
        np.bincount(fl, weights=skel_mask_full.astype(np.uint8).ravel(), minlength=cur_n) * inv_a
        if skel_2x is not None
        else np.zeros(cur_n, dtype=np.float64)
    )
    ic_mean = (
        np.bincount(fl, weights=ic_full.ravel().astype(np.float64), minlength=cur_n) * inv_a
        if ic_2x is not None
        else np.zeros(cur_n, dtype=np.float64)
    )

    adj: list[dict[int, int]] = [{} for _ in range(cur_n)]
    for u, v, w_uv in zip(ea.tolist(), eb.tolist(), w_arr.tolist()):
        adj[u][v] = w_uv
        adj[v][u] = w_uv

    touches_dark = np.array([any(is_dark[nb] for nb in adj[i]) for i in range(cur_n)], dtype=bool)

    sr_f = sr_clean.astype(np.float32)
    out = cur.copy()
    changed = False
    cands = np.nonzero((areas >= 12) & (r_m <= 2.2) & (~is_dark) & (max_rgb >= 90.0))[0].tolist()
    boxes = ndi.find_objects(cur + 1) if cands else []
    for r in cands:
        # Interior CNN-verified painted strokes (not an outer dark-background glow rim) must never be chopped into beads
        is_interior_line = (not touches_dark[r]) and (
            (skel_frac[r] >= 0.25) or (ic_mean[r] >= 0.48 and skel_frac[r] >= 0.12)
        )
        if is_interior_line:
            continue
        nbs = [nb for nb, w_rn in adj[r].items() if (not is_dark[nb]) and max_rgb[nb] >= 110.0 and areas[nb] >= 80 and w_rn >= 6]
        if len(nbs) < 2:
            continue
        sl = boxes[r] if r < len(boxes) else None
        if sl is None:
            continue
        pad = 8
        y0, y1 = max(0, sl[0].start - pad), min(h2, sl[0].stop + pad)
        x0, x1 = max(0, sl[1].start - pad), min(w2, sl[1].stop + pad)
        sub = cur[y0:y1, x0:x1]
        m_r = sub == r
        pix = sr_f[y0:y1, x0:x1]
        l_pix = 0.299 * pix[..., 0] + 0.587 * pix[..., 1] + 0.114 * pix[..., 2]
        sk_sub = skel_mask_full[y0:y1, x0:x1]
        ic_sub = ic_full[y0:y1, x0:x1]
        dts = {nb: cv2.distanceTransform((sub != nb).astype(np.uint8), cv2.DIST_L2, 5) for nb in nbs}
        dark_sub = is_dark[sub]
        dist_dark = (
            cv2.distanceTransform((~dark_sub).astype(np.uint8), cv2.DIST_L2, 5)
            if np.any(dark_sub)
            else np.full(sub.shape, 1e6, dtype=np.float32)
        )
        assign = np.full(sub.shape, -1, dtype=np.int64)
        best_d = np.full(sub.shape, np.inf, dtype=np.float32)
        for i in range(len(nbs)):
            for j in range(i + 1, len(nbs)):
                f1, f2 = nbs[i], nbs[j]
                c1, c2 = mean_rgb[f1].astype(np.float32), mean_rgb[f2].astype(np.float32)
                v = c2 - c1
                v2 = float(np.dot(v, v))
                if v2 < 40.0 * 40.0:
                    continue
                l_min = float(min(mean_luma[f1], mean_luma[f2]))
                # Non-rim dark valley faces (strictly darker than both bright flanks) are painted lines, not mixtures
                if (not touches_dark[r]) and float(mean_luma[r]) < l_min - 8.0:
                    continue
                # Per-pixel colour-colinearity is tested below; a rim face may be darker along its outer dark-bg edge
                t_r = float(np.dot(mean_rgb[r] - c1, v) / v2)
                if (not touches_dark[r]) and not (-0.15 <= t_r <= 1.15):
                    continue
                if touches_dark[r] and not (-0.6 <= t_r <= 1.6):
                    continue
                sum_d = dts[f1] + dts[f2]
                # Split BOTH thin seams anywhere (<= max_sandwich_w) AND deeper interior transition blobs
                # (dist_dark > dist_dark_rim, not hugging the dark outer edge) between two different bright fills!
                sand = m_r & ((sum_d <= max_sandwich_w) | ((dist_dark > float(dist_dark_rim)) & (sum_d <= float(interior_max_w))))
                if not np.any(sand):
                    continue
                d = pix - c1
                t_raw = (d @ v) / v2
                # Strict convex combination: an optical mixture lies BETWEEN c1 and c2 (never extrapolated past a dark edge)
                t_p = np.clip(t_raw, 0.0, 1.0)
                perp_p = np.linalg.norm(d - t_p[..., None] * v, axis=2)
                v_len = math.sqrt(v2)
                # Physical optical mixture: inside convex chord AND NOT a dark painted valley below both bright flanks
                ok = (
                    sand
                    & (t_raw >= -0.05)
                    & (t_raw <= 1.05)
                    & (l_pix >= l_min - 10.0)
                    & (perp_p <= (max_perp_frac + 0.08) * v_len)
                )
                # Protect CNN-verified stroke spine pixels unless they are a bright, strictly interior optical mix on a dark-bg rim
                on_cnn_line = sk_sub | (ic_sub >= 0.50)
                if np.any(ok & on_cnn_line):
                    if not touches_dark[r]:
                        ok &= ~on_cnn_line
                    else:
                        bright_mix_ok = (
                            (l_pix >= l_min - 5.0)
                            & (t_raw >= 0.08)
                            & (t_raw <= 0.92)
                            & (perp_p <= max_perp_frac * v_len)
                        )
                        ok &= (~on_cnn_line) | bright_mix_ok
                score = sum_d
                upd = ok & (score < best_d)
                if np.any(upd):
                    assign[upd] = np.where(t_p[upd] < 0.5, f1, f2)
                    best_d[upd] = score[upd]
        hit = assign >= 0
        n_hit = int(hit.sum())
        if n_hit == 0:
            continue
        # Anti-beading guard: never partially nibble an interior thin line into disconnected remnant beads
        tot_r = int(m_r.sum())
        if (not touches_dark[r]) and (skel_frac[r] >= 0.15 or ic_mean[r] >= 0.38) and n_hit < int(0.85 * tot_r):
            continue
        sub_out = out[y0:y1, x0:x1]
        sub_out[hit] = assign[hit]
        changed = True

    if not changed:
        return cur, cur_n
    out = (sk_label(out + 1, connectivity=1) - 1).astype(np.int32)
    return out, int(out.max()) + 1


def refine_rim_contacts_2x(
    labels: np.ndarray,
    clean: np.ndarray,
    colors: np.ndarray,
    boundary: np.ndarray,
    reach: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve narrow shared rims using the original colour evidence, not the deconvolved rim palette."""
    from scipy import ndimage as ndi
    from itertools import combinations

    areas = np.bincount(labels.ravel(), minlength=len(colors))
    first_ids, second_ids, contacts, _, perimeter = _extract_rag_and_perim(labels, boundary, len(colors))
    radius = areas / perimeter
    mean_rgb = colors.astype(np.float32)
    peak_rgb = mean_rgb.max(axis=1)
    is_fill = (areas >= 300) & (radius >= 2.0) & (peak_rgb >= 175)
    is_dark = (areas >= 200) & (peak_rgb <= 42)
    is_rim = (radius <= 1.9) & (peak_rgb >= 65) & (areas >= 6)
    adj = [{} for _ in colors]
    for first, second, length in zip(first_ids.tolist(), second_ids.tolist(), contacts.tolist()):
        adj[first][second] = adj[second][first] = length
    pairs = set()
    for band in np.flatnonzero(is_rim):
        hosts = [index for index, contact in adj[band].items() if is_fill[index] and contact >= 8]
        pairs.update(combinations(sorted(hosts), 2))

    if not pairs:
        return labels, colors
    slices = ndi.find_objects(labels + 1)
    pad = int(math.ceil(8 * reach))
    updated = labels.copy()
    inks = []
    for left, right in sorted(pairs):
        if np.linalg.norm(mean_rgb[left] - mean_rgb[right]) > 45 or right in adj[left]:
            continue
        bounds = tuple(
            slice(max(0, max(first.start, second.start) - pad), min(first.stop, second.stop) + pad)
            for first, second in zip(slices[left], slices[right])
        )
        local = labels[bounds]
        result = updated[bounds]
        if not np.any(local == left) or not np.any(local == right):
            continue
        dark = is_dark[local]
        if not dark.any():
            continue
        pixels = clean[bounds].astype(np.float32)
        dist_left = cv2.distanceTransform((local != left).astype(np.uint8), cv2.DIST_L2, 5)
        dist_right = cv2.distanceTransform((local != right).astype(np.uint8), cv2.DIST_L2, 5)
        dist_bg, nearest = ndi.distance_transform_edt(~dark, return_indices=True)
        near_both = np.maximum(dist_left, dist_right) <= 2 * reach
        band_pixels = is_rim[local] & near_both
        if not band_pixels.any():
            continue
        peak = pixels.max(axis=2)
        limit = min(mean_rgb[left].max(), mean_rgb[right].max())
        valley = band_pixels & (np.minimum(dist_left, dist_right) > 0.45 * reach)
        valley &= (dist_bg <= 1.6 * reach) & (peak < 0.50 * limit) & (peak < 0.90 * peak_rgb[local])
        if valley.any():
            components, count = ndi.label(valley)
            exposed = np.zeros(count + 1, dtype=bool)
            exposed[components[dist_bg == 1]] = True
            exposed[0] = False
            exposed &= np.bincount(components.ravel()) >= 2 * reach
            cut = exposed[components]
            result[cut] = local[tuple(nearest[:, cut])]

        interior = band_pixels & (dist_bg > 0.45 * reach)
        if not interior.any():
            continue
        for base in np.unique(local[is_fill[local]]):
            if base in (left, right) or np.linalg.norm(mean_rgb[left] - mean_rgb[base]) < 85:
                continue
            base_mask = local == base
            distance = cv2.distanceTransform((~base_mask).astype(np.uint8), cv2.DIST_L2, 5)
            if not np.any(interior & (distance <= 2.5 * reach)):
                continue
            target = is_rim[local] & (dist_bg > 0.4 * reach) & (distance <= 4 * reach)
            target &= np.minimum(dist_left, dist_right) <= 2 * reach
            error = np.linalg.norm(pixels - mean_rgb[base], axis=2)
            match = target & (error < 78) & (peak > 0.80 * peak_rgb[base])
            if np.count_nonzero(match & interior) < 12:
                continue
            recover = ndi.binary_propagation(base_mask, mask=base_mask | match) & match
            if np.count_nonzero(recover & interior) < 4 * reach or np.median(error[recover & interior]) > 38:
                continue
            spread = cv2.distanceTransform((~(recover & interior)).astype(np.uint8), cv2.DIST_L2, 5)
            recover &= spread < 2 * reach
            recover |= target & (spread <= 2.5) & (error < 115) & (peak > 0.80 * peak_rgb[base])
            result[recover] = base
            support = base_mask | recover
            backing = cv2.distanceTransform((~support).astype(np.uint8), cv2.DIST_L2, 5)
            for host, distance_host in ((left, dist_left), (right, dist_right)):
                contact = (distance_host > 0) & (distance_host <= 2.0) & (backing <= reach)
                contact &= target | (base_mask & (error > 48))
                core = contact & (peak < 0.65 * min(limit, peak_rgb[base]))
                if np.count_nonzero(core) < 12 or not np.any(core & (spread < 2 * reach)):
                    continue
                components, count = ndi.label(contact)
                votes = np.bincount(components[core], minlength=count + 1)
                nearby = np.unique(components[core & (spread < 2 * reach)])
                votes[~np.isin(np.arange(count + 1), nearby)] = 0
                if votes.max() < 12:
                    continue
                seam = components == votes.argmax()
                core &= seam
                ink = np.median(pixels[core], axis=0)
                contrast = np.percentile(peak[core], 85) - np.percentile(peak[core], 15)
                if contrast > 24 and np.count_nonzero(seam) >= 1.5 * np.count_nonzero(core):
                    flank = 0.5 * (mean_rgb[base] + mean_rgb[host])
                    bleed = min(0.45, float(np.median(ink / np.maximum(flank, 1))))
                    ink = np.maximum(0, (ink - bleed * flank) / (1 - bleed))
                    floor = np.percentile(peak[core], 25)
                    ink = np.minimum(ink, floor * 0.35)
                result[seam] = len(colors) + len(inks)
                inks.append(ink)
    if np.array_equal(updated, labels):
        return labels, colors
    if inks:
        colors = np.vstack([colors, np.rint(inks).astype(np.uint8)])
    regions, _, parents = _compact_rim_fragments_2x(
        updated, np.pad(is_dark, (0, len(inks)), constant_values=True), np.pad(areas, (0, len(inks))),
    )
    return regions, colors[parents]


def _bridge_supported_arcs(
    local: np.ndarray,
    pixels: np.ndarray,
    host: int,
    groups: dict[int, int],
    paints: np.ndarray,
    dark: np.ndarray,
    reach: float,
) -> bool:
    """Follow the host perimeter in order; extend only between matching, supported rim ends."""
    body = (local == host).astype(np.uint8)
    contours, _ = cv2.findContours(body, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    inside = cv2.distanceTransform(body, cv2.DIST_L2, 5)
    outside = cv2.distanceTransform(1 - body, cv2.DIST_L2, 5)
    depth = cv2.dilate(inside, np.ones((5, 5), np.uint8))
    changed = False
    for contour in contours:
        points = contour[:, 0]
        if len(points) < 16:
            continue
        tangent = np.roll(points, -2, axis=0) - np.roll(points, 2, axis=0)
        normals = np.column_stack((-tangent[:, 1], tangent[:, 0]))
        samples = points + np.sign(normals)
        valid = ((samples >= 0) & (samples < local.shape[::-1])).all(axis=1)
        flank = np.full(len(points), host, dtype=np.int32)
        flank[valid] = local[samples[valid, 1], samples[valid, 0]]
        bare = dark[flank]
        for start in np.flatnonzero(bare & ~np.roll(bare, 1)):
            end = start
            while bare[end % len(points)]:
                end += 1
            length = end - start
            if not 3 <= length <= 12 * reach:
                continue
            before = flank[start - 1]
            after = flank[end % len(points)]
            if before not in groups or groups.get(after) != groups[before]:
                continue
            if length > 0.16 * len(points):
                continue
            indices = np.arange(start, end) % len(points)
            rows, cols = points[indices].T[::-1]
            edge = pixels[rows, cols].astype(np.float32)
            direction = paints[groups[before]].astype(np.float32) - paints[host]
            projection = (edge - paints[host]) @ direction / max(float(direction @ direction), 1.0)
            if np.mean(projection > 0.12) < 0.6 or np.mean(edge.max(axis=1)) < 0.65 * paints[host].max():
                continue
            arc = np.zeros_like(body)
            arc[rows, cols] = 1
            band = cv2.dilate(arc, np.ones((3, 3), np.uint8)) > 0
            border = (arc > 0) | (band & (local == host) & (inside <= 1.4))
            border &= depth >= 2.5
            outer = band & dark[local] & (outside <= 1.4)
            other = ~(dark[local] | (local == host) | (local == before) | (local == after))
            outer &= cv2.dilate(other.astype(np.uint8), np.ones((5, 5), np.uint8)) == 0
            if not border[rows, cols].all():
                continue
            if cv2.connectedComponents((body & ~border).astype(np.uint8), connectivity=4)[0] == 2:
                local[border | outer] = groups[before]
                body[border] = 0
                changed = True
    return changed


def _align_rim_transition(
    local: np.ndarray,
    pixels: np.ndarray,
    source: int,
    target: int,
    paints: np.ndarray,
    reach: float,
) -> bool:
    """Move a two-colour junction only along a connected run with evidence for the next paint."""
    from scipy import ndimage as ndi

    support = local == source
    neighbor = local == target
    if not neighbor.any():
        return False
    samples = pixels[support].astype(np.float32)
    samples /= np.maximum(1, samples.max(axis=1, keepdims=True))
    first, second = paints[[source, target]].astype(np.float32)
    first /= first.max()
    second /= second.max()
    direction = second - first
    if np.linalg.norm(direction) < 0.32:
        return False
    position = np.zeros(local.shape, np.float32)
    position[support] = np.clip((samples - first) @ direction / (direction @ direction), 0, 1)
    score = cv2.GaussianBlur(position, (0, 0), 1.8)
    weight = cv2.GaussianBlur(support.astype(np.float32), (0, 0), 1.8)
    eligible = support & (score > 0.55 * weight)
    run = ndi.binary_propagation(neighbor, mask=eligible | neighbor) & eligible
    if not 2 * reach <= run.sum() <= 0.5 * support.sum():
        return False
    if np.mean(position[run]) < 0.75 or ndi.label(support & ~run)[1] != 1:
        return False
    local[run] = target
    return True


def stabilize_rim_chains_2x(
    labels: np.ndarray,
    clean: np.ndarray,
    colors: np.ndarray,
    boundary: np.ndarray,
    reach: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Pool consistent exterior rim fragments by host, background and observed chromaticity."""
    from scipy import ndimage as ndi

    areas = np.bincount(labels.ravel(), minlength=len(colors))
    first_ids, second_ids, lengths, _, perimeter = _extract_rag_and_perim(labels, boundary, len(colors))
    radius = areas / perimeter
    peak = colors.max(axis=1)
    dark = (areas >= 200) & (peak <= 42)
    hosts = (areas >= 300) & (radius >= 2.5) & (peak >= 190) & (np.ptp(colors, axis=1) >= 90)
    if not dark.any() or not hosts.any():
        return labels, colors
    adj = [{} for _ in colors]
    for first, second, length in zip(first_ids.tolist(), second_ids.tolist(), lengths.tolist()):
        adj[first][second] = adj[second][first] = length
    boxes = ndi.find_objects(labels + 1)
    paints = colors.copy()
    updated = labels.copy()
    changed = False
    chains = {}
    bridges = []
    for host in np.flatnonzero(hosts):
        rims = []
        backgrounds = {}
        for index, length in adj[host].items():
            if radius[index] > 2.1 or peak[index] < 100 or length < 0.16 * perimeter[index]:
                continue
            if any(hosts[other] and (size, -other) > (length, -host) for other, size in adj[index].items()):
                continue
            exterior = [other for other in adj[index] if dark[other]]
            if not exterior:
                continue
            backgrounds[index] = max(exterior, key=adj[index].get)
            rims.append(index)
        if sum(adj[host][index] for index in rims) < max(48, 0.28 * perimeter[host]):
            continue
        groups = {}
        profiles = {}
        samples = {}
        for index in sorted(rims, key=lambda item: (-adj[host][item], item)):
            bounds = boxes[index]
            sample = clean[bounds][labels[bounds] == index].astype(np.float32)
            samples[index] = sample
            strength = sample.max(axis=1)
            profile = np.median(sample / np.maximum(strength[:, None], 1), axis=0)
            profiles[index] = profile
            for anchor in groups:
                if groups[anchor] != anchor or backgrounds[anchor] != backgrounds[index]:
                    continue
                observed = np.linalg.norm(profile - profiles[anchor])
                predicted = np.linalg.norm(colors[index].astype(np.float32) - colors[anchor])
                dominant = adj[host][anchor] >= 3 * adj[host][index]
                if observed < 0.22 and predicted < 85 and (predicted < 35 or dominant) and adj[host][index] >= 8:
                    groups[index] = anchor
                    break
            groups.setdefault(index, index)
        for anchor in sorted(set(groups.values())):
            members = [index for index in rims if groups[index] == anchor]
            pool = np.concatenate([samples[index] for index in members])
            chains[anchor] = (host, backgrounds[anchor], members, pool)
        if not any(dark[other] for other in adj[host]):
            continue
        for tip, length in adj[host].items():
            if tip in groups or length > reach or radius[tip] > 2.1:
                continue
            for anchor in rims:
                if np.array_equal(colors[anchor], colors[tip]) and backgrounds[anchor] in adj[tip]:
                    groups[tip] = groups[anchor]
                    break
        bridges.append((host, groups))
    owner = {member: anchor for anchor, (_, _, members, _) in chains.items() for member in members}
    links = {anchor: set() for anchor in chains}
    for anchor, (host, background, members, _) in chains.items():
        for member in members + [host]:
            for neighbor in adj[member]:
                sibling = owner.get(neighbor)
                if sibling is None or sibling == anchor or chains[sibling][1] != background:
                    continue
                if np.array_equal(colors[sibling], colors[anchor]):
                    links[anchor].add(sibling)
                    links[sibling].add(anchor)
    processed = set()
    for anchor, (host, background, _, _) in chains.items():
        if anchor in processed:
            continue
        host_rgb = colors[host].astype(np.float32)
        pending = [anchor]
        processed.add(anchor)
        for current in pending:
            for sibling in sorted(links[current] - processed):
                if np.linalg.norm(host_rgb - colors[chains[sibling][0]]) < 32:
                    processed.add(sibling)
                    pending.append(sibling)
        pool = np.concatenate([chains[key][3] for key in pending])
        strength = pool.max(axis=1)
        level = np.percentile(strength, 90)
        profile = np.median(pool / np.maximum(strength[:, None], 1), axis=0)
        drift = np.linalg.norm(profile - colors[anchor] / peak[anchor])
        if level >= 210 and adj[host][anchor] >= 48 and drift >= 0.20 and peak[anchor] >= 175:
            estimate = profile * level
            restored = estimate + 0.18 * (estimate - host_rgb)
            if np.linalg.norm(estimate - host_rgb) >= 55 and np.argmax(estimate) == np.argmax(colors[anchor]):
                confidence = np.clip((drift - 0.16) / 0.18, 0, 1)
                mixed = colors[anchor] + confidence * (restored - colors[anchor])
                paints[anchor] = np.clip(np.rint(mixed), 0, 255)
        for key in pending:
            paints[chains[key][2]] = paints[anchor]
    for index, anchor in owner.items():
        if areas[index] < 48 or peak[index] < 175:
            continue
        host, background = chains[anchor][:2]
        for other, contact in adj[index].items():
            if other not in owner or contact < reach or peak[other] < 175:
                continue
            other_host, other_bg = chains[owner[other]][:2]
            if background != other_bg or host == other_host or host not in adj[other]:
                continue
            bounds = tuple(slice(max(0, axis.start - 1), axis.stop + 1) for axis in boxes[index])
            changed |= _align_rim_transition(updated[bounds], clean[bounds], index, other, paints, reach)
    for host, groups in bridges:
        bounds = tuple(slice(max(0, axis.start - 4), axis.stop + 4) for axis in boxes[host])
        changed |= _bridge_supported_arcs(
            updated[bounds], clean[bounds], host, groups, paints, dark, reach,
        )
    if not changed:
        return labels, paints
    regions, _, parents = _compact_rim_fragments_2x(updated, dark, areas)
    return regions, paints[parents]


def regularize_rim_bands_2x(
    face_id: np.ndarray,
    n_faces: int,
    sr_clean: np.ndarray,
    *,
    sigma_w: float = 5.0,
    fill_sigma: float = 2.0,
    outer_sigma: float = 1.8,
    max_gap_reach: float = 6.0,
    refine_halos: bool = False,
    return_parent: bool = False,
):
    """Constant-width rim band regularization around bright fills (letters, shapes) on dark backgrounds.

    For each bright fill `F` and its outline/rim faces `R` (thin faces touching both `F` and the dark bg):
      1. The `F`|`R` seam is smoothed (Gaussian-thresholded `F` mask, only inside `F`∪`R`).
      2. The rim's local width `w(p)` is measured on its outer edge and low-pass filtered along the contour,
         then the rim is re-drawn as the band `0 < dist(p, F) <= w(p)` -> inner and outer edges become parallel,
         smooth curves (no bumps / pinches).
      3. Short bare contacts where `F` touches the dark bg directly between two rim pieces (`<= 2*max_gap_reach`)
         are bridged with the nearest rim label, closing broken outlines.
    Only pixels currently owned by `F`, its rims or the dark background are modified; other paints are untouched.
    """
    from scipy import ndimage as ndi

    cur = face_id.copy()
    cur_n = int(n_faces)
    if cur_n < 3:
        return (cur, cur_n, np.arange(cur_n, dtype=np.int64)) if return_parent else (cur, cur_n)
    h2, w2 = cur.shape
    ea, eb, w_arr, _, perim_arr = _extract_rag_and_perim(cur, np.zeros((h2, w2), dtype=np.float32), cur_n)
    if len(ea) == 0:
        return (cur, cur_n, np.arange(cur_n, dtype=np.int64)) if return_parent else (cur, cur_n)
    fl = cur.ravel()
    rf = sr_clean.reshape(-1, 3).astype(np.float64)
    areas = np.bincount(fl, minlength=cur_n).astype(np.int64)
    inv_a = 1.0 / np.maximum(areas, 1)
    mean_rgb = np.stack([np.bincount(fl, weights=rf[:, c], minlength=cur_n) * inv_a for c in range(3)], axis=1)
    max_rgb = np.max(mean_rgb, axis=1)
    perim_f = np.maximum(perim_arr.astype(np.float64), 1.0)
    r_m = areas / perim_f

    is_dark = (max_rgb <= 40.0) & (areas >= 200)
    is_fill = (max_rgb >= 150.0) & (areas >= 300) & (r_m >= 2.0) & (~is_dark)
    is_rimc = (~is_dark) & (~is_fill) & (r_m <= 1.9) & (max_rgb >= 70.0) & (areas >= 6)

    adj: list[dict[int, int]] = [{} for _ in range(cur_n)]
    for u, v, w_uv in zip(ea.tolist(), eb.tolist(), w_arr.tolist()):
        adj[u][v] = w_uv
        adj[v][u] = w_uv

    host_rims: dict[int, list[int]] = {}
    for r in np.nonzero(is_rimc)[0].tolist():
        if not any(is_dark[nb] for nb in adj[r]):
            continue
        fills = [(nb, w) for nb, w in adj[r].items() if is_fill[nb]]
        if not fills:
            continue
        f_best, w_best = max(fills, key=lambda t: t[1])
        if w_best < 0.28 * perim_f[r]:
            continue
        host_rims.setdefault(f_best, []).append(r)

    if not host_rims:
        return (cur, cur_n, np.arange(cur_n, dtype=np.int64)) if return_parent else (cur, cur_n)

    fill_lut = is_fill
    dark_lut = is_dark
    changed = False
    boxes = None
    if refine_halos:
        boxes = ndi.find_objects(cur + 1)
        exterior = is_dark & (areas >= 5000)
        bright_rims = {band for rims in host_rims.values() for band in rims if max_rgb[band] >= 140}
        removed_to_bg: dict[int, int] = {}
        # Pass 1: absorb dim outer glow clouds (max_rgb < 96) adjacent to exterior + bright rim
        for cloud in np.flatnonzero((max_rgb > 40) & (max_rgb < 96) & (areas <= 320)):
            neighbors = adj[cloud]
            backgrounds = [index for index in neighbors if exterior[index]]
            if len(backgrounds) != 1 or not bright_rims.intersection(neighbors):
                continue
            if sum(length for index, length in neighbors.items() if is_fill[index]) > 0.17 * perim_f[cloud]:
                continue
            bounds = boxes[cloud]
            patch = cur[bounds]
            mask = patch == cloud
            intensity = sr_clean[bounds][mask].max(axis=1)
            low, high = np.percentile(intensity, [10, 90])
            if high - low >= 32 and high <= 145:
                patch[mask] = backgrounds[0]
                removed_to_bg[int(cloud)] = int(backgrounds[0])
                changed = True
        # Pass 2: absorb tiny dimmer outer-rim halo burrs (<=40 subpx) newly exposed after Pass 1
        # wedged strictly between a bright rim and the exterior dark background
        for cloud in np.flatnonzero((max_rgb > 40) & (max_rgb < 185) & (areas <= 40)):
            if int(cloud) in removed_to_bg:
                continue
            neighbors = adj[cloud]
            eff_nbs = {removed_to_bg.get(int(nb), int(nb)) for nb in neighbors}
            backgrounds = [nb for nb in eff_nbs if exterior[nb]]
            rim_nbs = [nb for nb in eff_nbs if nb in bright_rims]
            if len(backgrounds) != 1 or not rim_nbs:
                continue
            if not all(nb in bright_rims or exterior[nb] for nb in eff_nbs):
                continue
            if max_rgb[cloud] <= 0.78 * max(float(max_rgb[nb]) for nb in rim_nbs):
                bounds = boxes[cloud]
                patch = cur[bounds]
                patch[patch == cloud] = backgrounds[0]
                changed = True
    if boxes is None or changed:
        boxes = ndi.find_objects(cur + 1)
    for f_id, rims in host_rims.items():
        rim_lut = np.zeros(cur_n, dtype=bool)
        rim_lut[rims] = True
        b_list = [boxes[idx] for idx in (f_id, *rims) if idx < len(boxes) and boxes[idx] is not None]
        if not b_list:
            continue
        pad = 14
        y0 = max(0, min(b[0].start for b in b_list) - pad)
        y1 = min(h2, max(b[0].stop for b in b_list) + pad)
        x0 = max(0, min(b[1].start for b in b_list) - pad)
        x1 = min(w2, max(b[1].stop for b in b_list) + pad)
        sub = cur[y0:y1, x0:x1]
        mF = sub == f_id
        mR = rim_lut[sub]
        mD = dark_lut[sub]
        if not mR.any() or not mD.any():
            continue
        # Thin enclosed slivers wedged only between F and its rims (e.g. light-green AA band) join F
        f_set = set(rims) | {f_id}
        sliver_ids = [
            s for s in set(adj[f_id]).union(*[set(adj[r]) for r in rims]) - f_set
            if (not is_dark[s]) and (not is_fill[s]) and areas[s] <= 400 and all(nb in f_set for nb in adj[s])
            and f_id in adj[s] and any(nb in rims for nb in adj[s]) and r_m[s] <= 1.25
        ]
        if sliver_ids:
            sl_lut = np.zeros(cur_n, dtype=bool)
            sl_lut[sliver_ids] = True
            mF = mF | sl_lut[sub]
        m_other = fill_lut[sub] & (~mF)

        # 1. Smooth the F|R seam (only flip pixels near the rim, inside F ∪ R)
        U = mF | mR
        fs = cv2.GaussianBlur(mF.astype(np.float32), (0, 0), fill_sigma) > 0.5
        near_r = ndi.distance_transform_edt(~mR) <= 4.0
        newF = np.where(U & near_r, fs, mF)
        newF &= U | mF

        distF = cv2.distanceTransform((~newF).astype(np.uint8), cv2.DIST_L2, 5)
        dist_other = (
            cv2.distanceTransform((~m_other).astype(np.uint8), cv2.DIST_L2, 5) if m_other.any()
            else np.full(sub.shape, 1e6, dtype=np.float32)
        )

        # 2. Low-pass rim width measured on the rim's OUTER edge (rim pixels touching dark bg)
        mD_dil = cv2.dilate(mD.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        edge = mR & mD_dil & (distF > 0)
        if int(edge.sum()) < 4:
            continue
        Wimg = np.zeros(sub.shape, dtype=np.float32)
        Kimg = np.zeros(sub.shape, dtype=np.float32)
        Wimg[edge] = distF[edge]
        Kimg[edge] = 1.0
        Wb = cv2.GaussianBlur(Wimg, (0, 0), sigma_w)
        Kb = cv2.GaussianBlur(Kimg, (0, 0), sigma_w)
        valid = Kb > 1e-3
        w_map = np.where(valid, Wb / np.maximum(Kb, 1e-6), 0.0)
        # Keep the outline near-constant width: clamp the local width around this fill's typical rim width
        # (70th percentile, so pinched/glow-starved stretches are thickened up to the letter's normal outline)
        w_ref = float(np.percentile(distF[edge], 70.0))
        w_map = np.clip(w_map, max(2.2, 0.82 * w_ref), max(2.6, 1.18 * w_ref))

        distR, (iyR, ixR) = ndi.distance_transform_edt(~mR, return_indices=True)
        rim_lab = sub[iyR, ixR]
        _, (iyD, ixD) = ndi.distance_transform_edt(~mD, return_indices=True)
        dark_lab = sub[iyD, ixD]
        distD = ndi.distance_transform_edt(~mD)

        foreign = ~(mF | mR | mD)
        dist_foreign = (
            ndi.distance_transform_edt(~foreign) if foreign.any() else np.full(sub.shape, 1e6, dtype=np.float64)
        )
        # Directly-touching sibling bright fills of the SAME multi-colour letter (e.g. yellow+cyan 'S' or 'y')
        # form one continuous silhouette so rim-trimming never bites a dent into their interior colour seam!
        sib_fills = [nb for nb in adj[f_id] if is_fill[nb] and any(nb in adj[r_i] for r_i in rims)]
        mBody = newF.copy()
        if sib_fills:
            sib_lut = np.zeros(cur_n, dtype=bool)
            sib_lut[sib_fills] = True
            mBody |= sib_lut[sub]
        distBody = cv2.distanceTransform((~mBody).astype(np.uint8), cv2.DIST_L2, 5) if sib_fills else distF

        # Dark pixels only become rim to (a) bridge SHORT broken-rim gaps (<= 14 px bare arc), (b) fill concave dents
        bare_raw = newF & (cv2.dilate(mD.astype(np.uint8), np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)) > 0)
        bareF = np.zeros_like(bare_raw)
        if np.any(bare_raw):
            cc_bare = sk_label(bare_raw.astype(np.uint8), connectivity=2)
            n_cb = int(cc_bare.max())
            if n_cb > 0:
                cb_cnt = np.bincount(cc_bare.ravel(), minlength=n_cb + 1)
                mR_dil = cv2.dilate(mR.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                for cid in range(1, n_cb + 1):
                    if cb_cnt[cid] <= 14:
                        # Confirm this short bare gap actually connects two rim ends (not a bare side of an un-rimmed fill)
                        end_touch = (cc_bare == cid) & mR_dil
                        if int(sk_label(end_touch.astype(np.uint8), connectivity=2).max()) >= 2 or cb_cnt[cid] <= 6:
                            bareF |= (cc_bare == cid)
        bare_long = bare_raw & (~bareF)
        dist_bare_long = (
            cv2.distanceTransform((~bare_long).astype(np.uint8), cv2.DIST_L2, 5)
            if np.any(bare_long)
            else np.full(sub.shape, 1e6, dtype=np.float32)
        )
        _, (iyF, ixF) = ndi.distance_transform_edt(~newF, return_indices=True)
        near_bare = bareF[iyF, ixF]
        fr = (newF | mR).astype(np.float32)
        nb_cnt = cv2.filter2D(fr, -1, np.ones((3, 3), np.float32), borderType=cv2.BORDER_CONSTANT) - fr
        # (c) gradually thicken genuinely thin outline rims (r_m <= 1.5, never rim+body faces) up to the target width
        # ONLY directly outside existing rim pixels (`local_depth > 0`) and away from long bare un-rimmed edges!
        rim_depth = np.where(mR, distF, 0.0).astype(np.float32)
        local_depth = cv2.dilate(rim_depth, np.ones((5, 5), np.uint8))
        thin_rim_lab = r_m[rim_lab] <= 1.5
        add_ok = (
            (~mD)
            | near_bare
            | (nb_cnt >= 5.0)
            | (thin_rim_lab & (local_depth > 0.0) & (local_depth < (w_map - 0.6)) & (dist_bare_long > 4.5))
        )
        allowed = (
            (mR | mD | mF) & (dist_other > distF) & (distR <= max_gap_reach) & valid & (dist_foreign > distF) & add_ok
        )
        # Outer contour = smoothed offset curve of the connected letter body -> no dents at yellow|cyan junctions!
        outer = mBody | ((distBody <= w_map) & allowed)
        outer_s = cv2.GaussianBlur(outer.astype(np.float32), (0, 0), outer_sigma) > 0.5
        tgt_rim = outer_s & (~newF) & (distF > 0) & allowed
        uncontested = (dist_other > distF) & (dist_foreign > distF)
        tgt_bg = mR & (~outer_s) & (~newF) & valid & (distD <= 3.0) & uncontested & (distBody > w_map)
        if refine_halos and 1.5 <= w_ref <= 5.0:
            support = cv2.GaussianBlur(mR.astype(np.float32), (0, 0), sigma_w)
            stable = (support > 0.12) & (dist_bare_long > 4.5) & (dist_foreign > 1.5 * max_gap_reach)
            stable &= (distR <= 2.0) & valid & ~newF & (distD <= 2.0)
            offset = cv2.GaussianBlur(distF, (0, 0), 1.1) <= 0.5 * (w_ref + w_map)
            tgt_rim[stable] = offset[stable]
            tgt_bg[stable] = mR[stable] & ~offset[stable]
        to_f = mR & newF

        sub_new = sub.copy()
        sub_new[newF & (mF | mR)] = f_id
        sub_new[tgt_rim] = rim_lab[tgt_rim]
        sub_new[tgt_bg] = dark_lab[tgt_bg]
        if np.any(sub_new != sub):
            cur[y0:y1, x0:x1] = sub_new
            changed = True

    if not changed:
        if return_parent:
            return cur, cur_n, np.arange(cur_n, dtype=np.int64)
        return cur, cur_n
    result = _compact_rim_fragments_2x(cur, is_dark, np.bincount(cur.ravel(), minlength=cur_n))
    return result if return_parent else result[:2]


def _compact_rim_fragments_2x(
    orig_lab: np.ndarray, is_dark: np.ndarray, orig_area: np.ndarray,
) -> tuple[np.ndarray, int, np.ndarray]:
    """Rebuild connected faces and inherit parent paints after trimming split-off rim fragments."""
    cur_n = len(orig_area)
    cur = orig_lab
    cur = (sk_label(cur + 1, connectivity=1) - 1).astype(np.int32)
    n_new = int(cur.max()) + 1
    # Absorb tiny split-off fragments (<= 16 px of a much larger original face) into their max-contact neighbour
    new_area = np.bincount(cur.ravel(), minlength=n_new)
    lab_of = np.zeros(n_new, dtype=np.int64)
    lab_of[cur.ravel()] = orig_lab.ravel()
    frag = (new_area <= 16) & (new_area < 0.5 * orig_area[lab_of]) & (~is_dark[lab_of])
    if np.any(frag):
        dh = cur[:-1, :] != cur[1:, :]
        dv = cur[:, :-1] != cur[:, 1:]
        a_e = np.concatenate([cur[:-1, :][dh], cur[:, :-1][dv], cur[1:, :][dh], cur[:, 1:][dv]]).astype(np.int64)
        b_e = np.concatenate([cur[1:, :][dh], cur[:, 1:][dv], cur[:-1, :][dh], cur[:, :-1][dv]]).astype(np.int64)
        sel = frag[a_e] & (~frag[b_e])
        remap = np.arange(n_new, dtype=np.int64)
        if np.any(sel):
            keys, cnt = np.unique(a_e[sel] * n_new + b_e[sel], return_counts=True)
            best: dict[int, tuple[int, int]] = {}
            for k_e, c_e in zip(keys.tolist(), cnt.tolist()):
                a_i, b_i = divmod(k_e, n_new)
                if a_i not in best or c_e > best[a_i][1]:
                    best[a_i] = (b_i, c_e)
            for a_i, (b_i, _) in best.items():
                remap[a_i] = b_i
            _, compact = np.unique(remap, return_inverse=True)
            cur = compact[cur].astype(np.int32)
            cur = (sk_label(cur + 1, connectivity=1) - 1).astype(np.int32)
    n_fin = int(cur.max()) + 1
    # Parent = majority ORIGINAL face of each final face (colours are inherited, not re-measured on moved pixels)
    pk, pc = np.unique(cur.ravel().astype(np.int64) * cur_n + orig_lab.ravel().astype(np.int64), return_counts=True)
    parent = np.zeros(n_fin, dtype=np.int64)
    best_c = np.zeros(n_fin, dtype=np.int64)
    fin_ids, par_ids = np.divmod(pk, cur_n)
    for f_i, p_i, c_i in zip(fin_ids.tolist(), par_ids.tolist(), pc.tolist()):
        if c_i > best_c[f_i]:
            best_c[f_i] = c_i
            parent[f_i] = p_i
    return cur, n_fin, parent


def smooth_label_boundaries_2x(
    face_id: np.ndarray,
    n_faces: int,
    *,
    skel_2x: np.ndarray | None = None,
    sigma: float = 1.6,
    max_own: float = 0.40,
    min_win: float = 0.50,
    n_iters: int = 2,
    protect_area: int = 40,
    protect_rm: float = 1.05,
) -> tuple[np.ndarray, int, np.ndarray]:
    """Soft-vote (Gaussian argmax) smoothing of ALL shared sub-pixel boundaries.

    Every face's indicator is blurred with `sigma`; a boundary pixel switches to the neighbouring face only
    when its own face is a clear local minority (`own < max_own`) and the winner a clear majority
    (`win >= min_win`). This removes knobs, notches, wedges and 1-2 px stair bumps on every shared boundary
    (both sides move together, so the planar partition stays gap/overlap free), while bands >= ~2 px wide,
    hairline strokes (`r_m < protect_rm`), small dots (`area < protect_area`), local 4-connected thin necks
    of any face, and V5 skeleton spines (`skel_2x` + their 4-connected diagonal bridges) are protected from
    ever being severed into beads.
    Returns `(face_id, n, parent)` where `parent[new] = old` face id (colours are inherited).
    """
    cur = face_id.astype(np.int32).copy()
    n0 = int(n_faces)
    h2, w2 = cur.shape
    sk_pad = (
        np.pad(skel_2x.astype(bool, copy=False), 1, mode="constant", constant_values=False)
        if skel_2x is not None
        else None
    )
    for _ in range(max(1, int(n_iters))):
        n_c = int(cur.max()) + 1
        areas = np.bincount(cur.ravel(), minlength=n_c)
        _, _, _, _, perim = _extract_rag_and_perim(cur, np.zeros((h2, w2), dtype=np.float32), n_c)
        r_m = areas / np.maximum(perim.astype(np.float64), 1.0)
        protected = (areas < protect_area) | (r_m < protect_rm)
        # Pixel-level thin-neck & 4-connected skeleton protection: prevents biting through thin branches
        # connected to large shadows (where global face r_m >= protect_rm) or breaking 4-connectivity on diagonals.
        cp = np.pad(cur, 1, mode="edge")
        c_n = cp[:-2, 1:-1] == cur
        c_s = cp[2:, 1:-1] == cur
        c_w = cp[1:-1, :-2] == cur
        c_e = cp[1:-1, 2:] == cur
        c_nw = cp[:-2, :-2] == cur
        c_ne = cp[:-2, 2:] == cur
        c_sw = cp[2:, :-2] == cur
        c_se = cp[2:, 2:] == cur
        # 1-px cardinal necks & 1-px diagonal L-bridges (never matches protruding bumps or thick-fill stair steps!)
        pix_prot = (
            ((~c_w) & (~c_e) & c_n & c_s)
            | ((~c_n) & (~c_s) & c_w & c_e)
            | (c_n & c_e & (~c_ne) & (~c_w) & (~c_s))
            | (c_n & c_w & (~c_nw) & (~c_e) & (~c_s))
            | (c_s & c_e & (~c_se) & (~c_w) & (~c_n))
            | (c_s & c_w & (~c_sw) & (~c_e) & (~c_n))
        )
        if sk_pad is not None:
            sk_c = sk_pad[1:-1, 1:-1]
            sk_n = c_n & sk_pad[:-2, 1:-1]
            sk_s = c_s & sk_pad[2:, 1:-1]
            sk_w = c_w & sk_pad[1:-1, :-2]
            sk_e = c_e & sk_pad[1:-1, 2:]
            # Anchor V5 skeleton spine pixels + any same-face corner pixel holding two diagonal skeleton pixels 4-connected
            pix_prot |= (
                sk_c
                | (sk_n & sk_e)
                | (sk_n & sk_w)
                | (sk_s & sk_e)
                | (sk_s & sk_w)
            )
        # Candidate pixels: within 2 px of a boundary
        bnd = np.zeros((h2, w2), dtype=bool)
        bnd[:-1, :] |= cur[:-1, :] != cur[1:, :]
        bnd[1:, :] |= cur[:-1, :] != cur[1:, :]
        bnd[:, :-1] |= cur[:, :-1] != cur[:, 1:]
        bnd[:, 1:] |= cur[:, :-1] != cur[:, 1:]
        band = cv2.dilate(bnd.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        ys, xs = np.nonzero(band)
        if len(ys) == 0:
            break
        labs_present = np.unique(cur[band])
        own_val = np.zeros(len(ys), dtype=np.float32)
        win_val = np.zeros(len(ys), dtype=np.float32)
        win_lab = cur[ys, xs].copy()
        cur_at = cur[ys, xs]
        rad = int(math.ceil(3.0 * sigma))
        from scipy import ndimage as ndi
        slices = ndi.find_objects(cur + 1)
        pix_map = np.full((h2, w2), -1, dtype=np.int64)
        pix_map[ys, xs] = np.arange(len(ys))
        for lab in labs_present.tolist():
            sl = slices[lab] if lab < len(slices) else None
            if sl is None:
                continue
            y0, y1 = max(0, sl[0].start - rad), min(h2, sl[0].stop + rad)
            x0, x1 = max(0, sl[1].start - rad), min(w2, sl[1].stop + rad)
            sub_c = cur[y0:y1, x0:x1]
            blur = cv2.GaussianBlur((sub_c == lab).astype(np.float32), (0, 0), sigma)
            pm_sub = pix_map[y0:y1, x0:x1]
            sel_m = pm_sub >= 0
            if not np.any(sel_m):
                continue
            idx = pm_sub[sel_m]
            v = blur[sel_m]
            is_own = cur_at[idx] == lab
            own_val[idx[is_own]] = v[is_own]
            better = (~is_own) & (v > win_val[idx])
            win_val[idx[better]] = v[better]
            win_lab[idx[better]] = lab
        flip = (
            (own_val < max_own) & (win_val >= min_win) & (win_lab != cur_at)
            & (~protected[cur_at])
            & (~pix_prot[ys, xs])
        )
        if not np.any(flip):
            break
        cur[ys[flip], xs[flip]] = win_lab[flip]

    orig = face_id.astype(np.int64)
    new = (sk_label(cur + 1, connectivity=1) - 1).astype(np.int32)
    n_new = int(new.max()) + 1
    # parent = the (single) smoothed label of each new component; colours follow that label's original face
    parent = np.zeros(n_new, dtype=np.int64)
    parent[new.ravel()] = cur.ravel()
    _ = orig, n0
    return new, n_new, parent
