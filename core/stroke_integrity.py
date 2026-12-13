"""Self-judging stroke integrity module for the unified 2x planar vectorizer.

Addresses four intertwined raster/compression artifacts in general (lossy & lossless) artwork:
  1. `clean_stroke_crosstalk_smudges_2x`:
     Automatically distinguishes genuine painted lines/rims from compression/AA crosstalk stains
     (`污渍串色`) and bleached parallel half-skirts via linear-RGB convex bleach-cone physics + V5
     skeleton support, unifying on-spine bleached skirts into their host stroke and splitting
     off-spine side stains cleanly between the stroke and its flanking fill.
  2. `unify_colinear_stroke_segments_2x`:
     Detects multi-color co-linear stroke segments (`多色共线段`) embedded between the exact same
     flanking fill pair `(F1, F2)` — including segments broken by short 1-3 subpx pinched gaps —
     and unifies them into one single continuous uniform-color stroke whenever pigment physics
     confirms a single artist stroke under varying subpixel coverage.
  3. `enforce_min_stroke_width_2x`:
     Enforces a guaranteed local minimum stroke width (`>= 2 subpx` = `1.0 px` in 1x SVG) along
     every verified CNN stroke body (`细颈线修复 + 局部最小线宽保证`): closes 0-width diagonal
     bowtie pinches and reinforces 1-subpx thin necks onto their highest-`ic_2x` AA shoulder
     inside wide flanking fills while leaving already-healthy (`>= 2 subpx`) strokes, sharp
     tapered tips, and colors untouched (colors inherit from pre-expansion faces via `parent`).
"""
from __future__ import annotations

import math

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.measure import label as sk_label

from .jnd_color import ciede2000_scalar
from .perceptual_merge import (
    _enforce_connected_split_2x,
    _extract_rag_and_perim,
    _score_edges_vec,
    _srgb_to_lin_vec,
)
from .scielab import rgb_to_mesopic_cielab


def _linear_bleach_cone_fit(
    anchor_rgb: np.ndarray,
    cand_rgb: np.ndarray,
    flank_rgbs: np.ndarray,
    max_sum_c: float = 0.94,
) -> tuple[float, float]:
    """Fit `cand_lin - anchor_lin` as a non-negative convex combination of 1 or 2 `(flank_lin - anchor_lin)`.

    Returns `(best_rel_residual, best_sum_coef)`. A true subpixel-coverage / compression mix of
    `anchor` and its brighter flanks yields `res <= 0.05` (typically `0.001..0.025`), whereas a
    distinct painted color (red/green/pink/orange rim or line) yields `res >= 0.15..0.65`.
    """
    if len(flank_rgbs) == 0:
        return 1e9, 0.0
    d_lin = _srgb_to_lin_vec(anchor_rgb[None, :] / 255.0)[0]
    m_lin = _srgb_to_lin_vec(cand_rgb[None, :] / 255.0)[0] - d_lin
    f_lin = _srgb_to_lin_vec(flank_rgbs / 255.0) - d_lin[None, :]
    m_norm = max(float(np.linalg.norm(m_lin)), 0.02)
    best_res = 1e9
    best_sumc = 0.0
    n_f = len(f_lin)
    for i in range(n_f):
        for j in range(i, n_f):
            basis = f_lin[[i, j]] if j != i else f_lin[[i]]
            coef, *_ = np.linalg.lstsq(basis.T, m_lin, rcond=None)
            coef = np.clip(coef, 0.0, None)
            sc = float(coef.sum())
            if sc > max_sum_c:
                coef = coef * (max_sum_c / sc)
                sc = max_sum_c
            res_v = float(np.linalg.norm(m_lin - basis.T @ coef)) / m_norm
            if res_v < best_res:
                best_res = res_v
                best_sumc = sc
    return best_res, best_sumc


def clean_stroke_crosstalk_smudges_2x(
    face_id: np.ndarray,
    n_faces: int,
    sr_clean: np.ndarray,
    bnd_2x: np.ndarray,
    ic_2x: np.ndarray | None,
    skel_2x: np.ndarray | None,
    *,
    max_passes: int = 4,
    y_flare: float = 0.025,
    y_mesopic: float = 0.020,
) -> tuple[np.ndarray, int]:
    """Auto-judge and clean compression crosstalk stains & parallel bleached skirts along strokes.

    Two self-judging sub-cases verified strictly by linear-RGB convex bleach-cone physics:
      - **Case A (On-spine bleached parallel skirt / stroke neck, `sk_m >= 0.24, ic_m >= 0.50`)**:
        Narrow face `m` wedged between a darker CNN stroke `K` and brighter fill(s) `F` whose color
        fits `[K, F]` with `res <= 0.055` -> unifies into `K` (eliminates parallel olive/brown skirts
        and armpit blotches without touching outer rims hugging solid dark backgrounds).
      - **Case B (Off-spine compression side-stain `污渍串色`, `sk_m < 0.15, ic_m < 0.45`)**:
        Narrow stain `m` wedged between stroke `K` and bright fill `F` (`w(K)+w(F) >= 0.82*P`) with
        no V5 stroke spine and linear-RGB chord fit `res <= 0.055` -> splits cleanly between `K` & `F`.
    """
    cur = face_id.copy()
    cur_n = int(n_faces)
    if cur_n < 3 or ic_2x is None or skel_2x is None:
        return cur, cur_n

    h2, w2 = cur.shape
    v4_edge = np.maximum(bnd_2x, 0.85 * ic_2x)
    rf = sr_clean.reshape(-1, 3).astype(np.float64)
    sr_lin_flat = _srgb_to_lin_vec(sr_clean.reshape(-1, 3).astype(np.float32) * (1.0 / 255.0))
    sk_flat = skel_2x.astype(np.uint8).ravel()
    ic_flat = ic_2x.ravel().astype(np.float64)

    for _ in range(max(1, int(max_passes))):
        if cur_n < 3:
            break
        ea, eb, w_arr, _, perim_arr = _extract_rag_and_perim(cur, v4_edge, cur_n)
        if len(ea) == 0:
            break

        fl = cur.ravel()
        areas = np.bincount(fl, minlength=cur_n).astype(np.int64)
        inv_a = 1.0 / np.maximum(areas, 1)
        sk_m = np.bincount(fl, weights=sk_flat, minlength=cur_n) * inv_a
        ic_m = np.bincount(fl, weights=ic_flat, minlength=cur_n) * inv_a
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
        perim_f = np.maximum(perim_arr.astype(np.float64), 1.0)
        r_m = areas / perim_f

        # Distinguish genuine dark stroke networks (`r_m <= 3.0`, e.g. ink lineart) from solid dark backgrounds (`r_m > 3.0`)
        is_dark_stroke = (mean_L <= 30.0) & (max_rgb <= 54.0) & (areas >= 12) & (r_m <= 3.0)
        is_dark_bg = (mean_L <= 28.0) & (max_rgb <= 46.0) & (areas >= 2000) & (r_m > 3.0)
        is_dark_any = is_dark_stroke | is_dark_bg

        adj: list[list[tuple[int, int]]] = [[] for _ in range(cur_n)]
        for u, v, w_uv in zip(ea.tolist(), eb.tolist(), w_arr.tolist()):
            adj[u].append((v, w_uv))
            adj[v].append((u, w_uv))

        # Allow ANY thin stroke length (`r_m <= 1.25, areas <= 4000`) for Case A on-spine unification so
        # long bleached 1-px hairlines unify into the fewest dark-ink colors; Case B stains stay `areas <= 180`.
        cands = np.nonzero(
            (~is_dark_any) & (areas >= 4) & (areas <= 4000) & (r_m <= 1.25) & (mean_L <= 72.0)
        )[0]
        if len(cands) == 0:
            break

        # Action 1 (Case A): Merge on-spine bleached skirts/armpit wedges into darker stroke anchor
        remap = np.arange(cur_n, dtype=np.int32)
        split_jobs: list[tuple[int, int, int]] = []
        n_merged = 0

        for m in cands.tolist():
            pm_f = float(perim_f[m])
            lm = float(mean_L[m])
            # Exclude faces hugging a solid dark background (those are outer letter/shape rims, e.g. STAR)
            bg_w = sum(w_mn for nb, w_mn in adj[m] if is_dark_bg[nb])
            if bg_w > 0.25 * pm_f:
                continue

            stroke_nbs = [(nb, w_mn) for nb, w_mn in adj[m] if is_dark_stroke[nb] and float(mean_L[nb]) <= lm - 6.0]
            if not stroke_nbs:
                continue
            # Allow any brighter non-dark fill/patch neighbor (area >= 20, even if slightly smaller than `m`!)
            bright_nbs = [
                (nb, w_mn)
                for nb, w_mn in adj[m]
                if (not is_dark_any[nb]) and areas[nb] >= 20 and float(mean_L[nb]) >= lm + 4.5
            ]
            if not bright_nbs:
                continue

            stroke_w = sum(w_mn for _, w_mn in stroke_nbs)
            bright_w = sum(w_mn for _, w_mn in bright_nbs)
            if (stroke_w + bright_w) < 0.72 * pm_f or bright_w < 0.26 * pm_f:
                continue

            # Prefer stroke neighbor sharing bright flanks with `m`
            bright_set = {nb for nb, _ in bright_nbs}
            best_k, w_mk = max(
                stroke_nbs,
                key=lambda t: (
                    1 if any(knb in bright_set for knb, _ in adj[t[0]]) else 0,
                    t[1],
                    int(areas[t[0]]),
                ),
            )
            flank_rgbs = mean_rgb[[nb for nb, _ in bright_nbs]]
            res_cone, sumc = _linear_bleach_cone_fit(mean_rgb[best_k], mean_rgb[m], flank_rgbs)
            if res_cone > 0.055 or not (0.05 <= sumc <= 0.88):
                continue

            min_bl = min(float(mean_L[nb]) for nb, _ in bright_nbs)
            # Case A: On-spine bleached stroke skirt / continuation (`sk >= 0.24, ic >= 0.50`) -> unify into stroke `K`
            if float(sk_m[m]) >= 0.24 and float(ic_m[m]) >= 0.50 and lm <= min_bl - 4.5:
                remap[m] = best_k
                n_merged += 1
                continue

            # Case B: Off-spine compression side-stain (`sk < 0.15, ic < 0.45`) wedged cleanly between `K` and 1 main fill `F`
            if float(sk_m[m]) < 0.15 and float(ic_m[m]) < 0.45 and areas[m] <= 180:
                best_f, w_mf = max(bright_nbs, key=lambda t: t[1])
                if (w_mk + w_mf) >= 0.80 * pm_f and areas[best_f] > areas[m] and float(mean_L[best_f]) >= lm + 6.0:
                    res_kf, t_kf = _linear_bleach_cone_fit(mean_rgb[best_k], mean_rgb[m], mean_rgb[[best_f]])
                    if res_kf <= 0.055 and 0.14 <= t_kf <= 0.86:
                        split_jobs.append((m, best_k, best_f))

        changed_any = False
        if n_merged > 0:
            for i in range(cur_n):
                r = int(remap[i])
                while remap[r] != r:
                    r = int(remap[r])
                remap[i] = r
            _, compact = np.unique(remap, return_inverse=True)
            cur = compact[cur].astype(np.int32)
            cur_n = int(compact.max()) + 1
            changed_any = True
        elif split_jobs:
            # Execute disjoint off-spine side-stain splits cleanly between stroke `K` and fill `F`
            fl_out = fl.copy()
            used: set[int] = set()
            did_split = 0
            mean_lin = _srgb_to_lin_vec(mean_rgb.astype(np.float32) * (1.0 / 255.0))
            cand_map = {m: (k_id, f_id) for m, k_id, f_id in split_jobs}
            hit_mask = np.isin(fl, list(cand_map.keys()))
            hit_idx = np.nonzero(hit_mask)[0]
            if len(hit_idx) > 0:
                hit_lab = fl[hit_idx]
                order = np.argsort(hit_lab, kind="mergesort")
                hit_idx = hit_idx[order]
                hit_lab = hit_lab[order]
                uniq_m, sp_idx = np.unique(hit_lab, return_index=True)
                sp_ends = np.append(sp_idx[1:], len(hit_idx))
                for u_i, m in enumerate(uniq_m.tolist()):
                    k_id, f_id = cand_map[m]
                    if m in used or k_id in used or f_id in used:
                        continue
                    p_idx = hit_idx[sp_idx[u_i] : sp_ends[u_i]]
                    if len(p_idx) == 0:
                        continue
                    pix_l = sr_lin_flat[p_idx]
                    dk2 = np.sum((pix_l - mean_lin[k_id]) ** 2, axis=1)
                    df2 = np.sum((pix_l - mean_lin[f_id]) ** 2, axis=1)
                    go_k = _enforce_connected_split_2x(cur, p_idx, dk2 <= df2, k_id, f_id, w2, h2)
                    fl_out[p_idx[go_k]] = k_id
                    fl_out[p_idx[~go_k]] = f_id
                    used.add(m)
                    used.add(k_id)
                    used.add(f_id)
                    did_split += 1
            if did_split > 0:
                cur = (sk_label(fl_out.reshape(h2, w2) + 1, connectivity=1) - 1).astype(np.int32)
                cur_n = int(cur.max()) + 1
                changed_any = True

        if not changed_any:
            break

    return cur, cur_n


def unify_bleached_bead_chains_2x(
    face_id: np.ndarray,
    n_faces: int,
    sr_clean: np.ndarray,
    bnd_2x: np.ndarray,
    ic_2x: np.ndarray | None,
    skel_2x: np.ndarray | None,
    *,
    max_passes: int = 3,
    y_flare: float = 0.025,
    y_mesopic: float = 0.020,
) -> tuple[np.ndarray, int]:
    """Unify multi-color spiral/beaded bleached stroke chains along continuous V5 spines.

    When a thin 1-px dark stroke runs through bright fills (e.g. bright yellow hair `L ~ 90`),
    subpixel phase bleaching splits it into alternating dark-olive beads wrapped inside a pale
    yellow-olive sheath (`L ~ 74..82`). Single-hop RAG passes deadlock because the sheath isolates
    the beads from the dark stroke anchor and the beads reduce the sheath's external fill coverage.

    This pass clusters RAG-adjacent thin candidate fragments (`r_m <= 1.25, ic >= 0.34`) into
    collective chains, evaluates EXTERNAL perimeter coverage against dark stroke anchors + bright
    flanks, verifies strict linear-RGB bleach-cone physics (`res <= 0.055`) per member (100%
    protecting genuine colored strokes such as red rims or reddish-brown painted lines), unifies
    on-spine beads directly into the dark anchor, and cleanly pixel-splits pale off-spine sheaths
    between the dark spine (`skel_2x | ic >= 0.50`) and bright fill shoulder.
    """
    cur = face_id.copy()
    cur_n = int(n_faces)
    if cur_n < 3 or ic_2x is None or skel_2x is None:
        return cur, cur_n

    h2, w2 = cur.shape
    v4_edge = np.maximum(bnd_2x, 0.85 * ic_2x)
    rf = sr_clean.reshape(-1, 3).astype(np.float64)
    sk_flat = skel_2x.astype(np.uint8).ravel()
    ic_flat = ic_2x.ravel().astype(np.float64)

    for _ in range(max(1, int(max_passes))):
        if cur_n < 3:
            break
        ea, eb, w_arr, _, perim_arr = _extract_rag_and_perim(cur, v4_edge, cur_n)
        if len(ea) == 0:
            break

        fl = cur.ravel()
        areas = np.bincount(fl, minlength=cur_n).astype(np.int64)
        inv_a = 1.0 / np.maximum(areas, 1)
        sk_cnt = np.bincount(fl, weights=sk_flat, minlength=cur_n)
        ic_sum = np.bincount(fl, weights=ic_flat, minlength=cur_n)
        sk_m = sk_cnt * inv_a
        ic_m = ic_sum * inv_a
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
        perim_f = np.maximum(perim_arr.astype(np.float64), 1.0)
        r_m = areas / perim_f

        is_dark_stroke = (mean_L <= 30.0) & (max_rgb <= 54.0) & (areas >= 12) & (r_m <= 3.0)
        is_dark_bg = (mean_L <= 28.0) & (max_rgb <= 46.0) & (areas >= 2000) & (r_m > 3.0)
        is_dark_any = is_dark_stroke | is_dark_bg

        adj: list[list[tuple[int, int]]] = [[] for _ in range(cur_n)]
        for u, v, w_uv in zip(ea.tolist(), eb.tolist(), w_arr.tolist()):
            adj[u].append((v, w_uv))
            adj[v].append((u, w_uv))

        cand_mask = (
            (~is_dark_any)
            & (areas >= 3)
            & (areas <= 600)
            & (r_m <= 1.25)
            & (ic_m >= 0.34)
            & (mean_L <= 86.0)
        )
        # Never touch colored outer rims hugging solid dark backgrounds (e.g. STAR letter rims)
        cands_raw = np.nonzero(cand_mask)[0]
        if len(cands_raw) == 0:
            break
        cand_set: set[int] = set()
        for m in cands_raw.tolist():
            bg_w = sum(w_mn for nb, w_mn in adj[m] if is_dark_bg[nb])
            if bg_w <= 0.25 * float(perim_f[m]):
                cand_set.add(m)
        if not cand_set:
            break

        # Cluster RAG-adjacent candidate fragments into collective bead chains
        visited: set[int] = set()
        chains: list[list[int]] = []
        for seed in cand_set:
            if seed in visited:
                continue
            comp: list[int] = []
            stack = [seed]
            visited.add(seed)
            while stack:
                u = stack.pop()
                comp.append(u)
                for nb, _ in adj[u]:
                    if nb in cand_set and nb not in visited:
                        visited.add(nb)
                        stack.append(nb)
            chains.append(comp)

        out = cur.copy()
        changed = False
        for comp in chains:
            comp_set = set(comp)
            tot_a = sum(int(areas[m]) for m in comp)
            if tot_a > 1200:
                continue
            # Require genuine V5 spine support on the chain as a whole
            if (
                sum(float(sk_cnt[m]) for m in comp) / max(tot_a, 1) < 0.18
                or sum(float(ic_sum[m]) for m in comp) / max(tot_a, 1) < 0.42
                or max(float(sk_m[m]) for m in comp) < 0.28
                or max(float(ic_m[m]) for m in comp) < 0.52
            ):
                continue

            # Gather external neighbors of the collective chain
            ext_w: dict[int, int] = {}
            for m in comp:
                for nb, w_mn in adj[m]:
                    if nb not in comp_set:
                        ext_w[nb] = ext_w.get(nb, 0) + w_mn
            if not ext_w:
                continue
            ext_perim = float(sum(ext_w.values()))
            if ext_perim <= 0.0:
                continue

            chain_min_L = min(float(mean_L[m]) for m in comp)
            chain_mean_L = sum(float(mean_L[m]) * int(areas[m]) for m in comp) / max(tot_a, 1)
            ext_strokes = [
                (nb, w_nb) for nb, w_nb in ext_w.items()
                if is_dark_stroke[nb] and float(mean_L[nb]) <= chain_min_L - 6.0
            ]
            if not ext_strokes:
                continue
            ext_brights = [
                (nb, w_nb) for nb, w_nb in ext_w.items()
                if (not is_dark_any[nb]) and areas[nb] >= 40 and float(mean_L[nb]) >= chain_mean_L + 4.0
            ]
            if not ext_brights:
                continue

            stroke_w = float(sum(w for _, w in ext_strokes))
            bright_w = float(sum(w for _, w in ext_brights))
            if (stroke_w + bright_w) < 0.72 * ext_perim or bright_w < 0.25 * ext_perim:
                continue

            bright_set = {nb for nb, _ in ext_brights}
            best_k, _ = max(
                ext_strokes,
                key=lambda t: (
                    1 if any(knb in bright_set for knb, _ in adj[t[0]]) else 0,
                    t[1],
                    int(areas[t[0]]),
                ),
            )
            flank_rgbs = mean_rgb[[nb for nb, _ in ext_brights]]
            max_flank_L = max(float(mean_L[nb]) for nb, _ in ext_brights)

            # Verify strict linear-RGB bleach-cone physics PER MEMBER (excludes genuine colored strokes!)
            bleached_ok: dict[int, float] = {}
            for m in comp:
                if float(mean_L[m]) > max_flank_L - 3.5:
                    continue
                res_c, sumc = _linear_bleach_cone_fit(mean_rgb[best_k], mean_rgb[m], flank_rgbs)
                if res_c <= 0.055 and 0.05 <= sumc <= 0.92:
                    bleached_ok[m] = sumc
            if not bleached_ok:
                continue

            # Keep only bleached members connected (through bleached_ok) to `best_k`
            valid_set: set[int] = set()
            q = [m for m in bleached_ok if any(nb == best_k for nb, _ in adj[m])]
            for m in q:
                valid_set.add(m)
            while q:
                u = q.pop()
                for nb, _ in adj[u]:
                    if nb in bleached_ok and nb not in valid_set:
                        valid_set.add(nb)
                        q.append(nb)
            if not valid_set:
                continue

            v_tot_a = sum(int(areas[m]) for m in valid_set)
            if (
                sum(float(sk_cnt[m]) for m in valid_set) / max(v_tot_a, 1) < 0.18
                or sum(float(ic_sum[m]) for m in valid_set) / max(v_tot_a, 1) < 0.42
            ):
                continue

            best_f, _ = max(ext_brights, key=lambda t: t[1])
            for m in valid_set:
                m_mask = cur == m
                # On-spine beads unify wholesale into `best_k`; pale low-skel sheaths pixel-split cleanly
                # so spine pixels become solid `best_k` while off-spine AA shoulders return to the bright fill.
                if float(sk_m[m]) >= 0.22 and float(ic_m[m]) >= 0.48 and bleached_ok[m] <= 0.88:
                    out[m_mask] = best_k
                else:
                    # Pick the closest bright flank neighbor touched by `m` (fallback `best_f`)
                    m_brights = [(w_mn, nb) for nb, w_mn in adj[m] if nb in bright_set]
                    tgt_f = max(m_brights)[1] if m_brights else best_f
                    to_k = m_mask & (skel_2x | (ic_2x >= 0.50))
                    to_f = m_mask & (~to_k)
                    if np.any(to_k):
                        out[to_k] = best_k
                    if np.any(to_f):
                        out[to_f] = tgt_f
                changed = True

        if not changed:
            break
        cur = (sk_label(out + 1, connectivity=1) - 1).astype(np.int32)
        cur_n = int(cur.max()) + 1

    return cur, cur_n


def unify_colinear_stroke_segments_2x(
    face_id: np.ndarray,
    n_faces: int,
    sr_clean: np.ndarray,
    bnd_2x: np.ndarray,
    ic_2x: np.ndarray | None,
    skel_2x: np.ndarray | None,
    *,
    max_gap_px: float = 3.5,
    y_flare: float = 0.025,
    y_mesopic: float = 0.020,
) -> tuple[np.ndarray, int]:
    """Unify multi-color co-linear stroke segments & bridge short 1-3 subpx pinched gaps.

    Finds thin CNN stroke segments embedded between the EXACT SAME pair of larger brighter flanking
    fills `(F1, F2)` (whether directly adjacent or separated by a short `<= max_gap_px` pinched seam
    break). Whenever the lighter segment is either hue-close (`dE <= 20, dH <= 28 deg`) or sits inside
    the linear-RGB bleach cone `[darker_anchor, F1, F2]` (`res <= 0.065`), unifies both segments into
    the darker anchor's color and bridges any 1-3 subpx pinched gap along the `F1|F2` seam pixels.
    """
    cur = face_id.copy()
    cur_n = int(n_faces)
    if cur_n < 4 or ic_2x is None or skel_2x is None:
        return cur, cur_n

    h2, w2 = cur.shape
    v4_edge = np.maximum(bnd_2x, 0.85 * ic_2x)
    rf = sr_clean.reshape(-1, 3).astype(np.float64)
    sk_flat = skel_2x.astype(np.uint8).ravel()
    ic_flat = ic_2x.ravel().astype(np.float64)

    ea, eb, w_arr, _, perim_arr = _extract_rag_and_perim(cur, v4_edge, cur_n)
    if len(ea) == 0:
        return cur, cur_n

    fl = cur.ravel()
    areas = np.bincount(fl, minlength=cur_n).astype(np.int64)
    inv_a = 1.0 / np.maximum(areas, 1)
    sk_m = np.bincount(fl, weights=sk_flat, minlength=cur_n) * inv_a
    ic_m = np.bincount(fl, weights=ic_flat, minlength=cur_n) * inv_a
    mean_rgb = np.stack(
        [
            np.bincount(fl, weights=rf[:, 0], minlength=cur_n) * inv_a,
            np.bincount(fl, weights=rf[:, 1], minlength=cur_n) * inv_a,
            np.bincount(fl, weights=rf[:, 2], minlength=cur_n) * inv_a,
        ],
        axis=1,
    )
    mean_lab = rgb_to_mesopic_cielab(mean_rgb, y_flare=y_flare, y_mesopic=y_mesopic).astype(np.float64)
    mean_L = mean_lab[:, 0]
    mean_C = np.hypot(mean_lab[:, 1], mean_lab[:, 2])
    mean_H = np.degrees(np.arctan2(mean_lab[:, 2], mean_lab[:, 1])) % 360.0
    perim_f = np.maximum(perim_arr.astype(np.float64), 1.0)
    r_m = areas / perim_f

    adj: list[dict[int, int]] = [{} for _ in range(cur_n)]
    for u, v, w_uv in zip(ea.tolist(), eb.tolist(), w_arr.tolist()):
        adj[u][v] = w_uv
        adj[v][u] = w_uv

    # Collect thin CNN stroke segments sitting strictly between two larger brighter flanking fills `(F1, F2)`
    flank_groups: dict[tuple[int, int], list[int]] = {}
    seg_cands = np.nonzero(
        (areas >= 4) & (areas <= 600) & (r_m <= 1.25) & (sk_m >= 0.24) & (ic_m >= 0.44)
    )[0]
    for s in seg_cands.tolist():
        ls = float(mean_L[s])
        # Top 2 larger brighter neighbors forming the two flanks of this stroke segment
        flks = sorted(
            [
                (w_sn, nb)
                for nb, w_sn in adj[s].items()
                if areas[nb] >= max(60, 2 * int(areas[s])) and float(mean_L[nb]) >= ls + 4.0 and float(r_m[nb]) >= 1.8
            ],
            reverse=True,
        )
        if len(flks) >= 2:
            (w1, f1), (w2_f, f2) = flks[0], flks[1]
            if (w1 + w2_f) >= 0.68 * float(perim_f[s]) and w2_f >= 0.22 * float(perim_f[s]):
                key = (f1, f2) if f1 < f2 else (f2, f1)
                flank_groups.setdefault(key, []).append(s)
                continue
        if len(flks) >= 1:
            # Also handle thin crease/hairline segments embedded inside ONE single brighter fill (`F1 == F2`)
            (w1, f1) = flks[0]
            if w1 >= 0.72 * float(perim_f[s]):
                flank_groups.setdefault((f1, f1), []).append(s)

    multi_groups = [(k, segs) for k, segs in flank_groups.items() if len(segs) >= 2]
    if not multi_groups:
        return cur, cur_n

    boxes = ndi.find_objects(cur + 1)
    out = cur.copy()
    changed = False
    max_gap_sq = float(max_gap_px) * float(max_gap_px)
    remap = np.arange(cur_n, dtype=np.int32)

    for (f1, f2), segs in multi_groups:
        # Sort segments darkest-first so the strongest un-bleached anchor leads unification
        segs_sorted = sorted(segs, key=lambda r: (float(mean_L[r]), -int(areas[r])))
        # Pre-extract pixel coords for each segment
        seg_pts: dict[int, np.ndarray] = {}
        for s in segs_sorted:
            sl = boxes[s] if s < len(boxes) else None
            if sl is None:
                continue
            ys_s, xs_s = np.nonzero(cur[sl] == s)
            if len(ys_s) > 0:
                seg_pts[s] = np.stack([ys_s + sl[0].start, xs_s + sl[1].start], axis=1)

        flank_pair_rgb = mean_rgb[[f1, f2]]
        # Union-find within this flank group
        g_par = {s: s for s in segs_sorted}

        def _gfind(x: int) -> int:
            while g_par[x] != x:
                g_par[x] = g_par[g_par[x]]
                x = g_par[x]
            return x

        for idx_i in range(len(segs_sorted)):
            u = segs_sorted[idx_i]
            if u not in seg_pts:
                continue
            pts_u = seg_pts[u]
            for idx_j in range(idx_i + 1, len(segs_sorted)):
                v = segs_sorted[idx_j]
                if v not in seg_pts:
                    continue
                ru, rv = _gfind(u), _gfind(v)
                if ru == rv:
                    continue
                # Ensure `ru` is the darker anchor
                if float(mean_L[ru]) > float(mean_L[rv]):
                    ru, rv = rv, ru

                is_adj = v in adj[u]
                best_pair_pts = None
                if not is_adj:
                    pts_v = seg_pts[v]
                    # Quick bounding-box reject before pairwise distance
                    if (
                        pts_u[:, 0].min() > pts_v[:, 0].max() + max_gap_px + 1
                        or pts_v[:, 0].min() > pts_u[:, 0].max() + max_gap_px + 1
                        or pts_u[:, 1].min() > pts_v[:, 1].max() + max_gap_px + 1
                        or pts_v[:, 1].min() > pts_u[:, 1].max() + max_gap_px + 1
                    ):
                        continue
                    diff = pts_u[:, None, :] - pts_v[None, :, :]
                    d2 = diff[:, :, 0] * diff[:, :, 0] + diff[:, :, 1] * diff[:, :, 1]
                    min_flat = int(np.argmin(d2))
                    min_d2 = float(d2.ravel()[min_flat])
                    if min_d2 > max_gap_sq:
                        continue
                    iu, iv = divmod(min_flat, len(pts_v))
                    best_pair_pts = (pts_u[iu], pts_v[iv])

                # Self-judging single-pigment compatibility: hue-close OR linear-RGB bleach cone `[ru, F1, F2]`
                de_uv = ciede2000_scalar(*mean_lab[ru], *mean_lab[rv])
                dh_uv = abs(float(mean_H[ru]) - float(mean_H[rv]))
                if dh_uv > 180.0:
                    dh_uv = 360.0 - dh_uv
                min_c = min(float(mean_C[ru]), float(mean_C[rv]))
                hue_close = (de_uv <= 20.0) and (min_c < 10.0 or dh_uv <= 28.0)

                bleach_ok = False
                if not hue_close and float(mean_L[rv]) >= float(mean_L[ru]) + 1.5:
                    res_b, sc_b = _linear_bleach_cone_fit(mean_rgb[ru], mean_rgb[rv], flank_pair_rgb)
                    bleach_ok = (res_b <= 0.065) and (0.04 <= sc_b <= 0.86)
                if not (hue_close or bleach_ok):
                    continue

                # If separated by a 1-3 subpx pinched gap, verify CNN support on the gap & bridge it along F1|F2!
                if best_pair_pts is not None:
                    (y0_p, x0_p), (y1_p, x1_p) = best_pair_pts
                    steps = max(abs(int(y1_p - y0_p)), abs(int(x1_p - x0_p)), 1)
                    bridge_coords: list[tuple[int, int]] = []
                    gap_supported = True
                    for st in range(1, steps):
                        t = st / float(steps)
                        yy = int(round(y0_p + t * (y1_p - y0_p)))
                        xx = int(round(x0_p + t * (x1_p - x0_p)))
                        if not (0 <= yy < h2 and 0 <= xx < w2):
                            gap_supported = False
                            break
                        cur_lab = int(cur[yy, xx])
                        if cur_lab not in (f1, f2, u, v):
                            gap_supported = False
                            break
                        if float(ic_2x[yy, xx]) < 0.25 and not bool(skel_2x[yy, xx]):
                            # Check 3x3 max ic around seam pixel in case skeleton shifted 1 subpx
                            y_lo, y_hi = max(0, yy - 1), min(h2, yy + 2)
                            x_lo, x_hi = max(0, xx - 1), min(w2, xx + 2)
                            if float(ic_2x[y_lo:y_hi, x_lo:x_hi].max()) < 0.35 and not bool(
                                np.any(skel_2x[y_lo:y_hi, x_lo:x_hi])
                            ):
                                gap_supported = False
                                break
                        bridge_coords.append((yy, xx))
                    if not gap_supported:
                        continue
                    # Paint 4-connected staircase bridge pixels along the pinched seam!
                    prev_y, prev_x = int(y0_p), int(x0_p)
                    for yy, xx in bridge_coords + [(int(y1_p), int(x1_p))]:
                        if yy != prev_y and xx != prev_x:
                            # Insert 4-connected elbow pixel on whichever side has higher ic_2x
                            c1_ok = int(cur[prev_y, xx]) in (f1, f2, u, v)
                            c2_ok = int(cur[yy, prev_x]) in (f1, f2, u, v)
                            if c1_ok and (not c2_ok or float(ic_2x[prev_y, xx]) >= float(ic_2x[yy, prev_x])):
                                out[prev_y, xx] = ru
                            elif c2_ok:
                                out[yy, prev_x] = ru
                        if (yy, xx) != (int(y1_p), int(x1_p)):
                            out[yy, xx] = ru
                        prev_y, prev_x = yy, xx

                g_par[rv] = ru
                remap[rv] = ru
                changed = True

    if not changed:
        return cur, cur_n

    for i in range(cur_n):
        r = int(remap[i])
        while remap[r] != r:
            r = int(remap[r])
        remap[i] = r
    out = remap[out].astype(np.int32)
    out = (sk_label(out + 1, connectivity=1) - 1).astype(np.int32)
    return out, int(out.max()) + 1


def enforce_min_stroke_width_2x(
    face_id: np.ndarray,
    n_faces: int,
    sr_clean: np.ndarray,
    ic_2x: np.ndarray | None,
    skel_2x: np.ndarray | None,
    *,
    return_parent: bool = False,
) -> tuple[np.ndarray, int] | tuple[np.ndarray, int, np.ndarray]:
    """Guarantee local minimum stroke width (`>= 2 subpx` = `1.0 px` in SVG) along verified CNN strokes.

    1. **Diagonal Bowtie Pinch Closure**: Eliminates 0-width diagonal corners where a stroke label
       touches only at a single vertex (`(y,x)` & `(y+1,x+1)`) by filling the higher-`ic_2x` wide-fill corner.
    2. **1-Subpixel Thin-Neck Reinforcement (`width = 1 subpx -> 2 subpx`)**: Wherever an interior
       pixel of a verified CNN stroke narrows to 1 subpx (`W != L & E != L` on a vertical stroke, or
       `N != L & S != L` on a horizontal stroke), expands by +1 subpx onto the adjacent wide flanking
       fill shoulder with the highest V5 `ic_2x` (tie-broken by closest luminance). Strokes already
       `>= 2 subpx` wide and sharp artistic endpoints are untouched; colors inherit cleanly via `parent`.
    """
    cur = face_id.astype(np.int32).copy()
    cur_n = int(n_faces)
    if cur_n < 2 or ic_2x is None or skel_2x is None:
        return (cur, cur_n, np.arange(cur_n, dtype=np.int64)) if return_parent else (cur, cur_n)

    h2, w2 = cur.shape
    fl = cur.ravel()
    areas = np.bincount(fl, minlength=cur_n).astype(np.int64)
    inv_a = 1.0 / np.maximum(areas, 1)
    _, _, _, _, perim_arr = _extract_rag_and_perim(cur, np.zeros((h2, w2), dtype=np.float32), cur_n)
    perim_f = np.maximum(perim_arr.astype(np.float64), 1.0)
    r_m = areas / perim_f

    sk_cnt = np.bincount(fl, weights=skel_2x.astype(np.uint8).ravel(), minlength=cur_n)
    sk_m = sk_cnt * inv_a
    ic_m = np.bincount(fl, weights=ic_2x.ravel().astype(np.float64), minlength=cur_n) * inv_a

    rf = sr_clean.reshape(-1, 3).astype(np.float64)
    mean_rgb = np.stack(
        [
            np.bincount(fl, weights=rf[:, 0], minlength=cur_n) * inv_a,
            np.bincount(fl, weights=rf[:, 1], minlength=cur_n) * inv_a,
            np.bincount(fl, weights=rf[:, 2], minlength=cur_n) * inv_a,
        ],
        axis=1,
    )
    max_rgb = np.max(mean_rgb, axis=1)
    face_luma = (0.299 * mean_rgb[:, 0] + 0.587 * mean_rgb[:, 1] + 0.114 * mean_rgb[:, 2]).astype(np.float32)
    pix_luma = (
        0.299 * sr_clean[:, :, 0].astype(np.float32)
        + 0.587 * sr_clean[:, :, 1].astype(np.float32)
        + 0.114 * sr_clean[:, :, 2].astype(np.float32)
    )

    # Verified thin CNN stroke faces + dark ink networks
    is_thin_stroke = (areas >= 6) & (r_m <= 1.55) & (sk_m >= 0.18) & (ic_m >= 0.44)
    is_dark_net = (face_luma <= 42.0) & (max_rgb <= 54.0) & (areas >= 12) & (r_m <= 3.0)
    is_stroke_face = is_thin_stroke | is_dark_net
    # Wide flanking fills that can safely lend AA shoulder / illegally-invaded skeleton pixels
    # (note: do NOT exclude `skel_2x` here — a wide fill pixel sitting ON `skel_2x` is an invaded stroke spine!)
    is_wide_fill = (areas >= 80) & (r_m >= 1.80) & (~is_stroke_face)
    can_borrow = is_wide_fill[cur]

    if not np.any(is_stroke_face) or not np.any(can_borrow):
        return (cur, cur_n, np.arange(cur_n, dtype=np.int64)) if return_parent else (cur, cur_n)

    orig_cur = cur.copy()
    changed = False

    # --- Sub-pass 0: Skeleton-Guided 0-Width Pinch Closure ---
    # Reclaim short 1..6 subpx wide-fill invasions sitting directly on a continuous V5 stroke spine (`skel_2x`
    # + `ic_2x >= 0.42`) whenever they separate >= 2 locally disconnected pieces of a verified stroke face
    # (or same-color compatible stroke pair). Open stroke tips only touch 1 local piece and are 100% untouched.
    gap_skel = skel_2x & (ic_2x >= 0.42) & can_borrow
    if np.any(gap_skel):
        cc_g = sk_label(gap_skel, connectivity=2)
        n_g = int(cc_g.max())
        if n_g > 0:
            g_cnt = np.bincount(cc_g.ravel(), minlength=n_g + 1)
            g_boxes = ndi.find_objects(cc_g)
            k8 = np.ones((3, 3), dtype=np.uint8)
            for gid in range(1, n_g + 1):
                if g_cnt[gid] <= 0 or g_cnt[gid] > 6:
                    continue
                sl = g_boxes[gid - 1]
                if sl is None:
                    continue
                by0, by1 = sl[0].start, sl[0].stop
                bx0, bx1 = sl[1].start, sl[1].stop
                if (by1 - by0) > 5 or (bx1 - bx0) > 5:
                    continue
                wy0, wy1 = max(0, by0 - 3), min(h2, by1 + 3)
                wx0, wx1 = max(0, bx0 - 3), min(w2, bx1 + 3)
                g_loc = cc_g[wy0:wy1, wx0:wx1] == gid
                g_dil = cv2.dilate(g_loc.astype(np.uint8), k8) > 0
                ring = g_dil & (~g_loc)
                cur_loc = cur[wy0:wy1, wx0:wx1]
                ic_loc = ic_2x[wy0:wy1, wx0:wx1]
                sk_loc = skel_2x[wy0:wy1, wx0:wx1]
                anchor_m = ring & is_stroke_face[cur_loc] & (sk_loc | (ic_loc >= 0.40))
                if not np.any(anchor_m):
                    continue
                touched_faces = np.unique(cur_loc[anchor_m]).tolist()
                # Pick the darkest touched stroke face as anchor and include same-pigment compatible stroke faces
                touched_faces.sort(key=lambda r: (float(face_luma[r]), -int(areas[r])))
                best_s = int(touched_faces[0])
                compat = [best_s]
                for sf in touched_faces[1:]:
                    sf_i = int(sf)
                    if (
                        abs(float(face_luma[sf_i]) - float(face_luma[best_s])) <= 18.0
                        and float(np.max(np.abs(mean_rgb[sf_i] - mean_rgb[best_s]))) <= 28.0
                    ):
                        compat.append(sf_i)
                stroke_loc = np.isin(cur_loc, compat) if len(compat) > 1 else (cur_loc == best_s)
                cc_s = sk_label(stroke_loc, connectivity=1)
                touched_ccs = np.unique(cc_s[anchor_m & stroke_loc])
                touched_ccs = touched_ccs[touched_ccs > 0]
                if len(touched_ccs) >= 2:
                    cur[wy0:wy1, wx0:wx1][g_loc] = best_s
                    changed = True

    can_borrow = is_wide_fill[cur]
    orig_cur = cur.copy()

    # --- Sub-pass A: Close 0-width diagonal bowtie pinches on strokes ---
    a = cur[:-1, :-1]
    b = cur[:-1, 1:]
    c = cur[1:, :-1]
    d = cur[1:, 1:]
    sk_a = skel_2x[:-1, :-1]
    sk_b = skel_2x[:-1, 1:]
    sk_c = skel_2x[1:, :-1]
    sk_d = skel_2x[1:, 1:]

    # Diagonal `\` bowtie: `a == d` (stroke), `b != a`, `c != a`
    bow1 = (a == d) & is_stroke_face[a] & (sk_a | sk_d | (ic_2x[:-1, :-1] >= 0.45) | (ic_2x[1:, 1:] >= 0.45)) & (b != a) & (c != a)
    if np.any(bow1):
        ys1, xs1 = np.nonzero(bow1)
        for yy, xx in zip(ys1.tolist(), xs1.tolist()):
            lab = int(orig_cur[yy, xx])
            b_ok = bool(can_borrow[yy, xx + 1])
            c_ok = bool(can_borrow[yy + 1, xx])
            if not (b_ok or c_ok):
                continue
            if b_ok and c_ok:
                sb = float(ic_2x[yy, xx + 1]) + (0.40 if bool(skel_2x[yy, xx + 1]) else 0.0) - 0.002 * abs(float(pix_luma[yy, xx + 1]) - float(face_luma[lab]))
                sc = float(ic_2x[yy + 1, xx]) + (0.40 if bool(skel_2x[yy + 1, xx]) else 0.0) - 0.002 * abs(float(pix_luma[yy + 1, xx]) - float(face_luma[lab]))
                if sb >= sc:
                    cur[yy, xx + 1] = lab
                else:
                    cur[yy + 1, xx] = lab
            elif b_ok:
                cur[yy, xx + 1] = lab
            else:
                cur[yy + 1, xx] = lab
            changed = True

    # Diagonal `/` bowtie: `b == c` (stroke), `a != b`, `d != b`
    bow2 = (b == c) & is_stroke_face[b] & (sk_b | sk_c | (ic_2x[:-1, 1:] >= 0.45) | (ic_2x[1:, :-1] >= 0.45)) & (a != b) & (d != b)
    if np.any(bow2):
        ys2, xs2 = np.nonzero(bow2)
        for yy, xx in zip(ys2.tolist(), xs2.tolist()):
            lab = int(orig_cur[yy, xx + 1])
            a_ok = bool(can_borrow[yy, xx])
            d_ok = bool(can_borrow[yy + 1, xx + 1])
            if not (a_ok or d_ok):
                continue
            if a_ok and d_ok:
                sa = float(ic_2x[yy, xx]) + (0.40 if bool(skel_2x[yy, xx]) else 0.0) - 0.002 * abs(float(pix_luma[yy, xx]) - float(face_luma[lab]))
                sd = float(ic_2x[yy + 1, xx + 1]) + (0.40 if bool(skel_2x[yy + 1, xx + 1]) else 0.0) - 0.002 * abs(float(pix_luma[yy + 1, xx + 1]) - float(face_luma[lab]))
                if sa >= sd:
                    cur[yy, xx] = lab
                else:
                    cur[yy + 1, xx + 1] = lab
            elif a_ok:
                cur[yy, xx] = lab
            else:
                cur[yy + 1, xx + 1] = lab
            changed = True

    # --- Sub-pass B: Reinforce 1-subpx thin necks (`width = 1 subpx -> 2 subpx = 1.0 px` in SVG) ---
    snap = cur.copy()
    can_borrow2 = is_wide_fill[snap]
    cp = np.pad(snap, 1, mode="edge")
    c_n = cp[:-2, 1:-1] == snap
    c_s = cp[2:, 1:-1] == snap
    c_w = cp[1:-1, :-2] == snap
    c_e = cp[1:-1, 2:] == snap
    c_nw = cp[:-2, :-2] == snap
    c_ne = cp[:-2, 2:] == snap
    c_sw = cp[2:, :-2] == snap
    c_se = cp[2:, 2:] == snap
    n8 = (
        c_n.astype(np.uint8) + c_s.astype(np.uint8) + c_w.astype(np.uint8) + c_e.astype(np.uint8)
        + c_nw.astype(np.uint8) + c_ne.astype(np.uint8) + c_sw.astype(np.uint8) + c_se.astype(np.uint8)
    )

    # Active thin-neck candidates: interior stroke pixels (`n8 >= 2`, preserving sharp 1-px artistic tips!)
    # on any verified thin stroke face or dark ink outline network with strong V5 support.
    active_pix = is_stroke_face[snap] & (skel_2x | (ic_2x >= 0.42)) & (n8 >= 2)

    # Vertical 1-subpx neck: `W != L` and `E != L` (width horizontally is literally 1 subpx = 0.5 px!)
    v_neck = active_pix & (~c_w) & (~c_e) & (c_n | c_s | c_nw | c_ne | c_sw | c_se)
    # Horizontal 1-subpx neck: `N != L` and `S != L` (width vertically is literally 1 subpx = 0.5 px!)
    h_neck = active_pix & (~c_n) & (~c_s) & (c_w | c_e | c_nw | c_ne | c_sw | c_se) & (~v_neck)

    # Keep interior bounds `1..h2-2, 1..w2-2`
    v_neck[:, 0] = False
    v_neck[:, -1] = False
    h_neck[0, :] = False
    h_neck[-1, :] = False

    def _borrow_score(py: int, px: int, lab: int) -> float:
        # Prefer filling concave stroke notches (touching >= 2 cardinal pixels of `lab`) over protruding teeth
        n4_same = 0
        if py > 0 and int(snap[py - 1, px]) == lab:
            n4_same += 1
        if py + 1 < h2 and int(snap[py + 1, px]) == lab:
            n4_same += 1
        if px > 0 and int(snap[py, px - 1]) == lab:
            n4_same += 1
        if px + 1 < w2 and int(snap[py, px + 1]) == lab:
            n4_same += 1
        return (
            0.35 * float(n4_same)
            + float(ic_2x[py, px])
            + (0.40 if bool(skel_2x[py, px]) else 0.0)
            - 0.002 * abs(float(pix_luma[py, px]) - float(face_luma[lab]))
        )

    ys_v, xs_v = np.nonzero(v_neck)
    for yy, xx in zip(ys_v.tolist(), xs_v.tolist()):
        lab = int(snap[yy, xx])
        w_ok = bool(can_borrow2[yy, xx - 1])
        e_ok = bool(can_borrow2[yy, xx + 1])
        if not (w_ok or e_ok):
            continue
        if w_ok and e_ok:
            if _borrow_score(yy, xx - 1, lab) >= _borrow_score(yy, xx + 1, lab):
                cur[yy, xx - 1] = lab
            else:
                cur[yy, xx + 1] = lab
        elif w_ok:
            cur[yy, xx - 1] = lab
        else:
            cur[yy, xx + 1] = lab
        changed = True

    ys_h, xs_h = np.nonzero(h_neck)
    for yy, xx in zip(ys_h.tolist(), xs_h.tolist()):
        lab = int(snap[yy, xx])
        n_ok = bool(can_borrow2[yy - 1, xx])
        s_ok = bool(can_borrow2[yy + 1, xx])
        if not (n_ok or s_ok):
            continue
        if n_ok and s_ok:
            if _borrow_score(yy - 1, xx, lab) >= _borrow_score(yy + 1, xx, lab):
                cur[yy - 1, xx] = lab
            else:
                cur[yy + 1, xx] = lab
        elif n_ok:
            cur[yy - 1, xx] = lab
        else:
            cur[yy + 1, xx] = lab
        changed = True

    # --- Sub-pass C: 3-Sided Concave Stroke Notch Closure ---
    # Reclaim 1-subpx bites chewed into a stroke edge (bounded on >= 3 cardinal sides by the same stroke face,
    # with strong V5 ink-center support and a wide open fill on the 4th side so acute fill V-tips stay crisp).
    snap3 = cur.copy()
    can_b3 = is_wide_fill[snap3] & (skel_2x | (ic_2x >= 0.42))
    if np.any(can_b3[1:-1, 1:-1]):
        p3 = snap3
        ctr = p3[1:-1, 1:-1]
        n3 = p3[:-2, 1:-1]
        s3 = p3[2:, 1:-1]
        w3 = p3[1:-1, :-2]
        e3 = p3[1:-1, 2:]
        nw3 = p3[:-2, :-2]
        ne3 = p3[:-2, 2:]
        sw3 = p3[2:, :-2]
        se3 = p3[2:, 2:]
        m_in = can_b3[1:-1, 1:-1]

        # Open North (W==E==S == stroke, N==NW==NE == ctr)
        m_n = m_in & (w3 == e3) & (w3 == s3) & is_stroke_face[w3] & (n3 == ctr) & (nw3 == ctr) & (ne3 == ctr)
        # Open South (W==E==N == stroke, S==SW==SE == ctr)
        m_s = m_in & (w3 == e3) & (w3 == n3) & is_stroke_face[w3] & (s3 == ctr) & (sw3 == ctr) & (se3 == ctr)
        # Open West (N==S==E == stroke, W==NW==SW == ctr)
        m_w = m_in & (n3 == s3) & (n3 == e3) & is_stroke_face[n3] & (w3 == ctr) & (nw3 == ctr) & (sw3 == ctr)
        # Open East (N==S==W == stroke, E==NE==SE == ctr)
        m_e = m_in & (n3 == s3) & (n3 == w3) & is_stroke_face[n3] & (e3 == ctr) & (ne3 == ctr) & (se3 == ctr)
        # All 4 cardinal sides == same stroke (1-px pinhole inside stroke!)
        m_4 = m_in & (n3 == s3) & (n3 == w3) & (n3 == e3) & is_stroke_face[n3]

        if np.any(m_n | m_s | m_w | m_e | m_4):
            inner = cur[1:-1, 1:-1]
            if np.any(m_n):
                inner[m_n] = w3[m_n]
            if np.any(m_s):
                inner[m_s] = w3[m_s]
            if np.any(m_w):
                inner[m_w] = n3[m_w]
            if np.any(m_e):
                inner[m_e] = n3[m_e]
            if np.any(m_4):
                inner[m_4] = n3[m_4]
            changed = True

    if not changed:
        return (cur, cur_n, np.arange(cur_n, dtype=np.int64)) if return_parent else (cur, cur_n)

    new = (sk_label(cur + 1, connectivity=1) - 1).astype(np.int32)
    n_new = int(new.max()) + 1
    parent = np.zeros(n_new, dtype=np.int64)
    parent[new.ravel()] = cur.ravel()
    return (new, n_new, parent) if return_parent else (new, n_new)


def merge_non_stroke_fills_2x(
    face_id: np.ndarray,
    n_faces: int,
    sr_clean: np.ndarray,
    bnd_2x: np.ndarray,
    ic_2x: np.ndarray | None,
    skel_2x: np.ndarray | None,
    stroke_body_2x: np.ndarray | None = None,
    *,
    jnd_base: float = 3.7,
    a_ricco: float = 18.0,
    max_rounds: int = 8,
    y_flare: float = 0.025,
    y_mesopic: float = 0.020,
) -> tuple[np.ndarray, int]:
    """Tier-specific S-CIELAB Mumford-Shah coarsening STRICTLY on non-stroke fill-to-fill edges.

    Decouples fill/gradient color count (`low` / `medium` tiers) from line extraction: every verified
    CNN stroke, thin colored outline, and dark ink network is strictly locked so lowering the color
    tier simplifies ONLY fills and smooth gradients while leaving every thin line 100% identical to `high`.
    """
    cur = face_id.copy()
    cur_n = int(n_faces)
    if cur_n < 3 or jnd_base <= 0.0:
        return cur, cur_n

    h2, w2 = cur.shape
    v4_edge = np.maximum(bnd_2x, 0.85 * ic_2x) if ic_2x is not None else bnd_2x
    rf = sr_clean.reshape(-1, 3).astype(np.float64)
    sk_u8 = skel_2x.astype(np.uint8).ravel() if skel_2x is not None else np.zeros(h2 * w2, dtype=np.uint8)
    bd_u8 = (
        stroke_body_2x.astype(np.uint8).ravel()
        if stroke_body_2x is not None
        else sk_u8
    )
    ic_flat = ic_2x.ravel().astype(np.float64) if ic_2x is not None else np.zeros(h2 * w2, dtype=np.float64)
    thr_sq = float(jnd_base) * float(jnd_base)
    sig_L2 = 0.22 * 0.22
    sig_C2 = 1.25 * 1.25

    for _ in range(max(1, int(max_rounds))):
        if cur_n < 3:
            break
        ea, eb, w_arr, bsum_arr, perim_arr = _extract_rag_and_perim(cur, v4_edge, cur_n)
        if len(ea) == 0:
            break

        fl = cur.ravel()
        areas = np.bincount(fl, minlength=cur_n).astype(np.int64)
        inv_a = 1.0 / np.maximum(areas, 1)
        sk_cnt = np.bincount(fl, weights=sk_u8, minlength=cur_n).astype(np.int64)
        bd_cnt = np.bincount(fl, weights=bd_u8, minlength=cur_n).astype(np.int64)
        ic_m = np.bincount(fl, weights=ic_flat, minlength=cur_n) * inv_a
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
        perim_f = np.maximum(perim_arr.astype(np.float64), 1.0)
        r_m = areas / perim_f

        # Strictly lock EVERY verified stroke/line/dark-ink face from fill coarsening
        is_locked = (
            ((sk_cnt >= 2) & (sk_cnt >= 0.08 * areas))
            | ((areas >= 6) & (r_m <= 1.65) & (ic_m >= 0.40))
            | ((mean_lab[:, 0] <= 30.0) & (max_rgb <= 54.0) & (r_m <= 3.0))
            | ((areas >= 6) & (bd_cnt >= 0.45 * areas) & (r_m <= 2.2))
        )
        fill_edge = (~is_locked[ea]) & (~is_locked[eb])
        if not np.any(fill_edge):
            break

        ea_f = ea[fill_edge]
        eb_f = eb[fill_edge]
        w_f = w_arr[fill_edge]
        bs_f = bsum_arr[fill_edge]
        no_line = np.zeros(cur_n, dtype=bool)
        scores = _score_edges_vec(
            ea_f, eb_f, w_f, bs_f, areas, perim_arr, mean_lab, no_line, no_line,
            alpha=0.80, sig_L2=sig_L2, sig_C2=sig_C2, rfov=2.5, a_ricco=float(a_ricco),
            along_stroke_mult=1.0,
        )
        cand = scores <= thr_sq
        if not np.any(cand):
            break

        # Disjoint parallel merge sorted by lowest S-CIELAB energy (no transitive chain drift in one round)
        c_idx = np.nonzero(cand)[0]
        c_idx = c_idx[np.argsort(scores[c_idx])]
        parent = list(range(cur_n))
        used = np.zeros(cur_n, dtype=bool)
        merged = 0
        for ci in c_idx.tolist():
            u = int(ea_f[ci])
            v = int(eb_f[ci])
            if used[u] or used[v]:
                continue
            if areas[u] < areas[v]:
                u, v = v, u
            parent[v] = u
            used[u] = True
            used[v] = True
            merged += 1

        if merged == 0:
            break
        roots = np.array(parent, dtype=np.int32)
        _, compact = np.unique(roots, return_inverse=True)
        cur = compact[cur].astype(np.int32)
        cur_n = int(compact.max()) + 1

    return cur, cur_n
