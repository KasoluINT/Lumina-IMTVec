"""Stage 2: CNN-guided ink unmixing, weak-gutter separation, sub-pixel ridge tracing, and C0 corner sharpening.

Combines G0-denoised `DecodedLineField` (neural single-peak medial ridge, ink mask, sub-pixel offset,
tangent orientation, half-width, corner/junction cues) with exact sub-pixel image cross-sections.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates
from scipy.signal import find_peaks
from skimage.morphology import skeletonize

from .bezier import chord_lengths, detect_c0_corners, unit
from .line_net import DecodedLineField


@dataclass
class TraceFragment:
    fid: int
    pts: np.ndarray            # (M, 2) sub-pixel (x, y) coordinates
    w_left: np.ndarray         # (M,) left half-width in px
    w_right: np.ndarray        # (M,) right half-width in px
    color_rgb: np.ndarray      # (3,) uint8 stroke RGB
    closed: bool = False
    end_junc: list[int] = field(default_factory=lambda: [-1, -1])  # junction ID at [start, end], -1 if free
    cap_style: str = "round"

    @property
    def arc_len(self) -> float:
        return float(chord_lengths(self.pts)[-1]) if len(self.pts) >= 2 else 0.0

    @property
    def mean_width(self) -> float:
        return float(np.median(self.w_left + self.w_right)) if len(self.w_left) else 2.0

    def outward_tangent(self, side: int) -> np.ndarray:
        """Unit vector pointing OUTWARD from endpoint `side` (`0` = start, `1` = end) into junction/space."""
        seq = self.pts if side == 0 else self.pts[::-1]
        if len(seq) < 2:
            return np.array([1.0, 0.0], dtype=float)
        s = chord_lengths(seq)
        w_end = float(self.w_left[0] + self.w_right[0]) if side == 0 else float(self.w_left[-1] + self.w_right[-1])
        look = max(1.6, min(3.2 * max(w_end, 1.0), 0.42 * max(float(s[-1]), 1e-4)))
        idx = min(len(seq) - 1, max(1, int(np.searchsorted(s, look))))
        mid = max(1, idx // 2)
        return unit(0.65 * unit(seq[0] - seq[idx]) + 0.35 * unit(seq[0] - seq[mid]))

    def end_width(self, side: int) -> float:
        w = self.w_left + self.w_right
        if len(w) <= 3:
            return float(np.median(w))
        return float(np.median(w[:3] if side == 0 else w[-3:]))


@dataclass
class TraceJunction:
    jid: int
    xy: np.ndarray                       # (2,) (x, y) center
    radius: float
    ports: list[tuple[int, int]] = field(default_factory=list)  # (frag_id, side 0|1)


def estimate_background_and_coverage(rgb: np.ndarray, field: DecodedLineField) -> tuple[np.ndarray, np.ndarray]:
    """Estimate background RGB `(3,)` and continuous sub-pixel foreground ink coverage `(H, W)` in `[0, 1]`.

    Fuses photometric contrast against the canvas ground with G0 `field.ink` & `field.ridge`, and
    cleanly separates weak inter-stroke dark/light valleys (e.g. concentric rings in AI generations).
    """
    h, w = rgb.shape[:2]
    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]], axis=0).astype(np.float32)
    bg_rgb = np.median(border, axis=0)

    diff_vec = rgb.astype(np.float32) - bg_rgb[None, None, :]
    contrast = np.linalg.norm(diff_vec, axis=2)

    # Robust foreground contrast scale from opaque stroke cores (96th percentile avoids 20% edge-underestimate!)
    cnn_fg = (field.ink >= 0.45) | (field.ridge >= 0.35)
    if np.any(cnn_fg) and np.sum(cnn_fg) >= 16:
        fg_scale = max(35.0, float(np.percentile(contrast[cnn_fg], 96)))
    else:
        fg_scale = max(35.0, float(np.percentile(contrast, 99)))

    photo_cov = np.clip(contrast / fg_scale, 0.0, 1.15)

    # Check if image has nearly clean uniform background (border std low):
    border_err = float(np.percentile(np.linalg.norm(border - bg_rgb, axis=1), 95))
    if border_err < 16.0:
        # On clean uniform-background geometry, exact normalized photometric alpha gives exact 0.50 edges!
        gate = (field.ink >= 0.06) | (field.ridge >= 0.25)
        from scipy.ndimage import label as nd_label
        strong_fg = photo_cov >= 0.65
        lbl_s, n_s = nd_label(strong_fg)
        if n_s > 0:
            areas_s = np.bincount(lbl_s.ravel())
            keep_s = areas_s >= 48
            keep_s[0] = False
            gate = gate | (cv2.dilate(keep_s[lbl_s].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
        cov = np.where(gate, np.clip(photo_cov, 0.0, 1.0), 0.0)
    else:
        # Non-uniform / partitioned / noisy background: rely primarily on G0 CNN ink + ridge
        cov = np.clip(0.75 * field.ink + 0.25 * np.clip(photo_cov, 0.0, 1.0), 0.0, 1.0)

    # Separate narrow weak valleys between closely spaced parallel strokes / concentric rings!
    valley_cut = _detect_inter_ridge_valleys(cov, photo_cov, field)
    cov = np.where(valley_cut, np.minimum(cov, 0.25), cov)
    return np.rint(bg_rgb).astype(np.uint8), cov.astype(np.float32)


def _detect_inter_ridge_valleys(
    cov: np.ndarray,
    photo_cov: np.ndarray,
    field: DecodedLineField,
) -> np.ndarray:
    """Detect 1D normal valleys squeezed between two distinct `field.ridge` peaks (concentric ring gutters)."""
    h, w = cov.shape
    nx = -field.ty
    ny = field.tx
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # Combined intensity profile: dips where EITHER photometric contrast OR CNN ink/ridge dips
    profile = cv2.GaussianBlur(0.55 * np.clip(photo_cov, 0.0, 1.0) + 0.45 * field.ink, (0, 0), 0.6)
    ridge_sm = cv2.GaussianBlur(field.ridge, (0, 0), 0.6)

    def _samp(arr: np.ndarray, d: float) -> np.ndarray:
        return cv2.remap(arr, xx + d * nx, yy + d * ny, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    # Valley center condition: local minimum along normal AND flanked on BOTH sides by strong ridges/shoulders!
    p0 = profile
    p_m1, p_p1 = _samp(profile, -1.0), _samp(profile, 1.0)
    is_local_min = (p0 <= p_m1 + 0.012) & (p0 <= p_p1 + 0.012) & (field.ridge < 0.26)

    sh_neg = np.maximum(_samp(profile, -2.0), _samp(profile, -3.4))
    sh_pos = np.maximum(_samp(profile, 2.0), _samp(profile, 3.4))
    rk_neg = np.maximum.reduce([_samp(ridge_sm, -1.8), _samp(ridge_sm, -3.0), _samp(ridge_sm, -4.5)])
    rk_pos = np.maximum.reduce([_samp(ridge_sm, 1.8), _samp(ridge_sm, 3.0), _samp(ridge_sm, 4.5)])

    prominence = np.minimum(sh_neg, sh_pos) - p0
    flanked_by_two_ridges = (rk_neg >= 0.28) & (rk_pos >= 0.28)

    pc_clip = np.clip(photo_cov, 0.0, 1.0)
    photo_prom = np.minimum(_samp(pc_clip, -2.5), _samp(pc_clip, 2.5)) - pc_clip
    valley_seed = (
        is_local_min
        & flanked_by_two_ridges
        & (prominence >= 0.12)
        & (photo_prom >= 0.05)
        & (p0 < 0.84)
        & (field.junction < 0.22)
    )
    if not np.any(valley_seed):
        return np.zeros((h, w), dtype=bool)

    # Slightly dilate 1px valley line only where profile stays below shoulder midpoint & outside junctions
    dil = cv2.dilate(valley_seed.astype(np.uint8), np.ones((3, 3), dtype=np.uint8)) > 0
    mid_thresh = 0.5 * (np.minimum(sh_neg, sh_pos) + p0) + 0.02
    return (valley_seed | (dil & (p0 <= mid_thresh) & (field.ridge < 0.20) & (field.junction < 0.22)))


def _build_skeleton_graph(skel: np.ndarray) -> dict[tuple[int, int], list[tuple[int, int]]]:
    """Build 8-connected graph with L-corner diagonal deduplication so zero 3-cycles form on pixel stairs."""
    pts = {tuple(rc) for rc in np.argwhere(skel)}
    graph: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for r, c in sorted(pts):
        nbrs = []
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nr, nc = r + dr, c + dc
                if (nr, nc) not in pts:
                    continue
                if dr != 0 and dc != 0 and ((r + dr, c) in pts or (r, c + dc) in pts):
                    continue
                nbrs.append((nr, nc))
        graph[(r, c)] = nbrs
    return graph


def _prune_short_spurs(
    graph: dict[tuple[int, int], list[tuple[int, int]]],
    dist_map: np.ndarray,
) -> None:
    """Iteratively prune short cap/miter skeleton spurs (`length <= 1.25 * root_radius + 1.5`) off branch nodes."""
    changed = True
    while changed:
        changed = False
        deg1 = [node for node, nbrs in list(graph.items()) if len(nbrs) == 1]
        for tip in deg1:
            if tip not in graph or len(graph[tip]) != 1:
                continue
            chain = [tip]
            curr = graph[tip][0]
            prev = tip
            arc = math.hypot(curr[0] - prev[0], curr[1] - prev[1])
            while curr in graph and len(graph[curr]) == 2:
                n0, n1 = graph[curr]
                nxt = n1 if n0 == prev else n0
                arc += math.hypot(nxt[0] - curr[0], nxt[1] - curr[1])
                chain.append(curr)
                prev, curr = curr, nxt
            # Only prune if anchored at a degree >= 3 branch node! Never delete an isolated free stroke!
            if curr in graph and len(graph[curr]) >= 3:
                root_r = float(dist_map[curr[0], curr[1]])
                tip_r = float(dist_map[tip[0], tip[1]])
                is_short_cap_ear = arc <= max(2.2, 1.40 * root_r + 1.2)
                # Scale-invariant tapered outer miter spike at acute/90-deg polygon/star corners
                is_miter_corner_ear = (arc <= 3.65 * root_r + 2.5) and (tip_r <= max(2.2, 0.58 * root_r))
                if is_short_cap_ear or is_miter_corner_ear:
                    for dead in chain:
                        for nb in list(graph.get(dead, ())):
                            if nb in graph and dead in graph[nb]:
                                graph[nb].remove(dead)
                        graph.pop(dead, None)
                    changed = True


def _sample_color_along_spine(rgb: np.ndarray, bg_rgb: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Sample representative solid stroke RGB along interior centerline stations."""
    h, w = rgb.shape[:2]
    xs = np.clip(np.rint(pts[:, 0] - 0.5).astype(int), 0, w - 1)
    ys = np.clip(np.rint(pts[:, 1] - 0.5).astype(int), 0, h - 1)
    samples = rgb[ys, xs].astype(np.float32)
    if len(samples) >= 6:
        samples = samples[len(samples) // 6 : len(samples) - len(samples) // 6]
    contrasts = np.linalg.norm(samples - bg_rgb.astype(np.float32), axis=1)
    top = samples[contrasts >= np.quantile(contrasts, 0.45)]
    return np.rint(np.median(top if len(top) else samples, axis=0)).astype(np.uint8)


def _refine_centerline_and_widths(
    raw_xy: np.ndarray,
    cov: np.ndarray,
    field: DecodedLineField,
    closed: bool,
    free_start: bool,
    free_end: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Sub-pixel normal cross-section recentering, width profile measurement, cap extension, and C0 sharpening."""
    h, w = cov.shape
    pts = raw_xy.copy()
    if len(pts) < 3:
        hw = np.full(len(pts), 1.5, dtype=float)
        return pts, hw, hw.copy(), "round"

    # 1. Remove pixel staircase via light endpoint-locked smoothing before tangent estimation
    for _ in range(3):
        nxt = pts.copy()
        if closed:
            p_prev = np.roll(pts[:-1], 1, axis=0)
            p_next = np.roll(pts[:-1], -1, axis=0)
            nxt[:-1] = 0.25 * p_prev + 0.50 * pts[:-1] + 0.25 * p_next
            nxt[-1] = nxt[0]
        else:
            nxt[1:-1] = 0.25 * pts[:-2] + 0.50 * pts[1:-1] + 0.25 * pts[2:]
        pts = nxt

    # Resample uniformly at ~0.75 px spacing
    s_cum = chord_lengths(pts)
    total_len = float(s_cum[-1])
    if total_len < 1.0:
        hw = np.full(len(pts), 1.0, dtype=float)
        return pts, hw, hw.copy(), "round"

    n_samp = max(4, int(math.ceil(total_len / 0.75)) + 1)
    s_uni = np.linspace(0.0, total_len, n_samp)
    pts = np.column_stack([np.interp(s_uni, s_cum, pts[:, 0]), np.interp(s_uni, s_cum, pts[:, 1])])
    if closed:
        pts[-1] = pts[0]

    # 2. Sub-pixel 1D normal cross-section edge finding on `cov` (exact 0.50 anti-aliased contour!)
    m = len(pts)
    dl_raw = np.zeros(m, dtype=float)
    dr_raw = np.zeros(m, dtype=float)
    est_hws = np.zeros(m, dtype=float)
    nrms = np.zeros((m, 2), dtype=float)

    # Estimate local tangent using +-3 station secant
    win = min(4, max(1, m // 6))
    for i in range(m):
        if closed:
            p_a = pts[(i - win) % (m - 1)]
            p_b = pts[(i + win) % (m - 1)]
        else:
            p_a = pts[max(0, i - win)]
            p_b = pts[min(m - 1, i + win)]
        tan = unit(p_b - p_a)
        nrm = np.array([-tan[1], tan[0]], dtype=float)  # left normal
        nrms[i] = nrm

        # Probe half-width along +nrm and -nrm up to max(6, 2.2 * cnn_hw)
        px, py = float(pts[i, 0]), float(pts[i, 1])
        ix, iy = int(np.clip(round(px - 0.5), 0, w - 1)), int(np.clip(round(py - 0.5), 0, h - 1))
        cnn_hw = max(0.8, float(field.half_width[iy, ix]))
        est_hw = max(3.5, cnn_hw * 1.8 + 2.5)
        est_hws[i] = cnn_hw
        max_reach = min(26.0, est_hw)
        n_steps = int(math.ceil(max_reach / 0.25)) + 1
        ds = np.linspace(0.0, max_reach, n_steps)

        def _half_edge(sign: float) -> float:
            xs = px + sign * ds * nrm[0] - 0.5
            ys = py + sign * ds * nrm[1] - 0.5
            vals = map_coordinates(cov, [ys, xs], order=1, mode="nearest")
            below = np.flatnonzero(vals < 0.50)
            if len(below) == 0:
                return float(ds[-1])
            k = int(below[0])
            if k == 0:
                return 0.25
            v0, v1 = float(vals[k - 1]), float(vals[k])
            frac = (v0 - 0.50) / max(v0 - v1, 1e-6)
            return float(ds[k - 1] + frac * (ds[k] - ds[k - 1]))

        dl_raw[i] = _half_edge(+1.0)
        dr_raw[i] = _half_edge(-1.0)

    full_all = dl_raw + dr_raw
    core_slice = full_all[m // 5 : max(m // 5 + 1, m - m // 5)] if m >= 8 else full_all
    cnn_w_med = 2.0 * float(np.median(est_hws)) if len(est_hws) else 3.0
    # Clamp `ref_w` if short bridge fragment sits entirely inside crossing plates!
    ref_w = min(float(np.median(core_slice)) if len(core_slice) else cnn_w_med, max(3.0, 2.2 * cnn_w_med + 1.5))

    w_left = np.zeros(m, dtype=float)
    w_right = np.zeros(m, dtype=float)
    valid_w = np.zeros(m, dtype=bool)
    new_pts = pts.copy()

    for i in range(m):
        dl, dr, cnn_hw_i = float(dl_raw[i]), float(dr_raw[i]), float(est_hws[i])
        est_hw = max(3.5, cnn_hw_i * 1.8 + 2.5)
        full_w = dl + dr
        shift = 0.5 * (dl - dr)
        # Standard interior recentering + close-to-junction recentering wherever cross-section cleared branch merge!
        start_guard_std = (0.75 * full_w) if free_start else (1.85 * full_w + 2.0)
        end_guard_std = (0.75 * full_w) if free_end else (1.85 * full_w + 2.0)
        in_std = closed or (s_uni[i] > start_guard_std and total_len - s_uni[i] > end_guard_std)

        near_guard_s = (0.75 * ref_w) if free_start else (0.90 * ref_w)
        near_guard_e = (0.75 * ref_w) if free_end else (0.90 * ref_w)
        clean_near_junc = (
            (s_uni[i] > near_guard_s and total_len - s_uni[i] > near_guard_e)
            and (0.55 * ref_w <= full_w <= 1.24 * ref_w + 0.75)
        )
        if 0.6 <= full_w <= 2.2 * est_hw and abs(shift) <= 0.45 * full_w + 0.8 and (in_std or clean_near_junc):
            new_pts[i] = pts[i] + shift * nrms[i]
            w_left[i] = 0.5 * full_w
            w_right[i] = 0.5 * full_w
            valid_w[i] = True
            continue
        # Junction / blocked cross-section fallback: never leak crossing-arm ray length (`dl=26px`) into stroke width!
        fb_hw = min(cnn_hw_i, max(0.5, min(dl, dr))) if max(dl, dr) > 1.8 * cnn_hw_i + 1.0 else min(0.5 * full_w, 1.35 * cnn_hw_i + 0.5)
        w_left[i] = fb_hw
        w_right[i] = fb_hw

    if closed:
        new_pts[-1] = new_pts[0]

    # Interpolate junction-adjacent / blocked stations cleanly from valid ribbon cross-sections when available!
    if np.any(valid_w) and not np.all(valid_w):
        good_idx = np.flatnonzero(valid_w)
        bad_idx = np.flatnonzero(~valid_w)
        w_left[bad_idx] = np.interp(bad_idx, good_idx, w_left[good_idx])
        w_right[bad_idx] = np.interp(bad_idx, good_idx, w_right[good_idx])

    med_hw = float(np.median(0.5 * (w_left + w_right)))
    bad_w = (w_left + w_right) > 3.2 * max(med_hw, 1.5)
    if np.any(bad_w) and not np.all(bad_w):
        good_idx = np.flatnonzero(~bad_w)
        w_left[bad_w] = np.interp(np.flatnonzero(bad_w), good_idx, w_left[good_idx])
        w_right[bad_w] = np.interp(np.flatnonzero(bad_w), good_idx, w_right[good_idx])

    # Light smoothing of recentered points EXCEPT near sharp turns!
    corners_pre = set(detect_c0_corners(new_pts, closed=closed, min_turn_deg=26.0, arm_px=max(3.5, 1.8 * med_hw)))
    for _ in range(2):
        sm = new_pts.copy()
        for i in range(0 if closed else 1, (m - 1) if closed else (m - 1)):
            if any(abs(i - c) <= 2 for c in corners_pre):
                continue
            prv = (i - 1) % (m - 1) if closed else i - 1
            nxt = (i + 1) % (m - 1) if closed else i + 1
            sm[i] = 0.25 * new_pts[prv] + 0.50 * new_pts[i] + 0.25 * new_pts[nxt]
        if closed:
            sm[-1] = sm[0]
        new_pts = sm

    # 3. Sharp C0 corner apex restoration + width re-alignment (eliminates corner diagonal width inflation!)
    if corners_pre:
        # Mask out corner-adjacent width spikes (`+- 2.2 * med_hw` around each C0 corner) before sharpening!
        c_spike = np.zeros(m, dtype=bool)
        rad_idx = max(2, int(math.ceil(2.2 * max(med_hw, 1.5) / 0.75)))
        for ci in corners_pre:
            for d_i in range(-rad_idx, rad_idx + 1):
                if closed:
                    c_spike[(ci + d_i) % m] = True
                elif 0 <= ci + d_i < m:
                    c_spike[ci + d_i] = True
        if np.any(~c_spike) and np.any(c_spike):
            valid_i = np.flatnonzero(~c_spike)
            w_left[c_spike] = np.interp(np.flatnonzero(c_spike), valid_i, w_left[valid_i])
            w_right[c_spike] = np.interp(np.flatnonzero(c_spike), valid_i, w_right[valid_i])

    old_s_norm = chord_lengths(new_pts)
    old_s_norm = old_s_norm / max(float(old_s_norm[-1]), 1e-6)
    new_pts = _sharpen_c0_corners(new_pts, med_hw * 2.0, cov, closed=closed)
    new_s_norm = chord_lengths(new_pts)
    new_s_norm = new_s_norm / max(float(new_s_norm[-1]), 1e-6)
    w_left = np.interp(new_s_norm, old_s_norm, w_left)
    w_right = np.interp(new_s_norm, old_s_norm, w_right)

    # 4. Free endpoint cap extension (skeleton stops ~half_width inside cap; extend to true round/butt cap!)
    cap_style = "round"
    if not closed:
        new_pts, w_left, w_right, cap_style = _extend_free_endpoints(
            new_pts, w_left, w_right, cov, free_start=free_start, free_end=free_end
        )

    # Smooth width profile gently so Bézier offset envelopes are sleek
    if len(w_left) >= 5:
        k_sm = np.array([0.2, 0.6, 0.2], dtype=float)
        wl_s = np.convolve(np.pad(w_left, 1, mode="edge"), k_sm, mode="valid")
        wr_s = np.convolve(np.pad(w_right, 1, mode="edge"), k_sm, mode="valid")
        w_left, w_right = wl_s, wr_s

    return new_pts, w_left, w_right, cap_style


def _sharpen_c0_corners(pts: np.ndarray, width: float, cov: np.ndarray, closed: bool) -> np.ndarray:
    """Intersect incoming & outgoing straight/tangent arms at detected C0 corners so vertices are razor-sharp."""
    h, w = cov.shape
    work = pts[:-1].copy() if closed else pts.copy()
    n = len(work)
    if n < 10:
        return pts
    arm = max(3.5, 1.8 * width)
    corners = detect_c0_corners(work, closed=closed, min_turn_deg=26.0, arm_px=arm)
    if not corners:
        return pts

    if closed:
        ext = np.vstack([work, work, work])
        s_ext = chord_lengths(ext)
        off = n
    else:
        ext = work
        s_ext = chord_lengths(ext)
        off = 0

    def _at(st: float) -> np.ndarray:
        return np.array([np.interp(st, s_ext, ext[:, 0]), np.interp(st, s_ext, ext[:, 1])], dtype=float)

    # Process corners from back to front (or reconstruct clean vertex blocks)
    c_sorted = sorted(corners)
    blocks = []
    refined_corners: dict[int, tuple[int, int, np.ndarray]] = {}
    total_perim = float(s_ext[off + n] - s_ext[off]) if closed else float(s_ext[-1])
    for idx_k, ci in enumerate(c_sorted):
        sc = float(s_ext[off + ci])
        # Compute distance to neighboring corners so tangent sampling never crosses into adjacent teeth!
        if closed and len(c_sorted) >= 2:
            sc_prev = float(s_ext[off + c_sorted[idx_k - 1]])
            if idx_k == 0:
                sc_prev -= total_perim
            sc_next = float(s_ext[off + c_sorted[(idx_k + 1) % len(c_sorted)]])
            if idx_k + 1 == len(c_sorted):
                sc_next += total_perim
            arm_in, arm_out = sc - sc_prev, sc_next - sc
        elif not closed:
            sc_prev = float(s_ext[c_sorted[idx_k - 1]]) if idx_k > 0 else 0.0
            sc_next = float(s_ext[c_sorted[idx_k + 1]]) if idx_k + 1 < len(c_sorted) else float(s_ext[-1])
            arm_in, arm_out = sc - sc_prev, sc_next - sc
        else:
            arm_in = arm_out = total_perim * 0.5

        # Sample well clear of acute 36-deg corner merge zones (~2.15 * width) using 9-point PCA line fit!
        d_lo_in = min(0.30 * arm_in, max(2.2, 2.15 * width))
        d_hi_in = min(0.75 * arm_in, max(4.8, 4.40 * width))
        d_lo_out = min(0.30 * arm_out, max(2.2, 2.15 * width))
        d_hi_out = min(0.75 * arm_out, max(4.8, 4.40 * width))
        if d_hi_in <= d_lo_in + 1.0 or d_hi_out <= d_lo_out + 1.0:
            continue
        if not closed and (sc < d_hi_in or (s_ext[-1] - sc) < d_hi_out):
            continue
        pts_in = np.array([_at(st) for st in np.linspace(sc - d_hi_in, sc - d_lo_in, 9)], dtype=float)
        pts_out = np.array([_at(st) for st in np.linspace(sc + d_lo_out, sc + d_hi_out, 9)], dtype=float)
        p_in = pts_in.mean(axis=0)
        p_out = pts_out.mean(axis=0)
        _, _, vt_in = np.linalg.svd(pts_in - p_in, full_matrices=False)
        _, _, vt_out = np.linalg.svd(pts_out - p_out, full_matrices=False)
        u1 = unit(vt_in[0])
        if float(u1 @ (pts_in[-1] - pts_in[0])) < 0.0:
            u1 = -u1
        u2 = unit(vt_out[0])
        if float(u2 @ (pts_out[0] - pts_out[-1])) < 0.0:
            u2 = -u2
        mat = np.column_stack([u1, -u2])
        det = float(np.linalg.det(mat))
        if abs(det) < 0.16:
            continue
        t_sol = np.linalg.solve(mat, p_out - p_in)
        apex = p_in + t_sol[0] * u1
        if float(np.hypot(*(apex - work[ci]))) > 2.65 * max(width, 2.0):
            continue
        ax_i, ay_i = int(np.clip(round(apex[0] - 0.5), 0, w - 1)), int(np.clip(round(apex[1] - 0.5), 0, h - 1))
        if float(cov[ay_i, ax_i]) < 0.35:
            continue
        idx_lo = int(np.searchsorted(s_ext, sc - d_lo_in)) - off
        idx_hi = int(np.searchsorted(s_ext, sc + d_lo_out)) - off
        refined_corners[ci] = (idx_lo, idx_hi, apex)

    if not refined_corners:
        return pts

    def _snap_straight_mid(pa: np.ndarray, mid_xy: np.ndarray, pb: np.ndarray) -> np.ndarray:
        """Project corner-adjacent jitter onto exact straight chord when interior span is collinear."""
        if len(mid_xy) == 0:
            return mid_xy
        chord = pb - pa
        clen = float(np.hypot(chord[0], chord[1]))
        if clen < 1.0:
            return mid_xy
        u_ch = chord / clen
        perp_d = np.abs((mid_xy[:, 0] - pa[0]) * (-u_ch[1]) + (mid_xy[:, 1] - pa[1]) * u_ch[0])
        if float(np.median(perp_d)) <= 0.40 and float(np.max(perp_d)) <= 1.35:
            t_proj = np.clip(((mid_xy - pa) @ u_ch) / clen, 0.02, 0.98)
            t_proj = np.sort(t_proj)
            return pa[None, :] + t_proj[:, None] * chord[None, :]
        return mid_xy

    if not closed:
        out_pts = []
        cursor = 0
        prev_apex: np.ndarray | None = None
        for ci in c_sorted:
            if ci not in refined_corners:
                continue
            lo, hi, apex = refined_corners[ci]
            lo = max(cursor, min(lo, ci))
            hi = max(ci, min(hi, n - 1))
            seg_mid = work[cursor : lo + 1]
            if prev_apex is not None and len(seg_mid) > 0:
                seg_mid = _snap_straight_mid(prev_apex, seg_mid, apex)
            if len(seg_mid) > 0:
                out_pts.append(seg_mid)
            out_pts.append(apex[None, :])
            prev_apex = apex
            cursor = hi
        tail = work[cursor:]
        if prev_apex is not None and len(tail) > 1:
            tail_mid = _snap_straight_mid(prev_apex, tail[:-1], tail[-1])
            out_pts.append(np.vstack([tail_mid, tail[-1:]]))
        else:
            out_pts.append(tail)
        return np.vstack(out_pts)

    # Closed loop corner replacement: roll first refined corner to index 0 for clean wrap-around!
    first_c = next(ci for ci in c_sorted if ci in refined_corners)
    rolled = np.roll(work, -first_c, axis=0)
    rel_cs = sorted((ci - first_c) % n for ci in refined_corners)
    s_roll = chord_lengths(np.vstack([rolled, rolled[0]]))
    trim = max(2.0, 1.72 * width)
    apices = [refined_corners[(rc + first_c) % n][2] for rc in rel_cs]

    cyc_pts = []
    for k_idx, rc in enumerate(rel_cs):
        rc_next = rel_cs[(k_idx + 1) % len(rel_cs)]
        s_a = s_roll[rc]
        s_b = s_roll[rc_next] if rc_next > rc else s_roll[-1] + s_roll[rc_next]
        apex_a = apices[k_idx]
        apex_b = apices[(k_idx + 1) % len(rel_cs)]
        cyc_pts.append(apex_a[None, :])
        local_trim = min(trim, 0.38 * (s_b - s_a))
        if s_b - s_a > 2.2 * local_trim:
            n_mid = max(2, int(math.ceil((s_b - s_a - 2.0 * local_trim) / 0.75)))
            s_mids = np.linspace(s_a + local_trim, s_b - local_trim, n_mid) % s_roll[-1]
            mid_xy = np.column_stack([
                np.interp(s_mids, s_roll, np.r_[rolled[:, 0], rolled[0, 0]]),
                np.interp(s_mids, s_roll, np.r_[rolled[:, 1], rolled[0, 1]]),
            ])
            mid_xy = _snap_straight_mid(apex_a, mid_xy, apex_b)
            cyc_pts.append(mid_xy)
    cyc_pts.append(apices[0][None, :])
    return np.vstack(cyc_pts)


def _extend_free_endpoints(
    pts: np.ndarray,
    w_left: np.ndarray,
    w_right: np.ndarray,
    cov: np.ndarray,
    free_start: bool,
    free_end: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Extend open skeleton terminals along stable interior tangent to true cap position & detect round vs butt cap."""
    s = chord_lengths(pts)
    if s[-1] < 3.0:
        return pts, w_left, w_right, "round"

    cap_votes = []
    for is_start, active in ((True, free_start), (False, free_end)):
        if not active:
            continue
        seq = pts if is_start else pts[::-1]
        wl = w_left if is_start else w_left[::-1]
        wr = w_right if is_start else w_right[::-1]
        d_cum = chord_lengths(seq)
        hw_ref = float(np.median(0.5 * (wl[: min(8, len(wl))] + wr[: min(8, len(wr))])))
        # Sample `i_in` strictly inside recentered interior, and `i_deep` >= 18px deep so straight tapers never overfit!
        d_target_in = max(2.0, 1.75 * hw_ref)
        d_target_deep = min(0.48 * float(d_cum[-1]), max(18.0, 4.50 * hw_ref))
        i_in = min(len(seq) - 1, max(1, int(np.searchsorted(d_cum, d_target_in))))
        i_deep = min(len(seq) - 1, max(i_in + 1, int(np.searchsorted(d_cum, max(d_target_in + 3.0, d_target_deep)))))
        if i_in >= len(seq) or i_deep >= len(seq) or i_in == i_deep:
            continue

        seg_tan = seq[i_in : i_deep + 1]
        u_fit = d_cum[i_in : i_deep + 1] - d_cum[i_in]
        quad_acc = np.zeros(2, dtype=float)
        if len(u_fit) >= 8 and float(u_fit[-1]) >= 10.0:
            lx_p = np.polyfit(u_fit, seg_tan[:, 0], 1)
            ly_p = np.polyfit(u_fit, seg_tan[:, 1], 1)
            lin_err = np.hypot(seg_tan[:, 0] - np.polyval(lx_p, u_fit), seg_tan[:, 1] - np.polyval(ly_p, u_fit))
            rmse_lin = float(np.sqrt(np.mean(lin_err ** 2)))
            px_p = np.polyfit(u_fit, seg_tan[:, 0], 2)
            py_p = np.polyfit(u_fit, seg_tan[:, 1], 2)
            quad_err = np.hypot(seg_tan[:, 0] - np.polyval(px_p, u_fit), seg_tan[:, 1] - np.polyval(py_p, u_fit))
            rmse_quad = float(np.sqrt(np.mean(quad_err ** 2)))
            if rmse_lin >= 0.035 and rmse_quad <= 0.70 * rmse_lin:
                out_dir = unit(np.array([-px_p[1], -py_p[1]], dtype=float))
                if float(out_dir @ (seq[i_in] - seq[i_deep])) < 0.2:
                    out_dir = unit(np.array([-lx_p[0], -ly_p[0]], dtype=float))
                else:
                    a_vec = 2.0 * np.array([px_p[0], py_p[0]], dtype=float)
                    a_perp = a_vec - float(a_vec @ out_dir) * out_dir
                    max_k = 1.0 / max(28.0, 5.0 * hw_ref)
                    k_mag = float(np.hypot(a_perp[0], a_perp[1]))
                    if k_mag > max_k:
                        a_perp = a_perp * (max_k / k_mag)
                    quad_acc = a_perp
            else:
                out_dir = unit(np.array([-lx_p[0], -ly_p[0]], dtype=float))
                if float(out_dir @ (seq[i_in] - seq[i_deep])) < 0.0:
                    out_dir = -out_dir
        elif len(seg_tan) >= 4:
            _, _, vt_t = np.linalg.svd(seg_tan - seg_tan.mean(axis=0), full_matrices=False)
            out_dir = unit(vt_t[0])
            if float(out_dir @ (seq[i_in] - seq[i_deep])) < 0.0:
                out_dir = -out_dir
        else:
            out_dir = unit(seq[i_in] - seq[i_deep])

        nrm = np.array([-out_dir[1], out_dir[0]], dtype=float)
        hw_in = 0.5 * float(wl[i_in] + wr[i_in])
        hw_deep = 0.5 * float(wl[i_deep] + wr[i_deep])

        def _cap_curve(s_arr: np.ndarray) -> np.ndarray:
            return (
                seq[i_in][None, :]
                + s_arr[:, None] * out_dir[None, :]
                + 0.5 * (s_arr[:, None] ** 2) * quad_acc[None, :]
            )

        # March forward from `0.30 * hw_in` along curved trajectory to find exact 0.50 coverage boundary
        ds = np.linspace(max(0.25, 0.30 * hw_in), max(6.5, 4.2 * hw_in), 81)
        c_pts = _cap_curve(ds)
        vals = map_coordinates(cov, [c_pts[:, 1] - 0.5, c_pts[:, 0] - 0.5], order=1, mode="nearest")
        below = np.flatnonzero(vals < 0.50)
        if len(below) == 0 or below[0] == 0:
            continue
        k = int(below[0])
        frac = (float(vals[k - 1]) - 0.50) / max(float(vals[k - 1] - vals[k]), 1e-6)
        dist_edge = float(ds[k - 1] + frac * (ds[k] - ds[k - 1]))

        # Extrapolate terminal half-width along taper slope so variable-width tips land within < 0.25 px!
        d_step = max(float(d_cum[i_deep] - d_cum[i_in]), 1.0)
        slope_hw = (hw_in - hw_deep) / d_step
        hw_tip = float(np.clip(hw_in + slope_hw * max(0.0, dist_edge - 0.7 * hw_in), 0.35 * hw_in, 1.55 * hw_in))

        # Distinguish flat butt cap vs round cap: measure transverse width just `0.22 * hw_tip` inside `dist_edge`!
        s_probe = max(0.0, dist_edge - max(0.35, 0.22 * hw_tip))
        probe_pt = _cap_curve(np.array([s_probe]))[0]
        tan_probe = unit(out_dir + s_probe * quad_acc)
        nrm_probe = np.array([-tan_probe[1], tan_probe[0]], dtype=float)
        ts = np.linspace(-1.3 * hw_in, 1.3 * hw_in, 27)
        txs = probe_pt[0] + ts * nrm_probe[0] - 0.5
        tys = probe_pt[1] + ts * nrm_probe[1] - 0.5
        t_vals = map_coordinates(cov, [tys, txs], order=1, mode="nearest")
        trans_w = float(np.sum(t_vals >= 0.48)) * (2.6 * hw_in / 26.0)
        is_butt = trans_w >= 1.55 * hw_tip
        cap_votes.append("butt" if is_butt else "round")

        retract = 0.0 if is_butt else hw_tip
        d_ext = max(0.0, dist_edge - retract)
        if d_ext > 1.2 and float(np.hypot(quad_acc[0], quad_acc[1])) > 1e-5:
            s_ext_pts = np.linspace(d_ext, 0.0, 4, endpoint=False)
            ext_xy = _cap_curve(s_ext_pts)
            ext_hw = np.linspace(hw_tip, hw_in, 4, endpoint=False)
        else:
            ext_xy = _cap_curve(np.array([d_ext]))
            ext_hw = np.array([hw_tip])

        # Replace points ahead of `i_in` cleanly
        new_seq = np.vstack([ext_xy, seq[i_in:]])
        new_wl = np.r_[ext_hw, wl[i_in:]]
        new_wr = np.r_[ext_hw, wr[i_in:]]
        if is_start:
            pts, w_left, w_right = new_seq, new_wl, new_wr
        else:
            pts, w_left, w_right = new_seq[::-1], new_wl[::-1], new_wr[::-1]

    cap_final = "butt" if (cap_votes and cap_votes.count("butt") > cap_votes.count("round")) else "round"
    return pts, w_left, w_right, cap_final


def extract_trace_graph(
    rgb: np.ndarray,
    field: DecodedLineField,
) -> tuple[np.ndarray, np.ndarray, list[TraceFragment], list[TraceJunction]]:
    """Extract sub-pixel `TraceFragment`s and `TraceJunction`s from `(rgb, field)`."""
    bg_rgb, cov = estimate_background_and_coverage(rgb, field)
    fg_mask = cov >= 0.48
    if not np.any(fg_mask):
        return bg_rgb, cov, [], []

    # Clean <= 8 px micro-pinholes unconditionally, plus 9..64 px tile-seam bubbles inside >=90% solid opaque ink!
    from scipy.ndimage import label as nd_label
    inv_lbl, n_inv = nd_label(~fg_mask)
    if n_inv > 0:
        inv_areas = np.bincount(inv_lbl.ravel())
        raw_contrast = np.linalg.norm(rgb.astype(np.float32) - bg_rgb.astype(np.float32)[None, None, :], axis=2)
        fg_c_ref = max(35.0, float(np.percentile(raw_contrast[fg_mask], 95)))
        hole_c_sum = np.bincount(inv_lbl.ravel(), weights=raw_contrast.ravel())
        hole_c_mean = hole_c_sum / np.maximum(inv_areas, 1)
        tiny_holes = (inv_areas <= 8) | ((inv_areas <= 64) & (hole_c_mean >= 0.90 * fg_c_ref))
        tiny_holes[0] = False
        for b_id in np.unique(np.concatenate([inv_lbl[0], inv_lbl[-1], inv_lbl[:, 0], inv_lbl[:, -1]])):
            tiny_holes[b_id] = False
        hole_fill = tiny_holes[inv_lbl]
        fg_mask = fg_mask | hole_fill
        cov = np.where(hole_fill, np.maximum(cov, 0.88), cov)

    fg_lbl, n_fg = nd_label(fg_mask, structure=np.ones((3, 3), dtype=bool))
    if n_fg > 0:
        fg_areas = np.bincount(fg_lbl.ravel())
        keep_fg = fg_areas >= 8
        keep_fg[0] = False
        fg_mask = keep_fg[fg_lbl]
    if not np.any(fg_mask):
        return bg_rgb, cov, [], []

    dist_map = distance_transform_edt(fg_mask).astype(np.float32)
    skel = skeletonize(fg_mask)
    graph = _build_skeleton_graph(skel)
    _prune_short_spurs(graph, dist_map)

    # Identify connected components of degree >= 3 skeleton pixels as raw junction clusters
    deg3_nodes = {node for node, nbrs in graph.items() if len(nbrs) >= 3}
    visited_j: set[tuple[int, int]] = set()
    junctions: list[TraceJunction] = []
    pixel_to_jid: dict[tuple[int, int], int] = {}

    for seed in sorted(deg3_nodes):
        if seed in visited_j:
            continue
        comp = []
        stack = [seed]
        visited_j.add(seed)
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in graph[u]:
                if v in deg3_nodes and v not in visited_j:
                    visited_j.add(v)
                    stack.append(v)
        rc_arr = np.asarray(comp, dtype=float)
        xy = rc_arr[:, ::-1].mean(axis=0) + 0.5
        rad = float(np.max([dist_map[r, c] for r, c in comp]))
        jid = len(junctions)
        junctions.append(TraceJunction(jid=jid, xy=xy, radius=max(1.2, rad)))
        for p in comp:
            pixel_to_jid[p] = jid

    # Walk all degree-2 chains between endpoints / junctions + pure closed loops
    visited_edges: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    for p, jid in pixel_to_jid.items():
        for nb in graph[p]:
            if nb in pixel_to_jid and pixel_to_jid[nb] == jid:
                visited_edges.add((min(p, nb), max(p, nb)))

    fragments: list[TraceFragment] = []

    def _emit_chain(chain: list[tuple[int, int]], closed: bool) -> None:
        if len(chain) < 2:
            return
        raw_xy = np.asarray(chain, dtype=float)[:, ::-1] + 0.5
        arc = float(chord_lengths(raw_xy)[-1])
        j_start = pixel_to_jid.get(chain[0], -1) if not closed else -1
        j_end = pixel_to_jid.get(chain[-1], -1) if not closed else -1
        if arc < 1.8 and not (j_start >= 0 and j_end >= 0 and j_start != j_end):
            return
        pts, wl, wr, cap = _refine_centerline_and_widths(
            raw_xy, cov, field, closed=closed, free_start=(j_start < 0), free_end=(j_end < 0)
        )
        col = _sample_color_along_spine(rgb, bg_rgb, pts)
        fid = len(fragments)
        frag = TraceFragment(
            fid=fid,
            pts=pts,
            w_left=wl,
            w_right=wr,
            color_rgb=col,
            closed=closed,
            end_junc=[j_start, j_end],
            cap_style=cap,
        )
        fragments.append(frag)
        if not closed:
            if j_start >= 0:
                junctions[j_start].ports.append((fid, 0))
            if j_end >= 0:
                junctions[j_end].ports.append((fid, 1))

    # 1. Chains starting at non-degree-2 nodes (endpoints & junctions)
    non_deg2 = [node for node, nbrs in sorted(graph.items()) if len(nbrs) != 2]
    for start in non_deg2:
        for nb in graph[start]:
            ek = (min(start, nb), max(start, nb))
            if ek in visited_edges:
                continue
            visited_edges.add(ek)
            chain = [start, nb]
            prev, curr = start, nb
            while curr not in pixel_to_jid and len(graph[curr]) == 2 and curr != start:
                n0, n1 = graph[curr]
                nxt = n1 if n0 == prev else n0
                ek2 = (min(curr, nxt), max(curr, nxt))
                if ek2 in visited_edges:
                    break
                visited_edges.add(ek2)
                chain.append(nxt)
                prev, curr = curr, nxt
            _emit_chain(chain, closed=(chain[0] == chain[-1] and chain[0] not in pixel_to_jid))

    # 2. Pure closed degree-2 loops (isolated circles, ellipses, polygons, stars!)
    for start, nbrs in sorted(graph.items()):
        if len(nbrs) != 2:
            continue
        nb = nbrs[0]
        ek = (min(start, nb), max(start, nb))
        if ek in visited_edges:
            continue
        visited_edges.add(ek)
        chain = [start, nb]
        prev, curr = start, nb
        while curr != start and len(graph[curr]) == 2:
            n0, n1 = graph[curr]
            nxt = n1 if n0 == prev else n0
            ek2 = (min(curr, nxt), max(curr, nxt))
            if ek2 in visited_edges:
                if nxt == start:
                    chain.append(start)
                break
            visited_edges.add(ek2)
            chain.append(nxt)
            prev, curr = curr, nxt
        if chain[-1] != chain[0]:
            chain.append(chain[0])
        _emit_chain(chain, closed=True)

    return bg_rgb, cov, fragments, junctions
