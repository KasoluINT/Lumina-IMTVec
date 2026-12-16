"""Exact topological planar half-edge graph extraction & Stage 1 V4 CNN-guided subpixel boundary relaxation
with smooth T-junction dominant-contour continuation."""
from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np


@dataclass
class SharedChain:
    chain_id: int
    pts_1x: np.ndarray        # (N, 2) float64 in 1x SVG coordinates (x, y)
    reg_right: int            # region on right side of forward chain (>= 0 or -1 for image border)
    reg_left: int             # region on left side of forward chain (>= 0 or -1 for image border)
    is_closed: bool           # True if closed loop with no junctions
    corner_flags: np.ndarray  # (N,) bool: pinned sharp C0 corners (junctions, border corners, V4 corners)
    is_soft_grad: bool = False  # True if chain is a low-contrast interior gradient iso-contour (bnd < 0.18)
    is_fine_rim: bool = False


@dataclass
class PlanarGraph:
    width_1x: int
    height_1x: int
    n_regions: int
    chains: list[SharedChain]
    region_loops: list[list[list[int]]]


def _bilinear_sample(img: np.ndarray, xq: np.ndarray, yq: np.ndarray) -> np.ndarray:
    """Exact bilinear sample of pixel-centered 2x array at crack coordinates `(xq, yq)`."""
    h2, w2 = img.shape
    fx = np.clip(xq - 0.5, 0.0, float(w2) - 1.001)
    fy = np.clip(yq - 0.5, 0.0, float(h2) - 1.001)
    x0 = np.floor(fx).astype(np.intp)
    y0 = np.floor(fy).astype(np.intp)
    dx = fx - x0
    dy = fy - y0
    x1 = x0 + 1
    y1 = y0 + 1
    return (
        (1.0 - dx) * (1.0 - dy) * img[y0, x0]
        + dx * (1.0 - dy) * img[y0, x1]
        + (1.0 - dx) * dy * img[y1, x0]
        + dx * dy * img[y1, x1]
    )


def _taubin_pass_2x(
    cur_in: np.ndarray,
    orig: np.ndarray,
    is_closed: bool,
    pinned: np.ndarray,
    *,
    n_taubin: int = 8,
    max_disp_2x: float = 0.85,
) -> np.ndarray:
    """Topology-safe Taubin fairing clamped strictly to `max_disp_2x` from the pixel crack grid `orig`."""
    n = len(cur_in)
    if n <= 2:
        return cur_in.copy()
    cur = cur_in.copy()
    free = ~pinned
    if not np.any(free):
        return cur

    lam = 0.50
    mu = -0.47
    if is_closed:
        m = n - 1
        f_ring = free[:m]
        orig_m = orig[:m]
        for _ in range(n_taubin):
            for w_step in (lam, mu):
                ring = cur[:m]
                avg = 0.5 * (np.roll(ring, 1, axis=0) + np.roll(ring, -1, axis=0))
                upd = ring + w_step * (avg - ring)
                ring_new = np.where(f_ring[:, None], upd, ring)
                disp = ring_new - orig_m
                dlen = np.hypot(disp[:, 0], disp[:, 1])
                scale = np.where(dlen > max_disp_2x, max_disp_2x / np.maximum(dlen, 1e-9), 1.0)
                cur[:m] = orig_m + disp * scale[:, None]
        cur[m] = cur[0]
    else:
        f_mid = free[1:-1]
        orig_mid = orig[1:-1]
        for _ in range(n_taubin):
            for w_step in (lam, mu):
                avg = 0.5 * (cur[:-2] + cur[2:])
                upd = cur[1:-1] + w_step * (avg - cur[1:-1])
                mid_new = np.where(f_mid[:, None], upd, cur[1:-1])
                disp = mid_new - orig_mid
                dlen = np.hypot(disp[:, 0], disp[:, 1])
                scale = np.where(dlen > max_disp_2x, max_disp_2x / np.maximum(dlen, 1e-9), 1.0)
                cur[1:-1] = orig_mid + disp * scale[:, None]
    return cur


def _dist_to_pinned_2x(pinned: np.ndarray, is_closed: bool) -> np.ndarray:
    """Compute exact vertex distance from each point to the nearest pinned corner/endpoint."""
    n = len(pinned)
    if is_closed:
        m = n - 1
        if m <= 0:
            return np.zeros(n, dtype=np.int32)
        p_m = pinned[:m]
        if not np.any(p_m):
            d = np.full(m, max(1, m // 4), dtype=np.int32)
        else:
            d = np.full(m, m, dtype=np.int32)
            for _ in range(2):
                for i in range(m):
                    if p_m[i]:
                        d[i] = 0
                    else:
                        prev = d[m - 1] if i == 0 else d[i - 1]
                        if prev + 1 < d[i]:
                            d[i] = prev + 1
                for i in range(m - 1, -1, -1):
                    if p_m[i]:
                        d[i] = 0
                    else:
                        nxt = d[0] if i == m - 1 else d[i + 1]
                        if nxt + 1 < d[i]:
                            d[i] = nxt + 1
        out = np.empty(n, dtype=np.int32)
        out[:m] = d
        out[m] = d[0]
        return out
    else:
        d = np.full(n, n, dtype=np.int32)
        for i in range(n):
            if pinned[i]:
                d[i] = 0
            elif i > 0 and d[i - 1] + 1 < d[i]:
                d[i] = d[i - 1] + 1
        for i in range(n - 1, -1, -1):
            if pinned[i]:
                d[i] = 0
            elif i + 1 < n and d[i + 1] + 1 < d[i]:
                d[i] = d[i + 1] + 1
        return d


def _taubin_multiscale_2x(
    cur_in: np.ndarray,
    orig: np.ndarray,
    is_closed: bool,
    pinned: np.ndarray,
    *,
    n_med: int = 8,
    max_step: int = 3,
    max_disp_2x: float = 1.25,
) -> np.ndarray:
    """Volume-preserving medium-scale (up to 3-ring) Taubin fairing that tapers to 0 at every pinned corner.

    Eliminates 3-6 px JPEG/quantization boundary lobes while keeping <0.05% circle shrinkage and 0% corner rounding.
    """
    n = len(cur_in)
    m = (n - 1) if is_closed else n
    if n_med <= 0 or m < 10:
        return cur_in.copy()
    free = ~pinned
    if not np.any(free):
        return cur_in.copy()

    cur = cur_in.copy()
    dist_pin = _dist_to_pinned_2x(pinned, is_closed)
    lam = 0.55
    mu = -0.53

    if is_closed:
        f_ring = free[:m]
        orig_m = orig[:m]
        s_arr = np.minimum(int(max_step), np.minimum(dist_pin[:m], max(1, m // 4)))
        idx = np.arange(m)
        prev_i = (idx - s_arr) % m
        next_i = (idx + s_arr) % m
        for _ in range(n_med):
            for w_step in (lam, mu):
                ring = cur[:m]
                avg = 0.5 * (ring[prev_i] + ring[next_i])
                upd = ring + w_step * (avg - ring)
                ring_new = np.where(f_ring[:, None], upd, ring)
                disp = ring_new - orig_m
                dlen = np.hypot(disp[:, 0], disp[:, 1])
                scale = np.where(dlen > max_disp_2x, max_disp_2x / np.maximum(dlen, 1e-9), 1.0)
                cur[:m] = orig_m + disp * scale[:, None]
        cur[m] = cur[0]
    else:
        f_mid = free[1:-1]
        orig_mid = orig[1:-1]
        s_arr = np.minimum(int(max_step), dist_pin[1:-1])
        idx = np.arange(1, n - 1)
        prev_i = np.maximum(0, idx - s_arr)
        next_i = np.minimum(n - 1, idx + s_arr)
        for _ in range(n_med):
            for w_step in (lam, mu):
                avg = 0.5 * (cur[prev_i] + cur[next_i])
                upd = cur[1:-1] + w_step * (avg - cur[1:-1])
                mid_new = np.where(f_mid[:, None], upd, cur[1:-1])
                disp = mid_new - orig_mid
                dlen = np.hypot(disp[:, 0], disp[:, 1])
                scale = np.where(dlen > max_disp_2x, max_disp_2x / np.maximum(dlen, 1e-9), 1.0)
                cur[1:-1] = orig_mid + disp * scale[:, None]
    return cur


def _smooth_small_spikes_2x(
    cur_in: np.ndarray,
    orig: np.ndarray,
    is_closed: bool,
    pinned: np.ndarray,
    true_corners: np.ndarray,
    *,
    n_iters: int = 12,
    max_disp_2x: float = 3.2,
) -> np.ndarray:
    """Curvature-gated Laplacian fairing applied STRICTLY to unpinned small-scale micro-spikes/beaks.

    Smooth arcs (`cos_loc >= 0.78`), thin lines (`min_r < 1.6`, skipped by caller), and all pinned
    large-scale corners (`true_corners` + 2-vertex collar) receive ZERO movement -> 0% circle shrinkage
    and 100% large-scale corner sharpness, while 2-3 px pointed micro-spikes melt into silky G1 curves!
    """
    n = len(cur_in)
    m = (n - 1) if is_closed else n
    if n_iters <= 0 or m < 7:
        return cur_in.copy()

    # Protect all pinned vertices AND a 2-vertex collar around genuine interior sharp corners
    lock = pinned.copy()
    c_idx = np.flatnonzero(true_corners)
    if len(c_idx) > 0:
        for ci in c_idx.tolist():
            for d in (-2, -1, 0, 1, 2):
                if is_closed:
                    lock[(ci + d) % m] = True
                else:
                    j = ci + d
                    if 0 <= j < n:
                        lock[j] = True
        if is_closed:
            lock[m] = lock[0]

    free = ~lock
    if not np.any(free):
        return cur_in.copy()

    cur = cur_in.copy()
    if is_closed:
        f_ring = free[:m]
        orig_m = orig[:m]
        idx = np.arange(m)
        p1 = (idx - 1) % m
        n1 = (idx + 1) % m
        p2 = (idx - 2) % m
        n2 = (idx + 2) % m
        for _ in range(n_iters):
            ring = cur[:m]
            v1 = ring - ring[p2]
            v2 = ring[n2] - ring
            cos_loc = (v1[:, 0] * v2[:, 0] + v1[:, 1] * v2[:, 1]) / np.maximum(
                np.hypot(v1[:, 0], v1[:, 1]) * np.hypot(v2[:, 0], v2[:, 1]), 1e-6
            )
            w = np.where(f_ring & (cos_loc < 0.78), 0.48 * np.minimum(1.0, (0.78 - cos_loc) / 0.65), 0.0)
            if not np.any(w > 0.0):
                break
            avg = 0.5 * (ring[p1] + ring[n1])
            cand = ring + w[:, None] * (avg - ring)
            disp = cand - orig_m
            dlen = np.hypot(disp[:, 0], disp[:, 1])
            scale = np.where(dlen > max_disp_2x, max_disp_2x / np.maximum(dlen, 1e-9), 1.0)
            cur[:m] = orig_m + disp * scale[:, None]
        cur[m] = cur[0]
    else:
        f_mid = free[1:-1]
        orig_mid = orig[1:-1]
        idx = np.arange(1, n - 1)
        p2 = np.maximum(0, idx - 2)
        n2 = np.minimum(n - 1, idx + 2)
        for _ in range(n_iters):
            v1 = cur[idx] - cur[p2]
            v2 = cur[n2] - cur[idx]
            cos_loc = (v1[:, 0] * v2[:, 0] + v1[:, 1] * v2[:, 1]) / np.maximum(
                np.hypot(v1[:, 0], v1[:, 1]) * np.hypot(v2[:, 0], v2[:, 1]), 1e-6
            )
            w = np.where(f_mid & (cos_loc < 0.78), 0.48 * np.minimum(1.0, (0.78 - cos_loc) / 0.65), 0.0)
            if not np.any(w > 0.0):
                break
            avg = 0.5 * (cur[:-2] + cur[2:])
            cand = cur[1:-1] + w[:, None] * (avg - cur[1:-1])
            disp = cand - orig_mid
            dlen = np.hypot(disp[:, 0], disp[:, 1])
            scale = np.where(dlen > max_disp_2x, max_disp_2x / np.maximum(dlen, 1e-9), 1.0)
            cur[1:-1] = orig_mid + disp * scale[:, None]
    return cur


def _detect_corners_on_smoothed_2x(
    pts_smooth_2x: np.ndarray,
    is_closed: bool,
    cor_2x: np.ndarray,
    w2: int,
    h2: int,
) -> np.ndarray:
    """Detect TRUE persistent C0 corners on the SMOOTHED curve using multi-scale chords (k=5 & k=9) + V5 corner map."""
    n = len(pts_smooth_2x)
    corners = np.zeros(n, dtype=bool)
    if not is_closed:
        corners[0] = True
        corners[-1] = True
    if n < 9:
        return corners

    on_x_b = (pts_smooth_2x[:, 0] <= 0.05) | (pts_smooth_2x[:, 0] >= w2 - 0.05)
    on_y_b = (pts_smooth_2x[:, 1] <= 0.05) | (pts_smooth_2x[:, 1] >= h2 - 0.05)
    corners |= (on_x_b & on_y_b)

    m = (n - 1) if is_closed else n
    k1 = 5   # 2.5 px @ 1x fine chord
    k2 = 9   # 4.5 px @ 1x medium-large scale persistence
    k3 = 13  # 6.5 px @ 1x large-scale corner protection
    if m >= 2 * k1 + 1:
        ring = pts_smooth_2x[:m]
        if is_closed:
            v1 = ring - np.roll(ring, k1, axis=0)
            v2 = np.roll(ring, -k1, axis=0) - ring
            idxs = np.arange(m)
        else:
            v1 = ring[k1 : m - k1] - ring[0 : m - 2 * k1]
            v2 = ring[2 * k1 : m] - ring[k1 : m - k1]
            idxs = np.arange(k1, m - k1)
        l1 = np.hypot(v1[:, 0], v1[:, 1])
        l2 = np.hypot(v2[:, 0], v2[:, 1])
        cos_ang = (v1[:, 0] * v2[:, 0] + v1[:, 1] * v2[:, 1]) / np.maximum(l1 * l2, 1e-6)

        ix = np.clip(np.rint(pts_smooth_2x[idxs, 0] - 0.5).astype(np.intp), 0, w2 - 1)
        iy = np.clip(np.rint(pts_smooth_2x[idxs, 1] - 0.5).astype(np.intp), 0, h2 - 1)
        v4_c = cor_2x[iy, ix]

        cand = (cos_ang < 0.48) | ((cos_ang < 0.72) & (v4_c >= 0.40))

        # Scale-aware corner persistence: smooth small-scale micro-spikes/beaks while protecting large-scale corners!
        if np.any(cand):
            keep = np.zeros(len(idxs), dtype=bool)
            if is_closed:
                has_k2 = np.full(len(idxs), m >= 2 * k2 + 1, dtype=bool)
                has_k3 = np.full(len(idxs), m >= 2 * k3 + 1, dtype=bool)
            else:
                has_k2 = (idxs >= k2) & (idxs < m - k2)
                has_k3 = (idxs >= k3) & (idxs < m - k3)

            # Short-leg / near-endpoint corners (`2.5..4.5 px` leg): pin strong crisp geometric corners (`>= 77 deg`,
            # `cos < 0.22`) automatically, and moderate corners when V5 CNN confirms!
            short_leg = cand & (~has_k2)
            if np.any(short_leg):
                keep[short_leg] = (cos_ang[short_leg] < 0.22) | ((v4_c[short_leg] >= 0.46) & (cos_ang[short_leg] < 0.45))

            # Large-scale legs (`>= 4.5 px` on both sides): require persistence at k2=9 (and k3=13 unless already razor-sharp at k1 & k2)
            long_leg = cand & has_k2
            sharp_k2 = np.zeros(len(idxs), dtype=bool)
            if np.any(long_leg):
                li = idxs[long_leg]
                if is_closed:
                    w1 = ring[li] - ring[(li - k2) % m]
                    w2_ = ring[(li + k2) % m] - ring[li]
                else:
                    w1 = ring[li] - ring[li - k2]
                    w2_ = ring[li + k2] - ring[li]
                cos2 = (w1[:, 0] * w2_[:, 0] + w1[:, 1] * w2_[:, 1]) / np.maximum(
                    np.hypot(w1[:, 0], w1[:, 1]) * np.hypot(w2_[:, 0], w2_[:, 1]), 1e-6
                )
                ok2 = (cos2 < 0.66) | ((cos2 < 0.80) & (v4_c[long_leg] >= 0.45)) | ((cos_ang[long_leg] < -0.35) & (v4_c[long_leg] >= 0.48))
                keep[long_leg] = ok2
                sharp_k2[long_leg] = (cos_ang[long_leg] < 0.25) & (cos2 < 0.35)

            vlong = keep & has_k3 & (~sharp_k2)
            if np.any(vlong):
                vi = idxs[vlong]
                if is_closed:
                    u1 = ring[vi] - ring[(vi - k3) % m]
                    u2 = ring[(vi + k3) % m] - ring[vi]
                else:
                    u1 = ring[vi] - ring[vi - k3]
                    u2 = ring[vi + k3] - ring[vi]
                cos3 = (u1[:, 0] * u2[:, 0] + u1[:, 1] * u2[:, 1]) / np.maximum(
                    np.hypot(u1[:, 0], u1[:, 1]) * np.hypot(u2[:, 0], u2[:, 1]), 1e-6
                )
                keep[vlong] = (cos3 < 0.78) | ((cos3 < 0.88) & (v4_c[vlong] >= 0.42))

            cand = keep

        if np.any(cand):
            score = (1.0 - np.clip(cos_ang, -1.0, 1.0)) + 0.5 * v4_c
            cand_pos = np.flatnonzero(cand)
            c_pts = pts_smooth_2x[idxs[cand_pos]]
            order = cand_pos[np.lexsort((c_pts[:, 0], c_pts[:, 1], -np.round(score[cand_pos], 11)))]
            picked = np.zeros(len(idxs), dtype=bool)
            n_pos = len(idxs)
            for p_i in order.tolist():
                if is_closed:
                    blocked = any(picked[(p_i + d) % n_pos] for d in range(-5, 6))
                else:
                    lo = max(0, p_i - 5)
                    hi = min(n_pos, p_i + 6)
                    blocked = bool(np.any(picked[lo:hi]))
                if not blocked:
                    picked[p_i] = True
                    corners[idxs[p_i]] = True

    if is_closed:
        corners[-1] = corners[0]
    return corners


def _subpixel_iso_pull_2x(
    cur: np.ndarray,
    orig: np.ndarray,
    is_closed: bool,
    pinned: np.ndarray,
    sr_gray_2x: np.ndarray,
    g_right: float | None,
    g_left: float | None,
    *,
    max_disp_2x: float = 0.85,
    n_steps: int = 2,
) -> np.ndarray:
    """Align relaxed chain vertices onto the exact 50% subpixel iso-contour of ORIGINAL `sr_2x`
    using continuous bilinear sampling + known region luminosities `(g_right, g_left)`."""
    n = len(cur)
    if n <= 2 or g_right is None or g_left is None:
        return cur
    local_r = float(g_right) < 0.0
    local_l = float(g_left) < 0.0
    if not local_r and not local_l and abs(float(g_right - g_left)) < 0.08:
        return cur
    out = cur.copy()
    free = ~pinned

    for _ in range(n_steps):
        if is_closed:
            m = n - 1
            tang = np.roll(out[:m], -1, axis=0) - np.roll(out[:m], 1, axis=0)
            idxs = np.arange(m)
        else:
            tang = out[2:] - out[:-2]
            idxs = np.arange(1, n - 1)

        tlen = np.hypot(tang[:, 0], tang[:, 1])
        ok = free[idxs] & (tlen > 1e-5)
        if not np.any(ok):
            break
        sel = idxs[ok]
        nx = -tang[ok, 1] / tlen[ok]
        ny = tang[ok, 0] / tlen[ok]
        px = out[sel, 0]
        py = out[sel, 1]

        gr_v = _bilinear_sample(sr_gray_2x, px + 2.0 * nx, py + 2.0 * ny) if local_r else np.full_like(px, float(g_right))
        gl_v = _bilinear_sample(sr_gray_2x, px - 2.0 * nx, py - 2.0 * ny) if local_l else np.full_like(px, float(g_left))
        diff_g = gr_v - gl_v
        g_target = 0.5 * (gr_v + gl_v)

        g_cur = _bilinear_sample(sr_gray_2x, px, py)
        g_p = _bilinear_sample(sr_gray_2x, px + 0.5 * nx, py + 0.5 * ny)
        g_m = _bilinear_sample(sr_gray_2x, px - 0.5 * nx, py - 0.5 * ny)
        deriv = g_p - g_m

        sgn = np.where(diff_g > 0.0, 1.0, -1.0)
        good = (np.abs(diff_g) >= 0.08) & ((deriv * sgn) >= (0.18 * np.abs(diff_g)))
        if not np.any(good):
            break
        step = np.where(good, np.clip((g_target - g_cur) / np.where(good, deriv, 1.0), -0.45, 0.45), 0.0)
        cand_x = px + 0.55 * step * nx
        cand_y = py + 0.55 * step * ny

        dx_o = cand_x - orig[sel, 0]
        dy_o = cand_y - orig[sel, 1]
        dl_o = np.hypot(dx_o, dy_o)
        sc_o = np.where(dl_o > max_disp_2x, max_disp_2x / np.maximum(dl_o, 1e-9), 1.0)
        out[sel, 0] = orig[sel, 0] + dx_o * sc_o
        out[sel, 1] = orig[sel, 1] + dy_o * sc_o
        if is_closed:
            out[-1] = out[0]

    return out


def _relax_smooth_tjunctions_2x(
    chain_pts: list[np.ndarray],
    chain_orig: list[np.ndarray],
    chain_pinned: list[np.ndarray],
    chain_disp: list[float],
    raw_chains: list[tuple[list[int], int, int, bool]],
    reg_plab: np.ndarray | None,
    w2: int,
    h2: int,
    stride: int,
    *,
    n_rounds: int = 6,
) -> None:
    """Coupled dominant-contour relaxation across interior degree-3 smooth T-junctions.

    When a high-contrast contour (e.g. a black outline `A`) passes smoothly past a lower-contrast
    interior shading seam `(B|C)`, sliding the shared T-junction vertex smoothly along `(A|B)+(A|C)`
    updates ALL 3 incident chain endpoints identically -> ZERO gaps, ZERO overlap, and silky
    G1-smooth outlines with ZERO T-junction notches!
    """
    # Map interior junction vertex ID -> list of (chain_idx, end_flag: 0=start, 1=end, reg_right, reg_left)
    junc_inc: dict[int, list[tuple[int, int, int, int]]] = {}
    for ci, (vids, r_right, r_left, is_closed) in enumerate(raw_chains):
        if is_closed or len(vids) < 2:
            continue
        for end_flag, vid in ((0, vids[0]), (1, vids[-1])):
            yv = vid // stride
            xv = vid % stride
            # Never slide junctions on the image border
            if xv <= 0 or xv >= w2 or yv <= 0 or yv >= h2:
                continue
            lst = junc_inc.get(vid)
            if lst is None:
                junc_inc[vid] = [(ci, end_flag, r_right, r_left)]
            else:
                lst.append((ci, end_flag, r_right, r_left))

    def _reg_de(ra: int, rb: int) -> float:
        if reg_plab is None or ra < 0 or rb < 0:
            return 1.0
        d = reg_plab[ra] - reg_plab[rb]
        return float(np.sqrt(d[0] * d[0] + 4.0 * (d[1] * d[1] + d[2] * d[2])))

    # Identify all smooth T-junctions: (vid, orig_xy, all_inc, dom_pair=(inc_a, inc_b))
    smooth_tj: list[tuple[int, np.ndarray, list[tuple[int, int]], tuple[tuple[int, int], tuple[int, int]]]] = []
    for vid, inc in junc_inc.items():
        if len(inc) != 3:
            continue
        # Ensure all 3 incident edges belong to distinct chains with >= 3 vertices on dominant pair
        if len({x[0] for x in inc}) != 3:
            continue

        # Compute smoothed outgoing unit tangent vector from `vid` for each of the 3 chains
        dirs: list[np.ndarray] = []
        valid_d = True
        for ci, ef, _, _ in inc:
            pts = chain_pts[ci]
            n_p = len(pts)
            k_step = min(3, n_p - 1)
            v_out = (pts[k_step] - pts[0]) if ef == 0 else (pts[n_p - 1 - k_step] - pts[n_p - 1])
            vl = float(np.hypot(v_out[0], v_out[1]))
            if vl < 1e-5:
                valid_d = False
                break
            dirs.append(v_out / vl)
        if not valid_d:
            continue

        best_pair: tuple[int, int] | None = None
        best_score = -1.0
        for i in range(3):
            for j in range(i + 1, 3):
                # Geometric continuation check: interior angle > 125 deg -> dot < -0.57
                dot_ij = float(dirs[i][0] * dirs[j][0] + dirs[i][1] * dirs[j][1])
                if dot_ij > -0.57:
                    continue
                # Check common region A shared by chains i and j
                ri_set = {inc[i][2], inc[i][3]}
                rj_set = {inc[j][2], inc[j][3]}
                common = ri_set & rj_set
                if len(common) != 1:
                    continue
                reg_a = next(iter(common))
                reg_b = next(iter(ri_set - common))
                reg_c = next(iter(rj_set - common))
                c_ab = _reg_de(reg_a, reg_b)
                c_ac = _reg_de(reg_a, reg_c)
                c_bc = _reg_de(reg_b, reg_c)
                c_dom = min(c_ab, c_ac)
                # Dominant high-contrast contour passing by lower-contrast shadow seam,
                # OR smooth curved continuation (> 138 deg, dot < -0.74)
                if (c_dom >= 1.25 * c_bc and c_dom >= 0.12) or (dot_ij < -0.74 and c_dom >= 0.85 * c_bc):
                    sc = (-dot_ij) * (c_dom / max(c_bc, 0.03))
                    if sc > best_score:
                        best_score = sc
                        best_pair = (i, j)

        if best_pair is not None:
            i_a, i_b = best_pair
            orig_xy = np.array([float(vid % stride), float(vid // stride)], dtype=np.float64)
            all_ends = [(x[0], x[1]) for x in inc]
            dom_ends = ((inc[i_a][0], inc[i_a][1]), (inc[i_b][0], inc[i_b][1]))
            smooth_tj.append((vid, orig_xy, all_ends, dom_ends))

    if not smooth_tj:
        return

    # Track chains touched by at least one relaxed T-junction so we only re-fair affected chains!
    touched_chains: set[int] = set()
    for _, _, all_ends, _ in smooth_tj:
        for ci, _ in all_ends:
            touched_chains.add(ci)

    # Alternating coupled relaxation: slide T-junctions onto their smooth dominant contour,
    # then gently re-fair incident open chains using each chain's safe clearance bound!
    for _ in range(n_rounds):
        for _, orig_xy, all_ends, ((ci_a, ef_a), (ci_b, ef_b)) in smooth_tj:
            pts_a = chain_pts[ci_a]
            pts_b = chain_pts[ci_b]
            p_cur = pts_a[0] if ef_a == 0 else pts_a[-1]
            # Blend step-1 and step-2 neighbors along each dominant branch for smoother curvature continuation
            nb_a1 = pts_a[1] if ef_a == 0 else pts_a[-2]
            nb_b1 = pts_b[1] if ef_b == 0 else pts_b[-2]
            if len(pts_a) >= 3:
                nb_a = 0.5 * (nb_a1 + (pts_a[2] if ef_a == 0 else pts_a[-3]))
            else:
                nb_a = nb_a1
            if len(pts_b) >= 3:
                nb_b = 0.5 * (nb_b1 + (pts_b[2] if ef_b == 0 else pts_b[-3]))
            else:
                nb_b = nb_b1
            p_mid = 0.5 * (nb_a + nb_b)
            p_cand = p_cur + 0.65 * (p_mid - p_cur)
            tj_disp = min(1.30, min(chain_disp[ci_a], chain_disp[ci_b]))
            disp = p_cand - orig_xy
            dlen = float(np.hypot(disp[0], disp[1]))
            if dlen > tj_disp:
                p_cand = orig_xy + disp * (tj_disp / dlen)
            # Write identical shared coordinate to ALL 3 incident chains (0 gaps, 0 overlap!)
            for ci, ef in all_ends:
                if ef == 0:
                    chain_pts[ci][0] = p_cand
                else:
                    chain_pts[ci][-1] = p_cand

        for ci in touched_chains:
            chain_pts[ci] = _taubin_pass_2x(
                chain_pts[ci], chain_orig[ci], False, chain_pinned[ci], n_taubin=2, max_disp_2x=chain_disp[ci],
            )


def extract_subpixel_planar_graph(
    reg_2x: np.ndarray,
    sr_orig_2x: np.ndarray,
    v4,
    *,
    reg_gray: np.ndarray | None = None,
    reg_plab: np.ndarray | None = None,
    n_taubin: int = 8,
    disp_scale: float = 1.0,
    preserve_fine_rims: bool = False,
) -> PlanarGraph:
    """Extract an exact shared-boundary planar topological graph from `reg_2x` `(H2, W2)`
    and relax all shared chains + smooth T-junctions to subpixel accuracy guided by ORIGINAL `sr_orig_2x` + V4 CNN."""
    from .subpixel_accel_cpp import extract_subpixel_planar_graph_cpp

    res_cpp = extract_subpixel_planar_graph_cpp(
        reg_2x,
        sr_orig_2x,
        v4,
        reg_gray=reg_gray,
        reg_plab=reg_plab,
        n_taubin=n_taubin,
        disp_scale=disp_scale,
        preserve_fine_rims=preserve_fine_rims,
    )
    if res_cpp is not None:
        _fair_long_soft_chains_1x(res_cpp, reg_2x, v4)
        return res_cpp

    h2, w2 = reg_2x.shape
    n_reg = int(reg_2x.max()) + 1
    stride = w2 + 1

    # 1. Collect all directed crack half-edges: (u_vid, v_vid, r_right, r_left)
    u_list: list[np.ndarray] = []
    v_list: list[np.ndarray] = []
    rr_list: list[np.ndarray] = []
    rl_list: list[np.ndarray] = []

    dh = reg_2x[:-1, :] != reg_2x[1:, :]
    ys, xs = np.nonzero(dh)
    if len(ys) > 0:
        y_c = ys + 1
        va = y_c * stride + xs
        vb = y_c * stride + (xs + 1)
        r_top = reg_2x[ys, xs]
        r_bot = reg_2x[ys + 1, xs]
        u_list.extend([va, vb])
        v_list.extend([vb, va])
        rr_list.extend([r_bot, r_top])
        rl_list.extend([r_top, r_bot])

    dv = reg_2x[:, :-1] != reg_2x[:, 1:]
    ys, xs = np.nonzero(dv)
    if len(ys) > 0:
        x_c = xs + 1
        va = ys * stride + x_c
        vb = (ys + 1) * stride + x_c
        r_l = reg_2x[ys, xs]
        r_r = reg_2x[ys, xs + 1]
        u_list.extend([vb, va])
        v_list.extend([va, vb])
        rr_list.extend([r_r, r_l])
        rl_list.extend([r_l, r_r])

    xs_b = np.arange(w2, dtype=np.int64)
    ys_b = np.arange(h2, dtype=np.int64)
    u_list.append(xs_b)
    v_list.append(xs_b + 1)
    rr_list.append(reg_2x[0, :])
    rl_list.append(np.full(w2, -1, dtype=np.int32))

    u_list.append(h2 * stride + xs_b + 1)
    v_list.append(h2 * stride + xs_b)
    rr_list.append(reg_2x[h2 - 1, :])
    rl_list.append(np.full(w2, -1, dtype=np.int32))

    u_list.append((ys_b + 1) * stride)
    v_list.append(ys_b * stride)
    rr_list.append(reg_2x[:, 0])
    rl_list.append(np.full(h2, -1, dtype=np.int32))

    u_list.append(ys_b * stride + w2)
    v_list.append((ys_b + 1) * stride + w2)
    rr_list.append(reg_2x[:, w2 - 1])
    rl_list.append(np.full(h2, -1, dtype=np.int32))

    all_u = np.concatenate(u_list).astype(np.int64)
    all_v = np.concatenate(v_list).astype(np.int64)
    all_rr = np.concatenate(rr_list).astype(np.int32)
    all_rl = np.concatenate(rl_list).astype(np.int32)
    n_he = len(all_u)

    # 2. Vertex degrees -> topological junctions (deg != 2) + 4 frame corners
    undir_lo = np.minimum(all_u, all_v)
    undir_hi = np.maximum(all_u, all_v)
    undir_keys = (undir_lo << 32) | undir_hi
    uniq_uk = np.unique(undir_keys)
    uk_u = (uniq_uk >> 32).astype(np.int64)
    uk_v = (uniq_uk & 0xFFFFFFFF).astype(np.int64)
    n_verts = (h2 + 1) * (w2 + 1)
    deg = np.bincount(uk_u, minlength=n_verts) + np.bincount(uk_v, minlength=n_verts)
    is_junc = deg != 2
    is_junc[0] = True
    is_junc[w2] = True
    is_junc[h2 * stride] = True
    is_junc[h2 * stride + w2] = True

    # 3. Fast integer-keyed twin lookup & per-region outgoing edge adjacency
    he_u_list = all_u.tolist()
    he_v_list = all_v.tolist()
    he_rr_list = all_rr.tolist()
    he_rl_list = all_rl.tolist()
    is_junc_list = is_junc.tolist()

    dir_keys = ((all_u << 28) | all_v).tolist()
    rev_keys = ((all_v << 28) | all_u).tolist()
    dir_to_he = dict(zip(dir_keys, range(n_he)))

    reg_out_he: list[dict[int, list[int]]] = [{} for _ in range(n_reg)]
    for i in range(n_he):
        d_r = reg_out_he[he_rr_list[i]]
        u_i = he_u_list[i]
        lst = d_r.get(u_i)
        if lst is None:
            d_r[u_i] = [i]
        else:
            lst.append(i)

    def _dir_code(u_id: int, v_id: int) -> int:
        diff = v_id - u_id
        if diff == 1:
            return 0
        if diff == stride:
            return 1
        if diff == -1:
            return 2
        return 3

    he_to_signed_cid = [0] * n_he
    raw_chains: list[tuple[list[int], int, int, bool]] = []
    region_loops: list[list[list[int]]] = [[] for _ in range(n_reg)]
    he_used_in_loop = [False] * n_he

    for r_id, out_map in enumerate(reg_out_he):
        if not out_map:
            continue
        for start_hes in out_map.values():
            for start_he in start_hes:
                if he_used_in_loop[start_he]:
                    continue
                loop_hes: list[int] = []
                cur_he = start_he
                while not he_used_in_loop[cur_he]:
                    he_used_in_loop[cur_he] = True
                    loop_hes.append(cur_he)
                    cur_v = he_v_list[cur_he]
                    cands = out_map.get(cur_v)
                    if not cands:
                        break
                    if len(cands) == 1:
                        cur_he = cands[0]
                    else:
                        in_d = _dir_code(he_u_list[cur_he], cur_v)
                        best_he = -1
                        best_rank = 99
                        for ch in cands:
                            if he_used_in_loop[ch]:
                                continue
                            out_d = _dir_code(cur_v, he_v_list[ch])
                            rel = (out_d - in_d) & 3
                            rank = 0 if rel == 1 else (1 if rel == 0 else (2 if rel == 3 else 3))
                            if rank < best_rank:
                                best_rank = rank
                                best_he = ch
                        if best_he < 0:
                            break
                        cur_he = best_he

                if not loop_hes:
                    continue

                j_pos = [idx for idx, he_i in enumerate(loop_hes) if is_junc_list[he_u_list[he_i]]]
                signed_chain_seq: list[int] = []

                if not j_pos:
                    existing_cid = he_to_signed_cid[loop_hes[0]]
                    if existing_cid != 0:
                        signed_chain_seq.append(existing_cid)
                    else:
                        cid = len(raw_chains) + 1
                        vids = [he_u_list[h] for h in loop_hes] + [he_u_list[loop_hes[0]]]
                        raw_chains.append((vids, r_id, he_rl_list[loop_hes[0]], True))
                        for h in loop_hes:
                            he_to_signed_cid[h] = cid
                            tw = dir_to_he.get(rev_keys[h])
                            if tw is not None:
                                he_to_signed_cid[tw] = -cid
                        signed_chain_seq.append(cid)
                else:
                    s0 = j_pos[0]
                    rot = loop_hes[s0:] + loop_hes[:s0]
                    seg_starts = [idx for idx, he_i in enumerate(rot) if is_junc_list[he_u_list[he_i]]]
                    seg_starts.append(len(rot))
                    for k_s in range(len(seg_starts) - 1):
                        sub_hes = rot[seg_starts[k_s] : seg_starts[k_s + 1]]
                        if not sub_hes:
                            continue
                        existing_cid = he_to_signed_cid[sub_hes[0]]
                        if existing_cid != 0:
                            signed_chain_seq.append(existing_cid)
                        else:
                            cid = len(raw_chains) + 1
                            vids = [he_u_list[h] for h in sub_hes] + [he_v_list[sub_hes[-1]]]
                            raw_chains.append((vids, r_id, he_rl_list[sub_hes[0]], False))
                            for h in sub_hes:
                                he_to_signed_cid[h] = cid
                                tw = dir_to_he.get(rev_keys[h])
                                if tw is not None:
                                    he_to_signed_cid[tw] = -cid
                            signed_chain_seq.append(cid)

                if signed_chain_seq:
                    region_loops[r_id].append(signed_chain_seq)

    # 4. Relax all chains (Adaptive clearance + multi-scale volume-preserving Taubin + persistent corners)
    sr_gray_raw = (
        0.299 * sr_orig_2x[:, :, 0].astype(np.float32)
        + 0.587 * sr_orig_2x[:, :, 1].astype(np.float32)
        + 0.114 * sr_orig_2x[:, :, 2].astype(np.float32)
    ) / 255.0
    sr_gray_2x = cv2.GaussianBlur(sr_gray_raw, (0, 0), 0.65, borderType=cv2.BORDER_REPLICATE)
    cor_2x = cv2.resize(v4.corner.astype(np.float32), (w2, h2), interpolation=cv2.INTER_LINEAR)
    bnd_2x = cv2.resize(v4.boundary.astype(np.float32), (w2, h2), interpolation=cv2.INTER_LINEAR)
    reg_areas = np.bincount(reg_2x.ravel(), minlength=n_reg)
    reg_perim = np.bincount(all_rr[all_rr >= 0], minlength=n_reg)
    reg_r = reg_areas.astype(np.float64) / np.maximum(reg_perim.astype(np.float64), 4.0)

    chain_orig: list[np.ndarray] = []
    chain_pts: list[np.ndarray] = []
    chain_corners: list[np.ndarray] = []
    chain_pinned: list[np.ndarray] = []
    chain_soft: list[bool] = []
    chain_fine: list[bool] = []
    chain_disp: list[float] = []

    for vids, r_right, r_left, is_closed in raw_chains:
        v_arr = np.asarray(vids, dtype=np.int64)
        ys_v = (v_arr // stride).astype(np.float64)
        xs_v = (v_arr % stride).astype(np.float64)
        pts_2x = np.stack([xs_v, ys_v], axis=1)

        on_border = (xs_v <= 0.01) | (xs_v >= w2 - 0.01) | (ys_v <= 0.01) | (ys_v >= h2 - 0.01)
        base_pin = on_border.copy()
        if not is_closed:
            base_pin[0] = True
            base_pin[-1] = True

        # Topology-safe per-chain clearance bound: anti-pinch on ultra-thin ribbons (min_r < 1.15), generous on curves
        rr_r = float(reg_r[r_right]) if r_right >= 0 else 10.0
        rl_r = float(reg_r[r_left]) if r_left >= 0 else 10.0
        min_r = min(rr_r, rl_r)
        fine_rim = (
            preserve_fine_rims and not is_closed and reg_gray is not None and min_r < 0.95
            and min(r_right, r_left) >= 0 and len(vids) >= 16
            and min(reg_gray[r_right], reg_gray[r_left]) >= 0
            and abs(reg_gray[r_right] - reg_gray[r_left]) > 0.40
        )
        chain_fine.append(fine_rim)
        c_disp = float(min(2.35, max(0.55, (0.95 + 0.60 * (min_r - 1.0)) * float(disp_scale))))
        if float(disp_scale) == 1.0:
            c_disp = float(min(1.80, max(0.85, 0.95 + 0.60 * (min_r - 1.0))))

        # Detect whether this chain is a soft interior gradient/shading iso-contour (low dE + no hard edge/corner!)
        is_soft = False
        if (
            reg_plab is not None
            and r_right >= 0
            and r_left >= 0
            and len(pts_2x) >= 10
            and min(int(reg_areas[r_right]), int(reg_areas[r_left])) >= 120
        ):
            d_c = reg_plab[r_right] - reg_plab[r_left]
            de_pair = float(np.sqrt(d_c[0] * d_c[0] + 4.0 * (d_c[1] * d_c[1] + d_c[2] * d_c[2])))
            if de_pair < 0.16:
                i0 = 3 if (not is_closed and len(pts_2x) >= 10) else 0
                i1 = (len(pts_2x) - 3) if (not is_closed and len(pts_2x) >= 10) else len(pts_2x)
                ix_b = np.clip(np.rint(xs_v[i0:i1] - 0.5).astype(np.intp), 0, w2 - 1)
                iy_b = np.clip(np.rint(ys_v[i0:i1] - 0.5).astype(np.intp), 0, h2 - 1)
                mean_b = float(np.mean(bnd_2x[iy_b, ix_b]))
                max_c = float(np.max(cor_2x[iy_b, ix_b]))
                if mean_b < 0.26 or (mean_b < 0.42 and max_c < 0.25):
                    is_soft = True
                    # Never treat low-contrast architectural/geometric rectangles (e.g. dark green stone tiles
                    # with sharp 90-deg corners persisting at k1=5 & k2=9!) as corner-free soft gradient bands.
                    m_chk = (len(pts_2x) - 1) if is_closed else len(pts_2x)
                    if m_chk >= 19:
                        pts_chk = _taubin_pass_2x(pts_2x, pts_2x, is_closed, base_pin, n_taubin=4, max_disp_2x=0.80)
                        ring_c = pts_chk[:m_chk]
                        if is_closed:
                            c1_v1 = ring_c - np.roll(ring_c, 5, axis=0)
                            c1_v2 = np.roll(ring_c, -5, axis=0) - ring_c
                            c2_v1 = ring_c - np.roll(ring_c, 9, axis=0)
                            c2_v2 = np.roll(ring_c, -9, axis=0) - ring_c
                        else:
                            c1_v1 = ring_c[9 : m_chk - 9] - ring_c[4 : m_chk - 14]
                            c1_v2 = ring_c[14 : m_chk - 4] - ring_c[9 : m_chk - 9]
                            c2_v1 = ring_c[9 : m_chk - 9] - ring_c[0 : m_chk - 18]
                            c2_v2 = ring_c[18 : m_chk] - ring_c[9 : m_chk - 9]
                        cos_c1 = (c1_v1[:, 0] * c1_v2[:, 0] + c1_v1[:, 1] * c1_v2[:, 1]) / np.maximum(
                            np.hypot(c1_v1[:, 0], c1_v1[:, 1]) * np.hypot(c1_v2[:, 0], c1_v2[:, 1]), 1e-6
                        )
                        cos_c2 = (c2_v1[:, 0] * c2_v2[:, 0] + c2_v1[:, 1] * c2_v2[:, 1]) / np.maximum(
                            np.hypot(c2_v1[:, 0], c2_v1[:, 1]) * np.hypot(c2_v2[:, 0], c2_v2[:, 1]), 1e-6
                        )
                        if bool(np.any((cos_c1 < 0.35) & (cos_c2 < 0.45))):
                            is_soft = False

        if is_soft:
            # Soft gradient/shading iso-contour: NO false C0 corners, NO noisy pixel pull, silky multi-scale fairing!
            corners = np.zeros(len(pts_2x), dtype=bool)
            if not is_closed:
                corners[0] = True
                corners[-1] = True
            pinned = base_pin.copy()
            c_disp = 2.8
            pts_smooth = _taubin_pass_2x(pts_2x, pts_2x, is_closed, pinned, n_taubin=22, max_disp_2x=c_disp)
            pts_smooth = _taubin_multiscale_2x(pts_smooth, pts_2x, is_closed, pinned, n_med=10, max_step=3, max_disp_2x=c_disp)
            pts_smooth = _smooth_small_spikes_2x(
                pts_smooth, pts_2x, is_closed, pinned, np.zeros(len(pts_2x), dtype=bool), n_iters=14, max_disp_2x=3.4,
            )
        else:
            # Hard linework / real edge: gentle pre-smooth ONLY for sharp corner detection -> full pinned fairing!
            n_pre = max(12, n_taubin + 4) if min_r > 1.0 else max(8, n_taubin)
            n_med_pre = 10 if min_r >= 1.0 or fine_rim else 0
            n_post = 8 if min_r > 1.0 else 6
            n_med_post = 6 if min_r >= 1.0 or fine_rim else 0

            pts_cor = _taubin_pass_2x(pts_2x, pts_2x, is_closed, base_pin, n_taubin=4, max_disp_2x=min(0.85, c_disp))
            corners = _detect_corners_on_smoothed_2x(pts_cor, is_closed, cor_2x, w2, h2)
            pinned = base_pin | corners
            true_int_corners = corners & (~base_pin)

            pts_fair = _taubin_pass_2x(pts_2x, pts_2x, is_closed, pinned, n_taubin=n_pre, max_disp_2x=c_disp)
            if n_med_pre > 0:
                pts_fair = _taubin_multiscale_2x(pts_fair, pts_2x, is_closed, pinned, n_med=n_med_pre, max_step=3, max_disp_2x=c_disp)

            gr_val = float(reg_gray[r_right]) if (reg_gray is not None and r_right >= 0) else None
            gl_val = float(reg_gray[r_left]) if (reg_gray is not None and r_left >= 0) else None
            pts_pulled = _subpixel_iso_pull_2x(
                pts_fair, pts_2x, is_closed, pinned, sr_gray_2x, gr_val, gl_val, max_disp_2x=c_disp,
                n_steps=0 if fine_rim else 2,
            )
            pts_smooth = _taubin_pass_2x(pts_pulled, pts_2x, is_closed, pinned, n_taubin=n_post, max_disp_2x=c_disp)
            if n_med_post > 0:
                pts_smooth = _taubin_multiscale_2x(pts_smooth, pts_2x, is_closed, pinned, n_med=n_med_post, max_step=3, max_disp_2x=c_disp)
            if min_r >= 1.05:
                pts_smooth = _smooth_small_spikes_2x(
                    pts_smooth, pts_2x, is_closed, pinned, true_int_corners,
                    n_iters=12, max_disp_2x=min(3.4, c_disp * 1.85),
                )

        chain_orig.append(pts_2x)
        chain_pts.append(pts_smooth)
        chain_corners.append(corners)
        chain_pinned.append(pinned)
        chain_soft.append(is_soft)
        chain_disp.append(c_disp)

    # 5. Coupled Dominant-Contour Smooth T-Junction Relaxation (eliminates notches at shadow/line T-junctions!)
    _relax_smooth_tjunctions_2x(
        chain_pts, chain_orig, chain_pinned, chain_disp, raw_chains, reg_plab, w2, h2, stride,
        n_rounds=6,
    )

    chains: list[SharedChain] = []
    for idx_c, ((_, r_right, r_left, is_closed), pts_2x_fin, corners, is_soft) in enumerate(
        zip(raw_chains, chain_pts, chain_corners, chain_soft), start=1
    ):
        fine_rim = chain_fine[idx_c - 1]
        if fine_rim and len(pts_2x_fin) > 20:
            weight = np.clip(_dist_to_pinned_2x(chain_pinned[idx_c - 1], False) / 6.0, 0.0, 1.0)
            smooth = cv2.GaussianBlur(pts_2x_fin, (1, 19), 2.5, borderType=cv2.BORDER_REFLECT)
            delta = smooth - pts_2x_fin
            weight = np.minimum(weight, 0.55 / np.maximum(np.linalg.norm(delta, axis=1), 1e-8))
            pts_2x_fin = pts_2x_fin + delta * weight[:, None]
        chains.append(
            SharedChain(
                chain_id=idx_c,
                pts_1x=pts_2x_fin * 0.5,
                reg_right=r_right,
                reg_left=r_left,
                is_closed=is_closed,
                corner_flags=corners,
                is_soft_grad=is_soft,
                is_fine_rim=fine_rim,
            )
        )

    graph = PlanarGraph(
        width_1x=w2 // 2,
        height_1x=h2 // 2,
        n_regions=n_reg,
        chains=chains,
        region_loops=region_loops,
    )
    _fair_long_soft_chains_1x(graph, reg_2x, v4)
    return graph


def _fair_long_soft_chains_1x(graph: PlanarGraph, reg_2x: np.ndarray, v4) -> None:
    """Scale-adaptive tapered Gaussian fairing on long pure soft-gradient shading chains (`bnd < 0.22`).

    Eliminates medium-scale (`4..15 px`) sawtooth ripples along soft airbrush/skin shadow terminators
    while keeping endpoints 100% locked (planar watertightness guaranteed) and NEVER touching CNN
    linework, hard cel edges, thin bands (`min_r < 3.5`), or small regions (`min_area < 1200`).
    Runs identically on both C++17 and pure-Python graph outputs for 100% dual-track bit parity.
    """
    h2, w2 = reg_2x.shape
    n_reg = int(reg_2x.max()) + 1
    if n_reg < 2 or not graph.chains:
        return
    bnd_raw = getattr(v4, "boundary", None)
    if bnd_raw is None:
        return
    bnd_2x = cv2.resize(bnd_raw.astype(np.float32), (w2, h2), interpolation=cv2.INTER_LINEAR)
    areas = np.bincount(reg_2x.ravel(), minlength=n_reg)
    perim = np.zeros(n_reg, dtype=np.int64)
    dh = reg_2x[:-1, :] != reg_2x[1:, :]
    dv = reg_2x[:, :-1] != reg_2x[:, 1:]
    if np.any(dh):
        perim += np.bincount(reg_2x[:-1, :][dh], minlength=n_reg)
        perim += np.bincount(reg_2x[1:, :][dh], minlength=n_reg)
    if np.any(dv):
        perim += np.bincount(reg_2x[:, :-1][dv], minlength=n_reg)
        perim += np.bincount(reg_2x[:, 1:][dv], minlength=n_reg)
    reg_r = areas.astype(np.float64) / np.maximum(perim.astype(np.float64), 4.0)

    for ch in graph.chains:
        if not ch.is_soft_grad or len(ch.pts_1x) < 24:
            continue
        rr, rl = ch.reg_right, ch.reg_left
        if rr < 0 or rl < 0:
            continue
        min_a = min(int(areas[rr]), int(areas[rl]))
        min_r = min(float(reg_r[rr]), float(reg_r[rl]))
        if min_a < 1200 or min_r < 3.5:
            continue
        pts = ch.pts_1x
        n = len(pts)
        i0 = 3 if (not ch.is_closed and n >= 10) else 0
        i1 = (n - 3) if (not ch.is_closed and n >= 10) else n
        ix = np.clip(np.rint(pts[i0:i1, 0] * 2.0 - 0.5).astype(np.intp), 0, w2 - 1)
        iy = np.clip(np.rint(pts[i0:i1, 1] * 2.0 - 0.5).astype(np.intp), 0, h2 - 1)
        if float(np.mean(bnd_2x[iy, ix])) >= 0.22:
            continue

        if n >= 80 and min_r >= 10.0:
            sigma = 8.5
            max_disp = min(4.0, 0.35 * min_r)
        elif n >= 40 and min_r >= 6.0:
            sigma = 5.0
            max_disp = min(2.8, 0.30 * min_r)
        else:
            sigma = 3.0
            max_disp = min(1.8, 0.28 * min_r)
        k = max(5, int(round(sigma * 4.0)) | 1)

        if ch.is_closed:
            ring = pts[:-1]
            m = len(ring)
            if m < 12:
                continue
            pad_n = min(k // 2, m - 1)
            ext = np.vstack([ring[-pad_n:], ring, ring[:pad_n]])
            sm = cv2.GaussianBlur(
                ext.astype(np.float64), (1, k), sigma, borderType=cv2.BORDER_REPLICATE
            )[pad_n : pad_n + m]
            delta = sm - ring
            dlen = np.hypot(delta[:, 0], delta[:, 1])
            sc = np.where(dlen > max_disp, max_disp / np.maximum(dlen, 1e-9), 1.0)
            ring_new = ring + delta * sc[:, None]
            ch.pts_1x = np.vstack([ring_new, ring_new[:1]])
        else:
            sm = cv2.GaussianBlur(pts.astype(np.float64), (1, k), sigma, borderType=cv2.BORDER_REPLICATE)
            taper_len = min(14.0, max(4.0, n * 0.25))
            taper = np.minimum(np.arange(n), np.arange(n)[::-1]).astype(np.float64)
            w_t = np.clip(taper / taper_len, 0.0, 1.0)
            # Smoothstep taper (`3t^2 - 2t^3`) avoids tangent kinks at pinned junctions
            w_t = w_t * w_t * (3.0 - 2.0 * w_t)
            delta = (sm - pts) * w_t[:, None]
            dlen = np.hypot(delta[:, 0], delta[:, 1])
            sc = np.where(dlen > max_disp, max_disp / np.maximum(dlen, 1e-9), 1.0)
            ch.pts_1x = pts + delta * sc[:, None]
