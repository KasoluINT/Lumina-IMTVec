"""Deterministic 3-Level `head_ink` (`ch 21..24`) Health Check & 21-Channel Safe Fallback.

Protects `vectorize_image_layered` and Web Studio diagnostic heatmaps against uncalibrated,
warm-started (`~0.5` constant), noisy, or tile-collapsed `head_ink` (`ink_cov, ink_edge,
ink_center, ink_half_w`) checkpoints while preserving bit-for-bit identical fields whenever
`head_ink_valid == True`.

Frozen Public Contract:
  - `ChannelHealthResult(field, head_ink_valid, is_lineless_scene, fallback_reason, stats)`
  - `validate_and_calibrate_v4_field(v4, *, force_21ch_fallback=False, strict=False)`
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates, maximum_filter
from skimage.measure import label as sk_label

from .v4_schema import DecodedV4Field, INK_HALF_W_MAX_PX


@dataclass
class ChannelHealthResult:
    field: DecodedV4Field
    head_ink_valid: bool
    is_lineless_scene: bool
    fallback_reason: str
    stats: dict[str, float | int]


def _synthesize_21ch_fallback_field(v4: DecodedV4Field) -> DecodedV4Field:
    """Synthesize safe `ch 21..24` (`ink_cov, ink_edge, ink_center, ink_half_w`) strictly from
    validated 21-channel geometry (`ch 0..20`), interlocked with `fg_cov >= 0.48` so dark canvas
    backgrounds (`fg_cov < 0.48`) can NEVER be flooded with false ink.
    """
    h, w = v4.boundary.shape[:2]
    bnd = v4.boundary.astype(np.float32)
    fg = v4.fg_cov.astype(np.float32)
    thk = v4.thickness.astype(np.float32)

    fg_mask = fg >= 0.48
    max_ridge = np.max(v4.ridge_bins, axis=0).astype(np.float32) if v4.ridge_bins.ndim == 3 else bnd
    fg_soft = (fg >= 0.28) | ((fg >= 0.14) & (max_ridge >= 0.36))
    if not np.any(fg_soft):
        z = np.zeros((h, w), dtype=np.float32)
        return DecodedV4Field(
            boundary=v4.boundary,
            fg_cov=v4.fg_cov,
            corner=v4.corner,
            slit=v4.slit,
            dx=v4.dx,
            dy=v4.dy,
            tx=v4.tx,
            ty=v4.ty,
            thickness=v4.thickness,
            ridge_bins=v4.ridge_bins,
            kx=v4.kx,
            ky=v4.ky,
            kappa_mag=v4.kappa_mag,
            g1=v4.g1,
            junction=v4.junction,
            ink_cov=z,
            ink_edge=z.copy(),
            ink_center=z.copy(),
            ink_half_w=z.copy(),
        )

    # 1A. Standalone slender/medium foreground components (`max_thk_cc <= 25.0 px`, i.e. half-width
    #     `<= 12.5 px == INK_HALF_W_MAX_PX`, immune to dilation bleed across background gaps!)
    fg_cc = sk_label(fg_soft, connectivity=2)
    n_fg_cc = int(fg_cc.max())
    max_thk_cc = np.zeros(n_fg_cc + 1, dtype=np.float32)
    np.maximum.at(max_thk_cc, fg_cc[fg_soft], thk[fg_soft])
    m_slender_cc = fg_soft & ((fg_mask & (thk >= 0.40)) | (max_ridge >= 0.32)) & (max_thk_cc[fg_cc] <= 25.0)

    # 1B. Adaptive-width attached/crossing stroke legs (`width <= 24.0 px` flanked by non-foreground
    #     `< 0.46` at `r_flank = clip(0.55*thk + 3.5, 4.2, 14.5)` along normal `n = (-ty, tx)`)
    yg, xg = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = -v4.ty.astype(np.float32)
    ny = v4.tx.astype(np.float32)
    r_flank = np.clip(0.55 * thk + 3.5, 4.2, 14.5)
    fg_pf = map_coordinates(fg, [yg + r_flank * ny, xg + r_flank * nx], order=1, mode="nearest")
    fg_mf = map_coordinates(fg, [yg - r_flank * ny, xg - r_flank * nx], order=1, mode="nearest")
    m_thin_leg = fg_soft & (thk <= 24.5) & ((bnd >= 0.24) | (max_ridge >= 0.28) | (thk >= 1.2)) & (np.maximum(fg_pf, fg_mf) < 0.46)

    # 2. Dual-wall stroke ribbon between two opposing boundary crests along normal `n = (-ty, tx)`
    max_pos = np.zeros((h, w), dtype=np.float32)
    max_neg = np.zeros((h, w), dtype=np.float32)
    for r_step in (1.4, 2.5, 4.0, 6.0, 8.5, 11.5):
        bp = map_coordinates(bnd, [yg + r_step * ny, xg + r_step * nx], order=1, mode="nearest")
        bm = map_coordinates(bnd, [yg - r_step * ny, xg - r_step * nx], order=1, mode="nearest")
        max_pos = np.maximum(max_pos, bp)
        max_neg = np.maximum(max_neg, bm)

    dual_valley = (
        fg_mask
        & (max_pos >= 0.32)
        & (max_neg >= 0.32)
        & (bnd <= np.minimum(max_pos, max_neg) - 0.10)
    )
    if np.any(dual_valley):
        k9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        m_dual_crest = fg_mask & (cv2.dilate(dual_valley.astype(np.uint8), k9) > 0) & ((bnd >= 0.18) | dual_valley | (thk <= 24.0))
    else:
        m_dual_crest = np.zeros((h, w), dtype=bool)

    m_ribbon = m_slender_cc | m_thin_leg | m_dual_crest
    if np.any(m_ribbon):
        # Close 4-way X/T crossing hubs strictly inside `fg_soft` so crossing ribbon arms never punch hub holes!
        k_hub = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
        m_ribbon = (cv2.morphologyEx(m_ribbon.astype(np.uint8), cv2.MORPH_CLOSE, k_hub) > 0) & fg_soft
    if not np.any(m_ribbon):
        z = np.zeros((h, w), dtype=np.float32)
        return DecodedV4Field(
            boundary=v4.boundary,
            fg_cov=v4.fg_cov,
            corner=v4.corner,
            slit=v4.slit,
            dx=v4.dx,
            dy=v4.dy,
            tx=v4.tx,
            ty=v4.ty,
            thickness=v4.thickness,
            ridge_bins=v4.ridge_bins,
            kx=v4.kx,
            ky=v4.ky,
            kappa_mag=v4.kappa_mag,
            g1=v4.g1,
            junction=v4.junction,
            ink_cov=z,
            ink_edge=z.copy(),
            ink_center=z.copy(),
            ink_half_w=z.copy(),
        )

    dt_rib = distance_transform_edt(m_ribbon).astype(np.float32)
    dt_max3 = maximum_filter(dt_rib, size=3)
    spine = m_ribbon & (dt_rib >= dt_max3 - 1e-4) & (dt_rib >= 0.75)

    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k5_col = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    rib_collar = cv2.dilate(m_ribbon.astype(np.uint8), k5_col) > 0

    ink_cov_proxy = np.where(
        m_ribbon,
        np.clip(np.maximum(fg, max_ridge) * 1.15, 0.95, 1.0),
        np.where(rib_collar & (fg >= 0.14), 0.74 * np.maximum(fg, max_ridge), 0.0),
    ).astype(np.float32)
    ink_cov_proxy = cv2.GaussianBlur(ink_cov_proxy, (3, 3), 0.60)
    ink_cov_proxy = np.where((fg < 0.14) & (max_ridge < 0.28), 0.0, ink_cov_proxy).astype(np.float32)

    k7_edge = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    near_rib = cv2.dilate(m_ribbon.astype(np.uint8), k7_edge) > 0
    # Preserve unattenuated `bnd` peak height on `near_rib` (`bnd` is already `sigma=1.05` smooth)
    # so `cel_excess = bnd - ink_edge == 0` never kills `is_thin_crest` (`cel_excess < 0.26`)!
    ink_edge_proxy = np.where(near_rib, bnd, 0.0).astype(np.float32)

    ink_ctr_proxy = cv2.GaussianBlur(spine.astype(np.float32), (5, 5), 0.95)
    c_max = float(ink_ctr_proxy.max())
    if c_max > 1e-5:
        ink_ctr_proxy = np.clip(ink_ctr_proxy / min(c_max, 0.45), 0.0, 1.0).astype(np.float32)

    hw_raw = np.where(
        m_ribbon,
        np.minimum(np.maximum(dt_rib, 0.5 * np.minimum(thk, 14.0)), INK_HALF_W_MAX_PX),
        0.0,
    ).astype(np.float32)
    ink_hw_proxy = cv2.dilate(hw_raw, k3).astype(np.float32)

    return DecodedV4Field(
        boundary=v4.boundary,
        fg_cov=v4.fg_cov,
        corner=v4.corner,
        slit=v4.slit,
        dx=v4.dx,
        dy=v4.dy,
        tx=v4.tx,
        ty=v4.ty,
        thickness=v4.thickness,
        ridge_bins=v4.ridge_bins,
        kx=v4.kx,
        ky=v4.ky,
        kappa_mag=v4.kappa_mag,
        g1=v4.g1,
        junction=v4.junction,
        ink_cov=ink_cov_proxy,
        ink_edge=ink_edge_proxy,
        ink_center=ink_ctr_proxy,
        ink_half_w=ink_hw_proxy,
    )


def validate_and_calibrate_v4_field(
    v4: DecodedV4Field,
    *,
    force_21ch_fallback: bool = False,
    strict: bool = False,
) -> ChannelHealthResult:
    """Run deterministic 3-level statistical self-check on `head_ink` (`ch 21..24`).

    Returns unmodified `v4` (`0.0` numerical diff) whenever `head_ink_valid == True` and
    `not force_21ch_fallback`; otherwise synthesizes an `fg_cov >= 0.48`-interlocked 21-ch
    proxy field (or raises `ValueError` if `strict=True` and `not head_ink_valid`).
    """
    h, w = v4.boundary.shape[:2]
    bnd = v4.boundary
    ink_cov = v4.ink_cov
    ink_edge = v4.ink_edge
    ink_ctr = v4.ink_center
    ink_hw = v4.ink_half_w

    # Flat non-boundary region `Ω_flat`
    flat = bnd < 0.08
    if int(flat.sum()) < 64:
        flat = bnd <= float(np.percentile(bnd, 25.0))

    med_flat_ie = float(np.median(ink_edge[flat]))
    med_flat_ic = float(np.median(ink_ctr[flat]))
    frac_mid_cov = float(np.mean((ink_cov >= 0.35) & (ink_cov <= 0.65)))
    med_flat_hw = float(np.median(ink_hw[flat]))

    p995_cov = float(np.percentile(ink_cov, 99.5))
    p995_ie = float(np.percentile(ink_edge, 99.5))
    p10_ie = float(np.percentile(ink_edge, 10.0))

    stats: dict[str, float | int] = {
        "flat_count": int(flat.sum()),
        "med_flat_ink_edge": round(med_flat_ie, 5),
        "med_flat_ink_center": round(med_flat_ic, 5),
        "frac_mid_ink_cov": round(frac_mid_cov, 5),
        "med_flat_ink_half_w": round(med_flat_hw, 4),
        "p995_ink_cov": round(p995_cov, 5),
        "p995_ink_edge": round(p995_ie, 5),
        "active_tiles": 0,
        "bad_tiles": 0,
    }

    valid = True
    is_lineless = False
    reason = "ok"

    # Level 1: Quiet flat-region baseline check (catches sigmoid(0)≈0.5 warmstart & noisy heads)
    if med_flat_ie >= 0.12:
        valid, reason = False, f"L1_flat_ink_edge={med_flat_ie:.4f}>=0.12"
    elif med_flat_ic >= 0.12:
        valid, reason = False, f"L1_flat_ink_center={med_flat_ic:.4f}>=0.12"
    elif frac_mid_cov >= 0.35:
        valid, reason = False, f"L1_mid_ink_cov_frac={frac_mid_cov:.4f}>=0.35"
    elif med_flat_hw >= 1.80:
        valid, reason = False, f"L1_flat_ink_half_w={med_flat_hw:.3f}>=1.80"

    # Level 2: Pure lineless flat-cel scene shunt
    if valid and p995_cov < 0.20 and p995_ie < 0.20:
        is_lineless = True
    elif valid:
        # Level 3A: Cross-head subset consistency (`ink_edge ⊆ boundary`)
        ie_thr = max(0.35, float(np.percentile(ink_edge, 98.0)))
        om_ie = ink_edge >= ie_thr
        n_ie = int(om_ie.sum())
        span_ie = p995_ie - p10_ie
        med_bnd_on_ie = float(np.median(bnd[om_ie])) if n_ie > 0 else 0.0
        stats["ink_edge_peak_count"] = n_ie
        stats["ink_edge_span"] = round(span_ie, 5)
        stats["med_boundary_on_ink_edge"] = round(med_bnd_on_ie, 5)

        if n_ie < 32 or span_ie < 0.22:
            valid, reason = False, f"L3_weak_ink_edge_peaks(n={n_ie},span={span_ie:.3f})"
        elif med_bnd_on_ie < 0.35:
            valid, reason = False, f"L3_cross_head_mismatch(med_bnd={med_bnd_on_ie:.3f}<0.35)"

        # Level 3B: Half-width elevation & medial-ball consistency on `Ω_ink`
        if valid:
            om_ink = (ink_cov >= 0.50) & (v4.fg_cov >= 0.48)
            n_ink = int(om_ink.sum())
            stats["omega_ink_count"] = n_ink
            if n_ink >= 256:
                med_ink_hw = float(np.median(ink_hw[om_ink]))
                stats["med_ink_half_w"] = round(med_ink_hw, 4)
                if med_ink_hw < med_flat_hw + 0.35:
                    valid, reason = False, f"L3_flat_half_w_contrast({med_ink_hw:.3f}<{med_flat_hw + 0.35:.3f})"
                else:
                    dt_ink = np.minimum(distance_transform_edt(om_ink), INK_HALF_W_MAX_PX).astype(np.float32)
                    dt_max3 = maximum_filter(dt_ink, size=3)
                    spine = om_ink & (dt_ink >= dt_max3 - 1e-4) & (dt_ink >= 0.75)
                    if int(spine.sum()) >= 32:
                        hw_sp = ink_hw[spine].astype(np.float64)
                        r_geom = np.minimum(dt_ink[spine], np.minimum(0.5 * v4.thickness[spine], INK_HALF_W_MAX_PX)).astype(np.float64)
                        mad_sp = float(np.median(np.abs(hw_sp - r_geom)))
                        std_hw = float(np.std(hw_sp))
                        std_rg = float(np.std(r_geom))
                        rho_sp = float(np.corrcoef(hw_sp, r_geom)[0, 1]) if (std_hw >= 0.20 and std_rg >= 0.25) else 1.0
                        stats["spine_half_w_mad"] = round(mad_sp, 4)
                        stats["spine_half_w_rho"] = round(rho_sp, 4)
                        if std_hw >= 0.20 and std_rg >= 0.25:
                            if rho_sp < 0.35 and mad_sp > 2.0:
                                valid, reason = False, f"L3_half_w_uncorrelated(rho={rho_sp:.3f},mad={mad_sp:.3f})"
                        elif mad_sp > 2.0:
                            valid, reason = False, f"L3_half_w_scale_err(mad={mad_sp:.3f}>2.0)"

        # Level 3C: `128×128` tile local collapse audit
        if valid:
            TILE = 128
            n_act = 0
            n_bad = 0
            for y0 in range(0, h, TILE):
                y1 = min(h, y0 + TILE)
                if y1 - y0 < 64 and h >= 128:
                    continue
                for x0 in range(0, w, TILE):
                    x1 = min(w, x0 + TILE)
                    if x1 - x0 < 64 and w >= 128:
                        continue
                    tb = bnd[y0:y1, x0:x1]
                    tie = ink_edge[y0:y1, x0:x1]
                    if int(np.sum(tb >= 0.30)) < 64 or int(np.sum(tie >= 0.30)) < 48:
                        continue
                    n_act += 1
                    tcov = ink_cov[y0:y1, x0:x1]
                    t_mid = float(np.mean((tcov >= 0.35) & (tcov <= 0.65)))
                    t_thr = max(0.30, float(np.percentile(tie, 95.0)))
                    t_med_b = float(np.median(tb[tie >= t_thr]))
                    if t_mid >= 0.55 or t_med_b < 0.28:
                        n_bad += 1

            stats["active_tiles"] = n_act
            stats["bad_tiles"] = n_bad
            if (n_act >= 4 and (n_bad / float(n_act)) > 0.20) or (1 <= n_act < 4 and n_bad == n_act):
                valid, reason = False, f"L3_tile_collapse(bad={n_bad}/{n_act})"

    if not valid and strict:
        raise ValueError(f"Invalid V4 head_ink channels ({reason})")

    if force_21ch_fallback or not valid:
        fb_field = _synthesize_21ch_fallback_field(v4)
        eff_reason = "forced_21ch_fallback" if (valid and force_21ch_fallback) else reason
        return ChannelHealthResult(
            field=fb_field,
            head_ink_valid=valid,
            is_lineless_scene=is_lineless,
            fallback_reason=eff_reason,
            stats=stats,
        )

    return ChannelHealthResult(
        field=v4,
        head_ink_valid=True,
        is_lineless_scene=is_lineless,
        fallback_reason="ok",
        stats=stats,
    )


__all__ = [
    "ChannelHealthResult",
    "validate_and_calibrate_v4_field",
]
