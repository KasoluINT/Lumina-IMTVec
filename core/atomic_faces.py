"""Phase F1: V4-Wall-Blocked Bounded-Diameter Atomic Face Growing ("先成面") in pure Python/NumPy.

Replaces pixel-wise global palette quantization (which shatters fine details into 1-px speckles)
with a 4-step vectorized face-first partition at 2x resolution, treating CNN-skeleton strokes
(`skel_2x` & `stroke_body_2x`) as First-Class Citizens:
  1. Interior atomic faces (`bnd < 0.45` and strictly excluding `stroke_body_2x | skel_2x`):
     bounded-diameter 4-connected regions inside smooth fills (never swallows a hairline pixel!)
  2. Clean-wall hugging (`bnd >= 0.45`, strictly excluding CNN strokes): tightly absorbs 1-px edge
     pixels matching an adjacent interior face without crossing V4 walls or touching strokes
  3. Colinear 1-px AA border snap (strictly excluding CNN strokes): snaps strictly colinear
     anti-aliasing pixels between two opposing interior faces
  4. First-class CNN stroke faces + remaining narrow ribbons: groups stroke-body pixels cleanly
     along strokes (`tau_ridge_diam`) so tapering hairlines & outlines start as continuous unified
     faces rather than shattered fragments.
"""
from __future__ import annotations

import numpy as np
from skimage.measure import label as sk_label


def _label_quantized_mask(
    plab_w: np.ndarray,
    mask: np.ndarray,
    step_q: float,
) -> tuple[np.ndarray, int]:
    """Label 4-connected bounded-diameter atomic faces inside `mask` using a uniform OKLab cell grid."""
    h2, w2 = mask.shape
    if not np.any(mask):
        return np.full((h2, w2), -1, dtype=np.int32), 0
    inv_s = 1.0 / max(float(step_q), 1e-4)
    q0 = np.clip(np.rint(plab_w[:, :, 0] * inv_s).astype(np.int64), 0, 255)
    q1 = np.clip(np.rint((plab_w[:, :, 1] + 2.0) * inv_s).astype(np.int64), 0, 511)
    q2 = np.clip(np.rint((plab_w[:, :, 2] + 2.0) * inv_s).astype(np.int64), 0, 511)
    keys = np.where(mask, ((q0 << 18) | (q1 << 9) | q2) + 1, 0)
    _, inv = np.unique(keys.ravel(), return_inverse=True)
    grid = np.where(mask, inv.reshape(h2, w2).astype(np.int32) + 1, 0)
    cc = sk_label(grid, background=0, connectivity=1).astype(np.int32)
    n_cc = int(cc.max())
    return cc - 1, n_cc


def _compute_face_means(
    face_id: np.ndarray,
    values: np.ndarray,
    n_faces: int,
) -> np.ndarray:
    """Compute exact per-face mean of `(H, W, C)` float values over pixels with `face_id >= 0`."""
    fl = face_id.ravel()
    valid = fl >= 0
    c_dim = values.shape[2]
    means = np.zeros((n_faces, c_dim), dtype=np.float32)
    if not np.any(valid):
        return means
    fl_v = fl[valid]
    val_v = values.reshape(-1, c_dim)[valid].astype(np.float64)
    cnt = np.maximum(np.bincount(fl_v, minlength=n_faces).astype(np.float64), 1.0)
    for c in range(c_dim):
        means[:, c] = (np.bincount(fl_v, weights=val_v[:, c], minlength=n_faces) / cnt).astype(np.float32)
    return means


def grow_atomic_faces_2x(
    plab_w: np.ndarray,
    sr_srgb: np.ndarray,
    bnd_2x: np.ndarray,
    ic_2x: np.ndarray | None,
    *,
    skel_2x: np.ndarray | None = None,
    stroke_body_2x: np.ndarray | None = None,
    tau_step: float = 0.040,
    tau_diam: float = 0.036,
    tau_ridge_diam: float = 0.150,
    wall_bnd_thr: float = 0.45,
    ridge_ic_protect: float = 0.26,
) -> tuple[np.ndarray, int]:
    """Build 4-connected V4-wall-blocked atomic faces at 2x resolution with First-Class CNN Stroke isolation."""
    from .subpixel_accel_cpp import grow_atomic_faces_cpp

    res_cpp = grow_atomic_faces_cpp(
        plab_w,
        sr_srgb,
        bnd_2x,
        ic_2x,
        skel_2x=skel_2x,
        stroke_body_2x=stroke_body_2x,
        tau_step=tau_step,
        tau_diam=tau_diam,
        tau_ridge_diam=tau_ridge_diam,
        wall_bnd_thr=wall_bnd_thr,
        ridge_ic_protect=ridge_ic_protect,
    )
    if res_cpp is not None:
        return res_cpp

    h2, w2 = bnd_2x.shape
    ic = ic_2x if ic_2x is not None else np.zeros((h2, w2), dtype=np.float32)

    # First-class stroke reservation mask: never swallowed by interior fill faces during F1
    if stroke_body_2x is not None:
        stroke_reserve = stroke_body_2x | (skel_2x if skel_2x is not None else False)
    elif skel_2x is not None:
        stroke_reserve = skel_2x
    else:
        stroke_reserve = np.zeros((h2, w2), dtype=bool)
    non_stroke_guard = (~stroke_reserve) & (ic < float(ridge_ic_protect))

    # --- Pass 1: Interior faces (`bnd < wall_bnd_thr` and strictly outside First-Class strokes) ---
    interior = (bnd_2x < float(wall_bnd_thr)) & (~stroke_reserve)
    out_face, n_faces = _label_quantized_mask(plab_w, interior, step_q=max(float(tau_diam) * 0.90, 0.020))

    # --- Pass 1b: Clean-wall hugging (`bnd >= 0.45` and NOT a CNN stroke, 2 passes) ---
    if n_faces > 0:
        wall_step2 = (0.65 * float(tau_step)) ** 2
        wall_diam2 = (0.65 * float(tau_diam)) ** 2
        for _ in range(2):
            unassigned = (out_face < 0) & non_stroke_guard
            if not np.any(unassigned):
                break
            face_plab = _compute_face_means(out_face, plab_w, n_faces)
            best_f = np.full((h2, w2), -1, dtype=np.int32)
            best_d2 = np.full((h2, w2), 1e30, dtype=np.float32)
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                y0_s = max(0, -dy)
                y1_s = h2 - max(0, dy)
                x0_s = max(0, -dx)
                x1_s = w2 - max(0, dx)
                u_slice = unassigned[y0_s:y1_s, x0_s:x1_s]
                nb_f = out_face[y0_s + dy : y1_s + dy, x0_s + dx : x1_s + dx]
                cand = u_slice & (nb_f >= 0)
                if not np.any(cand):
                    continue
                cy, cx = np.nonzero(cand)
                gy, gx = y0_s + cy, x0_s + cx
                nf = nb_f[cy, cx]
                q_p = plab_w[gy, gx]
                nb_p = plab_w[gy + dy, gx + dx]
                ds2 = np.sum((q_p - nb_p) ** 2, axis=1)
                dm2 = np.sum((q_p - face_plab[nf]) ** 2, axis=1)
                ok = (ds2 <= wall_step2) & (dm2 <= wall_diam2)
                if not np.any(ok):
                    continue
                gy, gx, nf, dm2 = gy[ok], gx[ok], nf[ok], dm2[ok]
                better = dm2 < best_d2[gy, gx]
                if np.any(better):
                    best_d2[gy[better], gx[better]] = dm2[better]
                    best_f[gy[better], gx[better]] = nf[better]
            hugged = best_f >= 0
            if not np.any(hugged):
                break
            out_face[hugged] = best_f[hugged]

    # --- Pass 2a: Strictly colinear 1-px AA border snap (never touches CNN strokes) ---
    if n_faces > 1:
        for _ in range(2):
            unassigned = (out_face < 0) & non_stroke_guard
            if not np.any(unassigned):
                break
            face_rgb = _compute_face_means(out_face, sr_srgb, n_faces)
            best_f = np.full((h2, w2), -1, dtype=np.int32)
            best_d2 = np.full((h2, w2), 1e30, dtype=np.float32)

            for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
                y0, y1 = abs(dy), h2 - abs(dy)
                x0, x1 = abs(dx), w2 - abs(dx)
                if y1 <= y0 or x1 <= x0:
                    continue
                u_m = unassigned[y0:y1, x0:x1]
                f1 = out_face[y0 - dy : y1 - dy, x0 - dx : x1 - dx]
                f2 = out_face[y0 + dy : y1 + dy, x0 + dx : x1 + dx]
                cand = u_m & (f1 >= 0) & (f2 >= 0) & (f1 != f2)
                if not np.any(cand):
                    continue
                cy, cx = np.nonzero(cand)
                id1 = f1[cy, cx]
                id2 = f2[cy, cx]
                a = face_rgb[id1]
                b = face_rgb[id2]
                u = sr_srgb[y0 + cy, x0 + cx]
                v = b - a
                v2 = np.sum(v * v, axis=1)
                t = np.sum((u - a) * v, axis=1) / np.maximum(v2, 1e-6)
                proj = a + np.clip(t, 0.0, 1.0)[:, None] * v
                perp2 = np.sum((u - proj) ** 2, axis=1)
                ok = (v2 >= 0.008) & (t > 0.04) & (t < 0.96) & (perp2 <= 0.014 * v2)
                if not np.any(ok):
                    continue
                cy, cx, id1, id2 = cy[ok], cx[ok], id1[ok], id2[ok]
                u_ok, a_ok, b_ok = u[ok], a[ok], b[ok]
                d1 = np.sum((u_ok - a_ok) ** 2, axis=1)
                d2 = np.sum((u_ok - b_ok) ** 2, axis=1)
                pick = np.where(d1 <= d2, id1, id2)
                pd = np.minimum(d1, d2)
                gy, gx = y0 + cy, x0 + cx
                better = pd < best_d2[gy, gx]
                if np.any(better):
                    best_d2[gy[better], gx[better]] = pd[better]
                    best_f[gy[better], gx[better]] = pick[better]

            snapped = best_f >= 0
            if not np.any(snapped):
                break
            out_face[snapped] = best_f[snapped]

    # --- Pass 2b: First-Class CNN Stroke Faces + Remaining Non-Stroke Ribbons ---
    rem = out_face < 0
    if np.any(rem):
        is_stroke = rem & (stroke_reserve | (ic >= 0.22))
        is_ribbon = rem & (~is_stroke)
        for mask, step_q in (
            (is_stroke, max(float(tau_ridge_diam) * 0.62, 0.065)),
            (is_ribbon, max(float(tau_diam) * 1.40, 0.030)),
        ):
            cc_sub, n_sub = _label_quantized_mask(plab_w, mask, step_q=step_q)
            if n_sub > 0:
                out_face[mask] = cc_sub[mask] + n_faces
                n_faces += n_sub

    return out_face, n_faces
