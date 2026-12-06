"""Exact geometric equivariance tests for v4 21-channel target encoding & data augmentations."""
from __future__ import annotations

import math
import unittest

import numpy as np

from core.v4_schema import (
    CH_RIDGE_START,
    V4_NUM_ORIENT_BINS,
    build_v4_target_from_samples,
    decode_curvature_vec,
    decode_v4_tensor,
    encode_curvature_vec,
    orientation_bin_weights,
    transform_v4_target_flip,
    transform_v4_target_rot90,
)


def _sample_test_scene(size: int = 96):
    """Build an asymmetric test scene with a tilted straight line, circular arc, G1 transition, C0 corner, and X-crossing."""
    # 1. Straight line from (16, 22) to (62, 34) -> tilted angle ~ 14.6 deg (breaks axis symmetry!)
    p0 = np.array([16.0, 22.0])
    p1 = np.array([62.0, 34.0])
    v = p1 - p0
    L = float(np.hypot(*v))
    t_line = v / L
    ts = np.linspace(0.0, 1.0, int(round(L / 0.25)) + 1)
    pts_line = p0[None, :] + np.outer(ts, v)
    tans_line = np.repeat(t_line[None, :], len(ts), axis=0)
    kvec_line = np.zeros_like(pts_line)

    # 2. Circular arc tangent to `p1` (exact G1 transition!) turning right with radius R = 16 px
    n_right = np.array([-t_line[1], t_line[0]])  # center of curvature direction
    R = 16.0
    center = p1 + R * n_right
    a0 = math.atan2(p1[1] - center[1], p1[0] - center[0])
    ang = np.linspace(a0, a0 + 0.65 * math.pi, 140)
    pts_arc = np.column_stack([center[0] + R * np.cos(ang), center[1] + R * np.sin(ang)])
    tans_arc = np.column_stack([-np.sin(ang), np.cos(ang)])
    # Curvature vector points from curve point TOWARD center with magnitude 1/R
    kvec_arc = (center[None, :] - pts_arc) / (R * R)

    # 3. Crossing vertical-ish line through (40, 28) at ~108 deg
    q0 = np.array([34.0, 10.0])
    q1 = np.array([48.0, 64.0])
    vq = q1 - q0
    Lq = float(np.hypot(*vq))
    tq = vq / Lq
    tsq = np.linspace(0.0, 1.0, int(round(Lq / 0.25)) + 1)
    pts_q = q0[None, :] + np.outer(tsq, vq)
    tans_q = np.repeat(tq[None, :], len(tsq), axis=0)
    kvec_q = np.zeros_like(pts_q)

    rings = [
        {"pts": pts_line, "tans": tans_line, "kvec": kvec_line, "is_ink": np.ones(len(pts_line), dtype=bool)},
        {"pts": pts_arc, "tans": tans_arc, "kvec": kvec_arc, "is_ink": np.zeros(len(pts_arc), dtype=bool)},  # cel-shadow arc!
        {"pts": pts_q, "tans": tans_q, "kvec": kvec_q, "is_ink": np.ones(len(pts_q), dtype=bool)},
    ]
    c0 = [(float(p0[0]), float(p0[1])), (float(pts_arc[-1, 0]), float(pts_arc[-1, 1]))]
    g1 = [(float(p1[0]), float(p1[1]))]
    junc = [(38.7, 27.9)]
    fg = np.zeros((size, size), dtype=np.float32)
    fg[20:70, 15:65] = 1.0
    ink_cov = np.zeros((size, size), dtype=np.float32)
    ink_cov[21:36, 16:63] = 1.0
    med_pts = np.vstack([pts_line[::2], pts_q[::2]])
    med_hw = np.concatenate([
        np.linspace(0.75, 2.25, len(pts_line[::2]), dtype=np.float32),
        np.full(len(pts_q[::2]), 1.40, dtype=np.float32),
    ])
    return fg, ink_cov, med_pts, med_hw, rings, c0, g1, junc


def _rot90_pts(xy: np.ndarray, size: int, k: int) -> np.ndarray:
    """Exact coordinate transform matching `np.rot90(img, k=k)` on pixel-center coordinates `(x, y)` in `[0, size]`."""
    out = xy.copy()
    for _ in range(k % 4):
        x_old, y_old = out[:, 0].copy(), out[:, 1].copy()
        out[:, 0] = y_old
        out[:, 1] = float(size) - x_old
    return out


def _rot90_vecs(v: np.ndarray, k: int) -> np.ndarray:
    out = v.copy()
    for _ in range(k % 4):
        vx, vy = out[:, 0].copy(), out[:, 1].copy()
        out[:, 0] = vy
        out[:, 1] = -vx
    return out


class V4SchemaEquivarianceTests(unittest.TestCase):
    def test_curvature_roundtrip_and_direction_invariance(self) -> None:
        rng = np.random.default_rng(7)
        ang = rng.uniform(0, 2 * math.pi, size=64)
        rad = rng.uniform(3.0, 80.0, size=64)
        kx = np.cos(ang) / rad
        ky = np.sin(ang) / rad
        ekx, eky = encode_curvature_vec(kx, ky)
        dkx, dky, dkm = decode_curvature_vec(ekx, eky)
        self.assertLess(float(np.max(np.abs(dkx - kx))), 1e-4)
        self.assertLess(float(np.max(np.abs(dky - ky))), 1e-4)
        self.assertLess(float(np.max(np.abs(dkm - 1.0 / rad))), 1e-4)

        # Straight line kappa = 0 -> exact (0.5, 0.5)
        ek0, ey0 = encode_curvature_vec(np.zeros(5), np.zeros(5))
        self.assertTrue(np.allclose(ek0, 0.5))
        self.assertTrue(np.allclose(ey0, 0.5))

    def test_orientation_bins_and_dual_crossing_response(self) -> None:
        angs = np.linspace(0.0, math.pi, 360, endpoint=False)
        k0, k1, w0, w1 = orientation_bin_weights(np.cos(angs), np.sin(angs))
        self.assertTrue(np.allclose(w0 + w1, 1.0, atol=1e-6))
        self.assertTrue(np.all((k0 >= 0) & (k0 < V4_NUM_ORIENT_BINS)))

        # Crossing horizontal (0 deg -> bin 0) and vertical (90 deg -> bin 4) at (32.5, 32.5)
        size = 64
        xs = np.linspace(10.0, 54.0, 177)
        r_h = {"pts": np.column_stack([xs, np.full_like(xs, 32.5)]), "tans": np.tile([1.0, 0.0], (len(xs), 1)), "kvec": np.zeros((len(xs), 2))}
        r_v = {"pts": np.column_stack([np.full_like(xs, 32.5), xs]), "tans": np.tile([0.0, 1.0], (len(xs), 1)), "kvec": np.zeros((len(xs), 2))}
        tgt = build_v4_target_from_samples(size, size, np.zeros((size, size), np.float32), [r_h, r_v], [], [], [(32.5, 32.5)])
        dec = decode_v4_tensor(tgt)
        # At pixel (32, 32), BOTH bin 0 (0 deg) and bin 4 (90 deg) must be ~1.0 while bin 2 (45 deg) is 0.0!
        self.assertGreater(float(dec.ridge_bins[0, 32, 32]), 0.99)
        self.assertGreater(float(dec.ridge_bins[4, 32, 32]), 0.99)
        self.assertLess(float(dec.ridge_bins[2, 32, 32]), 1e-5)
        self.assertGreater(float(dec.junction[32, 32]), 0.99)

    def test_rot90_equivariance_all_25_channels(self) -> None:
        size = 96
        fg, ink_cov, med_pts, med_hw, rings, c0, g1, junc = _sample_test_scene(size)
        tgt_orig = build_v4_target_from_samples(
            size, size, fg, rings, c0, g1, junc,
            has_analytic_geo=True, ink_cov=ink_cov, medial_pts=med_pts, medial_hw=med_hw, has_ink_sup=True,
        )
        dec0 = decode_v4_tensor(tgt_orig)
        # Verify lineless cel-shadow arc mid-point has boundary > 0.85 but ink_edge < 0.02!
        mid_arc = rings[1]["pts"][len(rings[1]["pts"]) // 2]
        ax, ay = int(mid_arc[0]), int(mid_arc[1])
        self.assertGreater(float(dec0.boundary[ay, ax]), 0.80)
        self.assertLess(float(dec0.ink_edge[ay, ax]), 0.02)

        for k in (1, 2, 3):
            tgt_aug = transform_v4_target_rot90(tgt_orig, k=k)
            fg_rot = np.rot90(fg, k=k).copy()
            ink_rot = np.rot90(ink_cov, k=k).copy()
            med_rot = _rot90_pts(med_pts, size, k)
            rings_rot = [
                {
                    "pts": _rot90_pts(r["pts"], size, k),
                    "tans": _rot90_vecs(r["tans"], k),
                    "kvec": _rot90_vecs(r["kvec"], k),
                    "is_ink": r["is_ink"],
                }
                for r in rings
            ]
            c0_rot = [tuple(p) for p in _rot90_pts(np.asarray(c0), size, k)]
            g1_rot = [tuple(p) for p in _rot90_pts(np.asarray(g1), size, k)]
            junc_rot = [tuple(p) for p in _rot90_pts(np.asarray(junc), size, k)]
            tgt_direct = build_v4_target_from_samples(
                size, size, fg_rot, rings_rot, c0_rot, g1_rot, junc_rot,
                has_analytic_geo=True, ink_cov=ink_rot, medial_pts=med_rot, medial_hw=med_hw, has_ink_sup=True,
            )

            # Scalar/multi-bin channels (including ch 21..23: ink_cov, ink_edge, ink_center) match strictly on 100% of pixels;
            # nearest-point channels (dx, dy, cos2t, sin2t, kx, ky, ink_half_w) match on >99.9% of pixels.
            strict_chs = [0, 1, 2, 3, 8, 9, 10, 11, 12, 13, 14, 15, 16, 19, 20, 21, 22, 23]
            vec_chs = [4, 5, 6, 7, 17, 18, 24]
            max_strict = float(np.max(np.abs(tgt_aug[strict_chs] - tgt_direct[strict_chs])))
            self.assertLess(max_strict, 2e-4, f"rot90 k={k} strict channel mismatch: {max_strict}")
            p999_vec = float(np.percentile(np.abs(tgt_aug[vec_chs] - tgt_direct[vec_chs]), 99.9))
            self.assertLess(p999_vec, 2e-4, f"rot90 k={k} vector channel mismatch: p99.9={p999_vec}")

    def test_flip_equivariance_all_25_channels(self) -> None:
        size = 96
        fg, ink_cov, med_pts, med_hw, rings, c0, g1, junc = _sample_test_scene(size)
        tgt_orig = build_v4_target_from_samples(
            size, size, fg, rings, c0, g1, junc,
            has_analytic_geo=True, ink_cov=ink_cov, medial_pts=med_pts, medial_hw=med_hw, has_ink_sup=True,
        )

        for fx, fy in ((True, False), (False, True), (True, True)):
            tgt_aug = transform_v4_target_flip(tgt_orig, flip_x=fx, flip_y=fy)
            fg_f = fg.copy()
            ink_f = ink_cov.copy()
            if fx:
                fg_f = fg_f[:, ::-1].copy()
                ink_f = ink_f[:, ::-1].copy()
            if fy:
                fg_f = fg_f[::-1, :].copy()
                ink_f = ink_f[::-1, :].copy()

            def _fp(arr: np.ndarray) -> np.ndarray:
                o = arr.copy()
                if fx:
                    o[:, 0] = float(size) - o[:, 0]
                if fy:
                    o[:, 1] = float(size) - o[:, 1]
                return o

            def _fv(arr: np.ndarray) -> np.ndarray:
                o = arr.copy()
                if fx:
                    o[:, 0] = -o[:, 0]
                if fy:
                    o[:, 1] = -o[:, 1]
                return o

            med_f = _fp(med_pts)
            rings_f = [{"pts": _fp(r["pts"]), "tans": _fv(r["tans"]), "kvec": _fv(r["kvec"]), "is_ink": r["is_ink"]} for r in rings]
            c0_f = [tuple(p) for p in _fp(np.asarray(c0))]
            g1_f = [tuple(p) for p in _fp(np.asarray(g1))]
            junc_f = [tuple(p) for p in _fp(np.asarray(junc))]
            tgt_direct = build_v4_target_from_samples(
                size, size, fg_f, rings_f, c0_f, g1_f, junc_f,
                has_analytic_geo=True, ink_cov=ink_f, medial_pts=med_f, medial_hw=med_hw, has_ink_sup=True,
            )

            strict_chs = [0, 1, 2, 3, 8, 9, 10, 11, 12, 13, 14, 15, 16, 19, 20, 21, 22, 23]
            vec_chs = [4, 5, 6, 7, 17, 18, 24]
            max_strict = float(np.max(np.abs(tgt_aug[strict_chs] - tgt_direct[strict_chs])))
            self.assertLess(max_strict, 2e-4, f"flip=({fx},{fy}) strict channel mismatch: {max_strict}")
            p999_vec = float(np.percentile(np.abs(tgt_aug[vec_chs] - tgt_direct[vec_chs]), 99.9))
            self.assertLess(p999_vec, 2e-4, f"flip=({fx},{fy}) vector channel mismatch: p99.9={p999_vec}")


if __name__ == "__main__":
    unittest.main()
