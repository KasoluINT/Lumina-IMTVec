from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import unittest

import cv2
import numpy as np

from benchmarks.layered_golden_bench import bidirectional_chamfer_and_p95
from core.layered.halfedge_compiler import _compile_disjoint_planar_color_shapes, _extract_component_bezier_shapes
from core.v4_schema import DecodedV4Field


ROOT = Path(__file__).resolve().parents[1]


def _synthetic_v4(h: int, w: int) -> DecodedV4Field:
    z = np.zeros((h, w), dtype=np.float32)
    yg, xg = np.mgrid[0:h, 0:w].astype(np.float32)
    ang = np.arctan2(yg - h * 0.5, xg - w * 0.5)
    tx = (-np.sin(ang)).astype(np.float32)
    ty = np.cos(ang).astype(np.float32)
    rb = np.zeros((8, h, w), dtype=np.float32)
    rb[:, 12:-12, 12:-12] = 0.65
    return DecodedV4Field(
        boundary=np.full((h, w), 0.7, dtype=np.float32),
        fg_cov=np.full((h, w), 0.8, dtype=np.float32),
        corner=z.copy(),
        slit=z.copy(),
        dx=z.copy(),
        dy=z.copy(),
        tx=tx,
        ty=ty,
        thickness=np.full((h, w), 6.0, dtype=np.float32),
        ridge_bins=rb,
        kx=z.copy(),
        ky=z.copy(),
        kappa_mag=np.full((h, w), 0.03, dtype=np.float32),
        g1=z.copy(),
        junction=z.copy(),
        ink_cov=np.full((h, w), 0.5, dtype=np.float32),
        ink_edge=z.copy(),
        ink_center=z.copy(),
        ink_half_w=np.full((h, w), 2.4, dtype=np.float32),
    )


class TestPlanarHalfedgeCppKernel(unittest.TestCase):
    def test_cpp_vs_python_ring_and_halfedge_equivalence(self) -> None:
        h, w = 96, 96
        h2, w2 = h * 2, w * 2
        v4 = _synthetic_v4(h, w)

        # 1. Closed ring + hole equivalence (`_extract_component_bezier_shapes`)
        field_2x = np.zeros((h2, w2), dtype=np.float32)
        cv2.circle(field_2x, (w, h), 62, 1.0, -1)
        cv2.circle(field_2x, (w, h), 34, 0.0, -1)
        field_2x = cv2.GaussianBlur(field_2x, (5, 5), 0.8)

        res_py, sn_py = _extract_component_bezier_shapes(
            field_2x, 0, 0, v4.corner, w, h, tol=0.30, v4=v4, use_cpp=False,
        )
        res_cpp, sn_cpp = _extract_component_bezier_shapes(
            field_2x, 0, 0, v4.corner, w, h, tol=0.30, v4=v4, use_cpp=True,
        )
        self.assertEqual(len(res_py), len(res_cpp))
        self.assertEqual(sn_py, sn_cpp)
        pts_py = np.vstack([res_py[0][0].sample(0.35), res_py[0][1][0].sample(0.35)])
        pts_cpp = np.vstack([res_cpp[0][0].sample(0.35), res_cpp[0][1][0].sample(0.35)])
        _, p95_ring = bidirectional_chamfer_and_p95(pts_py, pts_cpp)
        self.assertLess(p95_ring, 0.05)

        # 2. Multi-region shared half-edge planar graph equivalence (`_compile_disjoint_planar_color_shapes`)
        planar_reg = np.full((h2, w2), -1, dtype=np.int32)
        cv2.rectangle(planar_reg, (24, 24), (168, 168), 0, -1)
        cv2.circle(planar_reg, (96, 96), 44, 1, -1)
        planar_reg[24:96, 96:168] = np.where(planar_reg[24:96, 96:168] == 0, 2, planar_reg[24:96, 96:168])
        hexes = ["#ef4444", "#3b82f6", "#eab308"]

        sh_py, csn_py = _compile_disjoint_planar_color_shapes(
            planar_reg, hexes, v4.corner, w, h, tol=0.28, hm_1x=v4.boundary, v4=v4, use_cpp=False,
        )
        sh_cpp, csn_cpp = _compile_disjoint_planar_color_shapes(
            planar_reg, hexes, v4.corner, w, h, tol=0.28, hm_1x=v4.boundary, v4=v4, use_cpp=True,
        )
        self.assertEqual(len(sh_py), len(sh_cpp))
        self.assertEqual(csn_py, csn_cpp)
        all_py = np.vstack([
            np.vstack([s.outer_path.sample(0.35)] + [hp.sample(0.35) for hp in s.hole_paths])
            for s in sh_py
        ])
        all_cpp = np.vstack([
            np.vstack([s.outer_path.sample(0.35)] + [hp.sample(0.35) for hp in s.hole_paths])
            for s in sh_cpp
        ])
        _, p95_he = bidirectional_chamfer_and_p95(all_py, all_cpp)
        self.assertLess(p95_he, 0.05)

    def test_damped_fallback_projection_equivalence_and_ridge_disable(self) -> None:
        h, w = 80, 80
        h2, w2 = h * 2, w * 2
        v4 = _synthetic_v4(h, w)
        # Corrupt `ridge_bins` with zeros while setting a clean radial `(dx, dy)` + `boundary` crest:
        # `head_ink_valid=False` must ignore `ridge_bins` and match between Python and C++17 (< 0.01 px).
        v4.ridge_bins.fill(0.0)
        v4.dx[:, :] = 0.28
        v4.dy[:, :] = -0.22
        v4.boundary[:, :] = 0.75

        planar_reg = np.full((h2, w2), -1, dtype=np.int32)
        cv2.circle(planar_reg, (w, h), 44, 0, -1)
        hexes = ["#dc2626"]

        sh_py, sn_py = _compile_disjoint_planar_color_shapes(
            planar_reg, hexes, v4.corner, w, h, tol=0.28, hm_1x=v4.boundary, v4=v4,
            head_ink_valid=False, use_cpp=False,
        )
        sh_cpp, sn_cpp = _compile_disjoint_planar_color_shapes(
            planar_reg, hexes, v4.corner, w, h, tol=0.28, hm_1x=v4.boundary, v4=v4,
            head_ink_valid=False, use_cpp=True,
        )
        self.assertEqual(len(sh_py), len(sh_cpp))
        self.assertEqual(sn_py, sn_cpp)
        self.assertGreaterEqual(sn_cpp, 1)
        _, p95_fb = bidirectional_chamfer_and_p95(sh_py[0].outer_path.sample(0.35), sh_cpp[0].outer_path.sample(0.35))
        self.assertLess(p95_fb, 0.01)

    def test_multiprocess_concurrent_ensure_dll_lock_safety(self) -> None:
        code = "from core.field_tracer_cpp import _ensure_dll; lib = _ensure_dll(); assert lib is not None; print('OK')"
        procs = [
            subprocess.Popen(
                [sys.executable, "-B", "-c", code],
                cwd=str(ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            for _ in range(4)
        ]
        for p in procs:
            out, err = p.communicate(timeout=60)
            self.assertEqual(p.returncode, 0, msg=err)
            self.assertIn("OK", out)


if __name__ == "__main__":
    unittest.main()
