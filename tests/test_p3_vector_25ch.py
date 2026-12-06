from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image

from benchmarks.audit_boundary import parse_filled_shapes_svg
from benchmarks.layered_hope_audit import _audit_color_layer_disjointness
from core.layered.halfedge_compiler import _compile_ring_smooth_g1
from core.layered.vector_snap import _pin_planar_junctions_subpixel
from core.layered_vec import vectorize_image_layered
from core.v4_schema import DecodedV4Field


ROOT = Path(__file__).resolve().parents[1]


class TestP3Vector25ChannelIntegration(unittest.TestCase):
    def test_rounded_card_g1_transitions_emit_ripple_free_straight_lines(self) -> None:
        w, h = 240, 180
        # Build analytical rounded-rectangle contour (x in [30, 210], y in [25, 155], R = 24 px)
        r = 24.0
        x0, x1, y0, y1 = 30.0, 210.0, 25.0, 155.0
        pts_list: list[np.ndarray] = []
        # Top straight
        pts_list.append(np.column_stack([np.linspace(x0 + r, x1 - r, 90, endpoint=False), np.full(90, y0)]))
        # Top-right arc (-pi/2 -> 0)
        th = np.linspace(-0.5 * np.pi, 0.0, 40, endpoint=False)
        pts_list.append(np.column_stack([x1 - r + r * np.cos(th), y0 + r + r * np.sin(th)]))
        # Right straight
        pts_list.append(np.column_stack([np.full(60, x1), np.linspace(y0 + r, y1 - r, 60, endpoint=False)]))
        # Bottom-right arc (0 -> pi/2)
        th = np.linspace(0.0, 0.5 * np.pi, 40, endpoint=False)
        pts_list.append(np.column_stack([x1 - r + r * np.cos(th), y1 - r + r * np.sin(th)]))
        # Bottom straight
        pts_list.append(np.column_stack([np.linspace(x1 - r, x0 + r, 90, endpoint=False), np.full(90, y1)]))
        # Bottom-left arc (pi/2 -> pi)
        th = np.linspace(0.5 * np.pi, np.pi, 40, endpoint=False)
        pts_list.append(np.column_stack([x0 + r + r * np.cos(th), y1 - r + r * np.sin(th)]))
        # Left straight
        pts_list.append(np.column_stack([np.full(60, x0), np.linspace(y1 - r, y0 + r, 60, endpoint=False)]))
        # Top-left arc (pi -> 3pi/2)
        th = np.linspace(np.pi, 1.5 * np.pi, 40, endpoint=False)
        pts_list.append(np.column_stack([x0 + r + r * np.cos(th), y0 + r + r * np.sin(th)]))
        ring = np.vstack(pts_list)

        z = np.zeros((h, w), dtype=np.float32)
        g1 = np.zeros((h, w), dtype=np.float32)
        km = np.zeros((h, w), dtype=np.float32)
        for gx, gy in (
            (x0 + r, y0), (x1 - r, y0), (x1, y0 + r), (x1, y1 - r),
            (x1 - r, y1), (x0 + r, y1), (x0, y1 - r), (x0, y0 + r),
        ):
            cv2.circle(g1, (int(round(gx)), int(round(gy))), 3, 0.85, -1)
        for cx, cy in ((x1 - r, y0 + r), (x1 - r, y1 - r), (x0 + r, y1 - r), (x0 + r, y0 + r)):
            cv2.circle(km, (int(round(cx)), int(round(cy))), int(r + 4), float(1.0 / r), 6)

        v4 = DecodedV4Field(
            boundary=z, fg_cov=z, corner=z, slit=z, dx=z, dy=z,
            tx=np.ones((h, w), dtype=np.float32), ty=z.copy(),
            thickness=z, ridge_bins=np.zeros((8, h, w), dtype=np.float32),
            kx=z, ky=z, kappa_mag=km, g1=g1, junction=z,
            ink_cov=z, ink_edge=z, ink_center=z, ink_half_w=z,
        )
        bp, _ = _compile_ring_smooth_g1(ring, z, w, h, tol=0.28, v4=v4)
        self.assertIsNotNone(bp)
        assert bp is not None
        l_segs = [s for s in bp.segments if s.kind == "L"]
        self.assertGreaterEqual(len(l_segs), 4, f"Expected 4 straight L sides on rounded card, got {len(l_segs)}")

    def test_junction_pinning_preserves_cyclic_incident_order(self) -> None:
        w, h = 64, 64
        stride = 2 * w + 1
        # 3-way interior junction at (32.0, 32.0) -> 2x vertex (64, 64)
        jv = 64 * stride + 64
        v_up = 56 * stride + 64
        v_dl = 70 * stride + 56
        v_dr = 70 * stride + 72
        chains = [
            ([jv, 62 * stride + 64, 60 * stride + 64, 58 * stride + 64, v_up], 0, 1, False),
            ([jv, 66 * stride + 62, 68 * stride + 60, 69 * stride + 58, v_dl], 1, 2, False),
            ([jv, 66 * stride + 66, 68 * stride + 68, 69 * stride + 70, v_dr], 2, 0, False),
        ]
        z = np.zeros((h, w), dtype=np.float32)
        bnd = z.copy()
        junc = z.copy()
        dx = z.copy()
        dy = z.copy()
        bnd[31:34, 31:34] = 0.90
        junc[31:34, 31:34] = 0.85
        # True subpixel junction shifted by (+0.22, -0.18) from (32.0, 32.0) -> (32.22, 31.82)
        yg, xg = np.mgrid[0:h, 0:w].astype(np.float32)
        dx[30:35, 30:35] = 32.22 - (xg[30:35, 30:35] + 0.5)
        dy[30:35, 30:35] = 31.82 - (yg[30:35, 30:35] + 0.5)

        v4 = DecodedV4Field(
            boundary=bnd, fg_cov=np.ones_like(z), corner=z, slit=z, dx=dx, dy=dy,
            tx=np.ones_like(z), ty=z.copy(), thickness=z, ridge_bins=np.zeros((8, h, w), dtype=np.float32),
            kx=z, ky=z, kappa_mag=z, g1=z, junction=junc,
            ink_cov=z, ink_edge=z, ink_center=z, ink_half_w=z,
        )
        junc_xy, pinned = _pin_planar_junctions_subpixel([jv], chains, stride, w, h, v4)
        self.assertIn(jv, pinned)
        self.assertLess(float(np.hypot(*(junc_xy[jv] - np.array([32.22, 31.82])))), 0.12)

    def test_end_to_end_25ch_vector_snapping_and_disjoint_invariants(self) -> None:
        src_p = ROOT / "outputs/M4_V4_Cavities/Group2_Outlined_G8_G9/G8_overlap/source.png"
        if not src_p.is_file():
            self.skipTest("G8_overlap fixture missing")
        rgb = np.asarray(Image.open(src_p).convert("RGB"))
        h, w = rgb.shape[:2]
        res = vectorize_image_layered(rgb)
        self.assertGreater(res.metrics["vector_snapped_chains"], 0)
        root_el = ET.fromstring(res.svg_text)
        fg_paths = [el for el in root_el.iter() if el.tag.endswith("path") and el.get("data-layer") in ("color", "ink")]
        self.assertTrue(all(el.get("stroke") == el.get("fill") for el in fg_paths))
        with tempfile.TemporaryDirectory() as td:
            svg_p = Path(td) / "g8.svg"
            svg_p.write_text(res.svg_text, encoding="utf-8")
            parsed = parse_filled_shapes_svg(svg_p)
            disj = _audit_color_layer_disjointness(svg_p, w, h)
            self.assertEqual(disj["color_overlap_area_px2"], 0.0)
            self.assertEqual(len(parsed["cheat_errors"]), 0)
            self.assertGreaterEqual(parsed["total_line_L"], 12)


if __name__ == "__main__":
    unittest.main()
