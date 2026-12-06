"""Unit tests verifying v2 Boundary-Contour + `fill` (`M...C/L...Z` + `evenodd`) & M3 Outlined-Shape contracts."""
from __future__ import annotations

import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from benchmarks.audit_boundary import audit_anti_cheat_fill_svg, parse_filled_shapes_svg
from core.bezier import fit_piecewise_bezier, parse_svg_d_points
from core.pipeline import vectorize_image
from core.svg_io import render_svg_rgba
from g0_pretrain.boundary_corpus_gen import (
    _clean_poly,
    _crescent_poly,
    _star_in_circle_emblem,
    _star_poly,
    generate_boundary_scene,
    polygon_to_svg_record,
)


class BoundaryFillContractTests(unittest.TestCase):
    def test_circle_ring_is_exact_four_cubics_per_loop(self) -> None:
        th = np.linspace(0.0, 2 * math.pi, 180)
        pts = np.column_stack([150 + 65 * np.cos(th), 150 + 65 * np.sin(th)])
        bp = fit_piecewise_bezier(pts, closed=True)
        _, counts = parse_svg_d_points(bp.to_svg_d())
        self.assertEqual(counts, {"M": 1, "L": 0, "C": 4, "Z": 1, "other": 0})

    def test_spineless_crescent_and_star_circle_emblem_serialize_evenodd(self) -> None:
        rng = np.random.default_rng(42)
        cresc = _crescent_poly(160.0, 160.0, 70.0, rng)
        rec_c = polygon_to_svg_record(cresc, (255, 255, 255))
        self.assertIsNotNone(rec_c)
        self.assertFalse(rec_c["evenodd"])
        self.assertGreaterEqual(len(rec_c["corners"]), 2)

        emblem = _star_in_circle_emblem(192.0, 192.0, 96.0, rng)
        rec_e = polygon_to_svg_record(emblem, (255, 255, 255))
        self.assertIsNotNone(rec_e)
        self.assertTrue(rec_e["evenodd"])
        self.assertGreaterEqual(rec_e["holes"], 5)

    def test_cross_color_occlusion_keeps_upper_whole_and_splits_lower(self) -> None:
        sc = generate_boundary_scene(seed=77003, tier=3, size=384)
        self.assertGreaterEqual(sc["shape_count"], 2)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "s.svg"
            p.write_text(sc["render_svg"], encoding="utf-8")
            self.assertEqual(audit_anti_cheat_fill_svg(p), [])
            parsed = parse_filled_shapes_svg(p)
            self.assertEqual(parsed["invalid_paths"], [])
            self.assertEqual(parsed["polyline_spam_paths"], [])

    def test_end_to_end_pipeline_restores_crescent_with_high_iou(self) -> None:
        rng = np.random.default_rng(1234)
        cresc = _crescent_poly(192.0, 192.0, 82.0, rng)
        rec = polygon_to_svg_record(cresc, (255, 255, 255))
        svg = (
            f"<svg xmlns='http://www.w3.org/2000/svg' width='384' height='384' viewBox='0 0 384 384'>"
            f"<rect x='0' y='0' width='384' height='384' fill='#000000'/>"
            f"<path d='{rec['d']}' fill='#ffffff'/></svg>"
        )
        rgb = render_svg_rgba(svg, 384, 384)[:, :, :3].copy()
        out = vectorize_image(rgb)
        self.assertEqual(len(out.shapes), 1)
        ren = render_svg_rgba(out.vector_svg, 384, 384)[:, :, :3]
        inter = int(np.sum((rgb[:, :, 0] > 127) & (ren[:, :, 0] > 127)))
        union = int(np.sum((rgb[:, :, 0] > 127) | (ren[:, :, 0] > 127)))
        self.assertGreater(inter / max(union, 1), 0.99)

    def test_outlined_shape_extracts_both_fill_and_closed_outline_ring(self) -> None:
        # Warm peach star wrapped in a 2.8 px warm dark-brown outline (`#441e1a` like real_15!)
        s_outer = _star_poly(192.0, 192.0, 108.0, 48.0, 5, 12.0)
        s_inner = _clean_poly(s_outer.buffer(-2.8, join_style="mitre"))[0]
        s_outline = _clean_poly(s_outer.difference(s_inner))[0]
        rec_fill = polygon_to_svg_record(s_inner.buffer(1.4, join_style="mitre"), (238, 188, 168))
        rec_out = polygon_to_svg_record(s_outline, (68, 30, 26))
        svg = (
            "<svg xmlns='http://www.w3.org/2000/svg' width='384' height='384' viewBox='0 0 384 384'>"
            "<rect x='0' y='0' width='384' height='384' fill='#ffffff'/>"
            f"<path d='{rec_fill['d']}' fill='{rec_fill['fill']}'/>"
            f"<path d='{rec_out['d']}' fill='{rec_out['fill']}' fill-rule='evenodd'/>"
            "</svg>"
        )
        rgb = render_svg_rgba(svg, 384, 384)[:, :, :3].copy()
        out = vectorize_image(rgb)
        self.assertEqual(len(out.shapes), 2)
        self.assertEqual(sum(len(s.holes_vis) for s in out.shapes), 1)


if __name__ == "__main__":
    unittest.main()
