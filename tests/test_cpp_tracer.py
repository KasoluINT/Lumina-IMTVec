"""Unit tests for the native C++17 21-channel field tracer (`core.field_tracer_cpp`)."""
import unittest

import numpy as np

from core.field_tracer import build_v4_traced_canvas
from core.v4_schema import build_v4_target_from_samples, decode_v4_tensor
from g0_pretrain.analytic_corpus_gen import generate_analytic_scene


class CppFieldTracerTests(unittest.TestCase):
    def test_cpp_tracer_tracks_rounded_card_and_intersections(self):
        scene = generate_analytic_scene(seed=40001, category="rounded_cards", size=256)
        tgt = build_v4_target_from_samples(
            256, 256, scene["fg_cov"], scene["visible_rings"],
            scene["c0_corners"], scene["g1_points"], scene["junction_points"],
            has_analytic_geo=True,
        )
        v4 = decode_v4_tensor(tgt)
        tc_cpp = build_v4_traced_canvas(v4, bezier_tol=0.32, use_cpp=True)
        self.assertGreaterEqual(len(tc_cpp.compiled_curves), 8)
        self.assertGreaterEqual(tc_cpp.straight_line_count, 4)
        errs = [cc.max_compile_err_px for cc in tc_cpp.compiled_curves]
        self.assertLessEqual(float(np.median(errs)), 0.35)
        self.assertLessEqual(float(np.max(errs)), 1.50)


if __name__ == "__main__":
    unittest.main()
