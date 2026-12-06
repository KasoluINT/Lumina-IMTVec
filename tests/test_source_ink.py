from __future__ import annotations

import unittest
import cv2
import numpy as np

from core.cavity_color import srgb_to_oklab, srgb_to_linear, _unmix_or_unify_ink_color
from core.layered.source_ink import source_dark_line_support, recover_source_ink_colour


class TestSourceInkEvidence(unittest.TestCase):
    def support(self, rgb, *, scale=2.0):
        h, w = rgb.shape[:2]
        tx = np.zeros((h, w), dtype=np.float32)
        ty = np.ones((h, w), dtype=np.float32)
        return source_dark_line_support(srgb_to_oklab(rgb), tx, ty,
                                        np.ones_like(tx), source_scale=scale)

    def test_unoutlined_material_step_is_not_ink(self):
        rgb = np.full((96, 96, 3), [245, 242, 232], dtype=np.uint8)
        rgb[:, :48] = [94, 103, 143]
        support = self.support(rgb)
        self.assertFalse(support[20:76, 44:52].any())

    def test_soft_material_step_is_not_ink(self):
        rgb = np.full((96, 96, 3), [245, 242, 232], dtype=np.uint8)
        rgb[:, :48] = [94, 103, 143]
        rgb = cv2.GaussianBlur(rgb, (7, 7), 1.1)
        self.assertFalse(self.support(rgb)[20:76, 44:52].any())

    def test_bright_print_has_no_dark_edge(self):
        rgb = np.full((96, 96, 3), [94, 103, 143], dtype=np.uint8)
        rgb[:, 44:52] = [239, 235, 211]
        self.assertFalse(self.support(rgb)[20:76, 40:56].any())

    def test_grey_pencil_valley_is_retained(self):
        rgb = np.full((96, 96, 3), 245, dtype=np.uint8)
        rgb[:, 47:49] = 150
        self.assertTrue(self.support(rgb)[20:76, 47:49].all())

    def test_black_outline_between_different_materials_is_retained(self):
        rgb = np.full((96, 96, 3), [245, 242, 232], dtype=np.uint8)
        rgb[:, :48] = [94, 103, 143]
        rgb[:, 47:50] = [18, 15, 23]
        self.assertTrue(self.support(rgb)[20:76, 47:50].all())

    def test_black_junction_remains_connected(self):
        rgb = np.full((96, 96, 3), 245, dtype=np.uint8)
        rgb[20:76, 47:50] = 20
        rgb[47:50, 20:76] = 20
        support = self.support(rgb)
        self.assertTrue(support[47:50, 20:76].all())
        self.assertTrue(support[20:76, 47:50].all())

    def test_blue_grey_blend_ray_cannot_create_black_without_dark_core(self):
        rgb = np.array([85, 89, 111], dtype=np.uint8)
        bg = np.array([240, 240, 244], dtype=np.uint8)
        anchor = np.array([16, 15, 21], dtype=np.uint8)
        lin = srgb_to_linear(anchor[None])[0]
        lab = srgb_to_oklab(anchor[None, None])[0, 0]
        core = srgb_to_oklab(np.tile(rgb, (12, 1))[None])[0]
        old = _unmix_or_unify_ink_color(rgb, bg, anchor, lin, lab)
        self.assertLess(int(old.max()), 32, 'Fixture should exercise the previous black promotion')
        result = recover_source_ink_colour(rgb, bg, anchor, lin, lab, core)
        np.testing.assert_array_equal(result, rgb)

    def test_source_black_still_uses_ink_anchor(self):
        rgb = np.array([23, 22, 26], dtype=np.uint8)
        bg = np.array([240, 240, 244], dtype=np.uint8)
        anchor = np.array([16, 15, 21], dtype=np.uint8)
        lin = srgb_to_linear(anchor[None])[0]
        lab = srgb_to_oklab(anchor[None, None])[0, 0]
        core = srgb_to_oklab(np.tile(rgb, (12, 1))[None])[0]
        result = recover_source_ink_colour(rgb, bg, anchor, lin, lab, core)
        np.testing.assert_array_equal(result, anchor)


if __name__ == '__main__':
    unittest.main()
