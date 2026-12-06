from __future__ import annotations

import unittest
import cv2
import numpy as np

from core.cavity_color import srgb_to_oklab
from core.layered.source_accents import source_colour_accent_ids
from core.layered.color_seams import _prune_weak_heatmap_color_seams_2x


class TestSourceColourAccents(unittest.TestCase):
    def fixture(self, accent=(250, 231, 224)):
        labels = np.ones((96, 96), dtype=np.int32)
        cv2.circle(labels, (48, 48), 13, 2, -1)
        rgb = np.full((96, 96, 3), (255, 251, 248), dtype=np.uint8)
        rgb[labels == 2] = accent
        lab = srgb_to_oklab(rgb)
        colours = np.zeros((3, 3), dtype=np.float32)
        colours[1] = np.median(lab[labels == 1], axis=0)
        colours[2] = np.median(lab[labels == 2], axis=0)
        areas = np.bincount(labels.ravel())
        return labels, lab, colours, areas, {1: [2], 2: [1]}

    def test_pale_chromatic_accent_is_protected(self):
        args = self.fixture()
        self.assertEqual(source_colour_accent_ids(*args), {2})

    def test_cool_accent_is_also_protected(self):
        args = self.fixture((230, 241, 251))
        self.assertEqual(source_colour_accent_ids(*args), {2})

    def test_luminance_only_spot_is_not_protected(self):
        labels, lab, colours, areas, neighbours = self.fixture()
        colours[2] = colours[1]
        colours[2, 0] -= 0.045
        lab[labels == 2] = colours[2]
        self.assertEqual(source_colour_accent_ids(labels, lab, colours, areas, neighbours), set())

    def test_incoherent_colour_noise_is_not_protected(self):
        labels, lab, colours, areas, neighbours = self.fixture()
        rng = np.random.default_rng(61)
        lab[labels == 2] += rng.uniform(-0.07, 0.07, (int((labels == 2).sum()), 3))
        self.assertEqual(source_colour_accent_ids(labels, lab, colours, areas, neighbours), set())

    def test_dark_material_texture_is_not_protected(self):
        labels, lab, colours, areas, neighbours = self.fixture()
        lab[:, :, 0] -= 0.5
        colours[1:, 0] -= 0.5
        self.assertEqual(source_colour_accent_ids(labels, lab, colours, areas, neighbours), set())

    def test_source_accent_survives_zero_heatmap_seam(self):
        labels, lab, colours, areas, neighbours = self.fixture()
        protected = source_colour_accent_ids(labels, lab, colours, areas, neighbours)
        palette_grid = labels - 1
        island_mask = np.isin(labels, list(protected))
        output = _prune_weak_heatmap_color_seams_2x(
            palette_grid, [colours[1], colours[2]], np.zeros(labels.shape, np.float32),
            np.zeros(labels.shape, bool), island_mask_2x=island_mask,
        )
        self.assertTrue(np.all(output[labels == 2] == 1))
        self.assertTrue(np.all(output[labels == 1] == 0))


if __name__ == '__main__':
    unittest.main()
