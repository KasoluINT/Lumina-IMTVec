from __future__ import annotations

import unittest
import cv2
import numpy as np

from core.layered_vec import vectorize_image_layered
from core.preprocess import assess_patina_level, preprocess_patina_image


class TestPatinaPreprocess(unittest.TestCase):
    def _make_clean_star_card(self) -> np.ndarray:
        img = np.full((160, 160, 3), (242, 236, 228), dtype=np.uint8)
        cv2.circle(img, (80, 80), 46, (238, 198, 112), -1, lineType=cv2.LINE_AA)
        cv2.circle(img, (80, 80), 46, (22, 18, 18), 3, lineType=cv2.LINE_AA)
        return img

    def test_clean_synthetic_bypasses_auto_preprocess(self) -> None:
        clean = self._make_clean_star_card()
        patina = assess_patina_level(clean)
        self.assertLess(patina.score, 0.24)
        self.assertEqual(patina.recommended_mode, "off")

        prep = preprocess_patina_image(clean, mode="auto")
        self.assertEqual(prep.effective_mode, "off")
        self.assertIsNone(prep.sr_2x)
        self.assertEqual(prep.rgb_1x.shape, clean.shape)

    def test_jpeg_degraded_triggers_restoration_and_preserves_shape(self) -> None:
        clean = self._make_clean_star_card()
        # Simulate heavy multi-round JPEG quality=22 compression patina
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(clean, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 20])
        self.assertTrue(ok)
        degraded = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

        patina = assess_patina_level(degraded)
        self.assertGreater(patina.score, 0.24)

        prep = preprocess_patina_image(degraded, mode="light")
        self.assertEqual(prep.effective_mode, "light")
        self.assertEqual(prep.rgb_1x.shape, degraded.shape)
        self.assertIsNotNone(prep.sr_2x)
        assert prep.sr_2x is not None
        self.assertEqual(prep.sr_2x.shape, (degraded.shape[0] * 2, degraded.shape[1] * 2, 3))

    def test_vectorize_with_preprocess_modes_preserves_viewbox(self) -> None:
        clean = self._make_clean_star_card()
        res = vectorize_image_layered(clean, preprocess="light")
        self.assertEqual((res.height, res.width), clean.shape[:2])
        self.assertEqual(res.metrics["preprocess_used"], "light")
        self.assertGreaterEqual(res.color_shape_count, 1)
        self.assertGreaterEqual(res.ink_shape_count, 1)

    def test_chroma_bleed_without_blockiness_calibrates_to_light(self) -> None:
        from core.cavity_color import oklab_to_srgb_u8, srgb_to_oklab

        clean = self._make_clean_star_card()
        # Inject pure OKLab `a/b` high-frequency chroma mosquito noise while keeping `L` clean
        rng = np.random.default_rng(42)
        lab = srgb_to_oklab(clean).astype(np.float32)
        lab[:, :, 1] += rng.uniform(-0.012, 0.012, size=clean.shape[:2]).astype(np.float32)
        lab[:, :, 2] += rng.uniform(-0.012, 0.012, size=clean.shape[:2]).astype(np.float32)
        chroma_noisy = oklab_to_srgb_u8(lab)
        patina = assess_patina_level(chroma_noisy)
        self.assertGreaterEqual(patina.score, 0.46)
        self.assertLess(patina.block_ratio, 1.085)
        self.assertLess(patina.mosquito_luma, 0.0052)
        self.assertEqual(patina.recommended_mode, "light")


if __name__ == "__main__":
    unittest.main()
