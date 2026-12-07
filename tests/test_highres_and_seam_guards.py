"""Regression tests for low-chroma lightness seam protection, color island preservation,
half-plane background IoU gating, and >1440px native-viewBox coordinate scaling."""
from __future__ import annotations

import unittest
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from core.background import _vectorize_partition_blocks
from core.bezier import BezierPath, BezierSegment
from core.cavity_color import srgb_to_oklab
from core.layered import LayeredShapeRecord
from core.layered.color_seams import _extend_bevel_seams_into_acute_tips_2x, _prune_weak_heatmap_color_seams_2x
from core.layered.svg_export import prune_stroke_occluded_shapes
from core.layered_vec import WORK_MAX_DIM, vectorize_image_layered
from core.svg_io import render_svg_rgb


class TestHighResAndSeamGuards(unittest.TestCase):
    def test_low_chroma_high_lightness_seam_never_merges(self) -> None:
        """Pale cream skin (L~0.97) surrounded by dark charcoal hair (L~0.36) with weak heatmap
        must NEVER merge despite small OKLab chroma distance (`de_c < 0.048`)."""
        skin_lab = srgb_to_oklab(np.array([[[255, 245, 236]]], dtype=np.uint8))[0, 0].astype(np.float32)
        hair_lab = srgb_to_oklab(np.array([[[58, 61, 80]]], dtype=np.uint8))[0, 0].astype(np.float32)
        bg_lab = srgb_to_oklab(np.array([[[251, 251, 249]]], dtype=np.uint8))[0, 0].astype(np.float32)

        pal_grid = np.full((80, 80), -1, dtype=np.int32)
        pal_grid[10:70, 10:70] = 1  # dark hair
        pal_grid[26:54, 26:54] = 0  # cream face (weak/zero heatmap seam)
        hm_alpha = np.zeros((80, 80), dtype=np.float32)
        grad_mask = np.zeros((80, 80), dtype=bool)

        out = _prune_weak_heatmap_color_seams_2x(
            pal_grid, [skin_lab, hair_lab], hm_alpha, grad_mask, bg_lab=bg_lab,
        )
        self.assertTrue(np.all(out[30:50, 30:50] == 0), "Cream face was merged into dark hair!")
        self.assertTrue(np.all(out[12:22, 12:22] == 1), "Dark hair should remain intact!")

    def test_carved_color_island_protected_from_bg_drop_and_merge(self) -> None:
        """Subtle un-outlined color islands (`de_bg ~ 0.081 <= 0.095`, `hm == 0`) must survive seam pruning."""
        sun_lab = srgb_to_oklab(np.array([[[248, 241, 213]]], dtype=np.uint8))[0, 0].astype(np.float32)
        sky_lab = srgb_to_oklab(np.array([[[251, 251, 249]]], dtype=np.uint8))[0, 0].astype(np.float32)

        pal_grid = np.full((64, 64), -1, dtype=np.int32)
        pal_grid[20:44, 20:44] = 0
        island_mask = pal_grid == 0
        hm_alpha = np.zeros((64, 64), dtype=np.float32)
        grad_mask = np.zeros((64, 64), dtype=bool)

        out = _prune_weak_heatmap_color_seams_2x(
            pal_grid, [sun_lab], hm_alpha, grad_mask, bg_lab=sky_lab, island_mask_2x=island_mask,
        )
        self.assertEqual(int(np.count_nonzero(out == 0)), 24 * 24)

    def test_partition_halfplane_iou_guard(self) -> None:
        """A thin horizontal water ripple must NOT extrapolate into a full-canvas half-plane,
        whereas a genuine geometric half-plane partition MUST still extrapolate cleanly."""
        h, w = 200, 200
        bg_ripple = np.full((h, w, 3), [251.0, 251.0, 249.0], dtype=np.float32)
        bg_ripple[168:171, 30:170] = [195.0, 200.0, 222.0]  # thin 3-px horizontal ripple (420 px << 4% canvas)
        _, els_r = _vectorize_partition_blocks(bg_ripple)
        svg_r = f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">' + "".join(
            ET.tostring(e, encoding="unicode") for e in els_r
        ) + "</svg>"
        ren_r = render_svg_rgb(svg_r, width=w, height=h)
        # Sky above y=120 must remain off-white paper, NEVER painted grey-blue by half-plane extrapolation!
        self.assertGreater(float(ren_r[40, 100].mean()), 245.0)

        # Genuine diagonal half-plane (>= 40% canvas, IoU ~ 1.0)
        yy, xx = np.mgrid[0:h, 0:w]
        bg_hp = np.where((xx + yy < 190)[:, :, None], [240.0, 236.0, 228.0], [62.0, 88.0, 132.0]).astype(np.float32)
        _, els_hp = _vectorize_partition_blocks(bg_hp)
        self.assertEqual(len(els_hp), 2)
        self.assertNotIn("C", els_hp[1].get("d", ""))  # exact straight polygon `M...L...Z`

    def test_highres_working_cap_preserves_native_viewbox(self) -> None:
        """Ultra-large images (>2560px) run on capped `WORK_MAX_DIM` internally while exporting exact native viewBox."""
        orig_h, orig_w = 1600, 2680
        img = np.full((orig_h, orig_w, 3), 250, dtype=np.uint8)
        cv2.circle(img, (1340, 800), 320, (48, 112, 196), -1, lineType=cv2.LINE_AA)
        cv2.circle(img, (1340, 800), 320, (24, 26, 34), 14, lineType=cv2.LINE_AA)

        res = vectorize_image_layered(img, preprocess="off")
        self.assertEqual(res.width, orig_w)
        self.assertEqual(res.height, orig_h)
        self.assertEqual(int(res.metrics["work_width"]), WORK_MAX_DIM)
        self.assertIn(f'viewBox="0 0 {orig_w} {orig_h}"', res.svg_text)
        self.assertIn('stroke="#', res.svg_text)

    def test_prune_stroke_occluded_shapes_removes_fully_covered_paths(self) -> None:
        """Any lower vector path 100% covered by an upper stroked path must be pruned."""
        def _rect_shape(x0: float, y0: float, x1: float, y1: float, layer: str, hx: str) -> LayeredShapeRecord:
            pts = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)
            segs = [BezierSegment("L", np.array([pts[i], pts[(i + 1) % 4]], dtype=float)) for i in range(4)]
            return LayeredShapeRecord("", layer, hx, BezierPath(pts[0], segs, True), [], (x1 - x0) * (y1 - y0))

        buried = _rect_shape(20.0, 20.0, 30.0, 30.0, "color", "#ff0000")
        visible = _rect_shape(50.0, 50.0, 70.0, 70.0, "color", "#00ff00")
        upper_ink = _rect_shape(18.0, 18.0, 32.0, 32.0, "ink", "#000000")

        kept, n_pruned = prune_stroke_occluded_shapes([buried, visible, upper_ink], 100, 100)
        self.assertEqual(n_pruned, 1)
        self.assertEqual([s.fill_hex for s in kept], ["#00ff00", "#000000"])

    def test_bevel_tip_extension_never_spills_across_curved_ink_stripes(self) -> None:
        """Bevel tip projection must never cross curved ink outlines into neighboring stripes,
        while still straightening genuine premature hooks inside acute star tips."""
        pink_lab = srgb_to_oklab(np.array([[[243, 128, 149]]], dtype=np.uint8))[0, 0].astype(np.float32)
        blue_lab = srgb_to_oklab(np.array([[[87, 182, 223]]], dtype=np.uint8))[0, 0].astype(np.float32)

        # 1) Curved double stripe separated by 3px curved ink_mask_2x wall
        h, w = 160, 160
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        rad = np.hypot(xx - 160.0, yy - 160.0)
        ink_mask = (rad >= 88.5) & (rad <= 91.5)
        pal_grid = np.where(rad < 90.0, 0, 1).astype(np.int32)
        hm_alpha = np.where(ink_mask, 0.95, 0.0).astype(np.float32)
        lab_den = np.where((rad < 90.0)[:, :, None], pink_lab[None, None, :], blue_lab[None, None, :]).astype(np.float32)

        out_arc = _extend_bevel_seams_into_acute_tips_2x(
            pal_grid, [pink_lab, blue_lab], ink_mask, hm_alpha_2x=hm_alpha, lab_den_2x=lab_den,
        )
        outer_nonink = (~ink_mask) & (rad > 91.5)
        self.assertTrue(np.all(out_arc[outer_nonink] == 1), "Pink spilled across curved ink wall into blue stripe!")

        # 2) Genuine acute ink-bounded tip with a premature downward hook right before the tip
        lgold_lab = srgb_to_oklab(np.array([[[250, 224, 120]]], dtype=np.uint8))[0, 0].astype(np.float32)
        dgold_lab = srgb_to_oklab(np.array([[[215, 160, 42]]], dtype=np.uint8))[0, 0].astype(np.float32)
        pal_star = np.full((h, w), -1, dtype=np.int32)
        ink_star = np.zeros((h, w), dtype=bool)
        lab_star = np.zeros((h, w, 3), dtype=np.float32)

        # Wedge widening leftward from tip (y=80, x=135) back to x=25
        in_wedge = (xx >= 25.0) & (xx <= 135.0) & (np.abs(yy - 80.0) <= 0.35 * (135.0 - xx))
        outer_wedge = (xx >= 22.0) & (xx <= 139.0) & (np.abs(yy - 80.0) <= 0.35 * (139.0 - xx))
        ink_star = outer_wedge & (~in_wedge)
        hm_star = np.zeros((h, w), dtype=np.float32)

        # Horizontal bevel seam at y=80, hooking down to y=84 for x in [124, 136] inside the tip
        seam_y = np.where((xx >= 122.0) & (xx <= 139.0), 84.0, 80.0)
        pal_star[in_wedge | ink_star] = np.where((yy <= seam_y)[in_wedge | ink_star], 0, 1)
        hm_star[in_wedge | ink_star] = np.where(np.abs(yy[in_wedge | ink_star] - 80.0) <= 2.5, 0.85, 0.0)
        hm_star[ink_star] = 0.95
        lab_star[in_wedge | ink_star] = np.where((yy <= 80.0)[in_wedge | ink_star][:, None], lgold_lab[None, :], dgold_lab[None, :])

        out_star = _extend_bevel_seams_into_acute_tips_2x(
            pal_star, [lgold_lab, dgold_lab], ink_star, hm_alpha_2x=hm_star, lab_den_2x=lab_star,
        )
        # The premature downward hook at (y=82, x=126) inside non-ink wedge should be straightened back to pal 1 (dark gold)
        self.assertEqual(int(out_star[82, 126]), 1, "Premature downward hook inside acute tip should straighten along y=80!")

    def test_thin_antialiased_hair_lines_stay_continuous_and_unpolluted_by_vivid_ink(self) -> None:
        """Thin 0.75px antialiased black hair strokes over two-tone hair/shadow must never
        adopt vivid side-flower outline colors or shatter into many tiny pieces."""
        h, w = 256, 256
        img = np.full((h, w, 3), [250, 238, 235], dtype=np.uint8)  # #faeeeb cream top/bottom
        img[88:168, :] = [216, 207, 224]  # #d8cfe0 lavender shadow band

        # Render hair lines + vivid side flowers at 4x SSAA -> downscale for genuine sub-pixel AA!
        hi = cv2.resize(img, (w * 4, h * 4), interpolation=cv2.INTER_NEAREST)
        # Several solid 2.2px black hair strands (8.8px at 4x -> thickness ~9)
        for x_off in (52, 78, 162):
            cv2.line(hi, (x_off * 4, 16 * 4), ((x_off + 18) * 4, 240 * 4), (16, 12, 14), 9, cv2.LINE_AA)
        # Two thin 0.75px black hair strands (3px at 4x) crossing both cream & shadow bands
        for x_off in (104, 132):
            cv2.line(hi, (x_off * 4, 20 * 4), ((x_off + 16) * 4, 236 * 4), (16, 12, 14), 3, cv2.LINE_AA)
        # Vivid purple (#7f5475 -> BGR 117, 84, 127) and salmon (#dc8880 -> BGR 128, 136, 220) flowers on the right side (x >= 200)
        cv2.circle(hi, (226 * 4, 72 * 4), 20 * 4, (200, 170, 215), -1, cv2.LINE_AA)
        cv2.circle(hi, (226 * 4, 72 * 4), 20 * 4, (117, 84, 127), 10, cv2.LINE_AA)
        cv2.circle(hi, (226 * 4, 176 * 4), 20 * 4, (240, 200, 195), -1, cv2.LINE_AA)
        cv2.circle(hi, (226 * 4, 176 * 4), 20 * 4, (128, 136, 220), 10, cv2.LINE_AA)
        rgb = cv2.cvtColor(cv2.resize(hi, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)

        res = vectorize_image_layered(rgb, preprocess="off")
        hair_ink_subpaths = 0
        for sh in res.shapes:
            if sh.layer != "ink":
                continue
            bx0, _, bx1, _ = sh.outer_path.bbox()
            # Inside the hair region away from side flowers (x < 185)
            if bx1 < 185.0:
                hair_ink_subpaths += 1
                hx = sh.fill_hex.lstrip("#")
                c_rgb = np.array([[[int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16)]]], dtype=np.uint8)
                c_lab = srgb_to_oklab(c_rgb)[0, 0]
                chroma = float(np.hypot(c_lab[1], c_lab[2]))
                self.assertLess(chroma, 0.035, f"Hair ink shape {sh.fill_hex} polluted with vivid chroma={chroma:.4f}!")

        # Check all hair strands (3 thick + 2 thin) are present without shattering into tons of tiny dashes
        self.assertGreaterEqual(hair_ink_subpaths, 4)
        self.assertLessEqual(hair_ink_subpaths, 8)

    def test_similarity_first_quantization_merges_large_gradients_before_small_accents(self) -> None:
        """Large-area subtle gradient bands (huge pixel count, tiny dE) must consolidate FIRST
        so small-area vivid distinct accents are preserved within `color_cap`."""
        from core.cavity_color import srgb_to_oklab
        from core.layered import oklab_dist_w
        from core.layered.color_partition import _quantize_palette_similarity_first

        # 20 huge-area subtle sky-blue gradient steps (25,000 px each, tiny step dE ~ 0.012)
        grad_rgbs = np.array(
            [[int(round(130 + i * 2.5)), int(round(180 + i * 2.0)), int(round(230 + i * 1.0))] for i in range(20)],
            dtype=np.uint8,
        )
        grad_labs = srgb_to_oklab(grad_rgbs[:, None, :])[:, 0, :]
        grad_w = np.full(20, 25000.0, dtype=np.float64)

        # 12 small-area vivid distinct accents (80 px each, high mutual dE)
        acc_rgbs = np.array([
            [230, 35, 45], [245, 165, 20], [40, 195, 75], [175, 45, 220],
            [240, 85, 175], [20, 175, 195], [140, 65, 25], [250, 235, 55],
            [30, 55, 185], [185, 225, 45], [235, 110, 40], [115, 20, 75],
        ], dtype=np.uint8)
        acc_labs = srgb_to_oklab(acc_rgbs[:, None, :])[:, 0, :]
        acc_w = np.full(12, 80.0, dtype=np.float64)

        all_labs = np.vstack([grad_labs, acc_labs])
        all_w = np.concatenate([grad_w, acc_w])

        inv_k, pal_labs = _quantize_palette_similarity_first(all_labs, all_w, color_cap=16, cw=3.2, tol_sim=0.022, area_gamma=0.20)
        self.assertLessEqual(len(pal_labs), 16)
        # All 12 small vivid accents must survive accurately (dE <= 0.06) instead of being starved by the huge gradient!
        for idx in range(12):
            orig = acc_labs[idx]
            assigned = pal_labs[inv_k[20 + idx]]
            de = float(oklab_dist_w(orig, assigned, chroma_weight=2.0))
            self.assertLessEqual(de, 0.06, f"Small vivid accent #{idx} lost/distorted (dE={de:.4f})!")
        # And the 20 huge-area gradient bands should have consolidated into <= 4 palette entries
        grad_unique = len(set(inv_k[:20].tolist()))
        self.assertLessEqual(grad_unique, 4, f"Huge gradient wasted {grad_unique} slots instead of merging first!")


if __name__ == "__main__":
    unittest.main()
