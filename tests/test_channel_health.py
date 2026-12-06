from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image

from benchmarks.layered_hope_audit import _audit_color_layer_disjointness
from core.boundary_net_v4 import infer_v4_field_onnx
from core.cavity_vec import DEFAULT_V4_WEIGHTS
from core.layered_channel_health import validate_and_calibrate_v4_field
from core.layered_vec import vectorize_image_layered
from core.svg_io import NS, render_svg_rgb
from core.v4_schema import DecodedV4Field


ROOT = Path(__file__).resolve().parents[1]


def _make_synthetic_outlined_field(h: int = 256, w: int = 256, *, lineless: bool = False) -> DecodedV4Field:
    z = np.zeros((h, w), dtype=np.float32)
    fg = np.zeros((h, w), dtype=np.float32)
    cv2.circle(fg, (w // 2, h // 2), 70, 1.0, -1)

    bnd = np.zeros((h, w), dtype=np.float32)
    cv2.circle(bnd, (w // 2, h // 2), 70, 0.95, 2)
    if not lineless:
        cv2.circle(bnd, (w // 2, h // 2), 66, 0.90, 2)

    from scipy.ndimage import distance_transform_edt
    thk = np.minimum(2.0 * distance_transform_edt(fg >= 0.48), 32.0).astype(np.float32)

    yg, xg = np.mgrid[0:h, 0:w].astype(np.float32)
    ang = np.arctan2(yg - h * 0.5, xg - w * 0.5)
    tx = (-np.sin(ang)).astype(np.float32)
    ty = np.cos(ang).astype(np.float32)

    if lineless:
        ink_cov = z.copy()
        ink_edge = z.copy()
        ink_ctr = z.copy()
        ink_hw = z.copy()
    else:
        rr = np.hypot(xg - w * 0.5, yg - h * 0.5)
        ring = (rr >= 66.0) & (rr <= 70.0)
        ink_cov = np.where(ring, 0.95, 0.0).astype(np.float32)
        ink_edge = bnd.copy()
        ink_ctr = np.exp(-0.5 * ((rr - 68.0) / 0.95) ** 2).astype(np.float32)
        ink_hw = np.where(ring, 2.0, 0.05).astype(np.float32)

    return DecodedV4Field(
        boundary=bnd,
        fg_cov=fg,
        corner=z.copy(),
        slit=z.copy(),
        dx=z.copy(),
        dy=z.copy(),
        tx=tx,
        ty=ty,
        thickness=thk,
        ridge_bins=np.zeros((8, h, w), dtype=np.float32),
        kx=z.copy(),
        ky=z.copy(),
        kappa_mag=z.copy(),
        g1=z.copy(),
        junction=z.copy(),
        ink_cov=ink_cov,
        ink_edge=ink_edge,
        ink_center=ink_ctr,
        ink_half_w=ink_hw,
    )


class TestChannelHealthAndFallback(unittest.TestCase):
    def test_valid_outlined_and_lineless_fields_pass_unchanged(self) -> None:
        v_out = _make_synthetic_outlined_field(lineless=False)
        res_out = validate_and_calibrate_v4_field(v_out, strict=True)
        self.assertTrue(res_out.head_ink_valid)
        self.assertFalse(res_out.is_lineless_scene)
        self.assertEqual(res_out.fallback_reason, "ok")
        self.assertIs(res_out.field, v_out)

        v_line = _make_synthetic_outlined_field(lineless=True)
        res_line = validate_and_calibrate_v4_field(v_line, strict=True)
        self.assertTrue(res_line.head_ink_valid)
        self.assertTrue(res_line.is_lineless_scene)
        self.assertEqual(res_line.fallback_reason, "ok")
        self.assertIs(res_line.field, v_line)

    def test_constant_half_warmstart_rejected_and_dark_bg_protected(self) -> None:
        base = _make_synthetic_outlined_field(lineless=False)
        h, w = base.boundary.shape
        c05 = np.full((h, w), 0.5, dtype=np.float32)
        broken = replace(
            base,
            ink_cov=c05.copy(),
            ink_edge=c05.copy(),
            ink_center=c05.copy(),
            ink_half_w=np.full((h, w), 6.0, dtype=np.float32),
        )
        with self.assertRaises(ValueError):
            validate_and_calibrate_v4_field(broken, strict=True)

        chk = validate_and_calibrate_v4_field(broken, strict=False)
        self.assertFalse(chk.head_ink_valid)
        # Exterior background (`fg_cov < 0.18`) MUST have strictly 0.0 ink coverage!
        bg_ext = broken.fg_cov < 0.10
        self.assertEqual(float(chk.field.ink_cov[bg_ext].max()), 0.0)
        # Dual-wall stroke ring at r ∈ [66, 70] MUST still be recovered!
        self.assertGreater(float(chk.field.ink_cov.max()), 0.50)

    def test_random_noise_head_ink_rejected(self) -> None:
        base = _make_synthetic_outlined_field(lineless=False)
        rng = np.random.default_rng(123)
        h, w = base.boundary.shape
        # Low-mean sparse spikes that evade L1 flat medians but fail L3 `ink_edge ⊆ boundary`
        sparse_ie = (rng.random((h, w)) > 0.96).astype(np.float32) * 0.85
        sparse_cov = (rng.random((h, w)) > 0.94).astype(np.float32) * 0.85
        noisy = replace(
            base,
            ink_cov=sparse_cov,
            ink_edge=sparse_ie,
            ink_center=np.zeros((h, w), dtype=np.float32),
            ink_half_w=sparse_cov * 3.0,
        )
        chk = validate_and_calibrate_v4_field(noisy)
        self.assertFalse(chk.head_ink_valid)
        self.assertIn("L3_cross_head_mismatch", chk.fallback_reason)

    def test_25_percent_corrupted_tiles_rejected(self) -> None:
        h, w = 512, 512
        z = np.zeros((h, w), dtype=np.float32)
        fg = np.zeros((h, w), dtype=np.float32)
        bnd = np.zeros((h, w), dtype=np.float32)
        ink_cov = np.zeros((h, w), dtype=np.float32)
        ink_edge = np.zeros((h, w), dtype=np.float32)
        ink_hw = np.full((h, w), 0.1, dtype=np.float32)

        # Draw an outlined grid across all 16 `128×128` tiles so all 16 tiles are active
        for cy in range(64, h, 128):
            for cx in range(64, w, 128):
                cv2.circle(fg, (cx, cy), 42, 1.0, -1)
                cv2.circle(bnd, (cx, cy), 42, 0.92, 2)
                cv2.circle(bnd, (cx, cy), 38, 0.90, 2)
                cv2.circle(ink_edge, (cx, cy), 42, 0.90, 2)
                cv2.circle(ink_edge, (cx, cy), 38, 0.88, 2)
                cv2.circle(ink_cov, (cx, cy), 40, 0.92, 4)
                cv2.circle(ink_hw, (cx, cy), 40, 2.0, 5)

        from scipy.ndimage import distance_transform_edt
        thk = np.minimum(2.0 * distance_transform_edt(fg >= 0.48), 32.0).astype(np.float32)
        tx = np.ones((h, w), dtype=np.float32)

        # Corrupt 4 out of 16 active tiles (25% > 20%) with flat ~0.48 ink_cov collapse (<0.50 so L3C tile audit is reached directly)
        ink_cov[0:256, 0:256] = 0.48

        v4_bad_tiles = DecodedV4Field(
            boundary=bnd, fg_cov=fg, corner=z, slit=z, dx=z, dy=z, tx=tx, ty=z.copy(),
            thickness=thk, ridge_bins=np.zeros((8, h, w), dtype=np.float32),
            kx=z, ky=z, kappa_mag=z, g1=z, junction=z,
            ink_cov=ink_cov, ink_edge=ink_edge, ink_center=z.copy(), ink_half_w=ink_hw,
        )
        chk = validate_and_calibrate_v4_field(v4_bad_tiles)
        self.assertFalse(chk.head_ink_valid)
        self.assertIn("L3_tile_collapse", chk.fallback_reason)

    def test_forced_21ch_fallback_on_dark_cards_and_hope_never_floods_dark_bg(self) -> None:
        cases = [
            (ROOT / "outputs/M3_Cavities/Group2_Outlined_G8_G9/G9_white_card/source.png", True),
            (ROOT / "outputs/M2/Group1_G5_G7/G5_black/source.png", True),
            (ROOT / "outputs/M4_V4_Cavities/Group3_Real_Illustrations/real_15/source.png", False),
        ]
        for src_p, is_dark_bg in cases:
            if not src_p.is_file():
                continue
            rgb = np.asarray(Image.open(src_p).convert("RGB"))
            h, w = rgb.shape[:2]
            res = vectorize_image_layered(rgb, preprocess="off", force_21ch_fallback=True)

            root_el = ET.fromstring(res.svg_text)
            fg_paths = [el for el in root_el.iter() if el.tag.endswith("path") and el.get("data-layer") in ("color", "ink")]
            self.assertTrue(all(el.get("stroke") == el.get("fill") for el in fg_paths))

            with tempfile.TemporaryDirectory() as td:
                svg_p = Path(td) / "fb.svg"
                svg_p.write_text(res.svg_text, encoding="utf-8")
                disj = _audit_color_layer_disjointness(svg_p, w, h)
                self.assertEqual(disj["color_overlap_area_px2"], 0.0)

            if is_dark_bg:
                # Render ONLY ink layer on white backdrop: dark canvas corners MUST stay white (zero ink flooding!)
                ink_root = ET.fromstring(res.svg_text)
                for g in list(ink_root):
                    if g.get("id") in ("background-layer", "lighting-overlay"):
                        ink_root.remove(g)
                    elif g.get("id") == "filled-shapes":
                        for p in list(g):
                            if p.get("data-layer") != "ink":
                                g.remove(p)
                ink_ren = render_svg_rgb(ET.tostring(ink_root, encoding="unicode"), width=w, height=h, backdrop_rgb=(255, 255, 255))
                # Check all four 16x16 exterior canvas corners are 100% white (unflooded)
                for cy0, cx0 in ((0, 0), (0, w - 16), (h - 16, 0), (h - 16, w - 16)):
                    patch = ink_ren[cy0 : cy0 + 16, cx0 : cx0 + 16]
                    self.assertGreaterEqual(float(patch.mean()), 250.0, f"Dark bg flooded on {src_p.name}")


if __name__ == "__main__":
    unittest.main()
