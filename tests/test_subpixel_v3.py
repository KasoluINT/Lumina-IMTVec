"""Unit & contract tests for Lumina-IMTVec · Subpixel-Vec v3.0.2."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.primitive_fit import fit_shared_chain, reverse_primitives
from core.planar_graph import SharedChain
from core.subpixel_accel_cpp import is_cpp_available
from core.svg_render import render_svg_rgba
from core.vectorizer import COLOR_TIERS, vectorize_image_subpixel


def _make_synth_gradient_card(path: Path) -> np.ndarray:
    """Create a 256x256 synthetic illustration with linear gradient, radial sphere, and sharp dark lines."""
    h, w = 256, 256
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    # Top half: smooth pink -> orange -> yellow sunset linear gradient
    for y in range(12, 118):
        t = (y - 12) / 106.0
        r = 250
        g = int(round(65 + 165 * t))
        b = int(round(145 - 85 * t))
        img[y, 16:240] = (r, g, b)
    # Bottom half: radial shaded blue sphere + crisp black outline + white catchlight dot
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dist = np.hypot(xx - 128.0, yy - 186.0)
    sphere = dist <= 52.0
    t_r = np.clip(np.hypot(xx - 114.0, yy - 172.0) / 68.0, 0.0, 1.0)
    img[sphere, 0] = np.clip(np.rint(185 - 150 * t_r[sphere]), 0, 255).astype(np.uint8)
    img[sphere, 1] = np.clip(np.rint(205 - 155 * t_r[sphere]), 0, 255).astype(np.uint8)
    img[sphere, 2] = np.clip(np.rint(255 - 115 * t_r[sphere]), 0, 255).astype(np.uint8)
    cv2.circle(img, (128, 186), 52, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.line(img, (16, 12), (240, 118), (0, 0, 0), 2, cv2.LINE_AA)
    cv2.circle(img, (112, 170), 3, (255, 255, 255), -1, cv2.LINE_AA)
    Image.fromarray(img).save(path)
    return img


def test_primitive_exact_reversal() -> None:
    ang = np.linspace(0.0, 1.8, 32)
    pts = np.stack([50.0 + 30.0 * np.cos(ang), 50.0 + 30.0 * np.sin(ang)], axis=1)
    ch = SharedChain(1, pts, 0, 1, False, np.zeros(len(pts), dtype=bool))
    s_f, p_f = fit_shared_chain(ch, tol=0.25)
    s_r, p_r = reverse_primitives(s_f, p_f)
    s_f2, p_f2 = reverse_primitives(s_r, p_r)
    assert abs(s_f[0] - s_f2[0]) < 1e-6 and abs(s_f[1] - s_f2[1]) < 1e-6
    assert len(p_f) == len(p_f2) >= 1
    assert p_f[0][0] == "A"


def test_cpp_available() -> None:
    assert is_cpp_available(), "Portable x86-64 C++17 DLL should be loaded"


def test_four_tiers_and_dual_gradient_modes() -> None:
    with tempfile.TemporaryDirectory() as td:
        p_img = Path(td) / "synth.png"
        gt = _make_synth_gradient_card(p_img)

        psnrs_solid = {}
        for tk in ("low", "medium", "high", "ultra"):
            assert tk in COLOR_TIERS
            res = vectorize_image_subpixel(
                p_img, color_tier=tk, preprocess_mode="off", gap_filler_width=1.0, gradient_mode="solid",
            )
            assert 'id="gap-filler"' in res.svg_text
            assert "<linearGradient" not in res.svg_text
            assert "<radialGradient" not in res.svg_text
            assert res.cpp_accelerated
            ren = render_svg_rgba(res.svg_text, 256, 256)[:, :, :3]
            mse = float(np.mean((gt.astype(np.float32) - ren.astype(np.float32)) ** 2))
            psnrs_solid[tk] = 10.0 * np.log10((255.0 ** 2) / max(mse, 1e-6))

        assert psnrs_solid["ultra"] >= psnrs_solid["low"] - 0.5
        assert psnrs_solid["high"] >= 28.0, f"Solid high PSNR too low: {psnrs_solid}"

        res_g = vectorize_image_subpixel(
            p_img, color_tier="high", preprocess_mode="off", gap_filler_width=1.0, gradient_mode="svg_gradient",
        )
        assert (res_g.n_linear_grads + res_g.n_radial_grads) >= 2
        ren_g = render_svg_rgba(res_g.svg_text, 256, 256)[:, :, :3]
        mse_g = float(np.mean((gt.astype(np.float32) - ren_g.astype(np.float32)) ** 2))
        psnr_g = 10.0 * np.log10((255.0 ** 2) / max(mse_g, 1e-6))
        assert psnr_g >= psnrs_solid["high"] - 0.3, f"SVG gradient PSNR too low: {psnr_g:.2f} vs solid={psnrs_solid}"

        res_pure = vectorize_image_subpixel(
            p_img, color_tier="low", preprocess_mode="off", gap_filler_width=0.0, gradient_mode="solid",
        )
        assert 'id="gap-filler"' not in res_pure.svg_text
        print(f"[TESTS PASS] solid={ {k: round(v, 2) for k, v in psnrs_solid.items()} } | svg_grad={psnr_g:.2f} dB (lin={res_g.n_linear_grads}, rad={res_g.n_radial_grads})")


def test_rgba_transparency_preservation() -> None:
    with tempfile.TemporaryDirectory() as td:
        p_rgba = Path(td) / "donut_rgba.png"
        h, w = 220, 220
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        dist = np.hypot(xx - 110.0, yy - 110.0)
        body = (dist <= 78.0) & (dist >= 26.0)
        rgba[body] = (230, 120, 165, 255)
        ring = (dist >= 72.0) & (dist <= 78.0)
        rgba[ring] = (30, 24, 36, 255)
        Image.fromarray(rgba, mode="RGBA").save(p_rgba)

        for gmode in ("solid", "svg_gradient"):
            res = vectorize_image_subpixel(
                p_rgba, color_tier="high", preprocess_mode="off", gap_filler_width=1.0, gradient_mode=gmode,
            )
            assert res.has_transparency is True
            ren = render_svg_rgba(res.svg_text, w, h)
            assert int(ren[5, 5, 3]) == 0, f"Exterior corner must stay transparent in {gmode}"
            assert int(ren[110, 110, 3]) == 0, f"Interior donut hole must stay transparent in {gmode}"
            assert int(ren[110, 160, 3]) == 255, f"Opaque ring body must stay opaque in {gmode}"
        print("[TESTS PASS] RGBA transparency (exterior + interior hole) preserved in solid & svg_gradient")


if __name__ == "__main__":
    test_primitive_exact_reversal()
    test_cpp_available()
    test_four_tiers_and_dual_gradient_modes()
    test_rgba_transparency_preservation()
    print("ALL SUBPIXEL-VEC v3.0.2 CONTRACT TESTS PASSED!")
