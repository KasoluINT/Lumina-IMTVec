"""Unit & contract tests for Lumina-IMTVec · Subpixel-Vec v3.1.0."""
from __future__ import annotations

import os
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
from core.planar_graph import SharedChain, extract_subpixel_planar_graph
from core.perceptual_merge import refine_rim_contacts_2x, regularize_rim_bands_2x, stabilize_rim_chains_2x
from core.preprocess import assess_patina_level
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


def test_supported_rim_chain() -> None:
    labels = np.zeros((90, 100), np.int32)
    labels[12:78, 17:49] = 2
    labels[12:78, 49:83] = 3
    labels[15:75, 20:80] = 1
    labels[12:15, 41:57] = 0
    labels[75:78, 41:57] = 0
    colors = np.array([[6, 4, 9], [249, 248, 70], [25, 204, 143], [45, 217, 150]], np.uint8)
    boundary = np.zeros(labels.shape, np.float32)
    clean = colors[labels]
    clean[labels == 2] = (132, 241, 86)
    clean[labels == 3] = (128, 242, 93)
    clean[15, 41:57] = (178, 235, 90)
    regions, palette = stabilize_rim_chains_2x(labels, clean, colors, boundary, 6.0)
    pixels = palette[regions]
    assert np.all(pixels[15, 41:57] == pixels[30, 18])
    assert np.all(pixels[30, 81] == pixels[30, 18])
    assert pixels[30, 18, 1] >= 230 and pixels[30, 18, 2] < 120
    assert np.all(pixels[74, 41:57] == colors[1])
    assert np.all(pixels[75, 41:57] == colors[0])
    np.testing.assert_array_equal(np.unique(regions), np.arange(len(palette)))

    colors[3] = (192, 28, 114)
    clean[labels == 3] = colors[3]
    regions, palette = stabilize_rim_chains_2x(labels, clean, colors, boundary, 6.0)
    np.testing.assert_array_equal(regions, labels)
    np.testing.assert_array_equal(palette[3], colors[3])
    assert not np.array_equal(palette[2], palette[3])


def test_rim_transition_follows_connected_evidence() -> None:
    labels = np.zeros((100, 110), np.int32)
    labels[12:88, 12:55] = 2
    labels[12:88, 55:98] = 4
    labels[15:85, 15:63] = 1
    labels[15:85, 63:95] = 3
    colors = np.array([[5, 5, 5], [245, 235, 65], [125, 241, 95], [103, 243, 235], [43, 214, 215]], np.uint8)
    clean = colors[labels]
    clean[12:15, 37:55] = colors[4]
    clean[85:88, 24:32] = colors[4]
    regions, palette = stabilize_rim_chains_2x(labels, clean, colors, np.zeros(labels.shape, np.float32), 6.0)
    assert regions[13, 44] == regions[13, 70]
    assert regions[86, 28] == regions[13, 24]
    assert regions[13, 24] != regions[13, 70]
    np.testing.assert_array_equal(palette[regions[15:85, 15:95]], clean[15:85, 15:95])


def test_fine_rim_excludes_closed_dots() -> None:
    from types import SimpleNamespace

    labels = np.zeros((80, 80), np.int32)
    cv2.circle(labels, (21, 40), 11, 1, -1)
    cv2.circle(labels, (21, 40), 9, 2, -1)
    labels[20:60, 55:56] = 3
    labels[20:60, 56:70] = 4
    gray = np.array([0.9, 0.05, 0.95, 0.1, 0.85], np.float32)
    image = np.repeat((255 * gray[labels]).astype(np.uint8)[:, :, None], 3, axis=2)
    field = SimpleNamespace(corner=np.zeros((40, 40)), boundary=np.zeros((40, 40)))
    graph = extract_subpixel_planar_graph(labels, image, field, reg_gray=gray, preserve_fine_rims=True)
    assert any(chain.is_fine_rim for chain in graph.chains)
    assert any(chain.is_closed and 1 in (chain.reg_left, chain.reg_right) for chain in graph.chains)
    assert not any(chain.is_fine_rim and chain.is_closed for chain in graph.chains)


def test_soft_halo_vs_flat_rim() -> None:
    labels = np.zeros((110, 120), np.int32)
    labels[25:85, 30:90] = 1
    labels[27:83, 32:88] = 2
    labels[40:70, 26:30] = 3
    colors = np.array([[5, 4, 9], [50, 210, 125], [240, 245, 70], [35, 70, 40]], np.uint8)
    clean = colors[labels]
    for soft in (False, True):
        if soft:
            clean[40:70, 26:30, 1] = [38, 55, 80, 107]
        regions, _, parents = regularize_rim_bands_2x(labels, 4, clean, refine_halos=True, return_parent=True)
        paints = parents[regions]
        assert paints[55, 27] == (0 if soft else 3)
        assert paints[55, 31] == 1 and paints[55, 40] == 2

    # Tiny dimmer outer-rim halo burr newly exposed after soft cloud removal must also absorb into dark exterior
    labels2 = np.zeros((110, 120), np.int32)
    labels2[25:85, 30:90] = 1
    labels2[27:83, 32:88] = 2
    labels2[40:70, 26:30] = 3
    labels2[50:55, 29:31] = 4  # 10-subpx dimmer olive burr sitting between soft cloud(3) and bright rim(1)
    colors2 = np.array([[5, 4, 9], [150, 225, 65], [240, 245, 70], [39, 72, 29], [73, 143, 57]], np.uint8)
    clean2 = colors2[labels2]
    clean2[40:70, 26:30, 1] = [38, 55, 80, 107]
    regions2, _, parents2 = regularize_rim_bands_2x(labels2, 5, clean2, refine_halos=True, return_parent=True)
    paints2 = parents2[regions2]
    assert not np.any(paints2 == 4), "Dim outer-rim halo burr exposed after cloud removal must be absorbed"
    assert paints2[52, 27] == 0 and paints2[52, 40] == 2


def test_shared_rim_valley() -> None:
    labels = np.zeros((92, 96), np.int32)
    labels[28:42, 5:45] = 1
    labels[6:63, 53:79] = 2
    labels[28:42, 45:53] = 3
    labels[6:63, 51:53] = 3
    colors = np.array([[5, 4, 9], [250, 245, 70], [250, 245, 70], [155, 25, 75]], np.uint8)
    clean = colors[labels]
    boundary = np.zeros(labels.shape, np.float32)
    unchanged, palette = refine_rim_contacts_2x(labels, clean, colors, boundary, 6.0)
    np.testing.assert_array_equal(palette[unchanged], clean)
    clean[28:42, 47:51] = (80, 22, 43)
    regions, palette = refine_rim_contacts_2x(labels, clean, colors, boundary, 6.0)
    assert np.all(regions[28:42, 47:51] == regions[0, 0])
    assert np.all(palette[regions[35, [45, 46, 51, 52]]] == colors[3])
    assert np.all(palette[regions[labels == 1]] == colors[1])


def test_multicolor_rim_junction() -> None:
    labels = np.zeros((92, 96), np.int32)
    labels[44:84, 15:80] = 4
    labels[12:44, 17:40] = 1
    labels[12:66, 48:71] = 2
    labels[36:49, 40:48] = 3
    labels[44:47, 17:40] = 3
    labels[47:66, 46:48] = 3
    labels[66:68, 46:73] = 3
    labels[47:66, 71:73] = 3
    colors = np.array([[5, 4, 9], [250, 245, 70], [250, 245, 70], [130, 25, 75], [121, 248, 220]], np.uint8)
    clean = colors[labels]
    clean[labels == 3] = (50, 37, 32)
    clean[39:49, 40:46] = colors[4]
    clean[44:47, 17:40] = colors[4]
    regions, palette = refine_rim_contacts_2x(labels, clean, colors, np.zeros(labels.shape, np.float32), 6.0)
    assert regions[44, 42] == regions[75, 42]
    assert regions[60, 47] == regions[66, 60] == regions[60, 71]
    np.testing.assert_array_equal(palette[regions[60, 47]], [50, 37, 32])
    np.testing.assert_array_equal(palette[regions[labels != 3]], colors[labels[labels != 3]])
    np.testing.assert_array_equal(np.unique(regions), np.arange(len(palette)))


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


def test_dual_track_cpp_and_pure_python_parity() -> None:
    """Verify C++17 accelerator is active by default, cleanly toggles to pure Python, and matches visually."""
    if os.environ.get("LUMINA_DISABLE_CPP") == "1" or os.environ.get("LIMTVEC_DISABLE_CPP") == "1":
        assert not is_cpp_available()
        return

    assert is_cpp_available(), "Portable C++17 DLL accelerator should be active by default"
    with tempfile.TemporaryDirectory() as td:
        p_img = Path(td) / "synth_parity.png"
        _make_synth_gradient_card(p_img)

        res_cpp = vectorize_image_subpixel(
            p_img, color_tier="high", preprocess_mode="off", gap_filler_width=1.0, gradient_mode="solid",
        )
        assert res_cpp.cpp_accelerated is True

        os.environ["LIMTVEC_DISABLE_CPP"] = "1"
        try:
            assert not is_cpp_available(), "LIMTVEC_DISABLE_CPP=1 must force pure-Python mode"
            res_py = vectorize_image_subpixel(
                p_img, color_tier="high", preprocess_mode="off", gap_filler_width=1.0, gradient_mode="solid",
            )
            assert res_py.cpp_accelerated is False
        finally:
            os.environ.pop("LIMTVEC_DISABLE_CPP", None)

        assert is_cpp_available(), "C++17 accelerator must re-enable after unsetting LIMTVEC_DISABLE_CPP"
        ren_cpp = render_svg_rgba(res_cpp.svg_text, 256, 256)[:, :, :3].astype(np.float32)
        ren_py = render_svg_rgba(res_py.svg_text, 256, 256)[:, :, :3].astype(np.float32)
        mse = float(np.mean((ren_cpp - ren_py) ** 2))
        psnr = 99.0 if mse < 1e-9 else 10.0 * np.log10((255.0 ** 2) / mse)
        assert psnr >= 42.0, f"C++17 vs pure-Python parity PSNR too low: {psnr:.2f} dB"
        print(f"[TESTS PASS] dual-track C++17 vs pure-Python parity: PSNR={psnr:.2f} dB (regs {res_cpp.n_regions} vs {res_py.n_regions})")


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
            assert res.output_profile == "lumina"
            assert "<g" not in res.svg_text, "Lumina flat-gradient profile must emit top-level <path> without <g>"
            assert "<defs" not in res.svg_text
            assert 'class="qq3d-gap-filler"' in res.svg_text
            assert 'stroke-width="2" stroke-linejoin="round" stroke-linecap="round" vector-effect="non-scaling-stroke"/>' in res.svg_text
            assert "<linearGradient" not in res.svg_text
            assert "<radialGradient" not in res.svg_text
            assert res.cpp_accelerated == is_cpp_available()
            ren = render_svg_rgba(res.svg_text, 256, 256)[:, :, :3]
            mse = float(np.mean((gt.astype(np.float32) - ren.astype(np.float32)) ** 2))
            psnrs_solid[tk] = 10.0 * np.log10((255.0 ** 2) / max(mse, 1e-6))

        assert psnrs_solid["ultra"] >= psnrs_solid["low"] - 0.5
        assert psnrs_solid["high"] >= 28.0, f"Solid high PSNR too low: {psnrs_solid}"

        res_g = vectorize_image_subpixel(
            p_img, color_tier="high", preprocess_mode="off", gap_filler_width=1.0, gradient_mode="svg_gradient",
        )
        assert res_g.output_profile == "standard"
        assert (res_g.n_linear_grads + res_g.n_radial_grads) >= 2
        ren_g = render_svg_rgba(res_g.svg_text, 256, 256)[:, :, :3]
        mse_g = float(np.mean((gt.astype(np.float32) - ren_g.astype(np.float32)) ** 2))
        psnr_g = 10.0 * np.log10((255.0 ** 2) / max(mse_g, 1e-6))
        assert psnr_g >= psnrs_solid["high"] - 0.3, f"SVG gradient PSNR too low: {psnr_g:.2f} vs solid={psnrs_solid}"

        res_pure = vectorize_image_subpixel(
            p_img, color_tier="low", preprocess_mode="off", gap_filler_width=0.0, gradient_mode="solid", output_profile="lumina",
        )
        assert "<g" not in res_pure.svg_text
        assert "qq3d-gap-filler" not in res_pure.svg_text
        assert "non-scaling-stroke" not in res_pure.svg_text
        assert 'fill-rule="evenodd" stroke="none"' in res_pure.svg_text
        print(f"[TESTS PASS] solid={ {k: round(v, 2) for k, v in psnrs_solid.items()} } | svg_grad={psnr_g:.2f} dB (lin={res_g.n_linear_grads}, rad={res_g.n_radial_grads})")


def test_lumina_studio_native_contract() -> None:
    """Verify exact Lumina Layer Studio parser compatibility (native C++ + direct top-level + byte-fast strip)."""
    import re
    import xml.etree.ElementTree as ET

    # Exact regex & tag constants mirrored from KasoluINT/Lumina-Layers core/vector_engine.py
    unsup_tag_re = re.compile(rb"<\s*(?:(?:[A-Za-z_][\w.-]*):)?(?!svg\b|path\b)[A-Za-z_][\w.-]*\b", re.IGNORECASE)
    gf_prefix = b'<path class="qq3d-gap-filler" d="'
    gf_suffix = b'" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" vector-effect="non-scaling-stroke"/>'

    with tempfile.TemporaryDirectory() as td:
        p_img = Path(td) / "synth.png"
        _make_synth_gradient_card(p_img)

        # 1. Dual-compatible Lumina SVG (with exact byte-level fast-strip gap-filler)
        res_dual = vectorize_image_subpixel(
            p_img, color_tier="high", preprocess_mode="off", gap_filler_width=1.0, gradient_mode="svg_gradient", output_profile="lumina",
        )
        assert res_dual.gradient_mode == "solid", "output_profile='lumina' must force pure flat-color stepped gradients"
        raw_dual = res_dual.svg_text.encode("utf-8")
        assert unsup_tag_re.search(raw_dual) is None, "Must contain only <svg> and top-level <path> tags"
        gf_tags = re.findall(rb"<path\b[^>]*qq3d-gap-filler[^>]*/>", raw_dual)
        assert len(gf_tags) == res_dual.n_regions
        for tag in gf_tags:
            assert tag.startswith(gf_prefix) and tag.rstrip().endswith(gf_suffix) and tag.count(b'"') == 16
        root = ET.fromstring(raw_dual)
        assert all(child.tag.endswith("}path") or child.tag == "path" for child in list(root))

        # 2. Pure zero-stroke Lumina 3D SVG (gap_filler_width=0.0)
        res_zero = vectorize_image_subpixel(
            p_img, color_tier="high", preprocess_mode="off", gap_filler_width=0.0, output_profile="lumina",
        )
        raw_zero = res_zero.svg_text.encode("utf-8")
        assert unsup_tag_re.search(raw_zero) is None
        assert b"qq3d-gap-filler" not in raw_zero and b"non-scaling-stroke" not in raw_zero
        root_z = ET.fromstring(raw_zero)
        children_z = list(root_z)
        assert len(children_z) == res_zero.n_regions > 0
        for el in children_z:
            assert el.get("fill", "").startswith("#")
            assert el.get("fill-rule") == "evenodd"
            assert el.get("stroke") == "none"
        print(f"[TESTS PASS] Lumina Studio native contract (dual={len(raw_dual)/1024:.1f}KB, zero-stroke={len(raw_zero)/1024:.1f}KB, fast-strip=100%)")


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


def test_patina_detector_clean_vs_jpeg() -> None:
    import io

    # Build a clean detailed 320x320 synthetic illustration with dense fine stripes, gradients, and sharp lines
    h, w = 320, 320
    img = np.full((h, w, 3), 246, dtype=np.uint8)
    for y in range(h):
        t = y / float(h - 1)
        img[y, :, 0] = int(round(252 - 24 * t))
        img[y, :, 1] = int(round(234 - 18 * t))
        img[y, :, 2] = int(round(228 - 10 * t))
    for i in range(12, w - 12, 11):
        cv2.line(img, (i, 10), (min(w - 1, i + 45), h - 10), (32, 22, 26), 1, cv2.LINE_AA)
    cv2.circle(img, (160, 160), 68, (255, 228, 40), -1, cv2.LINE_AA)
    cv2.circle(img, (160, 160), 68, (60, 196, 232), 3, cv2.LINE_AA)

    pa_clean = assess_patina_level(img)
    assert pa_clean.recommended_mode == "off", f"Clean lossless illustration must stay off, got {pa_clean}"

    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=55, subsampling=2)
    buf.seek(0)
    jpg_arr = np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8)
    pa_jpg = assess_patina_level(jpg_arr)
    assert pa_jpg.recommended_mode in ("light", "heavy"), f"Compressed Q55 4:2:0 JPEG must trigger restoration, got {pa_jpg}"
    print(f"[TESTS PASS] patina detector clean={pa_clean.recommended_mode}({pa_clean.score}) vs Q55_420={pa_jpg.recommended_mode}({pa_jpg.score})")


if __name__ == "__main__":
    test_supported_rim_chain()
    test_rim_transition_follows_connected_evidence()
    test_fine_rim_excludes_closed_dots()
    test_soft_halo_vs_flat_rim()
    test_shared_rim_valley()
    test_multicolor_rim_junction()
    test_primitive_exact_reversal()
    test_dual_track_cpp_and_pure_python_parity()
    test_patina_detector_clean_vs_jpeg()
    test_four_tiers_and_dual_gradient_modes()
    test_lumina_studio_native_contract()
    test_rgba_transparency_preservation()
    print("ALL SUBPIXEL-VEC CONTRACT TESTS PASSED!")
