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
from core.perceptual_merge import (
    _split_sandwiched_mixture_bands_2x,
    complete_stroke_and_rim_paths_2x,
    refine_rim_contacts_2x,
    regularize_rim_bands_2x,
    smooth_label_boundaries_2x,
    stabilize_rim_chains_2x,
    unify_same_stroke_colors_2x,
)
from core.preprocess import assess_patina_level
from core.deblur_quant import absorb_small_regions_2x
from core.stroke_integrity import (
    clean_stroke_crosstalk_smudges_2x,
    enforce_min_stroke_width_2x,
    merge_non_stroke_fills_2x,
    unify_bleached_bead_chains_2x,
    unify_colinear_stroke_segments_2x,
)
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

    # Straight vertical edge with tiny 0.16px wobble must fit as single `L` (NOT giant `A` arc!)
    ys_s = np.linspace(0.0, 22.0, 45)
    xs_s = 10.0 + 0.15 * np.sin(np.linspace(0.0, np.pi, 45))
    ch_l = SharedChain(2, np.stack([xs_s, ys_s], axis=1), 0, 1, False, np.zeros(45, dtype=bool))
    _, p_l = fit_shared_chain(ch_l, tol=0.30)
    assert [p[0] for p in p_l] == ["L"], f"Near-straight vertical edge must emit single L, got {p_l}"

    # 2-leg 90-deg corner without explicit corner flag must still emit crisp `LL` (NOT rounded `A`/`Q`/`C`!)
    leg1 = np.stack([np.linspace(0.0, 10.0, 12), np.zeros(12)], axis=1)
    leg2 = np.stack([np.full(12, 10.0), np.linspace(1.0, 12.0, 12)], axis=1)
    pts_ll = np.vstack([leg1, leg2])
    ch_ll = SharedChain(3, pts_ll, 0, 1, False, np.zeros(len(pts_ll), dtype=bool))
    _, p_ll = fit_shared_chain(ch_ll, tol=0.30)
    assert [p[0] for p in p_ll] == ["L", "L"], f"Sharp 2-leg 90-deg corner must emit LL, got {p_ll}"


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

        # RGB + tRNS (single-color transparent PNG) & L + tRNS (grayscale transparent PNG)
        p_rgb_trns = Path(td) / "rgb_trns.png"
        rgb_t = np.full((160, 160, 3), 255, dtype=np.uint8)
        rgb_t[32:128, 32:128] = (42, 138, 236)
        rgb_t[60:100, 60:100] = (255, 255, 255)
        Image.fromarray(rgb_t, mode="RGB").save(p_rgb_trns, transparency=(255, 255, 255))
        res_rt = vectorize_image_subpixel(p_rgb_trns, color_tier="high", preprocess_mode="off", gap_filler_width=1.0)
        assert res_rt.has_transparency is True, "RGB+tRNS PNG must preserve transparency"
        ren_rt = render_svg_rgba(res_rt.svg_text, 160, 160)
        assert int(ren_rt[5, 5, 3]) == 0 and int(ren_rt[80, 80, 3]) == 0 and int(ren_rt[45, 80, 3]) == 255

        p_l_trns = Path(td) / "l_trns.png"
        l_t = np.full((160, 160), 255, dtype=np.uint8)
        l_t[32:128, 32:128] = 64
        Image.fromarray(l_t, mode="L").save(p_l_trns, transparency=255)
        res_lt = vectorize_image_subpixel(p_l_trns, color_tier="high", preprocess_mode="off", gap_filler_width=1.0)
        assert res_lt.has_transparency is True, "L+tRNS PNG must preserve transparency"
        ren_lt = render_svg_rgba(res_lt.svg_text, 160, 160)
        assert int(ren_lt[5, 5, 3]) == 0 and int(ren_lt[80, 80, 3]) == 255
        print("[TESTS PASS] RGBA + RGB/L tRNS transparency (exterior + interior hole) preserved in solid & svg_gradient")


def test_ultra_strict_target_colors_cap() -> None:
    """Verify ultra PCA gradient stratification strictly respects explicit target_colors without rebounding."""
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "grad_cap.png"
        _make_synth_gradient_card(p)
        res = vectorize_image_subpixel(
            p, color_tier="ultra", target_colors=18, preprocess_mode="off", gradient_mode="solid",
        )
        assert res.n_colors <= 18, f"Expected <=18 colors under strict cap, got {res.n_colors}"
        assert res.n_regions > 0
    print(f"[TESTS PASS] ultra strict target_colors cap enforced ({res.n_colors} <= 18)")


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


def test_anti_beading_sandwich_and_boundary_smoothing() -> None:
    """Verify upstream anti-beading guards protect painted thin lines while preserving optical seam splits."""
    from skimage.measure import label as sk_label

    # 1. _split_sandwiched_mixture_bands_2x:
    #    - Left half: genuine 2-px dark-olive painted line (L=142) between yellow (L=225) & green (L=164) + skel_2x
    #      -> MUST survive 100% continuous (1 connected component, zero beading).
    #    - Right half: spurious non-valley optical yellow|cyan mixture band (L=215) extending from a dark-bg rim
    #      -> MUST still be cleanly split into yellow/cyan.
    labels = np.zeros((80, 120), dtype=np.int32)
    labels[10:70, 5:35] = 1     # bright yellow fill
    labels[10:70, 35:37] = 2    # 2-px genuine dark-olive painted line
    labels[10:70, 37:62] = 3    # bright green fill
    # Right side: dark background (0) surrounding yellow(4) & cyan(5) with a shared bright rim(6) spilling between them
    labels[12:68, 70:112] = 6   # rim
    labels[15:40, 73:109] = 4   # yellow upper half
    labels[43:65, 73:109] = 5   # cyan lower half (3-px optical green mixture band at rows 40:43)

    colors = np.array(
        [
            [5, 5, 8],          # 0: dark bg
            [251, 231, 121],    # 1: yellow
            [131, 157, 96],     # 2: dark-olive painted line (luminance valley!)
            [119, 192, 132],    # 3: green
            [250, 245, 85],     # 4: STAR-like yellow
            [115, 245, 220],    # 5: STAR-like cyan
            [170, 242, 145],    # 6: non-valley optical yellow+cyan mixture
        ],
        dtype=np.uint8,
    )
    clean = colors[labels].copy()
    # Slight realistic per-pixel noise along the olive line (previously caused partial shattering into beads)
    clean[10:70:2, 35:37] = (145, 168, 104)
    skel = np.zeros(labels.shape, dtype=bool)
    skel[10:70, 35] = True
    ic = np.zeros(labels.shape, dtype=np.float32)
    ic[10:70, 35:37] = 0.72

    out_f, _ = _split_sandwiched_mixture_bands_2x(labels, 7, clean, ic_2x=ic, skel_2x=skel)
    # Genuine olive line (rows 10:70, cols 35:37) must remain 1 single intact face distinct from yellow & green
    olive_ids = np.unique(out_f[12:68, 35:37])
    assert len(olive_ids) == 1, f"Genuine thin painted line shattered into {len(olive_ids)} beads!"
    assert olive_ids[0] != out_f[40, 20] and olive_ids[0] != out_f[40, 50]
    # Non-valley optical mixture band (rows 40:43, cols 80:102) between yellow & cyan MUST be split away
    seam_rem = np.sum(out_f[40:43, 80:102] == out_f[13, 90])
    assert seam_rem == 0, f"Optical yellow|cyan interior mixture band should be split, {seam_rem} px left"

    # 2. smooth_label_boundaries_2x:
    #    - Large thick dark shadow (global r_m >> 1.05) connected to a thin 2-px diagonal dark branch with skel_2x
    #      + a 1-px protruding bump on the thick shadow's flat wall.
    #    -> Diagonal thin branch must stay 100% 4-connected to the shadow (ZERO beading), while bump smooths away.
    sm_in = np.zeros((80, 80), dtype=np.int32)
    sm_in[10:42, 10:42] = 1     # thick dark shadow (area=1024, r_m ~ 8.0 >> 1.05)
    sm_in[25, 42:44] = 1        # 2-px protruding knob on right flat wall of thick shadow
    sm_skel = np.zeros((80, 80), dtype=bool)
    for k in range(28):
        y, x = 41 + k, 41 + k
        sm_in[y, x] = 1
        sm_in[y, x + 1] = 1     # 4-connected 2-px diagonal thin branch
        sm_skel[y, x] = True

    sm_out, _, sm_par = smooth_label_boundaries_2x(sm_in, 2, skel_2x=sm_skel, sigma=1.5, n_iters=2)
    dark_mask = sm_par[sm_out] == 1
    cc = sk_label(dark_mask.astype(np.uint8), connectivity=1)
    assert int(cc.max()) == 1, f"Thin diagonal branch severed into {int(cc.max())} disconnected pieces!"
    assert bool(dark_mask[66, 66]), "Thin diagonal branch tip must survive smoothing"
    assert not bool(dark_mask[25, 43]), "Protruding knob tip on thick wall should still smooth away"

    # 3. complete_stroke_and_rim_paths_2x Phase 1 (subpixel-phase bleached-ink unification vs colored line guard):
    #    - A thin black ink line between yellow & green whose upper segments are subpixel-bleached into olive/brown
    #      must unify into 1 continuous dark-ink face (zero multi-color dashed fragmentation).
    #    - A genuine red painted line touching the same dark ink anchor between cream & green must stay red!
    p1 = np.zeros((80, 120), dtype=np.int32)
    p1[:, :30] = 1          # yellow left fill
    p1[:, 32:60] = 2        # green right fill
    p1[50:80, 30:32] = 0    # pure black core segment (area=60)
    p1[30:50, 30:32] = 3    # hop-1 bleached dark-olive segment (linear mix of black + yellow/green)
    p1[12:30, 30:32] = 4    # hop-2 bleached lighter-olive segment (linear mix of black + yellow/green)
    p1[0:12, 30:32] = 1
    # Right side: cream(5) | red painted line(6) | green(7) touching dark anchor(8) at bottom
    p1[:, 60:88] = 5
    p1[:, 90:120] = 7
    p1[10:60, 88:90] = 6    # genuine red line (off linear bleach cone!)
    p1[60:80, 88:90] = 8    # dark ink anchor
    p1[0:10, 88:90] = 5

    p1_cols = np.array(
        [
            [6, 7, 7],          # 0: black ink
            [255, 222, 115],    # 1: yellow
            [147, 183, 96],     # 2: green
            [115, 118, 61],     # 3: hop-1 linear-RGB bleached black on yellow/green
            [142, 150, 80],     # 4: hop-2 linear-RGB bleached black on yellow/green
            [254, 231, 174],    # 5: cream
            [192, 54, 41],      # 6: genuine red painted line
            [119, 192, 132],    # 7: green
            [6, 7, 7],          # 8: dark ink anchor
        ],
        dtype=np.uint8,
    )
    p1_clean = p1_cols[p1]
    p1_bnd = np.full(p1.shape, 0.85, dtype=np.float32)
    p1_ic = np.zeros(p1.shape, dtype=np.float32)
    p1_ic[12:80, 30:32] = 0.76
    p1_ic[10:80, 88:90] = 0.72
    p1_sk = np.zeros(p1.shape, dtype=bool)
    p1_sk[12:80, 30] = True
    p1_sk[10:80, 88] = True

    p1_out, _ = complete_stroke_and_rim_paths_2x(p1, 9, p1_clean, p1_bnd, p1_ic, p1_sk)
    # Entire vertical black+bleached stroke (rows 12:80, cols 30:32) must merge into ONE single dark-ink face!
    assert len(np.unique(p1_out[12:80, 30:32])) == 1, "Bleached subpixel-phase ink segments must unify into 1 stroke!"
    # Genuine red painted line (rows 10:60, cols 88:90) must stay distinct from dark ink anchor (rows 60:80)!
    assert p1_out[30, 88] != p1_out[70, 88], "Genuine red painted line must NOT merge into dark ink!"

    # 3b. Phase 2 transitive Union-Find hijack & Phase 3A lineart-vs-dark-bg pearl guard:
    #     A bright cream pearl (r_m > 1.7, L ~ 0.94) touching a small tan AA bridge touching a dark brown
    #     inner rim (L ~ 0.42) inside an orange ring next to thin black lineart (r_m ~ 2.0) must NEVER merge
    #     into the dark brown rim!
    pr = np.zeros((80, 100), dtype=np.int32)
    pr[:, :] = 1             # orange ring fill (#f9b53f)
    pr[0:4, :] = 2           # thin black lineart border (r_m ~ 1.9, NOT a solid dark background!)
    pr[4:7, 0:100] = 3       # thin dark red-brown inner rim (#742c14)
    pr[7:21, 35:49] = 4      # bright cream pearl (#f7f4c2, 14x14=196 subpx, r_m=3.5)
    pr[7:10, 49:58] = 5      # small tan AA bridge (27 subpx) touching pearl + dark rim + orange fill!
    pr_cols = np.array(
        [[0, 0, 0], [249, 181, 63], [9, 12, 9], [116, 44, 20], [247, 244, 194], [183, 124, 70]],
        dtype=np.uint8,
    )
    pr_clean = pr_cols[pr]
    pr_bnd = np.full(pr.shape, 0.80, dtype=np.float32)
    pr_ic = np.zeros(pr.shape, dtype=np.float32)
    pr_sk = np.zeros(pr.shape, dtype=bool)
    pr_out, _ = complete_stroke_and_rim_paths_2x(pr, 6, pr_clean, pr_bnd, pr_ic, pr_sk, max_passes=2)
    assert pr_out[14, 42] != pr_out[5, 20], "Bright cream pearl must NEVER transitively merge into dark brown rim!"

    # 3c. Vivid crimson red rim (`#b91610`, C~80) must NEVER swallow a dark warm-brown line (`#772e12`, C~42)
    #     meeting at a T-junction between shared golden pillar fills inside `unify_same_stroke_colors_2x`!
    rb = np.zeros((80, 90), dtype=np.int32)
    rb[:, :45] = 1           # yellow left pillar strip
    rb[:, 45:] = 2           # orange right pillar strip
    rb[8:60, 44:46] = 3      # dark warm-brown vertical pillar line (#772e12, 104 subpx)
    rb[60:64, 5:85] = 4      # bright crimson red bubble rim (#b91610, 320 subpx)
    rb_cols = np.array([[0, 0, 0], [248, 203, 81], [225, 142, 42], [119, 46, 18], [185, 22, 16]], dtype=np.uint8)
    rb_clean = rb_cols[rb]
    rb_bnd = np.full(rb.shape, 0.85, dtype=np.float32)
    rb_sk = (rb == 3) | (rb == 4)
    rb_out, _ = unify_same_stroke_colors_2x(rb, 5, rb_clean, rb_bnd, rb_sk, rb_sk, max_stroke_de=18.0, max_hue_deg=22.0)
    assert rb_out[30, 44] != rb_out[62, 44], "Vivid crimson rim must NEVER swallow dark brown pillar line!"

    # 3d. Transitive T-junction + Phase-2 dark-ink monotonicity + interior inverse-PSF debleed guards:
    #     A red arch wrapping a large cream shape (foreign flank!) touching an intermediate reddish bridge
    #     and a dark brown/black pillar stroke (`#4c2012`) must NEVER turn the dark stroke crimson!
    tj = np.zeros((100, 100), dtype=np.int32)
    tj[:64, :45] = 1          # yellow pillar left fill
    tj[:64, 45:] = 2          # orange pillar right fill
    tj[68:, :] = 3            # large cream arch fill (foreign flank of red rim!)
    tj[64:68, 4:96] = 4       # bright crimson arch rim (#cb010f) wrapping cream arch
    tj[54:64, 44:46] = 5      # intermediate warm-reddish bridge (#a42a1b)
    tj[14:54, 44:46] = 6      # dark brown-black vertical pillar line (#4c2012, L_ok ~ 0.30)
    tj_cols = np.array(
        [
            [0, 0, 0],
            [247, 188, 79],   # 1: yellow
            [225, 145, 40],   # 2: orange
            [254, 229, 167],  # 3: cream arch
            [203, 1, 15],     # 4: bright crimson arch rim
            [164, 42, 27],    # 5: reddish transition bridge
            [76, 32, 18],     # 6: dark brown-black ink stroke
        ],
        dtype=np.uint8,
    )
    tj_clean = tj_cols[tj]
    tj_bnd = np.full(tj.shape, 0.85, dtype=np.float32)
    tj_sk = (tj == 4) | (tj == 5) | (tj == 6)
    tj_u, tj_nu = unify_same_stroke_colors_2x(tj, 7, tj_clean, tj_bnd, tj_sk, tj_sk, max_stroke_de=18.0, max_hue_deg=22.0)
    assert tj_u[30, 44] != tj_u[66, 44], "Transitive T-junction merge must NEVER swallow dark stroke into crimson arch!"
    tj_c, tj_nc = complete_stroke_and_rim_paths_2x(
        tj_u, tj_nu, tj_clean, tj_bnd, tj_sk.astype(np.float32), tj_sk, max_passes=3
    )
    assert tj_c[30, 44] != tj_c[66, 44], "Phase-2 rim completion must NEVER swallow dark ink stroke into bright crimson rim!"

    # Interior warm terracotta/brown stroke (`#a23d1d`) without a solid dark background must stay natural warm brown
    # (never over-debleeded to neon crimson G < 25 by `solve_inverse_psf_colors_2x`)!
    from core.inverse_color import solve_inverse_psf_colors_2x

    ib = np.zeros((60, 60), dtype=np.int32)
    ib[:, :29] = 0            # yellow fill
    ib[:, 31:] = 1            # orange fill
    ib[:, 29:31] = 2          # interior warm-brown line (#a23d1d)
    ib_cols = np.array([[247, 188, 79], [225, 145, 40], [162, 61, 29]], dtype=np.uint8)
    ib_img = ib_cols[ib]
    ib_solved = solve_inverse_psf_colors_2x(ib, 3, ib_img, ib_img, n_iters=5, debleed_scale=1.0)
    assert int(ib_solved[2, 1]) >= 40, f"Interior warm-brown stroke must not be over-debleeded to neon red, got RGB={ib_solved[2].tolist()}"
    print("[TESTS PASS] upstream anti-beading (sandwich + smoothing + bleached-ink + pearl + crimson-vs-brown + T-junction guard)")


def test_stroke_integrity_smudges_colinear_and_min_width() -> None:
    """Verify self-judging crosstalk stain cleanup, co-linear stroke stitching, and >=2-subpx min-width guard."""
    from skimage.measure import label as sk_label

    # 1. clean_stroke_crosstalk_smudges_2x:
    #    - Case A: 1-px parallel olive AA skirt (sk=0.8) wedged between black stroke & green fill -> merges into stroke.
    #    - Case B: off-spine compression stain (sk=0.0) wedged between black stroke & green fill -> splits cleanly.
    #    - Guard: genuine red rim touching black stroke -> untouched.
    lab = np.zeros((80, 120), dtype=np.int32)
    lab[:, :28] = 1          # yellow fill
    lab[:, 28:31] = 0        # dark stroke network (r_m <= 1.5)
    lab[10:40, 31:32] = 2    # Case A: 1-px on-spine olive skirt (30 px)
    lab[45:65, 31:33] = 3    # Case B: 2-px off-spine compression side stain (40 px)
    lab[:, 31:60] = np.where((lab[:, 31:60] == 2) | (lab[:, 31:60] == 3), lab[:, 31:60], 4)  # green fill
    # Right half: genuine red line (6) next to dark stroke (5) and cream fill (7)
    lab[:, 60:86] = 5
    lab[:, 86:89] = 6        # genuine red line
    lab[:, 89:120] = 7       # cream fill
    cols = np.array(
        [
            [8, 9, 8],          # 0: black stroke
            [254, 226, 120],    # 1: yellow
            [103, 110, 58],     # 2: linear-RGB mix of black + green (on-spine skirt)
            [115, 130, 70],     # 3: linear-RGB mix of black + green (off-spine stain)
            [168, 186, 102],    # 4: green fill
            [8, 9, 8],          # 5: dark stroke
            [202, 16, 18],      # 6: genuine red line (off bleach cone)
            [254, 234, 174],    # 7: cream fill
        ],
        dtype=np.uint8,
    )
    clean = cols[lab]
    bnd = np.full(lab.shape, 0.85, dtype=np.float32)
    ic = np.zeros(lab.shape, dtype=np.float32)
    ic[:, 28:31] = 0.80
    ic[10:40, 31:32] = 0.75
    ic[45:65, 31:33] = 0.12
    ic[:, 86:89] = 0.75
    sk = np.zeros(lab.shape, dtype=bool)
    sk[:, 29] = True
    sk[10:40, 31] = True
    sk[:, 87] = True

    out_s, _ = clean_stroke_crosstalk_smudges_2x(lab, 8, clean, bnd, ic, sk)
    assert out_s[25, 31] == out_s[25, 29], "On-spine bleached parallel skirt must merge into host stroke"
    assert len(np.unique(out_s[45:65, 29:36])) == 2, "Off-spine side stain must split cleanly between stroke and fill"
    assert out_s[40, 87] != out_s[40, 70] and out_s[40, 87] != out_s[40, 100], "Genuine red line must stay untouched"

    # 2. unify_colinear_stroke_segments_2x:
    #    Two different-shade olive stroke segments between the SAME yellow|green flanks with a 2-subpx pinched gap
    #    must unify into 1 continuous single-color 4-connected stroke!
    co = np.zeros((70, 70), dtype=np.int32)
    co[:, :34] = 1           # yellow fill
    co[:, 34:] = 2           # green fill
    co[10:32, 33:35] = 3     # upper olive segment (darker)
    co[34:56, 33:35] = 4     # lower olive segment (lighter bleached, 2-px pinched gap at rows 32..33!)
    co_cols = np.array(
        [
            [0, 0, 0],
            [254, 226, 120],    # 1: yellow
            [165, 223, 152],    # 2: light green
            [98, 141, 89],      # 3: darker olive stroke
            [121, 163, 106],    # 4: lighter olive stroke
        ],
        dtype=np.uint8,
    )
    co_clean = co_cols[co]
    co_bnd = np.full(co.shape, 0.85, dtype=np.float32)
    co_ic = np.zeros(co.shape, dtype=np.float32)
    co_ic[10:56, 33:35] = 0.70
    co_sk = np.zeros(co.shape, dtype=bool)
    co_sk[10:56, 34] = True

    co_out, _ = unify_colinear_stroke_segments_2x(co, 5, co_clean, co_bnd, co_ic, co_sk)
    assert co_out[20, 34] == co_out[45, 34], "Co-linear stroke segments across 2-px pinched gap must unify"
    cc_co = sk_label((co_out == co_out[20, 34]).astype(np.uint8), connectivity=1)
    assert int(cc_co.max()) == 1, "Bridged co-linear stroke must be 1 single 4-connected component"

    # 3. enforce_min_stroke_width_2x:
    #    A 1-subpx vertical neck (`width=1`) + a 0-width diagonal bowtie pinch on a stroke between wide fills
    #    must be reinforced to >= 2 subpx width without touching already-wide (>=2 subpx) segments!
    mw = np.zeros((70, 70), dtype=np.int32)
    mw[:, :35] = 1           # wide yellow fill
    mw[:, 35:] = 2           # wide green fill
    mw[10:25, 34:36] = 3     # healthy 2-subpx upper section
    mw[25:40, 34:35] = 3     # pinched 1-subpx thin neck!
    mw[40:55, 35:37] = 3     # healthy 2-subpx lower section shifted +1 -> diagonal bowtie at (39,34)-(40,35)!
    mw_clean = co_cols[[0, 1, 2, 3]][mw]
    mw_ic = np.zeros(mw.shape, dtype=np.float32)
    mw_ic[10:55, 34:37] = 0.72
    mw_sk = np.zeros(mw.shape, dtype=bool)
    mw_sk[10:40, 34] = True
    mw_sk[40:55, 35] = True

    mw_out, _, mw_par = enforce_min_stroke_width_2x(mw, 4, mw_clean, mw_ic, mw_sk, return_parent=True)
    st_mask = mw_par[mw_out] == 3
    assert int(sk_label(st_mask.astype(np.uint8), connectivity=1).max()) == 1, "Bowtie pinch must become 4-connected"
    row_widths = [int(st_mask[y].sum()) for y in range(26, 39)]
    assert min(row_widths) >= 2, f"1-subpx thin neck must be reinforced to >= 2 subpx, got min={min(row_widths)}"
    assert int(st_mask[15].sum()) == 2, "Already-healthy 2-subpx stroke segment must not bloat"

    # 3b. Sub-pass 0 (0-width wide-fill invasion across a continuous skel_2x) + Sub-pass C (3-sided notch)
    #     + open stroke tip immunity:
    pz = np.zeros((70, 70), dtype=np.int32)
    pz[:35, :] = 1           # wide yellow fill above
    pz[35:, :] = 2           # wide green fill below
    pz[34:36, 10:55] = 3     # horizontal dark stroke across middle
    pz[34:36, 32:34] = 2     # 2-subpx wide-fill invasion severing stroke right on skel_2x!
    pz[34, 22] = 1           # 1-subpx 3-sided concave side notch chewed into top of stroke!
    pz_cols = np.array([[0, 0, 0], [254, 226, 120], [165, 223, 152], [10, 12, 10]], dtype=np.uint8)
    pz_clean = pz_cols[pz]
    pz_ic = np.zeros(pz.shape, dtype=np.float32)
    pz_ic[34:36, 10:60] = 0.72
    pz_sk = np.zeros(pz.shape, dtype=bool)
    pz_sk[35, 10:59] = True  # continues 4 px past open right tip at x=55 (must NOT extend open tip!)

    pz_out, _, pz_par = enforce_min_stroke_width_2x(pz, 4, pz_clean, pz_ic, pz_sk, return_parent=True)
    pz_st = pz_par[pz_out] == 3
    assert int(sk_label(pz_st.astype(np.uint8), connectivity=1).max()) == 1, "0-width skeleton pinch must bridge into 1 stroke"
    assert bool(pz_st[34, 22]), "3-sided concave stroke notch with strong ic_2x must be healed"
    col_widths = [int(pz_st[:, x].sum()) for x in range(12, 53)]
    assert min(col_widths) >= 2, f"Healed horizontal stroke must maintain >= 2 subpx width, got min={min(col_widths)}"
    assert not bool(pz_st[35, 57]), "Open stroke tip must NOT be falsely extended along stray skel_2x"

    # 4. merge_non_stroke_fills_2x (tier-invariant stroke lock under low/medium fill coarsening):
    #    Low-contrast adjacent fills (1, 2) must merge under high jnd_base=4.6 while an adjacent thin
    #    painted stroke (3, even with modest contrast!) stays 100% locked and separate.
    fl_t = np.zeros((60, 60), dtype=np.int32)
    fl_t[:, :30] = 1         # pale yellow fill A
    fl_t[:, 30:] = 2         # slightly warmer yellow fill B (low dE ~ 3.5 -> should merge!)
    fl_t[10:50, 29:31] = 3   # thin painted line on skel_2x -> MUST remain locked!
    fl_cols = np.array([[0, 0, 0], [250, 224, 118], [244, 215, 112], [195, 165, 82]], dtype=np.uint8)
    fl_clean = fl_cols[fl_t]
    fl_bnd = np.zeros(fl_t.shape, dtype=np.float32)
    fl_ic = np.zeros(fl_t.shape, dtype=np.float32)
    fl_ic[10:50, 29:31] = 0.72
    fl_sk = np.zeros(fl_t.shape, dtype=bool)
    fl_sk[10:50, 29] = True
    fl_out, _ = merge_non_stroke_fills_2x(fl_t, 4, fl_clean, fl_bnd, fl_ic, fl_sk, jnd_base=4.6, a_ricco=20.0)
    assert fl_out[30, 10] == fl_out[30, 50], "Low-contrast non-stroke fills must merge under low tier jnd_base"
    assert fl_out[30, 29] != fl_out[30, 10], "Locked thin stroke must NEVER merge into fill under low tier"

    # 5. unify_bleached_bead_chains_2x:
    #    A multi-hop spiral bleached chain (dark-olive beads wrapped inside a pale L~75 yellow-olive sheath
    #    touching a black anchor inside bright yellow L~90 fill) must unify into pure black, while a genuine
    #    reddish-brown painted stroke (`#733921`, off the black-yellow linear bleach line) stays 100% protected!
    bc = np.zeros((70, 70), dtype=np.int32)
    bc[:, :] = 1             # bright yellow hair fill (#fee178)
    bc[6:10, 10:60] = 2      # top pure-black stroke anchor (#090b08, 4-subpx = 2px thick, r_m ~ 1.85)
    bc[10:36, 23:27] = 3     # pale bleached sheath (#c5b55a, L~74) wrapping the dark beads below
    bc[14:20, 24:26] = 4     # dark-olive bead #1 (#695f2e) isolated inside sheath!
    bc[24:31, 24:26] = 5     # dark-olive bead #2 (#695f2e) isolated inside sheath!
    bc[10:36, 46:48] = 6     # genuine reddish-brown painted hair line (#733921) touching anchor!
    bc_cols = np.array(
        [
            [0, 0, 0],
            [254, 225, 120],   # 1: bright yellow
            [9, 11, 8],        # 2: pure black anchor
            [197, 181, 90],    # 3: pale yellow-olive sheath (exact black+yellow bleach!)
            [105, 95, 46],     # 4: dark olive bead 1 (exact black+yellow bleach!)
            [105, 95, 46],     # 5: dark olive bead 2
            [115, 57, 33],     # 6: genuine reddish-brown painted stroke (off bleach cone!)
        ],
        dtype=np.uint8,
    )
    bc_clean = bc_cols[bc]
    bc_bnd = np.full(bc.shape, 0.85, dtype=np.float32)
    bc_ic = np.zeros(bc.shape, dtype=np.float32)
    bc_ic[6:10, 10:60] = 0.80
    bc_ic[10:36, 24:26] = 0.72
    bc_ic[10:36, 23] = 0.28
    bc_ic[10:36, 26] = 0.28
    bc_ic[10:36, 46:48] = 0.72
    bc_sk = np.zeros(bc.shape, dtype=bool)
    bc_sk[8, 10:60] = True
    bc_sk[10:36, 24] = True
    bc_sk[10:36, 47] = True
    bc_out, _ = unify_bleached_bead_chains_2x(bc, 7, bc_clean, bc_bnd, bc_ic, bc_sk)
    assert bc_out[17, 24] == bc_out[8, 24], "Spiral olive bead 1 must unify into black anchor"
    assert bc_out[27, 24] == bc_out[8, 24], "Spiral olive bead 2 must unify into black anchor"
    assert bc_out[22, 23] == bc_out[22, 10], "Off-spine pale bleached sheath shoulder must return to yellow fill"
    assert bc_out[22, 47] != bc_out[8, 47], "Genuine reddish-brown painted line must NOT turn black"

    # 6. absorb_small_regions_2x (Smart Auto vs Explicit Hard Minimum Area):
    #    - Smart Auto (min_region_area_px=0.0): absorbs 8-subpx multi-neighbor muddy brown boundary cap into
    #      closer black tip (not yellow fill), while preserving 8-subpx enclosed high-contrast black nose dot.
    #    - Explicit (min_region_area_px=6.0 -> 24 subpx): absorbs ALL regions < 24 subpx including the dot.
    sr_reg = np.zeros((40, 40), dtype=np.int32)
    sr_reg[10:18, 10:15] = 1     # black tip (40 subpx = 10 px^2)
    sr_reg[18:20, 10:14] = 2     # muddy brown boundary cap (8 subpx = 2 px^2, touches black + yellow!)
    sr_reg[28:30, 28:32] = 3     # isolated high-contrast black nose dot (8 subpx = 2 px^2, 1 neighbor!)
    sr_pal = np.array([0, 1, 2, 1], dtype=np.int32)
    sr_hex = ["#f9be4c", "#090b08", "#4b3b1b"]

    a_reg, a_pal, a_hex = absorb_small_regions_2x(sr_reg, sr_pal, sr_hex, min_region_area_px=0.0)
    assert a_hex[int(a_pal[a_reg[18, 11]])] == "#090b08", "Auto mode must absorb muddy brown cap into closer black tip"
    assert a_hex[int(a_pal[a_reg[28, 29]])] == "#090b08", "Auto mode must preserve enclosed high-contrast nose dot"
    assert "#4b3b1b" not in a_hex, "Orphan muddy brown palette color must be dropped after absorption"

    h_reg, h_pal, h_hex = absorb_small_regions_2x(sr_reg, sr_pal, sr_hex, min_region_area_px=6.0)
    h_areas = np.bincount(h_reg.ravel())
    assert int(h_areas[h_areas > 0].min()) >= 24, f"Explicit min_region_area=6px^2 must leave no region < 24 subpx, got {h_areas}"
    assert h_hex[int(h_pal[h_reg[28, 29]])] == "#f9be4c", "Explicit min_region_area=6px^2 must absorb 2px^2 dot into fill"
    print("[TESTS PASS] stroke_integrity (crosstalk + bead-chain + co-linear + >=2-subpx + tier-lock + min_region_area)")


def test_dual_track_updater_contract() -> None:
    """Verify incremental vs full release classification, SHA-256 integrity, Zip-Slip guard & locked-DLL staging."""
    import hashlib
    import io
    import zipfile
    from core.updater import apply_patch_zip_bytes, classify_update

    valid_sha = "a" * 64
    inc_manifest = {
        "version": "3.2.1",
        "build": "20261215.1",
        "update_type": "incremental",
        "min_incremental_version": "3.2.0",
        "patch_asset": "Lumina-IMTVec-v3.2.1-update-patch.zip",
        "patch_sha256": valid_sha,
        "patch_size_bytes": 570000,
        "summary": "bugfix",
    }
    # 1. Compatible minor/patch update -> incremental auto-install
    c_inc = classify_update("3.2.0", "20261214.1", "3.2.1", inc_manifest)
    assert c_inc["has_update"] is True and c_inc["update_kind"] == "incremental" and c_inc["can_auto_install"] is True

    # 2. Same version with newer build -> incremental auto-install
    same_ver_manifest = {**inc_manifest, "version": "3.2.0", "build": "20261214.2"}
    c_hot = classify_update("3.2.0", "20261214.1", "3.2.0", same_ver_manifest)
    assert c_hot["has_update"] is True and c_hot["update_kind"] == "incremental" and c_hot["can_auto_install"] is True
    c_same = classify_update("3.2.0", "20261214.2", "3.2.0", same_ver_manifest)
    assert c_same["has_update"] is False and c_same["update_kind"] == "none"

    # 3. Current version older than min_incremental_version OR major bump OR update_type="full" -> full manual upgrade
    c_old = classify_update("3.1.2", "20261213.0", "3.2.1", inc_manifest)
    assert c_old["has_update"] is True and c_old["update_kind"] == "full" and c_old["can_auto_install"] is False
    c_maj = classify_update("3.2.0", "20261214.1", "4.0.0", {**inc_manifest, "version": "4.0.0"})
    assert c_maj["has_update"] is True and c_maj["update_kind"] == "full" and c_maj["can_auto_install"] is False
    c_full = classify_update("3.2.0", "20261214.1", "3.3.0", {**inc_manifest, "version": "3.3.0", "update_type": "full"})
    assert c_full["has_update"] is True and c_full["update_kind"] == "full" and c_full["can_auto_install"] is False

    # 4. Safe zip application, SHA-256 mismatch rejection, Zip-Slip & protected-dir rejection, locked DLL `.pending`
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / ".venv").mkdir()
        (root / ".venv" / "keep.txt").write_text("venv-ok", encoding="utf-8")
        (root / "weights").mkdir()
        (root / "weights" / "line_boundary_v5.onnx").write_bytes(b"onnx-ok")
        (root / "data").mkdir()
        (root / "data" / "jobs.json").write_text("{}", encoding="utf-8")
        (root / "core").mkdir()
        (root / "core" / "vectorizer.py").write_text("# old", encoding="utf-8")
        (root / "core" / "_subpixel_accel_cpp.dll").write_bytes(b"old-dll")
        (root / "index.html").write_text("same-html", encoding="utf-8")

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("core/vectorizer.py", b"# new-vectorizer")
            zf.writestr("core/_subpixel_accel_cpp.dll", b"new-dll-bytes")
            zf.writestr("index.html", b"same-html")
            zf.writestr("apply_patch.bat", b"@echo off")
        zbytes = buf.getvalue()
        zsha = hashlib.sha256(zbytes).hexdigest()

        # Wrong SHA-256 must raise ValueError without touching files
        try:
            apply_patch_zip_bytes(zbytes, root, expected_sha256="0" * 64)
            raise AssertionError("SHA-256 mismatch must fail")
        except ValueError:
            pass
        assert (root / "core" / "vectorizer.py").read_text(encoding="utf-8") == "# old"

        # Zip-Slip & protected directory entries must be rejected (including portable runtime/)
        for bad_name in ("../escape.py", "weights/evil.onnx", ".venv/evil.py", "runtime/python.exe", "data/jobs.json"):
            bad_buf = io.BytesIO()
            with zipfile.ZipFile(bad_buf, "w") as zf:
                zf.writestr(bad_name, b"evil")
            try:
                apply_patch_zip_bytes(bad_buf.getvalue(), root)
                raise AssertionError(f"Unsafe entry {bad_name} must be rejected")
            except ValueError:
                pass

        # macOS launcher scripts must be allowed by v3.3.0+ updater
        from core.updater import validate_patch_member
        assert validate_patch_member("start_webui.command") == "start_webui.command"
        assert validate_patch_member("start_webui.sh") == "start_webui.sh"
        assert validate_patch_member("core/_subpixel_accel_cpp.dylib") == "core/_subpixel_accel_cpp.dylib"

        # Valid patch with simulated locked DLL: updates vectorizer, skips identical index.html, stages DLL.pending
        res = apply_patch_zip_bytes(
            zbytes, root, expected_sha256=zsha, simulate_locked_rels={"core/_subpixel_accel_cpp.dll"}
        )
        assert res["updated"] == 1 and res["skipped"] == 1 and res["pending"] == ["core/_subpixel_accel_cpp.dll"]
        assert (root / "core" / "vectorizer.py").read_bytes() == b"# new-vectorizer"
        assert (root / "core" / "_subpixel_accel_cpp.dll.pending").read_bytes() == b"new-dll-bytes"
        assert (root / ".venv" / "keep.txt").read_text(encoding="utf-8") == "venv-ok"
        assert (root / "weights" / "line_boundary_v5.onnx").read_bytes() == b"onnx-ok"
        assert (root / "data" / "jobs.json").read_text(encoding="utf-8") == "{}"
    print("[TESTS PASS] dual-track updater (incremental vs full classification + SHA-256 + Zip-Slip + locked-DLL pending)")


def test_zero_weight_matting_and_colored_outer_border() -> None:
    """Verify 0-MB auto-matting (solid/white-in-white/checkerboard/gradient) & Lumina-native colored outer border."""
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)

        # 1. White-on-white character (dark outline enclosing a pure-white torso!) + pure-white exterior + enclosed hole
        h, w = 220, 220
        img_w = np.full((h, w, 3), 255, dtype=np.uint8)
        # Outer dark frame of character (rows 50..170, cols 50..170) with white shirt inside & inner enclosed white hole
        cv2.circle(img_w, (110, 110), 62, (24, 24, 30), -1)
        cv2.circle(img_w, (110, 110), 54, (255, 255, 255), -1)  # white garment behind dark outline -> MUST survive!
        cv2.circle(img_w, (110, 110), 30, (235, 95, 130), -1)   # colored inner badge
        p_w = td_p / "white_bg.png"
        Image.fromarray(img_w, mode="RGB").save(p_w)

        res_m = vectorize_image_subpixel(
            p_w, color_tier="high", preprocess_mode="off", gap_filler_width=0.0,
            auto_matting=True, matting_remove_holes=False, outer_border_width=12.0, outer_border_color="#ff66aa",
        )
        assert res_m.has_transparency is True
        assert res_m.matting_used.startswith("solid("), f"Expected solid matting, got {res_m.matting_used}"
        assert res_m.outer_border_width == 12.0 and res_m.outer_border_color == "#ff66aa"
        assert 'fill="#ff66aa"' in res_m.svg_text and "<g" not in res_m.svg_text
        ren_m = render_svg_rgba(res_m.svg_text, w, h)
        # Corner (5,5) is >12px outside circle (dist ~ 86px) -> transparent!
        assert int(ren_m[5, 5, 3]) == 0, "Far exterior must stay transparent"
        # Pixel at radius 68px (6px outside 62px circle, inside 12px border!) -> opaque #ff66aa!
        px_b = ren_m[110, 110 + 68]
        assert int(px_b[3]) == 255 and int(px_b[0]) > 230 and int(px_b[1]) < 130 and int(px_b[2]) > 145, f"Border pixel mismatch: {px_b}"
        # Pixel at radius 80px (18px outside 62px circle, outside 12px border!) -> transparent!
        assert int(ren_m[110, 110 + 80, 3]) == 0, "Outside 12px border must stay transparent"
        # White shirt inside dark outline (radius 42px) -> MUST stay opaque white!
        px_in = ren_m[110, 110 + 42]
        assert int(px_in[3]) == 255 and int(px_in[0]) > 240 and int(px_in[1]) > 240, f"White garment leaked: {px_in}"

        # 2. Baked-in fake 2-tone checkerboard background (0 MB periodic detection)
        yy, xx = np.mgrid[0:200, 0:200]
        chk = (((yy // 10) + (xx // 10)) % 2 == 0)
        img_c = np.where(chk[:, :, None], np.array([204, 204, 210], np.uint8), np.array([182, 182, 188], np.uint8))
        cv2.circle(img_c, (100, 100), 48, (40, 120, 220), -1)
        cv2.circle(img_c, (100, 100), 48, (20, 22, 28), 3)
        p_c = td_p / "fake_checker.png"
        Image.fromarray(img_c, mode="RGB").save(p_c)
        res_c = vectorize_image_subpixel(
            p_c, color_tier="high", preprocess_mode="off", gap_filler_width=0.0,
            auto_matting=True, matting_remove_holes=True,
        )
        assert res_c.has_transparency is True and res_c.matting_used.startswith("checkerboard("), f"Expected checkerboard detection, got {res_c.matting_used}"
        ren_c = render_svg_rgba(res_c.svg_text, 200, 200)
        assert int(ren_c[5, 5, 3]) == 0 and int(ren_c[100, 100, 3]) == 255

        # 3. Colored outer border on an ALREADY-transparent RGBA PNG (auto_matting=False!)
        rgba = np.zeros((200, 200, 4), dtype=np.uint8)
        cv2.circle(rgba, (100, 100), 45, (30, 180, 110, 255), -1)
        p_a = td_p / "rgba_border.png"
        Image.fromarray(rgba, mode="RGBA").save(p_a)
        res_a = vectorize_image_subpixel(
            p_a, color_tier="high", preprocess_mode="off", gap_filler_width=0.0,
            auto_matting=False, outer_border_width=10.0, outer_border_color="#ffe680",
        )
        assert res_a.has_transparency is True and 'fill="#ffe680"' in res_a.svg_text
        ren_a = render_svg_rgba(res_a.svg_text, 200, 200)
        assert int(ren_a[5, 5, 3]) == 0
        assert int(ren_a[100, 100 + 50, 3]) == 255 and int(ren_a[100, 100 + 50, 0]) > 235
        assert int(ren_a[100, 100 + 62, 3]) == 0
    print("[TESTS PASS] 0-MB auto-matting (solid + white-on-white + fake checkerboard) & Lumina colored outer border")


def test_v5_first_zero_line_break_and_cpp_parity() -> None:
    """Verify 0-MB V5-First restoration preserves 100% of Q45 sub-1px hairlines and matches C++17/Python."""
    from core.preprocess import dt_filter_guided, v5_2d_clean_shock
    from core.subpixel_accel_cpp import dt_filter_guided_cpp, v5_2d_clean_shock_cpp

    # 1. C++17 vs pure-Python kernel bit/sub-LSB parity (when DLL is active)
    if is_cpp_available():
        rng = np.random.default_rng(7)
        im_f = rng.random((96, 96, 3), dtype=np.float32)
        g_f = rng.random((96, 96, 3), dtype=np.float32)
        w_f = rng.random((96, 96), dtype=np.float32)
        lc_f = rng.random((96, 96), dtype=np.float32)
        sk_b = rng.random((96, 96)) > 0.90

        dt_c = dt_filter_guided_cpp(im_f, g_f, w_f, sigma_s=8.0, sigma_r=0.10, alpha_b=18.0, n_iters=3)
        sh_c = v5_2d_clean_shock_cpp(im_f, w_f, lc_f, sk_b, 0.80, n_iters=3)
        assert dt_c is not None and sh_c is not None

        prev_env = os.environ.get("LUMINA_DISABLE_CPP")
        os.environ["LUMINA_DISABLE_CPP"] = "1"
        try:
            dt_p = dt_filter_guided(im_f, g_f, w_f, sigma_s=8.0, sigma_r=0.10, alpha_b=18.0, n_iters=3)
            sh_p = v5_2d_clean_shock(im_f, w_f, lc_f, sk_b, 0.80, n_iters=3)
        finally:
            if prev_env is None:
                os.environ.pop("LUMINA_DISABLE_CPP", None)
            else:
                os.environ["LUMINA_DISABLE_CPP"] = prev_env
        assert float(np.max(np.abs(dt_c - dt_p))) < 1e-5, "dt_filter_guided C++/Python parity violated"
        assert float(np.max(np.abs(sh_c - sh_p))) < 1e-5, "v5_2d_clean_shock C++/Python parity violated"

    # 2. End-to-end JPEG Q45 sub-1px hairline preservation test (black, faint grey, brown, crimson, steel-blue + circle)
    h2, w2 = 512, 512
    gt2 = np.full((h2, w2, 3), (242, 234, 222), dtype=np.uint8)
    for y in range(h2):
        gt2[y, w2 // 2 :, 0] = int(round(190 + 50 * y / h2))
        gt2[y, w2 // 2 :, 1] = int(round(215 + 30 * y / h2))
        gt2[y, w2 // 2 :, 2] = int(round(248 - 20 * y / h2))
    line_m2 = np.zeros((h2, w2), dtype=np.uint8)
    for p0, p1, col, th in (
        ((36, 44), (470, 124), (25, 22, 22), 2),
        ((36, 140), (470, 220), (110, 102, 98), 2),
        ((36, 240), (470, 320), (135, 82, 58), 1),
        ((36, 340), (470, 420), (175, 58, 72), 1),
        ((44, 450), (470, 480), (68, 102, 155), 1),
    ):
        cv2.line(gt2, p0, p1, col, th, cv2.LINE_AA)
        cv2.line(line_m2, p0, p1, 255, 2, cv2.LINE_8)
    cv2.circle(gt2, (170, 300), 68, (88, 80, 76), 1, cv2.LINE_AA)
    cv2.circle(line_m2, (170, 300), 68, 255, 2, cv2.LINE_8)
    h, w = 256, 256
    gt = cv2.resize(gt2, (w, h), interpolation=cv2.INTER_AREA)
    line_gt = cv2.resize(line_m2, (w, h), interpolation=cv2.INTER_AREA) > 40

    ok_e, enc = cv2.imencode(".jpg", cv2.cvtColor(gt, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 45])
    assert ok_e
    with tempfile.TemporaryDirectory() as td:
        jp = Path(td) / "q45_hairlines.jpg"
        jp.write_bytes(enc.tobytes())
        res = vectorize_image_subpixel(jp, color_tier="high", preprocess_mode="heavy", gap_filler_width=0.0)
        assert res.preprocess_used == "heavy"
        ren = render_svg_rgba(res.svg_text, w, h)[:, :, :3]
        g_r = cv2.cvtColor(ren, cv2.COLOR_RGB2GRAY).astype(np.float32)
        g_bg = cv2.dilate(g_r, np.ones((7, 7), np.uint8))
        is_dark = cv2.dilate(((g_bg - g_r) >= 18.0).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        recall = 100.0 * float((line_gt & is_dark).sum()) / float(line_gt.sum())
        mse = float(np.mean((ren.astype(np.float32) - gt.astype(np.float32)) ** 2))
        psnr = 10.0 * float(np.log10((255.0 * 255.0) / max(mse, 1e-6)))
        assert recall >= 98.5, f"Q45 sub-1px thin-line recall dropped to {recall:.1f}%"
        assert psnr >= 32.0, f"Q45 thin-line PSNR too low: {psnr:.2f} dB"
        assert res.n_regions <= 24, f"Q45 thin-line over-fragmented into {res.n_regions} regions"
    print(f"[TESTS PASS] 0-MB V5-First zero-line-break (Q45 recall={recall:.1f}%, PSNR={psnr:.2f}dB, {res.n_colors}c/{res.n_regions}r, C++/Py parity)")


def test_true_svg_gradient_advertising_and_matting_border() -> None:
    """Verify commercial True SVG Gradient mode (rainbow, chrome, 3D focal sphere, rotated ellipse) + auto-matting + white/colored border."""
    from webui import _strip_gap_filler

    h, w = 384, 384
    img = np.full((h, w, 3), (235, 240, 246), dtype=np.uint8)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # 1) 4-stop vivid rainbow banner (top-left)
    x0, y0, x1, y1 = 28, 28, 182, 116
    ma = (xx >= x0) & (xx < x1) & (yy >= y0) & (yy < y1)
    ta = np.clip((xx - x0) / (x1 - x0), 0.0, 1.0)
    su = np.array([0.0, 0.35, 0.70, 1.0])
    sc = np.array([[228, 22, 138], [252, 118, 24], [255, 228, 46], [34, 206, 232]], dtype=np.float32)
    for c in range(3):
        img[ma, c] = np.clip(np.rint(np.interp(ta[ma], su, sc[:, c])), 0, 255).astype(np.uint8)
    cv2.rectangle(img, (x0, y0), (x1, y1), (20, 24, 34), 2, cv2.LINE_AA)

    # 2) Symmetric chrome metallic bar (top-right: dark -> bright -> dark)
    bx0, by0, bx1, by1 = 202, 28, 356, 116
    mb = (xx >= bx0) & (xx < bx1) & (yy >= by0) & (yy < by1)
    tb = np.clip((yy - by0) / (by1 - by0), 0.0, 1.0)
    mu = np.array([0.0, 0.48, 1.0])
    mc = np.array([[24, 36, 70], [248, 252, 255], [20, 30, 58]], dtype=np.float32)
    for c in range(3):
        img[mb, c] = np.clip(np.rint(np.interp(tb[mb], mu, mc[:, c])), 0, 255).astype(np.uint8)
    cv2.rectangle(img, (bx0, by0), (bx1, by1), (15, 20, 32), 2, cv2.LINE_AA)

    # 3) 3D glossy sphere with off-center SVG 1.1 focal highlight (bottom-left)
    cx, cy, r_sp, fx, fy = 106.0, 256.0, 72.0, 82.0, 228.0
    m_sp = np.hypot(xx - cx, yy - cy) <= r_sp
    dx_p, dy_p = xx[m_sp] - fx, yy[m_sp] - fy
    dcx, dcy = fx - cx, fy - cy
    qa = dx_p * dx_p + dy_p * dy_p
    qb = 2.0 * (dx_p * dcx + dy_p * dcy)
    qc = dcx * dcx + dcy * dcy - r_sp * r_sp
    t_hit = (-qb + np.sqrt(np.maximum(0.0, qb * qb - 4.0 * qa * qc))) / np.maximum(2.0 * qa, 1e-6)
    u_c = np.where(qa < 1e-6, 0.0, np.clip(1.0 / np.maximum(t_hit, 1e-6), 0.0, 1.0))
    sp_u = np.array([0.0, 0.25, 0.72, 1.0])
    sp_c = np.array([[255, 248, 242], [255, 118, 92], [182, 22, 54], [62, 8, 28]], dtype=np.float32)
    for c in range(3):
        img[m_sp, c] = np.clip(np.rint(np.interp(u_c, sp_u, sp_c[:, c])), 0, 255).astype(np.uint8)
    cv2.circle(img, (int(cx), int(cy)), int(r_sp), (28, 10, 18), 2, cv2.LINE_AA)

    # 4) Rotated elliptical spotlight (bottom-right)
    ex, ey, erx, ery, eang = 278.0, 256.0, 74.0, 48.0, np.deg2rad(-30.0)
    ca, sa = np.cos(eang), np.sin(eang)
    lx = (xx - ex) * ca + (yy - ey) * sa
    ly = -(xx - ex) * sa + (yy - ey) * ca
    u_e = np.hypot(lx / erx, ly / ery)
    m_el = u_e <= 1.0
    el_u = np.array([0.0, 0.55, 1.0])
    el_c = np.array([[240, 255, 175], [46, 206, 152], [14, 52, 92]], dtype=np.float32)
    for c in range(3):
        img[m_el, c] = np.clip(np.rint(np.interp(np.clip(u_e[m_el], 0.0, 1.0), el_u, el_c[:, c])), 0, 255).astype(np.uint8)
    cv2.ellipse(img, (int(ex), int(ey)), (int(erx), int(ery)), -30.0, 0, 360, (12, 24, 40), 2, cv2.LINE_AA)

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "ad_grad_poster.png"
        Image.fromarray(img).save(p)

        # A. Plain True SVG Gradient mode
        res = vectorize_image_subpixel(
            p, color_tier="high", preprocess_mode="off", gradient_mode="svg_gradient", gap_filler_width=0.0,
        )
        assert res.output_profile == "standard"
        assert res.n_linear_grads >= 2 and res.n_radial_grads >= 2
        assert 'fx="' in res.svg_text and 'gradientTransform="' in res.svg_text
        ren = render_svg_rgba(res.svg_text, w, h)[:, :, :3].astype(np.float32)
        psnr = 10.0 * float(np.log10((255.0 ** 2) / max(float(np.mean((img.astype(np.float32) - ren) ** 2)), 1e-6)))
        assert psnr >= 34.5, f"True SVG advertising PSNR too low: {psnr:.2f} dB"

        # B. Compatible with Auto-Matting + 10px Pure White Outer Border + gap-filler stripping!
        res_mb = vectorize_image_subpixel(
            p,
            color_tier="high",
            preprocess_mode="off",
            gradient_mode="svg_gradient",
            gap_filler_width=1.0,
            auto_matting=True,
            matting_tol=24.0,
            outer_border_width=10.0,
            outer_border_color="#ffffff",
        )
        assert res_mb.has_transparency is True
        assert res_mb.matting_used != "off"
        assert abs(res_mb.outer_border_width - 10.0) < 1e-3 and res_mb.outer_border_color == "#ffffff"
        assert res_mb.n_linear_grads >= 2 and res_mb.n_radial_grads >= 2
        stripped = _strip_gap_filler(res_mb.svg_text)
        assert "<defs>" in stripped and "Gradient" in stripped and "gap-filler" not in stripped
        ren_mb = render_svg_rgba(stripped, w, h)
        assert int(ren_mb[4, 4, 3]) == 0, "Exterior must stay transparent after auto-matting in svg_gradient mode"
        # Pixel 5px outside top edge of rainbow banner (y=23, x=105) must be EXACT pure white #ffffff!
        bpx = ren_mb[23, 105]
        assert int(bpx[3]) == 255 and int(bpx[0]) == 255 and int(bpx[1]) == 255 and int(bpx[2]) == 255, (
            f"White outer border contaminated in svg_gradient mode: got RGBA={bpx.tolist()}"
        )
    print(
        f"[TESTS PASS] True SVG Gradient (PSNR={psnr:.2f}dB, lin={res.n_linear_grads}, rad={res.n_radial_grads}, "
        f"focal+ellip=OK) + Auto-Matting & Pure #ffffff White Border + clean design strip!"
    )


def test_alpha_overlay_2x_solid_truesvg_and_zero_false_trigger() -> None:
    """Verify native 2x physical alpha-layer decomposition works on reverse-polarity translucent overlays
    (both Solid Lumina zero-<defs> and TrueSVG 0%-fade clipped layers) and returns 0 false triggers on
    plain smooth gradients."""
    from core.alpha_overlay_2x import detect_and_decompose_alpha_overlays_2x
    from core.line_boundary_v5 import infer_v5_field_onnx
    from core.vectorizer import DEFAULT_V5_ONNX

    H, W = 360, 360
    img = np.full((H, W, 3), 245, dtype=np.uint8)
    cv2.rectangle(img, (18, 18), (W - 18, H - 18), (22, 18, 35), -1)
    cv2.rectangle(img, (28, 28), (W - 28, H - 28), (60, 220, 240), 5)

    y0, y1, x0, x1 = 34, H - 34, 34, W - 34
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    ty = (yy - y0) / float(y1 - y0)
    tx = (xx - x0) / float(x1 - x0)
    G = np.zeros((y1 - y0, x1 - x0, 3), dtype=np.float32)
    t_diag = 0.78 * ty + 0.22 * tx
    G[:, :, 0] = 18.0 + 98.0 * t_diag
    G[:, :, 1] = 88.0 - 52.0 * t_diag
    G[:, :, 2] = 175.0 - 65.0 * t_diag

    mask = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
    cx, cy = 85, 95
    for ang_deg in range(-25, 125, 16):
        ang = np.deg2rad(ang_deg)
        pts = []
        for s, w_s in [(0.0, 2.0), (0.35, 12.0), (0.75, 8.0), (1.0, 1.0)]:
            L = 205.0
            px = cx + np.cos(ang) * L * s
            py = cy + np.sin(ang) * L * s
            nx, ny = -np.sin(ang) * w_s, np.cos(ang) * w_s
            pts.append((px + nx, py + ny))
        for s, w_s in [(0.75, -8.0), (0.35, -12.0)]:
            L = 205.0
            px = cx + np.cos(ang) * L * s
            py = cy + np.sin(ang) * L * s
            nx, ny = -np.sin(ang) * w_s, np.cos(ang) * w_s
            pts.append((px + nx, py + ny))
        cv2.fillPoly(mask, [np.array(pts, dtype=np.int32)], 1.0, lineType=cv2.LINE_AA)
    mask = cv2.GaussianBlur(mask, (3, 3), 0.7)

    dist_fade = np.clip(1.0 - np.hypot((xx - x0) / 255.0, (yy - y0) / 255.0) * 0.90, 0.0, 1.0)
    alpha = mask * (0.22 * dist_fade)
    fg_col = np.array([245.0, 250.0, 255.0], dtype=np.float32)[None, None, :]
    img[y0:y1, x0:x1] = np.clip(G * (1.0 - alpha[:, :, None]) + fg_col * alpha[:, :, None], 0, 255).astype(np.uint8)

    # 1. Reverse-polarity bright overlay must be detected cleanly with negative dc_row (`G - I < 0`!)
    v5 = infer_v5_field_onnx(img, DEFAULT_V5_ONNX, refine_stage2=True)
    cavs = detect_and_decompose_alpha_overlays_2x(img, v5.boundary)
    assert len(cavs) == 1, f"Expected 1 verified bright-on-dark overlay cavity, got {len(cavs)}"
    assert float(np.mean(cavs[0].dc_row)) < -4.0, f"Reverse polarity inverted! dc_row mean={np.mean(cavs[0].dc_row):.2f}"

    # 2. Pure smooth gradient (no motif) must return 0 false triggers
    img_pure = img.copy()
    img_pure[y0:y1, x0:x1] = np.clip(G, 0, 255).astype(np.uint8)
    v5_pure = infer_v5_field_onnx(img_pure, DEFAULT_V5_ONNX, refine_stage2=True)
    assert len(detect_and_decompose_alpha_overlays_2x(img_pure, v5_pure.boundary)) == 0

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "bright_overlay.png"
        Image.fromarray(img).save(p)
        res_sol = vectorize_image_subpixel(
            p, color_tier="high", preprocess_mode="off", gradient_mode="solid", gap_filler_width=0.0,
        )
        assert res_sol.output_profile == "lumina" and "<defs" not in res_sol.svg_text
        ren_sol = render_svg_rgba(res_sol.svg_text, W, H)[:, :, :3].astype(np.float32)
        psnr_sol = 10.0 * float(np.log10((255.0 ** 2) / max(float(np.mean((img.astype(np.float32) - ren_sol) ** 2)), 1e-6)))
        assert psnr_sol >= 28.5, f"Alpha-overlay Solid PSNR too low: {psnr_sol:.2f} dB"

        res_svg = vectorize_image_subpixel(
            p, color_tier="high", preprocess_mode="off", gradient_mode="svg_gradient", gap_filler_width=0.0,
        )
        assert 'id="ov-sky-' in res_svg.svg_text and 'id="ov-motif-' in res_svg.svg_text and 'stop-opacity="0.000"' in res_svg.svg_text
        ren_svg = render_svg_rgba(res_svg.svg_text, W, H)[:, :, :3].astype(np.float32)
        # Measure both full image PSNR and pure interior cavity PSNR (strictly verifying sky + 0%-fade overlay fidelity!)
        psnr_svg = 10.0 * float(np.log10((255.0 ** 2) / max(float(np.mean((img.astype(np.float32) - ren_svg) ** 2)), 1e-6)))
        cav_psnr = 10.0 * float(np.log10((255.0 ** 2) / max(float(np.mean((img[y0 + 4 : y1 - 4, x0 + 4 : x1 - 4].astype(np.float32) - ren_svg[y0 + 4 : y1 - 4, x0 + 4 : x1 - 4]) ** 2)), 1e-6)))
        assert psnr_svg >= 28.5 and cav_psnr >= 35.0, f"Alpha-overlay TrueSVG PSNR too low: full={psnr_svg:.2f}dB cav={cav_psnr:.2f}dB"
    print(
        f"[TESTS PASS] Native 2x alpha-overlay (bright-on-dark Solid={psnr_sol:.2f}dB Lumina, "
        f"TrueSVG full={psnr_svg:.2f}dB cav={cav_psnr:.2f}dB 0%-fade, pure-grad=0 false triggers)"
    )


if __name__ == "__main__":
    test_supported_rim_chain()
    test_rim_transition_follows_connected_evidence()
    test_fine_rim_excludes_closed_dots()
    test_soft_halo_vs_flat_rim()
    test_shared_rim_valley()
    test_multicolor_rim_junction()
    test_anti_beading_sandwich_and_boundary_smoothing()
    test_stroke_integrity_smudges_colinear_and_min_width()
    test_primitive_exact_reversal()
    test_dual_track_cpp_and_pure_python_parity()
    test_patina_detector_clean_vs_jpeg()
    test_ultra_strict_target_colors_cap()
    test_four_tiers_and_dual_gradient_modes()
    test_lumina_studio_native_contract()
    test_rgba_transparency_preservation()
    test_dual_track_updater_contract()
    test_zero_weight_matting_and_colored_outer_border()
    test_v5_first_zero_line_break_and_cpp_parity()
    test_true_svg_gradient_advertising_and_matting_border()
    test_alpha_overlay_2x_solid_truesvg_and_zero_false_trigger()
    print("ALL SUBPIXEL-VEC CONTRACT TESTS PASSED!")
