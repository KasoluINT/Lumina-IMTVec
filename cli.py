"""Lumina-IMTVec · Subpixel-Vec v3.3.1 Command-Line Interface."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from core.vectorizer import COLOR_TIERS, vectorize_image_subpixel


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="lumina-subpixel-vec",
        description="Lumina-IMTVec · Subpixel-Vec v3.3.1 — Win/macOS Portable · V5-First Flat-Color & True SVG Gradient Planar Vectorizer",
    )
    ap.add_argument("input", type=Path, help="Input raster image (PNG/JPG/WebP)")
    ap.add_argument("-o", "--output", type=Path, default=None, help="Output SVG path (default: <input>.svg)")
    ap.add_argument("--tier", choices=list(COLOR_TIERS.keys()), default="high", help="Color tier: low/medium/high/ultra")
    ap.add_argument("--colors", type=int, default=None, help="Optional manual palette color cap override (8..256)")
    ap.add_argument(
        "--gradient",
        choices=["solid", "svg_gradient"],
        default="solid",
        help="Gradient mode: solid (纯平涂渐变, Lumina 3D default) | svg_gradient (真 SVG 渐变: 线性/焦点/椭圆径向渐变，适配广告平面设计)",
    )
    ap.add_argument("--max-grad-rmse", type=float, default=None, help="Optional RMSE threshold (2.0..14.0) for svg_gradient merging")
    ap.add_argument(
        "--profile",
        choices=["auto", "lumina", "standard"],
        default="auto",
        help="SVG output profile: auto (solid->lumina) | lumina (force flat solid + top-level paths) | standard",
    )
    ap.add_argument(
        "--auto-params",
        choices=["model", "heuristic", "off"],
        default="model",
        help="Adaptive parameter predictor: model (ONNX) | heuristic | off",
    )
    ap.add_argument(
        "--gap-filler",
        type=float,
        default=1.0,
        help="Underlay anti-seam stroke (>0 emits Lumina fast-strip gap-filler; 0.0 for pure zero-stroke Lumina 3D SVG)",
    )
    ap.add_argument("--preprocess", choices=["auto", "light", "heavy", "standard", "off"], default="auto", help="V5-First zero-line-break restoration mode")
    ap.add_argument("--tol", type=float, default=None, help="Optional curve fitting tolerance override")
    ap.add_argument("--auto-matting", action="store_true", help="Enable 0-MB V5-wall automatic background removal")
    ap.add_argument("--keep-holes", action="store_true", help="Keep enclosed interior background holes during auto-matting")
    ap.add_argument("--matting-tol", type=float, default=24.0, help="Color tolerance (6..64) for zero-weight auto-matting")
    ap.add_argument("--border-width", type=float, default=0.0, help="Uniform colored die-cut outer border width in 1x px (0..60)")
    ap.add_argument("--border-color", type=str, default="#ffffff", help="Custom #rrggbb hex color for outer border")
    args = ap.parse_args(argv)

    inp = args.input.resolve()
    if not inp.is_file():
        print(f"[Error] Input file not found: {inp}", file=sys.stderr)
        return 1
    out = args.output.resolve() if args.output else inp.with_suffix(".svg")
    out.parent.mkdir(parents=True, exist_ok=True)

    res = vectorize_image_subpixel(
        inp,
        color_tier=args.tier,
        target_colors=args.colors,
        tol=args.tol,
        preprocess_mode=args.preprocess,
        gap_filler_width=args.gap_filler,
        gradient_mode=args.gradient,
        output_profile=args.profile,
        max_grad_rmse=args.max_grad_rmse,
        auto_params=args.auto_params,
        auto_matting=bool(args.auto_matting),
        matting_remove_holes=not bool(args.keep_holes),
        matting_tol=float(args.matting_tol),
        outer_border_width=float(args.border_width),
        outer_border_color=str(args.border_color),
    )
    out.write_text(res.svg_text, encoding="utf-8")
    print(
        f"[OK] {out} | {res.width}x{res.height} | tier={res.color_tier} ({res.n_colors} colors) | "
        f"mode={res.gradient_mode} profile={res.output_profile} auto={res.adaptive_source} "
        f"(lin={res.n_linear_grads}, rad={res.n_radial_grads}) | "
        f"regions={res.n_regions}, chains={res.n_chains}, cmds={res.cmd_counts} | "
        f"size={len(res.svg_text)/1024:.1f} KB | cpp={res.cpp_accelerated} | {res.seconds:.2f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
