"""Lumina-IMTVec · Subpixel-Vec v3.1.0 Command-Line Interface."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from core.vectorizer import COLOR_TIERS, vectorize_image_subpixel


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="lumina-subpixel-vec",
        description="Lumina-IMTVec · Subpixel-Vec v3.1.0 — V5 Line-Skeleton & Lumina-Native Subpixel Planar SVG Vectorizer",
    )
    ap.add_argument("input", type=Path, help="Input raster image (PNG/JPG/WebP)")
    ap.add_argument("-o", "--output", type=Path, default=None, help="Output SVG path (default: <input>.svg)")
    ap.add_argument("--tier", choices=list(COLOR_TIERS.keys()), default="high", help="Color tier: low/medium/high/ultra")
    ap.add_argument("--colors", type=int, default=None, help="Optional manual palette color cap override (8..256)")
    ap.add_argument(
        "--gradient",
        choices=["solid", "svg_gradient"],
        default="solid",
        help="Gradient mode: solid (纯平涂渐变, Lumina Studio native default) | svg_gradient (true SVG gradients)",
    )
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
    ap.add_argument("--preprocess", choices=["auto", "light", "heavy", "off"], default="auto", help="Preprocess mode")
    ap.add_argument("--tol", type=float, default=None, help="Optional curve fitting tolerance override")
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
        auto_params=args.auto_params,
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
