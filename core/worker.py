"""Isolated child-process conversion worker for Lumina-Bezier-Vec Web Studio (`python -B -m core.worker`).

Runs ONNX + OpenCV + shared-boundary planar topology in a dedicated subprocess so the HTTP server
never blocks on the GIL and all GPU/CPU memory is deterministically reclaimed on completion.

Stdout protocol:
    #PROGRESS <0..1> <stage_label>
    #RESULT {json}
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import time

from PIL import Image

from .layered_vec import vectorize_image_layered
from .svg_io import render_svg_rgb, render_svg_rgba


def main() -> None:
    ap = argparse.ArgumentParser(description="Lumina-Bezier-Vec subprocess conversion worker")
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--preview", default=None)
    ap.add_argument("--heatmap", default=None)
    ap.add_argument("--mode", default="layered-color", choices=("layered-color", "flat-cel", "ink-lineart"))
    ap.add_argument("--tol", type=float, default=0.34)
    ap.add_argument("--preprocess", default="auto", choices=("auto", "off", "light", "heavy", "cel_flat"))
    ap.add_argument("--gradients", type=int, default=1)
    ap.add_argument("--islands", type=int, default=1)
    ap.add_argument("--transparent", type=int, default=0)
    ap.add_argument("--force-fallback", type=int, default=0)
    ap.add_argument("--target-colors", type=int, default=128)
    ap.add_argument("--grad-scope", default="large", choices=("medium", "large", "aggressive"))
    ap.add_argument("--grad-max-line", type=int, default=36)
    ap.add_argument("--ink-min", type=float, default=1.4)
    ap.add_argument("--ink-max", type=float, default=3.3)
    ap.add_argument("--osc-span", type=float, default=10.0)
    ap.add_argument("--weights", default=None)
    args = ap.parse_args()

    def prog(frac: float, label: str) -> None:
        print(f"#PROGRESS {max(0.0, min(1.0, float(frac))):.4f} {label}", flush=True)

    t0 = time.perf_counter()
    ink_only = args.mode == "ink-lineart"
    enable_gradients = bool(args.gradients) and (args.mode == "layered-color")
    enable_islands = bool(args.islands) and (not ink_only)
    include_bg = (not bool(args.transparent)) and (not ink_only)
    force_fb = bool(args.force_fallback)
    ink_min = max(0.4, min(6.0, float(args.ink_min)))
    ink_max = max(ink_min, min(10.0, float(args.ink_max)))
    osc_span = max(0.0, min(30.0, float(args.osc_span)))

    res = vectorize_image_layered(
        Path(args.image),
        weights_path=Path(args.weights) if args.weights else None,
        bezier_tol=float(args.tol),
        enable_gradients=enable_gradients,
        enable_islands=enable_islands,
        include_background=include_bg,
        ink_only=ink_only,
        preprocess=str(args.preprocess),
        heatmap_out=Path(args.heatmap) if args.heatmap else None,
        progress_cb=prog,
        force_21ch_fallback=force_fb,
        target_colors=max(48, min(256, int(args.target_colors))),
        grad_envelope_scope=str(args.grad_scope),
        grad_max_line_len=max(0, int(args.grad_max_line)),
        ink_width_range=(ink_min, ink_max),
        osc_span_px=osc_span,
    )

    out_svg = Path(args.out)
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    out_svg.write_text(res.svg_text, encoding="utf-8")

    png_ok = False
    if args.preview:
        try:
            prev_p = Path(args.preview)
            prev_p.parent.mkdir(parents=True, exist_ok=True)
            scale = min(1.0, 1800.0 / max(res.width, res.height, 1))
            pw = max(1, int(round(res.width * scale)))
            ph = max(1, int(round(res.height * scale)))
            if include_bg:
                rgb_prev = render_svg_rgb(res.svg_text, width=pw, height=ph, backdrop_rgb=(255, 255, 255))
                Image.fromarray(rgb_prev, mode="RGB").save(prev_p, "PNG")
            else:
                rgba = render_svg_rgba(res.svg_text, width=pw, height=ph)
                Image.fromarray(rgba, mode="RGBA").save(prev_p, "PNG")
            png_ok = prev_p.is_file()
        except Exception:
            png_ok = False

    # Count Arc `A`, Cubic `C`, Quad `Q` and Line `L` commands + extract dominant color palette sorted by area
    a_cnt = 0
    q_cnt = 0
    c_cnt = 0
    l_cnt = 0
    area_by_hex: Counter[str] = Counter()
    for sh in res.shapes:
        area_by_hex[sh.fill_hex.lower()] += max(1.0, float(sh.area_px))
        for bp in [sh.outer_path, *sh.hole_paths]:
            for seg in bp.segments:
                if seg.kind == "A":
                    a_cnt += 1
                elif seg.kind == "Q":
                    q_cnt += 1
                elif seg.kind == "C":
                    c_cnt += 1
                elif seg.kind == "L":
                    l_cnt += 1
    if include_bg and res.background_hex:
        area_by_hex.setdefault(res.background_hex.lower(), 0.5)

    palette = [hx for hx, _ in area_by_hex.most_common(20)]
    all_hexes = set(m.lower() for m in re.findall(r'fill="(#[0-9a-fA-F]{6})"', res.svg_text))
    elapsed = round(time.perf_counter() - t0, 2)

    prog(1.0, "转换完成")
    payload = {
        "width": res.width,
        "height": res.height,
        "paths": int(res.metrics["total_paths"]),
        "ink_paths": int(res.ink_shape_count),
        "color_paths": int(res.color_shape_count),
        "arc_a": a_cnt,
        "quad_q": q_cnt,
        "cubic_c": c_cnt,
        "line_l": l_cnt,
        "colors": len(all_hexes),
        "palette": palette,
        "background_hex": res.background_hex,
        "ink_anchor_hex": res.ink_anchor_hex,
        "grad_bands": int(res.metrics.get("grad_disjoint_bands", 0)),
        "islands": int(res.metrics.get("color_islands_carved", 0)),
        "preprocess_mode": str(res.metrics.get("preprocess_mode", args.preprocess)),
        "preprocess_used": str(res.metrics.get("preprocess_used", "off")),
        "patina_score": float(res.metrics.get("patina_score", 0.0)),
        "head_ink_valid": bool(res.metrics.get("head_ink_valid", True)),
        "fallback_reason": str(res.metrics.get("fallback_reason", "ok")),
        "vector_snapped_chains": int(res.metrics.get("vector_snapped_chains", 0)),
        "zero_overlap": True,
        "bytes": out_svg.stat().st_size,
        "seconds": elapsed,
        "mode": args.mode,
        "params": {
            "tol": round(float(args.tol), 2),
            "preprocess": str(args.preprocess),
            "gradients": enable_gradients,
            "islands": enable_islands,
            "transparent": not include_bg,
            "force_fallback": force_fb,
            "target_colors": max(48, min(256, int(args.target_colors))),
            "grad_scope": str(args.grad_scope),
            "grad_max_line": max(0, int(args.grad_max_line)),
            "ink_min": round(ink_min, 2),
            "ink_max": round(ink_max, 2),
            "osc_span": round(osc_span, 2),
        },
        "png": png_ok,
        "heatmap": bool(args.heatmap and Path(args.heatmap).is_file()),
    }
    print("#RESULT " + json.dumps(payload, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
