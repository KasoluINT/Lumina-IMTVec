# Changelog

## [2.0.0] - 2026-12-06 — Next-Gen 25-ch Neural Field & Zero-Overlap Planar Half-Edge Engine

### Major Architecture Upgrade (Full Replacement of v1.1.x)
- **25-Channel Structured Neural Field (`BoundaryContourNetV4`)**: Replaces 8 separate legacy segmentation/line models with a unified 25-channel ONNX neural field predicting boundary probability, 8-bin orientation ridges, sub-pixel normal offsets `(dx, dy)`, curvature vector `(kx, ky)`, `C0`/`G1`/`Junction` typed nodes, and dedicated 4-channel `head_ink` (`ink_cov`, `ink_edge`, `ink_center`, `ink_half_w`), paired with a lightweight Stage-2 thin-line center refiner (`heatmap_refiner_stage2.onnx`).
- **Zero-Overlap Shared Half-Edge Planar Topology**: Layer-1 color compartments share exact half-edge Cubic Bézier boundaries (`color_overlap_area_px2 == 0.0`), guaranteeing print-ready gapless vector geometry for `Lumina-Layers` / `lumina_svg_core`.
- **Optional C++ Accelerator + 100% Pure-Python Fallback**: Native `fast_ops_cpp` for high-speed desktop execution with full parity pure-Python fallback (`LBVEC_USE_CPP=0`, zero PyTorch dependency).

### Core Quality & Geometry Fixes
- **Continuous Thin Anti-Aliased Hairlines**: Stage-1/Stage-2 centerline fusion, two-sided dark-valley support, and colinear endpoint gap healing eliminate periodic AA breaks on sub-pixel diagonal strokes.
- **Anti-Chroma-Bleed Ink Color Recovery**: Orthogonal-projection color-valley detector (`d_seg`) suppresses false colored-edge ink slivers on anti-aliased step edges, strips pastel background bleed from neutral hairlines, and isolates low-chroma ink clustering from vivid colored strokes.
- **50% sRGB AA Rim Calibration**: Relaxes confirmed-ink 1-px AA rim luminance gating (`L <= 0.66 & trough_med >= 0.08`) to eliminate ~0.5 px stroke shrinkage (`B_t4_color_bg`: PSNR `+2.88 dB`, median path error `0.43 -> 0.27 px`).
- **Zero Cross-Boundary Triangular Spills**: Guarded bevel-tip seam extension (`raw_ink` barrier + whole-cone color-error veto) completely eliminates straight-edged triangular color spills across curved rainbow stripes.
- **Dark-Background Bright-Ridge & Canvas Lock**: Cleanly extracts white/bright thin lines on dark backgrounds while locking empty dark canvas regions out of `layer="ink"`.
- **Security & Compliance**: Explicitly calls `onnxruntime.disable_telemetry_events()`, removes `nvidia-smi` & external debug write hooks, upgrades `Pillow >= 13.0.0` (`GHSA-wqgw-9xfh-qf2g`), and ships 5 self-contained ONNX models (`~14.8 MB` total, down from `37.7 MB`).

## [1.1.1] - 2026-11-28
- 3-pass head-ROI semantic zoom, color-guided boundary closure, and compact hair guard.
