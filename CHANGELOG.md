# Changelog

## [3.0.1] - 2026-12-08 — Stage-1 V4 Low-Contrast Hairline & Colored Lineart Protection
- **Stage-1 V4 Thin Colored Lineart Protection (`core/deblur_quant.py`)**:
  - Restores strictly darker `1.0–1.5 px` pastel hair-strand and colored lineart ridges (`v4.ink_center >= 0.38`) that AA unmixing previously brightened/fragmented, while leaving monotonic wide Gaussian blur ramps untouched.
  - Protects continuous V4 thin line spines (`mean_ic >= 0.36`, `area >= 10 @ 2x`, darker than adjacent fill) from colinear sliver splitting and rate-distortion merging, eliminating broken pale-gray/brown hair outlines on white-haired anime illustrations (`+0.79~0.85 dB` on Issue #2, `+0.27 dB` on `回归1.jpg`, zero regression on Calibration Probe & `12.jpg`).
- **Windows Launcher Fix**: Strict CRLF line endings and `if not errorlevel 1` guards in `start_webui.bat`.

---

## [3.0.0] - 2026-12-08 — Subpixel-Vec Major Architecture Upgrade

### Major Architecture Overhaul (`Lumina-IMTVec · Subpixel-Vec`)
- **Unified Single-Layer Subpixel Shared-Boundary Engine**: Completely replaces v2.x dual-layer ink-extraction/skeletonization with a clean unified planar engine driven **solely by Stage-1 V4 CNN (`boundary_contour_v4.onnx`) + Real-CUGAN preprocessing** (no Stage-2 refiner, no ink width clamping).
- **4 Per-Region Gradient Stratification Tiers (`低 / 中 / 高 / 极致`)**: Directly caps or sub-stratifies each V4-interior smooth gradient domain to `≤3` (`low`), `≤5` (`medium`), `≤8` (`high`), or `≤14` (`ultra`, 1D color-PCA micro-banding) steps, and controls SVG gradient stop density (`3 / 5 / 7 / 12` stops).
- **Dual Gradient Output Modes**:
  - `solid`: Pure flat `<path fill="#...">` with two-scale pyramid V4-boundary-blocked anisotropic diffusion and silky soft-contour fairing (100% compatible with 3D multi-color / flat-layer pipelines).
  - `svg_gradient`: Dome-first concentric elliptical `<radialGradient>` + O(1) linear-field RAG merging + standard SVG 1.1 multi-stop `<linearGradient>` and PCA-oriented elliptical `<radialGradient>`.
- **Cross-Browser Seam-Free Rendering (`gap_filler_width=1.0`)**: Underlay anti-aliasing gap-filler layer eliminates hairline cracks in Electron/WebView/Chromium/Safari/resvg without altering line width, paired with instant 1-click pure-fill (`gap_filler_width=0.0`) export.
- **Portable Baseline x86-64 C++17 Accelerator (`_subpixel_accel_cpp.dll`)**: Compiles with `-target x86_64-windows-gnu -mcpu=x86_64 -O3 -std=c++17` (zero AVX/SIGILL crashes), accelerating Potts MRF, anisotropic diffusion, planar graph + subpixel iso-pull + coupled T-junction relaxation (`~15×` faster), and batch `L/A/Q/C` multi-primitive fitting (`~37×` faster), with automatic pure-Python fallback.
- **Redesigned Modern WebUI & CLI (`webui.py`, `index.html`, `cli.py`)**: Refreshed Obsidian-Slate Studio interface with true-vector 400%+ zoom, split-curtain comparison, shared-topology cyan wireframe view, clipboard `Ctrl+V` upload, persistent history, smart zero-redownload `start_webui.bat`, and non-blocking GitHub release notifier.
- **Unified Brand Naming**: Parent brand unified under `Lumina-IMTVec` across both v3.0 `Subpixel-Vec Studio` and legacy v2.1.5 `Bezier-Vec Studio`.

---

## [2.1.5] - 2026-12-07
- Weak-area-weighted uniform palette (pinning Pure Black only) & strict cross-ink Stage 8 seam guard.

## [2.1.4] - 2026-12-06
- Uniform-spectrum palette, per-ribbon ink sampling, and non-blocking GitHub `/api/check_update` notifier.

## [2.1.3] - 2026-12-06
- Portable baseline x86-64 C++ DLL (`-mcpu=x86_64`) & Windows DirectML GPU acceleration (`onnxruntime-directml`).

## [2.1.2] - 2026-12-06
- No-PyTorch `nn.Module` fallback, `resvg-py`, and self-bootstrapping `start_webui.bat`.

## [2.0.0] - 2026-12-06
- 25-ch/26-ch neural field & zero-overlap planar half-edge dual-layer Cubic Bézier engine (preserved on `legacy-v2` branch & tag `v2.1.5`).
