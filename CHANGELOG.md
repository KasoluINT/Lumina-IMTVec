# Changelog

## [3.3.1] - 2026-12-19 — Pure Flat-Color Tightening, True SVG Gradient Rewrite, 2× Alpha-Overlay Separation & Dual-Mode WebUI Polish
- **Pure Flat-Color Tightening & Soft-Contour Straight-Line Refinement (`core/inverse_color.py`, `core/deblur_quant.py`, `core/planar_graph.py`, `core/primitive_fit.py`, `core/subpixel_accel_cpp.cpp`, `core/_subpixel_accel_cpp.dll`)**:
  - Tightens flat-color quantization and disables inverse-PSF overshoot on soft skin/blush regions via `calibrate_soft_gradient_domes_2x`, eliminating abrupt dark blush patches while shrinking unique color counts across all 15 benchmark artworks (e.g. `STAR 185→145c`, `A6 283→218c`, `A4 112→63c`, `Raiden 180→156c`, `Reg1 92→85c`).
  - Adds low-contrast boundary blister cleanup (`auto_blister_max_2x=80, dE≤6.5`) in `absorb_small_regions_2x` and shared C++17 / pure-Python long soft-chain fairing (`_fair_long_soft_chains_1x`).
  - Refines straight-line segment fitting in both pure Python and the rebuilt portable baseline x86-64 C++17 accelerator (`L` primitive count `+31.8% ~ +50.9%`, 15/15 benchmark SVGs smaller than `v3.3.0` with zero line breaks or red-line bleed).
- **Rewritten Commercial True SVG Gradient Engine (`core/svg_gradient.py`, `core/vectorizer.py`, `cli.py`, `webui.py`)**:
  - Rebuilds `core/svg_gradient.py` to support native `<linearGradient>` and circular / focal / elliptical `<radialGradient>` fills with seamless `<rect class="grad-overlay">` smooth-domain overlays while preserving sharp V5 line skeletons.
  - Full compatibility with RGBA transparency, 0-MB `auto_matting`, and custom constant-distance colored outer borders (`outer_border_width` / `outer_border_color`, strictly pure solid color with zero gradient contamination).
  - Eliminates jagged inner-seam/silhouette rough edges ("毛边") in 0-MB auto-matting and die-cut outer borders (`core/auto_matting.py`, `core/vectorizer.py`): stops 1x nearest-neighbor pre-despill and binary boundary stair-stepping on solid/gradient backgrounds, tightens outer AA absorption (`v5_bnd < 0.35`), and preserves original AA transitions along border inner seams with unified local `±2 subpx` subpixel iso-contour alignment.
  - Supports `?pure_fill=1` (strips preview `qq3d-gap-filler` while keeping all `<defs>` gradients intact for Illustrator / CorelDRAW / Figma) and strips `<rect class="grad-overlay">`, duplicate `ov-glow` paths, and dangling `clip-path="url(#...)"` attributes cleanly in wireframe mode (`?mode=wireframe`).
- **0-MB Native 2× Alpha-Overlay Super-Gradient Separation, Parallel Outer-Stroke Completion & CAD Contour Regularization (`core/alpha_overlay_2x.py`, `core/deblur_quant.py`, `core/vectorizer.py`)**:
  - Automatically detects and physically separates smooth multi-color gradient backdrops overlaid with semi-transparent foliage/graphic motifs before Stage 3 (`detect_and_decompose_alpha_overlays_2x`, zero weights, hue-rotation invariant `+0°/+120°/+240° = 3/3/3`, `0/14` false triggers on regular artworks).
  - Decouples World-1 sharp foreground outlines/text (`exclude_mask_2x` hard isolation) from World-2 unobstructed gradient + 2× alpha fields, outputting clean flat layers (`apply_alpha_overlays_solid_2x`) or native feathered `<linearGradient>` + `<clipPath>` TrueSVG overlays (`build_alpha_overlay_truesvg_defs_and_els`) while staying 100% compatible with RGBA transparency, 0-MB auto-matting, colored outer borders, and `?pure_fill=1`.
  - Adds Route-3 0-MB Euclidean parallel-offset outer-stroke completion (`_complete_parallel_outer_strokes_2x`) to analytically bridge same-hue outer strokes merging into matching gradient skies, plus CAD-grade cavity contour regularization (`_regularize_cavity_contour_2x`: embedded straight-run extraction, `≤1.2°` axis snapping, subpixel `v5_2x` peak ridge locking, and acute-tip intersection recovery).
  - Adds universal one-sided gradient edge-blister cleanup (`absorb_gradient_edge_blisters_2x` in `core/deblur_quant.py`), removing single-wall AA/secondary-color blisters along stepped gradient walls while strictly preserving full cross-band steps, V5 thin lines, pupils, and highlights.
  - Restores `v3.3.0` Stage 2a preprocessing in `core/preprocess.py` (15-artwork flat regression average `+0.02 dB` with `15/15` smaller SVGs than `v3.3.0`).
- **Dual-Mode Apple HIG WebUI Polish (`index.html`, `webui.py`, `core/updater.py`)**:
  - Exposes dual output modes (**「纯平涂分层」** vs **「真 SVG 渐变」**) with synchronized tier precision labels (`≤3/5/8/14 阶` vs `≤5/7/9/13 停点`), `基础色块上限 (8–256)` + `渐变合并 RMSE 阈值` clarity, unified empty-state & split-badge copy, and dual-mode `?pure_fill=1` download labels (`Lumina 零描边` vs `无描边 设计稿`).
  - Preserves both mode tag and minimum-region threshold side-by-side in history cards (`高 · SVG渐变 · ≥4px² · 28.34dB`), and adds a 1-click **「一键开启」** inline callout inside Outer Border settings whenever Auto-Matting is disabled.
- **Regression Suite (`tests/test_subpixel_v3.py`)**:
  - Expands to **20/20** contract tests (adding `test_alpha_overlay_2x_dual_mode` covering dark-on-light, light-on-dark, pure-gradient zero false triggers, and dual-track parity) passing across both portable C++17 and pure-Python (`LUMINA_DISABLE_CPP=1` / `LIMTVEC_DISABLE_CPP=1`) tracks.

---

## [3.3.0] - 2026-12-14 — Windows & macOS Zero-Env Portable Editions + Cross-Platform Shared Incremental Auto-Updates
- **Windows Zero-Setup Portable Edition (`Lumina-IMTVec-v3.3.0-windows-portable.zip`)**:
  - Bundles official relocatable **Windows Embeddable Python 3.12 (`runtime/`)** with all production dependencies preinstalled offline (`numpy`, `pillow`, `opencv-python-headless`, `scipy`, `scikit-image`, `onnxruntime-directml`, `resvg-py`, plus `vcruntime140.dll`), requiring **zero Python installation, zero pip/uv downloads, and zero proxy/accelerator**.
  - Verified inside an isolated Chinese-character directory with system `PATH` stripped (zero system Python), passing `webui.py --check-only` and all 18/18 contract tests out of the box.
- **Full macOS Support (`arm64` Apple Silicon & `x86_64` Intel Zero-Env Portable Editions)**:
  - Adds double-click macOS launchers (`start_webui.command` & `start_webui.sh`, strict Unix LF) with `runtime/bin/python3` priority, missing-weights guardrails, Tsinghua PyPI mirror fallback, and automatic browser launch.
  - Updates `core/subpixel_accel_cpp.py` to natively load `_subpixel_accel_cpp.dylib` on macOS and compile via Apple `clang++` (`-dynamiclib -O3 -std=c++17`) when building locally.
  - Adds GitHub Actions real-Mac CI workflow (`.github/workflows/build-macos-release.yml` on `macos-15` Apple Silicon & `macos-15-intel`) compiling native `.dylib`, bundling relocatable Python 3.12 `runtime/`, running all 18/18 dual-track tests live on macOS, and uploading both portable archives to Releases.
- **100% Shared Incremental Updates Across Portable, Lite, Windows & macOS (`core/updater.py`, `start_webui.bat`)**:
  - Adds `"runtime"` to `_PROTECTED_TOP` so in-WebUI 1-click incremental updates (`~585 KB` `update-patch-v3.3.x-no-weights.zip`) never touch bundled Python runtimes, `weights/`, or `data/`, while preserving POSIX executable bits (`chmod +x`) on updated `.sh`/`.command` scripts.
  - `start_webui.bat` prioritizes `runtime\python.exe` (`PYTHONNOUSERSITE=1`) and switches Lite-edition dependency installation to try Tsinghua PyPI mirror first.
  - Existing `v3.2.0 / v3.2.1 / v3.2.2` users continue receiving seamless 1-click WebUI incremental updates to `v3.3.0`.

---

## [3.2.2] - 2026-12-14 — 0-MB V5-First Zero-Line-Break Restoration, Core/Spine Color Reconstruction & Retained JND
- **Retire Aggressive Real-CUGAN SR-Denoising -> 0-MB V5-First Structure-Guided Restoration (`core/preprocess.py`, `core/vectorizer.py`)**:
  - Reverses the front-end pipeline order so V5 two-stage line-boundary CNN runs **first** on the untouched original `1×` image, locking 100% of thin/faint hairlines (`skel_2x`) before any smoothing or restoration runs.
  - Replaces black-box Real-CUGAN `denoise1x / denoise3x` (which erased thin strokes, created hair comb artifacts, and added 15.5 MB of ONNX weights) with a 4-stage 0-MB physics-grounded restoration:
    1. **Anti-Ringing `2×` Upsampling (`upsample_2x_antiringing`)**: clamps bicubic `2×` inside the local `1×` `3×3` min/max + bilinear envelope to eliminate Gibbs overshoot halos (improving lossless art too).
    2. **Luma + V5-Barrier OKLab `4:2:0` Chroma Re-Alignment**: aligns blurry `2×2` JPEG chroma cleanly to sharp `2×` luminance & V5 boundary walls via O(N) Geodesic Domain Transform while strictly locking `1-subpx` `skel_2x` spines.
    3. **V5-Barrier Geodesic Domain Transform Interior Purification (`dt_filter_guided`)**: removes `8×8` DCT mottling and flank mosquito ringing all the way up to `1 px` from V5 walls without crossing edges or flattening gradients.
    4. **V5-Gated 2D Nearest-Clean-Side Shock (`v5_2d_clean_shock`) + Neutral Dark-Ink Optical Recovery**: sharpens blurry 2D corners, acute tips, T-junctions, and compressed stroke flanks strictly on confirmed V5 walls with colinearity 3rd-color-rim protection and 100% spine locking.
- **Core-Eroded & Spine-Weighted Color Reconstruction + Retained JND (`core/inverse_color.py`, `core/deblur_quant.py`)**:
  - Removes 467 lines of legacy heuristic `4:2:0` compression crosstalk de-mixing in `solve_inverse_psf_colors_2x`, replacing them with clean interior-core (`2.5×–4.0×` away from region seams) + V5 spine (`4.0×` on `skel_2x`) weighted anchoring followed by matrix-free Landweber inverse-PSF deconvolution.
  - Preserves S-CIELAB spatial-CSF (`mumford_shah_scielab_merge_2x`) and Mesopic CIEDE2000 (`consolidate_palette_jnd`) JND perceptual color merging intact.
- **Portable x86-64 C++17 Acceleration (`core/subpixel_accel_cpp.cpp`, `core/subpixel_accel_cpp.py`, `core/_subpixel_accel_cpp.dll`)**:
  - Ports `dt_filter_guided_c` (`max_abs_err <= 2.38e-7`) and `v5_2d_clean_shock_c` (`max_abs_err = 0.0`, `11.5×` speedup) to the portable baseline x86-64 C++17 DLL while keeping 100% readable pure-Python fallback (`LUMINA_DISABLE_CPP=1`).
- **WebUI, CLI & Leaner Full Package (`index.html`, `webui.py`, `cli.py`, `start_webui.bat`, `tests/test_subpixel_v3.py`)**:
  - Updates WebUI preprocess controls to **「原图结构修复（零断线）」** (`自动 / 轻度 / 标准 / 关闭`) and drops the retired 15.5 MB Real-CUGAN ONNX files from `Lumina-IMTVec-v3.2.2-windows.zip`, cutting full package size nearly in half.
  - Adds Contract Test #18 (`test_v5_first_zero_line_break_and_cpp_parity`, `Q45` sub-1px hairline recall `100.0%` + C++/Python kernel parity); all **18/18** tests pass on both C++17 and pure-Python tracks (`solid` PSNR `29.82 / 33.09 / 34.66 / 35.69 dB`, `svg_grad` `35.58 dB`).

---

## [3.2.1] - 2026-12-14 — 0-MB Auto-Matting, Custom Colored Die-Cut Outer Border & Standalone Post-Exit Updater
- **0-MB Zero-Weight Automatic Background Matting (`core/auto_matting.py`, `core/vectorizer.py`, `webui.py`, `cli.py`, `index.html`)**:
  - Adds built-in 0-MB automatic background removal reusing our existing V5 line-boundary field as an anti-leak wall (protecting same-color garments such as white dresses on white backgrounds), automatically detecting and stripping solid/near-solid/JPEG-restored backdrops, smooth studio gradients, and baked-in 2-tone fake-transparency checkerboard screenshots.
  - Includes optional enclosed interior hole removal (gaps between arms, ribbons, hair loops, letters), Euclidean nearest-core foreground edge despill (`despill_foreground_2x`, eliminating white/gray/checkerboard AA fringes), and 2× planar-region silhouette snapping (`snap_bg_mask_to_planar_regions_2x`) with cross-boundary large-region protection.
- **Custom Constant-Distance Colored Die-Cut Outer Border (`add_colored_outer_border_2x`, `index.html`, `cli.py`)**:
  - Adds a WebUI toggle **「外轮廓有色厚边」** (`1–60 px` with `6/10/16/24 px` presets + native color picker, `#rrggbb` input, and 5 quick color dots) and CLI `--border-width` / `--border-color` options.
  - Generates an exact Euclidean constant-distance outer border directly as a zero-overlap planar region in `reg_2x` (100% Lumina Layer Studio native top-level `<path fill="#rrggbb" fill-rule="evenodd" stroke="none"/>`), working on both auto-matted outputs and natively transparent PNGs.
- **Standalone Post-Exit Updater Process (`core/updater.py`)**:
  - Upgrades in-WebUI incremental auto-installation so `webui.py` downloads, SHA-256 verifies, and stages `patch.zip` inside `data/.update_stage/` without touching any live app file, then hands off to a completely independent detached `run_updater.py` process that waits for `webui.py` to fully exit (releasing all sockets & DLLs) before atomically replacing changed files and relaunching `webui.py`.
- **Regression Tests (`tests/test_subpixel_v3.py`)**:
  - 17/17 contract tests (adding 0-MB solid/white-on-white/fake-checkerboard matting + Lumina-native colored outer border verification) passing in both C++17 and pure-Python modes.

---

## [3.2.0] - 2026-12-14 — Dual-Track Incremental/Full Auto-Updater, Universal Transparency Detection & WebUI Polish
- **Dual-Track Update System: In-WebUI One-Click Incremental Auto-Update vs Manual Full Major Upgrade (`core/updater.py`, `webui.py`, `index.html`)**:
  - Splits releases cleanly into **Incremental Updates (`update_type: "incremental"`)** and **Full Major Releases (`update_type: "full"`)** driven by a lightweight static `patch_manifest.json` (~450 B, zero GitHub API rate limit) attached to GitHub Releases.
  - **One-Click WebUI Incremental Auto-Update**: For compatible code/UI/DLL incremental updates (without re-downloading the ~28.8 MB ONNX weights), WebUI displays a green banner with an **「一键下载并安装」** button (`POST /api/apply_incremental_update` + live `GET /api/update_status` progress). Downloads from GitHub Release CDN, enforces strict SHA-256 verification and Zip-Slip / protected-directory guards (never touches `.venv/`, `weights/`, `data/`, `.git/`), skips identical files, stages Windows-locked DLLs as `*.pending`, and spawns a detached helper to finalize swaps and seamlessly restart `webui.py` + auto-reload the page.
  - **Full Major Releases**: Major version bumps or updates requiring new ONNX models / Python dependencies automatically classify as `full` (`can_auto_install=False`) and prompt the user to manually download the full package.
  - Supports both semver incremental bumps (`3.2.0 -> 3.2.1`) and same-version hotfix builds (`RELEASE_BUILD`), plus a standalone `Lumina-IMTVec-v3.2.0-update-patch.zip` (~565 KB with `apply_patch.bat`) so existing `v3.1.x` users can jump to `v3.2.0` without re-downloading models.
- **Universal Transparency Format Detection & WebUI Checkerboard Polish (`core/vectorizer.py`, `webui.py`, `index.html`)**:
  - Broadens alpha/transparency detection from `RGBA/LA/P+tRNS` to `"A" in bands or "a" in bands or transparency is not None`, preserving true transparent backgrounds on `RGB+tRNS` (single-color key), `L+tRNS` (grayscale key), `PA`, `RGBa`, and `GIF` uploads.
  - Raises Light & Dark mode checkerboard contrast (`#d2d2d9/#f7f7fa` and `#2b2b30/#17171a`), replaces the heavy opaque-card outer drop shadow with a crisp `1px` hairline artboard outline on transparent artworks (`.canvas-wrap.is-transparent`), and eliminates the `1280px` topbar overlap between view mode tabs and hardware status pills.
- **Regression Suite (`tests/test_subpixel_v3.py`)**:
  - Adds `test_dual_track_updater_contract()` (covering incremental vs full classification, same-version build hotfixes, SHA-256 mismatch rejection, Zip-Slip & protected-directory guards, and locked-DLL `.pending` staging) and `RGB+tRNS` / `L+tRNS` transparency preservation tests — 16/16 contract tests passing in both C++17 and pure-Python modes.

---

## [3.1.2] - 2026-12-13 — Fix Black/Brown Line Red-Bleed Hijacking, Straight-Line & 90° Corner Fitting, and CUDA/CPU FP32 Parity
- **Fix Black & Dark-Brown Lines Turning Bright Red (`core/perceptual_merge.py`, `core/inverse_color.py`)**:
  - Adds a symmetric T-junction foreign-flank barrier plus unified root-level color/chroma/OKLab-hue guards in `unify_same_stroke_colors_2x`, stopping vivid crimson rims wrapping a foreign shape from swallowing perpendicular structural lines (including transitive Union-Find merges).
  - Protects dark ink and warm-brown strokes inside `_debleed_face_oklab` and `complete_stroke_and_rim_paths_2x` Phase 2 with optical-bleed lightness monotonicity (bleeding from brighter flanking fills can never darken a vivid red rim into a dark line) and T-junction foreign-flank checks, eliminating bright red outlines on dark pearl rims and pillar strokes under both clean and compressed inputs.
  - Restricts `solve_inverse_psf_colors_2x` top-40% core-anchor shifting to outer dark-background rims and guards interior warm-brown/terracotta lines from being over-debleeded into neon crimson.
- **Straight-Line Fitting Priority & 90° Geometric Corner Preservation (`core/planar_graph.py`, `core/primitive_fit.py`, `core/subpixel_accel_cpp.cpp`, `core/_subpixel_accel_cpp.dll`)**:
  - Adds a large-scale geometric corner pre-check (`k1=5 & k2=9`) before soft-gradient smoothing so low-contrast rectangular tiles keep crisp 90° vertices instead of rounding into pillow ovals.
  - Runs hard-chain corner detection on gently pre-smoothed chains before full fairing, pins crisp short-leg `>= 77°` corners, and protects sharp `k1 & k2` corners from `k3=13` S-step erasure.
  - Makes straight-line fitting (`L` / two-leg `L+L` sharp corner split) scale-aware at all recursion depths and raises `_try_fit_arc` minimum sweep angle to `0.18 rad (~10.3°)` with `R <= 800`, doubling crisp `L` segments while eliminating giant near-flat circular arcs and shrinking SVG size by ~11% (with 100% parity in the rebuilt portable baseline x86-64 C++17 DLL).
- **Exact CUDA / DirectML / CPU FP32 Numerical Parity (`core/line_net.py`, `core/preprocess.py`)**:
  - Explicitly disables default 10-bit `TF32` on `CUDAExecutionProvider` (`use_tf32=0`, with graceful fallback on older CUDA EP builds) and keys the V5 ONNX session cache by `LUMINA_FORCE_CPU`, eliminating `267×–325×` TF32 drift on Real-CUGAN and V5 CNN inference (improving compressed-image CUDA-vs-CPU full-render parity from `29.44 dB` to `51.26 dB`, and DirectML-vs-CPU parity to `59.84 dB`).
- **Regression Tests (`tests/test_subpixel_v3.py`)**:
  - Adds unit tests for transitive T-junction crimson-vs-brown protection, Phase-2 dark-ink monotonicity, interior warm-brown inverse-PSF protection, and `L`/`L+L` straight-line fitting — verified across C++17+CUDA, C++17+CPU, and pure-Python+CPU modes.

---

## [3.1.1] - 2026-12-13 — Unified Stroke Integrity, Configurable `min_region_area`, Strict Color Cap & Apple HIG Studio WebUI
- **Unified Stroke Integrity & Four-Tier Line Consistency (`core/stroke_integrity.py`, `core/perceptual_merge.py`, `core/deblur_quant.py`, `core/inverse_color.py`)**:
  - Consolidates all line-protection and de-beading capabilities into one universal pipeline shared identically across all 4 tiers (`低 56c / 中 88c / 高 128c / 极致 224c`); switching tiers now adjusts fill/gradient stratification without weakening thin strokes or hairlines.
  - Adds self-judging linear-RGB bleach-cone smudge cleaning (`clean_stroke_crosstalk_smudges_2x`), co-linear multi-color / beaded / spiral stroke unification (`unify_colinear_stroke_segments_2x`), and guaranteed minimum local stroke-width reinforcement with 0-width bowtie neck stitching (`enforce_min_stroke_width_2x`).
  - Fixes a Phase 2/3A/3B rim-completion edge case (`core/perceptual_merge.py`) where thin black lineart networks could be mistaken for solid dark backgrounds or compact bright highlights/pearls could be transitively hijacked into an adjacent dark rim through a tiny AA bridge sliver (`pearl guard` regression test added).
- **Configurable Small-Region Absorption (`min_region_area`, `core/deblur_quant.py`, `core/vectorizer.py`, `webui.py`, `index.html`)**:
  - Adds optional `min_region_area` (`0–200`, unit `1x px²`) in backend API (`POST /api/vectorize`, `GET /api/status`, `GET /api/jobs`) and WebUI Advanced Overrides.
  - `0` (smart auto default) absorbs `≤ 1 px²` degenerate specks and `≤ 4 px²` multi-neighbor AA fringe caps while preserving isolated high-contrast single-neighbor dots (such as nose beauty marks and eye highlights); `> 0` iteratively merges regions `< min_region_area` into the perceptually closest neighboring large region (`CIEDE2000 - 2.0 × shared_border_ratio`) and prunes orphan palette colors for cleaner Lumina 3D multi-color printing.
- **Strict Color-Cap Enforcement & `O(M²)` Palette Consolidation (`core/deblur_quant.py`, `core/inverse_color.py`, `core/vectorizer.py`)**:
  - Fixes a bug where `ultra` (`极致`) tier PCA gradient subdivision bypassed the user's `target_colors` cap (e.g., requesting `90` colors rebounding to `250`). All 4 tiers now strictly enforce `target_colors`.
  - Accelerates Pass-3 agglomerative palette capping in `consolidate_palette_jnd` from `O(M³)` to incremental heap `O(M²)`.
- **Apple HIG macOS Creative Studio WebUI & Smooth GPU Split Curtain (`index.html`, `webui.py`)**:
  - Redesigned `index.html` into a clean Apple HIG macOS studio interface (WCAG `≥ 4.5:1` verified in Light & Dark modes, automatic OS `prefers-color-scheme`, collapsible sidebar `Ctrl+\` / `⌘\`, `01–03` step inspector, floating Liquid Glass bottom HUD & telemetry popover, keyboard shortcuts `1–4` / `Space` / `0/+/-`).
  - Rebuilt split-curtain comparison with dual-inverse GPU `translate3d` layers + `rAF` coalescing + `draggable="false"` / `dragstart` prevention + `24 px` full-height divider hit strip + native-res `resvg` PNG at `≤ 105%` zoom with flicker-free upgrade to true `/svg` above `105%` and HTTP memory caching (`Cache-Control: private, max-age=3600` on immutable job files).
  - Advanced Overrides display live numeric defaults synced from gradient tiers (`56/88/128/224` colors, `0.36/0.33/0.30/0.24` tol), add `最小区块合并 (px²)` with quick presets (`自动 (0) / 4 / 8 / 20`, preserved across tier switches) and viewport-clamped hover `?` tooltips for both `tol` and `min_region_area`, and annotate active `≥{val}px²` thresholds in telemetry, header subtitle, and recent history cards.
  - Fixes full-viewport empty-bottom-half layout collapse on high-resolution screens and permanently resolves undeletable legacy/corrupted ghost history records (startup self-healing in `_load_jobs()`, legacy ID delete support, `POST /api/delete_job` fallback, thumbnail error placeholders).
- **Regression Suite (`tests/test_subpixel_v3.py`)**:
  - 15 core contract tests (covering stroke integrity, anti-beading, strict `ultra` `target_colors` cap, RGBA transparency, and Lumina native contract) passing in both C++17 and pure-Python (`LUMINA_DISABLE_CPP=1` / `LIMTVEC_DISABLE_CPP=1`) modes.

---

## [3.1.0] - 2026-12-12 — V5 Two-Stage Line Skeleton, Adaptive ONNX Meta-Params, Pure Flat-Color Gradients & Native Lumina Studio Compatibility
- **V5 Two-Stage Line-Boundary CNN (`weights/line_boundary_v5.onnx` + `weights/line_refiner_v5_stage2.onnx`)**:
  - Replaces legacy V4 boundary heuristic with a dedicated 7+2ch line-center / line-body / boundary / tangent CNN trained to filter smooth gradients while rescuing low-contrast thin hairlines and outlines as first-class citizens (`core/line_skeleton.py`, `core/line_boundary_v5.py`).
  - Stage-2 geometric refiner clears low-confidence fog clouds and bridges weak outline gaps without breaking high-confidence ink strokes.
- **Scale- & Quality-Adaptive Parameters + Lightweight ONNX Predictor (`core/adaptive_params.py`, `weights/meta_param_predictor.onnx`)**:
  - Consolidates empirical thresholds into 16 physical image statistics + 10 bounded continuous meta-parameters (`auto_params="model" | "heuristic" | "off"`).
  - Ships a CV-verified `1.37 KB` Ridge residual ONNX predictor (`< 0.001 ms/image` CPU) that reduces unseen held-out loss and region fragmentation (`-5.9%` fewer regions) across clean PNGs and compressed JPEGs.
- **Continuous Rim & Outline Purification (`core/perceptual_merge.py`, `core/inverse_color.py`, `core/planar_graph.py`)**:
  - Eliminates broken neon/colored letter rims, dark-glow outer halos & newly exposed outer-rim halo burrs (two-pass halo cleanup), sandwiched transition smudges, black iris bleeds, and jagged open rim seams while keeping closed micro-loops crisp.
  - Replaced full-grid per-region scans in rim regularization & path completion with O(N) `ndi.find_objects` bounding-box indexing (100% bit-exact, saving ~25s on full-res posters even in pure Python).
- **Dual-Track Portable C++17 Native Accelerator + 100% Preserved Python Reference (`core/subpixel_accel_cpp.cpp`, `core/subpixel_accel_cpp.py`, `core/_subpixel_accel_cpp.dll`)**:
  - Accelerates 7 stable low-level math/graph/geometry kernels in portable baseline x86-64 C++17 (`-target x86_64-windows-gnu -mcpu=x86_64 -O3 -std=c++17`, zero AVX/SIGILL, zero external runtime DLLs): boundary-blocked diffusion, bilinear AA unmixing, Phase-F1 atomic face growing (`11×`), 4-connected RAG extraction, First-Class-Line S-CIELAB Mumford-Shah merge (`4.3×`), planar half-edge graph + fine-rim fairing + T-junction relaxation (`~15×`), and batch `L/A/Q/C` multi-primitive fitting with exact shoelace loop area (`~22×`).
  - Full `896×1344` poster conversion drops from `~75s` -> `46.7s` (pure Python bbox-optimized) -> **`25.7s`** (C++17 default, `46.25 dB` visual parity vs pure Python).
  - Every pure-Python reference implementation remains 100% intact for future algorithm iteration — set `LUMINA_DISABLE_CPP=1` or `LIMTVEC_DISABLE_CPP=1` to switch back to pure Python at any time.
- **Pure Flat-Color Stepped Gradients & Native Lumina Layer Studio Conversion (`core/vectorizer.py`, `core/deblur_quant.py`, `cli.py`)**:
  - Defaults to pure flat-color stepped gradients (`solid`, `低 ≤3 / 中 ≤5 / 高 ≤8 / 极致 ≤14` 阶) with in-domain smoothed PCA banding for `ultra` (`-59%` region bloat on smooth skin/hair shading).
  - Adds `output_profile="lumina"`: strictly top-level `<path>` elements (zero `<g>`, zero `<defs>`, zero gradient tags), byte-exact Lumina fast-strip `qq3d-gap-filler` (`stroke-width="2"`, `100%` hit rate) or zero-stroke pure 3D SVG (`gap_filler_width=0.0`, ~`1.2 MB` on `STAR`), 4-connected micro-speck absorption & curved-arc area validation (`0` zero-area `area_collapse` loops), and reversed underlay draw order (`+2.2 dB` synthetic PSNR).
- **WebUI Studio Fixes (`index.html`, `webui.py`)**:
  - Hides the experimental true SVG gradient card in the frontend (locked cleanly to pure flat-color stepped gradients with Lumina native adaptation).
  - Fixes intermittent history record deletion failure: moves `.hist-del` cleanly inside the card (eliminating overflow clipping & hover flicker), prevents out-of-order polling races, handles Windows file-lock `PermissionError` gracefully on `DELETE /api/job`, resets stage/download state & stops polling on active-job deletion, and fixes UTF-8 Chinese filename mojibake in multipart uploads.

---

## [3.0.2] - 2026-12-09 — Fix Real-CUGAN DirectML Tile Corruption & Full RGBA Transparency Preservation
- **Fix Blue/Purple Tiled Corruption on Windows DirectML (`core/preprocess.py`, `core/line_net.py`)**:
  - `DmlExecutionProvider` miscompiled Real-CUGAN opset-17 preprocessing models (`realcugan_*.onnx`) into blue/purple corrupted tiles on images that triggered auto de-patina restoration (`patina_score >= 0.24`), whereas `boundary_contour_v4.onnx` stays bit-accurate (`max_abs_diff = 1.4e-5`) on DirectML.
  - Real-CUGAN preprocessing now excludes `DmlExecutionProvider` (uses `CUDAExecutionProvider` / `CPUExecutionProvider`), enables `ORT_SEQUENTIAL` + `enable_mem_pattern = False`, and includes a runtime MAE sanity guard (`> 28 / 255`) with automatic CPU / bicubic fallback.
- **Full RGBA Transparent Background Preservation (`core/vectorizer.py`, `webui.py`, `index.html`)**:
  - Transparent PNG/WebP inputs (`alpha < 128`) are isolated into a non-emitted sentinel region with a crisp silhouette boundary before gradient merging and planar graph extraction — converted SVGs and PNG previews preserve exact transparent backgrounds and interior holes instead of turning into solid white backgrounds.
  - Fixed WebUI split-curtain clipping (`#imgBase` `clipPath`) and PSNR computation for transparent SVGs so checkerboard/dark backdrops render cleanly with zero bleed-through.

---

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
