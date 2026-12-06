# Third-Party Licenses & Model Attributions (Lumina-IMTVec v2.0.0)

## 1. Self-Trained ONNX Models (5 Self-Contained Models, Zero External Data)

| Model File | Bytes | SHA-256 | License |
| :--- | ---: | :--- | :--- |
| `boundary_contour_v4.onnx` | 3,467,425 | `d599383388f0825ee9ed1894fd4a353edcc6f3cb42df4aadbd0f1d5d4e436efa` | `CC-BY-NC-SA-4.0` (Non-Commercial Reference) |
| `heatmap_refiner_stage2.onnx` | 4,511,323 | `812770db5e8955d9270587ff540789e5d75d9f68a9af95ea30cba84f364fb53e` | `CC-BY-NC-SA-4.0` (Non-Commercial Reference) |
| `feature_part.onnx` | 2,979,926 | `ea76c11e8f806bb94a8f4c63331e211fb804940a74753e7357c0fc1ce94363aa` | `CC-BY-NC-SA-4.0` (Non-Commercial Reference) |
| `surface_style.onnx` | 882,912 | `7ac2ecc2a03391841554a3c27add76d49db4ef8401cd96404135a7e6247031b2` | `CC-BY-NC-SA-4.0` (Non-Commercial Reference) |
| `element_grad.onnx` | 3,325,901 | `9547b978f734afb8116a7230765d877ccc8d28a66a3936a3a0d04cd871737969` | `CC-BY-NC-SA-4.0` (Non-Commercial Reference) |

All 5 models are 100% self-contained single-file ONNX graphs verified by `onnx.checker.check_model` with zero external tensor files and zero PyTorch runtime dependency.

## 2. Upstream Attribution
- **Lumina-Vec** (`Copyright 2026 MESFET5198`, Apache-2.0): Original Web UI / color utility inspiration preserved in `NOTICE` and `LICENSE-APACHE-2.0`.

## 3. Core Python Runtime Dependencies

| Package | Version | License (SPDX) | Purpose |
| :--- | :--- | :--- | :--- |
| `onnxruntime` / `onnxruntime-directml` | `>=1.22.0` | `MIT` | Pure ONNX CPU / DirectML GPU inference (telemetry disabled) |
| `numpy` | `>=2.2.0` | `BSD-3-Clause` | Vectorized array & linear algebra |
| `scipy` | `>=1.15.0` | `BSD-3-Clause` | Distance transforms, KD-trees, graph ops |
| `opencv-python-headless` | `>=4.11.0` | `Apache-2.0` | Connected components, morphology, bilateral filtering |
| `scikit-image` | `>=0.25.0` | `BSD-3-Clause` | Marching squares contours, skeletonization, watershed |
| `Pillow` | `>=13.0.0` | `MIT-CMU` | Safe image decoding (fixes `GHSA-wqgw-9xfh-qf2g`) |
| `shapely` | `>=2.1.0` | `BSD-3-Clause` | Planar polygon & geometry verification |
| `Flask` / `waitress` | `>=3.0.0` | `BSD-3-Clause` / `ZPL-2.1` | Standalone local Web Studio server |
