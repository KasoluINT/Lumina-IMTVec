"""Pure geometric 9-channel LineVectorNet definition and tiled ONNX Runtime inference.

Channels in [0, 1]:
  0: stroke_ridge   - Strictly single-peak centered medial spine probability (1..32 px strokes)
  1: ink_coverage   - Foreground stroke solid coverage mask (0 in background & inter-ring dark valleys)
  2: corner_end     - Free stroke endpoints and C0 sharp geometric corners (triangle/star/zigzag vertices)
  3: junction_prob  - X / T / Y crossing & branch intersection centers
  4: offset_dx      - Sub-pixel X vector to spine: dx = (ch4 - 0.5) * 24.0 px  (+-12 px reach)
  5: offset_dy      - Sub-pixel Y vector to spine: dy = (ch5 - 0.5) * 24.0 px  (+-12 px reach)
  6: dir_cos2t      - Tangent orientation cos(2*theta) = ch6 * 2.0 - 1.0
  7: dir_sin2t      - Tangent orientation sin(2*theta) = ch7 * 2.0 - 1.0
  8: half_width     - Local stroke half-width radius = ch8 * 16.0 px  (up to 32 px full width)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import gc

import os
import numpy as np
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # Pure-ONNX runtime mode (zero PyTorch required)
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

OFFSET_SPAN_PX = 24.0   # ch4/ch5 encode [-12, +12] px via 0.5 + d / 24.0
HALF_WIDTH_MAX_PX = 16.0  # ch8 encodes [0, 16] px half-width (32 px full width)

CHANNEL_NAMES = (
    "stroke_ridge",
    "ink_coverage",
    "corner_end",
    "junction_prob",
    "offset_dx",
    "offset_dy",
    "dir_cos2t",
    "dir_sin2t",
    "half_width",
)


class _SpectralStem(nn.Module if nn is not None else object):
    """Fixed differentiable front-end: RGB (3) + Sobel grad (1) + Laplacian (1) + Chroma (1) = 6 ch."""

    def __init__(self) -> None:
        super().__init__()
        gx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32) / 8.0
        gy = gx.t().contiguous()
        lap = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=torch.float32)
        luma = torch.tensor([0.299, 0.587, 0.114], dtype=torch.float32).view(1, 3, 1, 1)
        self.register_buffer("luma_w", luma)
        self.register_buffer("sobel_x", gx.view(1, 1, 3, 3))
        self.register_buffer("sobel_y", gy.view(1, 1, 3, 3))
        self.register_buffer("lap_k", lap.view(1, 1, 3, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = (x * self.luma_w).sum(dim=1, keepdim=True)
        gx = F.conv2d(g, self.sobel_x, padding=1)
        gy = F.conv2d(g, self.sobel_y, padding=1)
        grad = torch.sqrt(gx * gx + gy * gy + 1e-6)
        hp = torch.abs(F.conv2d(g, self.lap_k, padding=1))
        chroma = torch.amax(x, dim=1, keepdim=True) - torch.amin(x, dim=1, keepdim=True)
        return torch.cat([x, grad, hp, chroma], dim=1)


class _LineRidgeStem(nn.Module if nn is not None else object):
    """12-channel deterministic spectral + oriented ridge + color-vector Sobel/Laplacian stem."""

    def __init__(self) -> None:
        super().__init__()
        self.spec = _SpectralStem()
        k0 = torch.tensor([[-1.0, 2.0, -1.0], [-2.0, 4.0, -2.0], [-1.0, 2.0, -1.0]], dtype=torch.float32) / 8.0
        k90 = k0.t().contiguous()
        k45 = torch.tensor([[-2.0, -1.0, 2.0], [-1.0, 4.0, -1.0], [2.0, -1.0, -2.0]], dtype=torch.float32) / 8.0
        k135 = torch.tensor([[2.0, -1.0, -2.0], [-1.0, 4.0, -1.0], [-2.0, -1.0, 2.0]], dtype=torch.float32) / 8.0
        kernels = torch.stack([k0, k45, k90, k135], dim=0).unsqueeze(1)
        self.register_buffer("ridge_k", kernels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = self.spec(x)
        g = (x * self.spec.luma_w).sum(dim=1, keepdim=True)
        r = torch.abs(F.conv2d(g, self.ridge_k, padding=1))
        gx_c = F.conv2d(x, self.spec.sobel_x.expand(3, 1, 3, 3), padding=1, groups=3)
        gy_c = F.conv2d(x, self.spec.sobel_y.expand(3, 1, 3, 3), padding=1, groups=3)
        c_grad = torch.sqrt((gx_c * gx_c + gy_c * gy_c).sum(dim=1, keepdim=True) + 1e-6)
        c_lap = torch.abs(F.conv2d(x, self.spec.lap_k.expand(3, 1, 3, 3), padding=1, groups=3)).amax(dim=1, keepdim=True)
        return torch.cat([s, r, c_grad, c_lap], dim=1)


class _DSConvBlock(nn.Module if nn is not None else object):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, dilation: int = 1) -> None:
        super().__init__()
        self.dw = nn.Conv2d(
            in_ch, in_ch, 3, stride=stride, padding=dilation, dilation=dilation, groups=in_ch, bias=False
        )
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.pw = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)
        self.skip = (
            nn.Identity()
            if (in_ch == out_ch and stride == 1)
            else nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False), nn.BatchNorm2d(out_ch))
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.bn1(self.dw(x)))
        h = self.bn2(self.pw(h))
        return self.act(h + self.skip(x))


class _SEBlock(nn.Module if nn is not None else object):
    def __init__(self, ch: int, r: int = 4) -> None:
        super().__init__()
        mid = max(8, ch // r)
        self.fc1 = nn.Conv2d(ch, mid, 1)
        self.fc2 = nn.Conv2d(mid, ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = torch.mean(x, dim=(2, 3), keepdim=True)
        w = torch.sigmoid(self.fc2(F.silu(self.fc1(w))))
        return x * w


class LineVectorNet(nn.Module if nn is not None else object):
    """9-channel multi-scale geometric vector-field UNet (base=48, ~96px receptive field)."""

    def __init__(self, base: int = 48, out_ch: int = 9) -> None:
        super().__init__()
        self.stem = _LineRidgeStem()
        self.s1 = nn.Sequential(
            nn.Conv2d(12, base, 3, padding=1, bias=False),
            nn.BatchNorm2d(base),
            nn.SiLU(inplace=True),
            _DSConvBlock(base, base),
            _DSConvBlock(base, base),
        )
        self.s2 = nn.Sequential(_DSConvBlock(base, base * 2, stride=2), _DSConvBlock(base * 2, base * 2), _SEBlock(base * 2))
        self.s3 = nn.Sequential(_DSConvBlock(base * 2, base * 4, stride=2), _DSConvBlock(base * 4, base * 4), _SEBlock(base * 4))
        self.s4 = nn.Sequential(
            _DSConvBlock(base * 4, base * 6, stride=2),
            _DSConvBlock(base * 6, base * 6, dilation=2),
            _DSConvBlock(base * 6, base * 6, dilation=4),
            _DSConvBlock(base * 6, base * 6, dilation=6),
            _SEBlock(base * 6),
        )
        self.d3 = nn.Sequential(_DSConvBlock(base * 6 + base * 4, base * 4), _SEBlock(base * 4))
        self.d2 = nn.Sequential(_DSConvBlock(base * 4 + base * 2, base * 2), _SEBlock(base * 2))
        self.d1 = nn.Sequential(_DSConvBlock(base * 2 + base, base), _DSConvBlock(base, base))
        self.head_cls = nn.Sequential(_DSConvBlock(base, base // 2), nn.Conv2d(base // 2, 4, 1))
        self.head_vec = nn.Sequential(_DSConvBlock(base, base // 2), nn.Conv2d(base // 2, out_ch - 4, 1))

    def forward_logits(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        e1 = self.s1(self.stem(x))
        e2 = self.s2(e1)
        e3 = self.s3(e2)
        e4 = self.s4(e3)
        u3 = self.d3(torch.cat([F.interpolate(e4, size=e3.shape[-2:], mode="bilinear", align_corners=False), e3], dim=1))
        u2 = self.d2(torch.cat([F.interpolate(u3, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2], dim=1))
        u1 = self.d1(torch.cat([F.interpolate(u2, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1], dim=1))
        return self.head_cls(u1), self.head_vec(u1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c_logits, v_logits = self.forward_logits(x)
        return torch.sigmoid(torch.cat([c_logits, v_logits], dim=1))


@dataclass
class DecodedLineField:
    ridge: np.ndarray        # (H, W) float32 in [0, 1]
    ink: np.ndarray          # (H, W) float32 in [0, 1]
    corner_end: np.ndarray   # (H, W) float32 in [0, 1]
    junction: np.ndarray     # (H, W) float32 in [0, 1]
    dx: np.ndarray           # (H, W) float32 in [-12, +12] px
    dy: np.ndarray           # (H, W) float32 in [-12, +12] px
    theta: np.ndarray        # (H, W) float32 tangent angle in [0, pi)
    tx: np.ndarray           # (H, W) float32 unit tangent x = cos(theta)
    ty: np.ndarray           # (H, W) float32 unit tangent y = sin(theta)
    half_width: np.ndarray   # (H, W) float32 local half-width in px

    @classmethod
    def from_raw(cls, raw: np.ndarray, *, legacy: bool = False) -> DecodedLineField:
        offset_span = 6.0 if legacy else OFFSET_SPAN_PX
        hw_max = 3.2 if legacy else HALF_WIDTH_MAX_PX
        cos2t = raw[6] * 2.0 - 1.0
        sin2t = raw[7] * 2.0 - 1.0
        norm2 = np.maximum(np.hypot(cos2t, sin2t), 1e-6)
        cos2t /= norm2
        sin2t /= norm2
        theta = 0.5 * np.mod(np.arctan2(sin2t, cos2t), 2.0 * np.pi)
        return cls(
            ridge=raw[0].astype(np.float32),
            ink=raw[1].astype(np.float32),
            corner_end=raw[2].astype(np.float32),
            junction=raw[3].astype(np.float32),
            dx=((raw[4] - 0.5) * offset_span).astype(np.float32),
            dy=((raw[5] - 0.5) * offset_span).astype(np.float32),
            theta=theta.astype(np.float32),
            tx=np.cos(theta).astype(np.float32),
            ty=np.sin(theta).astype(np.float32),
            half_width=(raw[8] * hw_max).astype(np.float32),
        )


_ORT_CACHE: dict[str, object] = {}


def clear_ort_cache() -> None:
    _ORT_CACHE.clear()
    gc.collect()


def _get_ort_session(onnx_path: Path):
    import onnxruntime as ort

    if hasattr(ort, "disable_telemetry_events"):
        ort.disable_telemetry_events()

    force_cpu = os.environ.get("LUMINA_FORCE_CPU", "").strip() in ("1", "true", "yes")
    resolved = str(onnx_path.resolve())
    key = f"{resolved}|cpu={int(force_cpu)}"
    if key not in _ORT_CACHE:
        so = ort.SessionOptions()
        so.enable_mem_pattern = False
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        avail = ort.get_available_providers()
        providers = []
        if not force_cpu:
            if "CUDAExecutionProvider" in avail:
                providers.append((
                    "CUDAExecutionProvider",
                    {
                        "gpu_mem_limit": str(6144 * 1024 * 1024),
                        "arena_extend_strategy": "kSameAsRequested",
                        "use_tf32": 0,
                    },
                ))
            elif "DmlExecutionProvider" in avail:
                providers.append("DmlExecutionProvider")
        providers.append("CPUExecutionProvider")
        try:
            _ORT_CACHE[key] = ort.InferenceSession(resolved, sess_options=so, providers=providers)
        except Exception:
            # Fallback if an older CUDA EP build does not accept `use_tf32`
            fallback_provs = [
                (p[0], {k: v for k, v in p[1].items() if k != "use_tf32"}) if isinstance(p, tuple) else p
                for p in providers
            ]
            _ORT_CACHE[key] = ort.InferenceSession(resolved, sess_options=so, providers=fallback_provs)
    return _ORT_CACHE[key]


def _blend_window(h: int, w: int, margin: int = 32) -> np.ndarray:
    def _ramp(n: int) -> np.ndarray:
        if n <= 2 * margin:
            return np.ones(n, dtype=np.float32)
        w1 = np.ones(n, dtype=np.float32)
        t = np.linspace(0.0, np.pi / 2.0, margin, dtype=np.float32)
        s = np.sin(t) ** 2
        w1[:margin] = np.maximum(1e-3, s)
        w1[-margin:] = np.maximum(1e-3, s[::-1])
        return w1

    return _ramp(h)[:, None] * _ramp(w)[None, :]


def _infer_single_scale(
    rgb_uint8: np.ndarray,
    sess,
    in_name: str,
    tile_size: int = 512,
    overlap: int = 64,
) -> np.ndarray:
    h, w = rgb_uint8.shape[:2]
    x_full = (rgb_uint8.astype(np.float32) / 255.0).transpose(2, 0, 1)
    pad_h = (8 - h % 8) % 8
    pad_w = (8 - w % 8) % 8
    x_pad = np.pad(x_full, ((0, 0), (0, pad_h), (0, pad_w)), mode="edge") if (pad_h or pad_w) else x_full
    hp, wp = x_pad.shape[1:]

    if hp <= tile_size and wp <= tile_size:
        return sess.run(None, {in_name: x_pad[None]})[0][0, :, :h, :w]

    acc = np.zeros((9, hp, wp), dtype=np.float32)
    w_sum = np.zeros((1, hp, wp), dtype=np.float32)
    stride = tile_size - overlap
    ys = sorted({min(y, hp - tile_size) for y in range(0, hp, stride)})
    xs = sorted({min(x, wp - tile_size) for x in range(0, wp, stride)})
    win = _blend_window(tile_size, tile_size, margin=overlap // 2)[None, :, :]

    for y0 in ys:
        for x0 in xs:
            patch = x_pad[:, y0 : y0 + tile_size, x0 : x0 + tile_size][None]
            pred = sess.run(None, {in_name: patch})[0][0]
            acc[:, y0 : y0 + tile_size, x0 : x0 + tile_size] += pred * win
            w_sum[:, y0 : y0 + tile_size, x0 : x0 + tile_size] += win

    return (acc / np.maximum(w_sum, 1e-6))[:, :h, :w]


def infer_line_field_onnx(
    rgb_uint8: np.ndarray,
    onnx_path: Path,
    *,
    tile_size: int = 512,
    overlap: int = 64,
    legacy: bool = False,
    multiscale: bool = True,
) -> DecodedLineField:
    """Run seamless overlap-tiled ONNX inference (with 1x + 0.5x + 0.25x pyramid for bold 20..60px strokes)."""
    import cv2

    sess = _get_ort_session(onnx_path)
    in_name = sess.get_inputs()[0].name
    h, w = rgb_uint8.shape[:2]
    out_1x = _infer_single_scale(rgb_uint8, sess, in_name, tile_size=tile_size, overlap=overlap)

    if legacy or (not multiscale) or min(h, w) < 384:
        return DecodedLineField.from_raw(out_1x, legacy=legacy)

    # Multi-scale fusion for bold strokes (18..64 px) that exceed the 1x 18px training band:
    # Only fuse coarse scales where 1x ink is weak AND coarse scale detects a genuine bold stroke!
    fused = out_1x.copy()
    for scale in (0.5, 0.25):
        hs, ws = max(64, int(round(h * scale))), max(64, int(round(w * scale)))
        if min(hs, ws) < 96:
            continue
        rgb_s = cv2.resize(rgb_uint8, (ws, hs), interpolation=cv2.INTER_AREA)
        raw_s = _infer_single_scale(rgb_s, sess, in_name, tile_size=tile_size, overlap=overlap)
        up = np.stack([cv2.resize(raw_s[c], (w, h), interpolation=cv2.INTER_LINEAR) for c in range(9)], axis=0)

        # Scale-consistent vector rescaling: dx, dy, and half_width scale by `1 / scale`!
        up_hw_px = (up[8] * HALF_WIDTH_MAX_PX) / scale
        # Activate coarse scale ONLY on bold bands (coarse half-width >= 7 px at 1x) where 1x missed the core
        bold_gate = (up[1] >= 0.45) & (up_hw_px >= 6.5) & (fused[1] < 0.40)
        if not np.any(bold_gate):
            continue
        # Dilate gate slightly to blend smoothly across the bold stroke's width
        bold_dil = cv2.dilate(bold_gate.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        fused[0] = np.where(bold_dil, np.maximum(fused[0], up[0]), fused[0])
        fused[1] = np.where(bold_dil, np.maximum(fused[1], up[1]), fused[1])
        fused[2] = np.where(bold_dil, np.maximum(fused[2], up[2]), fused[2])
        fused[3] = np.where(bold_dil, np.maximum(fused[3], up[3]), fused[3])
        take_vec = bold_dil & (up[0] > fused[0] - 0.05)
        fused[4] = np.where(take_vec, np.clip(0.5 + (up[4] - 0.5) / scale, 0.0, 1.0), fused[4])
        fused[5] = np.where(take_vec, np.clip(0.5 + (up[5] - 0.5) / scale, 0.0, 1.0), fused[5])
        fused[6] = np.where(take_vec, up[6], fused[6])
        fused[7] = np.where(take_vec, up[7], fused[7])
        fused[8] = np.where(take_vec, np.clip(up[8] / scale, 0.0, 1.0), fused[8])

    return DecodedLineField.from_raw(fused, legacy=False)
