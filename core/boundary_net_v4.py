"""BoundaryContourNetV4 — 25-channel structured neural boundary + ink-layer field model & ONNX inference.

Architecture:
  - Reuses the exact `LineVectorNet(base=48)` multi-scale UNet backbone (`~96 px` receptive field) and all
    21 previously trained heads (`head_cls`, `head_vec`, `head_ridge`, `head_geo`, `head_nodes`) so weights
    warm-start 100% cleanly from `boundary_contour_v4.pt`.
  - Adds `head_ink` (4 channels -> `ink_cov`, `ink_edge`, `ink_center`, `ink_half_w`, ch 21..24) branching from `u1`.
  - Output channel order matches `core/v4_schema.py` `(25, H, W)` strictly (backward-compatible with legacy 21-ch ONNX).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # Pure-ONNX runtime mode (zero PyTorch required)
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

from .line_net import LineVectorNet, _DSConvBlock, _blend_window, _get_ort_session
from .v4_schema import (
    CH_BOUNDARY,
    CH_FG_COV,
    CH_INK_COV,
    CH_INK_HALF_W,
    CH_THICKNESS,
    V4_OUT_CH,
    DecodedV4Field,
    decode_v4_tensor,
)


class BoundaryContourNetV4(nn.Module if nn is not None else object):
    """25-channel structured boundary + ink-layer UNet (`base=48`, ~885k params)."""

    def __init__(self, base: int = 48) -> None:
        super().__init__()
        self.base_net = LineVectorNet(base=base, out_ch=9)
        # Lightweight structured heads branching from full-resolution `u1` feature map (`base` channels)
        self.head_ridge = nn.Sequential(_DSConvBlock(base, base // 2), nn.Conv2d(base // 2, 8, 1))
        self.head_geo = nn.Sequential(_DSConvBlock(base, base // 2), nn.Conv2d(base // 2, 2, 1))
        self.head_nodes = nn.Sequential(_DSConvBlock(base, base // 2), nn.Conv2d(base // 2, 2, 1))
        self.head_ink = nn.Sequential(
            _DSConvBlock(base, base),
            _DSConvBlock(base, base // 2),
            nn.Conv2d(base // 2, 4, 1),
        )
        self.head_highlight = nn.Sequential(_DSConvBlock(base, base // 2), nn.Conv2d(base // 2, 1, 1))

    def load_v3_warmstart(self, pt_path: Path) -> None:
        """Load 100% of backbone + original 9-channel heads from `weights/boundary_contour_g0.pt`."""
        sd = torch.load(pt_path, map_location="cpu", weights_only=True)
        self.base_net.load_state_dict(sd, strict=True)

    def load_v4_warmstart(self, pt_path: Path) -> None:
        """Load 21/25/26-channel v4 checkpoint, allowing only newly added `head_ink` / `head_highlight` keys."""
        sd = torch.load(pt_path, map_location="cpu", weights_only=True)
        missing, unexpected = self.load_state_dict(sd, strict=False)
        bad_missing = [k for k in missing if not (k.startswith("head_ink.") or k.startswith("head_highlight."))]
        if bad_missing or unexpected:
            raise RuntimeError(f"Unexpected state_dict mismatch: missing={bad_missing}, unexpected={unexpected}")

    def _extract_u1(self, x: torch.Tensor) -> torch.Tensor:
        b = self.base_net
        e1 = b.s1(b.stem(x))
        e2 = b.s2(e1)
        e3 = b.s3(e2)
        e4 = b.s4(e3)
        u3 = b.d3(torch.cat([torch.nn.functional.interpolate(e4, size=e3.shape[-2:], mode="bilinear", align_corners=False), e3], dim=1))
        u2 = b.d2(torch.cat([torch.nn.functional.interpolate(u3, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2], dim=1))
        u1 = b.d1(torch.cat([torch.nn.functional.interpolate(u2, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1], dim=1))
        return u1

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        u1 = self._extract_u1(x)
        c_log = self.base_net.head_cls(u1)     # ch 0..3: boundary, fg_cov, corner, slit
        v_log = self.base_net.head_vec(u1)     # ch 4..8: dx, dy, cos2t, sin2t, thickness
        r_log = self.head_ridge(u1)            # ch 9..16: ridge_0..7
        g_log = self.head_geo(u1)              # ch 17..18: kx, ky
        n_log = self.head_nodes(u1)            # ch 19..20: g1, junction
        i_log = self.head_ink(u1)              # ch 21..24: ink_cov, ink_edge, ink_center, ink_half_w
        h_log = self.head_highlight(u1)        # ch 25: specular highlight / bright shine coverage
        return torch.cat([c_log, v_log, r_log, g_log, n_log, i_log, h_log], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward_logits(x))


def _infer_single_scale_v4(rgb_f: np.ndarray, sess, tile: int = 512, overlap: int = 64) -> np.ndarray:
    h, w = rgb_f.shape[:2]
    pad_h = (32 - h % 32) % 32
    pad_w = (32 - w % 32) % 32
    inp_name = sess.get_inputs()[0].name
    if h <= tile and w <= tile:
        padded = np.pad(rgb_f, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
        x = np.transpose(padded, (2, 0, 1))[None].astype(np.float32)
        out = sess.run(None, {inp_name: x})[0][0]
        return out[:, :h, :w]

    stride = tile - overlap
    ys = list(range(0, max(1, h - tile + 1), stride))
    if not ys or ys[-1] + tile < h:
        ys.append(max(0, h - tile))
    xs = list(range(0, max(1, w - tile + 1), stride))
    if not xs or xs[-1] + tile < w:
        xs.append(max(0, w - tile))

    acc: np.ndarray | None = None
    w_acc = np.zeros((1, h, w), dtype=np.float32)
    for y0 in ys:
        for x0 in xs:
            y1, x1 = min(h, y0 + tile), min(w, x0 + tile)
            patch = rgb_f[y0:y1, x0:x1]
            ph, pw = patch.shape[:2]
            p_pad_h = (32 - ph % 32) % 32
            p_pad_w = (32 - pw % 32) % 32
            padded = np.pad(patch, ((0, p_pad_h), (0, p_pad_w), (0, 0)), mode="edge")
            x = np.transpose(padded, (2, 0, 1))[None].astype(np.float32)
            out = sess.run(None, {inp_name: x})[0][0][:, :ph, :pw]
            if acc is None:
                acc = np.zeros((out.shape[0], h, w), dtype=np.float32)
            win = _blend_window(ph, pw)[None]
            acc[:, y0:y1, x0:x1] += out * win
            w_acc[:, y0:y1, x0:x1] += win
    assert acc is not None
    return acc / np.maximum(w_acc, 1e-6)


def infer_v4_field_onnx(
    rgb: np.ndarray,
    onnx_path: Path,
    tile: int = 512,
    overlap: int = 64,
) -> DecodedV4Field:
    """Overlap-tiled multi-scale (`1.0x` + `0.5x` deep interior & bold-stroke fill) ONNX inference."""
    sess = _get_ort_session(onnx_path)
    h, w = rgb.shape[:2]
    rgb_f = rgb.astype(np.float32) / 255.0
    p1 = _infer_single_scale_v4(rgb_f, sess, tile=tile, overlap=overlap)

    if min(h, w) >= 256:
        h2, w2 = max(32, h // 2), max(32, w // 2)
        rgb_half = cv2.resize(rgb_f, (w2, h2), interpolation=cv2.INTER_AREA)
        p_half = _infer_single_scale_v4(rgb_half, sess, tile=tile, overlap=overlap)
        b_up = cv2.resize(p_half[CH_BOUNDARY], (w, h), interpolation=cv2.INTER_LINEAR)
        fg_up = cv2.resize(p_half[CH_FG_COV], (w, h), interpolation=cv2.INTER_LINEAR)
        thk_up = cv2.resize(p_half[CH_THICKNESS], (w, h), interpolation=cv2.INTER_LINEAR)
        deep_int = (p1[CH_BOUNDARY] < 0.06) & (b_up < 0.08)
        p1[CH_FG_COV] = np.where(deep_int, np.maximum(p1[CH_FG_COV], 0.85 * fg_up), p1[CH_FG_COV])
        p1[CH_THICKNESS] = np.maximum(p1[CH_THICKNESS], np.clip(thk_up * 2.0, 0.0, 1.0) * 0.85)
        if p1.shape[0] >= 25:
            ink_up = cv2.resize(p_half[CH_INK_COV], (w, h), interpolation=cv2.INTER_LINEAR)
            hw_up = cv2.resize(p_half[CH_INK_HALF_W], (w, h), interpolation=cv2.INTER_LINEAR)
            bold_ink_int = (p1[CH_BOUNDARY] < 0.08) & (p1[CH_INK_COV] >= 0.24) & (ink_up >= 0.65)
            p1[CH_INK_COV] = np.where(bold_ink_int, np.maximum(p1[CH_INK_COV], 0.90 * ink_up), p1[CH_INK_COV])
            p1[CH_INK_HALF_W] = np.where(
                (p1[CH_INK_COV] >= 0.24) & (ink_up >= 0.55),
                np.maximum(p1[CH_INK_HALF_W], np.clip(hw_up * 2.0, 0.0, 1.0) * 0.90),
                p1[CH_INK_HALF_W],
            )

    return decode_v4_tensor(p1)


class _RefinerResBlock(nn.Module if nn is not None else object):
    def __init__(self, ch: int, dilation: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=dilation, dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm2d(ch)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return F.silu(x + h)


class HeatmapRefinerNet(nn.Module if nn is not None else object):
    """Stage-2 heatmap-to-heatmap refiner (9 ch -> 1 ch de-clouded `ink_center` logit)."""

    def __init__(self, in_ch: int = 9, base: int = 32) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, base, 3, padding=1, bias=False),
            nn.BatchNorm2d(base),
            nn.SiLU(inplace=True),
            _RefinerResBlock(base, dilation=1),
        )
        self.down1 = nn.Sequential(
            nn.Conv2d(base, base * 2, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base * 2),
            nn.SiLU(inplace=True),
            _RefinerResBlock(base * 2, dilation=1),
            _RefinerResBlock(base * 2, dilation=2),
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(base * 2, base * 4, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base * 4),
            nn.SiLU(inplace=True),
            _RefinerResBlock(base * 4, dilation=1),
            _RefinerResBlock(base * 4, dilation=2),
        )
        self.up1 = nn.Sequential(
            nn.Conv2d(base * 4 + base * 2, base * 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(base * 2),
            nn.SiLU(inplace=True),
            _RefinerResBlock(base * 2, dilation=1),
        )
        self.up0 = nn.Sequential(
            nn.Conv2d(base * 2 + base, base, 3, padding=1, bias=False),
            nn.BatchNorm2d(base),
            nn.SiLU(inplace=True),
            _RefinerResBlock(base, dilation=1),
        )
        self.head = nn.Sequential(
            nn.Conv2d(base, base, 3, padding=1, bias=False),
            nn.BatchNorm2d(base),
            nn.SiLU(inplace=True),
            nn.Conv2d(base, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f0 = self.stem(x)
        f1 = self.down1(f0)
        f2 = self.down2(f1)
        u1 = F.interpolate(f2, size=f1.shape[2:], mode="bilinear", align_corners=False)
        u1 = self.up1(torch.cat([u1, f1], dim=1))
        u0 = F.interpolate(u1, size=f0.shape[2:], mode="bilinear", align_corners=False)
        u0 = self.up0(torch.cat([u0, f0], dim=1))
        return self.head(u0)


class HeatmapRefinerONNX(nn.Module if nn is not None else object):
    """Sigmoid-wrapped Stage-2 refiner for direct `[0, 1]` ONNX inference."""

    def __init__(self, refiner: HeatmapRefinerNet) -> None:
        super().__init__()
        self.refiner = refiner

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.refiner(x))


def infer_stage2_ink_center_onnx(
    rgb: np.ndarray,
    v4: DecodedV4Field,
    onnx_path: Path,
    tile: int = 512,
    overlap: int = 64,
) -> np.ndarray:
    """Overlap-tiled Stage-2 ONNX inference producing de-clouded `(H, W)` `ink_center` in `[0, 1]`."""
    sess = _get_ort_session(onnx_path)
    inp_name = sess.get_inputs()[0].name
    h, w = rgb.shape[:2]
    rgb_f = rgb.astype(np.float32) / 255.0
    cos2t = 0.5 + 0.5 * (v4.tx * v4.tx - v4.ty * v4.ty)
    sin2t = 0.5 + 0.5 * (2.0 * v4.tx * v4.ty)
    feat_9 = np.concatenate(
        [
            np.transpose(rgb_f, (2, 0, 1)),
            np.stack(
                [
                    v4.ink_center.astype(np.float32),
                    v4.ink_cov.astype(np.float32),
                    v4.ink_edge.astype(np.float32),
                    v4.boundary.astype(np.float32),
                    cos2t.astype(np.float32),
                    sin2t.astype(np.float32),
                ],
                axis=0,
            ),
        ],
        axis=0,
    ).astype(np.float32)

    if h <= tile and w <= tile:
        pad_h = (16 - h % 16) % 16
        pad_w = (16 - w % 16) % 16
        padded = np.pad(feat_9, ((0, 0), (0, pad_h), (0, pad_w)), mode="reflect") if (pad_h or pad_w) else feat_9
        out = sess.run(None, {inp_name: padded[None]})[0][0, 0, :h, :w]
        return np.clip(out, 0.0, 1.0).astype(np.float32)

    stride = tile - overlap
    ys = list(range(0, max(1, h - tile + 1), stride))
    if not ys or ys[-1] + tile < h:
        ys.append(max(0, h - tile))
    xs = list(range(0, max(1, w - tile + 1), stride))
    if not xs or xs[-1] + tile < w:
        xs.append(max(0, w - tile))

    acc = np.zeros((h, w), dtype=np.float32)
    w_acc = np.zeros((h, w), dtype=np.float32)
    for y0 in ys:
        for x0 in xs:
            y1, x1 = min(h, y0 + tile), min(w, x0 + tile)
            patch = feat_9[:, y0:y1, x0:x1]
            ph, pw = patch.shape[1:]
            p_pad_h = (16 - ph % 16) % 16
            p_pad_w = (16 - pw % 16) % 16
            padded = np.pad(patch, ((0, 0), (0, p_pad_h), (0, p_pad_w)), mode="reflect") if (p_pad_h or p_pad_w) else patch
            out = sess.run(None, {inp_name: padded[None]})[0][0, 0, :ph, :pw]
            win = _blend_window(ph, pw)
            acc[y0:y1, x0:x1] += out * win
            w_acc[y0:y1, x0:x1] += win
    return np.clip(acc / np.maximum(w_acc, 1e-6), 0.0, 1.0).astype(np.float32)


__all__ = [
    "BoundaryContourNetV4",
    "DecodedV4Field",
    "HeatmapRefinerNet",
    "HeatmapRefinerONNX",
    "infer_v4_field_onnx",
    "infer_stage2_ink_center_onnx",
]
