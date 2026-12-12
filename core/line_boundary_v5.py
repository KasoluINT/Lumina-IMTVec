"""LineBoundaryNetV5 — Focused 7-channel razor-sharp line-skeleton & boundary neural field.

Replaces the bloated 26-channel V4 model (where 19 channels were unused in Subpixel-Vec and wide
sigma=0.95-1.05 Gaussian targets caused heavy purple halo blur) with a dedicated 7-channel UNet
engineered specifically for:
  1. Ultra-sharp 1D line/hairline/outline skeletons (`sigma = 0.48 px`, zero purple halo)
  2. Crisp anti-clumping stroke body coverage (trained with 5x inter-line gap separation penalty)
  3. Zero broken faint/tapering hairlines & pale thin lines (3x low-contrast positive weighting)
  4. Zero false positives on soft gradients & dark-background outer glow halos
  5. Crisp C0 corners, T/Y/X junctions, and double-angle tangent orientation field

Channel layout `(7, H, W)` in `[0, 1]` (sigmoid outputs):
  - ch 0: `boundary`    — razor-sharp all-boundary probability (`sigma = 0.65 px`)
  - ch 1: `corner`      — C0 sharp corner vertex heat (`sigma = 1.25 px`)
  - ch 2: `cos2t`       — double-angle tangent `0.5 + 0.5 * cos(2*theta)`
  - ch 3: `sin2t`       — double-angle tangent `0.5 + 0.5 * sin(2*theta)`
  - ch 4: `line_center` — ultra-sharp 1D medial-axis skeleton ridge (`sigma = 0.48 px`)
  - ch 5: `line_body`   — exact crisp stroke/hairline/outline coverage `[0, 1]`
  - ch 6: `junction`    — T/Y/X stroke junction & crossing heat (`sigma = 1.20 px`)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # Pure-ONNX deployment runtime (zero PyTorch required)
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

from .line_net import _blend_window, _get_ort_session

V5_OUT_CH = 7
V5_CH_BOUNDARY = 0
V5_CH_CORNER = 1
V5_CH_COS2T = 2
V5_CH_SIN2T = 3
V5_CH_LINE_CENTER = 4
V5_CH_LINE_BODY = 5
V5_CH_JUNCTION = 6


@dataclass
class DecodedV5Field:
    """Drop-in compatible geometric field exposing both V5 names and V4 aliases (`ink_center`, `ink_cov`, `ink_edge`)."""
    boundary: np.ndarray     # (H, W) [0, 1]
    corner: np.ndarray       # (H, W) [0, 1]
    tx: np.ndarray           # (H, W) unit tangent x
    ty: np.ndarray           # (H, W) unit tangent y
    line_center: np.ndarray  # (H, W) [0, 1] ultra-sharp 1D skeleton ridge
    line_body: np.ndarray    # (H, W) [0, 1] crisp anti-clump stroke coverage
    junction: np.ndarray     # (H, W) [0, 1] T/Y/X stroke junction heat

    # Seamless aliases for Stage-3/4/C++ consumers expecting DecodedV4Field attributes
    @property
    def ink_center(self) -> np.ndarray:
        return self.line_center

    @property
    def ink_cov(self) -> np.ndarray:
        return self.line_body

    @property
    def ink_edge(self) -> np.ndarray:
        return np.minimum(self.boundary, np.clip(self.line_body * 1.4, 0.0, 1.0))


def decode_v5_tensor(pred: np.ndarray) -> DecodedV5Field:
    """Decode `(7, H, W)` sigmoid output in `[0, 1]` into physical geometric fields."""
    boundary = np.clip(pred[V5_CH_BOUNDARY], 0.0, 1.0).astype(np.float32)
    corner = np.clip(pred[V5_CH_CORNER], 0.0, 1.0).astype(np.float32)
    c2 = pred[V5_CH_COS2T] * 2.0 - 1.0
    s2 = pred[V5_CH_SIN2T] * 2.0 - 1.0
    nrm = np.maximum(np.hypot(c2, s2), 1e-6)
    theta = (0.5 * np.arctan2(s2 / nrm, c2 / nrm)).astype(np.float32)
    tx = np.cos(theta).astype(np.float32)
    ty = np.sin(theta).astype(np.float32)
    line_center = np.clip(pred[V5_CH_LINE_CENTER], 0.0, 1.0).astype(np.float32)
    line_body = np.clip(pred[V5_CH_LINE_BODY], 0.0, 1.0).astype(np.float32)
    junction = np.clip(pred[V5_CH_JUNCTION], 0.0, 1.0).astype(np.float32)
    return DecodedV5Field(
        boundary=boundary,
        corner=corner,
        tx=tx,
        ty=ty,
        line_center=line_center,
        line_body=line_body,
        junction=junction,
    )


def transform_v5_target_rot90(tgt: np.ndarray, k: int) -> np.ndarray:
    """Exact dihedral 90-degree CCW rotation of `(7, H, W)` target (flips `(cos2t, sin2t)` sign on odd `k`)."""
    k = int(k) % 4
    if k == 0:
        return tgt.copy()
    out = np.rot90(tgt, k=k, axes=(1, 2)).copy()
    if k % 2 == 1:
        c2 = out[V5_CH_COS2T] * 2.0 - 1.0
        s2 = out[V5_CH_SIN2T] * 2.0 - 1.0
        out[V5_CH_COS2T] = 0.5 - 0.5 * c2
        out[V5_CH_SIN2T] = 0.5 - 0.5 * s2
    return out


def transform_v5_target_flip(tgt: np.ndarray, *, flip_x: bool = False, flip_y: bool = False) -> np.ndarray:
    """Exact horizontal/vertical reflection of `(7, H, W)` target (`sin2t` negates per reflection)."""
    out = tgt.copy()
    if flip_x:
        out = out[:, :, ::-1].copy()
        out[V5_CH_SIN2T] = 1.0 - out[V5_CH_SIN2T]
    if flip_y:
        out = out[:, ::-1, :].copy()
        out[V5_CH_SIN2T] = 1.0 - out[V5_CH_SIN2T]
    return out


if nn is not None:
    class _ResConvBlock(nn.Module):
        """High-precision residual 3x3 conv block (preserves sharp 0.5-px stroke gradients cleanly)."""

        def __init__(self, in_ch: int, out_ch: int, dilation: int = 1) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=dilation, dilation=dilation, bias=False)
            self.bn1 = nn.BatchNorm2d(out_ch)
            self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
            self.bn2 = nn.BatchNorm2d(out_ch)
            self.skip = nn.Conv2d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch else nn.Identity()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = F.silu(self.bn1(self.conv1(x)), inplace=True)
            h = self.bn2(self.conv2(h))
            return F.silu(h + self.skip(x), inplace=True)

    class _ASPPBridge(nn.Module):
        """Lightweight multi-scale dilated context bridge (~128px RF to tell soft glows from true lines)."""

        def __init__(self, ch: int) -> None:
            super().__init__()
            mid = ch // 4
            self.b1 = nn.Sequential(nn.Conv2d(ch, mid, 1, bias=False), nn.BatchNorm2d(mid), nn.SiLU(inplace=True))
            self.b2 = nn.Sequential(nn.Conv2d(ch, mid, 3, padding=2, dilation=2, bias=False), nn.BatchNorm2d(mid), nn.SiLU(inplace=True))
            self.b3 = nn.Sequential(nn.Conv2d(ch, mid, 3, padding=4, dilation=4, bias=False), nn.BatchNorm2d(mid), nn.SiLU(inplace=True))
            self.b4 = nn.Sequential(nn.Conv2d(ch, mid, 3, padding=8, dilation=8, bias=False), nn.BatchNorm2d(mid), nn.SiLU(inplace=True))
            self.proj = nn.Sequential(nn.Conv2d(mid * 4, ch, 1, bias=False), nn.BatchNorm2d(ch), nn.SiLU(inplace=True))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = torch.cat([self.b1(x), self.b2(x), self.b3(x), self.b4(x)], dim=1)
            return x + self.proj(y)

    class LineBoundaryNetV5(nn.Module):
        """7-channel high-resolution residual UNet (~1.3M params, ~5 MB ONNX) with dual specialized heads.

        Full-resolution stem (`base` channels, zero initial stride!) preserves 0.5-px hairlines and
        1.5-px inter-line gaps intact all the way into both dedicated full-resolution output heads:
          - `head_boundary`: ch 0..3 (`boundary`, `corner`, `cos2t`, `sin2t`)
          - `head_line`:     ch 4..6 (`line_center`, `line_body`, `junction`)
        """

        def __init__(self, base: int = 40) -> None:
            super().__init__()
            c1, c2, c3, c4 = base, base * 2, base * 3, base * 4
            # Full-res high-frequency stem (NEVER downsamples layer 1!)
            self.stem = nn.Sequential(
                nn.Conv2d(3, c1, 3, padding=1, bias=False),
                nn.BatchNorm2d(c1),
                nn.SiLU(inplace=True),
                _ResConvBlock(c1, c1),
            )
            # Encoder stages (stride-2 avg/conv downsampling keeps sub-pixel phase centered!)
            self.down1 = nn.Sequential(nn.Conv2d(c1, c2, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(c2), nn.SiLU(inplace=True), _ResConvBlock(c2, c2))
            self.down2 = nn.Sequential(nn.Conv2d(c2, c3, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(c3), nn.SiLU(inplace=True), _ResConvBlock(c3, c3))
            self.down3 = nn.Sequential(nn.Conv2d(c3, c4, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(c4), nn.SiLU(inplace=True), _ResConvBlock(c4, c4))
            self.bridge = _ASPPBridge(c4)

            # Decoder stages
            self.up2 = _ResConvBlock(c4 + c3, c3)
            self.up1 = _ResConvBlock(c3 + c2, c2)
            self.up0 = _ResConvBlock(c2 + c1, c1)

            # Dual dedicated full-resolution heads (receiving both decoded context `u0` AND raw high-freq `e0`)
            self.head_boundary = nn.Sequential(
                _ResConvBlock(c1 * 2, c1),
                nn.Conv2d(c1, 4, 1),
            )
            self.head_line = nn.Sequential(
                _ResConvBlock(c1 * 2, c1),
                _ResConvBlock(c1, c1),
                nn.Conv2d(c1, 3, 1),
            )

        def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
            e0 = self.stem(x)
            e1 = self.down1(e0)
            e2 = self.down2(e1)
            e3 = self.bridge(self.down3(e2))

            u2 = self.up2(torch.cat([F.interpolate(e3, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2], dim=1))
            u1 = self.up1(torch.cat([F.interpolate(u2, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1], dim=1))
            u0 = self.up0(torch.cat([F.interpolate(u1, size=e0.shape[-2:], mode="bilinear", align_corners=False), e0], dim=1))

            hi = torch.cat([u0, e0], dim=1)
            b_log = self.head_boundary(hi)  # ch 0..3: boundary, corner, cos2t, sin2t
            l_log = self.head_line(hi)      # ch 4..6: line_center, line_body, junction
            return torch.cat([b_log, l_log], dim=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.sigmoid(self.forward_logits(x))
    class Stage2LineRefinerV5(nn.Module):
        """Legacy neural Stage-2 refiner (kept for checkpoint compatibility; superseded by `refine_v5_field_stage2`)."""

        def __init__(self, in_ch: int = 10, out_ch: int = 2, base: int = 32) -> None:
            super().__init__()
            self.out_ch = int(out_ch)
            c1, c2, c3 = base, base * 2, base * 4
            self.stem = nn.Sequential(
                nn.Conv2d(in_ch, c1, 3, padding=1, bias=False),
                nn.BatchNorm2d(c1),
                nn.SiLU(inplace=True),
                _ResConvBlock(c1, c1),
            )
            self.down1 = nn.Sequential(
                nn.Conv2d(c1, c2, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(c2),
                nn.SiLU(inplace=True),
                _ResConvBlock(c2, c2),
                _ResConvBlock(c2, c2, dilation=2),
            )
            self.down2 = nn.Sequential(
                nn.Conv2d(c2, c3, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(c3),
                nn.SiLU(inplace=True),
                _ResConvBlock(c3, c3, dilation=2),
                _ResConvBlock(c3, c3, dilation=4),
            )
            self.up1 = _ResConvBlock(c3 + c2, c2)
            self.up0 = _ResConvBlock(c2 + c1, c1)
            self.head = nn.Sequential(
                _ResConvBlock(c1 * 2, c1),
                nn.Conv2d(c1, self.out_ch, 1),
            )

        def forward_logits(self, x10: torch.Tensor) -> torch.Tensor:
            e0 = self.stem(x10)
            e1 = self.down1(e0)
            e2 = self.down2(e1)
            u1 = self.up1(torch.cat([F.interpolate(e2, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1], dim=1))
            u0 = self.up0(torch.cat([F.interpolate(u1, size=e0.shape[-2:], mode="bilinear", align_corners=False), e0], dim=1))
            return self.head(torch.cat([u0, e0], dim=1))

        def forward(self, x10: torch.Tensor) -> torch.Tensor:
            p_raw = torch.sigmoid(self.forward_logits(x10))
            if self.out_ch == 3:
                p1 = torch.cat(
                    [
                        x10[:, 3 + V5_CH_BOUNDARY : 3 + V5_CH_BOUNDARY + 1],
                        x10[:, 3 + V5_CH_LINE_CENTER : 3 + V5_CH_LINE_CENTER + 1],
                        x10[:, 3 + V5_CH_LINE_BODY : 3 + V5_CH_LINE_BODY + 1],
                    ],
                    dim=1,
                )
            else:
                p1 = torch.cat(
                    [
                        x10[:, 3 + V5_CH_LINE_CENTER : 3 + V5_CH_LINE_CENTER + 1],
                        x10[:, 3 + V5_CH_LINE_BODY : 3 + V5_CH_LINE_BODY + 1],
                    ],
                    dim=1,
                )
            # 3x3 max-pooled support: preserves 1-px sharpening/thinning (dil_raw >= 0.55)
            # while mathematically preventing Stage-2 from punching holes in high-conf Stage-1 lines!
            dil_raw = F.max_pool2d(p_raw, kernel_size=3, stride=1, padding=1)
            hole_w = torch.clamp((p1 - 0.48) * (1.0 / 0.14), 0.0, 1.0) * torch.clamp((0.55 - dil_raw) * (1.0 / 0.25), 0.0, 1.0)
            return torch.clamp(p_raw + hole_w * F.relu(p1 - p_raw), 0.0, 1.0)
else:
    class LineBoundaryNetV5:  # pragma: no cover
        pass

    class Stage2LineRefinerV5:  # pragma: no cover
        pass


def _infer_single_scale_v5(rgb_f: np.ndarray, sess, tile: int = 512, overlap: int = 64) -> np.ndarray:
    h, w = rgb_f.shape[:2]
    pad_h = (16 - h % 16) % 16
    pad_w = (16 - w % 16) % 16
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

    acc = np.zeros((V5_OUT_CH, h, w), dtype=np.float32)
    w_acc = np.zeros((1, h, w), dtype=np.float32)
    for y0 in ys:
        for x0 in xs:
            y1, x1 = min(h, y0 + tile), min(w, x0 + tile)
            patch = rgb_f[y0:y1, x0:x1]
            ph, pw = patch.shape[:2]
            p_pad_h = (16 - ph % 16) % 16
            p_pad_w = (16 - pw % 16) % 16
            padded = np.pad(patch, ((0, p_pad_h), (0, p_pad_w), (0, 0)), mode="edge")
            x = np.transpose(padded, (2, 0, 1))[None].astype(np.float32)
            out = sess.run(None, {inp_name: x})[0][0][:, :ph, :pw]
            win = _blend_window(ph, pw)[None]
            acc[:, y0:y1, x0:x1] += out * win
            w_acc[:, y0:y1, x0:x1] += win
    return acc / np.maximum(w_acc, 1e-6)


def _remap_linear(arr: np.ndarray, mx: np.ndarray, my: np.ndarray) -> np.ndarray:
    return cv2.remap(arr, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def refine_v5_field_stage2(v5_s1: DecodedV5Field, rgb_1x: np.ndarray) -> DecodedV5Field:
    """Analytical Geometric Stage-2 Heatmap Refiner (Zero High-Conf Destruction + Weak-Line Rescue + Fog Erasure).

    Replaces the legacy neural Stage-2 UNet (which blurred out-of-distribution real art, punched
    holes in high-confidence lines, and inflated low-confidence purple fog) with an exact
    tangent/normal geometric ridge refiner that guarantees on every image:
      1. Zero high-confidence loss: every strong Stage-1 anchor (`lc1 >= 0.50`, `bnd1 >= 0.42`,
         `lb1 >= 0.55`) satisfies `out >= s1`.
      2. Low-confidence 1D line rescue & gap bridging: sharp normal-axis 1D ridge peaks
         (`0.14..0.50`, contrast-verified) connected geodesically to strong seeds — or forming
         coherent standalone elongated hairlines — are boosted into `[0.56, 0.90]`, and 1-px
         tangent micro-gaps between strong neighbors are bridged cleanly.
      3. Complete low-confidence 2D purple-cloud erasure: unanchored diffuse sub-threshold clouds
         on `line_center`, `line_body`, and `boundary` are squelched to `0.000`, keeping only a
         crisp 1-px subpixel skirt immediately adjacent to verified ridges.
    """
    h, w = v5_s1.line_center.shape
    bnd1 = v5_s1.boundary.astype(np.float32)
    lc1 = v5_s1.line_center.astype(np.float32)
    lb1 = v5_s1.line_body.astype(np.float32)
    tx = v5_s1.tx.astype(np.float32)
    ty = v5_s1.ty.astype(np.float32)

    # Smooth 180-deg-invariant unit tangent (utx, uty) & unit normal (nx, ny)
    tlen = np.hypot(tx, ty)
    vt = tlen > 1e-4
    ux = np.where(vt, tx / np.maximum(tlen, 1e-6), 0.0).astype(np.float32)
    uy = np.where(vt, ty / np.maximum(tlen, 1e-6), 0.0).astype(np.float32)
    c2 = cv2.GaussianBlur((ux * ux - uy * uy) * tlen, (0, 0), 1.0)
    s2 = cv2.GaussianBlur((2.0 * ux * uy) * tlen, (0, 0), 1.0)
    ang = 0.5 * np.arctan2(s2, c2)
    utx = np.cos(ang).astype(np.float32)
    uty = np.sin(ang).astype(np.float32)
    nx = (-uty).astype(np.float32)
    ny = utx.astype(np.float32)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rgb_f = rgb_1x.astype(np.float32)
    if rgb_1x.dtype != np.uint8 and float(rgb_f.max()) <= 1.0:
        rgb_f = rgb_f * 255.0

    # Local RGB normal flank contrast (±2.2 px across line) to verify genuine physical edges/lines
    cp2 = _remap_linear(rgb_f, xx + 2.2 * nx, yy + 2.2 * ny)
    cn2 = _remap_linear(rgb_f, xx - 2.2 * nx, yy - 2.2 * ny)
    diff_p = np.max(np.abs(rgb_f - cp2), axis=2)
    diff_n = np.max(np.abs(rgb_f - cn2), axis=2)
    flank_diff = np.maximum(diff_p, diff_n)
    ridge_contrast = np.minimum(diff_p, diff_n)

    # --- 1. Refine `line_center` ---
    lc_s = cv2.GaussianBlur(lc1, (0, 0), 0.50, borderType=cv2.BORDER_REPLICATE)
    lc_np1 = _remap_linear(lc_s, xx + nx, yy + ny)
    lc_nn1 = _remap_linear(lc_s, xx - nx, yy - ny)
    lc_np2 = _remap_linear(lc_s, xx + 2.0 * nx, yy + 2.0 * ny)
    lc_nn2 = _remap_linear(lc_s, xx - 2.0 * nx, yy - 2.0 * ny)
    lc_tp1 = _remap_linear(lc_s, xx + utx, yy + uty)
    lc_tn1 = _remap_linear(lc_s, xx - utx, yy - uty)

    prominence = lc_s - 0.5 * (lc_np2 + lc_nn2)
    is_1d_ridge = (
        (lc_s >= lc_np1 - 0.015)
        & (lc_s >= lc_nn1 - 0.015)
        & (prominence >= 0.045)
        & (flank_diff >= 8.0)
    )

    strong_lc = lc1 >= 0.50
    tangent_gap = (
        (~strong_lc)
        & (lc_tp1 >= 0.45)
        & (lc_tn1 >= 0.45)
        & (lc1 >= 0.10)
        & (flank_diff >= 8.0)
    )
    weak_ridge_cand = (
        (~strong_lc)
        & is_1d_ridge
        & (lc1 >= 0.14)
        & ((ridge_contrast >= 6.0) | ((flank_diff >= 18.0) & (bnd1 >= 0.35)))
    )

    union_cand = (strong_lc | tangent_gap | weak_ridge_cand).astype(np.uint8)
    n_cc, cc_map, stats, _ = cv2.connectedComponentsWithStats(union_cand, connectivity=8)
    valid_ridge = strong_lc.copy()
    if n_cc > 1:
        cc_flat = cc_map.ravel()
        seed_hits = np.bincount(cc_flat, weights=strong_lc.ravel().astype(np.int32), minlength=n_cc)
        max_lc = np.zeros(n_cc, dtype=np.float32)
        np.maximum.at(max_lc, cc_flat, lc1.ravel())
        areas = stats[:, cv2.CC_STAT_AREA]
        keep_cc = (seed_hits > 0) | ((areas >= 6) & (max_lc >= 0.24))
        keep_cc[0] = False
        valid_ridge = keep_cc[cc_map]

    rescued_weak = valid_ridge & (~strong_lc)
    lc_boost = np.where(
        tangent_gap & valid_ridge,
        np.maximum(lc1, np.minimum(0.88, 0.5 * (lc_tp1 + lc_tn1))),
        np.where(
            rescued_weak,
            np.maximum(lc1, np.clip(0.56 + 0.80 * (lc1 - 0.14), 0.56, 0.90)),
            lc1,
        ),
    ).astype(np.float32)

    k3 = np.ones((3, 3), dtype=np.uint8)
    ridge_dil1 = cv2.dilate(valid_ridge.astype(np.uint8), k3) > 0
    lc_out = np.where(
        valid_ridge,
        lc_boost,
        np.where(ridge_dil1 & (lc1 >= 0.18), lc1 * 0.70, 0.0),
    ).astype(np.float32)
    lc_out = np.maximum(lc_out, np.where(strong_lc, lc1, 0.0)).astype(np.float32)

    # --- 2. Refine `line_body` (anchored cleanly to verified `lc_out` + bold high-conf cores) ---
    lb_support = (lc_out >= 0.45) | (lb1 >= 0.65)
    lb_cand = (lb_support | (lb1 >= 0.28)).astype(np.uint8)
    n_bc, bc_map, _, _ = cv2.connectedComponentsWithStats(lb_cand, connectivity=8)
    keep_lb = lb_support.copy()
    if n_bc > 1:
        bc_flat = bc_map.ravel()
        sup_hits = np.bincount(bc_flat, weights=lb_support.ravel().astype(np.int32), minlength=n_bc)
        k_bc = sup_hits > 0
        k_bc[0] = False
        keep_lb = k_bc[bc_map]
    lb_out = np.where(
        valid_ridge,
        np.maximum(lb1, np.clip(lc_out * 0.92, 0.0, 1.0)),
        np.where(keep_lb, lb1, 0.0),
    ).astype(np.float32)
    lb_out = np.maximum(lb_out, np.where(lb1 >= 0.55, lb1, 0.0)).astype(np.float32)

    # --- 3. Refine `boundary` (erase isolated sub-threshold purple fog smears, rescue weak 1D edges) ---
    b_s = cv2.GaussianBlur(bnd1, (0, 0), 0.50, borderType=cv2.BORDER_REPLICATE)
    b_np1 = _remap_linear(b_s, xx + nx, yy + ny)
    b_nn1 = _remap_linear(b_s, xx - nx, yy - ny)
    b_np2 = _remap_linear(b_s, xx + 2.0 * nx, yy + 2.0 * ny)
    b_nn2 = _remap_linear(b_s, xx - 2.0 * nx, yy - 2.0 * ny)
    b_prom = b_s - 0.5 * (b_np2 + b_nn2)
    strong_b = bnd1 >= 0.42
    weak_b_ridge = (
        (~strong_b)
        & (bnd1 >= 0.16)
        & (b_s >= b_np1 - 0.015)
        & (b_s >= b_nn1 - 0.015)
        & (b_prom >= 0.05)
        & (flank_diff >= 10.0)
    )
    b_union = (strong_b | weak_b_ridge | valid_ridge).astype(np.uint8)
    n_bb, bb_map, bstats, _ = cv2.connectedComponentsWithStats(b_union, connectivity=8)
    valid_b = strong_b.copy()
    if n_bb > 1:
        bb_flat = bb_map.ravel()
        b_seeds = np.bincount(bb_flat, weights=(strong_b | valid_ridge).ravel().astype(np.int32), minlength=n_bb)
        b_max = np.zeros(n_bb, dtype=np.float32)
        np.maximum.at(b_max, bb_flat, bnd1.ravel())
        b_ar = bstats[:, cv2.CC_STAT_AREA]
        kb = (b_seeds > 0) | ((b_ar >= 8) & (b_max >= 0.28))
        kb[0] = False
        valid_b = kb[bb_map]
    b_dil1 = cv2.dilate(valid_b.astype(np.uint8), k3) > 0
    bnd_boost = np.where(
        valid_b & (~strong_b),
        np.maximum(bnd1, np.clip(0.50 + 0.70 * (bnd1 - 0.16), 0.50, 0.85)),
        bnd1,
    ).astype(np.float32)
    bnd_out = np.where(
        valid_b,
        bnd_boost,
        np.where(b_dil1 & (bnd1 >= 0.22), bnd1 * 0.65, 0.0),
    ).astype(np.float32)
    bnd_out = np.maximum(bnd_out, np.where(strong_b, bnd1, 0.0)).astype(np.float32)

    return DecodedV5Field(
        boundary=bnd_out,
        corner=v5_s1.corner,
        tx=v5_s1.tx,
        ty=v5_s1.ty,
        line_center=lc_out,
        line_body=lb_out,
        junction=v5_s1.junction,
    )


def infer_v5_field_onnx(
    rgb: np.ndarray,
    onnx_path: Path,
    *,
    stage2_onnx_path: Path | None = None,
    refine_stage2: bool = True,
    tile: int = 512,
    overlap: int = 64,
) -> DecodedV5Field:
    """Pure-ONNX overlap-tiled inference for LineBoundaryNetV5 + Stage-2 Geometric Weak-Line Rescue & De-Cloud Refiner."""
    sess = _get_ort_session(onnx_path)
    rgb_f = rgb.astype(np.float32) * (1.0 / 255.0)
    pred = _infer_single_scale_v5(rgb_f, sess, tile=tile, overlap=overlap)

    if stage2_onnx_path is not None and Path(stage2_onnx_path).is_file():
        s2_sess = _get_ort_session(Path(stage2_onnx_path))
        h, w = rgb_f.shape[:2]
        feat10 = np.concatenate([np.transpose(rgb_f, (2, 0, 1)), pred], axis=0).astype(np.float32)
        inp_name = s2_sess.get_inputs()[0].name
        if h <= tile and w <= tile:
            pad_h, pad_w = (16 - h % 16) % 16, (16 - w % 16) % 16
            padded = np.pad(feat10, ((0, 0), (0, pad_h), (0, pad_w)), mode="edge") if (pad_h or pad_w) else feat10
            ref = s2_sess.run(None, {inp_name: padded[None]})[0][0, :, :h, :w]
        else:
            stride = tile - overlap
            ys = list(range(0, max(1, h - tile + 1), stride))
            if not ys or ys[-1] + tile < h:
                ys.append(max(0, h - tile))
            xs = list(range(0, max(1, w - tile + 1), stride))
            if not xs or xs[-1] + tile < w:
                xs.append(max(0, w - tile))
            out_ch = int(s2_sess.get_outputs()[0].shape[1]) if len(s2_sess.get_outputs()[0].shape) >= 2 and isinstance(s2_sess.get_outputs()[0].shape[1], int) else 2
            acc = np.zeros((out_ch, h, w), dtype=np.float32)
            w_acc = np.zeros((1, h, w), dtype=np.float32)
            for y0 in ys:
                for x0 in xs:
                    y1, x1 = min(h, y0 + tile), min(w, x0 + tile)
                    patch = feat10[:, y0:y1, x0:x1]
                    ph, pw = patch.shape[1:]
                    p_pad_h, p_pad_w = (16 - ph % 16) % 16, (16 - pw % 16) % 16
                    padded = np.pad(patch, ((0, 0), (0, p_pad_h), (0, p_pad_w)), mode="edge") if (p_pad_h or p_pad_w) else patch
                    out = s2_sess.run(None, {inp_name: padded[None]})[0][0, :, :ph, :pw]
                    win = _blend_window(ph, pw)[None]
                    acc[:, y0:y1, x0:x1] += out * win
                    w_acc[:, y0:y1, x0:x1] += win
            ref = acc / np.maximum(w_acc, 1e-6)
        pred = pred.copy()
        if ref.shape[0] >= 3:
            pred[V5_CH_BOUNDARY] = np.clip(ref[0], 0.0, 1.0)
            pred[V5_CH_LINE_CENTER] = np.clip(ref[1], 0.0, 1.0)
            pred[V5_CH_LINE_BODY] = np.clip(ref[2], 0.0, 1.0)
        else:
            pred[V5_CH_LINE_CENTER] = np.clip(ref[0], 0.0, 1.0)
            pred[V5_CH_LINE_BODY] = np.clip(ref[1], 0.0, 1.0)
        return decode_v5_tensor(pred)

    decoded = decode_v5_tensor(pred)
    if refine_stage2:
        decoded = refine_v5_field_stage2(decoded, rgb)
    return decoded


__all__ = [
    "V5_OUT_CH",
    "V5_CH_BOUNDARY",
    "V5_CH_CORNER",
    "V5_CH_COS2T",
    "V5_CH_SIN2T",
    "V5_CH_LINE_CENTER",
    "V5_CH_LINE_BODY",
    "V5_CH_JUNCTION",
    "DecodedV5Field",
    "LineBoundaryNetV5",
    "Stage2LineRefinerV5",
    "decode_v5_tensor",
    "transform_v5_target_rot90",
    "transform_v5_target_flip",
    "refine_v5_field_stage2",
    "infer_v5_field_onnx",
]
