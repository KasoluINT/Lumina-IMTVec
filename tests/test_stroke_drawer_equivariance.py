"""Verify SO(2) egocentric crop equivariance, differentiable SDF splatting, and StrokeDrawerNet forward shapes."""
from __future__ import annotations

import math
import unittest

import numpy as np
import torch

from core.v4_schema import V4_OUT_CH, build_v4_target_from_samples
from stroke_drawer.local_frame import (
    PATCH_H,
    PATCH_W,
    crop_egocentric_patches_torch,
    eval_cubic_bezier_torch,
    fit_cubic_bezier_to_polyline,
    local_to_world,
    soft_render_bezier_stroke_local,
    world_to_local,
)
from stroke_drawer.model import IN_PATCH_CH, StrokeDrawerNet


class TestStrokeDrawerEquivariance(unittest.TestCase):
    def test_so2_crop_rotation_equivariance(self) -> None:
        """Rotating a synthetic line + V4 field by arbitrary angle alpha and cropping along alpha
        must produce an identical egocentric patch (bin 0 peak, dx/dy rotated, kx/ky rotated)."""
        H, W = 128, 128
        cx, cy = 64.0, 64.0

        def make_field(angle_rad: float):
            ts = np.linspace(-40.0, 40.0, 320)
            ca, sa = math.cos(angle_rad), math.sin(angle_rad)
            # Slight gentle arc curving toward local +v
            u = ts
            v = 0.004 * (u ** 2)
            du = np.ones_like(u)
            dv = 0.008 * u
            nrm = np.hypot(du, dv)
            tx_l, ty_l = du / nrm, dv / nrm
            pts = np.column_stack([cx + u * ca - v * sa, cy + u * sa + v * ca])
            tans = np.column_stack([tx_l * ca - ty_l * sa, tx_l * sa + ty_l * ca])
            # Curvature vector in local is ~(0, 0.008)
            kx_l = np.zeros_like(u)
            ky_l = np.full_like(u, 0.008)
            kvec = np.column_stack([kx_l * ca - ky_l * sa, kx_l * sa + ky_l * ca])
            fg = np.zeros((H, W), dtype=np.float32)
            v4 = build_v4_target_from_samples(
                H,
                W,
                fg,
                [{"pts": pts, "tans": tans, "kvec": kvec, "is_ink": np.ones(len(pts), dtype=bool)}],
                [],
                [],
                [],
                has_analytic_geo=True,
                ink_cov=fg,
                medial_pts=pts,
                medial_hw=np.full(len(pts), 1.5, dtype=np.float32),
                has_ink_sup=True,
            )
            rgb = np.zeros((3, H, W), dtype=np.float32)
            feat = np.concatenate([v4, rgb], axis=0)
            return torch.from_numpy(feat).unsqueeze(0)

        f0 = make_field(0.0)
        alpha = 0.67  # ~38.4 deg arbitrary angle
        fa = make_field(alpha)

        pos = torch.tensor([[cx, cy]], dtype=torch.float32)
        c_drawn = torch.zeros((1, 1, H, W), dtype=torch.float32)
        pen_rgb = torch.zeros((1, 3), dtype=torch.float32)

        p0 = crop_egocentric_patches_torch(f0, pos, torch.tensor([0.0]), pen_rgb, c_drawn)
        pa = crop_egocentric_patches_torch(fa, pos, torch.tensor([alpha]), pen_rgb, c_drawn)

        self.assertEqual(p0.shape, (1, IN_PATCH_CH, PATCH_H, PATCH_W))
        # Check ridge_0..7 alignment (bin 0 is parallel to pen heading!)
        ridge_diff = torch.abs(p0[0, 9:17] - pa[0, 9:17]).mean().item()
        cos2_diff = torch.abs(p0[0, 6:8] - pa[0, 6:8]).mean().item()
        kxy_diff = torch.abs(p0[0, 17:19] - pa[0, 17:19]).mean().item()
        self.assertLess(ridge_diff, 0.04, f"ridge equivariance diff too high: {ridge_diff}")
        self.assertLess(cos2_diff, 0.05, f"cos2t/sin2t equivariance diff too high: {cos2_diff}")
        self.assertLess(kxy_diff, 0.05, f"curvature equivariance diff too high: {kxy_diff}")

        # Bin 0 along pen axis (v=0 -> row 15..16, u ahead -> col 12..30) should strongly dominate bin 4 (orthogonal)
        bin0_center = float(pa[0, 9, 15:17, 10:25].mean().item())
        bin4_center = float(pa[0, 13, 15:17, 10:25].mean().item())
        self.assertGreater(bin0_center, 0.55)
        self.assertLess(bin4_center, 0.08)

    def test_world_local_roundtrip_and_bezier_fit(self) -> None:
        pos = torch.tensor([[42.3, 91.7], [12.0, 33.0]], dtype=torch.float32)
        hd = torch.tensor([1.15, -2.3], dtype=torch.float32)
        loc = torch.tensor([[[0.0, 0.0], [3.5, 0.2], [7.2, -1.1], [11.4, -2.0]]], dtype=torch.float32).expand(2, -1, -1)
        w = local_to_world(loc, pos, hd)
        loc2 = world_to_local(w, pos, hd)
        self.assertLess(torch.abs(loc - loc2).max().item(), 1e-4)

        ts = np.linspace(0.0, 1.0, 30)
        ctrl_true = np.array([[0.0, 0.0], [4.0, 0.5], [9.0, 2.8], [13.0, 4.0]], dtype=np.float64)
        from stroke_drawer.local_frame import eval_cubic_bezier_np
        pts = eval_cubic_bezier_np(ctrl_true, ts)
        ctrl_fit = fit_cubic_bezier_to_polyline(pts)
        pts_fit = eval_cubic_bezier_np(ctrl_fit, np.linspace(0.0, 1.0, 600))
        d_geom = np.min(np.linalg.norm(pts[:, None, :] - pts_fit[None, :, :], axis=-1), axis=1).max()
        self.assertLess(d_geom, 0.02)

    def test_model_and_soft_render_forward_backward(self) -> None:
        net = StrokeDrawerNet()
        B = 4
        patch = torch.randn(B, IN_PATCH_CH, PATCH_H, PATCH_W)
        state = torch.rand(B, 4)
        hx = net.init_hidden(B, patch.device)
        pred = net(patch, state, hx)
        self.assertEqual(pred.ctrl_local.shape, (B, 4, 2))
        self.assertEqual(pred.radii_3.shape, (B, 3))
        self.assertEqual(pred.next_hx.shape, (B, 256))

        cov = soft_render_bezier_stroke_local(pred.ctrl_local, pred.radii_3)
        self.assertEqual(cov.shape, (B, 1, PATCH_H, PATCH_W))
        loss = cov.mean() + pred.ctrl_local.pow(2).mean() + pred.stop_logit.pow(2).mean()
        loss.backward()


if __name__ == "__main__":
    unittest.main()
