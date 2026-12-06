"""Exact Bézier stitching for planar faces (`core.bezier_stitch`).

Shapely is used ONLY for topology (noding + polygonize). Every face ring is rebuilt by
cutting the ORIGINAL compiled Bézier curves at the noded split points (exact de Casteljau
sub-segments) and concatenating them -- there is NO re-fitting, so the cavity rings follow
the traced ONNX ridges exactly.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial import cKDTree

from .bezier import BezierPath, BezierSegment, chord_lengths, eval_cubic


def _key(xy) -> tuple[int, int]:
    return (int(round(float(xy[0]) * 1e6)), int(round(float(xy[1]) * 1e6)))


def sample_path_with_param(bp: BezierPath, step: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Sample `bp` and return `(pts, u)` where `u = seg_index + t` (global curve parameter)."""
    if not bp.segments:
        return bp.start[None, :].copy(), np.zeros(1)
    pts = [bp.start.astype(float).copy()[None, :]]
    us = [np.zeros(1)]
    for i, seg in enumerate(bp.segments):
        if seg.kind == "L":
            dist = float(np.hypot(*(seg.ctrl[1] - seg.ctrl[0])))
            n = max(1, int(math.ceil(dist / step)))
            ts = np.linspace(1.0 / n, 1.0, n)
            p = seg.ctrl[0][None, :] * (1.0 - ts[:, None]) + seg.ctrl[1][None, :] * ts[:, None]
        else:
            arc = float(chord_lengths(eval_cubic(seg.ctrl, np.linspace(0.0, 1.0, 17)))[-1])
            n = max(2, int(math.ceil(arc / step)))
            ts = np.linspace(1.0 / n, 1.0, n)
            p = eval_cubic(seg.ctrl, ts)
        pts.append(p)
        us.append(i + ts)
    P = np.vstack(pts)
    U = np.concatenate(us)
    if bp.closed and not np.allclose(P[0], P[-1], atol=1e-6):
        P = np.vstack([P, P[:1]])
        U = np.concatenate([U, [float(len(bp.segments))]])
    return P, U


def _split_cubic(c: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray]:
    p01 = c[0] + t * (c[1] - c[0])
    p12 = c[1] + t * (c[2] - c[1])
    p23 = c[2] + t * (c[3] - c[2])
    a = p01 + t * (p12 - p01)
    b = p12 + t * (p23 - p12)
    m = a + t * (b - a)
    return np.array([c[0], p01, a, m]), np.array([m, b, p23, c[3]])


def _sub_segment(seg: BezierSegment, t0: float, t1: float) -> BezierSegment:
    c = seg.ctrl
    if seg.kind == "L":
        return BezierSegment("L", np.array([c[0] + t0 * (c[1] - c[0]), c[0] + t1 * (c[1] - c[0])]))
    left, _ = _split_cubic(c, t1) if t1 < 1.0 - 1e-12 else (c.copy(), None)
    if t0 <= 1e-12:
        return BezierSegment("C", left)
    _, right = _split_cubic(left, t0 / t1)
    return BezierSegment("C", right)


def _extract(bp: BezierPath, ua: float, ub: float) -> list[BezierSegment]:
    """Exact sub-path for `ua < ub` (no wrap)."""
    out: list[BezierSegment] = []
    n = len(bp.segments)
    i0 = max(0, int(math.floor(ua)))
    i1 = min(n - 1, int(math.ceil(ub)) - 1)
    for i in range(i0, i1 + 1):
        t0 = max(0.0, ua - i)
        t1 = min(1.0, ub - i)
        if t1 - t0 <= 1e-9:
            continue
        out.append(_sub_segment(bp.segments[i], t0, t1))
    return out


def _reverse_segs(segs: list[BezierSegment]) -> list[BezierSegment]:
    return [BezierSegment(s.kind, s.ctrl[::-1].copy()) for s in reversed(segs)]


class BezierStitcher:
    """Maps shapely noded pieces back onto exact Bézier sub-paths and stitches face rings."""

    def __init__(self, paths: list[BezierPath], samples: list[tuple[np.ndarray, np.ndarray]], pieces: list):
        self.paths = paths
        self.samples = samples
        owner, idx, allp = [], [], []
        for pi, (P, _) in enumerate(samples):
            allp.append(P)
            owner.append(np.full(len(P), pi, dtype=np.int32))
            idx.append(np.arange(len(P), dtype=np.int32))
        self._all = np.vstack(allp)
        self._own = np.concatenate(owner)
        self._idx = np.concatenate(idx)
        self._tree = cKDTree(self._all)

        self.pieces = pieces
        self.node_keys: set[tuple[int, int]] = set()
        self._fwd: dict[tuple, int] = {}
        self._rev: dict[tuple, int] = {}
        self._cache: dict[int, list[BezierSegment] | None] = {}
        for k, ls in enumerate(pieces):
            c = list(ls.coords)
            if len(c) < 2:
                continue
            k0, k1 = _key(c[0]), _key(c[-1])
            self.node_keys.add(k0)
            self.node_keys.add(k1)
            self._fwd.setdefault((k0, k1, _key(c[1])), k)
            self._rev.setdefault((k1, k0, _key(c[-2])), k)
        self.fallback_rings = 0

    # --- projection of a point onto its owning curve -> global param u ---
    def _project_u(self, pi: int, q: np.ndarray) -> float:
        P, U = self.samples[pi]
        j = int(np.argmin(np.einsum("ij,ij->i", P - q, P - q)))
        best_d, best_u = 1e18, float(U[j])
        for a in (j - 1, j):
            b = a + 1
            if a < 0 or b >= len(P):
                continue
            ab = P[b] - P[a]
            L2 = float(ab @ ab)
            t = 0.0 if L2 < 1e-18 else float(np.clip((q - P[a]) @ ab / L2, 0.0, 1.0))
            d = float(np.sum((P[a] + t * ab - q) ** 2))
            if d < best_d:
                best_d, best_u = d, float(U[a] + t * (U[b] - U[a]))
        return best_u

    def piece_segments(self, k: int) -> list[BezierSegment] | None:
        if k in self._cache:
            return self._cache[k]
        c = np.asarray(self.pieces[k].coords, dtype=float)
        mid = c[len(c) // 2] if len(c) >= 3 else 0.5 * (c[0] + c[-1])
        _, gi = self._tree.query(mid, k=1)
        pi = int(self._own[gi])
        bp = self.paths[pi]
        n = float(len(bp.segments))
        ua = self._project_u(pi, c[0])
        ub = self._project_u(pi, c[-1])
        um = self._project_u(pi, mid)
        segs: list[BezierSegment]
        is_loop_piece = np.allclose(c[0], c[-1], atol=1e-6)
        if bp.closed and n > 0:
            if is_loop_piece:
                segs = _extract(bp, ua, n) + _extract(bp, 0.0, ua)
                # orient like the piece
                if len(c) >= 3:
                    um2 = self._project_u(pi, c[1])
                    if ((um2 - ua) % n) > n * 0.5:
                        segs = _reverse_segs(segs)
            else:
                f = (ub - ua) % n
                mf = (um - ua) % n
                if mf <= f:
                    segs = (_extract(bp, ua, ua + f) if ua + f <= n
                            else _extract(bp, ua, n) + _extract(bp, 0.0, ua + f - n))
                else:
                    r = (ua - ub) % n
                    segs = (_extract(bp, ub, ub + r) if ub + r <= n
                            else _extract(bp, ub, n) + _extract(bp, 0.0, ub + r - n))
                    segs = _reverse_segs(segs)
        else:
            segs = _extract(bp, ua, ub) if ua <= ub else _reverse_segs(_extract(bp, ub, ua))
        if segs:
            # pin exact piece endpoints (intersection points lie on the curve to < 0.01 px)
            segs[0].ctrl[0] = c[0].copy()
            segs[-1].ctrl[-1] = c[-1].copy()
        self._cache[k] = segs if segs else None
        return self._cache[k]

    def lookup_piece(self, coords: np.ndarray) -> tuple[int, bool] | None:
        k0, k1 = _key(coords[0]), _key(coords[-1])
        k = self._fwd.get((k0, k1, _key(coords[1])))
        if k is not None:
            return k, False
        k = self._rev.get((k0, k1, _key(coords[1])))
        if k is not None:
            return k, True
        return None

    def open_path(self, coords) -> BezierPath | None:
        c = np.asarray(coords, dtype=float)
        hit = self.lookup_piece(c)
        if hit is None:
            return None
        segs = self.piece_segments(hit[0])
        if not segs:
            return None
        segs = _reverse_segs(segs) if hit[1] else [BezierSegment(s.kind, s.ctrl.copy()) for s in segs]
        return BezierPath(start=segs[0].ctrl[0].copy(), segments=segs, closed=False)

    def stitch_ring(self, ring_coords) -> BezierPath | None:
        c = np.asarray(ring_coords, dtype=float)
        if len(c) >= 2 and np.allclose(c[0], c[-1], atol=1e-9):
            c = c[:-1]
        n = len(c)
        if n < 2:
            return None
        node_idx = [i for i in range(n) if _key(c[i]) in self.node_keys]
        if not node_idx:
            return None
        s = node_idx[0]
        c = np.vstack([c[s:], c[:s]])
        node_idx = [(i - s) % n for i in node_idx]
        node_idx.sort()
        node_idx.append(n)
        cc = np.vstack([c, c[:1]])
        segs_all: list[BezierSegment] = []
        for a, b in zip(node_idx[:-1], node_idx[1:]):
            chunk = cc[a:b + 1]
            if len(chunk) < 2:
                continue
            hit = self.lookup_piece(chunk)
            if hit is None:
                return None
            ps = self.piece_segments(hit[0])
            if not ps:
                continue
            ps = _reverse_segs(ps) if hit[1] else [BezierSegment(q.kind, q.ctrl.copy()) for q in ps]
            if segs_all:
                ps[0].ctrl[0] = segs_all[-1].ctrl[-1].copy()
            segs_all.extend(ps)
        if not segs_all:
            return None
        segs_all[-1].ctrl[-1] = segs_all[0].ctrl[0].copy()
        return BezierPath(start=segs_all[0].ctrl[0].copy(), segments=segs_all, closed=True)


__all__ = ["BezierStitcher", "sample_path_with_param"]
