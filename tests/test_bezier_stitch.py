"""Unit tests for exact Bézier face stitching (`core.bezier_stitch`)."""
import unittest

import numpy as np
from scipy.spatial import cKDTree
from shapely import MultiLineString, node as shapely_node
from shapely.geometry import LineString
from shapely.ops import polygonize

from core.bezier import BezierPath, BezierSegment, circle_to_four_cubics, eval_cubic
from core.bezier_stitch import BezierStitcher, _sub_segment, sample_path_with_param


def _dense(bp: BezierPath) -> np.ndarray:
    # NOTE: `BezierPath.sample` clamps step >= 0.05 px; use the unclamped parametric sampler for a fine reference
    return sample_path_with_param(bp, step=0.005)[0]


class BezierStitchTests(unittest.TestCase):
    def test_sub_segment_is_exact(self):
        c = np.array([[0.0, 0.0], [10.0, 25.0], [30.0, -10.0], [40.0, 5.0]])
        sub = _sub_segment(BezierSegment("C", c), 0.2, 0.7)
        u = np.linspace(0.0, 1.0, 50)
        np.testing.assert_allclose(eval_cubic(sub.ctrl, u), eval_cubic(c, 0.2 + 0.5 * u), atol=1e-9)

    def test_rings_lie_exactly_on_source_curves(self):
        # closed circle crossed by a straight chord and a cubic -> several faces incl. seam-wrapping ones
        circ = circle_to_four_cubics(50.0, 50.0, 30.0)
        circle_bp = BezierPath(circ[0][0], [BezierSegment("C", q) for q in circ], True)
        line_bp = BezierPath(np.array([5.0, 40.0]), [BezierSegment("L", np.array([[5.0, 40.0], [95.0, 60.0]]))], False)
        cub_bp = BezierPath(np.array([50.0, 5.0]),
                            [BezierSegment("C", np.array([[50.0, 5.0], [80.0, 40.0], [20.0, 60.0], [55.0, 95.0]]))], False)
        paths = [circle_bp, line_bp, cub_bp]
        samples = [sample_path_with_param(p, 0.5) for p in paths]
        noded = shapely_node(MultiLineString([LineString(s[0]) for s in samples]))
        st = BezierStitcher(paths, samples, list(noded.geoms))
        faces = list(polygonize(noded))
        self.assertGreaterEqual(len(faces), 4)
        ref = cKDTree(np.vstack([_dense(p) for p in paths]))
        for f in faces:
            bp = st.stitch_ring(f.exterior.coords)
            self.assertIsNotNone(bp)
            self.assertTrue(bp.closed)
            pts = bp.sample(step=0.25)
            d, _ = ref.query(pts, k=1)
            self.assertLess(float(d.max()), 0.02, "stitched ring must follow the original Bézier curves")
            # consecutive segments are C0-continuous
            for a, b in zip(bp.segments[:-1], bp.segments[1:]):
                np.testing.assert_allclose(a.ctrl[-1], b.ctrl[0], atol=1e-9)
            np.testing.assert_allclose(bp.segments[-1].ctrl[-1], bp.segments[0].ctrl[0], atol=1e-9)


if __name__ == "__main__":
    unittest.main()
