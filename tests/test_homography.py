import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import v2_calib as V  # noqa: E402


class HomographyTest(unittest.TestCase):
    def test_round_trip(self):
        width_mm, height_mm = 200.0, 150.0
        # A projective mapping from plane mm to simulated image pixels.
        h_true = np.array([
            [0.90, 0.05, 120.0],
            [-0.04, 0.80, 90.0],
            [0.0002, 0.0003, 1.0],
        ])

        def project(p):
            q = h_true @ np.array([p[0], p[1], 1.0])
            return (q[0] / q[2], q[1] / q[2])

        plane_corners = [(0.0, 0.0), (width_mm, 0.0),
                         (width_mm, height_mm), (0.0, height_mm)]
        image_corners = [project(p) for p in plane_corners]

        h = V.build_homography(image_corners, width_mm, height_mm)

        for expected, pixel in zip(plane_corners, image_corners):
            got = V.px_to_mm(h, pixel[0], pixel[1])
            self.assertAlmostEqual(got[0], expected[0], places=4)
            self.assertAlmostEqual(got[1], expected[1], places=4)

        center_px = project((width_mm / 2.0, height_mm / 2.0))
        center_mm = V.px_to_mm(h, center_px[0], center_px[1])
        self.assertAlmostEqual(center_mm[0], width_mm / 2.0, places=4)
        self.assertAlmostEqual(center_mm[1], height_mm / 2.0, places=4)


if __name__ == "__main__":
    unittest.main()
