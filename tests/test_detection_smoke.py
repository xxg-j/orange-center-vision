import os
import sys
import unittest

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import orange_center as oc  # noqa: E402


class DetectionSmokeTest(unittest.TestCase):
    def test_example_center(self):
        path = os.path.join(ROOT, "examples", "orange.jpg")
        rgb = np.asarray(Image.open(path).convert("RGB"))
        result = oc.detect_orange_center(rgb)
        self.assertIsNotNone(result, "expected the example orange to be detected")

        (cx, cy), _ = oc.pick_center(result)
        # Center of the example photo is near the fruit's navel.
        self.assertLess(abs(cx - 391.0), 12.0)
        self.assertLess(abs(cy - 246.0), 12.0)


if __name__ == "__main__":
    unittest.main()
