import os, sys, unittest
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.preprocessing import parse_inkml, render_canvas

FIX = os.path.join(os.path.dirname(__file__), "fixtures", "sample_line.inkml")


class T(unittest.TestCase):
    def setUp(self):
        self.st = parse_inkml(FIX).strokes

    def test_shape_and_background(self):
        for h, w in [(96, 1536), (128, 1024), (192, 1536)]:
            a = np.array(render_canvas(self.st, h, w))
            self.assertEqual(a.shape, (h, w))
            self.assertEqual(a[0, -1], 255)          # right-bottom corner stays white
            self.assertGreater((a < 128).sum(), 50)  # ink present

    def test_left_aligned_and_within_canvas(self):
        a = np.array(render_canvas(self.st, 96, 1536, margin=4))
        cols = np.where((a < 200).any(axis=0))[0]; rows = np.where((a < 200).any(axis=1))[0]
        self.assertLessEqual(cols.min(), 4 + 4)
        self.assertGreaterEqual(rows.min(), 0); self.assertLess(rows.max(), 96)

    def test_aspect_preserved(self):
        xs = [p[0] for s in self.st for p in s]; ys = [p[1] for s in self.st for p in s]
        want = (max(xs) - min(xs)) / (max(ys) - min(ys))
        a = np.array(render_canvas(self.st, 128, 1536, line_width=1))
        cols = np.where((a < 200).any(axis=0))[0]; rows = np.where((a < 200).any(axis=1))[0]
        got = (cols.max() - cols.min()) / (rows.max() - rows.min())
        self.assertLess(abs(got - want) / want, 0.15)

    def test_single_point_stroke_does_not_crash(self):
        self.assertEqual(render_canvas([[(5.0, 5.0)]], 96, 256).size, (256, 96))


if __name__ == "__main__":
    unittest.main()
