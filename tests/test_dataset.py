import os, sys, tempfile, unittest
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from test_data_validation import make_file
from src import data_validation
from src.dataset import LineDataset, collate_numpy, encode_label, load_manifest


class StubTok:
    """STUB: ids = [0 (bos)] + char codes + [2 (eos)]."""
    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": [0] + [ord(c) for c in text] + [2]}


class T(unittest.TestCase):
    def setUp(self):
        d = tempfile.mkdtemp(); os.makedirs(os.path.join(d, "ink"))
        make_file(os.path.join(d, "ink", "a.inkml"), "id_0001", ["một dòng", "hai"])
        lst = os.path.join(d, "t.txt")
        with open(lst, "w", encoding="utf-8") as f:
            f.write("a.inkml")
        v = os.path.join(d, "v")
        data_validation.main(["--ink_dir", os.path.join(d, "ink"), "--split", f"train={lst}",
                              "--out_dir", v, "--render_samples", "0"])
        self.rows = load_manifest(os.path.join(v, "manifest.csv"), "train")
        self.ink = os.path.join(d, "ink")

    def test_item_shapes_and_values(self):
        ds = LineDataset(self.rows, self.ink, StubTok(), canvas=(96, 1536))
        it = ds[0]
        self.assertEqual(it["pixel_values"].shape, (3, 96, 1536))
        self.assertEqual(it["pixel_values"].dtype, np.float32)
        self.assertGreaterEqual(it["pixel_values"].min(), -1.0 - 1e-6)
        self.assertLessEqual(it["pixel_values"].max(), 1.0 + 1e-6)
        self.assertAlmostEqual(float(it["pixel_values"][0, 0, -1]), 1.0, places=5)  # white -> +1
        self.assertEqual(it["labels"].shape, (160,))
        n = len(it["text"]) + 2
        self.assertEqual(it["labels"][0], 0); self.assertEqual(it["labels"][n - 1], 2)
        self.assertTrue((it["labels"][n:] == -100).all())

    def test_deterministic_and_batch(self):
        ds = LineDataset(self.rows, self.ink, StubTok())
        a, b = ds[0], ds[0]
        self.assertTrue(np.array_equal(a["pixel_values"], b["pixel_values"]))
        batch = collate_numpy([ds[0], ds[1]])
        self.assertEqual(batch["pixel_values"].shape, (2, 3, 96, 1536))
        self.assertEqual(batch["labels"].shape, (2, 160))

    def test_hooks_are_applied(self):
        base = LineDataset(self.rows, self.ink, StubTok())[0]["pixel_values"]
        one = LineDataset(self.rows, self.ink, StubTok(), stroke_transform=lambda s: s[:1])[0]["pixel_values"]
        self.assertLess((one < 0).sum(), (base < 0).sum())            # fewer strokes -> less ink
        flipped = LineDataset(self.rows, self.ink, StubTok(), image_transform=lambda im: im.point(lambda p: 255 - p))[0]["pixel_values"]
        self.assertAlmostEqual(float(flipped[0, 0, -1]), -1.0, places=5)

    def test_label_too_long_raises_not_truncates(self):
        with self.assertRaises(ValueError):
            encode_label(StubTok(), "x" * 200, max_len=160)

    def test_missing_file_is_reported(self):
        bad = [dict(self.rows[0], file="nope")]
        with self.assertRaises(FileNotFoundError):
            LineDataset(bad, self.ink, StubTok())


if __name__ == "__main__":
    unittest.main()
