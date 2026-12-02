import os, sys, tempfile, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.preprocessing import parse_inkml, render_line, InkmlError
import numpy as np

FIX = os.path.join(os.path.dirname(__file__), "fixtures", "sample_line.inkml")


def _read():
    with open(FIX, encoding="utf-8") as f:
        return f.read()


class T(unittest.TestCase):
    def test_parse(self):
        r = parse_inkml(FIX)
        self.assertEqual(r.writer_id, "id_0003")
        self.assertEqual(r.text, "Bản chất của thành công")
        self.assertEqual(r.gt_file, "BCCTC")
        self.assertEqual(len(r.strokes), 6)
        self.assertTrue(r.text_is_nfc)

    def test_dedupe(self):
        r = parse_inkml(FIX)
        for s in r.strokes:
            for a, b in zip(s, s[1:]):
                self.assertNotEqual(a, b)

    def test_render(self):
        img = render_line(parse_inkml(FIX).strokes)
        a = np.array(img)
        self.assertGreater((a < 128).sum(), 100)       # not blank
        self.assertGreater(img.size[0], img.size[1])   # a line is wider than tall

    def test_missing_writer(self):
        s = _read().replace("<Writer_ID>id_0003</Writer_ID>", "")
        with tempfile.NamedTemporaryFile("w", suffix=".inkml", delete=False, encoding="utf-8") as f:
            f.write(s)
        with self.assertRaises(InkmlError):
            parse_inkml(f.name)

    def test_empty_truth(self):
        s = _read().replace("Bản chất của thành công", "  ")
        with tempfile.NamedTemporaryFile("w", suffix=".inkml", delete=False, encoding="utf-8") as f:
            f.write(s)
        with self.assertRaises(InkmlError):
            parse_inkml(f.name)


if __name__ == "__main__":
    unittest.main()
