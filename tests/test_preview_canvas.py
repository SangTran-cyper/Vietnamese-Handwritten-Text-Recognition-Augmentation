import os, sys, tempfile, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from test_data_validation import make_file
from src import data_validation, preview_canvas


class T(unittest.TestCase):
    def test_runs(self):
        d = tempfile.mkdtemp(); os.makedirs(os.path.join(d, "ink"))
        make_file(os.path.join(d, "ink", "a.inkml"), "id_0001", ["một", "hai", "ba bốn"])
        lst = os.path.join(d, "t.txt")
        with open(lst, "w", encoding="utf-8") as f:
            f.write("a.inkml")
        v = os.path.join(d, "v")
        data_validation.main(["--ink_dir", os.path.join(d, "ink"), "--split", f"train={lst}",
                              "--out_dir", v, "--render_samples", "0"])
        self.assertEqual(preview_canvas.main(["--ink_dir", os.path.join(d, "ink"),
                         "--manifest", os.path.join(v, "manifest.csv"), "--out_dir", os.path.join(d, "p"),
                         "--sizes", "96x1536", "128x1024"]), 0)
        self.assertTrue(os.path.exists(os.path.join(d, "p", "canvas_preview.html")))
        self.assertTrue(os.path.exists(os.path.join(d, "p", "line00_96x1536.png")))


if __name__ == "__main__":
    unittest.main()
