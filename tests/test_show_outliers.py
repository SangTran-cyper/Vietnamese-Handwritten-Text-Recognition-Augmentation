import os, sys, tempfile, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from test_data_validation import make_file
from src import data_validation, show_outliers


class T(unittest.TestCase):
    def test_outliers_render(self):
        d = tempfile.mkdtemp(); os.makedirs(os.path.join(d, "ink"))
        make_file(os.path.join(d, "ink", "a.inkml"), "id_0001", ["một", "hai ba"])
        lst = os.path.join(d, "train.txt")
        with open(lst, "w", encoding="utf-8") as f:
            f.write("a.inkml")
        out = os.path.join(d, "out")
        data_validation.main(["--ink_dir", os.path.join(d, "ink"), "--split", f"train={lst}",
                              "--out_dir", out, "--render_samples", "0"])
        code = show_outliers.main(["--ink_dir", os.path.join(d, "ink"),
                                   "--manifest", os.path.join(out, "manifest.csv"),
                                   "--by", "n_chars", "--top", "2", "--out_dir", os.path.join(d, "o")])
        self.assertEqual(code, 0)
        self.assertTrue(os.path.exists(os.path.join(d, "o", "outliers.html")))
        self.assertTrue(os.path.exists(os.path.join(d, "o", "outlier_01.png")))


if __name__ == "__main__":
    unittest.main()
