import os, sys, tempfile, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from test_data_validation import make_file
from src import data_validation, stray_strokes
from src.preprocessing import parse_inkml

FIX = os.path.join(os.path.dirname(__file__), "fixtures", "sample_line.inkml")


class T(unittest.TestCase):
    def test_flags(self):
        st = parse_inkml(FIX).strokes
        self.assertFalse(any(stray_strokes.find_isolated_small_strokes(st)))
        far = st + [[(3000.0, 4000.0), (3010.0, 4020.0)]]   # tiny stroke far below the text
        fl = stray_strokes.find_isolated_small_strokes(far)
        self.assertEqual(fl, [False] * len(st) + [True])

    def test_main_runs(self):
        d = tempfile.mkdtemp(); os.makedirs(os.path.join(d, "ink"))
        make_file(os.path.join(d, "ink", "a.inkml"), "id_0001", ["một", "hai"])
        lst = os.path.join(d, "t.txt")
        with open(lst, "w", encoding="utf-8") as f:
            f.write("a.inkml")
        out = os.path.join(d, "v")
        data_validation.main(["--ink_dir", os.path.join(d, "ink"), "--split", f"train={lst}",
                              "--out_dir", out, "--render_samples", "0"])
        self.assertEqual(stray_strokes.main(["--ink_dir", os.path.join(d, "ink"),
                         "--manifest", os.path.join(out, "manifest.csv"), "--out_dir", os.path.join(d, "s")]), 0)
        self.assertTrue(os.path.exists(os.path.join(d, "s", "summary.json")))


if __name__ == "__main__":
    unittest.main()
