import json, os, re, sys, tempfile, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.data_validation import main
from src.preprocessing import parse_inkml_lines

FIX = os.path.join(os.path.dirname(__file__), "fixtures", "sample_line.inkml")


def make_file(path, writer, truths):
    """SYNTHETIC multi-line file built from the real fixture (for tests only)."""
    with open(FIX, encoding="utf-8") as f:
        s = f.read()
    s = s.replace("id_0003", writer)
    m = re.search(r"  <traceGroup.*?</traceGroup>\n", s, re.S)
    block = m.group(0)
    groups = ""
    for i, t in enumerate(truths):
        groups += block.replace("tg_0_0", f"tg_0_{i}").replace("Bản chất của thành công", t)
    with open(path, "w", encoding="utf-8") as f:
        f.write(s.replace(block, groups))


class T(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        os.makedirs(os.path.join(self.d, "ink"))

    def run_main(self, files, splits):
        for name, w, truths in files:
            make_file(os.path.join(self.d, "ink", name + ".inkml"), w, truths)
        args = ["--ink_dir", os.path.join(self.d, "ink"), "--out_dir", os.path.join(self.d, "out"),
                "--render_samples", "2", "--split"]
        for sp, names in splits.items():
            p = os.path.join(self.d, sp + ".txt")
            with open(p, "w", encoding="utf-8") as f:
                f.write("\n".join(n + ".inkml" for n in names))
            args.append(f"{sp}={p}")
        return main(args)

    def test_multi_line_ok(self):
        code = self.run_main([("a", "id_0001", ["Một dòng", "Hai dòng nữa"]),
                              ("b", "id_0002", ["Dòng khác"])],
                             {"train": ["a"], "test": ["b"]})
        self.assertEqual(code, 0)
        with open(os.path.join(self.d, "out", "summary.json"), encoding="utf-8") as f:
            s = json.load(f)
        self.assertEqual(s["per_split"]["train"]["lines"], 2)
        self.assertEqual(s["per_split"]["test"]["writers"], 1)
        self.assertTrue(os.path.exists(os.path.join(self.d, "out", "samples.html")))

    def test_writer_leak_detected(self):
        code = self.run_main([("a", "id_0001", ["x y"]), ("b", "id_0001", ["z"])],
                             {"train": ["a"], "test": ["b"]})
        self.assertEqual(code, 1)

    def test_unassigned_and_empty_label_reported(self):
        code = self.run_main([("a", "id_0001", ["ok", "  "]), ("c", "id_0003", ["q"])],
                             {"train": ["a"]})
        self.assertEqual(code, 1)
        with open(os.path.join(self.d, "out", "issues.csv"), encoding="utf-8-sig") as f:
            txt = f.read()
        self.assertIn("empty_or_missing_truth", txt)
        self.assertIn("not in any split list", txt)

    def test_parse_lines_count(self):
        make_file(os.path.join(self.d, "m.inkml"), "id_0009", ["a", "b", "c"])
        lines, issues = parse_inkml_lines(os.path.join(self.d, "m.inkml"))
        self.assertEqual((len(lines), issues), (3, []))
        self.assertEqual({l.writer_id for l in lines}, {"id_0009"})


if __name__ == "__main__":
    unittest.main()
