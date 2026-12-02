import csv, json, os, random, sys, tempfile, unittest, zipfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src import aggregate as ag


def make_run(root, name, aug, fraction, seed, writer_edits, status="completed", chars=100):
    """writer_edits: {writer_id: char_edits}; every writer has `chars` reference characters."""
    d = os.path.join(root, "kltn", "outputs", "runs", name)
    os.makedirs(os.path.join(d, "error_analysis"))
    with open(os.path.join(d, "config.json"), "w") as f:
        json.dump(dict(aug=aug, fraction=fraction, seed=seed, canvas="96x1536"), f)
    with open(os.path.join(d, "log.jsonl"), "w") as f:
        f.write(json.dumps(dict(epoch=0, val_cer_micro=0.2, val_cer_novel=0.3)) + "\n")
        f.write(json.dumps(dict(epoch=1, val_cer_micro=0.1, val_cer_novel=0.15)) + "\n")
    if status != "completed":
        return d
    with open(os.path.join(d, "status.json"), "w") as f:
        json.dump(dict(status="completed", sec_total=10.0), f)
    e = sum(writer_edits.values()); c = chars * len(writer_edits)
    m = lambda x: dict(cer_micro=x, wer_micro=2 * x, ref_chars=c)
    with open(os.path.join(d, "metrics_test.json"), "w") as f:
        json.dump(dict(all=m(e / c), novel=m(1.5 * e / c), seen=m(0.8 * e / c), n_lines=10), f)
    with open(os.path.join(d, "error_analysis", "error_summary.json"), "w") as f:
        json.dump(dict(n_correct_lines=3, diacritic_related_substitutions=e // 2, insertions=1, deletions=2,
                       substitutions_by_class={k: 1 for k in ag.CLASSES}), f)
    with open(os.path.join(d, "error_analysis", "per_writer.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["writer_id", "n_lines", "ref_chars", "char_edits", "cer"])
        for wid, ed in writer_edits.items():
            w.writerow([wid, 1, chars, ed, ed / chars])
    return d


class Stats(unittest.TestCase):
    def test_sign_test_by_hand(self):
        self.assertAlmostEqual(ag.sign_test(0, 5), 2 / 32)          # 2 * 0.5^5
        self.assertAlmostEqual(ag.sign_test(1, 4), 2 * 6 / 32)      # 2 * (1 + 5) / 32
        self.assertEqual(ag.sign_test(3, 3), 1.0)
        self.assertIsNone(ag.sign_test(0, 0))

    def test_wilcoxon_by_hand(self):
        # |d| = 1,2,3,4 -> ranks 1..4; positives get 2+4 = 6, negatives 1+3 = 4; n=4: mean 5, var 7.5
        r = ag.wilcoxon_signed_rank([-1, 2, -3, 4, 0])
        self.assertEqual((r["n"], r["w_plus"], r["w_minus"]), (4, 6.0, 4.0))
        self.assertAlmostEqual(r["z"], (4 - 5) / 7.5 ** 0.5)
        # ties: |d| = 1,1,2 -> ranks 1.5,1.5,3; tie term (8-2)/48
        r = ag.wilcoxon_signed_rank([1, -1, 2])
        self.assertEqual((r["w_plus"], r["w_minus"]), (4.5, 1.5))
        self.assertAlmostEqual(r["z"], (1.5 - 3) / (3 * 4 * 7 / 24 - 6 / 48) ** 0.5)
        self.assertIsNone(ag.wilcoxon_signed_rank([0, 0])["p"])

    def test_wilcoxon_matches_scipy(self):
        try:
            from scipy.stats import wilcoxon
        except ImportError:
            self.skipTest("scipy not installed")
        rng = random.Random(1)
        d = [round(rng.gauss(-0.01, 0.02), 3) for _ in range(60)] + [0.0, 0.0]
        ours = ag.wilcoxon_signed_rank(d)["p"]
        ref = wilcoxon(d, zero_method="wilcox", correction=False, method="approx").pvalue
        self.assertAlmostEqual(ours, ref, places=10)

    def test_bootstrap_ci_contains_true_difference(self):
        x = {f"w{i}": (5 + i % 3, 100) for i in range(30)}
        y = {f"w{i}": (8 + i % 3, 100) for i in range(30)}
        lo, hi = ag.bootstrap_diff_ci(x, y)
        self.assertLessEqual(lo, -0.03 + 1e-12); self.assertGreaterEqual(hi, -0.03 - 1e-12)
        self.assertLess(hi, 0)

    def test_mean_std(self):
        self.assertEqual(ag.mean_std([0.1]), (0.1, None))           # one seed: no std invented
        mu, sd = ag.mean_std([1.0, 3.0, None])
        self.assertEqual(mu, 2.0); self.assertAlmostEqual(sd, 2 ** 0.5)
        self.assertEqual(ag.mean_std([]), (None, None))


class EndToEnd(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        ws = [f"w{i}" for i in range(6)]
        s42 = os.path.join(self.tmp, "s42")
        make_run(s42, "A_f100_s42", "none", 1.0, 42, {w: 10 for w in ws})
        make_run(s42, "B_f100_s42", "B", 1.0, 42, {w: 6 for w in ws})
        make_run(s42, "C_f100_s42", "C", 1.0, 42, {w: 10 + (i % 2) for i, w in enumerate(ws)})
        make_run(s42, "D_f100_s42", "D", 1.0, 42, {}, status="failed")
        os.makedirs(os.path.join(s42, "kltn", "outputs", "smoke_runs", "smoke_A"))
        with open(os.path.join(s42, "kltn", "outputs", "smoke_runs", "smoke_A", "config.json"), "w") as f:
            json.dump({"aug": "none", "fraction": 1.0, "seed": 42}, f)
        self.zip42 = os.path.join(self.tmp, "results_s42.zip")
        with zipfile.ZipFile(self.zip42, "w") as z:
            for dp, _, fs in os.walk(s42):
                for fn in fs:
                    p = os.path.join(dp, fn); z.write(p, os.path.relpath(p, s42))
        self.s43 = os.path.join(self.tmp, "s43")
        make_run(self.s43, "A_f100_s43", "none", 1.0, 43, {w: 12 for w in ws})
        make_run(self.s43, "B_f100_s43", "B", 1.0, 43, {w: 8 for w in ws})
        make_run(self.s43, "A_f10_s42", "none", 0.1, 42, {w: 30 for w in ws})

    def test_tables_from_zip_and_folder(self):
        out = os.path.join(self.tmp, "report")
        self.assertEqual(ag.main(["--inputs", self.zip42, self.s43, "--out_dir", out]), 0)
        runs = ag.load_all([self.zip42, self.s43], os.path.join(self.tmp, "w2"))
        names = [r["name"] for r in runs]
        self.assertNotIn("smoke_A", names)                               # smoke runs ignored
        self.assertIn("D_f100_s42", names)
        self.assertFalse(next(r for r in runs if r["name"] == "D_f100_s42")["complete"])
        t1 = {r["group"]: r for r in ag.tier1_table(runs)}
        self.assertEqual(t1["A"]["n_seeds"], 2)
        self.assertAlmostEqual(t1["A"]["test_cer_mean"], 0.11)
        self.assertAlmostEqual(t1["A"]["test_cer_std"], (2 * 0.01 ** 2) ** 0.5)
        self.assertEqual(t1["C"]["n_seeds"], 1); self.assertIsNone(t1["C"]["test_cer_std"])
        self.assertEqual(t1["D"]["n_seeds"], 0); self.assertIsNone(t1["D"]["test_cer_mean"])  # nothing invented
        fr = {(r["group"], r["fraction"]): r for r in ag.fractions_table(runs)}
        self.assertAlmostEqual(fr[("A", 0.1)]["test_cer"], 0.3)
        self.assertIsNone(fr[("A", 0.25)]["test_cer"])
        self.assertAlmostEqual(fr[("A", 1.0)]["test_cer"], 0.1)          # 100% point = tier-1 seed 42
        wp, long = ag.writer_paired(runs)
        ab = next(r for r in wp if (r["x"], r["y"]) == ("B", "A"))
        self.assertEqual(ab["seeds"], "42 43")
        self.assertAlmostEqual(ab["cer_x"], 14 / 200); self.assertAlmostEqual(ab["cer_y"], 22 / 200)
        self.assertEqual((ab["x_better_writers"], ab["x_worse_writers"]), (6, 0))
        self.assertLess(ab["ci95_high"], 0)
        self.assertAlmostEqual(ab["sign_test_p"], 2 / 64)
        ac = next(r for r in wp if (r["x"], r["y"]) == ("C", "A"))
        self.assertEqual(ac["seeds"], "42")                              # only the common seed
        self.assertEqual((ac["equal_writers"], ac["x_worse_writers"]), (3, 3))
        self.assertFalse(any("D" in (r["x"], r["y"]) for r in wp))
        miss = ag.missing_list(runs)
        self.assertIn("D 100% seed 42", miss); self.assertIn("C 100% seed 44", miss); self.assertNotIn("A 10% seed 42", miss)
        with open(os.path.join(out, "report.md"), encoding="utf-8") as f:
            rep = f.read()
        self.assertIn("D_f100_s42", rep); self.assertIn("11.00 ± 1.41", rep)
        for fn in ["runs_all.csv", "tier1_summary.csv", "fractions_summary.csv", "error_classes.csv",
                   "writer_paired.csv", "writer_cer_long.csv"]:
            self.assertTrue(os.path.exists(os.path.join(out, fn)), fn)

    def test_conflicting_duplicate_is_an_error(self):
        other = os.path.join(self.tmp, "dup")
        make_run(other, "A_f100_s43", "none", 1.0, 43, {"w0": 50})
        with self.assertRaises(ValueError):
            ag.load_all([self.s43, other], os.path.join(self.tmp, "w3"))

    def test_unsafe_zip_rejected(self):
        bad = os.path.join(self.tmp, "bad.zip")
        with zipfile.ZipFile(bad, "w") as z:
            z.writestr("../evil.txt", "x")
        with self.assertRaises(ValueError):
            ag.load_all([bad], os.path.join(self.tmp, "w4"))


class Layout(unittest.TestCase):
    def test_any_folder_layout_and_pilot_excluded(self):
        tmp = tempfile.mkdtemp()
        d = make_run(tmp, "A_f100_s42", "none", 1.0, 42, {"w0": 5})
        moved = os.path.join(tmp, "Downloads", "ket qua A")             # renamed folder, not under runs/
        os.makedirs(os.path.dirname(moved)); os.rename(d, moved)
        with open(os.path.join(moved, "config.json")) as f:
            cfg = json.load(f)
        cfg["name"] = "A_f100_s42"
        with open(os.path.join(moved, "config.json"), "w") as f:
            json.dump(cfg, f)
        make_run(tmp, "pilot_96x2048", "none", 1.0, 42, {"w0": 9})      # pilot: not a main run
        runs = ag.load_all([tmp], os.path.join(tmp, "w"))
        self.assertEqual([r["name"] for r in runs], ["A_f100_s42"])
        self.assertTrue(runs[0]["complete"])
        out = os.path.join(tmp, "rep_empty")
        empty = tempfile.mkdtemp()
        self.assertEqual(ag.main(["--inputs", empty, "--out_dir", out]), 1)


if __name__ == "__main__":
    unittest.main()
