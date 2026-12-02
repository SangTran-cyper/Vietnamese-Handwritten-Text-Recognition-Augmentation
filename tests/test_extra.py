import json, os, tempfile, unittest

import numpy as np

from src import aggregate as ag
from src import extra_report as er
from src.augmentations import StrokeAug, build_augmenter, load_config
from test_aggregate import make_run  # tests/ is on sys.path when run with: unittest discover -s tests

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = lambda n: load_config(os.path.join(HERE, "configs", n))


def strokes():
    rng = np.random.default_rng(0)
    out = []
    for k in range(6):
        t = np.linspace(0, 1, 30)
        out.append(np.stack([20 * k + 10 * t, 40 + 15 * np.sin(6 * t + k)], 1).astype(np.float32))
    out.append(np.array([[25, 10], [27, 12]], np.float32))      # a small "diacritic"
    return out


class FakeRender:
    def __init__(self):
        self.calls = []

    def __call__(self, st, **kw):
        self.calls.append((st, kw))
        from PIL import Image
        return Image.new("L", (64, 16), 255)


class Augment(unittest.TestCase):
    def test_d_refactor_keeps_random_stream(self):
        d = StrokeAug(CFG("aug_D_stroke.json"))
        for seed in range(5):
            r1, r2 = FakeRender(), np.random.default_rng(seed)
            d(strokes(), r1, np.random.default_rng(seed))
            t = d.transform(strokes(), r2)
            a, b = r1.calls[0][0], t
            self.assertEqual(len(a), len(b))
            for x, y in zip(a, b):
                np.testing.assert_array_equal(np.asarray(x), np.asarray(y))

    def test_bd_builds_and_applies_both_parts(self):
        aug = build_augmenter("BD", CFG("aug_BD.json"))
        self.assertEqual(aug.d.cfg, CFG("aug_D_stroke.json"))
        self.assertEqual(aug.b.cfg, CFG("aug_B_global.json"))
        changed = 0
        for seed in range(20):
            r = FakeRender()
            aug(strokes(), r, np.random.default_rng(seed))
            st, _ = r.calls[-1]
            changed += any(not np.array_equal(np.asarray(x), y) for x, y in zip(st, strokes()))
        self.assertGreater(changed, 10)

    def test_bd_rejects_bad_config(self):
        c = CFG("aug_BD.json"); c["B"]["group"] = "C"
        with self.assertRaises(ValueError):
            build_augmenter("BD", c)
        c = CFG("aug_BD.json"); del c["D"]["per_stroke_affine"]
        with self.assertRaises(KeyError):
            build_augmenter("BD", c)

    def test_bgeo_has_no_width_or_intensity(self):
        c = CFG("aug_Bgeo.json")
        self.assertEqual(c["group"], "B")
        self.assertNotIn("stroke_width", c); self.assertNotIn("photometric", c)
        self.assertEqual(c["geometric"], CFG("aug_B_global.json")["geometric"])
        aug = build_augmenter("B", c)
        for seed in range(30):
            r = FakeRender()
            img = aug(strokes(), r, np.random.default_rng(seed))
            self.assertNotIn("line_width", r.calls[-1][1])
            self.assertEqual(set(np.unique(np.asarray(img))), {255})   # no intensity change / noise on the image

    def test_extra_plan(self):
        with open(os.path.join(HERE, "configs", "extra_experiments.json"), encoding="utf-8") as f:
            plan = json.load(f)
        names = [r["name"] for r in plan["runs"]]
        self.assertEqual(len(names), 15)
        for n in names:
            self.assertTrue(ag.RUN_NAME.match(n), n)
        for r in plan["runs"]:
            if "aug_config" in r:
                self.assertTrue(os.path.exists(os.path.join(HERE, r["aug_config"])))
        self.assertEqual({r["epochs"] for r in plan["runs"] if r["name"].startswith(("A30", "B30"))}, {30})


class Diacritic(unittest.TestCase):
    def test_ddia_moves_only_small_strokes_within_letter(self):
        from src.augmentations import text_band_height
        c = CFG("aug_Ddia.json")
        base = CFG("aug_D_stroke.json")
        self.assertEqual({k: v for k, v in c.items() if k not in ("diacritic", "description")},
                         {k: v for k, v in base.items() if k != "description"})
        c["p_apply"] = 1.0; c["diacritic"]["p_stroke"] = 1.0
        c["per_stroke_affine"]["p_stroke"] = 0.0; c["control_point_jitter"]["p_stroke"] = 0.0
        aug = StrokeAug(c)
        st = strokes()
        h = text_band_height([np.asarray(s, float) for s in st])
        moved = 0
        for seed in range(50):
            out = aug.transform(st, np.random.default_rng(seed))
            for a, b in zip(st[:6], out[:6]):                 # large strokes untouched (their parts disabled)
                np.testing.assert_allclose(a, b, atol=1e-5)
            d0, d1 = st[6], out[6]
            cx = (d1[:, 0].max() + d1[:, 0].min()) / 2
            near = st[1]                                       # the letter under the dot (x 20..30)
            self.assertTrue(near[:, 0].min() - 1e-4 <= cx <= near[:, 0].max() + 1e-4)
            dy = (d1[:, 1].max() + d1[:, 1].min()) / 2 - (d0[:, 1].max() + d0[:, 1].min()) / 2
            self.assertLessEqual(abs(dy), c["diacritic"]["dy_frac"] * h + 1e-4)
            moved += abs(dy) > 0.03 * h
        self.assertGreater(moved, 10)                          # often moves further than D's 0.03h limit

    def test_plain_d_has_no_diacritic_part(self):
        self.assertNotIn("diacritic", CFG("aug_D_stroke.json"))


class Report(unittest.TestCase):
    def test_groups_by_name_and_report(self):
        self.assertEqual(ag.group_of("Bgeo_f100_s42", "B"), "Bgeo")
        self.assertEqual(ag.group_of("B30_f100_s42", "B"), "B30")
        self.assertEqual(ag.group_of("A_f10_s43", "none"), "A")
        with tempfile.TemporaryDirectory() as root:
            ws = [f"w{i}" for i in range(12)]
            for s in (42, 43, 44):
                make_run(root, f"B_f100_s{s}", "B", 1.0, s, {w: 4 for w in ws})
                make_run(root, f"D_f100_s{s}", "D", 1.0, s, {w: 5 for w in ws})
                make_run(root, f"BD_f100_s{s}", "BD", 1.0, s, {w: 3 for w in ws})
                for g, aug, e in (("A", "none", 9), ("B", "B", 8), ("D", "D", 7)):
                    make_run(root, f"{g}_f10_s{s}", aug, 0.1, s, {w: e for w in ws})
            make_run(root, "Bgeo_f100_s42", "B", 1.0, 42, {w: 5 for w in ws})
            make_run(root, "A_f100_s42", "none", 1.0, 42, {w: 6 for w in ws})
            make_run(root, "A30_f100_s42", "none", 1.0, 42, {w: 6 for w in ws})
            out = os.path.join(root, "rep")
            self.assertEqual(er.main(["--inputs", root, "--out_dir", out]), 0)
            runs = ag.load_all([root], os.path.join(root, "w"))
            # supplementary runs never enter the planned tables
            t1 = {r["group"]: r for r in ag.tier1_table(runs)}
            self.assertEqual(t1["B"]["n_seeds"], 3)
            g = {r["group"]: r for r in er.group_summary(runs, er.E1E4_GROUPS, 1.0)}
            self.assertAlmostEqual(g["BD"]["test_cer_mean"], 0.03); self.assertEqual(g["Bgeo"]["n_seeds"], 1)
            p = {(r["x"], r["y"]): r for r in er.paired(runs, er.E1E4_PAIRS, 1.0, n_boot=50)}
            self.assertEqual(p[("BD", "B")]["x_better"], 12); self.assertEqual(p[("Bgeo", "B")]["seeds"], "42")
            f10 = {r["group"]: r for r in er.group_summary(runs, er.F10_GROUPS, 0.1)}
            self.assertEqual(f10["D"]["seeds"], "42 43 44")
            conv = {r["run"]: r for r in er.convergence(runs)}
            self.assertEqual(conv["B30_f100_s42"]["status"], "missing")
            self.assertEqual(conv["A30_f100_s42"]["best_epoch_1based"], 2)
            self.assertTrue(os.path.exists(os.path.join(out, "extra_report.md")))


if __name__ == "__main__":
    unittest.main()
