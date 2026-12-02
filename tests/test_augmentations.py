import os, sys, tempfile, unittest
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.augmentations import (build_augmenter, control_point_jitter, global_affine, load_config, local_elastic,
                               photometric, stroke_affine)
from src.preprocessing import parse_inkml, render_canvas

ROOT = os.path.join(os.path.dirname(__file__), "..")
FIX = os.path.join(os.path.dirname(__file__), "fixtures", "sample_line.inkml")


def cfg(group):
    name = {"B": "aug_B_global.json", "C": "aug_C_local.json", "D": "aug_D_stroke.json"}[group]
    return load_config(os.path.join(ROOT, "configs", name))


class T(unittest.TestCase):
    def setUp(self):
        self.st = [np.asarray(s, dtype=np.float32) for s in parse_inkml(FIX).strokes]
        self.render = lambda st, **kw: render_canvas(st, **dict(dict(height=96, width=1536), **kw))

    def test_configs_load_and_build(self):
        for g in "BCD":
            self.assertIsNotNone(build_augmenter(g, cfg(g)))
        self.assertIsNone(build_augmenter("none", {}))
        with self.assertRaises(ValueError):
            build_augmenter("B", cfg("C"))                    # config for another group is refused
        with self.assertRaises(ValueError):
            build_augmenter("X", {})

    def test_all_groups_shape_ink_no_border_and_deterministic(self):
        for g in "BCD":
            aug = build_augmenter(g, cfg(g))
            for seed in range(15):
                a = np.asarray(aug(self.st, self.render, np.random.default_rng(seed)))
                self.assertEqual(a.shape, (96, 1536))
                self.assertGreater((a < 128).sum(), 50, g)                       # ink still there
                self.assertFalse((a[0] < 128).any() or (a[-1] < 128).any() or (a[:, -1] < 128).any(), g)
            x1 = np.asarray(aug(self.st, self.render, np.random.default_rng(3)))
            x2 = np.asarray(aug(self.st, self.render, np.random.default_rng(3)))
            self.assertTrue(np.array_equal(x1, x2), g)                           # same seed -> same image

    def test_p_apply_zero_is_identity(self):
        base = np.asarray(self.render(self.st))
        for g in "BCD":
            c = dict(cfg(g), p_apply=0.0)
            out = np.asarray(build_augmenter(g, c)(self.st, self.render, np.random.default_rng(0)))
            self.assertTrue(np.array_equal(out, base), g)

    def test_global_affine_identity_and_rotation(self):
        same = global_affine(self.st, 0.0, 0.0, 1.0)
        self.assertTrue(all(np.allclose(a, b, atol=1e-3) for a, b in zip(same, self.st)))
        rot = global_affine([np.array([[0.0, 0.0], [10.0, 0.0]], np.float32)], 90.0, 0.0, 1.0)[0]
        self.assertTrue(np.allclose(rot, [[5.0, -5.0], [5.0, 5.0]], atol=1e-4))   # rotated about centroid (5,0)

    def test_photometric_levels(self):
        img = self.render(self.st)
        out = np.asarray(photometric(img, 40.0, 230.0, 0.0, np.random.default_rng(0)))
        self.assertEqual(int(out.max()), 230)
        self.assertGreaterEqual(int(out.min()), 40)

    def test_local_elastic_bounded_and_local(self):
        img = self.render(self.st)
        out = np.asarray(local_elastic(img, 1, [100.0], 2.0, 4.0, np.random.default_rng(1)))
        base = np.asarray(img)
        changed = np.where((out != base).any(axis=0))[0]
        self.assertGreater(len(changed), 0)
        self.assertLess(changed.max() - changed.min(), 110)        # only one ~100 px window changed

    def test_stroke_ops(self):
        s = np.array([[0, 0], [10, 0], [20, 0]], np.float64)
        self.assertTrue(np.allclose(stroke_affine(s, 0.0, 1.0, np.zeros(2)), s))
        j = control_point_jitter(s, 5.0, 0.0, np.random.default_rng(0))
        self.assertTrue(np.allclose(j, s))                           # sigma 0 -> unchanged
        j = control_point_jitter(s, 5.0, 1.0, np.random.default_rng(0))
        self.assertEqual(j.shape, s.shape)
        self.assertTrue(np.allclose(control_point_jitter(s[:2], 5.0, 1.0, np.random.default_rng(0)), s[:2]))

    def test_small_strokes_only_shifted_in_D(self):
        c = dict(cfg("D"), p_apply=1.0)
        c["per_stroke_affine"] = dict(c["per_stroke_affine"], p_stroke=1.0)
        c["control_point_jitter"] = dict(c["control_point_jitter"], p_stroke=1.0)
        aug = build_augmenter("D", c)
        captured = {}
        def spy(st, **kw):
            captured["st"] = st
            return self.render(st, **kw)
        aug(self.st, spy, np.random.default_rng(0))
        from src.stray_strokes import text_band_height
        h = text_band_height(self.st)
        for a, b in zip(self.st, captured["st"]):
            if max(a.max(0) - a.min(0)) < c["small_stroke_frac"] * h:
                d = b - a
                self.assertTrue(np.allclose(d, d[0], atol=1e-3))      # pure translation
                self.assertLessEqual(np.abs(d[0]).max(), c["per_stroke_affine"]["shift_frac"] * h + 1e-3)


if __name__ == "__main__":
    unittest.main()


class Preview(unittest.TestCase):
    def test_aug_preview_runs(self):
        sys.path.insert(0, os.path.dirname(__file__))
        from test_data_validation import make_file
        from src import aug_preview, data_validation
        d = tempfile.mkdtemp(); os.makedirs(os.path.join(d, "ink"))
        make_file(os.path.join(d, "ink", "a.inkml"), "id_0001", ["một", "hai", "ba"])
        lst = os.path.join(d, "t.txt")
        with open(lst, "w", encoding="utf-8") as f:
            f.write("a.inkml")
        data_validation.main(["--ink_dir", os.path.join(d, "ink"), "--split", f"train={lst}",
                              "--out_dir", os.path.join(d, "v"), "--render_samples", "0"])
        for g, fn in [("B", "aug_B_global.json"), ("C", "aug_C_local.json"), ("D", "aug_D_stroke.json")]:
            out = os.path.join(d, "p" + g)
            self.assertEqual(aug_preview.main(["--ink_dir", os.path.join(d, "ink"), "--manifest",
                                               os.path.join(d, "v", "manifest.csv"), "--aug", g,
                                               "--config", os.path.join(ROOT, "configs", fn), "--n_lines", "2",
                                               "--k", "2", "--out_dir", out]), 0)
            self.assertTrue(os.path.exists(os.path.join(out, "preview.html")))
