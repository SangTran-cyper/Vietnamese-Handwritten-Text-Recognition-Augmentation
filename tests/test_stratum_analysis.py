import random, unittest

from src.stratum_analysis import holm, wilcoxon_exact, bootstrap_units, compare


class TestStats(unittest.TestCase):
    def test_holm(self):
        adj = holm([0.01, 0.04, 0.03, None])
        self.assertAlmostEqual(adj[0], 0.03); self.assertAlmostEqual(adj[1], 0.06); self.assertAlmostEqual(adj[2], 0.06)
        self.assertIsNone(adj[3])
        self.assertEqual(holm([0.5, 0.9]), [1.0, 1.0])

    def test_wilcoxon_exact_small(self):
        self.assertEqual(wilcoxon_exact([-1, -2, -3, -4, -5]), (5, 2 / 32))
        n, p = wilcoxon_exact([1, -2, 3, 4, 5, 0])
        self.assertEqual(n, 5); self.assertAlmostEqual(p, 6 / 32)  # W- = 2: subsets with rank sum 0, 1, 2 on each side

    def test_wilcoxon_exact_vs_scipy(self):
        try:
            from scipy.stats import wilcoxon
        except ImportError:
            self.skipTest("scipy not installed")
        rng = random.Random(1)
        for _ in range(20):
            d = [rng.uniform(-1, 1.5) for _ in range(rng.randint(5, 12))]
            self.assertAlmostEqual(wilcoxon_exact(d)[1], wilcoxon(d, method="exact").pvalue, places=10)

    def test_bootstrap_identical(self):
        u = [(1, 10), (2, 10), (0, 5)]
        self.assertEqual(bootstrap_units(u, u, n_boot=50), (0.0, 0.0))

    def test_compare_strata(self):
        def rows(edits):
            out = []
            for i, (w, st, e) in enumerate(edits):
                out.append(dict(file=f"f{i}", group_id="g", writer_id=w, stratum=st, char_edits=e, ref_chars=10))
            return out
        base = [("w1", "novel", 2), ("w1", "seen", 1), ("w2", "seen", 3), ("w3", "novel", 4)]
        better = [("w1", "novel", 1), ("w1", "seen", 0), ("w2", "seen", 1), ("w3", "novel", 2)]
        preds = {"A": {42: rows(base)}, "B": {42: rows(better)}}
        r = compare(preds, "novel", "writer", pairs=(("B", "A"),), n_boot=20)[0]
        self.assertEqual(r["n_units"], 2); self.assertAlmostEqual(r["diff"], 3 / 20 - 6 / 20)
        self.assertEqual((r["x_better"], r["x_worse"]), (2, 0))
        r = compare(preds, "novel", "line", pairs=(("B", "A"),), n_boot=20)[0]
        self.assertEqual(r["n_units"], 2)


if __name__ == "__main__":
    unittest.main()
