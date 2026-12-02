import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.evaluate import evaluate_predictions
from src.fractions import FRACTIONS, nested_subset, subset_stats


def make_rows(n=200):
    return [dict(file=f"f{i // 10:03d}", group_id=f"tg_0_{i % 10}", writer_id=f"id_{i // 20:04d}", text=f"dong {i}")
            for i in range(n)]


def key(r):
    return (r["file"], r["group_id"])


class T(unittest.TestCase):
    def test_nested_sizes_and_determinism(self):
        rows = make_rows()
        subs = [nested_subset(rows, f, 7) for f in FRACTIONS]
        self.assertEqual([len(s) for s in subs], [20, 50, 100, 150, 200])
        for small, big in zip(subs, subs[1:]):
            self.assertTrue({key(r) for r in small} < {key(r) for r in big})   # strictly nested
        self.assertEqual([key(r) for r in nested_subset(rows, 0.25, 7)], [key(r) for r in subs[1]])
        self.assertEqual({key(r) for r in subs[-1]}, {key(r) for r in rows})   # 100% = everything

    def test_input_order_does_not_matter_and_seed_does(self):
        rows = make_rows()
        a = {key(r) for r in nested_subset(rows, 0.5, 1)}
        self.assertEqual(a, {key(r) for r in nested_subset(rows[::-1], 0.5, 1)})
        self.assertNotEqual(a, {key(r) for r in nested_subset(rows, 0.5, 2)})
        self.assertEqual(len({key(r) for r in nested_subset(rows, 0.5, 1)}), 100)   # no duplicates

    def test_bad_fraction(self):
        for f in (0, 1.5, -0.1):
            with self.assertRaises(ValueError):
                nested_subset(make_rows(10), f)

    def test_stats(self):
        s = subset_stats(make_rows(40))
        self.assertEqual((s["n_lines"], s["n_writers"]), (40, 2))

    def test_evaluate_strata(self):
        from src.text_overlap import train_ngram_set
        grams = train_ngram_set([dict(file="t", group_id="tg_0_0", text="một hai ba bốn năm sáu bảy tám")], n=4)
        rows = [dict(file="a", group_id="1", writer_id="w", text="một hai ba bốn năm"),       # fully seen
                dict(file="a", group_id="2", writer_id="w", text="chín mười mười một mười hai"),  # novel
                dict(file="a", group_id="3", writer_id="w", text="ngắn quá")]               # fewer than 4 words
        hyps = ["một hai ba bốn năm", "chín mười mười mốt mười hai", "ngắn quá"]
        m, lines = evaluate_predictions(rows, hyps, grams)
        self.assertEqual((m["n_seen"], m["n_novel"], m["n_short"]), (1, 1, 1))
        self.assertEqual([l["stratum"] for l in lines], ["seen", "novel", "short"])
        self.assertEqual(m["seen"]["char_edits"], 0)
        self.assertEqual(m["novel"]["char_edits"], 1)                                      # 'một' -> 'mốt'
        self.assertEqual(m["all"]["char_edits"], 1)
        self.assertEqual(lines[0]["ngram_seen_ratio"], 1.0)

    def test_length_mismatch(self):
        with self.assertRaises(ValueError):
            evaluate_predictions([dict(file="a", group_id="1", writer_id="w", text="x")], [], set())


if __name__ == "__main__":
    unittest.main()
