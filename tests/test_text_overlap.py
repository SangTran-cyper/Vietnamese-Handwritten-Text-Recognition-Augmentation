import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.text_overlap import line_ratio, ngrams, summarize, train_ngram_set


def R(file, gid, text, split="train"):
    return dict(file=file, group_id=gid, text=text, split=split, writer_id="w")


class T(unittest.TestCase):
    def setUp(self):
        # one train paragraph cut into two lines; 4-grams must be able to cross the line break
        self.grams = train_ngram_set([R("f1", "tg_0_1", "g h i j"), R("f1", "tg_0_0", "a b c d e f")], n=4)

    def test_ngrams_cross_line_break(self):
        self.assertIn(("e", "f", "g", "h"), self.grams)       # order fixed by group id, not by input order
        self.assertEqual(line_ratio("e f g h", self.grams), 1.0)

    def test_ratios(self):
        self.assertEqual(line_ratio("x y z w", self.grams), 0.0)
        self.assertEqual(line_ratio("a b c d q", self.grams), 0.5)   # (a b c d) seen, (b c d q) not
        self.assertIsNone(line_ratio("a b c", self.grams))           # fewer than n words

    def test_paragraphs_do_not_merge(self):
        g = train_ngram_set([R("f1", "tg_0_0", "a b c d"), R("f1", "tg_1_0", "e f g h")], n=4)
        self.assertNotIn(("c", "d", "e", "f"), g)                    # different paragraph index P

    def test_summarize(self):
        s = summarize([1.0, 0.5, 0.0, None])
        self.assertEqual((s["n_lines"], s["n_scored"]), (4, 3))
        self.assertAlmostEqual(s["share_ge_0_9"], 0.333, places=3)
        self.assertAlmostEqual(s["share_lt_0_5"], 0.333, places=3)

    def test_ngrams_helper(self):
        self.assertEqual(ngrams(["a", "b", "c"], 2), [("a", "b"), ("b", "c")])
        self.assertEqual(ngrams(["a"], 2), [])


if __name__ == "__main__":
    unittest.main()
