import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.metrics import corpus_scores, edit_distance, normalize_text, score_pair


class T(unittest.TestCase):
    def test_classic_edit_distance(self):
        self.assertEqual(edit_distance("kitten", "sitting"), 3)   # known textbook value
        self.assertEqual(edit_distance("", "abc"), 3)
        self.assertEqual(edit_distance("abc", "abc"), 0)

    def test_cer_hand_computed(self):
        s = corpus_scores(["abc"], ["abd"])
        self.assertEqual((s["char_edits"], s["ref_chars"]), (1, 3))
        self.assertAlmostEqual(s["cer_micro"], 1 / 3)

    def test_wer_hand_computed(self):
        s = corpus_scores(["xin chào các bạn"], ["xin chào bạn"])
        self.assertEqual((s["word_edits"], s["ref_words"]), (1, 4))
        self.assertAlmostEqual(s["wer_micro"], 0.25)

    def test_diacritics_are_kept_and_count(self):
        self.assertEqual(score_pair("chất", "chat")["char_edits"], 1)   # accent lost = 1 error
        self.assertEqual(score_pair("Bản", "Ban")["char_edits"], 1)

    def test_nfc_equivalence(self):
        self.assertEqual(score_pair("Bản", "Ba\u0309n")["char_edits"], 0)  # decomposed == precomposed

    def test_whitespace_normalization(self):
        self.assertEqual(normalize_text("  a \t b\n"), "a b")
        self.assertEqual(score_pair("a  b\n", "a b")["char_edits"], 0)

    def test_case_and_punctuation_are_kept(self):
        self.assertEqual(score_pair("Hà Nội.", "hà nội")["char_edits"], 3)  # H->h, N->n, '.' deleted

    def test_micro_vs_macro(self):
        s = corpus_scores(["abc", "de"], ["abd", "de"])
        self.assertAlmostEqual(s["cer_micro"], 1 / 5)
        self.assertAlmostEqual(s["cer_macro"], (1 / 3 + 0) / 2)

    def test_empty_reference(self):
        s = corpus_scores(["", "ab"], ["xy", "ab"])
        self.assertEqual(s["n_empty_refs"], 1)
        self.assertEqual(s["char_edits"], 2)                 # insertions still counted
        self.assertAlmostEqual(s["cer_micro"], 2 / 2)
        self.assertAlmostEqual(s["cer_macro"], 0.0)          # only the non-empty reference
        z = corpus_scores([""], [""])
        self.assertIsNone(z["cer_micro"]); self.assertIsNone(z["cer_macro"])

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            corpus_scores(["a"], [])


if __name__ == "__main__":
    unittest.main()
