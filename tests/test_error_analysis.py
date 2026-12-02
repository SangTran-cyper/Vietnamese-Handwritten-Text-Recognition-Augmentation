import csv, json, os, sys, tempfile, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.error_analysis import align, analyze, char_error_breakdown, classify_substitution, main, write_reports
from src.metrics import score_pair


def line(ref, hyp, writer="w1"):
    p = score_pair(ref, hyp)
    return dict(file="f", group_id="g", writer_id=writer, ref=ref, hyp=hyp, char_edits=p["char_edits"],
                ref_chars=p["ref_chars"], word_edits=p["word_edits"], ref_words=p["ref_words"],
                cer=p["char_edits"] / p["ref_chars"] if p["ref_chars"] else None)


class T(unittest.TestCase):
    def test_classes_hand_checked(self):
        self.assertEqual(classify_substitution("ặ", "ắ"), "tone_mark")        # dot below -> acute, breve kept
        self.assertEqual(classify_substitution("ơ", "o"), "vowel_mark")       # horn lost
        self.assertEqual(classify_substitution("ấ", "a"), "tone_and_vowel")   # circumflex + acute lost
        self.assertEqual(classify_substitution("ế", "ê"), "tone_mark")
        self.assertEqual(classify_substitution("đ", "d"), "d_dbar")
        self.assertEqual(classify_substitution("Đ", "d"), "d_dbar")
        self.assertEqual(classify_substitution("H", "h"), "case_only")
        self.assertEqual(classify_substitution("a", "o"), "other")
        self.assertEqual(classify_substitution("á", "ó"), "other")            # different base letter
        self.assertEqual(classify_substitution(",", "."), "other")

    def test_align_is_levenshtein_and_deterministic(self):
        ops = align("kitten", "sitting")
        self.assertEqual(sum(o != "=" for o, _, _ in ops), 3)
        self.assertEqual(ops, align("kitten", "sitting"))
        self.assertEqual([o for o, _, _ in align("ab", "")], ["D", "D"])
        self.assertEqual([o for o, _, _ in align("", "ab")], ["I", "I"])

    def test_breakdown_counts_match_cer_edits(self):
        for ref, hyp in [("mặt trời", "mắt trơi"), ("Đi học", "di hoc"), ("chất", "chat"), ("abc", "")]:
            c, _ = char_error_breakdown(ref, hyp)
            self.assertEqual(sum(c.values()), score_pair(ref, hyp)["char_edits"], (ref, hyp))
        c, _ = char_error_breakdown("mặt trời", "mắt trơi")
        self.assertEqual((c["tone_mark"], c["vowel_mark"] + c["tone_and_vowel"]), (2, 0))

    def test_analyze_and_reports(self):
        rows = [line("mặt trời", "mắt trời", "w1"), line("đi học", "đi học", "w1"), line("xin chào", "xin", "w2")]
        s, per_writer = analyze(rows)
        self.assertEqual(s["n_correct_lines"], 1)
        self.assertEqual(s["substitutions_by_class"]["tone_mark"], 1)
        self.assertEqual(s["deletions"], 5)                                 # " chào" deleted
        self.assertAlmostEqual(s["diacritic_share_of_all_char_edits"], 1 / 6)
        w = {r["writer_id"]: r for r in per_writer}
        self.assertAlmostEqual(w["w1"]["cer"], 1 / 14)                     # 1 edit / (8 + 6) chars
        d = tempfile.mkdtemp()
        write_reports(rows, d)
        for fn in ["error_summary.json", "per_writer.csv", "lines_correct.csv", "lines_incorrect.csv", "high_cer_top50.csv"]:
            self.assertTrue(os.path.exists(os.path.join(d, fn)), fn)
        with open(os.path.join(d, "lines_incorrect.csv"), encoding="utf-8-sig") as f:
            bad = list(csv.DictReader(f))
        self.assertEqual([b["ref"] for b in bad], ["xin chào", "mặt trời"])  # sorted by CER, highest first

    def test_cli_on_csv(self):
        d = tempfile.mkdtemp(); p = os.path.join(d, "predictions_test.csv")
        rows = [line("Hà Nội", "hà nội")]
        with open(p, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
        self.assertEqual(main(["--pred", p]), 0)
        with open(os.path.join(d, "error_analysis", "error_summary.json"), encoding="utf-8") as f:
            self.assertEqual(json.load(f)["substitutions_by_class"]["case_only"], 2)


if __name__ == "__main__":
    unittest.main()
