"""Error analysis of test predictions (pure Python; run automatically by train.py, or on any predictions_test.csv).

Character alignment: Levenshtein alignment of the NORMALIZED reference and hypothesis (src.metrics rule), with a
fixed tie-break order (match/substitution, then deletion, then insertion), so the same pair always gives the
same alignment. Only aligned SUBSTITUTIONS are classified; insertions and deletions are counted separately.

Substitution classes (decided only from Unicode decomposition, never guessed):
  case_only          same letter and marks, differs only in upper/lower case
  tone_mark          same base letter and same vowel marks; tone marks differ
                     (tone marks: U+0300 grave, U+0301 acute, U+0303 tilde, U+0309 hook above, U+0323 dot below)
  vowel_mark         same base letter and same tone marks; vowel marks differ
                     (vowel marks: U+0302 circumflex, U+0306 breve, U+031B horn)
  tone_and_vowel     same base letter; both tone and vowel marks differ
  d_dbar             d <-> đ (or D <-> Đ)
  other              anything else (different base letters, punctuation, digits, ...)
A substitution in the first five classes is reported as a "diacritic-related substitution" only in this exact
sense; nothing else is attributed to diacritics.

Outputs written by write_reports(per_line, out_dir):
  error_summary.json   counts per class, insertions, deletions, totals, top confusion pairs
  per_writer.csv       CER/WER per Writer_ID (micro over that writer's lines)
  lines_correct.csv    lines whose normalized hypothesis equals the reference
  lines_incorrect.csv  the other lines, sorted by CER (highest first)
  high_cer_top50.csv   the 50 lines with the highest CER (for manual inspection)
CLI: python -m src.error_analysis --pred outputs/runs/<run>/predictions_test.csv
"""
import argparse, collections, csv, json, os, sys, unicodedata

from src.metrics import normalize_text

TONE = {"̀", "́", "̃", "̉", "̣"}
VOWEL = {"̂", "̆", "̛"}
CLASSES = ("case_only", "tone_mark", "vowel_mark", "tone_and_vowel", "d_dbar", "other")
DIACRITIC_CLASSES = ("tone_mark", "vowel_mark", "tone_and_vowel", "d_dbar")


def decompose(ch):
    d = unicodedata.normalize("NFD", ch)
    base = "".join(c for c in d if not unicodedata.combining(c))
    marks = {c for c in d if unicodedata.combining(c)}
    return base, marks & TONE, marks & VOWEL, marks - TONE - VOWEL


def classify_substitution(r, h):
    if r == h:
        raise ValueError("not a substitution")
    if r.lower() == h.lower():
        return "case_only"
    if {r.lower(), h.lower()} == {"d", "đ"}:
        return "d_dbar"
    rb, rt, rv, ro = decompose(r.lower())
    hb, ht, hv, ho = decompose(h.lower())
    if rb != hb or ro != ho or len(rb) != 1:
        return "other"
    tone_diff, vowel_diff = rt != ht, rv != hv
    if tone_diff and vowel_diff:
        return "tone_and_vowel"
    if tone_diff:
        return "tone_mark"
    if vowel_diff:
        return "vowel_mark"
    return "other"


def align(ref, hyp):
    """List of (op, r_char, h_char) with op in {'=', 'S', 'D', 'I'}; deterministic tie-break."""
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[i][j] = min(dp[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]), dp[i - 1][j] + 1, dp[i][j - 1] + 1)
    ops, i, j = [], n, m
    while i or j:
        if i and j and dp[i][j] == dp[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops.append(("=" if ref[i - 1] == hyp[j - 1] else "S", ref[i - 1], hyp[j - 1])); i -= 1; j -= 1
        elif i and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(("D", ref[i - 1], "")); i -= 1
        else:
            ops.append(("I", "", hyp[j - 1])); j -= 1
    return ops[::-1]


def char_error_breakdown(ref, hyp):
    r, h = normalize_text(ref), normalize_text(hyp)
    counts = collections.Counter()
    pairs = collections.Counter()
    for op, a, b in align(r, h):
        if op == "S":
            counts[classify_substitution(a, b)] += 1
            pairs[(a, b)] += 1
        elif op == "D":
            counts["deletion"] += 1
        elif op == "I":
            counts["insertion"] += 1
    return counts, pairs


def analyze(per_line):
    """per_line: dicts with at least ref, hyp, writer_id, char_edits, ref_chars, word_edits, ref_words, cer."""
    totals, pairs = collections.Counter(), collections.Counter()
    writers = collections.defaultdict(lambda: collections.Counter())
    for row in per_line:
        c, p = char_error_breakdown(row["ref"], row["hyp"])
        totals.update(c); pairs.update(p)
        w = writers[row["writer_id"]]
        w["lines"] += 1
        for k in ("char_edits", "ref_chars", "word_edits", "ref_words"):
            w[k] += int(row[k])
    n_sub = sum(totals[k] for k in CLASSES)
    n_dia = sum(totals[k] for k in DIACRITIC_CLASSES)
    total_edits = n_sub + totals["insertion"] + totals["deletion"]
    summary = dict(
        n_lines=len(per_line),
        n_correct_lines=sum(normalize_text(r["ref"]) == normalize_text(r["hyp"]) for r in per_line),
        char_edits=total_edits, substitutions=n_sub, insertions=totals["insertion"], deletions=totals["deletion"],
        substitutions_by_class={k: totals[k] for k in CLASSES},
        diacritic_related_substitutions=n_dia,
        diacritic_share_of_all_char_edits=(n_dia / total_edits) if total_edits else None,
        top_confusions=[dict(ref=a, hyp=b, count=k) for (a, b), k in pairs.most_common(30)],
        rule=("Levenshtein alignment on normalized text (src.metrics), tie-break match/sub > del > ins; "
              "classes from Unicode NFD marks, see src/error_analysis.py docstring"))
    per_writer = []
    for wid, w in sorted(writers.items()):
        per_writer.append(dict(writer_id=wid, n_lines=w["lines"], ref_chars=w["ref_chars"], char_edits=w["char_edits"],
                               cer=(w["char_edits"] / w["ref_chars"]) if w["ref_chars"] else None,
                               ref_words=w["ref_words"], word_edits=w["word_edits"],
                               wer=(w["word_edits"] / w["ref_words"]) if w["ref_words"] else None))
    return summary, per_writer


def _write_csv(path, rows, cols=None):
    cols = cols or (list(rows[0].keys()) if rows else ["empty"])
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(rows)


def write_reports(per_line, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    summary, per_writer = analyze(per_line)
    with open(os.path.join(out_dir, "error_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    _write_csv(os.path.join(out_dir, "per_writer.csv"), per_writer,
               ["writer_id", "n_lines", "ref_chars", "char_edits", "cer", "ref_words", "word_edits", "wer"])
    ok = [r for r in per_line if normalize_text(r["ref"]) == normalize_text(r["hyp"])]
    bad = sorted([r for r in per_line if normalize_text(r["ref"]) != normalize_text(r["hyp"])],
                 key=lambda r: -(float(r["cer"]) if r["cer"] not in (None, "") else 0.0))
    cols = list(per_line[0].keys()) if per_line else None
    _write_csv(os.path.join(out_dir, "lines_correct.csv"), ok, cols)
    _write_csv(os.path.join(out_dir, "lines_incorrect.csv"), bad, cols)
    _write_csv(os.path.join(out_dir, "high_cer_top50.csv"), bad[:50], cols)
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True, help="predictions_test.csv written by src.train")
    ap.add_argument("--out_dir", default=None)
    a = ap.parse_args(argv)
    with open(a.pred, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    s = write_reports(rows, a.out_dir or os.path.join(os.path.dirname(a.pred), "error_analysis"))
    print(json.dumps({k: v for k, v in s.items() if k != "top_confusions"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
