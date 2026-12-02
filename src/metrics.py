"""CER / WER with one explicit, fixed normalization rule (used for ALL models and experiments).

NORMALIZATION_RULE (applied to reference AND hypothesis before scoring):
  1. Unicode NFC (so a decomposed 'a'+hook-above equals the precomposed 'ả').
  2. Every run of whitespace (space, tab, newline) -> a single space; leading/trailing space removed.
  3. NOTHING else: case is kept, punctuation is kept, Vietnamese diacritics are never stripped.
Edit distance = Levenshtein (substitution = insertion = deletion = 1).
  CER: units = characters of the normalized string. WER: units = words = split on single spaces.

Aggregation (both are reported, the PRIMARY one is the first):
  * micro (corpus-level, primary): sum of edit distances / sum of reference lengths over all samples.
  * macro (secondary): mean over samples of the per-sample rate, only samples with a NON-EMPTY reference.
Empty reference: no per-sample rate exists (division by 0), so it is excluded from the macro mean and
counted in n_empty_refs; its edits (insertions of the hypothesis) still count in the micro numerator.
If the total reference length is 0, the micro rate is None (never a fake 0).
"""
import re
import unicodedata

NORMALIZATION_RULE = ("NFC; whitespace runs -> single space, trimmed; case, punctuation and diacritics kept; "
                      "Levenshtein sub=ins=del=1; CER over characters, WER over space-separated words")


def normalize_text(s):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", s)).strip()


def edit_distance(a, b):
    """Levenshtein distance between two sequences (strings or lists)."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def score_pair(ref, hyp):
    r, h = normalize_text(ref), normalize_text(hyp)
    rw, hw = (r.split(" ") if r else []), (h.split(" ") if h else [])
    return dict(char_edits=edit_distance(r, h), ref_chars=len(r),
                word_edits=edit_distance(rw, hw), ref_words=len(rw))


def corpus_scores(refs, hyps):
    if len(refs) != len(hyps):
        raise ValueError(f"refs ({len(refs)}) and hyps ({len(hyps)}) differ in length")
    ce = rc = we = rw = n_empty = 0
    cer_list, wer_list = [], []
    for ref, hyp in zip(refs, hyps):
        p = score_pair(ref, hyp)
        ce += p["char_edits"]; rc += p["ref_chars"]; we += p["word_edits"]; rw += p["ref_words"]
        if p["ref_chars"] == 0:
            n_empty += 1
        else:
            cer_list.append(p["char_edits"] / p["ref_chars"]); wer_list.append(p["word_edits"] / p["ref_words"])
    mean = lambda v: (sum(v) / len(v)) if v else None
    return dict(n_samples=len(refs), n_empty_refs=n_empty, ref_chars=rc, ref_words=rw,
                char_edits=ce, word_edits=we,
                cer_micro=(ce / rc) if rc else None, wer_micro=(we / rw) if rw else None,
                cer_macro=mean(cer_list), wer_macro=mean(wer_list),
                normalization=NORMALIZATION_RULE)
