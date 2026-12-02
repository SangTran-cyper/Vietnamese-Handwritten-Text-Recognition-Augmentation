"""Turn model outputs into the numbers and tables required for the report (pure Python, no torch).

evaluate_predictions(rows, hyps, grams, n=4, threshold=0.5) -> (metrics, per_line)
  Each line gets ngram_seen_ratio = share of its word n-grams found in the FULL training text (src.text_overlap),
  and a stratum: "seen" (ratio >= threshold), "novel" (ratio < threshold) or "short" (fewer than n words).
  Strata are defined against the full train split, so the same lines are compared in every run and every
  training fraction.
  metrics["all"]    : CER/WER over every line (micro = primary, macro = secondary; see src.metrics)
  metrics["novel"]  : lines whose content is mostly NOT in the training text (best proxy for unseen content)
  metrics["seen"]   : lines whose content is mostly in the training text
Why: the split is writer-disjoint but not text-disjoint (measured: ~74-85% of validation/test lines are almost fully
covered by train text), so a single overall CER mixes handwriting generalization with remembered wording.
"""
from src.metrics import corpus_scores, score_pair
from src.text_overlap import line_ratio


def evaluate_predictions(rows, hyps, grams, n=4, threshold=0.5):
    if len(rows) != len(hyps):
        raise ValueError(f"{len(rows)} rows but {len(hyps)} predictions")
    per_line, idx = [], dict(seen=[], novel=[], short=[])
    for i, (r, h) in enumerate(zip(rows, hyps)):
        p = score_pair(r["text"], h)
        ratio = line_ratio(r["text"], grams, n)
        stratum = "short" if ratio is None else ("seen" if ratio >= threshold else "novel")
        idx[stratum].append(i)
        per_line.append(dict(file=r["file"], group_id=r["group_id"], writer_id=r["writer_id"], ref=r["text"], hyp=h,
                             char_edits=p["char_edits"], ref_chars=p["ref_chars"], word_edits=p["word_edits"],
                             ref_words=p["ref_words"],
                             cer=(p["char_edits"] / p["ref_chars"]) if p["ref_chars"] else None,
                             ngram_seen_ratio=None if ratio is None else round(ratio, 4), stratum=stratum))
    refs = [r["text"] for r in rows]
    sub = lambda ids: corpus_scores([refs[i] for i in ids], [hyps[i] for i in ids])
    metrics = dict(all=corpus_scores(refs, list(hyps)), novel=sub(idx["novel"]), seen=sub(idx["seen"]),
                   n_lines=len(rows), n_novel=len(idx["novel"]), n_seen=len(idx["seen"]), n_short=len(idx["short"]),
                   strata_rule=f"{n}-gram share vs full train text; seen if >= {threshold}, novel if < {threshold}, "
                               f"short if fewer than {n} words")
    return metrics, per_line
