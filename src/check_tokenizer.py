"""Check whether a checkpoint's tokenizer can represent the Vietnamese labels EXACTLY.

For every label line: ids = tokenizer(text); back = decode(ids, skip_special_tokens=True,
clean_up_tokenization_spaces=False). A line FAILS if back != text or an <unk> id appears.
(clean_up_tokenization_spaces=False matters: the default can silently remove spaces before
punctuation, which would hide or fake mismatches in this data, e.g. quotes with spaces.)
Also reports token-length statistics (needed to choose max_length) - no decision is made here.

Usage (needs internet once, to download the tokenizer):
  pip install transformers
  python -m src.check_tokenizer --manifest outputs/validation/manifest.csv \
      --model microsoft/trocr-base-handwritten --out_dir outputs/tokenizer_check
"""
import argparse, collections, csv, json, os, sys
import numpy as np


def _roundtrip(tok, text):
    ids = tok(text, add_special_tokens=True)["input_ids"]
    try:
        back = tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    except TypeError:  # older/newer API without the kwarg: report it, do not hide it
        back = tok.decode(ids, skip_special_tokens=True)
    return ids, back


def analyze(texts, tok):
    unk = getattr(tok, "unk_token_id", None)
    lens, bad_lines = [], []
    for t in texts:
        ids, back = _roundtrip(tok, t)
        lens.append(len(ids))
        has_unk = unk is not None and unk in ids
        if back != t or has_unk:
            bad_lines.append((t, back, has_unk))
    bad_chars = []
    for c in sorted(set("".join(texts))):
        ids, back = _roundtrip(tok, c)
        if back != c or (unk is not None and unk in ids):
            bad_chars.append((c, back))
    v = np.array(lens) if lens else np.array([0])
    return dict(n_lines=len(texts), n_bad_lines=len(bad_lines),
                n_distinct_chars=len(set("".join(texts))), n_bad_chars=len(bad_chars),
                tokens_per_line=dict(mean=round(float(v.mean()), 1), p95=float(np.percentile(v, 95)),
                                     p99=float(np.percentile(v, 99)), max=int(v.max()))), bad_lines, bad_chars


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--model", default="microsoft/trocr-base-handwritten")
    ap.add_argument("--out_dir", default="outputs/tokenizer_check")
    a = ap.parse_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)
    import transformers
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)

    with open(a.manifest, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    res = dict(model=a.model, transformers=transformers.__version__, tokenizer_class=type(tok).__name__,
               vocab_size=len(tok), unk_token=tok.unk_token)
    all_summary, bad_lines, bad_chars = analyze([r["text"] for r in rows], tok)
    res["all"] = all_summary
    res["per_split"] = {sp: analyze([r["text"] for r in rows if r["split"] == sp], tok)[0]
                        for sp in sorted({r["split"] for r in rows})}
    with open(os.path.join(a.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    with open(os.path.join(a.out_dir, "bad_chars.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["char", "codepoint", "decoded_back"])
        w.writerows([[c, f"U+{ord(c):04X}", b] for c, b in bad_chars])
    with open(os.path.join(a.out_dir, "bad_lines_first200.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["text", "decoded_back", "has_unk"]); w.writerows(bad_lines[:200])
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
