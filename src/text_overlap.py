"""How much of the validation/test CONTENT was already seen in the training text (independent of line breaks).

The split is writer-disjoint but many writers copied the same source paragraphs, so the same sentences appear in
train and test cut into different lines. Exact-line matching therefore under-counts. Here:
  * train paragraphs are rebuilt by joining the lines of each (file, paragraph index P from group id tg_P_L) in order,
    so word n-grams can cross the old line breaks;
  * every validation/test line gets ratio = share of its word n-grams (default n=4, on normalized text) that occur
    in the training n-gram set; lines with fewer than n words get ratio None.
Outputs (out_dir): overlap_summary.json, overlap_lines.csv (per line ratio). Read-only on the data.
CLI: python -m src.text_overlap --manifest outputs/validation/manifest.csv --out_dir outputs/validation/overlap
"""
import argparse, collections, csv, json, os, sys

from src.metrics import normalize_text


def _gkey(gid):
    try:
        _, p, l = gid.split("_")
        return (int(p), int(l))
    except ValueError:
        return (10 ** 9, 0)


def ngrams(words, n):
    return [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]


def train_ngram_set(train_rows, n=4):
    groups = collections.defaultdict(list)
    for r in train_rows:
        groups[(r["file"], _gkey(r["group_id"])[0])].append(r)
    grams = set()
    for rows in groups.values():
        words = []
        for r in sorted(rows, key=lambda r: _gkey(r["group_id"])):
            words += normalize_text(r["text"]).split(" ")
        grams.update(ngrams(words, n))
    return grams


def line_ratio(text, grams, n=4):
    g = ngrams(normalize_text(text).split(" "), n)
    return (sum(x in grams for x in g) / len(g)) if g else None


def summarize(ratios):
    v = [x for x in ratios if x is not None]
    pct = lambda f: round(sum(f(x) for x in v) / len(v), 3) if v else None
    return dict(n_lines=len(ratios), n_scored=len(v), mean_ratio=round(sum(v) / len(v), 3) if v else None,
                share_ge_0_9=pct(lambda x: x >= 0.9), share_ge_0_5=pct(lambda x: x >= 0.5),
                share_lt_0_5=pct(lambda x: x < 0.5), share_lt_0_2=pct(lambda x: x < 0.2))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out_dir", default="outputs/validation/overlap")
    ap.add_argument("--n", type=int, default=4)
    a = ap.parse_args(argv)
    from src.dataset import load_manifest
    os.makedirs(a.out_dir, exist_ok=True)
    rows = load_manifest(a.manifest)
    train = [r for r in rows if r["split"] == "train"]
    grams = train_ngram_set(train, a.n)
    summary = dict(n=a.n, n_train_ngrams=len(grams), splits={})
    train_ids = {r["file"].split("_", 2)[2] for r in train if r["file"].count("_") >= 2}
    with open(os.path.join(a.out_dir, "overlap_lines.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["split", "file", "group_id", "ngram_seen_ratio"])
        for sp in ("validation", "test"):
            rs = [r for r in rows if r["split"] == sp]
            ratios = [line_ratio(r["text"], grams, a.n) for r in rs]
            for r, x in zip(rs, ratios):
                w.writerow([sp, r["file"], r["group_id"], "" if x is None else round(x, 4)])
            s = summarize(ratios)
            tr_texts = {normalize_text(r["text"]) for r in train}
            s["exact_line_in_train"] = round(sum(normalize_text(r["text"]) in tr_texts for r in rs) / len(rs), 3)
            ids = {r["file"].split("_", 2)[2] for r in rs if r["file"].count("_") >= 2}
            s["distinct_source_ids"] = len(ids)
            s["source_ids_also_in_train"] = len(ids & train_ids)
            summary["splits"][sp] = s
    summary["distinct_source_ids_train"] = len(train_ids)
    with open(os.path.join(a.out_dir, "overlap_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
