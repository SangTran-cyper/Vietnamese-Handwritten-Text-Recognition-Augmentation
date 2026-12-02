"""Nested, seeded training subsets (10/25/50/75/100 %) taken ONLY from the train split.

Rule (fixed for every experiment): sort train lines canonically by (file, group_id), shuffle that list once
with random.Random(seed), and take the first k = round(fraction * N) lines. Because the permutation is the same
for a given seed, every smaller subset is contained in every larger one (nested), independent of input order.
Sampling is at LINE level, so all/most writers stay present in small subsets (only lines per writer shrink);
sampling by writer would test a different question (writer diversity) and is deliberately not done here.

CLI: python -m src.fractions --manifest outputs/validation/manifest.csv --out_dir outputs/splits
writes train_frac_<pct>.csv (the exact lines of each level) and fractions_summary.json.
"""
import argparse, csv, json, os, random, sys

FRACTIONS = (0.10, 0.25, 0.50, 0.75, 1.00)


def nested_subset(rows, fraction, seed=42):
    if not 0 < fraction <= 1:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    canon = sorted(range(len(rows)), key=lambda i: (rows[i]["file"], rows[i]["group_id"]))
    perm = canon[:]
    random.Random(seed).shuffle(perm)
    k = max(1, int(fraction * len(rows) + 0.5))
    return [rows[i] for i in sorted(perm[:k])]


def subset_stats(rows):
    return dict(n_lines=len(rows), n_writers=len({r["writer_id"] for r in rows}),
                n_chars=sum(len(r["text"]) for r in rows))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out_dir", default="outputs/splits")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)
    from src.dataset import load_manifest
    train = load_manifest(a.manifest, "train")
    os.makedirs(a.out_dir, exist_ok=True)
    summary = dict(seed=a.seed, rule="canonical sort by (file, group_id), one shuffle, prefix of length round(f*N)",
                   n_train_lines=len(train), levels={})
    for f in FRACTIONS:
        sub = nested_subset(train, f, a.seed)
        pct = int(round(f * 100))
        with open(os.path.join(a.out_dir, f"train_frac_{pct}.csv"), "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh); w.writerow(["file", "group_id", "writer_id"])
            w.writerows([[r["file"], r["group_id"], r["writer_id"]] for r in sub])
        summary["levels"][str(pct)] = subset_stats(sub)
    with open(os.path.join(a.out_dir, "fractions_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
