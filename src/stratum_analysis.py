"""Extra analyses that need no GPU (instructor feedback, Nov 2026). Reads only saved predictions_test.csv files.

  1. Holm correction of the six writer-level comparisons of the full test set (aggregate.writer_paired).
  2. The same writer-level comparison restricted to the novel stratum (lines with n-gram seen ratio < 0.5),
     for writers with at least --min_novel_lines novel lines.
  3. A line-level comparison on the novel stratum (paired over the 349 lines; per line, edits and characters are
     pooled over the seeds) with a bootstrap over lines; lines of one writer are not independent, so this is
     reported only as a supplement.
  4. Character error classes (src.error_analysis) per stratum, averaged over seeds (Table 4.7 on novel / seen).
  5. How the novel stratum is distributed over writers, and novel vs seen CER inside the same writer.

Usage:
  python -m src.stratum_analysis --inputs <dirs or zips with runs> --out_dir outputs/report_novel
Only 100% data runs are used (tier 1). Seeds common to both groups are pooled, as in aggregate.py.
"""
import argparse, collections, csv, itertools, math, os, random, statistics, sys

from src.aggregate import find_run_dirs, load_all, sign_test, wilcoxon_signed_rank, _write_csv
from src.error_analysis import CLASSES, DIACRITIC_CLASSES, char_error_breakdown
from src.metrics import normalize_text

PAIRS = (("B", "A"), ("C", "A"), ("D", "A"), ("C", "B"), ("D", "B"), ("D", "C"))


# ------------------------------------------------------------------ statistics
def holm(pvalues):
    """Holm-Bonferroni adjusted p-values, same order as the input; None stays None."""
    idx = [i for i, p in enumerate(pvalues) if p is not None]
    m = len(idx)
    order = sorted(idx, key=lambda i: pvalues[i])
    adj = [None] * len(pvalues)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, min(1.0, (m - k) * pvalues[i]))
        adj[i] = running
    return adj


def wilcoxon_exact(diffs):
    """Exact two-sided Wilcoxon signed-rank p (zeros dropped, average ranks for ties) by enumerating all 2^n sign
    patterns; used when n <= 20. Returns (n, p)."""
    d = [x for x in diffs if x != 0]
    n = len(d)
    if n == 0:
        return 0, None
    if n > 20:
        return n, wilcoxon_signed_rank(d)["p"]
    order = sorted(range(n), key=lambda i: abs(d[i]))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(d[order[j + 1]]) == abs(d[order[i]]):
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2.0 + 1.0
        i = j + 1
    total = sum(ranks)
    w_obs = sum(r for r, x in zip(ranks, d) if x > 0)
    dev_obs = abs(w_obs - total / 2.0)
    count = 0
    for signs in itertools.product((0, 1), repeat=n):
        w = sum(r for r, s in zip(ranks, signs) if s)
        if abs(w - total / 2.0) >= dev_obs - 1e-9:
            count += 1
    return n, count / 2 ** n


def bootstrap_units(units_x, units_y, n_boot=2000, seed=0):
    """units_*: list of (edits, chars) aligned by unit. 95% CI of pooled CER_x - CER_y, resampling units."""
    n = len(units_x)
    rng = random.Random(seed)
    diffs = []
    for _ in range(n_boot):
        s = [rng.randrange(n) for _ in range(n)]
        ex = sum(units_x[i][0] for i in s); cx = sum(units_x[i][1] for i in s)
        ey = sum(units_y[i][0] for i in s); cy = sum(units_y[i][1] for i in s)
        diffs.append(ex / cx - ey / cy)
    diffs.sort()
    return diffs[int(0.025 * n_boot)], diffs[min(n_boot - 1, int(0.975 * n_boot))]


# ------------------------------------------------------------------ loading predictions
def read_predictions(run_dir):
    p = os.path.join(run_dir, "predictions_test.csv")
    if not os.path.isfile(p):
        raise FileNotFoundError(p)
    with open(p, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["char_edits"] = int(r["char_edits"]); r["ref_chars"] = int(r["ref_chars"])
        r["word_edits"] = int(r["word_edits"]); r["ref_words"] = int(r["ref_words"])
    return rows


def tier1_predictions(runs):
    """{group: {seed: rows}} for complete 100% runs."""
    out = collections.defaultdict(dict)
    for r in runs:
        if r["complete"] and r["fraction"] == 1.0:
            out[r["group"]][r["seed"]] = read_predictions(r["dir"])
    return out


def _key(row):
    return (row["file"], row["group_id"])


def pooled(rows_by_seed, stratum, by):
    """Pool edits/chars over seeds for lines of a stratum, grouped by 'writer' or 'line'."""
    acc = collections.defaultdict(lambda: [0, 0])
    for rows in rows_by_seed:
        for r in rows:
            if stratum and r["stratum"] != stratum:
                continue
            k = r["writer_id"] if by == "writer" else _key(r)
            acc[k][0] += r["char_edits"]; acc[k][1] += r["ref_chars"]
    return {k: tuple(v) for k, v in acc.items()}


# ------------------------------------------------------------------ analyses
def compare(preds, stratum, by, min_lines=1, pairs=PAIRS, n_boot=2000):
    rows = []
    for x, y in pairs:
        if x not in preds or y not in preds:
            continue
        seeds = sorted(set(preds[x]) & set(preds[y]))
        px = pooled([preds[x][s] for s in seeds], stratum, by)
        py = pooled([preds[y][s] for s in seeds], stratum, by)
        units = sorted(set(px) & set(py))
        if by == "writer" and min_lines > 1:
            n_lines = collections.Counter(r["writer_id"] for r in preds[x][seeds[0]]
                                          if not stratum or r["stratum"] == stratum)
            units = [u for u in units if n_lines[u] >= min_lines]
        ux = [px[u] for u in units]; uy = [py[u] for u in units]
        d = [a[0] / a[1] - b[0] / b[1] for a, b in zip(ux, uy)]
        better = sum(v < 0 for v in d); worse = sum(v > 0 for v in d)
        cer_x = sum(a for a, _ in ux) / sum(c for _, c in ux)
        cer_y = sum(a for a, _ in uy) / sum(c for _, c in uy)
        lo, hi = bootstrap_units(ux, uy, n_boot=n_boot)
        n_nz, p_w = wilcoxon_exact(d)
        rows.append(dict(stratum=stratum or "all", unit=by, x=x, y=y, seeds=" ".join(map(str, seeds)),
                         n_units=len(units), cer_x=cer_x, cer_y=cer_y, diff=cer_x - cer_y, ci_low=lo, ci_high=hi,
                         x_better=better, x_worse=worse, equal=len(d) - better - worse,
                         median_diff=statistics.median(d) if d else None, p_wilcoxon=p_w,
                         p_sign=sign_test(better, worse)))
    adj = holm([r["p_wilcoxon"] for r in rows])
    for r, a in zip(rows, adj):
        r["p_holm"] = a
    return rows


def error_classes(preds, stratum):
    out = []
    for g in sorted(preds):
        per_seed = []
        for s, rows in sorted(preds[g].items()):
            tot = collections.Counter()
            n_lines = n_correct = chars = 0
            for r in rows:
                if stratum and r["stratum"] != stratum:
                    continue
                n_lines += 1; chars += r["ref_chars"]
                n_correct += normalize_text(r["ref"]) == normalize_text(r["hyp"])
                c, _ = char_error_breakdown(r["ref"], r["hyp"])
                tot.update(c)
            sub = {k: tot[k] for k in CLASSES}
            dia = sum(tot[k] for k in DIACRITIC_CLASSES)
            edits = sum(sub.values()) + tot["insertion"] + tot["deletion"]
            per_seed.append(dict(n_lines=n_lines, ref_chars=chars, correct=n_correct, **{f"sub_{k}": v for k, v in sub.items()},
                                 insertions=tot["insertion"], deletions=tot["deletion"], edits=edits, diacritic=dia))
        row = dict(stratum=stratum or "all", group=g, n_seeds=len(per_seed))
        for k in per_seed[0]:
            row[k] = statistics.fmean(p[k] for p in per_seed)
        row["diacritic_share"] = row["diacritic"] / row["edits"] if row["edits"] else None
        out.append(row)
    return out


def novel_distribution(preds):
    g = sorted(preds)[0]
    s = sorted(preds[g])[0]
    rows = preds[g][s]
    cnt = collections.Counter((r["writer_id"], r["stratum"]) for r in rows)
    writers = sorted({w for w, st in cnt if st == "novel"}, key=lambda w: -cnt[(w, "novel")])
    out = []
    for w in writers:
        row = dict(writer_id=w, novel_lines=cnt[(w, "novel")], seen_lines=cnt[(w, "seen")], short_lines=cnt[(w, "short")])
        for grp in sorted(preds):
            for st in ("novel", "seen"):
                e = c = 0
                for rows_s in preds[grp].values():
                    for r in rows_s:
                        if r["writer_id"] == w and r["stratum"] == st:
                            e += r["char_edits"]; c += r["ref_chars"]
                row[f"cer_{st}_{grp}"] = e / c if c else None
        out.append(row)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--out_dir", default=os.path.join("outputs", "report_novel"))
    ap.add_argument("--min_novel_lines", type=int, default=20)
    ap.add_argument("--n_boot", type=int, default=2000)
    a = ap.parse_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)
    runs = load_all(a.inputs, os.path.join(a.out_dir, "_unzipped"))
    preds = tier1_predictions(runs)
    if not preds:
        print("No complete 100% runs with predictions_test.csv found."); return 1
    full = compare(preds, None, "writer", n_boot=a.n_boot)
    nov_all = compare(preds, "novel", "writer", n_boot=a.n_boot)
    nov_min = compare(preds, "novel", "writer", min_lines=a.min_novel_lines, n_boot=a.n_boot)
    nov_line = compare(preds, "novel", "line", n_boot=a.n_boot)
    _write_csv(os.path.join(a.out_dir, "writer_paired_holm.csv"), full)
    _write_csv(os.path.join(a.out_dir, "novel_writer_paired.csv"), nov_all + nov_min)
    _write_csv(os.path.join(a.out_dir, "novel_line_paired.csv"), nov_line)
    _write_csv(os.path.join(a.out_dir, "error_classes_by_stratum.csv"),
               error_classes(preds, None) + error_classes(preds, "novel") + error_classes(preds, "seen"))
    _write_csv(os.path.join(a.out_dir, "novel_writers.csv"), novel_distribution(preds))
    for name, rows in (("all lines, writer level", full), ("novel, all writers", nov_all),
                       (f"novel, writers with >= {a.min_novel_lines} lines", nov_min), ("novel, line level", nov_line)):
        print(f"\n== {name}")
        for r in rows:
            print(f"{r['x']} vs {r['y']}: n={r['n_units']} diff={100 * r['diff']:+.2f} "
                  f"[{100 * r['ci_low']:+.2f}; {100 * r['ci_high']:+.2f}] {r['x_better']}/{r['x_worse']}/{r['equal']} "
                  f"pW={r['p_wilcoxon']:.3g} pHolm={r['p_holm']:.3g}")
    print("\nwritten to", a.out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
