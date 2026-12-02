"""Scan ALL InkML files, build a line-level manifest, and report data problems.

Does not modify the data. Outputs (in --out_dir):
  manifest.csv        one row per usable text line (file, group id, writer, split, text, size...)
  issues.csv          every file/group that could not be used, with the reason
  chars.csv           character inventory of the labels (for the tokenizer check)
  summary.json        counts per split, writers, label length, rendered-size stats
  samples.html + png  random rendered lines next to their labels (eyeball image-label alignment)
Exit code 1 if a writer occurs in more than one split, a file is unassigned/failed, or a file in a list is missing.

Usage:
  python -m src.data_validation --ink_dir data/InkData_line \
     --split train=.../train_set.txt validation=.../validation_set.txt test=.../test_set.txt \
     --out_dir outputs/validation --render_samples 12
"""
import argparse, collections, csv, html, json, os, random, sys, unicodedata
import numpy as np

from src.check_split import read_list
from src.preprocessing import InkmlError, parse_inkml_lines, render_line


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ink_dir", required=True)
    ap.add_argument("--split", nargs="+", required=True, help="name=listfile")
    ap.add_argument("--out_dir", default="outputs/validation")
    ap.add_argument("--render_samples", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--px_per_unit", type=float, default=0.12)
    ap.add_argument("--line_width", type=int, default=3)
    a = ap.parse_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)

    index = {}
    for dp, _, fs in os.walk(a.ink_dir):
        for f in fs:
            if f.lower().endswith(".inkml"):
                index.setdefault(f[:-6], os.path.join(dp, f))
    split_of, listed_missing = {}, []
    for spec in a.split:
        name, lst = spec.split("=", 1)
        for n in read_list(lst):
            if n in split_of and split_of[n] != name:
                listed_missing.append((n, f"listed in both {split_of[n]} and {name}"))
            split_of[n] = name
            if n not in index:
                listed_missing.append((n, f"listed in {name} but file not found"))

    rows, issues = [], []
    for n, why in listed_missing:
        issues.append((n, "", why))
    for stem in sorted(index):
        sp = split_of.get(stem)
        if sp is None:
            issues.append((stem, "", "file not in any split list"))
            continue
        try:
            lines, bad = parse_inkml_lines(index[stem])
        except Exception as e:  # report, never hide
            issues.append((stem, "", f"parse error: {type(e).__name__}: {e}")); continue
        for gid, why in bad:
            issues.append((stem, gid, why))
        for ln in lines:
            xs = [p[0] for s in ln.strokes for p in s]; ys = [p[1] for s in ln.strokes for p in s]
            wu, hu = max(xs) - min(xs), max(ys) - min(ys)
            t = ln.text
            rows.append(dict(
                file=stem, group_id=ln.line_id, split=sp, writer_id=ln.writer_id, text=t,
                n_chars=len(t), n_words=len(t.split()), n_strokes=len(ln.strokes),
                n_points=sum(len(s) for s in ln.strokes),
                width_px=round(wu * a.px_per_unit + 17), height_px=round(hu * a.px_per_unit + 17),
                is_nfc=unicodedata.is_normalized("NFC", t),
                edge_or_double_space=(t != t.strip() or "  " in t)))

    def write_csv(name, header, data):
        with open(os.path.join(a.out_dir, name), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f); w.writerow(header); w.writerows(data)

    cols = ["file", "group_id", "split", "writer_id", "text", "n_chars", "n_words", "n_strokes",
            "n_points", "width_px", "height_px", "is_nfc", "edge_or_double_space"]
    write_csv("manifest.csv", cols, [[r[c] for c in cols] for r in rows])
    write_csv("issues.csv", ["file", "group_id", "reason"], issues)

    chars = collections.Counter(c for r in rows for c in r["text"])
    write_csv("chars.csv", ["char", "codepoint", "count", "unicode_name"],
              [[c, f"U+{ord(c):04X}", k, unicodedata.name(c, "?")] for c, k in chars.most_common()])

    owner = collections.defaultdict(set)
    for r in rows:
        owner[r["writer_id"]].add(r["split"])
    leak = {w: sorted(s) for w, s in owner.items() if len(s) > 1}

    per = {}
    for sp in sorted({r["split"] for r in rows}):
        rs = [r for r in rows if r["split"] == sp]
        per[sp] = dict(files=len({r["file"] for r in rs}), lines=len(rs),
                       writers=len({r["writer_id"] for r in rs}),
                       total_chars=sum(r["n_chars"] for r in rs),
                       total_words=sum(r["n_words"] for r in rs))
    def stats(key):
        v = np.array([r[key] for r in rows]) if rows else np.array([0])
        return dict(min=float(v.min()), p50=float(np.median(v)), p95=float(np.percentile(v, 95)),
                    max=float(v.max()))
    summary = dict(files_found=len(index), per_split=per, total_lines=len(rows),
                   n_issues=len(issues), writers_in_multiple_splits=leak,
                   labels_not_nfc=sum(not r["is_nfc"] for r in rows),
                   labels_edge_or_double_space=sum(r["edge_or_double_space"] for r in rows),
                   distinct_chars=len(chars),
                   n_chars_stats=stats("n_chars"), width_px_stats=stats("width_px"),
                   height_px_stats=stats("height_px"),
                   render_config=dict(px_per_unit=a.px_per_unit, line_width=a.line_width,
                                      note="px_per_unit is a config value, unit of coordinates unverified"))
    with open(os.path.join(a.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    if a.render_samples and rows:
        pick = random.Random(a.seed).sample(rows, min(a.render_samples, len(rows)))
        cache, items = {}, []
        for k, r in enumerate(pick):
            if r["file"] not in cache:
                cache = {r["file"]: {l.line_id: l for l in parse_inkml_lines(index[r["file"]])[0]}}
            ln = cache[r["file"]][r["group_id"]]
            fn = f"sample_{k:02d}.png"
            render_line(ln.strokes, a.px_per_unit, a.line_width).save(os.path.join(a.out_dir, fn))
            items.append(f'<div style="margin:12px 0"><div><b>{html.escape(r["split"])}</b> '
                         f'{html.escape(r["writer_id"])} {html.escape(r["file"])}#{html.escape(r["group_id"])}</div>'
                         f'<img src="{fn}"><div style="font-size:20px">{html.escape(r["text"])}</div></div>')
        with open(os.path.join(a.out_dir, "samples.html"), "w", encoding="utf-8") as f:
            f.write('<meta charset="utf-8"><body style="font-family:sans-serif">' + "\n".join(items))

    print("== DATA VALIDATION ==")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"issues: {len(issues)} (see issues.csv)")
    bad = bool(leak) or bool(issues)
    print("RESULT:", "FAIL - read issues.csv / leak list" if bad else "OK")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
