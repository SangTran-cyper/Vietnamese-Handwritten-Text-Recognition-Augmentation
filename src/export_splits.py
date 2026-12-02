"""Export the train/validation/test split by Writer_ID to outputs/splits (requirement: lists saved to files).

Reads the manifest written by src.data_validation and writes, per split:
  <split>_writers.txt  (one Writer_ID per line, sorted)
  <split>_lines.csv    (file, group_id, writer_id of every line)
plus splits_summary.json. Exits with code 1 (and writes nothing) if any Writer_ID occurs in more than one split.
CLI: python -m src.export_splits --manifest outputs/validation/manifest.csv --out_dir outputs/splits
"""
import argparse, collections, csv, json, os, sys


def check_and_group(rows):
    by_split = collections.defaultdict(list)
    owner = collections.defaultdict(set)
    for r in rows:
        by_split[r["split"]].append(r)
        owner[r["writer_id"]].add(r["split"])
    leak = {w: sorted(s) for w, s in owner.items() if len(s) > 1}
    return by_split, leak


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out_dir", default="outputs/splits")
    a = ap.parse_args(argv)
    from src.dataset import load_manifest
    by_split, leak = check_and_group(load_manifest(a.manifest))
    if leak:
        print(f"ERROR: {len(leak)} Writer_ID(s) in more than one split, e.g. {list(leak.items())[:5]}", file=sys.stderr)
        return 1
    os.makedirs(a.out_dir, exist_ok=True)
    summary = {}
    for sp, rs in sorted(by_split.items()):
        writers = sorted({r["writer_id"] for r in rs})
        with open(os.path.join(a.out_dir, f"{sp}_writers.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(writers) + "\n")
        with open(os.path.join(a.out_dir, f"{sp}_lines.csv"), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f); w.writerow(["file", "group_id", "writer_id"])
            w.writerows([[r["file"], r["group_id"], r["writer_id"]] for r in rs])
        summary[sp] = dict(n_writers=len(writers), n_lines=len(rs), n_files=len({r["file"] for r in rs}))
    summary["writer_overlap_between_splits"] = 0
    with open(os.path.join(a.out_dir, "splits_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
