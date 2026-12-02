"""T2: label-preservation check of augmentation groups B, C, D on 100 random TRAIN lines.

For each group: copy its config with p_apply = 1.0 (so every image really is augmented), run src.aug_preview on the
same 100 lines (same seed -> same lines for every group), one augmented image per line, and write an empty
labelling sheet t2_sheet.csv to be filled in by hand.
Usage (CPU is enough):
  python -m src.t2_label_check --ink_dir data/InkData_line --manifest outputs/validation/manifest.csv
  -> outputs/t2/<group>/preview.html and outputs/t2/t2_sheet.csv
After filling the sheet:
  python -m src.t2_label_check --summarize outputs/t2/t2_sheet.csv
"""
import argparse, csv, glob, json, os, random, sys

from src.aug_preview import main as preview
from src.dataset import load_manifest

GROUPS = ("B", "C", "D")
ERR = ("mat_dau", "chap_than_chu", "lech_ky_tu_ben", "khac")


def make(a):
    rows = random.Random(a.seed).sample(load_manifest(a.manifest, "train"), a.n_lines)  # same draw as aug_preview
    with open(os.path.join(a.out, "lines.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f); w.writerow(["line", "file", "group_id", "text"])
        for i, r in enumerate(rows):
            w.writerow([f"l{i:02d}", r["file"], r["group_id"], r["text"]])
    for g in GROUPS:
        src = sorted(glob.glob(f"configs/aug_{g}_*.json"))[0]
        cfg = json.load(open(src, encoding="utf-8"))
        cfg["p_apply"] = 1.0
        cfg_path = os.path.join(a.out, f"aug_{g}_p1.json")
        json.dump(cfg, open(cfg_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        preview(["--ink_dir", a.ink_dir, "--manifest", a.manifest, "--aug", g, "--config", cfg_path,
                 "--n_lines", str(a.n_lines), "--k", "1", "--seed", str(a.seed), "--out_dir", os.path.join(a.out, g)])
    with open(os.path.join(a.out, "t2_sheet.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "line", "image", *ERR, "ghi_chu"])
        for g in GROUPS:
            for i in range(a.n_lines):
                w.writerow([g, f"l{i:02d}", f"{g}/l{i:02d}_1.png", *([""] * len(ERR)), ""])
    print(f"Fill {a.out}/t2_sheet.csv: put 1 in a column when the augmented image (compare with l??_0.png) shows that error.")


def summarize(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    blank = [r for r in rows if all(not r[e].strip() for e in ERR) and r.get("ghi_chu", "").strip() == "" ]
    print("group  n  " + "  ".join(ERR) + "  any_error")
    for g in GROUPS:
        rs = [r for r in rows if r["group"] == g]
        cnt = [sum(r[e].strip() == "1" for r in rs) for e in ERR]
        anyerr = sum(any(r[e].strip() == "1" for e in ERR) for r in rs)
        print(g, len(rs), *cnt, f"{anyerr} ({100 * anyerr / max(len(rs), 1):.0f}%)")
    print(f"({len(blank)} rows with no error mark and no note = counted as error-free)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ink_dir"); ap.add_argument("--manifest")
    ap.add_argument("--n_lines", type=int, default=100); ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default=os.path.join("outputs", "t2"))
    ap.add_argument("--summarize")
    a = ap.parse_args()
    if a.summarize:
        summarize(a.summarize); sys.exit(0)
    os.makedirs(a.out, exist_ok=True)
    make(a); sys.exit(0)
