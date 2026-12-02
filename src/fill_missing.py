"""Numbers still missing in the thesis (Bảng 4.1 and Bảng 4.2).

1) Characters per split after normalization (Bảng 4.2, column "Ký tự sau chuẩn hóa"):
     python -m src.fill_missing chars outputs/validation/manifest.csv
2) GPU hours of a set of runs (Bảng 4.1): every status.json found under the given folder(s) is listed
   with its run folder, epochs and hours; smoke_runs are skipped. Point it at the folder(s) holding only
   the 12 exploratory runs and check that exactly those 12 are listed.
     python -m src.fill_missing gpu <folder> [<folder> ...]
"""
import glob, json, os, sys

from src.dataset import load_manifest
from src.metrics import normalize_text


def chars(manifest):
    rows = load_manifest(manifest)
    tot = 0
    for sp in sorted({r["split"] for r in rows}):
        rs = [r for r in rows if r["split"] == sp]
        n = sum(len(normalize_text(r["text"])) for r in rs)
        tot += n
        print(f"{sp:12s} {len(rs):6d} dong  {n:9,d} ky tu sau chuan hoa".replace(",", "."))
    print(f"{'tong':12s} {len(rows):6d} dong  {tot:9,d} ky tu sau chuan hoa".replace(",", "."))
    print("(dong test phai la 1.634 dong / 111.393 ky tu; neu khac thi chua dien vao khoa luan)")


def gpu(folders):
    fs = sorted({f for d in folders for f in glob.glob(os.path.join(d, "**", "status.json"), recursive=True)
                 if "smoke_runs" not in f.replace("\\", "/")})
    tot = 0.0
    for f in fs:
        s = json.load(open(f, encoding="utf-8"))
        h = s.get("sec_total", 0) / 3600
        tot += h
        print(f"{os.path.basename(os.path.dirname(f)):24s} epochs={s.get('epochs_run')!s:3s} {h:6.2f} gio   {f}")
    print(f"{len(fs)} lan chay, tong {tot:.1f} gio".replace(".", ","))


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "chars":
        chars(sys.argv[2])
    elif len(sys.argv) >= 3 and sys.argv[1] == "gpu":
        gpu(sys.argv[2:])
    else:
        print(__doc__)
