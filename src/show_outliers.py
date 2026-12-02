"""Render the most extreme lines (by size / length / aspect ratio) from manifest.csv.

Usage:
  python -m src.show_outliers --ink_dir data/InkData_line \
      --manifest outputs/validation/manifest.csv --by height_px --top 8
  (--by: height_px | width_px | n_chars | aspect ; add --lowest for the smallest values)
Output: <out_dir>/outliers.html + PNGs. Read-only on the data.
"""
import argparse, csv, html, os, sys

from src.preprocessing import parse_inkml_lines, render_line


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ink_dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--by", default="height_px", choices=["height_px", "width_px", "n_chars", "aspect"])
    ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--lowest", action="store_true")
    ap.add_argument("--out_dir", default="outputs/validation/outliers")
    ap.add_argument("--px_per_unit", type=float, default=0.12)
    ap.add_argument("--line_width", type=int, default=3)
    a = ap.parse_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)

    with open(a.manifest, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    key = (lambda r: float(r["width_px"]) / float(r["height_px"])) if a.by == "aspect" \
        else (lambda r: float(r[a.by]))
    rows.sort(key=key, reverse=not a.lowest)

    index = {}
    for dp, _, fs in os.walk(a.ink_dir):
        for fn in fs:
            if fn.lower().endswith(".inkml"):
                index[fn[:-6]] = os.path.join(dp, fn)

    items = []
    for k, r in enumerate(rows[:a.top]):
        lines, _ = parse_inkml_lines(index[r["file"]])
        ln = {l.line_id: l for l in lines}[r["group_id"]]
        fn = f"outlier_{k:02d}.png"
        render_line(ln.strokes, a.px_per_unit, a.line_width).save(os.path.join(a.out_dir, fn))
        items.append(
            f'<div style="margin:16px 0"><div><b>{html.escape(r["split"])}</b> {html.escape(r["writer_id"])} '
            f'{html.escape(r["file"])}#{html.escape(r["group_id"])} | w={r["width_px"]} h={r["height_px"]} '
            f'chars={r["n_chars"]} strokes={r["n_strokes"]}</div>'
            f'<img src="{fn}" style="max-width:100%;border:1px solid #ccc">'
            f'<div style="font-size:20px">{html.escape(r["text"])}</div></div>')
    with open(os.path.join(a.out_dir, "outliers.html"), "w", encoding="utf-8") as f:
        f.write('<meta charset="utf-8"><body style="font-family:sans-serif">' + "\n".join(items))
    print(f"wrote {len(items)} outliers to {a.out_dir} (open outliers.html)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
