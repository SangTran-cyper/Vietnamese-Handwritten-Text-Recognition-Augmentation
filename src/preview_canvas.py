"""Preview how lines look on candidate fixed-size canvases (what the model would actually see).

Picks lines at several aspect-ratio quantiles (median, p95, p99.5, max) plus a few random ones, renders
each at every candidate HxW with src.preprocessing.render_canvas, and writes canvas_preview.html
(images at TRUE pixel size, so legibility of tones/diacritics can be judged honestly).
Small isolated strokes (see src.stray_strokes) are dropped before rendering unless --keep_stray.
Usage:
  python -m src.preview_canvas --ink_dir data/InkData_line --manifest outputs/validation/manifest.csv
"""
import argparse, csv, html, os, random, sys

from src.preprocessing import parse_inkml_lines, render_canvas
from src.stray_strokes import find_isolated_small_strokes


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ink_dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out_dir", default="outputs/validation/canvas_preview")
    ap.add_argument("--sizes", nargs="+", default=["96x1536", "128x1024", "128x1536", "192x1536"])
    ap.add_argument("--n_random", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--line_width", type=float, default=2.0)
    ap.add_argument("--margin", type=int, default=4)
    ap.add_argument("--keep_stray", action="store_true")
    a = ap.parse_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)

    with open(a.manifest, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["aspect"] = float(r["width_px"]) / float(r["height_px"])
    order = sorted(range(len(rows)), key=lambda i: rows[i]["aspect"])
    q = lambda p: order[min(len(order) - 1, int(p * len(order)))]
    picks = [("aspect median", q(0.5)), ("aspect p95", q(0.95)), ("aspect p99.5", q(0.995)),
             ("aspect max", order[-1])]
    rng = random.Random(a.seed)
    picks += [("random", i) for i in rng.sample(range(len(rows)), min(a.n_random, len(rows)))]

    index = {}
    for dp, _, fs in os.walk(a.ink_dir):
        for fn in fs:
            if fn.lower().endswith(".inkml"):
                index[fn[:-6]] = os.path.join(dp, fn)
    sizes = [tuple(int(v) for v in s.split("x")) for s in a.sizes]
    items = []
    for k, (why, i) in enumerate(picks):
        r = rows[i]
        ln = {l.line_id: l for l in parse_inkml_lines(index[r["file"]])[0]}[r["group_id"]]
        st = ln.strokes; dropped = 0
        if not a.keep_stray:
            fl = find_isolated_small_strokes(st)
            dropped = sum(fl); st = [s for s, x in zip(st, fl) if not x] or st
        cells = []
        for (h, w) in sizes:
            fn = f"line{k:02d}_{h}x{w}.png"
            render_canvas(st, h, w, a.margin, a.line_width).save(os.path.join(a.out_dir, fn))
            tokens = (h // 16) * (w // 16) + 1
            cells.append(f'<div style="margin:6px 0"><small>{h}x{w} (encoder tokens {tokens})</small><br>'
                         f'<div style="overflow-x:auto"><img src="{fn}" style="border:1px solid #bbb"></div></div>')
        items.append(f'<div style="margin:22px 0"><div><b>{html.escape(why)}</b> aspect={r["aspect"]:.1f} '
                     f'chars={r["n_chars"]} | {html.escape(r["split"])} {html.escape(r["writer_id"])} '
                     f'{html.escape(r["file"])}#{html.escape(r["group_id"])} | stray strokes dropped: {dropped}</div>'
                     f'<div style="font-size:20px">{html.escape(r["text"])}</div>{"".join(cells)}</div>')
    with open(os.path.join(a.out_dir, "canvas_preview.html"), "w", encoding="utf-8") as f:
        f.write('<meta charset="utf-8"><body style="font-family:sans-serif">' + "\n".join(items))
    print(f"wrote {len(picks)} lines x {len(sizes)} sizes to {a.out_dir}/canvas_preview.html")
    return 0


if __name__ == "__main__":
    sys.exit(main())
