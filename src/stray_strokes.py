"""DIAGNOSTIC ONLY: find small, isolated strokes that inflate a line's bounding box.

Nothing in the data is modified or removed. A stroke is flagged when BOTH hold:
  small    : max(width, height) of its bbox <= small * H_ref
  isolated : the nearest OTHER stroke bbox is farther than k_gap * H_ref
             (Chebyshev gap between boxes; a diacritic above a letter has gap ~ 0 so it is not flagged)
H_ref = p90 - p10 of the y-coordinates of all ink points of the line (robust "text band" height).
Defaults small=1.0, k_gap=2.0 are starting values to be judged by eye (red strokes in the html).

Usage:
  python -m src.stray_strokes --ink_dir data/InkData_line --manifest outputs/validation/manifest.csv
Outputs in --out_dir: stray_report.csv, summary.json, stray.html (+png, flagged strokes in red).
"""
import argparse, collections, csv, html, json, os, sys
import numpy as np
from PIL import Image, ImageDraw

from src.preprocessing import parse_inkml_lines


def text_band_height(strokes):
    """Robust height of the text band: p90 - p10 of all y coordinates (at least 1)."""
    ys = np.concatenate([np.asarray(s, dtype=np.float64).reshape(-1, 2)[:, 1] for s in strokes])
    return max(float(np.percentile(ys, 90) - np.percentile(ys, 10)), 1.0)


def find_isolated_small_strokes(strokes, k_gap=2.0, small=1.0):
    n = len(strokes)
    if n < 2:
        return [False] * n
    arrs = [np.asarray(s, dtype=np.float64).reshape(-1, 2) for s in strokes]
    bb = np.array([[a[:, 0].min(), a[:, 0].max(), a[:, 1].min(), a[:, 1].max()] for a in arrs])
    h_ref = text_band_height(arrs)
    size = np.maximum(bb[:, 1] - bb[:, 0], bb[:, 3] - bb[:, 2])
    gx = np.maximum(0.0, np.maximum(bb[:, None, 0], bb[None, :, 0]) - np.minimum(bb[:, None, 1], bb[None, :, 1]))
    gy = np.maximum(0.0, np.maximum(bb[:, None, 2], bb[None, :, 2]) - np.minimum(bb[:, None, 3], bb[None, :, 3]))
    gap = np.maximum(gx, gy)
    np.fill_diagonal(gap, np.inf)
    nearest = gap.min(axis=1)
    return [bool(size[i] <= small * h_ref and nearest[i] > k_gap * h_ref) for i in range(n)]


def _extent(strokes, keep=None):
    pts = [p for i, s in enumerate(strokes) if keep is None or keep[i] for p in s]
    if not pts:
        return 0.0, 0.0
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return max(xs) - min(xs), max(ys) - min(ys)


def render_marked(strokes, flags, px, lw):
    xs = [p[0] for s in strokes for p in s]; ys = [p[1] for s in strokes for p in s]
    x0, y0, m = min(xs), min(ys), 8
    img = Image.new("RGB", (int((max(xs) - x0) * px) + 2 * m + 1, int((max(ys) - y0) * px) + 2 * m + 1), "white")
    d = ImageDraw.Draw(img)
    for s, fl in zip(strokes, flags):
        pts = [((x - x0) * px + m, (y - y0) * px + m) for x, y in s]
        col = (220, 0, 0) if fl else (0, 0, 0)
        if len(pts) == 1:
            x, y = pts[0]; d.ellipse([x - lw, y - lw, x + lw, y + lw], fill=col)
        else:
            d.line(pts, fill=col, width=(lw + 2 if fl else lw), joint="curve")
    return img


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ink_dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out_dir", default="outputs/validation/stray")
    ap.add_argument("--k_gap", type=float, default=2.0)
    ap.add_argument("--small", type=float, default=1.0)
    ap.add_argument("--px_per_unit", type=float, default=0.12)
    ap.add_argument("--line_width", type=int, default=3)
    ap.add_argument("--show", type=int, default=10)
    a = ap.parse_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)

    index = {}
    for dp, _, fs in os.walk(a.ink_dir):
        for fn in fs:
            if fn.lower().endswith(".inkml"):
                index[fn[:-6]] = os.path.join(dp, fn)
    with open(a.manifest, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    by_file = collections.defaultdict(list)
    for r in rows:
        by_file[r["file"]].append(r)

    rep, cache_strokes = [], {}
    h_all, h_core, ar_all, ar_core = [], [], [], []
    per_split = collections.defaultdict(lambda: [0, 0])  # lines, affected
    for stem, rs in by_file.items():
        lines = {l.line_id: l for l in parse_inkml_lines(index[stem])[0]}
        for r in rs:
            st = lines[r["group_id"]].strokes
            fl = find_isolated_small_strokes(st, a.k_gap, a.small)
            wa, ha = _extent(st); wc, hc = _extent(st, [not x for x in fl]) if any(fl) else (wa, ha)
            h_all.append(ha * a.px_per_unit); h_core.append(hc * a.px_per_unit)
            ar_all.append(wa / max(ha, 1)); ar_core.append(wc / max(hc, 1))
            per_split[r["split"]][0] += 1
            if any(fl):
                per_split[r["split"]][1] += 1
                rep.append(dict(file=stem, group_id=r["group_id"], split=r["split"], writer_id=r["writer_id"],
                                n_flagged=sum(fl), n_strokes=len(st),
                                width_px_all=round(wa * a.px_per_unit), width_px_core=round(wc * a.px_per_unit),
                                height_px_all=round(ha * a.px_per_unit), height_px_core=round(hc * a.px_per_unit),
                                text=r["text"]))
                cache_strokes[(stem, r["group_id"])] = (st, fl)

    cols = ["file", "group_id", "split", "writer_id", "n_flagged", "n_strokes", "width_px_all",
            "width_px_core", "height_px_all", "height_px_core", "text"]
    with open(os.path.join(a.out_dir, "stray_report.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(cols); w.writerows([[r[c] for c in cols] for r in rep])

    def q(v):
        v = np.array(v); return {k: round(float(x), 1) for k, x in
                                 zip(["p50", "p95", "p99", "max"], [np.median(v), np.percentile(v, 95), np.percentile(v, 99), v.max()])}
    summary = dict(params=dict(k_gap=a.k_gap, small=a.small), lines=len(rows), lines_affected=len(rep),
                   per_split={k: dict(lines=v[0], affected=v[1]) for k, v in per_split.items()},
                   height_px_all=q(h_all), height_px_core=q(h_core),
                   aspect_all=q(ar_all), aspect_core=q(ar_core),
                   note="diagnostic only; no stroke was removed from any data")
    with open(os.path.join(a.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    items = []
    for k, r in enumerate(sorted(rep, key=lambda r: r["height_px_all"] - r["height_px_core"], reverse=True)[:a.show]):
        st, fl = cache_strokes[(r["file"], r["group_id"])]
        fn = f"stray_{k:02d}.png"
        render_marked(st, fl, a.px_per_unit, a.line_width).save(os.path.join(a.out_dir, fn))
        items.append(f'<div style="margin:16px 0"><div><b>{html.escape(r["split"])}</b> {html.escape(r["writer_id"])} '
                     f'{html.escape(r["file"])}#{html.escape(r["group_id"])} | flagged {r["n_flagged"]}/{r["n_strokes"]} | '
                     f'h {r["height_px_all"]} -> {r["height_px_core"]}</div>'
                     f'<img src="{fn}" style="max-width:100%;border:1px solid #ccc">'
                     f'<div style="font-size:20px">{html.escape(r["text"])}</div></div>')
    with open(os.path.join(a.out_dir, "stray.html"), "w", encoding="utf-8") as f:
        f.write('<meta charset="utf-8"><body style="font-family:sans-serif">' + "\n".join(items))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
