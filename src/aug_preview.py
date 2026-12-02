"""Visual check of augmentation BEFORE training (required): original + K augmented versions of N TRAIN lines.

Also counts, per augmented image, inked pixels in the outermost row/column of the canvas ("border ink"); a
non-zero share means ink may have been clipped and the parameters should be reconsidered.
Usage (CPU is enough):
  python -m src.aug_preview --ink_dir data/InkData_line --manifest outputs/validation/manifest.csv --aug B
  (--aug B|C|D, --config defaults to configs/aug_<group>_*.json; output outputs/aug_preview/<group>/preview.html)
"""
import argparse, glob, html, json, os, random, sys

import numpy as np

from src.augmentations import build_augmenter, load_config
from src.dataset import index_ink_files, load_manifest, preload_strokes
from src.preprocessing import render_canvas


def border_ink(img):
    a = np.asarray(img)
    return bool((a[0] < 128).any() or (a[-1] < 128).any() or (a[:, 0] < 128).any() or (a[:, -1] < 128).any())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ink_dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--aug", required=True, choices=["B", "C", "D", "BD"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--canvas", default="96x1536")
    ap.add_argument("--n_lines", type=int, default=6)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", default=None)
    a = ap.parse_args(argv)
    cfg_path = a.config or sorted(glob.glob(f"configs/aug_{a.aug}_*.json"))[0]
    cfg = load_config(cfg_path)
    aug = build_augmenter(a.aug, cfg)
    H, W = (int(v) for v in a.canvas.split("x"))
    out = a.out_dir or os.path.join("outputs", "aug_preview", a.aug)
    os.makedirs(out, exist_ok=True)
    rows = random.Random(a.seed).sample(load_manifest(a.manifest, "train"), a.n_lines)
    strokes = preload_strokes(rows, index_ink_files(a.ink_dir))
    render = lambda st, **kw: render_canvas(st, **dict(dict(height=H, width=W), **kw))
    rng = np.random.default_rng(a.seed)
    items, n_img, n_border = [], 0, 0
    for i, r in enumerate(rows):
        st = strokes[(r["file"], r["group_id"])]
        cells = []
        for k in range(a.k + 1):
            img = render(st) if k == 0 else aug(st, render, rng)
            fn = f"l{i:02d}_{k}.png"; img.save(os.path.join(out, fn))
            b = border_ink(img)
            if k:
                n_img += 1; n_border += b
            label = "original" if k == 0 else f"augmented {k}" + (" | BORDER INK" if b else "")
            cells.append(f'<div><small>{label}</small><br><img src="{fn}" style="border:1px solid #bbb"></div>')
        items.append(f'<div style="margin:18px 0"><b>{html.escape(r["file"])}#{html.escape(r["group_id"])}</b>'
                     f'<div style="font-size:20px">{html.escape(r["text"])}</div>{"".join(cells)}</div>')
    with open(os.path.join(out, "preview.html"), "w", encoding="utf-8") as f:
        f.write('<meta charset="utf-8"><body style="font-family:sans-serif">'
                f'<h3>Group {a.aug} — {html.escape(cfg_path)}</h3><pre>{html.escape(json.dumps(cfg, ensure_ascii=False, indent=1))}</pre>'
                + "\n".join(items))
    print(f"{n_img} augmented images, {n_border} with ink on the canvas border -> {out}/preview.html")
    return 0


if __name__ == "__main__":
    sys.exit(main())
