#!/usr/bin/env python3
"""Phase 1 - read-only survey of the VNOnDB data folder and the environment.

It does NOT modify data, and does NOT assume any layout: it only reports what exists.
Usage:
    python survey_data.py --root /path/to/data --out survey_report.json
"""
import argparse, collections, importlib, json, os, platform, random, sys

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
LABEL_EXT = {".txt", ".csv", ".tsv", ".json", ".jsonl", ".xml", ".inkml", ".xlsx"}


def tree(root, max_depth=3, max_entries=15):
    lines = []
    def walk(p, d):
        if d > max_depth:
            return
        try:
            names = sorted(os.listdir(p))
        except OSError as e:
            lines.append(f"{'  '*d}[cannot list {p}: {e}]"); return
        dirs = [n for n in names if os.path.isdir(os.path.join(p, n))]
        files = [n for n in names if not os.path.isdir(os.path.join(p, n))]
        for n in dirs[:max_entries]:
            lines.append(f"{'  '*d}{n}/  (dirs={sum(os.path.isdir(os.path.join(p,n,x)) for x in os.listdir(os.path.join(p,n)))}, files={sum(not os.path.isdir(os.path.join(p,n,x)) for x in os.listdir(os.path.join(p,n)))})")
            walk(os.path.join(p, n), d + 1)
        if len(dirs) > max_entries:
            lines.append(f"{'  '*d}... +{len(dirs)-max_entries} more dirs")
        for n in files[:max_entries]:
            lines.append(f"{'  '*d}{n}")
        if len(files) > max_entries:
            lines.append(f"{'  '*d}... +{len(files)-max_entries} more files")
    walk(root, 0)
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="survey_report.json")
    ap.add_argument("--img_sample", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    rep = {"root": a.root}
    ext_count = collections.Counter()
    imgs, labels = [], []
    for dp, _, fs in os.walk(a.root):
        for f in fs:
            e = os.path.splitext(f)[1].lower()
            ext_count[e] += 1
            full = os.path.join(dp, f)
            if e in IMG_EXT: imgs.append(full)
            if e in LABEL_EXT: labels.append(full)
    rep["extension_counts"] = dict(ext_count.most_common())
    rep["n_images"] = len(imgs)
    rep["n_label_like_files"] = len(labels)

    print("== TREE ==")
    t = tree(a.root); print("\n".join(t)); rep["tree"] = t

    # peek at label-like files (first 5 lines of up to 5 files, UTF-8)
    peeks = {}
    for p in random.Random(a.seed).sample(labels, min(5, len(labels))):
        try:
            with open(p, encoding="utf-8") as fh:
                peeks[p] = [next(fh, "").rstrip("\n") for _ in range(5)]
        except Exception as e:
            peeks[p] = f"[unreadable as utf-8: {e}]"
    rep["label_peek"] = peeks
    print("\n== LABEL PEEK =="); print(json.dumps(peeks, ensure_ascii=False, indent=1))

    # image check on a sample
    try:
        from PIL import Image
        bad, sizes, modes = [], [], collections.Counter()
        for p in random.Random(a.seed).sample(imgs, min(a.img_sample, len(imgs))):
            try:
                with Image.open(p) as im:
                    im.verify()
                with Image.open(p) as im:
                    sizes.append(im.size); modes[im.mode] += 1
            except Exception as e:
                bad.append((p, str(e)))
        rep["image_sample"] = {
            "checked": len(sizes) + len(bad), "corrupt": bad, "modes": dict(modes),
            "min_wh": [min(s[0] for s in sizes), min(s[1] for s in sizes)] if sizes else None,
            "max_wh": [max(s[0] for s in sizes), max(s[1] for s in sizes)] if sizes else None,
        }
        print("\n== IMAGE SAMPLE =="); print(json.dumps(rep["image_sample"], ensure_ascii=False, indent=1))
    except ImportError:
        print("Pillow not installed")

    # environment
    env = {"python": sys.version, "platform": platform.platform()}
    for m in ["torch", "transformers", "datasets", "PIL", "numpy", "pandas", "cv2",
              "jiwer", "editdistance", "accelerate", "sentencepiece", "pytest"]:
        try:
            env[m] = getattr(importlib.import_module(m), "__version__", "installed")
        except Exception:
            env[m] = None
    try:
        import torch
        env["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            env["gpu"] = torch.cuda.get_device_name(0)
            env["gpu_mem_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
    except Exception:
        pass
    rep["env"] = env
    print("\n== ENV =="); print(json.dumps(env, indent=1))

    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=2)
    print(f"\nSaved {a.out}")


if __name__ == "__main__":
    main()
