"""Line dataset: manifest row -> (pixel array, label ids). Pure numpy/PIL logic, torch only for the Dataset base.

Pipeline per item (identical for all experiments; only the optional augmentation differs):
  strokes (pre-loaded once, small isolated stray strokes removed) -> [augment] -> render_canvas(H x W)
  -> normalize ((x/255 - mean)/std, 3 channels) ; label = tokenizer ids padded with -100.
Every InkML file is parsed ONCE when the dataset is built (parsing dominated the per-item cost before:
~85 ms per file vs ~12 ms to render a line). Strokes are kept as float32 arrays.
`augment(strokes, render, rng) -> PIL image` comes from src.augmentations; it is only ever given to the
TRAIN dataset (validation/test are never augmented). The older hooks stroke_transform / image_transform are
kept for tests and tools. Labels are NEVER truncated: a label longer than max_len raises.
"""
import csv
import functools
import os

import numpy as np

from src.preprocessing import parse_inkml_lines, render_canvas
from src.stray_strokes import find_isolated_small_strokes

try:
    from torch.utils.data import Dataset as _Base
except ImportError:  # keeps the pure functions importable/testable without torch
    _Base = object


def load_manifest(path, split=None):
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    return [r for r in rows if split is None or r["split"] == split]


def index_ink_files(ink_dir):
    idx = {}
    for dp, _, fs in os.walk(ink_dir):
        for fn in fs:
            if fn.lower().endswith(".inkml"):
                idx[fn[:-6]] = os.path.join(dp, fn)
    return idx


@functools.lru_cache(maxsize=48)
def _load_file(path):
    lines, _ = parse_inkml_lines(path)
    return {l.line_id: l.strokes for l in lines}


def clean_strokes(strokes, drop_stray=True):
    """float32 arrays; small isolated stray strokes removed (same rule for every split and experiment)."""
    st = [np.asarray(s, dtype=np.float32).reshape(-1, 2) for s in strokes]
    if drop_stray:
        flags = find_isolated_small_strokes(st)
        kept = [s for s, f in zip(st, flags) if not f]
        st = kept or st
    return st


def get_strokes(path, group_id, drop_stray=True):
    return clean_strokes(_load_file(path)[group_id], drop_stray)


def preload_strokes(rows, index, drop_stray=True):
    """{(file, group_id): [float32 (n,2) arrays]} for the given rows, parsing each file exactly once."""
    wanted = {}
    for r in rows:
        wanted.setdefault(r["file"], set()).add(r["group_id"])
    out = {}
    for stem, gids in wanted.items():
        lines, _ = parse_inkml_lines(index[stem])
        by_id = {l.line_id: l.strokes for l in lines}
        missing = gids - by_id.keys()
        if missing:
            raise KeyError(f"{stem}: group ids {sorted(missing)[:3]} not found in the InkML file")
        for g in gids:
            out[(stem, g)] = clean_strokes(by_id[g], drop_stray)
    return out


def image_to_array(img, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)):
    a = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    a = (a - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)
    return np.ascontiguousarray(a.transpose(2, 0, 1))


def encode_label(tok, text, max_len=160, ignore_index=-100):
    ids = tok(text, add_special_tokens=True)["input_ids"]
    if len(ids) > max_len:
        raise ValueError(f"label has {len(ids)} tokens > max_len={max_len}; refusing to truncate")
    return np.array(list(ids) + [ignore_index] * (max_len - len(ids)), dtype=np.int64)


def collate_numpy(items):
    return {"pixel_values": np.stack([i["pixel_values"] for i in items]),
            "labels": np.stack([i["labels"] for i in items]),
            "text": [i["text"] for i in items]}


def _worker_rng():
    """One numpy Generator per (worker) process, seeded from torch's per-worker seed (deterministic given the
    DataLoader generator), or from a fixed seed when torch is absent (tests)."""
    try:
        import torch
        seed = torch.initial_seed() % (2 ** 63)
    except ImportError:
        seed = 0
    return np.random.default_rng(seed)


class LineDataset(_Base):
    def __init__(self, rows, ink_dir, tokenizer, canvas=(96, 1536), max_len=160, drop_stray=True,
                 line_width=2.0, margin=4, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5),
                 stroke_transform=None, image_transform=None, augment=None):
        self.rows, self.tok, self.canvas, self.max_len = rows, tokenizer, tuple(canvas), max_len
        self.line_width, self.margin = line_width, margin
        self.mean, self.std = mean, std
        self.stroke_transform, self.image_transform, self.augment = stroke_transform, image_transform, augment
        index = index_ink_files(ink_dir)
        missing = sorted({r["file"] for r in rows if r["file"] not in index})
        if missing:
            raise FileNotFoundError(f"{len(missing)} manifest files not found under {ink_dir}, e.g. {missing[:3]}")
        self.strokes = preload_strokes(rows, index, drop_stray)
        self._rng, self._rng_pid = None, None

    def __len__(self):
        return len(self.rows)

    def render(self, strokes, **kw):
        args = dict(height=self.canvas[0], width=self.canvas[1], margin=self.margin, line_width=self.line_width)
        args.update(kw)
        return render_canvas(strokes, **args)

    def rng(self):
        if self._rng is None or self._rng_pid != os.getpid():
            self._rng, self._rng_pid = _worker_rng(), os.getpid()
        return self._rng

    def __getitem__(self, i):
        r = self.rows[i]
        st = self.strokes[(r["file"], r["group_id"])]
        if self.stroke_transform is not None:
            st = self.stroke_transform(st)
        if self.augment is not None:
            img = self.augment(st, self.render, self.rng())
        else:
            img = self.render(st)
        if self.image_transform is not None:
            img = self.image_transform(img)
        return {"pixel_values": image_to_array(img, self.mean, self.std),
                "labels": encode_label(self.tok, r["text"], self.max_len),
                "text": r["text"]}
