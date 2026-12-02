"""Training-time augmentation for experiments B, C and D (experiment A uses none).

Every augmenter is called as  aug(strokes, render, rng) -> PIL grayscale image  where
  strokes : list of float32 (n, 2) arrays (online trajectory of one text line, stray strokes already removed)
  render  : the dataset's renderer, render(strokes, line_width=..., fill=..., align=...) -> fixed-size canvas
  rng     : numpy Generator (one per DataLoader worker, seeded from torch -> reproducible for a given seed)
All parameters come from a JSON config (configs/aug_*.json) and are copied verbatim into each run's config.json.

Which level each group works on (this is what Chapter 3 must state):
  B  "global"  : ONE transform for the whole line. Geometric part (rotation, x-shear, vertical aspect change,
                 scale and position) is applied to the point coordinates of the whole line before rasterization,
                 which is equivalent to a global affine warp of the image but cannot clip ink at the borders.
                 Stroke width and the photometric part (ink/background gray level, Gaussian noise) act on the
                 whole rendered image.
  C  "local, raster": smooth elastic displacement inside 1-3 small horizontal windows of the RENDERED image
                 (cv2.remap). It never sees the online strokes, so it only approximates stroke deformation.
  BD (supplementary E1): D's stroke-level perturbation first, then the full B transformation (configs/aug_BD.json).
  Ddia (supplementary E5) is group D whose small strokes get a stronger, constrained move (configs/aug_Ddia.json).
  Bgeo (supplementary E4) is group B with only the geometric part (configs/aug_Bgeo.json): no stroke width,
                 no intensity, no noise.
  D  "stroke-level, online (inspired by SlA/FgAA)": acts on the online trajectories (InkML points) before
                 rasterization: a small random affine per stroke and a smooth perturbation of control points
                 taken along each stroke's arc length. It does NOT fit Bezier curves, does NOT decompose glyphs
                 into components and does NOT run any (Bayesian) policy search; parameters are fixed by hand
                 and checked visually with src.aug_preview. It must be described as "inspired by", not as a
                 reproduction of SlA or FgAA.
Small strokes (size < small_stroke_frac * text-band height, i.e. mostly diacritics and dots) only get a tiny
translation in D, so they stay attached to their letter.
"""
import json
import math

import numpy as np
from PIL import Image

from src.stray_strokes import text_band_height

AUG_GROUPS = ("none", "B", "C", "D", "BD")


def _u(rng, lo_hi):
    lo, hi = lo_hi
    return float(rng.uniform(lo, hi))


def _all_points(strokes):
    return np.concatenate([np.asarray(s, dtype=np.float64).reshape(-1, 2) for s in strokes], axis=0)


# ------------------------------------------------------------------ B: global
def global_affine(strokes, rotate_deg, shear_x_deg, scale_y):
    """One 2x2 linear map for the whole line, about its centroid (x-shear = slant change)."""
    c = _all_points(strokes).mean(axis=0)
    t = math.radians(rotate_deg)
    rot = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    shear = np.array([[1.0, math.tan(math.radians(shear_x_deg))], [0.0, 1.0]])
    scale = np.array([[1.0, 0.0], [0.0, scale_y]])
    m = rot @ shear @ scale
    return [((np.asarray(s, dtype=np.float64) - c) @ m.T + c).astype(np.float32) for s in strokes]


def photometric(img, ink_gray, background_gray, noise_sigma, rng):
    """Map ink (0) -> ink_gray and background (255) -> background_gray linearly, then add Gaussian noise."""
    a = np.asarray(img, dtype=np.float32) / 255.0
    out = ink_gray + a * (background_gray - ink_gray)
    if noise_sigma > 0:
        out = out + rng.normal(0.0, noise_sigma, size=out.shape)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="L")


class GlobalAug:
    def __init__(self, cfg):
        self.cfg = cfg

    def __call__(self, strokes, render, rng):
        c = self.cfg
        if rng.random() >= c["p_apply"]:
            return render(strokes)
        kw = {}
        g = c.get("geometric")
        if g and rng.random() < g["p"]:
            strokes = global_affine(strokes, _u(rng, (-g["rotate_deg"], g["rotate_deg"])),
                                    _u(rng, (-g["shear_x_deg"], g["shear_x_deg"])), _u(rng, g["scale_y"]))
            kw["fill"] = _u(rng, g["fill"])
            kw["align"] = (float(rng.uniform(0, 1)), float(rng.uniform(0, 1)))
        w = c.get("stroke_width")
        if w and rng.random() < w["p"]:
            kw["line_width"] = _u(rng, w["range"])
        img = render(strokes, **kw)
        p = c.get("photometric")
        if p and rng.random() < p["p"]:
            img = photometric(img, _u(rng, p["ink_gray"]), _u(rng, p["background_gray"]),
                              _u(rng, p["noise_sigma"]), rng)
        return img


# ------------------------------------------------------------------ C: local, raster
def _cv2():
    import cv2
    cv2.setNumThreads(0)        # no OpenCV thread pool inside DataLoader worker processes
    return cv2


def _smooth_field(shape, sigma, rng):
    cv2 = _cv2()
    f = rng.normal(0.0, 1.0, size=shape).astype(np.float32)
    k = int(2 * round(3 * sigma) + 1)
    f = cv2.GaussianBlur(f, (k, k), sigma)
    m = float(np.abs(f).max())
    return f / m if m > 0 else f


def local_elastic(img, n_regions, region_width_px, alpha_px, sigma_px, rng):
    """Elastic displacement restricted to n_regions horizontal windows centred on inked columns.
    The field is normalized so that |displacement| <= alpha_px everywhere (outside the windows it is 0)."""
    cv2 = _cv2()
    a = np.asarray(img, dtype=np.uint8)
    h, w = a.shape
    ink_cols = np.where((a < 128).any(axis=0))[0]
    if len(ink_cols) == 0:
        return img
    mask = np.zeros(w, dtype=np.float32)
    xs = np.arange(w, dtype=np.float32)
    for i in range(n_regions):
        cx = float(rng.choice(ink_cols))
        half = region_width_px[i] / 2.0
        win = np.clip(1.0 - np.abs(xs - cx) / half, 0.0, 1.0)
        mask = np.maximum(mask, 0.5 - 0.5 * np.cos(np.pi * win))          # smooth (raised-cosine) window
    dx = _smooth_field((h, w), sigma_px, rng) * alpha_px * mask[None, :]
    dy = _smooth_field((h, w), sigma_px, rng) * alpha_px * mask[None, :]
    gx, gy = np.meshgrid(xs, np.arange(h, dtype=np.float32))
    out = cv2.remap(a, gx + dx, gy + dy, interpolation=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    return Image.fromarray(out, mode="L")


class LocalRasterAug:
    def __init__(self, cfg):
        self.cfg = cfg

    def __call__(self, strokes, render, rng):
        img = render(strokes)
        c = self.cfg
        if rng.random() >= c["p_apply"]:
            return img
        e = c["local_elastic"]
        n = int(rng.integers(e["n_regions"][0], e["n_regions"][1] + 1))
        width = img.size[0]
        widths = [_u(rng, e["region_width_frac"]) * width for _ in range(n)]
        return local_elastic(img, n, widths, _u(rng, e["alpha_px"]), _u(rng, e["sigma_px"]), rng)


# ------------------------------------------------------------------ D: stroke-level, online
def stroke_affine(s, rotate_deg, scale, shift):
    c = s.mean(axis=0)
    t = math.radians(rotate_deg)
    rot = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]]) * scale
    return (s - c) @ rot.T + c + shift


def control_point_jitter(s, spacing, sigma, rng):
    """Displace control points placed every `spacing` units of arc length by N(0, sigma) and interpolate the
    displacement linearly along arc length to every point (end points included)."""
    if len(s) < 3:
        return s
    seg = np.sqrt((np.diff(s, axis=0) ** 2).sum(axis=1))
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    total = arc[-1]
    if total <= 0:
        return s
    n_ctrl = max(2, int(math.ceil(total / spacing)) + 1)
    ctrl = np.linspace(0.0, total, n_ctrl)
    d = rng.normal(0.0, sigma, size=(n_ctrl, 2))
    return s + np.stack([np.interp(arc, ctrl, d[:, 0]), np.interp(arc, ctrl, d[:, 1])], axis=1)


class StrokeAug:
    def __init__(self, cfg):
        self.cfg = cfg

    def __call__(self, strokes, render, rng):
        return render(self.transform(strokes, rng))

    def transform(self, strokes, rng):
        """The stroke-level part only: returns the (possibly) perturbed strokes, not an image. Same random draws, in
        the same order, as the original __call__, so results of group D are unchanged by this refactor."""
        c = self.cfg
        if rng.random() >= c["p_apply"]:
            return strokes
        arrs = [np.asarray(s, dtype=np.float64).reshape(-1, 2) for s in strokes]
        h = text_band_height(arrs)
        a, j = c["per_stroke_affine"], c["control_point_jitter"]
        out = []
        dia = c.get("diacritic")                      # only in configs/aug_Ddia.json (supplementary E5)
        if dia:
            is_small = [max(s.max(axis=0) - s.min(axis=0)) < c["small_stroke_frac"] * h for s in arrs]
            large_x = [(s[:, 0].min(), s[:, 0].max()) for s, sm in zip(arrs, is_small) if not sm]
        for s in arrs:
            ext = s.max(axis=0) - s.min(axis=0)
            small = max(ext) < c["small_stroke_frac"] * h
            shift = rng.normal(0.0, a["shift_frac"] * h, size=2)
            if small and dia:
                if rng.random() < dia["p_stroke"]:
                    s = diacritic_move(s, dia, h, large_x, rng)
            elif small:
                s = s + np.clip(shift, -a["shift_frac"] * h, a["shift_frac"] * h)
            else:
                if rng.random() < a["p_stroke"]:
                    s = stroke_affine(s, _u(rng, (-a["rotate_deg"], a["rotate_deg"])), _u(rng, a["scale"]),
                                      np.clip(shift, -a["shift_frac"] * h, a["shift_frac"] * h))
                if rng.random() < j["p_stroke"]:
                    s = control_point_jitter(s, j["spacing_frac"] * h, j["sigma_frac"] * h, rng)
            out.append(s.astype(np.float32))
        return out


def diacritic_move(s, dia, h, large_x, rng):
    """Supplementary E5: move one small stroke (diacritic, dot) more strongly than group D does: rotation and scale
    about its own centre, then a shift of up to dx_frac*h horizontally and dy_frac*h vertically. Constraint: the
    centre must stay inside the horizontal extent of the nearest large stroke (the letter it belongs to); if it
    leaves it, it is clamped back. Lines without large strokes only get the rotation/scale."""
    ctr = (s.max(axis=0) + s.min(axis=0)) / 2.0
    t = np.deg2rad(_u(rng, (-dia["rotate_deg"], dia["rotate_deg"])))
    k = _u(rng, dia["scale"])
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]) * k
    out = (s - ctr) @ R.T + ctr
    d = np.array([_u(rng, (-dia["dx_frac"], dia["dx_frac"])), _u(rng, (-dia["dy_frac"], dia["dy_frac"]))]) * h
    new_ctr = ctr + d
    if large_x:
        x0, x1 = min(large_x, key=lambda r: 0.0 if r[0] <= ctr[0] <= r[1] else min(abs(ctr[0] - r[0]), abs(ctr[0] - r[1])))
        new_ctr[0] = min(max(new_ctr[0], x0), x1)
    return out + (new_ctr - ctr)


# ------------------------------------------------------------------ BD: D then B (supplementary experiment E1)
class StrokeThenGlobalAug:
    """Supplementary group BD: the stroke-level perturbation of D is applied to the online strokes first, then the
    whole-line transformation of B (geometry, stroke width, intensity, noise) to the result. Each part keeps its own
    p_apply from its own config, so a line can get D only, B only, both, or neither."""

    def __init__(self, cfg):
        self.d = StrokeAug(cfg["D"])
        self.b = GlobalAug(cfg["B"])

    def __call__(self, strokes, render, rng):
        return self.b(self.d.transform(strokes, rng), render, rng)


# ------------------------------------------------------------------ factory
_CLASSES = {"B": GlobalAug, "C": LocalRasterAug, "D": StrokeAug, "BD": StrokeThenGlobalAug}
_REQUIRED = {"B": ["p_apply"], "C": ["p_apply", "local_elastic"],
             "D": ["p_apply", "per_stroke_affine", "control_point_jitter", "small_stroke_frac"], "BD": ["B", "D"]}


def load_config(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def build_augmenter(group, cfg):
    """None for group 'none'; otherwise the augmenter. Refuses a config written for another group."""
    if group == "none":
        return None
    if group not in _CLASSES:
        raise ValueError(f"unknown augmentation group {group!r}; expected one of {AUG_GROUPS}")
    if cfg.get("group") != group:
        raise ValueError(f"config is for group {cfg.get('group')!r}, not {group!r}")
    missing = [k for k in _REQUIRED[group] if k not in cfg]
    if missing:
        raise KeyError(f"augmentation config for {group} is missing {missing}")
    if group == "BD":
        for part in ("B", "D"):
            sub = cfg[part]
            if sub.get("group") != part:
                raise ValueError(f"BD config: part {part!r} has group {sub.get('group')!r}")
            miss = [k for k in _REQUIRED[part] if k not in sub]
            if miss:
                raise KeyError(f"BD config: part {part} is missing {miss}")
    return _CLASSES[group](cfg)
