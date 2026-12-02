"""InkML (VNOnDB line level) -> parsed record -> rasterized line image.

Verified on real files (20140603_0003_BCCTC, 20160411_0082_9129_1):
  * Writer_ID is in the top-level <annotationXML>.
  * One file = many <traceGroup> (one per text line); transcription = <Tg_Truth>.
  * Each <trace> is "x y, x y, ..." (2 values per point, repeated points, no timestamps).
NOT verified yet: units of x/y (px_per_unit is a config value), behaviour on all 255 files
(run data_validation.py).
"""
import unicodedata
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np
from PIL import Image, ImageDraw

Point = Tuple[float, float]


class InkmlError(ValueError):
    pass


@dataclass
class InkLine:
    writer_id: str
    text: str
    gt_file: str
    strokes: List[List[Point]]
    meta: dict = field(default_factory=dict)
    line_id: str = ""

    @property
    def text_is_nfc(self) -> bool:
        return unicodedata.is_normalized("NFC", self.text)


def _local(tag: str) -> str:
    return tag.split("}")[-1]


def _parse_trace(txt: str) -> List[Point]:
    pts: List[Point] = []
    for chunk in (txt or "").split(","):
        nums = chunk.split()
        if not nums:
            continue
        if len(nums) < 2:
            raise InkmlError(f"bad trace point: {chunk!r}")
        p = (float(nums[0]), float(nums[1]))
        if not pts or pts[-1] != p:  # drop consecutive duplicates only
            pts.append(p)
    return pts


def parse_inkml_lines(path: str):
    """Parse one VNOnDB InkML file -> (lines, issues).

    Verified on two real files: each file has ONE top-level <annotationXML>
    (Writer_ID, Gt_File_Name) and MANY top-level <traceGroup> (26 and 33 seen),
    each = one text line with its own <Tg_Truth> and direct <trace> children.
    Groups that cannot be used are reported in `issues` as (group_id, reason),
    never silently dropped. The label text is kept exactly as stored.
    """
    root = ET.parse(path).getroot()
    meta, groups = {}, []
    for child in root:
        name = _local(child.tag)
        if name == "annotationXML":
            for e in child:
                meta[_local(e.tag)] = (e.text or "").strip()
        elif name == "traceGroup":
            groups.append(child)
    writer = meta.get("Writer_ID", "")
    if not writer:
        raise InkmlError(f"{path}: missing Writer_ID")
    if not groups:
        raise InkmlError(f"{path}: no traceGroup")
    lines, issues = [], []
    for g in groups:
        gid = g.get("id", "")
        truth, traces, nested = None, [], False
        for e in g:
            n = _local(e.tag)
            if n == "annotationXML":
                for t in e:
                    if _local(t.tag) == "Tg_Truth":
                        truth = t.text
            elif n == "trace":
                traces.append(_parse_trace(e.text))
            elif n == "traceGroup":
                nested = True
        if nested:
            issues.append((gid, "nested_traceGroup")); continue
        if truth is None or not truth.strip():
            issues.append((gid, "empty_or_missing_truth")); continue
        strokes = [t for t in traces if t]
        if not strokes:
            issues.append((gid, "no_points")); continue
        lines.append(InkLine(writer, truth, meta.get("Gt_File_Name", ""), strokes, meta, gid))
    return lines, issues


def parse_inkml(path: str) -> InkLine:
    """Strict helper for single-line files (tests/fixtures): exactly one valid line."""
    lines, issues = parse_inkml_lines(path)
    if issues or len(lines) != 1:
        raise InkmlError(f"{path}: expected exactly 1 valid line, got {len(lines)} (issues={issues})")
    return lines[0]


def render_line(strokes: List[List[Point]], px_per_unit: float = 0.12,
                line_width: int = 3, margin: int = 8) -> Image.Image:
    """Rasterize strokes to a grayscale image (black ink on white).

    px_per_unit is a CONFIG value, not a fact about the data: the coordinate
    unit has not been verified. Same scale for every sample (no per-line
    height normalization), so relative sizes of letters/diacritics are kept.
    """
    xs = [p[0] for s in strokes for p in s]
    ys = [p[1] for s in strokes for p in s]
    x0, y0 = min(xs), min(ys)
    w = int((max(xs) - x0) * px_per_unit) + 2 * margin + 1
    h = int((max(ys) - y0) * px_per_unit) + 2 * margin + 1
    img = Image.new("L", (w, h), 255)
    d = ImageDraw.Draw(img)
    for s in strokes:
        pts = [((x - x0) * px_per_unit + margin, (y - y0) * px_per_unit + margin) for x, y in s]
        if len(pts) == 1:
            x, y = pts[0]; r = line_width / 2
            d.ellipse([x - r, y - r, x + r, y + r], fill=0)
        else:
            d.line(pts, fill=0, width=line_width, joint="curve")
    return img


def render_canvas(strokes, height: int = 96, width: int = 1536, margin: int = 4,
                  line_width: float = 2.0, supersample: int = 3, fill: float = 1.0,
                  align=(0.0, 0.5)) -> Image.Image:
    """Render strokes DIRECTLY onto a fixed height x width grayscale canvas (no later resize).

    Aspect ratio is preserved: scale = fill * min(inner_h/ink_h, inner_w/ink_w), so the ink always fits
    inside the margins (nothing can be clipped). `align` = (ax, ay) in [0, 1] places the ink inside the
    remaining free space: (0, 0.5) = left-aligned, vertically centred (the default, used without augmentation).
    Strokes may be lists of (x, y) or numpy arrays of shape (n, 2). Drawn at `supersample`x and
    box-averaged down for anti-aliasing. height/width should be multiples of 16 (ViT patch size).
    """
    arrs = [np.asarray(s, dtype=np.float64).reshape(-1, 2) for s in strokes]
    allp = np.concatenate(arrs, axis=0)
    x0, y0 = allp.min(axis=0)
    wu, hu = allp.max(axis=0) - (x0, y0)
    inner_h, inner_w = height - 2 * margin, width - 2 * margin
    cand = [v for v in (inner_h / hu if hu > 0 else None, inner_w / wu if wu > 0 else None) if v]
    sc = (min(cand) if cand else 1.0) * float(fill)
    ss = supersample
    free_x, free_y = max(inner_w - wu * sc, 0.0), max(inner_h - hu * sc, 0.0)
    ox = (margin + float(align[0]) * free_x) * ss
    oy = (margin + float(align[1]) * free_y) * ss
    big = Image.new("L", (width * ss, height * ss), 255)
    d = ImageDraw.Draw(big)
    lw = max(1, round(line_width * ss))
    for a in arrs:
        pts = (a - (x0, y0)) * (sc * ss) + (ox, oy)
        if len(pts) == 1:
            x, y = pts[0]; r = lw / 2
            d.ellipse([x - r, y - r, x + r, y + r], fill=0)
        else:
            d.line([tuple(p) for p in pts.tolist()], fill=0, width=lw, joint="curve")
    return big.resize((width, height), Image.Resampling.BOX)
