"""Print the real structure of one or more InkML files (read-only).

Usage:  python -m src.inspect_inkml data/InkData_line/20140603_0003_BCCTC.inkml [more files]
Reports: well-formedness, number of traceGroups (top-level / nested), traces per group,
Tg_Truth of every group (first 15), number of values per trace point, Writer_ID.
"""
import sys, unicodedata
import xml.etree.ElementTree as ET


def loc(t):
    return t.split("}")[-1]


def inspect(path):
    print("=" * 70); print(path)
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as e:
        print("XML PARSE ERROR:", e); return
    meta = {}
    for ch in root:
        if loc(ch.tag) == "annotationXML":
            meta = {loc(e.tag): (e.text or "").strip() for e in ch}
    print("Writer_ID:", meta.get("Writer_ID"), "| Gt_File_Name:", meta.get("Gt_File_Name"))
    print("root children:", sorted({loc(c.tag) for c in root}))

    groups = [e for e in root.iter() if loc(e.tag) == "traceGroup"]
    top = [c for c in root if loc(c.tag) == "traceGroup"]
    print(f"traceGroups total={len(groups)} top-level={len(top)} nested={len(groups)-len(top)}")
    n_vals = set()
    for e in root.iter():
        if loc(e.tag) == "trace" and e.text:
            for chunk in e.text.split(","):
                if chunk.split():
                    n_vals.add(len(chunk.split()))
    print("values per trace point:", sorted(n_vals))
    print("traces total:", sum(1 for e in root.iter() if loc(e.tag) == "trace"))
    for i, g in enumerate(groups[:15]):
        truth = None
        for a in g:
            if loc(a.tag) == "annotationXML":
                for t in a:
                    if loc(t.tag) == "Tg_Truth":
                        truth = t.text
        direct = sum(1 for c in g if loc(c.tag) == "trace")
        sub = sum(1 for c in g if loc(c.tag) == "traceGroup")
        nfc = unicodedata.is_normalized("NFC", truth) if truth else None
        print(f"  group[{i}] id={g.get('id')} direct_traces={direct} subgroups={sub} NFC={nfc} truth={truth!r}")
    if len(groups) > 15:
        print(f"  ... +{len(groups)-15} more groups")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        inspect(p)
