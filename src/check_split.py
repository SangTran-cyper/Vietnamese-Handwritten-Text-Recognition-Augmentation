"""Check an existing split list (e.g. VNOnDB ICFHR2018 dataSplit) for writer leakage.

Writer_ID is read from the <Writer_ID> tag INSIDE each InkML file - never guessed
from the file name (names in VNOnDB mix several conventions).

Usage:
  python -m src.check_split --ink_dir data/InkData_line \
      --split train=path/train.txt validation=path/val.txt test=path/test.txt
Exit code 1 if any writer appears in more than one split, or if listed files are missing.
"""
import argparse, collections, os, sys
import xml.etree.ElementTree as ET


def read_writer_id(path):
    """Writer_ID from the first (top-level) annotationXML; stops reading early."""
    for ev, el in ET.iterparse(path, events=("end",)):
        if el.tag.split("}")[-1] == "annotationXML":
            for c in el:
                if c.tag.split("}")[-1] == "Writer_ID":
                    return (c.text or "").strip()
            return ""
    return ""


def read_list(path):
    names = []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            s = line.strip()
            if s:
                names.append(s[:-6] if s.lower().endswith(".inkml") else s)
    return names


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ink_dir", required=True)
    ap.add_argument("--split", nargs="+", required=True, help="name=listfile")
    a = ap.parse_args(argv)

    index = {}
    for dp, _, fs in os.walk(a.ink_dir):
        for f in fs:
            if f.lower().endswith(".inkml"):
                index.setdefault(f[:-6], []).append(os.path.join(dp, f))
    dup_names = {k: v for k, v in index.items() if len(v) > 1}

    writers = collections.defaultdict(set)   # split -> writer ids
    owner = collections.defaultdict(set)     # writer -> splits
    missing, no_writer, counts = {}, {}, {}
    name_match = collections.Counter()  # diagnostic only
    for spec in a.split:
        name, lst = spec.split("=", 1)
        names = read_list(lst)
        counts[name] = (len(names), len(set(names)))
        missing[name], no_writer[name] = [], []
        for n in names:
            if n not in index:
                missing[name].append(n); continue
            w = read_writer_id(index[n][0])
            if not w:
                no_writer[name].append(n); continue
            writers[name].add(w); owner[w].add(name)
            parts = n.split('_')
            name_match[(name, len(parts) > 1 and 'id_' + parts[1] == w)] += 1

    print("== SPLIT REPORT ==")
    for name in writers.keys() | counts.keys():
        n, u = counts[name]
        print(f"{name}: listed={n} unique={u} matched_files={n-len(missing[name])} "
              f"missing={len(missing[name])} no_writer_tag={len(no_writer[name])} "
              f"writers={len(writers[name])}")
    for name in sorted(counts):
        print(f"  diagnostic {name}: file-name 2nd field == Writer_ID tag in "
              f"{name_match[(name, True)]} files, differs in {name_match[(name, False)]} (hypothesis check only)")
    leak = {w: sorted(s) for w, s in owner.items() if len(s) > 1}
    print(f"writers in >1 split: {len(leak)}")
    for w, s in sorted(leak.items())[:20]:
        print("  LEAK", w, s)
    if dup_names:
        print(f"WARNING: {len(dup_names)} file names occur more than once under ink_dir")
    bad = bool(leak) or any(missing.values()) or any(no_writer.values())
    if any(missing.values()):
        for k, v in missing.items():
            print(f"missing in {k} (first 5):", v[:5])
    print("RESULT:", "FAIL" if bad else "OK (no writer overlap among listed, matched files)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
