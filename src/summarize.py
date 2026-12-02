"""Build the comparison table from what runs ACTUALLY wrote (nothing is filled in by hand).

For every outputs/runs/<name>/ with a config.json it reads status.json, log.jsonl and metrics_test.json.
Missing files/values stay empty in the table; a failed or unfinished run is listed with its status.
best_epoch = epoch with the lowest validation CER (micro) in log.jsonl (the checkpoint train.py kept).
CLI: python -m src.summarize --runs outputs/runs --out outputs/summary/summary.csv
"""
import argparse, csv, json, os, sys

COLS = ["name", "status", "aug", "fraction", "seed", "canvas", "epochs_run", "best_epoch",
        "best_val_cer", "best_val_wer", "best_val_cer_novel", "test_cer", "test_wer", "test_cer_novel",
        "test_wer_novel", "test_cer_seen", "n_test", "n_test_novel", "n_val", "sec_total", "stopped", "error"]


def _load(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def summarize_run(run_dir):
    cfg = _load(os.path.join(run_dir, "config.json"))
    if cfg is None:
        return None
    st = _load(os.path.join(run_dir, "status.json")) or {}
    row = dict(name=os.path.basename(run_dir.rstrip("/\\")), status=st.get("status", "unfinished"),
               aug=cfg.get("aug"), fraction=cfg.get("fraction"), seed=cfg.get("seed"), canvas=cfg.get("canvas"),
               sec_total=st.get("sec_total"), stopped=st.get("stopped"), error=st.get("error"))
    log_path = os.path.join(run_dir, "log.jsonl")
    if os.path.exists(log_path):
        with open(log_path, encoding="utf-8") as f:
            recs = [json.loads(l) for l in f if l.strip()]
        scored = [r for r in recs if r.get("val_cer_micro") is not None]
        row["epochs_run"] = len(recs)
        if scored:
            b = min(scored, key=lambda r: r["val_cer_micro"])
            row.update(best_epoch=b["epoch"], best_val_cer=b["val_cer_micro"], best_val_wer=b.get("val_wer_micro"),
                       best_val_cer_novel=b.get("val_cer_novel"), n_val=b.get("n_val"))
    m = _load(os.path.join(run_dir, "metrics_test.json"))
    if m:
        row.update(test_cer=m["all"]["cer_micro"], test_wer=m["all"]["wer_micro"],
                   test_cer_novel=m["novel"]["cer_micro"], test_wer_novel=m["novel"]["wer_micro"],
                   test_cer_seen=m["seen"]["cer_micro"], n_test=m["n_lines"], n_test_novel=m["n_novel"])
    return row


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="outputs/runs")
    ap.add_argument("--out", default="outputs/summary/summary.csv")
    a = ap.parse_args(argv)
    rows = []
    if os.path.isdir(a.runs):
        for name in sorted(os.listdir(a.runs)):
            r = summarize_run(os.path.join(a.runs, name))
            if r:
                rows.append(r)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    fmt = lambda v: "" if v is None else (f"{v:.4f}" if isinstance(v, float) else str(v))
    show = ["name", "status", "epochs_run", "best_epoch", "best_val_cer", "best_val_cer_novel", "test_cer", "test_wer"]
    print(" | ".join(show))
    for r in rows:
        print(" | ".join(fmt(r.get(c)) for c in show))
    print(f"{len(rows)} run(s) -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
