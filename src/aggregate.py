"""Aggregate finished runs from one or more Kaggle result archives into the tables and figures for Chapter 4.

Inputs: results_*.zip files (as downloaded from the Kaggle Output tab) and/or directories. Every directory that
contains a config.json and whose parent folder is named "runs" is one run (smoke runs live in "smoke_runs" and are
ignored). Only runs with status "completed" and a metrics_test.json enter the tables; all others are listed in the
report as incomplete. Nothing is filled in or estimated: a missing value stays empty.

Outputs in --out_dir:
  runs_all.csv            one row per run found (any status)
  tier1_summary.csv       100% data: per group, mean and sample std over the seeds that exist (std empty if 1 seed)
  fractions_summary.csv   per group x training fraction (seed 42 only, the single seed of tier 2)
  error_classes.csv       per group: error counts by class, mean over the 100%-data seeds
  writer_paired.csv       per pair of groups: per-writer comparison on the 60 test writers (see below)
  writer_cer_long.csv     per group x writer: CER pooled over the seeds used for that group
  report.md               the tables above in Markdown + a list of what is missing
  fig_*.png               figures (only if matplotlib is installed)

Writer-level comparison (the unit of generalization is the unseen writer): for groups X and Y, take the seeds both
have at 100% data; per writer, pool character edits and reference characters over those seeds; d = CER_X - CER_Y.
Reported: writers better / worse / equal, mean and median d, Wilcoxon signed-rank test (two-sided, zero differences
dropped, average ranks for ties, normal approximation with tie correction), exact two-sided sign test, and a
writer-level bootstrap 95% interval (2000 resamples of writers, seed 0) for the difference of pooled micro CER.
p-values are raw (no correction for the number of pairs compared); say so when reporting them.
CLI: python -m src.aggregate --inputs results_s42.zip results_s43.zip ... --out_dir outputs/report
"""
import argparse, csv, glob, itertools, json, math, os, random, re, statistics, sys, zipfile

GROUP_OF_AUG = {"none": "A", "B": "B", "C": "C", "D": "D", "BD": "BD"}
GROUPS = ("A", "B", "C", "D")
EXPECTED_TIER1_SEEDS = (42, 43, 44)
EXPECTED_FRACTIONS = (0.1, 0.25, 0.5, 0.75, 1.0)
CLASSES = ("case_only", "tone_mark", "vowel_mark", "tone_and_vowel", "d_dbar", "other")


# ------------------------------------------------------------------ statistics (pure Python, tested)
def wilcoxon_signed_rank(diffs):
    """Two-sided Wilcoxon signed-rank test, normal approximation with tie correction; zeros dropped.
    Returns dict(n, w_plus, w_minus, z, p) or n only if fewer than 1 non-zero difference."""
    d = [x for x in diffs if x != 0]
    n = len(d)
    if n == 0:
        return dict(n=0, w_plus=None, w_minus=None, z=None, p=None)
    order = sorted(range(n), key=lambda i: abs(d[i]))
    ranks = [0.0] * n
    tie_term, i = 0.0, 0
    while i < n:
        j = i
        while j + 1 < n and abs(d[order[j + 1]]) == abs(d[order[i]]):
            j += 1
        r = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = r
        t = j - i + 1
        tie_term += t ** 3 - t
        i = j + 1
    w_plus = sum(r for r, x in zip(ranks, d) if x > 0)
    w_minus = sum(r for r, x in zip(ranks, d) if x < 0)
    mean = n * (n + 1) / 4.0
    var = n * (n + 1) * (2 * n + 1) / 24.0 - tie_term / 48.0
    if var <= 0:
        return dict(n=n, w_plus=w_plus, w_minus=w_minus, z=None, p=None)
    z = (min(w_plus, w_minus) - mean) / math.sqrt(var)
    p = min(1.0, math.erfc(abs(z) / math.sqrt(2)))
    return dict(n=n, w_plus=w_plus, w_minus=w_minus, z=z, p=p)


def sign_test(n_pos, n_neg):
    """Exact two-sided binomial sign test (ties excluded beforehand)."""
    n = n_pos + n_neg
    if n == 0:
        return None
    k = min(n_pos, n_neg)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def bootstrap_diff_ci(rows_x, rows_y, n_boot=2000, seed=0):
    """rows_*: {writer: (edits, chars)} over the same writers. CI of pooled CER_x - CER_y, resampling writers."""
    writers = sorted(set(rows_x) & set(rows_y))
    if not writers:
        return None, None
    rng = random.Random(seed)
    diffs = []
    for _ in range(n_boot):
        sample = [writers[rng.randrange(len(writers))] for _ in writers]
        ex = sum(rows_x[w][0] for w in sample); cx = sum(rows_x[w][1] for w in sample)
        ey = sum(rows_y[w][0] for w in sample); cy = sum(rows_y[w][1] for w in sample)
        diffs.append(ex / cx - ey / cy)
    diffs.sort()
    return diffs[int(0.025 * n_boot)], diffs[min(n_boot - 1, int(0.975 * n_boot))]


def mean_std(values):
    v = [x for x in values if x is not None]
    if not v:
        return None, None
    return statistics.fmean(v), (statistics.stdev(v) if len(v) >= 2 else None)


# ------------------------------------------------------------------ loading runs
def _safe_extract(zip_path, dest):
    with zipfile.ZipFile(zip_path) as z:
        root = os.path.realpath(dest)
        for m in z.infolist():
            target = os.path.realpath(os.path.join(dest, m.filename))
            if not (target == root or target.startswith(root + os.sep)):
                raise ValueError(f"unsafe path in {zip_path}: {m.filename}")
        z.extractall(dest)


def _load_json(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# names used by the main plans (A-D) and by the supplementary plan (BD, Bgeo, Ddia, A30, B30); pilot/smoke runs never match
RUN_NAME = re.compile(r"^(A|B|C|D|BD|Bgeo|Ddia|A30|B30)_f\d+_s\d+$")


def group_of(name, aug):
    """Group label = run-name prefix (so Bgeo and B30 are not mixed with B); falls back to the aug option."""
    m = RUN_NAME.match(str(name))
    return m.group(1) if m else GROUP_OF_AUG.get(aug)


def _run_name(d):
    cfg = _load_json(os.path.join(d, "config.json")) or {}
    return cfg.get("name") or os.path.basename(d)


def find_run_dirs(roots, report=None):
    """Any folder with a config.json whose run name (config "name", else folder name) is like A_f100_s42.
    Works whatever the folder layout (results.zip, files downloaded one by one, renamed folders)."""
    out, seen_cfg, skipped = [], 0, []
    for root in roots:
        for cfg in glob.glob(os.path.join(root, "**", "config.json"), recursive=True):
            d = os.path.dirname(cfg)
            seen_cfg += 1
            try:
                name = _run_name(d)
            except (ValueError, OSError):
                skipped.append((d, "unreadable config.json")); continue
            if "smoke_runs" in d.replace("\\", "/").split("/") or not RUN_NAME.match(str(name)):
                skipped.append((d, f"name {name!r} is not a main run")); continue
            out.append(d)
    if report is not None:
        report.update(n_config=seen_cfg, skipped=skipped)
    return sorted(out)


def load_run(d):
    cfg = _load_json(os.path.join(d, "config.json")) or {}
    st = _load_json(os.path.join(d, "status.json")) or {}
    m = _load_json(os.path.join(d, "metrics_test.json"))
    es = _load_json(os.path.join(d, "error_analysis", "error_summary.json"))
    log = []
    lp = os.path.join(d, "log.jsonl")
    if os.path.exists(lp):
        with open(lp, encoding="utf-8") as f:
            log = [json.loads(l) for l in f if l.strip()]
    scored = [r for r in log if r.get("val_cer_micro") is not None]
    best = min(scored, key=lambda r: r["val_cer_micro"]) if scored else {}
    writers = {}
    pw = os.path.join(d, "error_analysis", "per_writer.csv")
    if os.path.exists(pw):
        with open(pw, encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                writers[r["writer_id"]] = (int(r["char_edits"]), int(r["ref_chars"]))
    run = dict(name=cfg.get("name") or os.path.basename(d), dir=d, status=st.get("status", "unfinished"),
               group=group_of(cfg.get("name") or os.path.basename(d), cfg.get("aug")), fraction=cfg.get("fraction"), seed=cfg.get("seed"),
               canvas=cfg.get("canvas"), epochs_run=len(log), best_epoch=best.get("epoch"),
               best_val_cer=best.get("val_cer_micro"), best_val_cer_novel=best.get("val_cer_novel"),
               sec_total=st.get("sec_total"), error=st.get("error"), writers=writers)
    if m:
        run.update(test_cer=m["all"]["cer_micro"], test_wer=m["all"]["wer_micro"],
                   test_cer_novel=m["novel"]["cer_micro"], test_wer_novel=m["novel"]["wer_micro"],
                   test_cer_seen=m["seen"]["cer_micro"], n_test=m["n_lines"], n_test_chars=m["all"]["ref_chars"])
    if es:
        run.update(n_correct_lines=es["n_correct_lines"], diacritic_subs=es["diacritic_related_substitutions"],
                   insertions=es["insertions"], deletions=es["deletions"],
                   **{f"sub_{k}": es["substitutions_by_class"].get(k) for k in CLASSES})
    run["complete"] = run["status"] == "completed" and m is not None
    return run


def load_all(inputs, work_dir, report=None):
    roots = []
    for p in inputs:
        if os.path.isdir(p):
            roots.append(p)
        elif zipfile.is_zipfile(p):
            dest = os.path.join(work_dir, "_extracted", os.path.splitext(os.path.basename(p))[0])
            os.makedirs(dest, exist_ok=True)
            _safe_extract(p, dest)
            roots.append(dest)
        else:
            raise FileNotFoundError(f"not a directory or zip file: {p}")
    runs = {}
    for d in find_run_dirs(roots, report):
        r = load_run(d)
        old = runs.get(r["name"])
        if old is None or (r["complete"] and not old["complete"]):
            runs[r["name"]] = r
        elif r["complete"] and old["complete"] and r.get("test_cer") != old.get("test_cer"):
            raise ValueError(f"run {r['name']} appears twice with different results: {old['dir']} vs {r['dir']}")
    return sorted(runs.values(), key=lambda r: (r["group"] or "?", r["fraction"] or 0, r["seed"] or 0, r["name"]))


# ------------------------------------------------------------------ tables
def tier1_table(runs):
    rows = []
    for g in GROUPS:
        rs = [r for r in runs if r["complete"] and r["group"] == g and r["fraction"] == 1.0]
        row = dict(group=g, n_seeds=len(rs), seeds=" ".join(str(r["seed"]) for r in sorted(rs, key=lambda r: r["seed"])))
        for k in ("test_cer", "test_wer", "test_cer_novel", "test_wer_novel", "test_cer_seen", "best_val_cer",
                  "diacritic_subs", "n_correct_lines"):
            mu, sd = mean_std([r.get(k) for r in rs])
            row[f"{k}_mean"], row[f"{k}_std"] = mu, sd
        rows.append(row)
    return rows


def fractions_table(runs, seed=42):
    rows = []
    for g in GROUPS:
        for f in EXPECTED_FRACTIONS:
            r = next((r for r in runs if r["complete"] and r["group"] == g and r["fraction"] == f and r["seed"] == seed), None)
            rows.append(dict(group=g, fraction=f, seed=seed, run=r["name"] if r else None,
                             test_cer=r.get("test_cer") if r else None, test_wer=r.get("test_wer") if r else None,
                             test_cer_novel=r.get("test_cer_novel") if r else None,
                             best_val_cer=r.get("best_val_cer") if r else None,
                             best_epoch=r.get("best_epoch") if r else None))
    return rows


def error_class_table(runs):
    rows = []
    keys = ["n_correct_lines", "diacritic_subs", "insertions", "deletions"] + [f"sub_{k}" for k in CLASSES]
    for g in GROUPS:
        rs = [r for r in runs if r["complete"] and r["group"] == g and r["fraction"] == 1.0]
        row = dict(group=g, n_seeds=len(rs))
        for k in keys:
            row[k] = mean_std([r.get(k) for r in rs])[0]
        rows.append(row)
    return rows


def pooled_writers(rs):
    out = {}
    for r in rs:
        for w, (e, c) in r["writers"].items():
            pe, pc = out.get(w, (0, 0))
            out[w] = (pe + e, pc + c)
    return out


def writer_paired(runs):
    full = {g: {r["seed"]: r for r in runs if r["complete"] and r["group"] == g and r["fraction"] == 1.0 and r["writers"]}
            for g in GROUPS}
    rows = []
    for y, x in itertools.combinations(GROUPS, 2):      # X = the later group: B vs A, C vs A, ... (d < 0: X better)
        seeds = sorted(set(full[x]) & set(full[y]))
        if not seeds:
            continue
        px, py = pooled_writers([full[x][s] for s in seeds]), pooled_writers([full[y][s] for s in seeds])
        ws = sorted(set(px) & set(py))
        d = [px[w][0] / px[w][1] - py[w][0] / py[w][1] for w in ws if px[w][1] and py[w][1]]
        better, worse = sum(v < 0 for v in d), sum(v > 0 for v in d)
        wil = wilcoxon_signed_rank(d)
        lo, hi = bootstrap_diff_ci(px, py)
        cer_x = sum(px[w][0] for w in ws) / sum(px[w][1] for w in ws)
        cer_y = sum(py[w][0] for w in ws) / sum(py[w][1] for w in ws)
        rows.append(dict(x=x, y=y, seeds=" ".join(map(str, seeds)), n_writers=len(d),
                         cer_x=cer_x, cer_y=cer_y, diff_pooled=cer_x - cer_y, ci95_low=lo, ci95_high=hi,
                         x_better_writers=better, x_worse_writers=worse, equal_writers=len(d) - better - worse,
                         mean_writer_diff=statistics.fmean(d) if d else None,
                         median_writer_diff=statistics.median(d) if d else None,
                         wilcoxon_z=wil["z"], wilcoxon_p=wil["p"], sign_test_p=sign_test(better, worse)))
    long = []
    for g in GROUPS:
        seeds = sorted(full[g])
        for w, (e, c) in sorted(pooled_writers([full[g][s] for s in seeds]).items()):
            long.append(dict(group=g, seeds=" ".join(map(str, seeds)), writer_id=w, char_edits=e, ref_chars=c,
                             cer=e / c if c else None))
    return rows, long


def missing_list(runs):
    have = {(r["group"], r["fraction"], r["seed"]) for r in runs if r["complete"]}
    miss = [f"{g} 100% seed {s}" for g in GROUPS for s in EXPECTED_TIER1_SEEDS if (g, 1.0, s) not in have]
    miss += [f"{g} {int(f * 100)}% seed 42" for g in GROUPS for f in EXPECTED_FRACTIONS[:-1] if (g, f, 42) not in have]
    return miss


# ------------------------------------------------------------------ output
def _write_csv(path, rows):
    cols = list(rows[0].keys()) if rows else ["empty"]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(rows)


def _pct(v, nd=2):
    return "" if v is None else f"{100 * v:.{nd}f}"


def _pm(mu, sd):
    if mu is None:
        return ""
    return f"{100 * mu:.2f}" + ("" if sd is None else f" ± {100 * sd:.2f}")


def _test_size_line(runs):
    done = [r for r in runs if r["complete"]]
    sizes = sorted({r.get("n_test") for r in done if r.get("n_test") is not None})
    writers = sorted({len(r["writers"]) for r in done if r["writers"]})
    if not sizes:
        return ""
    txt = f"Số dòng test mỗi lần chạy: {', '.join(map(str, sizes))}; số người viết test: {', '.join(map(str, writers))}."
    return txt + (" CẢNH BÁO: các lần chạy không dùng cùng một tập test." if len(sizes) > 1 or len(writers) > 1 else "")


def write_report(path, runs, t1, fr, ec, wp):
    L = ["# Tổng hợp kết quả thực nghiệm (sinh tự động)", "",
         "Bảng chỉ dùng các lần chạy `completed` có `metrics_test.json`. Ô trống = chưa có kết quả.",
         "Đơn vị: % (CER/WER micro). " + _test_size_line(runs), ""]
    miss = missing_list(runs)
    L += ["## Còn thiếu", ""] + ([f"- {m}" for m in miss] or ["- (không thiếu lần chạy nào trong kế hoạch)"]) + [""]
    inc = [r for r in runs if not r["complete"]]
    if inc:
        L += ["## Lần chạy chưa hoàn tất", ""] + [f"- {r['name']}: {r['status']} {r['error'] or ''}" for r in inc] + [""]
    L += ["## Tier 1 – 100% dữ liệu train (trung bình ± độ lệch chuẩn mẫu qua các seed có)", "",
          "| Nhóm | Số seed | CER test | WER test | CER novel | WER novel | CER seen | CER val tốt nhất |",
          "|---|---|---|---|---|---|---|---|"]
    for r in t1:
        L.append(f"| {r['group']} | {r['n_seeds']} ({r['seeds']}) | {_pm(r['test_cer_mean'], r['test_cer_std'])} | "
                 f"{_pm(r['test_wer_mean'], r['test_wer_std'])} | {_pm(r['test_cer_novel_mean'], r['test_cer_novel_std'])} | "
                 f"{_pm(r['test_wer_novel_mean'], r['test_wer_novel_std'])} | {_pm(r['test_cer_seen_mean'], r['test_cer_seen_std'])} | "
                 f"{_pm(r['best_val_cer_mean'], r['best_val_cer_std'])} |")
    L += ["", "## Tier 2 – CER test theo lượng dữ liệu train (seed 42)", "",
          "| Nhóm | " + " | ".join(f"{int(f * 100)}%" for f in EXPECTED_FRACTIONS) + " |",
          "|---|" + "---|" * len(EXPECTED_FRACTIONS)]
    for g in GROUPS:
        L.append(f"| {g} | " + " | ".join(_pct(r["test_cer"]) for r in fr if r["group"] == g) + " |")
    L += ["", "## Lỗi ký tự theo loại (trung bình qua các seed 100%)", "",
          "| Nhóm | Dòng đúng hoàn toàn | Thay thế liên quan dấu | Chỉ hoa/thường | Dấu thanh | Dấu mũ/trăng/móc | Cả hai | d/đ | Thay thế khác | Chèn | Xóa |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    f0 = lambda v: "" if v is None else f"{v:.0f}"
    for r in ec:
        L.append(f"| {r['group']} | {f0(r['n_correct_lines'])} | {f0(r['diacritic_subs'])} | {f0(r['sub_case_only'])} | "
                 f"{f0(r['sub_tone_mark'])} | {f0(r['sub_vowel_mark'])} | {f0(r['sub_tone_and_vowel'])} | {f0(r['sub_d_dbar'])} | "
                 f"{f0(r['sub_other'])} | {f0(r['insertions'])} | {f0(r['deletions'])} |")
    L += ["", "## So sánh theo người viết (100% dữ liệu, gộp các seed chung của hai nhóm)", "",
          "d = CER(X) − CER(Y) của từng người viết. p chưa hiệu chỉnh cho nhiều phép so sánh.", "",
          "| X vs Y | Seed | CER X | CER Y | Chênh lệch (KTC 95% bootstrap) | X tốt hơn / kém hơn / bằng | Trung vị d | p Wilcoxon | p dấu |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in wp:
        ci = "" if r["ci95_low"] is None else f" [{_pct(r['ci95_low'])}; {_pct(r['ci95_high'])}]"
        p = lambda v: "" if v is None else (f"{v:.2g}" if v >= 1e-4 else "<1e-4")
        L.append(f"| {r['x']} vs {r['y']} | {r['seeds']} | {_pct(r['cer_x'])} | {_pct(r['cer_y'])} | {_pct(r['diff_pooled'])}{ci} | "
                 f"{r['x_better_writers']} / {r['x_worse_writers']} / {r['equal_writers']} | {_pct(r['median_writer_diff'])} | "
                 f"{p(r['wilcoxon_p'])} | {p(r['sign_test_p'])} |")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


COLORS = {"A": "#2a78d6", "B": "#eb6834", "C": "#1baf7a", "D": "#eda100"}   # validated categorical slots 1-4
MARKERS = {"A": "o", "B": "s", "C": "^", "D": "D"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def make_figures(out_dir, t1, fr, long_rows):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return "matplotlib not installed: figures skipped (pip install matplotlib)"
    made = []
    # 1) tier 1: CER all vs novel per group (one axis, same unit)
    if any(r["n_seeds"] for r in t1):
        fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=200)
        xs = range(len(GROUPS)); w = 0.36
        for k, (key, label, alpha) in enumerate([("test_cer", "Toàn bộ test", 1.0), ("test_cer_novel", "Dòng nội dung mới (novel)", 0.45)]):
            for i, r in enumerate(t1):
                mu, sd = r[f"{key}_mean"], r[f"{key}_std"]
                if mu is None:
                    continue
                x = i + (k - 0.5) * (w + 0.04)
                ax.bar(x, 100 * mu, w, color=COLORS[r["group"]], alpha=alpha, edgecolor="white", linewidth=2)
                if sd is not None:
                    ax.errorbar(x, 100 * mu, yerr=100 * sd, color=INK2, capsize=3, linewidth=1)
                ax.text(x, 100 * mu + (100 * sd if sd else 0) + 0.15, f"{100 * mu:.2f}", ha="center", va="bottom", fontsize=8, color=INK)
        ax.set_xticks(list(xs)); ax.set_xticklabels([f"{g}\n({r['n_seeds']} seed)" for g, r in zip(GROUPS, t1)], color=INK)
        ax.set_ylabel("CER (%)", color=INK2); _style(ax)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.3)               # headroom so value labels never sit under the legend
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(color=INK2, alpha=1.0, label="Toàn bộ test (đậm)"), Patch(color=INK2, alpha=0.45, label="Dòng novel (nhạt)")],
                  frameon=False, fontsize=8, loc="upper right")
        ax.set_title("CER trên test theo nhóm augmentation (100% dữ liệu train)", fontsize=10, color=INK, loc="left")
        fig.tight_layout(); p = os.path.join(out_dir, "fig_tier1_cer.png"); fig.savefig(p); plt.close(fig); made.append(p)
    # 2) tier 2: CER vs fraction (lines, direct labels + distinct markers)
    pts = {g: [(r["fraction"], r["test_cer"]) for r in fr if r["group"] == g and r["test_cer"] is not None] for g in GROUPS}
    if sum(len(v) >= 2 for v in pts.values()) >= 1:
        fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=200)
        for g, v in pts.items():
            if len(v) < 2:
                continue
            v.sort()
            ax.plot([100 * f for f, _ in v], [100 * c for _, c in v], color=COLORS[g], linewidth=2, marker=MARKERS[g], markersize=6,
                    markeredgecolor="white", markeredgewidth=1, label=g)
        ends = sorted((100 * v[-1][1], g, 100 * v[-1][0]) for g, v in pts.items() if len(v) >= 2)
        lo, hi = ax.get_ylim(); gap = 0.05 * (hi - lo); prev = None
        for y, g, x in ends:                                  # direct end labels, pushed apart so they never overlap
            y_lab = y if prev is None else max(y, prev + gap); prev = y_lab
            ax.annotate(g, (x, y), xytext=(x + 2.5, y_lab), textcoords="data", va="center", fontsize=9, color=INK,
                        annotation_clip=False)
        ax.set_xlim(right=106)
        ax.set_xticks([10, 25, 50, 75, 100]); ax.set_xlabel("Lượng dữ liệu train (%)", color=INK2)
        ax.set_ylabel("CER test (%)", color=INK2); _style(ax); ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper right")
        ax.set_title("CER trên test theo lượng dữ liệu train (seed 42)", fontsize=10, color=INK, loc="left")
        fig.tight_layout(); p = os.path.join(out_dir, "fig_fraction_cer.png"); fig.savefig(p); plt.close(fig); made.append(p)
    # 3) per-writer CER difference vs A
    by = {}
    for r in long_rows:
        by.setdefault(r["group"], {})[r["writer_id"]] = r["cer"]
    if "A" in by and any(g in by for g in "BCD"):
        fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=200)
        rng = random.Random(0); labels = []
        for i, g in enumerate([g for g in "BCD" if g in by]):
            ws = sorted(set(by[g]) & set(by["A"]))
            d = [100 * (by[g][w] - by["A"][w]) for w in ws]
            ax.scatter([i + rng.uniform(-0.18, 0.18) for _ in d], d, s=14, color=COLORS[g], marker=MARKERS[g],
                       edgecolors="white", linewidths=0.6, zorder=3)
            med = statistics.median(d)
            ax.plot([i - 0.28, i + 0.28], [med, med], color=INK, linewidth=2, zorder=4)
            labels.append(f"{g} − A\n{sum(x < 0 for x in d)}/{len(d)} người viết giảm")
        ax.axhline(0, color=INK2, linewidth=1)
        ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=8, color=INK)
        ax.set_ylabel("Chênh lệch CER so với A (điểm %)", color=INK2); _style(ax)
        ax.set_title("Chênh lệch CER theo từng người viết test (vạch đen = trung vị)", fontsize=10, color=INK, loc="left")
        fig.tight_layout(); p = os.path.join(out_dir, "fig_writer_diff.png"); fig.savefig(p); plt.close(fig); made.append(p)
    return f"{len(made)} figure(s): " + ", ".join(os.path.basename(p) for p in made)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True, help="results_*.zip files and/or folders")
    ap.add_argument("--out_dir", default="outputs/report")
    a = ap.parse_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)
    info = {}
    runs = load_all(a.inputs, a.out_dir, info)
    if not runs:
        print(f"no runs found in: {', '.join(a.inputs)}")
        print(f"  config.json files seen: {info.get('n_config', 0)}")
        for d, why in info.get("skipped", [])[:10]:
            print(f"  skipped {d}: {why}")
        print("  expected: a folder per run (e.g. A_f100_s42) with config.json, status.json, metrics_test.json,")
        print("  error_analysis/per_writer.csv - as inside results.zip from Kaggle (kltn/outputs/runs/<name>/)")
        return 1
    _write_csv(os.path.join(a.out_dir, "runs_all.csv"), [{k: v for k, v in r.items() if k not in ("writers", "dir")} for r in runs])
    t1, fr, ec = tier1_table(runs), fractions_table(runs), error_class_table(runs)
    wp, long_rows = writer_paired(runs)
    _write_csv(os.path.join(a.out_dir, "tier1_summary.csv"), t1)
    _write_csv(os.path.join(a.out_dir, "fractions_summary.csv"), fr)
    _write_csv(os.path.join(a.out_dir, "error_classes.csv"), ec)
    _write_csv(os.path.join(a.out_dir, "writer_paired.csv"), wp)
    _write_csv(os.path.join(a.out_dir, "writer_cer_long.csv"), long_rows)
    write_report(os.path.join(a.out_dir, "report.md"), runs, t1, fr, ec, wp)
    figs = make_figures(a.out_dir, t1, fr, long_rows)
    print(f"{len(runs)} run(s) found, {sum(r['complete'] for r in runs)} complete; missing: {len(missing_list(runs))}")
    print(figs)
    print(f"-> {a.out_dir}/report.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
