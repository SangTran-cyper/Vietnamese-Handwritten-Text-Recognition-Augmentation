"""Report for the supplementary experiments (designed AFTER the main results, instructor feedback Nov 2026).

  E1  BD   = D's stroke-level perturbation, then the full B transformation; 100% data, seeds 42 43 44
  E2  A, B, D at 10% data with seeds 43 and 44 (seed 42 already exists from tier 2)
  E3  A30, B30 = A and B, seed 42, up to 30 epochs, same patience and checkpoint rule
  E4  Bgeo = B with its geometric part only; 100% data, seed 42
  E5  Ddia = D with a stronger, constrained move of small strokes (diacritics); 100% data, seeds 42 43 44

Kept separate from aggregate.py on purpose: the main tables (planned in advance) are never changed by these runs.
Usage:
  python -m src.extra_report --inputs <results folders/zips: main + extra> --out_dir outputs/report_extra
Outputs: extra_report.md, extra_groups.csv, extra_writer_paired.csv, extra_f10_seeds.csv, extra_convergence.csv,
         fig_e3_val_curve.png (validation CER per epoch of A, A30, B, B30 seed 42).
"""
import argparse, json, os, statistics, sys

from src.aggregate import (bootstrap_diff_ci, load_all, mean_std, pooled_writers, sign_test, wilcoxon_signed_rank,
                           _write_csv, _pct, _pm)
from src.stratum_analysis import holm

E1E4_GROUPS = ("B", "D", "BD", "Bgeo", "Ddia")
E1E4_PAIRS = (("BD", "B"), ("BD", "D"), ("Bgeo", "B"), ("Bgeo", "D"), ("Ddia", "D"), ("Ddia", "B"))
F10_GROUPS = ("A", "B", "D")
F10_PAIRS = (("B", "A"), ("D", "A"), ("D", "B"))
E3_RUNS = ("A_f100_s42", "A30_f100_s42", "B_f100_s42", "B30_f100_s42")


def _done(runs, group, fraction):
    return {r["seed"]: r for r in runs if r["complete"] and r["group"] == group and r["fraction"] == fraction}


def group_summary(runs, groups, fraction):
    rows = []
    for g in groups:
        rs = sorted(_done(runs, g, fraction).values(), key=lambda r: r["seed"])
        row = dict(group=g, fraction=fraction, n_seeds=len(rs), seeds=" ".join(str(r["seed"]) for r in rs))
        for k in ("test_cer", "test_wer", "test_cer_novel", "test_cer_seen", "diacritic_subs"):
            mu, sd = mean_std([r.get(k) for r in rs])
            row[f"{k}_mean"], row[f"{k}_std"] = mu, sd
        row["per_seed_cer"] = " ".join(f"{r['seed']}:{100 * r['test_cer']:.2f}" for r in rs)
        rows.append(row)
    return rows


def paired(runs, pairs, fraction, n_boot=2000):
    rows = []
    for x, y in pairs:
        fx, fy = _done(runs, x, fraction), _done(runs, y, fraction)
        seeds = sorted(s for s in set(fx) & set(fy) if fx[s]["writers"] and fy[s]["writers"])
        if not seeds:
            continue
        px = pooled_writers([fx[s] for s in seeds]); py = pooled_writers([fy[s] for s in seeds])
        ws = sorted(set(px) & set(py))
        d = [px[w][0] / px[w][1] - py[w][0] / py[w][1] for w in ws if px[w][1] and py[w][1]]
        better, worse = sum(v < 0 for v in d), sum(v > 0 for v in d)
        lo, hi = bootstrap_diff_ci(px, py, n_boot=n_boot)
        cx = sum(px[w][0] for w in ws) / sum(px[w][1] for w in ws)
        cy = sum(py[w][0] for w in ws) / sum(py[w][1] for w in ws)
        rows.append(dict(x=x, y=y, fraction=fraction, seeds=" ".join(map(str, seeds)), n_writers=len(d),
                         cer_x=cx, cer_y=cy, diff=cx - cy, ci_low=lo, ci_high=hi, x_better=better, x_worse=worse,
                         equal=len(d) - better - worse, p_wilcoxon=wilcoxon_signed_rank(d)["p"],
                         p_sign=sign_test(better, worse)))
    for r, a in zip(rows, holm([r["p_wilcoxon"] for r in rows])):
        r["p_holm"] = a
    return rows


def val_curve(run):
    lp = os.path.join(run["dir"], "log.jsonl")
    if not os.path.exists(lp):
        return []
    with open(lp, encoding="utf-8") as f:
        log = [json.loads(l) for l in f if l.strip()]
    return [(r["epoch"] + 1, r["val_cer_micro"]) for r in log if r.get("val_cer_micro") is not None]


def convergence(runs):
    by = {r["name"]: r for r in runs}
    rows = []
    for name in E3_RUNS:
        r = by.get(name)
        if not r or not r["complete"]:
            rows.append(dict(run=name, status="missing")); continue
        rows.append(dict(run=name, status="completed", epochs_run=r["epochs_run"],
                         best_epoch_1based=(r["best_epoch"] + 1) if r["best_epoch"] is not None else None,
                         best_val_cer=r["best_val_cer"], test_cer=r.get("test_cer"), test_cer_novel=r.get("test_cer_novel"),
                         test_wer=r.get("test_wer")))
    return rows


def make_figure(runs, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    by = {r["name"]: r for r in runs}
    style = {"A_f100_s42": ("#2a78d6", "--", "A, 15 epoch"), "A30_f100_s42": ("#2a78d6", "-", "A, tối đa 30 epoch"),
             "B_f100_s42": ("#eb6834", "--", "B, 15 epoch"), "B30_f100_s42": ("#eb6834", "-", "B, tối đa 30 epoch")}
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=200)
    drawn = 0
    for name, (c, ls, lab) in style.items():
        if name in by:
            pts = val_curve(by[name])
            if pts:
                ax.plot([p[0] for p in pts], [100 * p[1] for p in pts], color=c, ls=ls, lw=2, marker="o", ms=3, label=lab)
                drawn += 1
    if not drawn:
        plt.close(fig); return None
    ax.set_xlabel("Epoch"); ax.set_ylabel("CER kiểm định (%)")
    ax.grid(axis="y", color="#e4e3df"); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout(); p = os.path.join(out_dir, "fig_e3_val_curve.png"); fig.savefig(p); plt.close(fig)
    return p


def _p(v):
    return "" if v is None else (f"{v:.2g}" if v >= 1e-4 else "<1e-4")


def write_md(path, g100, p100, g10, p10, conv):
    L = ["# Thí nghiệm bổ sung (thiết kế sau khi có kết quả chính; sinh tự động)", "",
         "Đơn vị: % (CER/WER micro). Ô trống hoặc thiếu dòng = chưa có lần chạy hoàn tất.", "",
         "## E1, E4, E5 – 100% dữ liệu", "",
         "| Nhóm | Seed | CER | WER | CER novel | Thay thế liên quan dấu | CER từng seed |", "|---|---|---|---|---|---|---|"]
    for r in g100:
        dia = "" if r["diacritic_subs_mean"] is None else f"{r['diacritic_subs_mean']:.0f}"
        L.append(f"| {r['group']} | {r['seeds']} | {_pm(r['test_cer_mean'], r['test_cer_std'])} | "
                 f"{_pm(r['test_wer_mean'], r['test_wer_std'])} | {_pm(r['test_cer_novel_mean'], r['test_cer_novel_std'])} | "
                 f"{dia} | {r['per_seed_cer']} |")
    L += ["", "So sánh theo người viết (60 người viết, gộp các seed chung; p Holm trong nhóm so sánh này):", "",
          "| X vs Y | Seed | Hiệu CER (KTC 95%) | X tốt hơn / kém hơn / bằng | p Wilcoxon | p Holm | p dấu |",
          "|---|---|---|---|---|---|---|"]
    for r in p100:
        L.append(f"| {r['x']} vs {r['y']} | {r['seeds']} | {_pct(r['diff'])} [{_pct(r['ci_low'])}; {_pct(r['ci_high'])}] | "
                 f"{r['x_better']} / {r['x_worse']} / {r['equal']} | {_p(r['p_wilcoxon'])} | {_p(r['p_holm'])} | {_p(r['p_sign'])} |")
    L += ["", "## E2 – 10% dữ liệu, ba seed", "", "| Nhóm | Seed | CER từng seed | CER TB ± ĐLC | WER TB ± ĐLC |",
          "|---|---|---|---|---|"]
    for r in g10:
        L.append(f"| {r['group']} | {r['seeds']} | {r['per_seed_cer']} | {_pm(r['test_cer_mean'], r['test_cer_std'])} | "
                 f"{_pm(r['test_wer_mean'], r['test_wer_std'])} |")
    L += ["", "| X vs Y (10%) | Seed | Hiệu CER (KTC 95%) | X tốt hơn / kém hơn / bằng | p Wilcoxon | p Holm |", "|---|---|---|---|---|---|"]
    for r in p10:
        L.append(f"| {r['x']} vs {r['y']} | {r['seeds']} | {_pct(r['diff'])} [{_pct(r['ci_low'])}; {_pct(r['ci_high'])}] | "
                 f"{r['x_better']} / {r['x_worse']} / {r['equal']} | {_p(r['p_wilcoxon'])} | {_p(r['p_holm'])} |")
    L += ["", "## E3 – huấn luyện tối đa 30 epoch (seed 42)", "",
          "| Lần chạy | Số epoch đã chạy | Epoch tốt nhất | CER kiểm định tốt nhất | CER kiểm thử | CER novel | WER |",
          "|---|---|---|---|---|---|---|"]
    for r in conv:
        if r["status"] != "completed":
            L.append(f"| {r['run']} | chưa có | | | | | |"); continue
        L.append(f"| {r['run']} | {r['epochs_run']} | {r['best_epoch_1based']} | {_pct(r['best_val_cer'])} | "
                 f"{_pct(r['test_cer'])} | {_pct(r['test_cer_novel'])} | {_pct(r['test_wer'])} |")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--out_dir", default=os.path.join("outputs", "report_extra"))
    a = ap.parse_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)
    runs = load_all(a.inputs, os.path.join(a.out_dir, "_unzipped"))
    g100, p100 = group_summary(runs, E1E4_GROUPS, 1.0), paired(runs, E1E4_PAIRS, 1.0)
    g10, p10 = group_summary(runs, F10_GROUPS, 0.1), paired(runs, F10_PAIRS, 0.1)
    conv = convergence(runs)
    _write_csv(os.path.join(a.out_dir, "extra_groups.csv"), g100 + g10)
    _write_csv(os.path.join(a.out_dir, "extra_writer_paired.csv"), p100 + p10)
    _write_csv(os.path.join(a.out_dir, "extra_convergence.csv"), conv)
    write_md(os.path.join(a.out_dir, "extra_report.md"), g100, p100, g10, p10, conv)
    fig = make_figure(runs, a.out_dir)
    found = sorted(r["name"] for r in runs if r["group"] in ("BD", "Bgeo", "Ddia", "A30", "B30") or
                   (r["fraction"] == 0.1 and r["seed"] in (43, 44)))
    print(f"{len(runs)} run(s) loaded; supplementary runs found: {', '.join(found) or 'none'}")
    print("figure:", fig or "none")
    print(f"-> {a.out_dir}/extra_report.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
