"""Run the experiments of a plan file, one run per GPU at a time, in the FOREGROUND (blocks until all finish).

Why foreground: on Kaggle a committed notebook ("Save Version") ends as soon as its last cell returns and then
kills background processes, so the runner must keep the cell busy until every run is done.
Plan file (configs/*.json):
  {"defaults": {<train.py option>: value, ...}, "runs": [{"name": "...", <overrides>}, ...]}
  boolean true -> flag is passed (e.g. "skip_test": true -> --skip_test); false/None -> omitted.
A run whose status.json already says "completed" is skipped (never re-run silently). A failed run is reported
and the others continue; nothing is retried automatically. As soon as a run ends its last.pt / best.pt (about 5 GB)
are deleted unless --keep_pt (Kaggle /kaggle/working holds ~20 GB); best_fp16.pt from --keep_best is kept.
A value "CHOOSE_AFTER_PILOT" anywhere in the plan stops the runner before anything starts.
--only NAME ... runs a subset of the plan (to split a long plan over several Kaggle sessions of <= 12 h).
CLI: python -m src.experiment_runner --plan configs/pilot_canvas.json --ink_dir <dir> --manifest <csv> --gpus 0 1
"""
import argparse, json, os, subprocess, sys, time


def build_cmd(run, defaults, ink_dir, manifest, out_root, gpu, python=sys.executable):
    opts = dict(defaults); opts.update(run)
    name = opts.pop("name")
    cmd = [python, "-m", "src.train", "--name", name, "--ink_dir", ink_dir, "--manifest", manifest,
           "--out_root", out_root, "--gpu", str(gpu)]
    for k, v in opts.items():
        if v is True:
            cmd.append(f"--{k}")
        elif v is False or v is None:
            continue
        else:
            cmd += [f"--{k}", str(v)]
    return name, cmd


def is_completed(out_root, name):
    p = os.path.join(out_root, name, "status.json")
    if not os.path.exists(p):
        return False
    with open(p, encoding="utf-8") as f:
        return json.load(f).get("status") == "completed"


def cleanup_checkpoints(out_root, name):
    for fn in ("last.pt", "best.pt"):
        p = os.path.join(out_root, name, fn)
        if os.path.exists(p):
            os.remove(p)


def check_plan(plan):
    names = [r["name"] for r in plan["runs"]]
    if len(names) != len(set(names)):
        raise ValueError("duplicate run names in plan")
    text = json.dumps(plan)
    if "CHOOSE_AFTER_PILOT" in text:
        raise ValueError("the plan still contains CHOOSE_AFTER_PILOT: set the canvas chosen by the pilot first")


def run_queue(jobs, gpus, out_root, poll_sec=30, progress=True, keep_pt=False):
    """jobs: list of (name, cmd_builder(gpu) -> cmd). Returns {name: returncode}."""
    pending, running, results = list(jobs), {}, {}
    while pending or running:
        for g in gpus:
            if g not in running and pending:
                name, builder = pending.pop(0)
                os.makedirs(os.path.join(out_root, name), exist_ok=True)
                log = open(os.path.join(out_root, name, "stdout.log"), "w", encoding="utf-8")
                running[g] = (name, subprocess.Popen(builder(g), stdout=log, stderr=subprocess.STDOUT), log, time.time())
                print(f"[start] {name} on GPU {g}", flush=True)
        time.sleep(poll_sec)
        for g, (name, p, log, t0) in list(running.items()):
            if p.poll() is not None:
                log.close()
                results[name] = p.returncode
                if not keep_pt:
                    cleanup_checkpoints(out_root, name)
                print(f"[{'done' if p.returncode == 0 else 'FAILED'}] {name} rc={p.returncode} "
                      f"after {(time.time() - t0) / 60:.1f} min", flush=True)
                del running[g]
            elif progress:
                lj = os.path.join(out_root, name, "log.jsonl")
                n = sum(1 for _ in open(lj, encoding="utf-8")) if os.path.exists(lj) else 0
                print(f"[running] {name} GPU {g}: {n} epoch(s) logged, {(time.time() - t0) / 60:.1f} min", flush=True)
    return results


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--ink_dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out_root", default="outputs/runs")
    ap.add_argument("--gpus", nargs="+", type=int, default=[0])
    ap.add_argument("--poll_sec", type=int, default=60)
    ap.add_argument("--keep_pt", action="store_true")
    ap.add_argument("--only", nargs="+", default=None, help="run only these names from the plan")
    a = ap.parse_args(argv)
    with open(a.plan, encoding="utf-8") as f:
        plan = json.load(f)
    check_plan(plan)
    defaults = plan.get("defaults", {})
    runs = plan["runs"]
    if a.only:
        unknown = set(a.only) - {r["name"] for r in runs}
        if unknown:
            raise ValueError(f"--only names not in plan: {sorted(unknown)}")
        runs = [r for r in runs if r["name"] in a.only]
    jobs = []
    for run in runs:
        if is_completed(a.out_root, run["name"]):
            print(f"[skip] {run['name']} already completed", flush=True)
            continue
        jobs.append((run["name"], lambda g, run=run: build_cmd(run, defaults, a.ink_dir, a.manifest, a.out_root, g)[1]))
    t0 = time.time()
    results = run_queue(jobs, a.gpus, a.out_root, a.poll_sec, keep_pt=a.keep_pt)
    print(f"all runs finished in {(time.time() - t0) / 60:.1f} min: {results}", flush=True)
    from src import summarize
    base = os.path.basename(a.out_root.rstrip("/\\")) or "runs"
    summarize.main(["--runs", a.out_root,
                    "--out", os.path.join(os.path.dirname(a.out_root.rstrip("/\\")) or ".", "summary", f"{base}.csv")])
    return 0 if all(rc == 0 for rc in results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
