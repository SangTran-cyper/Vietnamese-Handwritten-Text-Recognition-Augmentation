import json, os, sys, tempfile, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from test_data_validation import make_file
from src import data_validation, export_splits, summarize
from src.experiment_runner import build_cmd, check_plan, is_completed, run_queue

ROOT = os.path.join(os.path.dirname(__file__), "..")


class Runner(unittest.TestCase):
    def test_build_cmd_flags(self):
        name, cmd = build_cmd({"name": "x", "aug": "B", "skip_test": True, "keep_best": False, "lr": 5e-05},
                              {"epochs": 3}, "INK", "MAN", "OUT", 1, python="py")
        self.assertEqual(name, "x")
        self.assertEqual(cmd[:4], ["py", "-m", "src.train", "--name"])
        self.assertIn("--skip_test", cmd); self.assertNotIn("--keep_best", cmd)
        self.assertEqual(cmd[cmd.index("--gpu") + 1], "1")
        self.assertEqual(cmd[cmd.index("--epochs") + 1], "3")
        self.assertEqual(cmd[cmd.index("--aug") + 1], "B")

    def test_plans_in_repo_are_valid(self):
        for fn in ["smoke_all.json", "pilot_canvas.json"]:
            with open(os.path.join(ROOT, "configs", fn), encoding="utf-8") as f:
                check_plan(json.load(f))
        for fn in ["main_tier1_full_data.json", "main_tier2_fractions.json"]:
            with open(os.path.join(ROOT, "configs", fn), encoding="utf-8") as f:
                p = json.load(f)
            check_plan(p)                                     # canvas was set after the pilot
            self.assertEqual(p["defaults"]["canvas"], "96x1536")
        with self.assertRaises(ValueError):
            check_plan({"defaults": {"canvas": "CHOOSE_AFTER_PILOT"}, "runs": [{"name": "a"}]})
        with self.assertRaises(ValueError):
            check_plan({"runs": [{"name": "a"}, {"name": "a"}]})

    def test_queue_runs_jobs_and_reports_failure(self):
        out = tempfile.mkdtemp()
        py = sys.executable
        jobs = [("ok", lambda g: [py, "-c", "print('hi')"]), ("bad", lambda g: [py, "-c", "raise SystemExit(3)"]),
                ("ok2", lambda g: [py, "-c", "print('x')"])]
        res = run_queue(jobs, [0, 1], out, poll_sec=0.2, progress=False)
        self.assertEqual(res, {"ok": 0, "bad": 3, "ok2": 0})
        self.assertTrue(os.path.exists(os.path.join(out, "ok", "stdout.log")))
        os.makedirs(os.path.join(out, "done"))
        with open(os.path.join(out, "done", "status.json"), "w") as f:
            json.dump({"status": "completed"}, f)
        self.assertTrue(is_completed(out, "done")); self.assertFalse(is_completed(out, "ok"))


class Summary(unittest.TestCase):
    def test_reads_only_what_runs_wrote(self):
        d = tempfile.mkdtemp(); r = os.path.join(d, "runs", "A_f100_s42"); os.makedirs(r)
        with open(os.path.join(r, "config.json"), "w") as f:
            json.dump({"aug": "none", "fraction": 1.0, "seed": 42, "canvas": "96x1536"}, f)
        with open(os.path.join(r, "log.jsonl"), "w") as f:
            f.write(json.dumps({"epoch": 0, "val_cer_micro": 0.3}) + "\n" + json.dumps({"epoch": 1, "val_cer_micro": 0.2}) + "\n")
        os.makedirs(os.path.join(d, "runs", "unfinished"))
        with open(os.path.join(d, "runs", "unfinished", "config.json"), "w") as f:
            json.dump({"aug": "B"}, f)
        out = os.path.join(d, "summary.csv")
        summarize.main(["--runs", os.path.join(d, "runs"), "--out", out])
        self.assertTrue(os.path.exists(out))
        rows = {n: summarize.summarize_run(os.path.join(d, "runs", n)) for n in ["A_f100_s42", "unfinished"]}
        self.assertEqual(rows["A_f100_s42"]["best_epoch"], 1)
        self.assertAlmostEqual(rows["A_f100_s42"]["best_val_cer"], 0.2)
        self.assertEqual(rows["A_f100_s42"]["status"], "unfinished")      # no status.json -> not "completed"
        self.assertIsNone(rows["A_f100_s42"].get("test_cer"))              # nothing invented
        self.assertEqual(rows["unfinished"]["status"], "unfinished")


class Splits(unittest.TestCase):
    def _manifest(self, writers):
        d = tempfile.mkdtemp(); os.makedirs(os.path.join(d, "ink"))
        args = ["--split"]
        for i, (sp, w) in enumerate(writers):
            make_file(os.path.join(d, "ink", f"f{i}.inkml"), w, ["một hai"])
            p = os.path.join(d, f"{sp}.txt")
            with open(p, "a", encoding="utf-8") as f:
                f.write(f"f{i}.inkml\n")
        args += [f"{sp}={os.path.join(d, sp + '.txt')}" for sp in sorted({s for s, _ in writers})]
        data_validation.main(["--ink_dir", os.path.join(d, "ink"), "--out_dir", os.path.join(d, "v"),
                              "--render_samples", "0"] + args)
        return d, os.path.join(d, "v", "manifest.csv")

    def test_export_ok(self):
        d, m = self._manifest([("train", "id_1"), ("train", "id_2"), ("test", "id_3")])
        self.assertEqual(export_splits.main(["--manifest", m, "--out_dir", os.path.join(d, "s")]), 0)
        with open(os.path.join(d, "s", "train_writers.txt"), encoding="utf-8") as f:
            self.assertEqual(f.read().split(), ["id_1", "id_2"])

    def test_export_refuses_leak(self):
        d, m = self._manifest([("train", "id_1"), ("test", "id_1")])
        self.assertEqual(export_splits.main(["--manifest", m, "--out_dir", os.path.join(d, "s")]), 1)
        self.assertFalse(os.path.exists(os.path.join(d, "s")))


if __name__ == "__main__":
    unittest.main()
