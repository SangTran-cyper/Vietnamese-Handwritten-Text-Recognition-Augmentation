"""One training run = one experiment configuration (model + canvas + augmentation + data fraction + seed).

Protocol (fixed for all experiments, recorded in config.json):
  * train on a nested subset of the TRAIN split only; validation split used for checkpoint selection and early
    stopping (criterion: validation CER, micro, lower is better); test split is evaluated ONCE at the end with the best
    checkpoint and is never used to choose anything.
  * AdamW + linear warmup/decay, fp16 autocast on CUDA, greedy decoding for validation and test.
  * every epoch: train loss, validation loss, validation CER/WER (src.metrics rule) are appended to log.jsonl.
  * resumable: last.pt (model+optimizer+scheduler+scaler+progress) is written each epoch; --resume continues.
  * augmentation (--aug B|C|D with --aug_config) is applied to the TRAIN set only; the full augmentation config is
    copied into config.json. Experiment A = --aug none.
  * after the test pass: metrics_test.json, predictions_test.csv and error_analysis/ (src.error_analysis) are written.
Smoke test (minutes):  --epochs 1 --max_train_steps 20 --val_max 32 --skip_test
Hyper-parameter defaults are PROVISIONAL starting values (not tuned); choose them on validation, then freeze.
"""
import argparse, csv, json, os, platform, random, sys, time, traceback


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--ink_dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out_root", default="outputs/runs")
    ap.add_argument("--model", default="microsoft/trocr-base-handwritten")
    ap.add_argument("--canvas", default="96x1536")
    ap.add_argument("--aug", default="none", choices=["none", "B", "C", "D", "BD"])
    ap.add_argument("--aug_config", default=None, help="JSON file (configs/aug_*.json); required for B/C/D")
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--subset_seed", type=int, default=42, help="data-subset seed; keep fixed across experiments")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--warmup_ratio", type=float, default=0.05)
    ap.add_argument("--max_grad_norm", type=float, default=1.0)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--max_len", type=int, default=160)
    ap.add_argument("--max_new_tokens", type=int, default=160)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--eval_batch_size", type=int, default=32, help="decoding is sequential, so larger batches are much faster")
    ap.add_argument("--val_max", type=int, default=0, help="0 = full validation split; else a fixed random subset (smoke/pilot)")
    ap.add_argument("--test_max", type=int, default=0, help="0 = full test split; smoke tests only")
    ap.add_argument("--eval_subset_seed", type=int, default=0, help="seed of the random val/test subset; keep fixed")
    ap.add_argument("--max_train_steps", type=int, default=0, help="smoke test only")
    ap.add_argument("--min_train_steps", type=int, default=0,
                    help="if >0, epochs are raised to reach at least this many optimizer steps (small data fractions)")
    ap.add_argument("--no_amp", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--skip_test", action="store_true")
    ap.add_argument("--keep_best", action="store_true", help="keep the best model as best_fp16.pt (~0.7 GB)")
    ap.add_argument("--gpu", type=int, default=0)
    return ap.parse_args(argv)


def write_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def run(a):
    import numpy as np, torch, transformers
    from torch.utils.data import DataLoader
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel, get_linear_schedule_with_warmup
    from src.augmentations import build_augmenter, load_config
    from src.benchmark_step import _make_scaler
    from src import error_analysis
    from src.dataset import LineDataset, collate_numpy, load_manifest
    from src.evaluate import evaluate_predictions
    from src.fractions import nested_subset, subset_stats
    from src.metrics import NORMALIZATION_RULE
    from src.text_overlap import train_ngram_set

    out = os.path.join(a.out_root, a.name)
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    if a.aug != "none" and not a.aug_config:
        raise ValueError(f"--aug {a.aug} needs --aug_config")
    aug_cfg = load_config(a.aug_config) if a.aug != "none" else None
    augment = build_augmenter(a.aug, aug_cfg) if aug_cfg else None
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    cuda = torch.cuda.is_available()
    device = f"cuda:{a.gpu}" if cuda else "cpu"
    use_amp = cuda and not a.no_amp
    H, W = (int(v) for v in a.canvas.split("x"))

    processor = TrOCRProcessor.from_pretrained(a.model)
    tok = processor.tokenizer
    model = VisionEncoderDecoderModel.from_pretrained(a.model)
    for name in ["pad_token_id", "decoder_start_token_id", "eos_token_id"]:
        setattr(model.config, name, getattr(model.config.decoder, name))
    ip = processor.image_processor
    mean, std = tuple(ip.image_mean), tuple(ip.image_std)       # read from the processor, not assumed
    model.to(device)

    all_train = load_manifest(a.manifest, "train")
    val_rows = load_manifest(a.manifest, "validation")
    test_rows = load_manifest(a.manifest, "test")
    def fixed_subset(rows, k):
        if not k or k >= len(rows):
            return rows
        keep = sorted(random.Random(a.eval_subset_seed).sample(range(len(rows)), k))
        return [rows[i] for i in keep]

    val_rows, test_rows = fixed_subset(val_rows, a.val_max), fixed_subset(test_rows, a.test_max)
    train_rows = nested_subset(all_train, a.fraction, a.subset_seed)
    grams = train_ngram_set(all_train, 4)   # strata are defined vs the FULL train text, fixed across fractions
    with open(os.path.join(out, "train_subset.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["file", "group_id", "writer_id"])
        w.writerows([[r["file"], r["group_id"], r["writer_id"]] for r in train_rows])

    cfg = dict(vars(a), augmentation_config=aug_cfg, n_train_lines=len(train_rows), train_subset=subset_stats(train_rows),
               n_val_lines=len(val_rows), n_test_lines=len(test_rows), normalization=NORMALIZATION_RULE,
               decoding="greedy (num_beams=1)", amp_fp16=use_amp, mean=mean, std=std,
               env=dict(python=platform.python_version(), torch=torch.__version__, transformers=transformers.__version__,
                        device=device, gpu=torch.cuda.get_device_name(a.gpu) if cuda else None))
    write_json(os.path.join(out, "config.json"), cfg)

    def collate(items):
        b = collate_numpy(items)
        return dict(pixel_values=torch.from_numpy(b["pixel_values"]), labels=torch.from_numpy(b["labels"]))

    def make_ds(rows, augment=None):
        return LineDataset(rows, a.ink_dir, tok, canvas=(H, W), max_len=a.max_len, mean=mean, std=std, augment=augment)

    train_ds = make_ds(train_rows, augment)          # only the training set is ever augmented
    val_loader = DataLoader(make_ds(val_rows), batch_size=a.eval_batch_size, shuffle=False,
                            num_workers=a.num_workers, collate_fn=collate)

    @torch.no_grad()
    def predict(loader):
        model.eval()
        tot, n, hyps = 0.0, 0, []
        for b in loader:
            pv, lb = b["pixel_values"].to(device), b["labels"].to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                enc = model.encoder(pixel_values=pv, interpolate_pos_encoding=True)
                loss = model(encoder_outputs=enc, labels=lb).loss
                ids = model.generate(encoder_outputs=enc, max_new_tokens=a.max_new_tokens, num_beams=1)
            tot += float(loss.detach()) * len(pv); n += len(pv)
            hyps += tok.batch_decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        return tot / n, hyps

    steps_per_epoch = (len(train_ds) + a.batch_size - 1) // a.batch_size
    epochs = a.epochs
    if a.min_train_steps:
        epochs = max(epochs, -(-a.min_train_steps // steps_per_epoch))
    total_steps = steps_per_epoch * epochs
    with open(os.path.join(out, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    cfg.update(steps_per_epoch=steps_per_epoch, epochs_effective=epochs, total_steps_planned=total_steps)
    write_json(os.path.join(out, "config.json"), cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    sched = get_linear_schedule_with_warmup(opt, int(a.warmup_ratio * total_steps), total_steps)
    scaler = _make_scaler(torch, use_amp)

    best_path, last_path = os.path.join(out, "best.pt"), os.path.join(out, "last.pt")
    start_epoch, best_cer, bad, step = 0, float("inf"), 0, 0
    if a.resume and os.path.exists(last_path):
        ck = torch.load(last_path, map_location="cpu")
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, best_cer, bad, step = ck["epoch"] + 1, ck["best_cer"], ck["bad"], ck["step"]
        print(f"resumed after epoch {ck['epoch']} (best val CER {best_cer:.4f})", flush=True)
        del ck

    log_path = os.path.join(out, "log.jsonl")
    stopped = None
    epoch = start_epoch - 1
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(start_epoch, epochs):
        g = torch.Generator(); g.manual_seed(a.seed * 1000 + epoch)   # same order after a resume
        loader = DataLoader(train_ds, batch_size=a.batch_size, shuffle=True, generator=g,
                            num_workers=a.num_workers, collate_fn=collate)
        model.train()
        t_ep, run_loss, n_seen = time.time(), 0.0, 0
        for b in loader:
            pv, lb = b["pixel_values"].to(device), b["labels"].to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                loss = model(pixel_values=pv, labels=lb, interpolate_pos_encoding=True).loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite training loss at step {step}")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.max_grad_norm)
            scaler.step(opt); scaler.update(); sched.step()
            run_loss += float(loss.detach()) * len(pv); n_seen += len(pv); step += 1
            if a.max_train_steps and step >= a.max_train_steps:
                stopped = "max_train_steps (smoke test)"; break
        train_loss = run_loss / max(n_seen, 1)
        t_train = time.time() - t_ep
        val_loss, hyps = predict(val_loader)
        vm, _ = evaluate_predictions(val_rows, hyps, grams)
        rec = dict(epoch=epoch, step=step, train_loss=train_loss, val_loss=val_loss,
                   val_cer_micro=vm["all"]["cer_micro"], val_wer_micro=vm["all"]["wer_micro"],
                   val_cer_macro=vm["all"]["cer_macro"], val_wer_macro=vm["all"]["wer_macro"],
                   val_cer_novel=vm["novel"]["cer_micro"], val_cer_seen=vm["seen"]["cer_micro"], n_val=vm["n_lines"],
                   val_ref_chars=vm["all"]["ref_chars"], val_ref_words=vm["all"]["ref_words"],
                   lr=sched.get_last_lr()[0], sec_train=round(t_train, 1), sec_epoch=round(time.time() - t_ep, 1))
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(json.dumps(rec, ensure_ascii=False), flush=True)
        cer = rec["val_cer_micro"]
        if cer is not None and cer < best_cer:
            best_cer, bad = cer, 0
            torch.save(model.state_dict(), best_path)
        else:
            bad += 1
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        scaler=scaler.state_dict(), epoch=epoch, best_cer=best_cer, bad=bad, step=step), last_path)
        if stopped:
            break
        if bad >= a.patience:
            stopped = f"early stopping (no val CER improvement for {a.patience} epochs)"; break

    result = dict(best_val_cer_micro=best_cer, epochs_run=epoch + 1, stopped=stopped,
                  peak_gpu_mem_gb=round(torch.cuda.max_memory_allocated(device) / 1e9, 2) if cuda else None)
    if not a.skip_test and os.path.exists(best_path):
        model.load_state_dict(torch.load(best_path, map_location=device))   # best by VALIDATION only
        test_loader = DataLoader(make_ds(test_rows), batch_size=a.eval_batch_size, shuffle=False,
                                 num_workers=a.num_workers, collate_fn=collate)
        test_loss, hyps = predict(test_loader)
        tm, lines = evaluate_predictions(test_rows, hyps, grams)
        tm["test_loss"] = test_loss
        write_json(os.path.join(out, "metrics_test.json"), tm)
        cols = list(lines[0].keys())
        with open(os.path.join(out, "predictions_test.csv"), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(lines)
        result["test_cer_micro"], result["test_wer_micro"] = tm["all"]["cer_micro"], tm["all"]["wer_micro"]
        error_analysis.write_reports(lines, os.path.join(out, "error_analysis"))
    if a.keep_best and os.path.exists(best_path):
        sd = torch.load(best_path, map_location="cpu")
        torch.save({k: (v.half() if v.is_floating_point() else v) for k, v in sd.items()}, os.path.join(out, "best_fp16.pt"))
        del sd
    if not (stopped and stopped.startswith("max_train_steps")):   # smoke runs keep files so --resume can be tested
        for p in [last_path, best_path]:
            if os.path.exists(p):
                os.remove(p)
    result["sec_total"] = round(time.time() - t0, 1)
    write_json(os.path.join(out, "status.json"), dict(status="completed", **result))
    print("DONE", json.dumps(result, ensure_ascii=False), flush=True)
    return result


def main(argv=None):
    a = parse_args(argv)
    out = os.path.join(a.out_root, a.name)
    os.makedirs(out, exist_ok=True)
    try:
        run(a)
        return 0
    except BaseException as e:   # record the failure, then re-raise (never hidden)
        write_json(os.path.join(out, "status.json"),
                   dict(status="failed", error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    sys.exit(main())
