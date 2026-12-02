"""Measure the REAL cost of one training step (forward + backward + AdamW) for each canvas size / batch size.

Purpose: plan the experiment budget from measurements instead of guesses. Run it on the machine that will
train (Kaggle GPU). It is a measurement only: the model weights drift during it and nothing is saved.
A config that runs out of memory is recorded (oom=true), and larger batch sizes of that canvas are skipped.

Usage (Kaggle cell or terminal):
  python -m src.benchmark_step --ink_dir <InkData_line dir> --manifest <manifest.csv>
Output: <out_dir>/benchmark.json and a printed table.
"""
import argparse, gc, json, math, os, statistics, sys, time


def summarize(records, n_train):
    """Add estimated minutes per epoch over n_train lines to each ok record (pure function)."""
    out = []
    for r in records:
        r = dict(r)
        if r.get("ok") and r.get("samples_per_sec"):
            r["est_epoch_min"] = round(n_train / r["samples_per_sec"] / 60, 1)
        out.append(r)
    return out


def _make_scaler(torch, enabled):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except Exception:
        return torch.cuda.amp.GradScaler(enabled=enabled)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ink_dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--model", default="microsoft/trocr-base-handwritten")
    ap.add_argument("--canvases", nargs="+", default=["96x1536", "96x2048"])
    ap.add_argument("--batch_sizes", nargs="+", type=int, default=[2, 4, 8, 16])
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--no_amp", action="store_true")
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--out_dir", default="outputs/benchmark")
    a = ap.parse_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)

    import torch, transformers
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    from src.dataset import LineDataset, collate_numpy, load_manifest

    cuda = torch.cuda.is_available()
    device = "cuda" if cuda else "cpu"
    use_amp = cuda and not a.no_amp
    info = dict(torch=torch.__version__, transformers=transformers.__version__, device=device,
                gpu=torch.cuda.get_device_name(0) if cuda else None,
                gpu_mem_gb=round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1) if cuda else None,
                amp_fp16=use_amp, n_gpus_visible=torch.cuda.device_count() if cuda else 0)

    processor = TrOCRProcessor.from_pretrained(a.model)
    model = VisionEncoderDecoderModel.from_pretrained(a.model)
    for name in ["pad_token_id", "decoder_start_token_id", "eos_token_id"]:
        setattr(model.config, name, getattr(model.config.decoder, name))
    ip = processor.image_processor
    mean, std = getattr(ip, "image_mean", None), getattr(ip, "image_std", None)
    info["normalization"] = dict(mean=mean, std=std, read_from_processor=mean is not None and std is not None)
    mean = tuple(mean) if mean is not None else (0.5,) * 3
    std = tuple(std) if std is not None else (0.5,) * 3
    if a.grad_ckpt:
        try:
            model.gradient_checkpointing_enable(); info["grad_ckpt"] = "enabled"
        except Exception as e:
            info["grad_ckpt"] = f"FAILED: {type(e).__name__}: {e}"[:300]
    model.to(device).train()

    train_rows = load_manifest(a.manifest, "train")
    rows = train_rows[:max(a.batch_sizes)]
    records = []
    for cs in a.canvases:
        H, W = (int(v) for v in cs.split("x"))
        ds = LineDataset(rows, a.ink_dir, processor.tokenizer, canvas=(H, W), mean=mean, std=std)
        items = [ds[i] for i in range(len(ds))]
        skip = False
        for bs in a.batch_sizes:
            rec = dict(canvas=cs, batch_size=bs)
            if skip:
                rec.update(ok=False, oom=True, error="skipped: smaller batch already out of memory")
                records.append(rec); continue
            opt = scaler = pv = lb = None
            try:
                b = collate_numpy((items * math.ceil(bs / len(items)))[:bs])
                pv = torch.from_numpy(b["pixel_values"]).to(device)
                lb = torch.from_numpy(b["labels"]).to(device)
                opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
                scaler = _make_scaler(torch, use_amp)
                if cuda:
                    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
                times, losses = [], []
                for step in range(a.warmup + a.steps):
                    t = time.time()
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
                        loss = model(pixel_values=pv, labels=lb, interpolate_pos_encoding=True).loss
                    scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
                    if cuda:
                        torch.cuda.synchronize()
                    if step >= a.warmup:
                        times.append(time.time() - t)
                    losses.append(float(loss.detach()))
                med = statistics.median(times)
                rec.update(ok=True, sec_per_step=round(med, 3), samples_per_sec=round(bs / med, 2),
                           peak_mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if cuda else None,
                           loss_first=round(losses[0], 3), loss_last=round(losses[-1], 3),
                           all_losses_finite=all(math.isfinite(x) for x in losses))
            except Exception as e:
                oom = "out of memory" in str(e).lower()
                rec.update(ok=False, oom=oom, error=f"{type(e).__name__}: {e}"[:300])
                skip = oom
            finally:
                del opt, scaler, pv, lb
                gc.collect()
                if cuda:
                    torch.cuda.empty_cache()
            records.append(rec)
    records = summarize(records, len(load_manifest(a.manifest, "train")))
    out = dict(info=info, n_train_lines=len(load_manifest(a.manifest, "train")), records=records)
    with open(os.path.join(a.out_dir, "benchmark.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(info, ensure_ascii=False, indent=2))
    print(f"{'canvas':10} {'bs':>3} {'ok':>5} {'s/step':>8} {'samp/s':>8} {'peakGB':>7} {'epoch_min':>9}")
    for r in records:
        print(f"{r['canvas']:10} {r['batch_size']:>3} {str(r['ok']):>5} {r.get('sec_per_step', '-'):>8} "
              f"{r.get('samples_per_sec', '-'):>8} {str(r.get('peak_mem_gb', '-')):>7} {r.get('est_epoch_min', '-'):>9}"
              + ("" if r["ok"] else f"  {r.get('error', '')[:60]}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
