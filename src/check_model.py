"""Probe the REAL TrOCR API of the installed transformers version (nothing is assumed).

Every probe is wrapped: a failure is recorded with its error text, never hidden or patched.
It reports: processor/model classes, image size and patch size the encoder expects, special-token
ids, one forward pass with labels on a real rendered line (loss), one generate() call, and whether
NON-SQUARE inputs (long lines) are accepted by the encoder, with and without interpolate_pos_encoding.
The model is NOT fine-tuned; generated text from the pretrained model is expected to be garbage.

Usage (CPU is fine; downloads the checkpoint, ~1 GB for base):
  python -m src.check_model --ink_dir data/InkData_line --manifest outputs/validation/manifest.csv
"""
import argparse, csv, json, os, sys, time


def probe(results, name, fn):
    t = time.time()
    try:
        results[name] = {"ok": True, "info": fn(), "sec": round(time.time() - t, 1)}
    except Exception as e:  # recorded, not hidden
        results[name] = {"ok": False, "error": f"{type(e).__name__}: {e}"[:600]}


def find_attr(model, name):
    """Look for a config attribute in every plausible place; return {place: value} or None."""
    places = {"config": getattr(model, "config", None),
              "config.decoder": getattr(getattr(model, "config", None), "decoder", None),
              "generation_config": getattr(model, "generation_config", None),
              "decoder.config": getattr(getattr(model, "decoder", None), "config", None)}
    found = {}
    for where, obj in places.items():
        if obj is None:
            continue
        try:
            found[where] = getattr(obj, name)
        except AttributeError:
            continue
    return found or None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ink_dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--model", default="microsoft/trocr-base-handwritten")
    ap.add_argument("--sizes", nargs="+", default=["96x1536", "128x1024", "128x1536", "192x1536"], help="HxW to try")
    ap.add_argument("--out_dir", default="outputs/model_check")
    a = ap.parse_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)
    R, S = {}, {}

    import numpy as np, torch, transformers
    S.update(model=a.model, torch=torch.__version__, transformers=transformers.__version__,
             cuda=torch.cuda.is_available())
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    from src.preprocessing import parse_inkml_lines, render_canvas, render_line

    processor = TrOCRProcessor.from_pretrained(a.model)
    model = VisionEncoderDecoderModel.from_pretrained(a.model)
    model.eval()
    def config_summary():
        ec, dc = model.config.encoder, model.config.decoder
        d = dict(processor_class=type(processor).__name__,
                 image_processor_class=type(processor.image_processor).__name__,
                 image_processor_size=str(getattr(processor.image_processor, "size", None)),
                 encoder_class=type(model.encoder).__name__, decoder_class=type(model.decoder).__name__,
                 encoder_image_size=getattr(ec, "image_size", None),
                 encoder_patch_size=getattr(ec, "patch_size", None),
                 tokenizer_len=len(processor.tokenizer),
                 n_params_million=round(sum(p.numel() for p in model.parameters()) / 1e6, 1))
        for name in ["decoder_start_token_id", "pad_token_id", "eos_token_id", "bos_token_id",
                     "vocab_size", "max_position_embeddings"]:
            d[name + "_found_at"] = find_attr(model, name)  # {where: value} or None; never assumed
        return d

    probe(R, "config_summary", config_summary)

    # The previous run showed these ids exist on config.decoder but NOT on the top-level
    # VisionEncoderDecoderConfig, and forward(labels=...) needs pad_token_id there. Copy the
    # checkpoint's own decoder values (nothing invented) and record exactly what was set.
    def set_ids():
        dec, done = model.config.decoder, {}
        for name in ["pad_token_id", "decoder_start_token_id", "eos_token_id"]:
            setattr(model.config, name, getattr(dec, name))
            done[name] = getattr(model.config, name)
        return done

    probe(R, "set_top_level_ids_from_decoder_config", set_ids)

    with open(a.manifest, encoding="utf-8-sig", newline="") as f:
        row = next(csv.DictReader(f))
    index = {}
    for dp, _, fs in os.walk(a.ink_dir):
        for fn in fs:
            if fn.lower().endswith(".inkml"):
                index[fn[:-6]] = os.path.join(dp, fn)
    ln = {l.line_id: l for l in parse_inkml_lines(index[row["file"]])[0]}[row["group_id"]]
    S["sample_line"] = dict(file=row["file"], group_id=row["group_id"], text=ln.text)
    tok = processor.tokenizer
    labels = tok(ln.text, return_tensors="pt", padding="max_length", max_length=160, truncation=False).input_ids
    labels_masked = labels.clone()
    labels_masked[labels_masked == tok.pad_token_id] = -100
    mean = list(getattr(processor.image_processor, "image_mean", [0.5] * 3))
    std = list(getattr(processor.image_processor, "image_std", [0.5] * 3))
    S["normalization_used"] = dict(mean=mean, std=std, source="processor.image_processor (default 0.5 if absent)")

    def to_tensor(img):
        x = torch.from_numpy(np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1)
        m = torch.tensor(mean).view(3, 1, 1); sd = torch.tensor(std).view(3, 1, 1)
        return ((x - m) / sd).unsqueeze(0)

    std_img = render_line(ln.strokes).convert("RGB")

    def fwd():
        pv = processor(images=std_img, return_tensors="pt").pixel_values
        with torch.no_grad():
            out = model(pixel_values=pv, labels=labels_masked)
        return dict(pixel_values_shape=list(pv.shape), loss=float(out.loss), logits_shape=list(out.logits.shape))

    probe(R, "forward_with_labels_standard_384x384_processor", fwd)

    for s_ in a.sizes:
        h, w = (int(v) for v in s_.split("x"))
        pv = to_tensor(render_canvas(ln.strokes, h, w))

        def enc_shape(pv=pv):
            with torch.no_grad():
                return list(model.encoder(pixel_values=pv, interpolate_pos_encoding=True).last_hidden_state.shape)

        def full_via_enc(pv=pv):
            with torch.no_grad():
                enc = model.encoder(pixel_values=pv, interpolate_pos_encoding=True)
                out = model(encoder_outputs=enc, labels=labels_masked)
            return dict(loss=float(out.loss), logits_shape=list(out.logits.shape))

        def full_kwarg(pv=pv):
            with torch.no_grad():
                out = model(pixel_values=pv, labels=labels_masked, interpolate_pos_encoding=True)
            return dict(loss=float(out.loss))

        def gen_via_enc(pv=pv):
            with torch.no_grad():
                enc = model.encoder(pixel_values=pv, interpolate_pos_encoding=True)
                ids = model.generate(encoder_outputs=enc, max_new_tokens=20)
            return dict(ids_shape=list(ids.shape), text=tok.batch_decode(ids, skip_special_tokens=True)[0])

        probe(R, f"{s_}_encoder_interpolate", enc_shape)
        probe(R, f"{s_}_full_forward_via_encoder_outputs", full_via_enc)
        probe(R, f"{s_}_full_forward_interpolate_kwarg", full_kwarg)
        probe(R, f"{s_}_generate_via_encoder_outputs", gen_via_enc)

    def processor_size_kwarg():
        r = processor.image_processor(images=std_img, size={"height": 96, "width": 1536}, return_tensors="pt")
        return list(r.pixel_values.shape)

    probe(R, "processor_accepts_custom_size_kwarg_96x1536", processor_size_kwarg)

    out = dict(summary=S, probes=R)
    with open(os.path.join(a.out_dir, "model_check.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
