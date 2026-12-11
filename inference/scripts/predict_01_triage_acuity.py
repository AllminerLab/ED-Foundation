import argparse
import json
import os
import sys
import pandas as pd
import torch

from ed_infer_core import (
    TOKENIZER_DIR,
    WEIGHTS_DIR,
    SingleDatasetFeatureExtractor,
    load_scalers,
    predict_with_linear_head,
    preprocess_triage,
)

CLASS_NAMES = ["Level 1 (Resuscitation)", "Level 2 (Emergent)", "Level 3 (Urgent)", "Level 4 (Less Urgent)", "Level 5 (Non-Urgent)"]


def predict_records(records, extractor, sc, args, device):
    df = pd.DataFrame(records)
    input_ids, attn, tab = preprocess_triage(df, sc, args.tokenizer_dir, tokenizer_type=args.tokenizer_type)
    z = extractor.extract(input_ids, attn, tab, device, bs=max(1, min(64, len(records))))
    preds, probs, _ = predict_with_linear_head(z, args.head, use_val_calibration=not args.raw_argmax)
    results = []
    for i, rec in enumerate(records):
        pid = rec.get("patient_id", rec.get("sample_id", f"patient_{i}"))
        pred_idx = int(preds[i])
        results.append({
            "patient_id": pid,
            "task": "triage_esi",
            "predicted_class": pred_idx + 1,
            "predicted_label": CLASS_NAMES[pred_idx],
            "probabilities": {str(c + 1): round(float(probs[i, c]), 6) for c in range(probs.shape[1])},
        })
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input_json", default=None)
    p.add_argument("--patient_json", default=None)
    p.add_argument("--interactive", action="store_true")
    p.add_argument("--output_json", default=None)
    p.add_argument("--backbone", default=WEIGHTS_DIR / "backbone.pt")
    p.add_argument("--head", default=WEIGHTS_DIR / "linear_heads" / "triage_acuity_linear.pt")
    p.add_argument("--tokenizer_type", default="bert", choices=["bert", "simple_ed"])
    p.add_argument("--tokenizer_dir", default=TOKENIZER_DIR)
    p.add_argument("--raw_argmax", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    sc = load_scalers()["triage"]
    device = torch.device(args.device)
    extractor = SingleDatasetFeatureExtractor("triage", sc["tab_dim"]).to(device)
    extractor.load_from_backbone_ckpt(args.backbone)

    if args.interactive:
        print(json.dumps({"status": "ready", "task": "triage_esi"}, ensure_ascii=False), flush=True)
        for line in sys.stdin:
            s = line.strip()
            if not s or s.lower() in ("quit", "exit"):
                break
            rec = json.loads(s)
            recs = rec if isinstance(rec, list) else [rec]
            res = predict_records(recs, extractor, sc, args, device)
            print(json.dumps(res[0] if len(res) == 1 else res, ensure_ascii=False), flush=True)
        return

    if args.patient_json is not None:
        raw = json.loads(args.patient_json)
    elif args.input_json is not None:
        with open(args.input_json, "r", encoding="utf-8") as f:
            raw = json.load(f)
    else:
        raise ValueError("Provide --input_json, --patient_json, or --interactive")

    records = raw if isinstance(raw, list) else [raw]
    results = predict_records(records, extractor, sc, args, device)
    out_obj = results[0] if (not isinstance(raw, list) and len(results) == 1) else results
    text = json.dumps(out_obj, indent=2, ensure_ascii=False)
    print(text)
    if args.output_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
