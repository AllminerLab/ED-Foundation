import argparse
import os
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

from ed_infer_core import (
    TOKENIZER_DIR,
    WEIGHTS_DIR,
    SingleDatasetFeatureExtractor,
    exact_risk_weighted_hr_recall,
    load_scalers,
    predict_with_linear_head,
    preprocess_triage,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input_csv", required=True)
    p.add_argument("--output_csv", required=True)
    p.add_argument("--backbone", default=WEIGHTS_DIR / "backbone.pt")
    p.add_argument("--head", default=WEIGHTS_DIR / "linear_heads" / "triage_acuity_linear.pt")
    p.add_argument("--tokenizer_type", default="bert", choices=["bert", "simple_ed"])
    p.add_argument("--tokenizer_dir", default=TOKENIZER_DIR)
    p.add_argument("--label_col", default="label")
    p.add_argument("--evaluate", action="store_true")
    p.add_argument("--raw_argmax", action="store_true")
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    df = pd.read_csv(args.input_csv, low_memory=False)
    sc = load_scalers()["triage"]
    input_ids, attn, tab = preprocess_triage(df, sc, args.tokenizer_dir, tokenizer_type=args.tokenizer_type)

    device = torch.device(args.device)
    extractor = SingleDatasetFeatureExtractor("triage", sc["tab_dim"]).to(device)
    extractor.load_from_backbone_ckpt(args.backbone)
    z = extractor.extract(input_ids, attn, tab, device, bs=args.batch_size)

    preds, probs, _ = predict_with_linear_head(z, args.head, use_val_calibration=not args.raw_argmax)
    out_dict = {
        "sample_id": df["sample_id"] if "sample_id" in df.columns else np.arange(len(df)),
        "pred_esi_level": preds + 1,
    }
    for c in range(probs.shape[1]):
        out_dict[f"prob_esi_level_{c + 1}"] = np.round(probs[:, c], 6)
    os.makedirs(os.path.dirname(os.path.abspath(args.output_csv)), exist_ok=True)
    pd.DataFrame(out_dict).to_csv(args.output_csv, index=False)
    print(f"[01:TRIAGE] Wrote {len(df):,} predictions -> {args.output_csv}")

    if args.evaluate and args.label_col and args.label_col in df.columns:
        raw_y = pd.to_numeric(df[args.label_col], errors="coerce").fillna(-999).to_numpy()
        valid = raw_y >= 0
        y = raw_y[valid].astype(int) - 1
        p_val = preds[valid]
        pres = sorted(np.unique(y).tolist())
        mf1 = f1_score(y, p_val, labels=pres, average="macro", zero_division=0)
        hr_w, r1, r2 = exact_risk_weighted_hr_recall(y, p_val)
        print(f"[01:TRIAGE EVAL] N={len(y):,} | Macro-F1={mf1:.4f} | Exact Risk-Weighted HR-Recall={hr_w:.4f} (R_L1={r1:.4f}, R_L2={r2:.4f})")


if __name__ == "__main__":
    main()
