import argparse
import os
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from ed_infer_core import (
    INFERENCE_DIR,
    TOKENIZER_DIR,
    WEIGHTS_DIR,
    PretrainedVisionEncoder,
    SingleDatasetFeatureExtractor,
    fuse_with_vision,
    has_any_valid_image,
    load_scalers,
    predict_with_linear_head,
    preprocess_outcome,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input_csv", required=True)
    p.add_argument("--output_csv", required=True)
    p.add_argument("--backbone", default=WEIGHTS_DIR / "backbone.pt")
    p.add_argument("--head", default=WEIGHTS_DIR / "linear_heads" / "outcome_severity_linear.pt")
    p.add_argument("--vision_encoder", default=WEIGHTS_DIR / "vision_encoder_pretrained.pt")
    p.add_argument("--image_root", default=INFERENCE_DIR)
    p.add_argument("--vision_weight", type=float, default=0.05)
    p.add_argument("--tokenizer_type", default="bert", choices=["bert", "simple_ed"])
    p.add_argument("--tokenizer_dir", default=TOKENIZER_DIR)
    p.add_argument("--label_col", default="severity_label")
    p.add_argument("--evaluate", action="store_true")
    p.add_argument("--raw_argmax", action="store_true")
    p.add_argument("--batch_size", type=int, default=192)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    df = pd.read_csv(args.input_csv, low_memory=False)
    y = None
    if args.evaluate and args.label_col and args.label_col in df.columns:
        raw_y = pd.to_numeric(df[args.label_col], errors="coerce").fillna(-999).to_numpy()
        valid = raw_y >= 0
        if not np.isin(raw_y[valid], np.arange(8)).all():
            raise ValueError("Severity evaluation supports integer scores 0 through 7 only.")
        y = raw_y[valid].astype(int)

    sc = load_scalers()["outcome"]
    input_ids, attn, tab = preprocess_outcome(df, sc, args.tokenizer_dir, tokenizer_type=args.tokenizer_type)

    device = torch.device(args.device)
    extractor = SingleDatasetFeatureExtractor("outcome", sc["tab_dim"]).to(device)
    extractor.load_from_backbone_ckpt(args.backbone)
    z = extractor.extract(input_ids, attn, tab, device, bs=args.batch_size)

    vis_enc = None
    if args.vision_encoder and os.path.isfile(args.vision_encoder) and args.vision_weight != 0.0 and has_any_valid_image(df, args.image_root):
        vis_enc = PretrainedVisionEncoder(args.vision_encoder).to(device)
    z, used_mods = fuse_with_vision(z, df, vis_enc, device, image_root=args.image_root, vision_weight=args.vision_weight)

    preds, probs, _ = predict_with_linear_head(
        z, args.head, use_val_calibration=not args.raw_argmax,
        mask_severity_score8=True,
    )

    out_dict = {
        "sample_id": df["sample_id"] if "sample_id" in df.columns else np.arange(len(df)),
        "input_mode": ["multimodal" if m else "single_modal" for m in used_mods],
        "vision_modalities_used": ["+".join(m) if m else "none" for m in used_mods],
    }
    out_dict["pred_severity"] = preds
    for c in range(probs.shape[1]):
        out_dict[f"prob_severity_{c}"] = np.round(probs[:, c], 6)
    os.makedirs(os.path.dirname(os.path.abspath(args.output_csv)), exist_ok=True)
    pd.DataFrame(out_dict).to_csv(args.output_csv, index=False)
    n_vis = sum(1 for m in used_mods if m)
    mode_tag = "multimodal" if n_vis > 0 else "single_modal"
    print(f"[05:OUT_SEV] Wrote {len(df):,} predictions (mode={mode_tag}, vision_rows={n_vis:,}) -> {args.output_csv}")

    if y is not None and len(y) == 0:
        print("[05:OUT_SEV EVAL] No labeled rows.")
    elif y is not None:
        p_val = preds[valid]
        pr_val = probs[valid]
        pres = sorted(np.unique(y).tolist())
        mf1 = f1_score(y, p_val, labels=pres, average="macro", zero_division=0)
        macro_auc = np.nan
        if len(pres) > 1:
            macro_auc = np.mean([roc_auc_score(y == c, pr_val[:, c]) for c in pres])
        print(f"[05:OUT_SEV EVAL] N={len(y):,} ({len(pres)} cls) | Macro-F1={mf1:.4f} | Macro-AUROC={macro_auc:.4f}")


if __name__ == "__main__":
    main()
