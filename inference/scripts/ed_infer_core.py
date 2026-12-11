import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw

INFERENCE_DIR = Path(__file__).resolve().parents[1]
WEIGHTS_DIR = INFERENCE_DIR / "weights"
TOKENIZER_DIR = INFERENCE_DIR / "tokenizer" / "bert-base-uncased"
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


@lru_cache(maxsize=1)
def load_scalers() -> dict:
    """Load the preprocessing statistics distributed with the inference weights."""
    stats_path = WEIGHTS_DIR / "preprocessing_stats.json"
    with stats_path.open(encoding="utf-8") as source:
        scalers = json.load(source)
    for dataset in scalers.values():
        for block in dataset.values():
            if isinstance(block, dict):
                for key in ("median", "mean", "std"):
                    block[key] = np.asarray(block[key], dtype=np.float32)
    return scalers


# Existing consumers may still import the original function name.
load_embedded_scalers = load_scalers


class SimpleEDTokenizer:
    def __init__(self, vocab_size: int = 64010):
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.cls_token_id = 1
        self.sep_token_id = 2
        self.unk_token_id = 3

    def __call__(self, texts, max_length=512, padding="max_length", truncation=True, return_tensors="pt"):
        if isinstance(texts, str):
            texts = [texts]
        ids_list, mask_list = [], []
        for txt in texts:
            toks = [self.cls_token_id] + [((ord(ch) % (self.vocab_size - 10)) + 10) for ch in str(txt)] + [self.sep_token_id]
            if truncation and len(toks) > max_length:
                toks = toks[: max_length - 1] + [self.sep_token_id]
            m = [1] * len(toks)
            if padding == "max_length":
                pad_n = max_length - len(toks)
                toks.extend([self.pad_token_id] * pad_n)
                m.extend([0] * pad_n)
            ids_list.append(toks)
            mask_list.append(m)
        return {
            "input_ids": torch.tensor(ids_list, dtype=torch.int32),
            "attention_mask": torch.tensor(mask_list, dtype=torch.uint8),
        }


class FastTransformerEncoderLayer(nn.Module):
    def __init__(self, d_model=768, nhead=12, dim_feedforward=3072, dropout=0.0):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def _sdpa(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        qkv = F.linear(x, self.self_attn.in_proj_weight, self.self_attn.in_proj_bias)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(bsz, seq_len, self.nhead, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.nhead, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.nhead, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        return F.linear(out, self.self_attn.out_proj.weight, self.self_attn.out_proj.bias)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        x = self.norm1(x + self.dropout1(self._sdpa(x, attn_mask)))
        ff = self.linear2(self.dropout(F.gelu(self.linear1(x))))
        x = self.norm2(x + self.dropout2(ff))
        return x


class FastTransformerEncoder(nn.Module):
    def __init__(self, num_layers=12, d_model=768, nhead=12, dim_feedforward=3072, dropout=0.0):
        super().__init__()
        self.layers = nn.ModuleList([
            FastTransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout) for _ in range(num_layers)
        ])

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, attn_mask)
        return x


class FastTextEncoder(nn.Module):
    def __init__(self, vocab_size=64010, embed_dim=768, num_layers=12, num_heads=12, max_seq_len=512, dropout=0.0):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        self.position_embedding = nn.Embedding(max_seq_len, embed_dim)
        self.embedding_layer_norm = nn.LayerNorm(embed_dim)
        self.transformer_encoder = FastTransformerEncoder(num_layers, embed_dim, num_heads, embed_dim * 4, dropout)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        bsz, seq_len = input_ids.shape
        pos_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, -1)
        x = self.embedding_layer_norm(self.token_embedding(input_ids) + self.position_embedding(pos_ids))
        attn_mask = attention_mask[:, None, None, :].to(torch.bool)
        h = self.transformer_encoder(x, attn_mask)
        cls_feat = h[:, 0, :]
        mask_f = attention_mask.unsqueeze(-1).to(h.dtype)
        mean_feat = (h * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        return cls_feat, mean_feat


class PretrainedVisionEncoder(nn.Module):
    def __init__(self, ckpt_path: str):
        super().__init__()
        self.backbone = timm.create_model("beit_base_patch16_224", pretrained=False, num_classes=0)
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        self.backbone.load_state_dict(sd, strict=True)

    @torch.no_grad()
    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.backbone(pixel_values)


class TabularFusionAdapter(nn.Module):
    def __init__(self, tab_dim: int, embed_dim: int = 768, tab_hidden: int = 256, dropout: float = 0.0):
        super().__init__()
        self.tab_net = nn.Sequential(
            nn.LayerNorm(tab_dim),
            nn.Linear(tab_dim, tab_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(tab_hidden, tab_hidden),
            nn.LayerNorm(tab_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.fuse_mlp = nn.Sequential(
            nn.Linear(embed_dim + tab_hidden, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
        )
        self.gate = nn.Sequential(
            nn.Linear(embed_dim + tab_hidden, embed_dim),
            nn.Sigmoid(),
        )
        self.out_norm = nn.LayerNorm(embed_dim)

    def forward(self, text_cls: torch.Tensor, tab_x: torch.Tensor) -> torch.Tensor:
        tab_h = self.tab_net(tab_x)
        cat = torch.cat([text_cls, tab_h], dim=-1)
        return self.out_norm(text_cls + self.gate(cat) * self.fuse_mlp(cat))


class SingleDatasetFeatureExtractor(nn.Module):
    def __init__(self, ds_name: str, tab_dim: int):
        super().__init__()
        self.ds_name = ds_name
        self.text_encoder = FastTextEncoder(dropout=0.0)
        self.text_pooler = nn.Sequential(
            nn.LayerNorm(1536),
            nn.Linear(1536, 768),
            nn.GELU(),
            nn.LayerNorm(768),
        )
        tab_h = 384 if ds_name == "mds" else 256
        self.adapter = TabularFusionAdapter(tab_dim, 768, tab_hidden=tab_h, dropout=0.0)

    def load_from_backbone_ckpt(self, ckpt_path: str):
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = raw["state_dict"] if (isinstance(raw, dict) and "state_dict" in raw) else raw
        prefix_adapter = f"adapters.{self.ds_name}."
        filtered = {}
        for k, v in sd.items():
            if k.startswith("text_encoder.") or k.startswith("text_pooler."):
                filtered[k] = v
            elif k.startswith(prefix_adapter):
                filtered["adapter." + k[len(prefix_adapter):]] = v
        missing, unexpected = self.load_state_dict(filtered, strict=True)
        assert not missing and not unexpected, f"Mismatch: missing={missing}, unexpected={unexpected}"

    @torch.no_grad()
    def extract(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, tabular: torch.Tensor, device: torch.device, bs: int = 256) -> torch.Tensor:
        self.eval()
        n = len(input_ids)
        out = torch.zeros((n, 768), dtype=torch.float32)
        use_amp = (device.type == "cuda")
        for i in range(0, n, bs):
            b_m = attention_mask[i : i + bs]
            max_l = max(1, int(b_m.sum(dim=1).max().item()))
            b_ids = input_ids[i : i + bs, :max_l].to(device, dtype=torch.long, non_blocking=True)
            b_mg = b_m[:, :max_l].to(device, dtype=torch.long, non_blocking=True)
            b_tab = tabular[i : i + bs].to(device, dtype=torch.float32, non_blocking=True)
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    c, m = self.text_encoder(b_ids, b_mg)
                    z = self.adapter(self.text_pooler(torch.cat([c, m], dim=-1)), b_tab)
            else:
                c, m = self.text_encoder(b_ids, b_mg)
                z = self.adapter(self.text_pooler(torch.cat([c, m], dim=-1)), b_tab)
            out[i : i + len(b_ids)] = z.float().cpu()
        return out


def _render_waveform_to_pil(sig: np.ndarray) -> Image.Image:
    if sig.ndim == 1:
        sig = sig[:, None]
    if sig.shape[0] < sig.shape[1]:
        sig = sig.T
    n_leads = min(4, sig.shape[1])
    img = Image.new("RGB", (224, 224), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    xs = np.linspace(0, max(1, sig.shape[0] - 1), 224).astype(int)
    for k in range(n_leads):
        s = sig[xs, k].astype(np.float32)
        s = np.nan_to_num(s, nan=0.0)
        std = float(np.std(s))
        s = (s - float(np.mean(s))) / (std if std > 1e-6 else 1.0)
        s = np.clip(s, -3.0, 3.0)
        y0 = 28 + k * 52
        pts = [(x, int(y0 - s[x] * 7.5)) for x in range(224)]
        draw.line(pts, fill=(0, 0, 0), width=1)
    return img


def load_image_tensor(path: str) -> torch.Tensor | None:
    if not path or not isinstance(path, str) or not os.path.isfile(path):
        return None
    ext = os.path.splitext(path)[1].lower()
    try:
        if ext == ".npy":
            arr = np.load(path)
            if arr.ndim == 3 and arr.shape[-1] in (1, 3):
                if arr.shape[-1] == 1:
                    arr = np.repeat(arr, 3, axis=-1)
                a = arr.astype(np.float32)
                if a.max() > 1.0:
                    a = a / 255.0
                img = Image.fromarray((np.clip(a, 0.0, 1.0) * 255).astype(np.uint8)).resize((224, 224))
            else:
                img = _render_waveform_to_pil(arr)
        elif ext in (".dat", ".hea"):
            dat_p = path[:-4] + ".dat" if ext == ".hea" else path
            if not os.path.isfile(dat_p):
                return None
            raw = np.fromfile(dat_p, dtype=np.int16)
            if len(raw) < 12:
                return None
            n_ch = 12 if (len(raw) % 12 == 0) else 1
            sig = raw.reshape(-1, n_ch)
            img = _render_waveform_to_pil(sig)
        else:
            img = Image.open(path).convert("RGB").resize((224, 224))
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = (arr.transpose(2, 0, 1) - _IMAGENET_MEAN) / _IMAGENET_STD
        return torch.from_numpy(arr)
    except Exception:
        return None


def _resolve_img_path(val, image_root: str) -> str | None:
    if pd.isna(val) or val is None:
        return None
    s = str(val).strip()
    if not s or s.lower() in ("none", "nan", "null", "available", "unavailable"):
        return None
    if os.path.isfile(s):
        return s
    if image_root:
        cand = os.path.join(image_root, s)
        if os.path.isfile(cand):
            return cand
    return None


@torch.no_grad()
def fuse_with_vision(
    z: torch.Tensor,
    df: pd.DataFrame,
    vision_encoder: PretrainedVisionEncoder | None,
    device: torch.device,
    image_root: str = "",
    vision_weight: float = 0.05,
    bs: int = 64,
):
    n = len(df)
    used_modalities = [[] for _ in range(n)]
    if vision_encoder is None or vision_weight == 0.0:
        return z, used_modalities

    slots = [
        ("ecg", ["ecg_image_path", "ecg_path"]),
        ("cxr", ["cxr_image_path", "cxr_path"]),
        ("image", ["image_path"]),
    ]
    row_items = []
    for i in range(n):
        for mod_name, col_cands in slots:
            found_p = None
            for col in col_cands:
                if col in df.columns:
                    found_p = _resolve_img_path(df.iloc[i][col], image_root)
                    if found_p:
                        break
            if found_p:
                t = load_image_tensor(found_p)
                if t is not None:
                    row_items.append((i, mod_name, t))

    if not row_items:
        return z, used_modalities

    vision_encoder.eval()
    use_amp = (device.type == "cuda")
    v_sum = torch.zeros((n, 768), dtype=torch.float32)
    v_cnt = torch.zeros((n, 1), dtype=torch.float32)

    for start in range(0, len(row_items), bs):
        chunk = row_items[start : start + bs]
        pix = torch.stack([x[2] for x in chunk], dim=0).to(device, non_blocking=True)
        if use_amp:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                vf = vision_encoder(pix).float().cpu()
        else:
            vf = vision_encoder(pix).float().cpu()
        vf = F.layer_norm(vf, (768,))
        for j, (row_i, mod_name, _) in enumerate(chunk):
            v_sum[row_i] += vf[j]
            v_cnt[row_i, 0] += 1.0
            used_modalities[row_i].append(mod_name)

    has_v = (v_cnt[:, 0] > 0)
    z_out = z.clone()
    if has_v.any():
        v_avg = v_sum[has_v] / v_cnt[has_v]
        z_out[has_v] = z_out[has_v] + float(vision_weight) * v_avg
    return z_out, used_modalities


def text_value(value) -> str:
    return "" if pd.isna(value) else str(value)


def fmt_num(val, decimals=1) -> str:
    if pd.isna(val):
        return "NA"
    try:
        v = float(val)
        return f"{v:.{decimals}f}" if np.isfinite(v) else "NA"
    except Exception:
        return "NA"


def get_col(df: pd.DataFrame, col: str, aliases: list[str] | None = None) -> pd.Series:
    if col in df.columns:
        return df[col]
    for a in (aliases or []):
        if a in df.columns:
            return df[a]
    return pd.Series([np.nan] * len(df), index=df.index)


def apply_scaler(df: pd.DataFrame, st: dict, add_missing_ind: bool = True, col_aliases: dict | None = None) -> np.ndarray:
    cols = st["cols"]
    arr = np.empty((len(df), len(cols)), dtype=np.float32)
    for j, c in enumerate(cols):
        s = get_col(df, c, (col_aliases or {}).get(c))
        arr[:, j] = pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float32)
    is_nan = ~np.isfinite(arr)
    filled = np.where(is_nan, st["median"][None, :], arr)
    normed = np.clip((filled - st["mean"][None, :]) / st["std"][None, :], -8.0, 8.0).astype(np.float32)
    if add_missing_ind:
        return np.concatenate([normed, is_nan.astype(np.float32)], axis=1)
    return normed


def one_hot(series: pd.Series, categories: list[str]) -> np.ndarray:
    s = series.fillna("UNKNOWN").astype(str).str.upper()
    out = np.zeros((len(series), len(categories)), dtype=np.float32)
    for j, cat in enumerate(categories):
        out[:, j] = (s == cat.upper()).to_numpy(dtype=np.float32)
    return out


def tokenize_texts(tokenizer_dir: str, texts: list[str], max_len: int, tokenizer_type: str = "bert", batch_size: int = 4096):
    if tokenizer_type == "simple_ed":
        tok = SimpleEDTokenizer(vocab_size=64010)
    else:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(tokenizer_dir)
    n = len(texts)
    input_ids = torch.zeros((n, max_len), dtype=torch.int32)
    attention_mask = torch.zeros((n, max_len), dtype=torch.uint8)
    for i in range(0, n, batch_size):
        enc = tok(texts[i : i + batch_size], max_length=max_len, padding="max_length", truncation=True, return_tensors="pt")
        b = enc["input_ids"].shape[0]
        input_ids[i : i + b] = enc["input_ids"].to(torch.int32)
        attention_mask[i : i + b] = enc["attention_mask"].to(torch.uint8)
    return input_ids, attention_mask


def exact_risk_weighted_hr_recall(y_true_0based: np.ndarray, y_pred_0based: np.ndarray) -> tuple[float, float, float]:
    m1 = (y_true_0based == 0)
    m2 = (y_true_0based == 1)
    r1 = float((y_pred_0based[m1] == 0).mean()) if m1.sum() > 0 else 0.0
    r2 = float((y_pred_0based[m2] == 1).mean()) if m2.sum() > 0 else 0.0
    hr_w = 0.7252 * r1 + 0.2748 * r2
    return hr_w, r1, r2


@torch.no_grad()
def predict_with_linear_head(z: torch.Tensor, head_path: str, use_val_calibration: bool = True, mask_severity_score8: bool = False):
    ckpt = torch.load(head_path, map_location="cpu", weights_only=False)
    mu = ckpt["feat_mean"].float()
    sd = ckpt["feat_std"].float().clamp(min=1e-5)
    z_norm = (z.float() - mu) / sd
    w = ckpt["linear_state"]["weight"].float()
    b = ckpt["linear_state"]["bias"].float()
    logits = F.linear(z_norm, w, b).numpy()
    if mask_severity_score8:
        if logits.shape[1] not in (8, 9):
            raise ValueError("The severity head must cover scores 0 through 7 or 0 through 8.")
        logits = logits[:, :8]
    m = logits.max(axis=1, keepdims=True)
    ex = np.exp(logits - m)
    probs = ex / ex.sum(axis=1, keepdims=True)
    n_cls = probs.shape[1]
    val_th = ckpt.get("val_threshold", None)
    val_bias = ckpt.get("val_logit_bias", None)
    if n_cls == 2:
        th = float(val_th) if (use_val_calibration and val_th is not None) else 0.5
        preds = (probs[:, 1] >= th).astype(np.int64)
    else:
        if use_val_calibration and val_bias is not None:
            bias_arr = np.asarray(val_bias, dtype=np.float64)
            if mask_severity_score8 and len(bias_arr) == 9:
                bias_arr = bias_arr[:8]
            lp = np.log(np.clip(probs, 1e-12, 1.0))
            preds = (lp + bias_arr).argmax(axis=1)
        else:
            preds = probs.argmax(axis=1)
    return preds, probs, ckpt


_TRIAGE_ALIASES = {
    "heart_rate": ["heartrate", "hr"], "respiratory_rate": ["resprate", "rr"],
    "oxygen_saturation": ["o2sat", "spo2"], "systolic_bp": ["sbp"], "diastolic_bp": ["dbp"],
    "sex": ["gender"], "arrival_mode": ["arrival", "arrival_transport"],
    "chief_complaint": ["chiefcomplaint", "text"],
}

def preprocess_triage(df: pd.DataFrame, sc: dict, tokenizer_dir: str, tokenizer_type: str = "bert"):
    x_num = apply_scaler(df, sc["num"], add_missing_ind=True, col_aliases=_TRIAGE_ALIASES)
    sex_s = get_col(df, "sex", _TRIAGE_ALIASES["sex"]).astype(str).str.upper().replace({"M": "MALE", "F": "FEMALE"})
    x_sex = one_hot(sex_s, ["MALE", "FEMALE"])
    arr_s = get_col(df, "arrival_mode", _TRIAGE_ALIASES["arrival_mode"])
    x_arr = one_hot(arr_s, ["WALK IN", "AMBULANCE", "UNKNOWN", "OTHER", "HELICOPTER"])
    hr = pd.to_numeric(get_col(df, "heart_rate", _TRIAGE_ALIASES["heart_rate"]), errors="coerce")
    sbp = pd.to_numeric(get_col(df, "systolic_bp", _TRIAGE_ALIASES["systolic_bp"]), errors="coerce")
    dbp = pd.to_numeric(get_col(df, "diastolic_bp", _TRIAGE_ALIASES["diastolic_bp"]), errors="coerce")
    der = pd.DataFrame({"shock_index": hr / sbp.replace(0, np.nan), "pulse_pressure": sbp - dbp, "map": (sbp + 2.0 * dbp) / 3.0})
    x_der = apply_scaler(der, sc["der"], add_missing_ind=False)
    tab = torch.from_numpy(np.concatenate([x_num, x_sex, x_arr, x_der], axis=1))
    ages = get_col(df, "age").to_numpy()
    sexes = sex_s.fillna("unknown").str.lower().to_numpy()
    arrs = arr_s.fillna("unknown").astype(str).to_numpy()
    temps = get_col(df, "temperature").to_numpy()
    hrs = hr.to_numpy()
    rrs = get_col(df, "respiratory_rate", _TRIAGE_ALIASES["respiratory_rate"]).to_numpy()
    o2s = get_col(df, "oxygen_saturation", _TRIAGE_ALIASES["oxygen_saturation"]).to_numpy()
    sbps, dbps = sbp.to_numpy(), dbp.to_numpy()
    pains = get_col(df, "pain").to_numpy()
    ccs = get_col(df, "chief_complaint", _TRIAGE_ALIASES["chief_complaint"]).fillna("").astype(str).to_numpy()
    texts = [
        f"ED Triage: {fmt_num(ages[i],0)}yo {sexes[i]}, arrival {arrs[i]}. "
        f"Vitals: T {fmt_num(temps[i],1)}, HR {fmt_num(hrs[i],0)}, RR {fmt_num(rrs[i],0)}, "
        f"SpO2 {fmt_num(o2s[i],0)}, BP {fmt_num(sbps[i],0)}/{fmt_num(dbps[i],0)}, pain {fmt_num(pains[i],0)}. "
        f"Chief complaint: {ccs[i]}"
        for i in range(len(df))
    ]
    input_ids, attn = tokenize_texts(tokenizer_dir, texts, sc["max_len"], tokenizer_type=tokenizer_type)
    return input_ids, attn, tab


def preprocess_ami(df: pd.DataFrame, sc: dict, tokenizer_dir: str, tokenizer_type: str = "bert"):
    x_num = apply_scaler(df, sc["num"], add_missing_ind=True, col_aliases=_TRIAGE_ALIASES)
    sex_s = get_col(df, "sex", _TRIAGE_ALIASES["sex"]).astype(str).str.upper().replace({"M": "MALE", "F": "FEMALE"})
    x_sex = one_hot(sex_s, ["MALE", "FEMALE"])
    arr_s = get_col(df, "arrival_mode", _TRIAGE_ALIASES["arrival_mode"])
    x_arr = one_hot(arr_s, ["WALK IN", "AMBULANCE", "UNKNOWN", "OTHER", "HELICOPTER"])
    has_lab = get_col(df, "laboratory_results").notna().to_numpy(dtype=np.float32)[:, None]
    has_proc = get_col(df, "procedures").notna().to_numpy(dtype=np.float32)[:, None]
    tab = torch.from_numpy(np.concatenate([x_num, x_sex, x_arr, has_lab, has_proc], axis=1))
    ages = get_col(df, "age").to_numpy()
    sexes = sex_s.fillna("unknown").str.lower().to_numpy()
    arrs = arr_s.fillna("NA").astype(str).to_numpy()
    acus = get_col(df, "acuity").to_numpy()
    ccs = [text_value(x)[:120] for x in get_col(df, "chief_complaint", _TRIAGE_ALIASES["chief_complaint"])]
    procs = [text_value(x)[:450] for x in get_col(df, "procedures")]
    labs = [text_value(x)[:600] for x in get_col(df, "laboratory_results")]
    meds = [text_value(x)[:700] for x in get_col(df, "medications")]
    texts = [
        f"ED AMI Mortality: {fmt_num(ages[i],0)}yo {sexes[i]}, acuity {fmt_num(acus[i],0)}, arrival {arrs[i]}. "
        f"CC: {ccs[i] or 'NA'}. Procedures: {procs[i] or 'none'}. "
        f"Labs: {labs[i] or 'none'}. Meds: {meds[i] or 'none'}"
        for i in range(len(df))
    ]
    input_ids, attn = tokenize_texts(tokenizer_dir, texts, sc["max_len"], tokenizer_type=tokenizer_type)
    return input_ids, attn, tab


def preprocess_outcome(df: pd.DataFrame, sc: dict, tokenizer_dir: str, tokenizer_type: str = "bert"):
    x_num = apply_scaler(df, sc["num"], add_missing_ind=True)
    sex_s = get_col(df, "sex", ["gender"]).astype(str).str.upper().replace({"M": "MALE", "F": "FEMALE"})
    x_sex = one_hot(sex_s, ["MALE", "FEMALE"])
    arr_s = get_col(df, "arrival_mode", ["arrival", "arrival_transport"])
    x_arr = one_hot(arr_s, ["WALK IN", "AMBULANCE", "UNKNOWN", "OTHER", "HELICOPTER"])
    has_ecg = (get_col(df, "ecg_reference").notna() | get_col(df, "ecg_image_path").notna() | get_col(df, "ecg_path").notna()).to_numpy(dtype=np.float32)[:, None]
    deltas = pd.DataFrame({
        "d_temp": pd.to_numeric(get_col(df, "temperature_last"), errors="coerce") - pd.to_numeric(get_col(df, "temperature_first"), errors="coerce"),
        "d_hr": pd.to_numeric(get_col(df, "heartrate_last"), errors="coerce") - pd.to_numeric(get_col(df, "heartrate_first"), errors="coerce"),
        "d_rr": pd.to_numeric(get_col(df, "resprate_last"), errors="coerce") - pd.to_numeric(get_col(df, "resprate_first"), errors="coerce"),
        "d_o2": pd.to_numeric(get_col(df, "o2sat_last"), errors="coerce") - pd.to_numeric(get_col(df, "o2sat_first"), errors="coerce"),
        "d_sbp": pd.to_numeric(get_col(df, "sbp_last"), errors="coerce") - pd.to_numeric(get_col(df, "sbp_first"), errors="coerce"),
        "d_dbp": pd.to_numeric(get_col(df, "dbp_last"), errors="coerce") - pd.to_numeric(get_col(df, "dbp_first"), errors="coerce"),
    })
    x_del = apply_scaler(deltas, sc["deltas"], add_missing_ind=False)
    tab = torch.from_numpy(np.concatenate([x_num, x_sex, x_arr, has_ecg, x_del], axis=1))
    ages = get_col(df, "age").to_numpy()
    sexes = sex_s.fillna("unknown").str.lower().to_numpy()
    arrs = arr_s.fillna("NA").astype(str).to_numpy()
    acus = get_col(df, "triage_acuity", ["acuity"]).to_numpy()
    ecgs = (has_ecg[:, 0] > 0.5)
    ccs = [text_value(x)[:120] for x in get_col(df, "chief_complaint", ["chiefcomplaint"])]
    diags = [text_value(x)[:360] for x in get_col(df, "diagnoses")]
    meds = [text_value(x)[:360] for x in get_col(df, "medications")]
    texts = [
        f"ED Outcome: {fmt_num(ages[i],0)}yo {sexes[i]}, acuity {fmt_num(acus[i],0)}, arrival {arrs[i]}, "
        f"ECG {'yes' if ecgs[i] else 'no'}. CC: {ccs[i] or 'NA'}. "
        f"Diagnoses: {diags[i] or 'none'}. Meds: {meds[i] or 'none'}"
        for i in range(len(df))
    ]
    input_ids, attn = tokenize_texts(tokenizer_dir, texts, sc["max_len"], tokenizer_type=tokenizer_type)
    return input_ids, attn, tab


_MDS_KEY_LABS = [
    ("Lac", "labvalues_lactate_mean"), ("Cr", "labvalues_creatinine_mean"), ("Trop", "labvalues_troponin_t_mean"),
    ("WBC", "labvalues_white_blood_cells_mean"), ("Hgb", "labvalues_hemoglobin_mean"), ("Plt", "labvalues_platelet_count_mean"),
    ("K", "labvalues_potassium_mean"), ("Na", "labvalues_sodium_mean"), ("HCO3", "labvalues_bicarbonate_mean"),
    ("Gluc", "labvalues_glucose_mean"), ("BUN", "labvalues_urea_nitrogen_mean"), ("pH", "labvalues_ph_mean"),
    ("INR", "labvalues_inr(pt)_mean"), ("Bili", "labvalues_bilirubin,_total_mean"), ("Alb", "labvalues_albumin_mean"),
]

def preprocess_mds(df: pd.DataFrame, sc: dict, tokenizer_dir: str, tokenizer_type: str = "bert"):
    x_num = apply_scaler(df, sc["num"], add_missing_ind=True)
    has_ecg = (get_col(df, "ecg_reference").notna() | get_col(df, "ecg_image_path").notna() | get_col(df, "ecg_path").notna()).to_numpy(dtype=np.float32)[:, None]
    has_cxr = (get_col(df, "cxr_reference").notna() | get_col(df, "cxr_image_path").notna() | get_col(df, "cxr_path").notna()).to_numpy(dtype=np.float32)[:, None]
    tab = torch.from_numpy(np.concatenate([x_num, has_ecg, has_cxr], axis=1))
    age = get_col(df, "demographics_age", ["age"]).to_numpy()
    gen = get_col(df, "demographics_gender").to_numpy()
    bmi = get_col(df, "biometrics_bmi").to_numpy()
    acu = get_col(df, "vitals_acuity", ["acuity"]).to_numpy()
    hr = get_col(df, "vitals_heartrate_mean", ["heart_rate"]).to_numpy()
    sbp = get_col(df, "vitals_sbp_mean", ["systolic_bp"]).to_numpy()
    rr = get_col(df, "vitals_resprate_mean", ["respiratory_rate"]).to_numpy()
    o2 = get_col(df, "vitals_o2sat_mean", ["oxygen_saturation"]).to_numpy()
    temp = get_col(df, "vitals_temperature_mean", ["temperature"]).to_numpy()
    ecgs = (has_ecg[:, 0] > 0.5)
    cxrs = (has_cxr[:, 0] > 0.5)
    lab_arrays = [(short, get_col(df, col).to_numpy()) for short, col in _MDS_KEY_LABS]
    texts = []
    for i in range(len(df)):
        sex_s = "male" if (not pd.isna(gen[i]) and float(gen[i]) > 0.5) else "female"
        lab_parts = [f"{short} {float(arr[i]):.1f}" for short, arr in lab_arrays if (not pd.isna(arr[i]) and np.isfinite(float(arr[i])))]
        lab_str = ", ".join(lab_parts[:10]) if lab_parts else "none"
        texts.append(
            f"ED MDS Deterioration: {fmt_num(age[i],0)}yo {sex_s}, BMI {fmt_num(bmi[i],1)}, acuity {fmt_num(acu[i],0)}, "
            f"ECG {'yes' if ecgs[i] else 'no'}, CXR {'yes' if cxrs[i] else 'no'}. "
            f"Vitals: T {fmt_num(temp[i],1)}, HR {fmt_num(hr[i],0)}, RR {fmt_num(rr[i],0)}, SpO2 {fmt_num(o2[i],0)}, SBP {fmt_num(sbp[i],0)}. "
            f"Labs: {lab_str}"
        )
    input_ids, attn = tokenize_texts(tokenizer_dir, texts, sc["max_len"], tokenizer_type=tokenizer_type)
    return input_ids, attn, tab


def has_any_valid_image(df: pd.DataFrame, image_root: str = "") -> bool:
    for col in ("ecg_image_path", "ecg_path", "cxr_image_path", "cxr_path", "image_path"):
        if col not in df.columns:
            continue
        for val in df[col]:
            if _resolve_img_path(val, image_root):
                return True
    return False
