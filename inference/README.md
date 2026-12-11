# ED-Foundation 急诊下游推理

本模块提供九个任务的 CSV 批量推理、JSON 单病例推理和交互式推理。任务共享文本编码器。主干还包含表格特征适配器，用于融合生命体征等结构化输入。有可用图像时，任务 2–9 可调用同一个 BEiT 视觉编码器处理 ECG、胸片或其他支持的图像。每个任务使用自己的线性分类头。

## 安装与权重

从[夸克网盘下载 ED_Foundation_v1_weights.zip](https://pan.quark.cn/s/55fa5630f060?pwd=LLfF)，提取码为 `LLfF`。压缩包共 710,262,937 字节，SHA-256 为 `667f24d39fb71ddee7dfe7b560a91935c14a0c6a765448baca652f7171bf4c54`。

将压缩包放在仓库根目录，运行以下命令即可将权重解压到 `inference/weights/`。

```bash
python -m zipfile -e ED_Foundation_v1_weights.zip .
```

以下推理命令从 `inference/` 目录运行，使用 Python 3.10 或以上版本。

```bash
python -m pip install -r requirements.txt
python scripts/predict_01_triage_acuity.py --input_json examples/01_triage_acuity_example.json
```

```text
inference/
├── scripts/                        # 共享推理核心、9 个 CSV 入口和 9 个 JSON 入口
├── examples/                       # 9 份病例示例输入、分诊 CSV 和 2 张合成示例图
├── tokenizer/bert-base-uncased/     # 离线 BERT 分词器
├── weights/
│   ├── backbone.pt                 # 文本编码器、池化层及表格适配器
│   ├── vision_encoder_pretrained.pt
│   ├── linear_heads/               # 9 个任务头，各入口自动选择对应文件
│   └── preprocessing_stats.json     # 与主干配套的预处理参数
├── requirements.txt
└── README.md
```

默认权重和分词器按模块位置查找。也可显式传入 `--backbone`、`--head`、`--tokenizer_dir`，任务 2–9 还支持 `--vision_encoder`。自定义图片的相对位置可用 `--image_root` 指定。

## 分词器与语言

默认的 `--tokenizer_type bert` 使用随包的 `bert-base-uncased` 词表。备选的 `--tokenizer_type simple_ed` 使用内置的字符级分词器。自由文本保留中文字符，按原有任务模板和长度限制交给所选分词器。BERT 词表未收录的字符可能映射为 `[UNK]`。同一段文本用两种方法编码可能得到不同预测。中文任务性能需另行验证。

## 严重度输出

严重度测试集覆盖评分 0–7。配套分类头保留九维参数，推理时仅对评分 0–7 计算概率并在这八类中选取预测。批量输出包含 `prob_severity_0` 到 `prob_severity_7`，单病例 JSON 的 `probabilities` 使用字符串键 `"0"` 到 `"7"`。`--evaluate` 的有效标签为 0–7。

## 模态规则
- **任务 1 分诊（`infer_01_triage_acuity.py` / `predict_01_triage_acuity.py`）**：严格单模态（无视觉参数与图像分支；`--evaluate` 仅输出 `Macro-F1` 与 `精确分级临床风险加权高危召回`）。
- **任务 2–9（AMI / Outcome ×3 / MDS ×4）**：自动兼容**单模态与多模态输入**：
  - 无图像列或路径为空/`null` → 自动走 `single_modal`（不加载视觉编码器）；
  - 存在有效 `ecg_image_path` / `cxr_image_path` / `image_path`（支持 `.png/.jpg/.npy/.dat/.hea`）→ 自动按需加载 `weights/vision_encoder_pretrained.pt` 走 `multimodal`（批量 CSV 支持混合批次）；
  - 融合方式：`z_out = z + vision_weight * LayerNorm(BEiT(image))`，可通过 `--vision_weight 0.0`（纯单模态对照）vs `0.05 / 0.1 / 0.2 / 0.5 / 1.0` 。

## 快速运行示例

### A. 批量数据集 CSV 推理（`scripts/infer_01..09_*.py`）

下面的[分诊 CSV](examples/01_triage_acuity_example.csv) 与任务 1 的 [JSON 文件](examples/01_triage_acuity_example.json) 是同一份示例输入的两种格式。从 `inference/` 运行即可生成 `predictions.csv`，其中包含病例编号、预测的 ESI 等级和五个等级各自的概率。

```bash
python scripts/infer_01_triage_acuity.py --input_csv examples/01_triage_acuity_example.csv --output_csv predictions.csv --device cpu
```

在自己的带标签数据上评估时，可使用以下命令。

```bash
# 任务 1 分诊（严格单模态 + 评估）
python scripts/infer_01_triage_acuity.py \
  --input_csv your_triage.csv --output_csv preds/triage.csv \
  --evaluate

# 任务 6 MDS（有图自动多模态，无图自动单模态；加 --vision_weight 0.0 强制单模态对照）
python scripts/infer_06_mds_icu_24h.py \
  --input_csv your_mds.csv --output_csv preds/mds_icu.csv \
  --vision_weight 0.05 --evaluate
```

### B. 单患者逐例推理（`scripts/predict_01..09_*.py`）
支持 `--input_json <文件>`、`--patient_json '<JSON字符串>'` 以及常驻 `--interactive`。交互模式复用已加载的编码器。每行输入一个患者 JSON，每次预测时读取对应的任务头。

#### 1. `triage_esi` — 批量 `infer_01_triage_acuity.py` / 单例 `predict_01_triage_acuity.py`

[示例输入（JSON）](examples/01_triage_acuity_example.json) · [单病例脚本](scripts/predict_01_triage_acuity.py) · [批量脚本](scripts/infer_01_triage_acuity.py)

CPU 实测中，`DEMO_TRIAGE_001` 的预测为 **Level 2 (Emergent)**，ESI 2 级对应的概率为 `0.999644`。

```bash
python scripts/predict_01_triage_acuity.py --input_json examples/01_triage_acuity_example.json
```
```json
{
  "patient_id": "DEMO_TRIAGE_001",
  "age": 68,
  "sex": "male",
  "temperature": 98.4,
  "heart_rate": 116,
  "respiratory_rate": 24,
  "oxygen_saturation": 93,
  "systolic_bp": 94,
  "diastolic_bp": 58,
  "pain": 8,
  "arrival_mode": "AMBULANCE",
  "chief_complaint": "Substernal chest pain radiating to left arm with diaphoresis"
}
```

#### 2. `ami_mortality` — 批量 `infer_02_ami_mortality.py` / 单例 `predict_02_ami_mortality.py`

[示例输入（JSON）](examples/02_ami_mortality_example.json) · [单病例脚本](scripts/predict_02_ami_mortality.py) · [批量脚本](scripts/infer_02_ami_mortality.py)

```bash
python scripts/predict_02_ami_mortality.py --input_json examples/02_ami_mortality_example.json
```
```json
{
  "patient_id": "DEMO_AMI_001",
  "age": 74,
  "sex": "male",
  "acuity": 1,
  "arrival_mode": "AMBULANCE",
  "temperature": 97.9,
  "heart_rate": 118,
  "respiratory_rate": 26,
  "oxygen_saturation": 91,
  "systolic_bp": 88,
  "diastolic_bp": 54,
  "pain": 7,
  "chief_complaint": "Acute chest pain and shortness of breath",
  "procedures": "Coronary arteriography, Percutaneous transluminal coronary angioplasty",
  "laboratory_results": "Troponin T=1.85 ng/mL [abnormal] | Lactate=3.9 mmol/L [abnormal] | Creatinine=1.7 mg/dL [abnormal] | Potassium=4.6 mEq/L",
  "medications": "Aspirin 325mg | Heparin Sodium | Nitroglycerin | Clopidogrel | Atorvastatin",
  "ecg_image_path": null,
  "cxr_image_path": null
}
```

#### 3. `outcome_admission` — 批量 `infer_03_outcome_admission.py` / 单例 `predict_03_outcome_admission.py`

[示例输入（JSON）](examples/03_outcome_admission_example.json) · [单病例脚本](scripts/predict_03_outcome_admission.py) · [批量脚本](scripts/infer_03_outcome_admission.py)

```bash
python scripts/predict_03_outcome_admission.py --input_json examples/03_outcome_admission_example.json
```
```json
{
  "patient_id": "DEMO_OUT_ADM_001",
  "age": 71,
  "sex": "female",
  "arrival_mode": "AMBULANCE",
  "triage_acuity": 2,
  "triage_temperature": 101.4,
  "triage_heart_rate": 112,
  "triage_respiratory_rate": 22,
  "triage_oxygen_saturation": 94,
  "triage_systolic_bp": 102,
  "triage_diastolic_bp": 64,
  "temperature_first": 101.4,
  "temperature_last": 100.6,
  "temperature_mean": 101.0,
  "heartrate_first": 112,
  "heartrate_last": 104,
  "heartrate_mean": 108,
  "resprate_first": 22,
  "resprate_last": 20,
  "resprate_mean": 21,
  "o2sat_first": 94,
  "o2sat_last": 96,
  "o2sat_mean": 95,
  "sbp_first": 102,
  "sbp_last": 108,
  "sbp_mean": 105,
  "dbp_first": 64,
  "dbp_last": 66,
  "dbp_mean": 65,
  "ecg_reference": "available",
  "chief_complaint": "Fever, productive cough, and dyspnea",
  "diagnoses": "Community-acquired pneumonia | Acute hypoxemia",
  "medications": "Ceftriaxone | Azithromycin | Normal Saline",
  "ecg_image_path": "examples/sample_ecg.png"
}
```

#### 4. `outcome_los` — 批量 `infer_04_outcome_los.py` / 单例 `predict_04_outcome_los.py`

[示例输入（JSON）](examples/04_outcome_los_example.json) · [单病例脚本](scripts/predict_04_outcome_los.py) · [批量脚本](scripts/infer_04_outcome_los.py)

```bash
python scripts/predict_04_outcome_los.py --input_json examples/04_outcome_los_example.json
```
```json
{
  "patient_id": "DEMO_OUT_LOS_001",
  "age": 54,
  "sex": "male",
  "arrival_mode": "WALK IN",
  "triage_acuity": 3,
  "triage_temperature": 98.8,
  "triage_heart_rate": 88,
  "triage_respiratory_rate": 18,
  "triage_oxygen_saturation": 98,
  "triage_systolic_bp": 134,
  "triage_diastolic_bp": 82,
  "temperature_first": 98.8,
  "temperature_last": 98.6,
  "temperature_mean": 98.7,
  "heartrate_first": 88,
  "heartrate_last": 82,
  "heartrate_mean": 85,
  "resprate_first": 18,
  "resprate_last": 16,
  "resprate_mean": 17,
  "o2sat_first": 98,
  "o2sat_last": 99,
  "o2sat_mean": 98.5,
  "sbp_first": 134,
  "sbp_last": 128,
  "sbp_mean": 131,
  "dbp_first": 82,
  "dbp_last": 78,
  "dbp_mean": 80,
  "ecg_reference": null,
  "chief_complaint": "Right lower quadrant abdominal pain",
  "diagnoses": "Abdominal pain, unspecified",
  "medications": "Ondansetron | Ketorolac",
  "ecg_image_path": "examples/sample_ecg.png"
}
```

#### 5. `outcome_severity` — 批量 `infer_05_outcome_severity.py` / 单例 `predict_05_outcome_severity.py`

[示例输入（JSON）](examples/05_outcome_severity_example.json) · [单病例脚本](scripts/predict_05_outcome_severity.py) · [批量脚本](scripts/infer_05_outcome_severity.py)

```bash
python scripts/predict_05_outcome_severity.py --input_json examples/05_outcome_severity_example.json
```
```json
{
  "patient_id": "DEMO_OUT_SEV_001",
  "age": 79,
  "sex": "male",
  "arrival_mode": "AMBULANCE",
  "triage_acuity": 1,
  "triage_temperature": 96.2,
  "triage_heart_rate": 128,
  "triage_respiratory_rate": 28,
  "triage_oxygen_saturation": 88,
  "triage_systolic_bp": 82,
  "triage_diastolic_bp": 48,
  "temperature_first": 96.2,
  "temperature_last": 96.8,
  "temperature_mean": 96.5,
  "heartrate_first": 128,
  "heartrate_last": 122,
  "heartrate_mean": 125,
  "resprate_first": 28,
  "resprate_last": 26,
  "resprate_mean": 27,
  "o2sat_first": 88,
  "o2sat_last": 92,
  "o2sat_mean": 90,
  "sbp_first": 82,
  "sbp_last": 88,
  "sbp_mean": 85,
  "dbp_first": 48,
  "dbp_last": 52,
  "dbp_mean": 50,
  "ecg_reference": "available",
  "chief_complaint": "Altered mental status and hypotension",
  "diagnoses": "Septic shock | Acute respiratory failure",
  "medications": "Norepinephrine | Vancomycin | Piperacillin-Tazobactam",
  "ecg_image_path": "examples/sample_ecg.png"
}
```

#### 6. `mds_icu_24h` — 批量 `infer_06_mds_icu_24h.py` / 单例 `predict_06_mds_icu_24h.py`

[示例输入（JSON）](examples/06_mds_icu_24h_example.json) · [单病例脚本](scripts/predict_06_mds_icu_24h.py) · [批量脚本](scripts/infer_06_mds_icu_24h.py)

该病例同时读取[心电图](examples/sample_ecg.png)和[胸片](examples/sample_cxr.png)。CPU 实测输出中的 `vision_modalities_used` 为 `["ecg", "cxr"]`，24 小时内转入 ICU 的预测概率为 `0.000157`。

```bash
python scripts/predict_06_mds_icu_24h.py --input_json examples/06_mds_icu_24h_example.json
```
```json
{
  "patient_id": "DEMO_MDS_ICU_001",
  "demographics_age": 72,
  "demographics_gender": 1,
  "biometrics_bmi": 27.4,
  "vitals_acuity": 1,
  "vitals_temperature_mean": 101.5,
  "vitals_heartrate_mean": 122,
  "vitals_resprate_mean": 26,
  "vitals_o2sat_mean": 91,
  "vitals_sbp_mean": 86,
  "vitals_dbp_mean": 52,
  "labvalues_lactate_mean": 4.4,
  "labvalues_creatinine_mean": 2.3,
  "labvalues_white_blood_cells_mean": 19.2,
  "labvalues_hemoglobin_mean": 10.8,
  "labvalues_platelet_count_mean": 115,
  "labvalues_potassium_mean": 5.1,
  "labvalues_sodium_mean": 133,
  "labvalues_bicarbonate_mean": 17,
  "labvalues_glucose_mean": 210,
  "labvalues_ph_mean": 7.28,
  "ecg_reference": "available",
  "cxr_reference": "available",
  "ecg_image_path": "examples/sample_ecg.png",
  "cxr_image_path": "examples/sample_cxr.png"
}
```

#### 7. `mds_mech_vent` — 批量 `infer_07_mds_mech_vent.py` / 单例 `predict_07_mds_mech_vent.py`

[示例输入（JSON）](examples/07_mds_mech_vent_example.json) · [单病例脚本](scripts/predict_07_mds_mech_vent.py) · [批量脚本](scripts/infer_07_mds_mech_vent.py)

```bash
python scripts/predict_07_mds_mech_vent.py --input_json examples/07_mds_mech_vent_example.json
```
```json
{
  "patient_id": "DEMO_MDS_VENT_001",
  "demographics_age": 66,
  "demographics_gender": 0,
  "biometrics_bmi": 31.2,
  "vitals_acuity": 1,
  "vitals_temperature_mean": 99.8,
  "vitals_heartrate_mean": 118,
  "vitals_resprate_mean": 32,
  "vitals_o2sat_mean": 86,
  "vitals_sbp_mean": 96,
  "vitals_dbp_mean": 60,
  "labvalues_lactate_mean": 3.6,
  "labvalues_pco2_mean": 62,
  "labvalues_ph_mean": 7.24,
  "labvalues_bicarbonate_mean": 20,
  "labvalues_white_blood_cells_mean": 15.6,
  "labvalues_creatinine_mean": 1.4,
  "ecg_reference": "available",
  "cxr_reference": "available",
  "ecg_image_path": "examples/sample_ecg.png",
  "cxr_image_path": "examples/sample_cxr.png"
}
```

#### 8. `mds_mort_7d` — 批量 `infer_08_mds_mort_7d.py` / 单例 `predict_08_mds_mort_7d.py`

[示例输入（JSON）](examples/08_mds_mort_7d_example.json) · [单病例脚本](scripts/predict_08_mds_mort_7d.py) · [批量脚本](scripts/infer_08_mds_mort_7d.py)

```bash
python scripts/predict_08_mds_mort_7d.py --input_json examples/08_mds_mort_7d_example.json
```
```json
{
  "patient_id": "DEMO_MDS_M7D_001",
  "demographics_age": 84,
  "demographics_gender": 1,
  "biometrics_bmi": 22.1,
  "vitals_acuity": 1,
  "vitals_temperature_mean": 95.8,
  "vitals_heartrate_mean": 130,
  "vitals_resprate_mean": 29,
  "vitals_o2sat_mean": 87,
  "vitals_sbp_mean": 78,
  "vitals_dbp_mean": 46,
  "labvalues_lactate_mean": 6.8,
  "labvalues_creatinine_mean": 3.1,
  "labvalues_troponin_t_mean": 0.95,
  "labvalues_urea_nitrogen_mean": 58,
  "labvalues_bilirubin,_total_mean": 3.2,
  "labvalues_inr(pt)_mean": 2.4,
  "labvalues_albumin_mean": 2.3,
  "labvalues_ph_mean": 7.18,
  "ecg_reference": "available",
  "cxr_reference": "available",
  "ecg_image_path": "examples/sample_ecg.png",
  "cxr_image_path": "examples/sample_cxr.png"
}
```

#### 9. `mds_mort_28d` — 批量 `infer_09_mds_mort_28d.py` / 单例 `predict_09_mds_mort_28d.py`

[示例输入（JSON）](examples/09_mds_mort_28d_example.json) · [单病例脚本](scripts/predict_09_mds_mort_28d.py) · [批量脚本](scripts/infer_09_mds_mort_28d.py)

```bash
python scripts/predict_09_mds_mort_28d.py --input_json examples/09_mds_mort_28d_example.json
```
```json
{
  "patient_id": "DEMO_MDS_M28D_001",
  "demographics_age": 81,
  "demographics_gender": 0,
  "biometrics_bmi": 20.5,
  "vitals_acuity": 2,
  "vitals_temperature_mean": 97.6,
  "vitals_heartrate_mean": 108,
  "vitals_resprate_mean": 24,
  "vitals_o2sat_mean": 92,
  "vitals_sbp_mean": 94,
  "vitals_dbp_mean": 56,
  "labvalues_lactate_mean": 3.2,
  "labvalues_creatinine_mean": 2.2,
  "labvalues_urea_nitrogen_mean": 46,
  "labvalues_hemoglobin_mean": 8.9,
  "labvalues_albumin_mean": 2.5,
  "labvalues_white_blood_cells_mean": 16.4,
  "labvalues_bicarbonate_mean": 18,
  "ecg_reference": "available",
  "cxr_reference": "available",
  "ecg_image_path": "examples/sample_ecg.png",
  "cxr_image_path": "examples/sample_cxr.png"
}
```
