# ED-Foundation Model

<div align="center">

**ED-Foundation Model**

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)

</div>

## Run downstream inference

**Downstream inference weights** · [Download ED_Foundation_v1_weights.zip from Quark Drive](https://pan.quark.cn/s/55fa5630f060?pwd=LLfF) · **Access code `LLfF`**

[Download the code and example cases (ZIP)](https://github.com/AllminerLab/ED-Foundation/archive/refs/heads/main.zip) · [Browse the nine task examples](#examples-for-all-nine-tasks) · [中文推理指南与权重校验值](inference/README.md)

### Install and load the weights

Place the weights ZIP beside this README in the repository root. With Python 3.10 or later, run the commands below. They extract the model files to `inference/weights/` and install the inference dependencies.

```bash
python -m zipfile -e ED_Foundation_v1_weights.zip .
cd inference
python -m pip install -r requirements.txt
```

### Predict a triage level from a single case

From `inference/`, run the [triage example input](inference/examples/01_triage_acuity_example.json) on CPU.

```bash
python scripts/predict_01_triage_acuity.py --input_json examples/01_triage_acuity_example.json --device cpu
```

For `DEMO_TRIAGE_001`, the released weights returned **Level 2 (Emergent)**, with a probability of **0.999644** for ESI level 2.

### Predict 24-hour ICU transfer with ECG and chest X-ray

The [ICU example input](inference/examples/06_mds_icu_24h_example.json) references both the [sample ECG](inference/examples/sample_ecg.png) and [sample chest X-ray](inference/examples/sample_cxr.png). Run it from the same directory.

```bash
python scripts/predict_06_mds_icu_24h.py --input_json examples/06_mds_icu_24h_example.json --device cpu
```

Selected fields from the CPU output show which images were used and the predicted probability of ICU transfer within 24 hours.

```json
{
  "patient_id": "DEMO_MDS_ICU_001",
  "input_mode": "multimodal",
  "vision_modalities_used": ["ecg", "cxr"],
  "predicted_label": "No ICU Transfer 24h",
  "positive_probability": 0.000157
}
```

### Run batch prediction from CSV

The [triage example CSV](inference/examples/01_triage_acuity_example.csv) contains the same example input as the single-case triage JSON. The command writes one row per case, including `sample_id`, `pred_esi_level`, and the five class probabilities.

```bash
python scripts/infer_01_triage_acuity.py --input_csv examples/01_triage_acuity_example.csv --output_csv predictions.csv --device cpu
```

### Examples for all nine tasks

| Prediction task | Example input | Inference scripts |
| --- | --- | --- |
| ESI triage level | [Case JSON](inference/examples/01_triage_acuity_example.json) | [Single case](inference/scripts/predict_01_triage_acuity.py) · [Batch CSV](inference/scripts/infer_01_triage_acuity.py) |
| In-hospital mortality in acute myocardial infarction | [Case JSON](inference/examples/02_ami_mortality_example.json) | [Single case](inference/scripts/predict_02_ami_mortality.py) · [Batch CSV](inference/scripts/infer_02_ami_mortality.py) |
| Hospital admission | [Case JSON](inference/examples/03_outcome_admission_example.json) | [Single case](inference/scripts/predict_03_outcome_admission.py) · [Batch CSV](inference/scripts/infer_03_outcome_admission.py) |
| Length of stay (short, medium, long) | [Case JSON](inference/examples/04_outcome_los_example.json) | [Single case](inference/scripts/predict_04_outcome_los.py) · [Batch CSV](inference/scripts/infer_04_outcome_los.py) |
| Severity score (0–7) | [Case JSON](inference/examples/05_outcome_severity_example.json) | [Single case](inference/scripts/predict_05_outcome_severity.py) · [Batch CSV](inference/scripts/infer_05_outcome_severity.py) |
| ICU transfer within 24 hours | [Case JSON](inference/examples/06_mds_icu_24h_example.json) | [Single case](inference/scripts/predict_06_mds_icu_24h.py) · [Batch CSV](inference/scripts/infer_06_mds_icu_24h.py) |
| Mechanical ventilation | [Case JSON](inference/examples/07_mds_mech_vent_example.json) | [Single case](inference/scripts/predict_07_mds_mech_vent.py) · [Batch CSV](inference/scripts/infer_07_mds_mech_vent.py) |
| 7-day mortality | [Case JSON](inference/examples/08_mds_mort_7d_example.json) | [Single case](inference/scripts/predict_08_mds_mort_7d.py) · [Batch CSV](inference/scripts/infer_08_mds_mort_7d.py) |
| 28-day mortality | [Case JSON](inference/examples/09_mds_mort_28d_example.json) | [Single case](inference/scripts/predict_09_mds_mort_28d.py) · [Batch CSV](inference/scripts/infer_09_mds_mort_28d.py) |

## Model Overview

**ED-Foundation Model** is a general-purpose multimodal medical foundation model designed specifically for the Emergency Department (ED). It is built on the BEiT3 architecture and trained with **linear probing**, supporting a wide range of ED tasks and datasets.

### Key Features

- **General-purpose**: supports 9 datasets spanning the full ED workflow
- **Multimodal**: jointly handles text, X-rays, and ECG
- **Efficient training**: linear probing with frozen encoders for fast training
- **Cross-lingual**: supports Chinese and English datasets
- **Zero-shot**: enables cross-hospital zero-shot inference
- **Multi-task**: a single model supports multiple prediction tasks

### Training Strategy

**Linear probing**:
- Encoders are **frozen** (~220M parameters)
- Only task heads are trained (~1-5M parameters)
- Short training time (10-30 minutes)
- Reduced overfitting, suitable for small datasets

## Supported Datasets and Tasks

### Task Type 1: Early ED Triage

Fast acuity-level classification for ED patients.

| Dataset | Language | Classes | Training | Notes |
|--------|------|------|----------|------|
| **SYSMH-S-Triage** | Chinese | 4 classes (Level 1-4) | Train | ED triage at SYSU Sun Yat-sen Memorial Hospital (South Campus) |
| **MIMIC-IV-ED-Triage** | English | 5 classes (Level 1-5) | Train | MIMIC-IV ED triage |
| **SYSMH-N-Triage** | Chinese | 4 classes (Level 1-4) | Zero-shot | SYSU SMH (North Campus, zero-shot) |
| **GTCMH-Triage** | Chinese | 4 classes (Level 1-4) | Zero-shot | Guangdong Provincial TCM Hospital (zero-shot) |

**Modality**: text only (notes, vitals)

### Task Type 2: Prognosis Prediction

Predict outcomes such as admission and mortality.

| Dataset | Language | Task | Classes | Modality |
|--------|------|------|------|------|
| **SYSMH-ED-Outcome** | Chinese | Admission | 2 classes | Text |
| **MIMIC-IV-ED-AMI** | English | In-hospital mortality | 2 classes | Text |
| **MIMIC-IV-ED-Outcome** | English | Multi-task (3) | See below | Text + ECG |

**MIMIC-IV-ED-Outcome multi-task details**:
1. **Admission Prediction**: 2 classes - Not admitted / Admitted
2. **Length of Stay**: 3 classes - Short / Medium / Long
3. **Severity Scoring**: 9 classes - Score 0-8

### Task Type 3: Full-Process ED Decision

Decision support across the full ED workflow.

| Dataset | Language | Tasks | Modality |
|--------|------|--------|------|
| **MIMIC-IV-EXT-MDS-ED** | English | 4 tasks | Text + CXR + ECG |
| **SYSMH-ED-MD** | Chinese | 4 tasks | Text |

**MIMIC-IV-EXT-MDS-ED tasks**:
1. **Mechanical Ventilation**: Need / No need
2. **ICU Stay**: Need / No need
3. **7-day Mortality**: Survived / Died
4. **28-day Mortality**: Survived / Died

**SYSMH-ED-MD tasks**:
1. **Imaging Exam**: Need / No need
2. **Lab Tests**: Need / No need
3. **Observation**: Need / No need
4. **Specialist Consultation**: Need / No need

## Quick Start

### Model Weights

The model API example below uses the separate `pytorch_model.bin` checkpoint (about 9.8 GB). For the nine downstream prediction tasks, use the [inference weights and scripts](#run-downstream-inference).

### Install Dependencies

```bash
pip install torch torchvision timm transformers pillow
```

### Basic Usage

```python
from modeling_beit3_ed import BEiT3EDFoundationModel, SimpleEDTokenizer

# Load model and configure dataset
model = BEiT3EDFoundationModel.from_pretrained(
    'pytorch_model.bin',
    dataset_name='SYSMH-S-Triage',  # Dataset
    task_type='early_triage'        # Task type
)
```

## Training Guide

### Methods Reproducibility Utilities

The repository includes `methods_protocol.json` and `methods_reproducibility.py` include dataset schemas, input construction, missingness indicators, patient-level splitting, 7-run metric aggregation, calibration error, and triage resource simulation. All intermediate files are generated under one directory by default: `artifacts/methods/`.

```bash
python methods_reproducibility.py \
  --artifact-dir artifacts/methods \
  prepare-dataset \
  --dataset-name SYSMH-S-Triage \
  --input-csv /path/to/sysmh_s_triage.csv
```

See [METHODS_COMPLIANCE.md](METHODS_COMPLIANCE.md) for the Methods-to-code mapping.

### Linear Probing Training

```bash
cd datasets_scripts

# Train SYSMH-S-Triage model
python early_triage/train_sysmh_s_triage.py \
    --model_path ../pytorch_model.bin \
    --train_data /path/to/train.csv \
    --val_data /path/to/val.csv \
    --batch_size 32 \
    --num_epochs 10 \
    --learning_rate 1e-3
```

### Zero-shot Inference

```bash
# Zero-shot on SYSMH-N-Triage using a model trained on SYSMH-S-Triage
python early_triage/infer_sysmh_n_triage.py \
    --model_path checkpoints/sysmh_s_triage/best_model.pt \
    --test_data /path/to/test.csv \
    --output predictions.csv
```

For detailed training guidance, see [datasets_scripts/DATASETS_GUIDE.md](datasets_scripts/DATASETS_GUIDE.md).

## Model Architecture

```
Inputs
  |-- Text input -> Text Encoder (12-layer Transformer, 135M params) [Frozen]
  `-- Image input -> Vision Encoder (BEiT Base, 86M params) [Frozen]
           |
     Multimodal Fusion (768 dim) [Frozen]
           |
     Linear Probing Head (1-5M params) [Trainable]
           |
        Outputs
```

### Parameter Scale

| Component | Parameters | Training |
|------|--------|----------|
| Text Encoder | ~135M | Frozen |
| Vision Encoder | ~86M | Frozen |
| Fusion Layer | ~1M | Frozen |
| Task Heads | ~1-5M | Trainable |
| **Total** | **~220M** | **Linear probing** |

## Data Availability

The SYSMH-ED data used in pretraining are not publicly available and require access through a data use agreement with SYSMH. The original data from the MIMIC-IV-ED database and its associated modules, provided by the Beth Israel Deaconess Medical Center, are available via PhysioNet (access requires certification for researchers, [https://physionet.org/content/mimic-iv-ed/2.2/](https://physionet.org/content/mimic-iv-ed/2.2/)). Access to the Quilt-1M pathology repository requires an official application process. Applicants can visit its official website ([https://quilt1m.github.io/](https://quilt1m.github.io/)) and complete the provided form. Access to the RATIC dataset requires a formal application via email. This dataset is managed by the Radiological Society of North America (RSNA). Applicants need to visit its official page ([https://mira.rsna.org/dataset/5](https://mira.rsna.org/dataset/5)), locate the data request link, and fill in their email address. Upon approval, the data provider will supply specific download instructions.

The clinical decision-making task data from the Beth Israel Deaconess Medical Center used for downstream external validation are available on PhysioNet as the MIMIC-IV-EXT-MDS-ED dataset (access requires certification for researchers, [https://physionet.org/content/multimodal-emergency-benchmark/1.0.0/](https://physionet.org/content/multimodal-emergency-benchmark/1.0.0/)). The remaining MIMIC-related datasets can be obtained from the original sources according to their respective access rules. Data from other participating sites (SYSMH, GTCMH) are not publicly available and require access through data use agreements with each respective institution.

## File Structure

```
huggingface_model/
|-- pytorch_model.bin           # Pretrained weights (9.8GB)
|-- config.json                 # Model config
|-- modeling_beit3_ed.py        # Model definition
|-- tokenizer_config.json       # Tokenizer config
|-- README.md                   # This file
|-- requirements.txt            # Dependencies
|-- LICENSE                     # Apache 2.0 License
|-- example_usage.py            # Example usage
|-- inference/                  # Nine prediction tasks, scripts, and example inputs
`-- datasets_scripts/           # Dataset scripts
    |-- DATASETS_GUIDE.md       # Dataset guide
    |-- train_template.py       # Training template
    |-- early_triage/           # Early triage scripts
    |-- prognosis_prediction/   # Prognosis prediction scripts
    `-- MDs/                    # Full-process decision scripts
```

## Important Notes

### Scope

- Research and development
- Model evaluation and benchmarking
- Education and training
- **Not for direct clinical decision-making**

### Limitations

1. **Clinical validation required**: predictions must be interpreted with clinical judgment
2. **Data shift**: trained on specific datasets; distribution bias may exist
3. **Zero-shot variability**: performance may vary across hospitals
4. **Ethics**: protect patient privacy and follow medical ethics

## License

This model is released under the [Apache 2.0 License](LICENSE).

## Contributing

Contributions are welcome. Please open an Issue or Pull Request.

## Acknowledgements

- **Datasets**: MIMIC-IV-ED, SYSMH, GTCMH
- **Base Model**: [BEiT](https://github.com/microsoft/unilm/tree/master/beit)
- **Libraries**: [timm](https://github.com/huggingface/pytorch-image-models), [transformers](https://github.com/huggingface/transformers)
