# Accent-Robust Automatic Speech Recognition (ASR)

## Overview

This project aims to improve Automatic Speech Recognition (ASR) accuracy across diverse Indian English accents using **Low-Rank Adaptation (LoRA)** on pre-trained wav2vec 2.0 models. The system addresses the significant performance degradation observed in state-of-the-art ASR systems (Whisper, DeepSpeech, wav2vec 2.0) when applied to Indian English speakers.

### Key Features

- **Accent-Adaptive Model**: LoRA-based fine-tuning for efficient accent adaptation
- **Multi-Task Learning**: Joint ASR and accent classification for better feature learning
- **Fairness Evaluation**: Per-accent WER metrics and demographic parity assessment
- **Responsible AI**: Fairness metrics, explainability, and privacy protection
- **Modular Architecture**: Easily extensible for new accents and datasets

### Project Team

- **Thota Sri Ganesh** (B22CS054)
- **Ambati Rahul Reddy** (B22CS088)

---

## Installation

### Prerequisites

- Python 3.8+
- CUDA 11.8+ (recommended for GPU acceleration)
- 16GB RAM minimum (32GB recommended for training)

### Setup

1. **Clone or create the project directory**:
   ```bash
   cd /home/sriganesh/code/python/spuproj
   ```

2. **Create a virtual environment**:
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Install additional packages** (optional, for development):
   ```bash
   pip install peft  # For LoRA support
   pip install pyyaml  # For config file support
   ```

---

## Dataset Setup

### 📊 Available Datasets

#### 1. **INDIC-ASR (IIT Madras)**
   - **Description**: ~700 hours of Indian English speech with speaker metadata
   - **Features**: Region, native language, gender annotations
   - **Link**: [INDIC-ASR Dataset](https://www.iitm.ac.in/donlab/indic-asr/)
   - **Usage**: Primary training corpus for accent adaptation
   - **Setup**:
     ```bash
     # Download from IIT Madras
     mkdir -p data/INDIC-ASR
     cd data/INDIC-ASR
     # Follow download instructions from the official page
     ```

#### 2. **LibriSpeech (960h)**
   - **Description**: Standard benchmark corpus in American English
   - **Features**: Clean and "other" subsets for generalization evaluation
   - **Link**: [LibriSpeech Dataset](http://www.openslr.org/12)
   - **Usage**: Baseline comparison and transfer learning
   - **Setup**:
     ```bash
     mkdir -p data/LibriSpeech
     cd data/LibriSpeech
     # Download from OpenSLR
     wget http://www.openslr.org/resources/12/dev-clean.tar.gz
     wget http://www.openslr.org/resources/12/test-clean.tar.gz
     tar -xzf *.tar.gz
     ```

#### 3. **VoxCeleb2 (1M+ utterances)**
   - **Description**: Large speaker verification dataset from 6K+ celebrities
   - **Features**: Multi-accent coverage from diverse speakers
   - **Link**: [VoxCeleb2 Dataset](http://www.robots.ox.ac.uk/~vgg/data/voxceleb2/)
   - **Usage**: Speaker embedding pre-training
   - **Setup**:
     ```bash
     mkdir -p data/VoxCeleb2
     cd data/VoxCeleb2
     # Requires registration on the website
     # Download and extract according to official instructions
     ```

#### 4. **MUCS 2021 Challenge (Multilingual & Code-switching)**
   - **Description**: Multilingual speech dataset with Indian English tracks
   - **Features**: Code-switching data, multiple language pairs
   - **Link**: [MUCS 2021 Dataset](https://challenge.ismir.net/)
   - **Usage**: Multilingual and code-switched evaluation
   - **Setup**:
     ```bash
     mkdir -p data/MUCS2021
     cd data/MUCS2021
     # Follow challenge website for download instructions
     ```

#### 5. **In-House Recordings**
   - **Description**: Custom recordings covering Telugu & Hindi-accented English
   - **Features**: 50-100 utterances per speaker, controlled environment
   - **Usage**: Quick ablation studies and accent-specific testing
   - **Setup**:
     ```bash
     mkdir -p data/InHouseRecordings
     # Add your recorded .wav files to this directory
     ```

### Directory Structure for Data

```
spuproj/
├── data/
│   ├── INDIC-ASR/
│   │   ├── telugu_english/
│   │   ├── tamil_english/
│   │   ├── hindi_english/
│   │   ├── bengali_english/
│   │   └── metadata.json
│   ├── LibriSpeech/
│   │   ├── dev-clean/
│   │   ├── test-clean/
│   │   └── other/
│   ├── VoxCeleb2/
│   │   └── dev/aac/  # Audio files
│   ├── MUCS2021/
│   │   └── [contest files]
│   └── InHouseRecordings/
│       └── [.wav files]
```

---

## Quick Start

### 1. **Prepare Configuration**

Edit `config.yaml` to set your dataset paths and training parameters:

```yaml
data:
  indic_asr_path: "data/INDIC-ASR"
  librispeech_path: "data/LibriSpeech"
  voxceleb2_path: "data/VoxCeleb2"

training:
  batch_size: 16
  num_epochs: 10
  learning_rate: 1e-4
```

### 2. **Train the Model**

```bash
# Train with default configuration
python train.py

# Train with custom config
python train.py --config custom_config.yaml
```

**Expected output**:
- Model checkpoints saved to `models/accent-robust-asr/`
- Training logs in `logs/` directory
- TensorBoard visualization support

### 3. **Run Inference**

Transcribe an audio file:

```bash
python inference.py path/to/audio.wav --model models/accent-robust-asr
```

**Example**:
```bash
python inference.py data/InHouseRecordings/sample_hindi.wav
```

**Output**:
```
[Result]
Transcription: hello this is a test recording
```

### 4. **Evaluate on Dataset**

Compute fairness metrics and WER:

```bash
python evaluate.py --data_dir data/INDIC-ASR --model models/accent-robust-asr
```

**Output**:
- `evaluation_results.json`: Per-sample metrics
- Fairness report with demographic parity gap
- Per-accent WER breakdown

---

## Project Architecture

### Model Components

```
┌─────────────┐
│  Raw Audio  │
└──────┬──────┘
       │
       ▼
┌────────────────────────┐
│ Feature Extraction     │
│ (MFCC/Mel-Spectrogram) │
└──────┬─────────────────┘
       │
       ▼
┌────────────────────────┐
│ Pre-trained wav2vec2.0 │
│ (Encoder - Frozen)     │
└──────┬─────────────────┘
       │
       ▼
┌────────────────────────┐
│ LoRA Adapters          │  ◄── Trainable (rank=8)
│ (Accent Adaptation)    │
└──────┬─────────────────┘
       │
       ▼
┌────────────────────────┐
│ CTC Decoder            │
└──────┬─────────────────┘
       │
       ▼
┌─────────────────────────┐
│  Transcript Output      │
│  + Accent Prediction    │
└─────────────────────────┘
```

### Key Technologies

- **Backbone**: wav2vec 2.0 (Meta/Facebook)
- **Adaptation**: LoRA (Low-Rank Adaptation) - PEFT library
- **Framework**: PyTorch + Hugging Face Transformers
- **Training**: Distributed training with gradient accumulation
- **Evaluation**: WER, CER, fairness metrics

---

## Training Details

### Methodology

1. **Baseline Evaluation**: Vanilla Whisper/wav2vec 2.0 on INDIC-ASR
2. **Feature Engineering**: 80-dim log-Mel spectrograms + delta features
3. **Accent Adapter Training**: LoRA rank-8 on transformer layers
4. **Multi-Task Learning**: Joint ASR + accent ID
5. **Evaluation & Ablation**: Per-accent WER + fairness metrics

### Hyperparameters

| Parameter | Value |
|-----------|-------|
| Batch Size | 16 |
| Learning Rate | 1e-4 |
| LoRA Rank | 8 |
| LoRA Alpha | 16 |
| Dropout | 0.1 |
| Epochs | 10 |
| Warmup Steps | 500 |

### Expected Results

| Metric | Target |
|--------|--------|
| Baseline WER (Neutral English) | ~8-12% |
| Indian English WER (Adapted) | ~15-18% |
| Demographic Parity Gap | <5% |
| Model Parameters | ~7M (vs ~30M baseline) |

---

## Evaluation & Fairness

### Fairness Metrics Computed

1. **Demographic Parity Gap**: max_wer - min_wer across accents
2. **Equalized Odds Ratio**: worst_group_wer / best_group_wer
3. **Per-Accent WER**: Individual performance for each accent group
4. **Gender Parity**: Performance across male/female speakers

### Running Fairness Evaluation

```bash
python evaluate.py --data_dir data/INDIC-ASR --output fairness_report.json
```

**Output Example**:
```
============================================================
FAIRNESS EVALUATION REPORT
============================================================

Per-Group Performance (WER):
  telugu              : 0.1623 ± 0.0451
  tamil               : 0.1498 ± 0.0382
  hindi               : 0.1725 ± 0.0505
  bengali             : 0.1589 ± 0.0429

Demographic Parity Gap (WER): 0.0227
Equalized Odds Ratio: 1.151
============================================================
```

---

## Project Structure

```
spuproj/
├── README.md                 # This file
├── requirements.txt          # Python dependencies
├── config.yaml              # Training configuration
├── train.py                 # Training script
├── inference.py             # Inference script
├── evaluate.py              # Evaluation script
├── src/
│   ├── __init__.py
│   ├── model.py             # Model definitions with LoRA
│   ├── data_loader.py       # Dataset loaders
│   └── evaluation.py        # Fairness metrics & evaluation
├── data/                    # Datasets (create during setup)
│   ├── INDIC-ASR/
│   ├── LibriSpeech/
│   ├── VoxCeleb2/
│   └── MUCS2021/
├── models/                  # Trained models (created during training)
└── logs/                    # Training logs (created during training)
```

---

## Advanced Usage

### Custom Configuration

Create a custom config file:

```yaml
# custom_config.yaml
model:
  backbone: "wav2vec2-large"
  lora_rank: 16
  freeze_backbone: true

training:
  batch_size: 32
  num_epochs: 20
  learning_rate: 5e-5

data:
  indic_asr_path: "path/to/custom/data"
```

Then train with:
```bash
python train.py --config custom_config.yaml
```

### Multi-Accent Support

The model supports switching between accent-specific adapters at inference time:

```python
from peft import PeftModel
from transformers import Wav2Vec2ForCTC

base_model = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-base")

# Load accent-specific adapter
model_hindi = PeftModel.from_pretrained(base_model, "models/accent-robust-asr-hindi")
model_telugu = PeftModel.from_pretrained(base_model, "models/accent-robust-asr-telugu")

# Use model_hindi or model_telugu for inference
```

---

## Troubleshooting

### CUDA Out of Memory
- Reduce `batch_size` in config.yaml
- Enable gradient accumulation: `gradient_accumulation_steps: 4`

### No CUDA Available
```bash
# CPU-only inference (slower)
python inference.py --device cpu path/to/audio.wav
```

### Dataset Not Found
```bash
# Check dataset paths
ls -la data/INDIC-ASR/
# Update paths in config.yaml if needed
```

### ImportError: No module named 'peft'
```bash
pip install peft
```

---

## Dataset Links Summary

| Dataset | Size | Type | Link |
|---------|------|------|------|
| INDIC-ASR | ~700h | Indian English | [IIT Madras](https://www.iitm.ac.in/donlab/indic-asr/) |
| LibriSpeech | 960h | American English | [OpenSLR](http://www.openslr.org/12) |
| VoxCeleb2 | 1M+ | Multi-accent | [VoxCeleb](http://www.robots.ox.ac.uk/~vgg/data/voxceleb2/) |
| MUCS 2021 | Variable | Multilingual | [Challenge](https://challenge.ismir.net/) |

---

## References

1. Radford et al., "Robust Speech Recognition via Large-Scale Weak Supervision," OpenAI Tech. Report, 2022.
2. Baevski et al., "wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations," NeurIPS, 2020.
3. Gulati et al., "Conformer: Convolution-Augmented Transformer for Speech Recognition," Interspeech, 2020.
4. Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models," ICLR, 2022.
5. Shi et al., "Accented Speech Recognition: A Survey," arXiv:2104.10700, 2021.
6. Panayotov et al., "LibriSpeech: An ASR Corpus Based on Public Domain Audio Books," ICASSP, 2015.
7. Nagrani et al., "VoxCeleb2: Deep Speaker Recognition," Interspeech, 2018.
8. Watanabe et al., "ESPnet: End-to-End Speech Processing Toolkit," Interspeech, 2018.
9. IIT Madras, "INDIC-ASR Corpus," NPTEL Speech Dataset, 2022.

---

## License

This project is part of an academic coursework for Speech & Audio Processing (2025-26).

## Contact

- **Sri Ganesh Thota**: sri.ganesh@student.iitm.ac.in (B22CS054)
- **Rahul Reddy Ambati**: rahul.reddy@student.iitm.ac.in (B22CS088)

---

**Last Updated**: April 18, 2026
