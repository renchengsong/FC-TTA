# FC-TTA

Official PyTorch implementation of **FC-TTA: Frequency Calibration Test-Time Adaptation for Video-Based Remote Photoplethysmography** .

![Framework](./figures/framework.jpg)

FC-TTA improves cross-dataset rPPG heart rate estimation by freezing a pretrained **FANet-rPPG** backbone and adapting only a lightweight **Frequency Calibration Module (FCM)** at test time using unsupervised frequency contrastive losses.

---

## Highlights

- **FANet-rPPG**: Fourier Analysis Network enhanced backbone for rPPG waveform prediction
- **FC-TTA**: Test-time adaptation with dominant frequency calibration (FCM / PFA)
- **Low overhead**: Only FCM is updated during testing (~0.09 s adaptation per clip in our experiments)
- **Datasets**: PURE, UBFC-rPPG, MMPD cross-dataset evaluation

---

## Repository layout

```
FC-TTA/
├── main.py                     # Entry point
├── config.py                   # Configuration system (YACS)
├── TTT_net/                    # FC-TTA core (FCM, LFA, losses)
├── neural_methods/
│   ├── model/FAN.py            # FANet-rPPG backbone
│   ├── model/RhythmMamba.py    # Optional baseline backbone
│   └── trainer/*_TTT.py        # Training + FC-TTA testing
├── dataset/                    # PURE / UBFC-rPPG / MMPD loaders
├── evaluation/                 # HR metrics (MAE, RMSE, Pearson, SNR, ...)
├── configs/
│   ├── infer_configs/          # Pretrained inference + FC-TTA
│   └── train_configs/cross/  # Cross-dataset training
├── figures/framework.jpg
├── setup/                      # Dependencies (Mamba for RhythmMamba)
├── data/                       # Raw datasets (user-provided)
└── pretrained/                 # Bundled checkpoints
```

---

## Paper ↔ code mapping

| Paper term | Code | File |
|------------|------|------|
| FANet-rPPG backbone | `FAN` | `neural_methods/model/FAN.py` |
| FCM (Frequency Calibration Module) | `PeakFrequencyAmplifier` (PFA) | `TTT_net/net_PFA.py` |
| LFA (negative sample generator) | `Net` (LFA) | `TTT_net/net_LFA.py` |
| Frequency ratio sampling | `Ratio` | `TTT_net/net_ratio.py` |
| L_train (time + freq) | `Hybrid_Loss` | `neural_methods/loss/TorchLossComputer.py` |
| L_DFL (bandwidth + sparsity) | `ExtraFreqLoss` | `TTT_net/loss2.py` |
| L_FPL (frequency perturbation) | `FRL` | `TTT_net/loss.py` |
| L_FCL (frequency contrastive) | `FCL` | `TTT_net/loss.py` |
| L_WRL (waveform reconstruction) | `mse_loss()` | `FANTrainer_TTT.test()` |
| FC-TTA test loop | `FANTrainer.test()` | `neural_methods/trainer/FANTrainer_TTT.py` |

---

## Installation

### Step 1: Create environment

```bash
bash setup1.sh
conda activate fc-tta
```

### Step 2: Install dependencies

```bash
bash setup2.sh
```

`setup2.sh` installs Python packages and builds `causal-conv1d` and `mamba` (required for RhythmMamba).

---

## Data preparation

1. Download datasets into `./data/`:

| Dataset | Folder |
|---------|--------|
| PURE | `./data/PURE/` |
| UBFC-rPPG | `./data/UBFC-rPPG/` |
| MMPD | `./data/MMPD/` |

2. Set `DO_PREPROCESS: true` in the yaml on first run to generate preprocessed clips under `./PreprocessedData/`.
3. Set `DO_PREPROCESS: false` for subsequent runs.

---

## Pretrained models

Official cross-dataset checkpoints are included under `./pretrained/` (~68 MB total):

| Checkpoint | Description |
|------------|-------------|
| `PURE_cross_FAN.pth` | FANet-rPPG trained on PURE |
| `UBFC_cross_FAN.pth` | FANet-rPPG trained on UBFC-rPPG |
| `PURE_cross_RhythmMamba.pth` | RhythmMamba trained on PURE (optional baseline) |
| `UBFC_cross_RhythmMamba.pth` | RhythmMamba trained on UBFC-rPPG (optional baseline) |

No separate download is required for the configs under `configs/infer_configs/`.

---

## Quick start: inference with FC-TTA

Example: train on PURE, test on UBFC-rPPG with FAN + FC-TTA:

```bash
# Checkpoints are already in ./pretrained/
python main.py --config_file configs/infer_configs/PURE_UBFC-rPPG_FAN.yaml
```

Other infer configs:

| Config | Train → Test |
|--------|--------------|
| `PURE_UBFC-rPPG_FAN.yaml` | PURE → UBFC-rPPG |
| `UBFC-rPPG_PURE_FAN.yaml` | UBFC-rPPG → PURE |
| `PURE_MMPD_FAN.yaml` | PURE → MMPD |
| `UBFC-rPPG_MMPD_FAN.yaml` | UBFC-rPPG → MMPD |

RhythmMamba variants use `*_RHYTHMMAMBA.yaml` with `MODEL.NAME: RhythmMamba`.

### FC-TTA hyperparameters (paper defaults)

These are set in `FANTrainer_TTT.py` / `RhythmMambaTrainer_TTT.py`:

| Parameter | Value |
|-----------|-------|
| TTA learning rate | 1.28 × 10⁻⁹ |
| TTA epochs per clip | 1 |
| Batch size | 4 |
| Optimizer | AdamW + StepLR |
| Negative samples | 2 |
| Bandpass filter | 0.75–2.5 Hz |

---

## Training FANet-rPPG

Cross-dataset training example (PURE → UBFC-rPPG):

```bash
python main.py --config_file configs/train_configs/cross/PURE_UBFC-rPPG_FAN.yaml
```

Set `TOOLBOX_MODE: train_and_test` and `MODEL.NAME: FAN` in the yaml. Checkpoints are saved under `./checkpoints/` (see `config.py` → `MODEL.MODEL_DIR`).

---

## Acknowledgements

This project is built upon [rPPG-Toolbox](https://github.com/ubicomplab/rPPG-Toolbox). We thank the authors of FAN, RhythmMamba, and Mamba for their open-source contributions. See `THIRD_PARTY_NOTICES.md` for license details.

---

## Citation

Citation will be updated upon publication.

---

## License

This repository is **multi-licensed**. Different parts fall under different licenses:

| Component | License | File |
|-----------|---------|------|
| FC-TTA original code (`TTT_net/`, FAN trainers, etc.) | MIT | `LICENSE` |
| rPPG-Toolbox derived code (`config.py`, `dataset/`, `evaluation/`, …) | RAIL v1.1 | `licenses/RAIL-LICENSE` |
| FAN layer | MIT | `FAN/FANLayer.py` |
| Mamba / causal-conv1d | Apache 2.0 | `setup/mamba/`, `setup/causal-conv1d-main/` |

See `THIRD_PARTY_NOTICES.md` for the full attribution list.

**Research use only. Not for clinical diagnosis.**
