# Third-Party Notices

This repository combines original FC-TTA code with components from several open-source projects.
When you redistribute or modify this codebase, you must comply with the licenses listed below.

## FC-TTA (this repository)

Original implementation of FANet-rPPG and FC-TTA test-time adaptation:
- `TTT_net/`
- `neural_methods/model/FAN.py`
- `neural_methods/trainer/FANTrainer_TTT.py`
- `neural_methods/trainer/RhythmMambaTrainer_TTT.py`

Licensed under the MIT License (see `LICENSE`).

## rPPG-Toolbox

Large portions of the data pipeline, configuration system, evaluation utilities, and baseline structure are derived from:

- Project: [ubicomplab/rPPG-Toolbox](https://github.com/ubicomplab/rPPG-Toolbox)
- Paper: Liu et al., "rPPG-Toolbox: Deep Remote PPG Toolbox" (NeurIPS 2023)
- License: **Responsible AI License (RAIL) v1.1**

Affected paths include (non-exhaustive):
- `config.py`
- `dataset/`
- `evaluation/`
- `neural_methods/trainer/BaseTrainer.py`
- `neural_methods/loss/`
- `unsupervised_methods/`

If you distribute code derived from rPPG-Toolbox, include the RAIL license and respect its use-based restrictions.
Full license text: `licenses/RAIL-LICENSE`
Upstream: https://github.com/ubicomplab/rPPG-Toolbox/blob/main/LICENSE

## FAN (Fourier Analysis Network)

- Project: [YihongDong/FAN](https://github.com/YihongDong/FAN)
- File: `FAN/FANLayer.py`
- License: MIT

## RhythmMamba

Frame Stem design and training protocol adapted from RhythmMamba:

- Project: [zizheng-guo/RhythmMamba](https://github.com/zizheng-guo/RhythmMamba)
- Paper: Zou et al., "RhythmMamba: Fast Remote Physiological Measurement with Arbitrary Length Videos" (AAAI 2025)
- File: `neural_methods/model/RhythmMamba.py`
- License: MIT

## Mamba / causal-conv1d

Required for RhythmMamba backbone:

- Mamba: Apache License 2.0 (`setup/mamba/`)
- causal-conv1d: see `setup/causal-conv1d-main/LICENSE`

## timm, PyTorch, and other Python dependencies

See `setup/requirements.txt` and respect each package's license.

## Disclaimer

This software is for **research purposes only**. It is **not** a medical device and must not be used for clinical diagnosis or treatment decisions.
