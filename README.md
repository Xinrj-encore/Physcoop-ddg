# PhysCoop-DDG: Physics-Prior-Guided Adaptive Higher-Order Information Routing for Protein Binding Free-Energy Prediction

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB)](https://www.python.org/)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C)](https://pytorch.org/)
[![SKEMPI v2.0](https://img.shields.io/badge/SKEMPI-v2.0-248277)](https://life.bsc.es/pid/skempi2/)

![PhysCoop-DDG model architecture](docs/assets/physcoop-ddg.png)

**PhysCoop-DDG** predicts changes in protein–protein binding free energy (ΔΔG) from a wild-type complex structure and one or more amino acid substitutions.

## Environment Requirements

Use Python 3.10+, PyTorch 2.1+, Git and Bash. From the repository root, install the [dependencies](requirements.txt) and set up the working directory.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
./tools/install_into_base.sh
cd external/PhysCoop-base
```

Run all remaining commands from `external/PhysCoop-base/`.

## Dataset Preparation

Download [SKEMPI v2](https://life.bsc.es/pid/skempi2/) with `wget` and `tar` installed.

```bash
bash ../../get_skempi_v2.sh
```

The script creates `SKEMPI_v2/skempi_v2.csv` and `SKEMPI_v2/PDBs/`.

## Model Setup

Place the vanilla [ProteinMPNN](https://github.com/dauparas/ProteinMPNN) checkpoint at `weights/v_48_020.pt`. To use a different location, update `ckpt_path` in the [fold configurations](configs/).

## Training & Validation

Each configuration trains and validates one fold of the same three-fold split by protein complex.

```bash
python train.py --config-path config/physcoop/physcoop_fold0.json
python train.py --config-path config/physcoop/physcoop_fold1.json
python train.py --config-path config/physcoop/physcoop_fold2.json
```

Each run saves checkpoints, predictions and `fold_metrics.csv` under `results/<timestamp>_physcoop_foldN/`.

See the [usage guide](docs/usage.md) for installation checks, BindingGYM evaluation and recruitment analysis.
