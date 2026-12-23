[PhysCoop-DDG](../README.md) / Usage

# Setup and evaluation

[Installation](#installation) · [SKEMPI v2](#skempi-v2) · [BindingGYM](#bindinggym) · [Recruitment analysis](#recruitment-analysis) · [Reported results](benchmarks.md)

## Installation

The source repository holds the PhysCoop implementation. A separate working directory combines those files with the [pinned H3-DDG scaffold](https://github.com/sodaball/H3-DDG/tree/6c7a9093909215a571f359e2c915031418b631aa). The scaffold supplies modules such as `protein_mpnn_utils.py`, `trainer.py` and `utils.py`.

Start in a Bash shell with Git and Python 3.10 or newer. The [requirements](../requirements.txt) include PyTorch 2.1 or newer.

```bash
git clone https://github.com/Xinrj-encore/Physcoop-ddg.git
cd Physcoop-ddg
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
./tools/install_into_base.sh
cd external/PhysCoop-base
python -m unittest discover -s tests/physcoop -v
```

The tests use synthetic inputs. They do not require datasets, pretrained weights or a GPU.

The [installer](../tools/install_into_base.sh) checks out the pinned revision in a new directory. An optional first argument changes the target directory. For an existing checkout, the installer checks its revision before copying files. Reinstalling replaces the copied files, so keep edits in the source tree.

| Source tree | Installed working directory |
| --- | --- |
| [`physcoop/`](../physcoop/) | `physcoop/` |
| [`configs/`](../configs/) | `config/physcoop/` |
| [`scripts/`](../scripts/) | `scripts/physcoop/` |
| [`tests/`](../tests/) | `tests/physcoop/` |
| [`train.py`](../train.py), [`dataset.py`](../dataset.py), [`ddg_predictor.py`](../ddg_predictor.py) | Same filenames at the working directory root |

**Run the remaining commands from `external/PhysCoop-base/`.** The paths below assume the default installation target.

## SKEMPI v2

The [download script](../get_skempi_v2.sh) remains in the source tree. It uses `wget` and `tar` to fetch the [SKEMPI v2](https://life.bsc.es/pid/skempi2/) table and structures. Skip the download if they are already in place.

```bash
bash ../../get_skempi_v2.sh
```

The manuscript specifies the vanilla ProteinMPNN `v_48_020` initialization. Supply that checkpoint separately. The configurations expect these paths under the working directory.

```text
SKEMPI_v2/
├── skempi_v2.csv
└── PDBs/
weights/
└── v_48_020.pt
```

The first data load builds `SKEMPI_v2_cache_phys/`. The [data adapter](../physcoop/data.py) checks for overlapping complexes between each training and validation split.

### Fold runs

Each JSON file selects one fold of the same three-fold partition. The default experiment names preserve the `_fold0`, `_fold1` and `_fold2` suffixes that the ensemble reader looks for.

```bash
python train.py --config-path config/physcoop/physcoop_fold0.json
python train.py --config-path config/physcoop/physcoop_fold1.json
python train.py --config-path config/physcoop/physcoop_fold2.json
```

[`train.py`](../train.py) creates one timestamped directory per invocation. If you pass `--tag`, it replaces the default experiment name. Keep the fold suffix for automatic discovery.

```text
results/
├── <timestamp>_physcoop_fold0/
│   ├── train_config.json
│   ├── checkpoint/
│   │   ├── ddg_model.ckpt
│   │   └── fold0_best.pt
│   ├── fold0_final_predictions.csv
│   └── fold_metrics.csv
├── <timestamp>_physcoop_fold1/
└── <timestamp>_physcoop_fold2/
```

The full checkpoint stores the cross-validation state. Each supplied configuration trains only the matching slot. The best-state file is written when validation Pearson improves. [Benchmark notes](benchmarks.md#skempi-v2) explain the difference between these fold metrics and the manuscript tables.

## BindingGYM

The external evaluation uses frozen SKEMPI checkpoints. Supply the structure-resolved manifest and its matching structure files separately. This release does not include the mapping from raw BindingGYM data to that manifest.

```text
data/BindingGYM/
├── normalized/bindinggym_manifest.csv
└── input/structures/
```

The [adapter](../physcoop/bindinggym_data.py) reads `sample_id`, `assay_id`, `dms_filename`, `row_index`, `poi`, `complex_id`, `pdb_file`, `chain_id`, `dms_score`, `mutation_pdb`, `num_muts` and `status`. Each retained sample needs a unique ID. The adapter keeps rows with status `ok`.

### Ensemble and metrics

For [ensemble evaluation](../scripts/run_bindinggym_inference.py), `--run-dir` points to the **parent** of the fold directories. The example assumes `results/` contains one completed run for each fold. Discovery uses every matching fold it finds and rejects duplicate completed runs for a fold. Check that `inference_metadata.json` lists folds `[0, 1, 2]` before comparing with the manuscript.

```bash
python scripts/physcoop/run_bindinggym_inference.py \
  --run-dir results \
  --output-dir results/bindinggym_physcoop
```

For the mutation-depth groups in **PhysCoop-DDG Table 4**, use the following evaluator. The historical `table2` suffix refers to H3-DDG. The [output guide](benchmarks.md#bindinggym) identifies the metrics for your run.

```bash
python scripts/physcoop/evaluate_bindinggym_table2.py \
  --predictions results/bindinggym_physcoop/bindinggym_predictions.csv \
  --output-dir results/bindinggym_physcoop/by_depth
```

For a separate assay-level correlation summary and bootstrap interval, use the general evaluator.

```bash
python scripts/physcoop/evaluate_bindinggym.py \
  --predictions results/bindinggym_physcoop/bindinggym_predictions.csv \
  --output-dir results/bindinggym_physcoop/metrics
```

## Recruitment analysis

For [recruitment analysis](../scripts/analyze_recruitment.py), `--run-dir` points to **one fold directory** containing `train_config.json` and `checkpoint/`. The example uses the single fold-0 run from the layout above. If several runs match, use the exact directory name.

```bash
python scripts/physcoop/analyze_recruitment.py \
  --run-dir results/*_physcoop_fold0 \
  --fold 0 \
  --output-dir results/recruitment/fold0
```

The script defaults to 128 validation items. It writes layer and region summaries, transitions between layers, hyperedge statistics and a representative case. These files describe model behavior. The paper's final plots are separate from the analysis outputs.
