# PhysCoop-DDG

**PhysCoop-DDG: Physics-Prior-Guided Adaptive Higher-Order Information Routing for Protein Binding Free-Energy Prediction**

Rongjiong Xin, Yunkun Cheng, Jingsong Cui, and Rong Peng · Wuhan University

[Installation](docs/usage.md#installation) · [SKEMPI v2](docs/usage.md#skempi-v2) · [BindingGYM](docs/usage.md#bindinggym) · [Benchmark tables](docs/benchmarks.md) · [Citation](#citation)

PhysCoop-DDG predicts the change in protein–protein binding free energy (ΔΔG) caused by one or more amino acid substitutions. It takes a wild-type complex structure and the substitutions as input.

[![Figure 1. The PhysCoop-DDG encoder combines interface-level routing with local quadruplet attention. A ProteinMPNN decoder supplies the sequence scores for the thermodynamic readout.](docs/assets/physcoop-ddg.png)](docs/assets/physcoop-ddg.png)

*Figure 1 from the manuscript. Panel (a) shows the full model, (b) traces one encoder layer, and (c) shows how interface regions exchange information.*

## How it works

Cross-chain contacts and changes in solvent-accessible surface area (ΔSASA) define overlapping **interface patches**. These patches stay fixed while the residues contributing to each patch can change at every encoder layer. The model uses the current residue states and mutation context to select members, then lets patches exchange information through **cooperative attention**.

A local quadruplet attention step refines the neighborhoods of mutated residues. The decoder scores wild-type and mutant sequences for the complex and the affected chains. A four-state thermodynamic cycle combines those scores into a ΔΔG prediction.

## Reported results

The manuscript reports the following results across all mutations. The [detailed results](docs/benchmarks.md) include uncertainty estimates, mutation subsets and metric definitions.

| Benchmark | Evaluation | Pearson ↑ | Spearman ↑ | RMSE ↓ | AUROC ↑ |
| --- | --- | ---: | ---: | ---: | ---: |
| [SKEMPI v2](docs/benchmarks.md#skempi-v2) | Three folds by complex, five seeds | **0.7522** | 0.6649 | 1.3554 | 0.7913 |
| [BindingGYM](docs/benchmarks.md#bindinggym) | Frozen ensemble, 25 mapped assays | **0.3685** | 0.3746 | 1.9315 | 0.6786 |

SKEMPI v2 measures binding ΔΔG. BindingGYM measures agreement with assay scores. The two rows use different targets, error scales and AUROC labels.

## Getting started

The [setup guide](docs/usage.md) covers the pinned base checkout, data layout, training, external evaluation and recruitment analysis. To check the installation without datasets or weights, start in the repository root with Python 3.10+ and Git.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
./tools/install_into_base.sh
cd external/PhysCoop-base
python -m unittest discover -s tests/physcoop -v
```

The three [configuration files](configs/) each select one fold with training seed `42`. The release includes the implementation and tests. The five-seed run archive, pretrained weights, trained checkpoints, datasets and normalized BindingGYM manifest are separate from this repository.

## From the paper to the code

| Manuscript | Implementation |
| --- | --- |
| Sections 3.3–3.4 · Geometry and physical anchors | [Residue features and encoder](physcoop/model.py) · [ΔSASA and patch construction](physcoop/hypergraph.py) |
| Section 3.5 · Adaptive recruitment and cooperation | [Membership selection, attention and feedback](physcoop/layers.py) |
| Sections 3.6–3.8 · Local refinement, decoding and readout | [Encoder and decoder](physcoop/model.py) · [Thermodynamic cycle](ddg_predictor.py) |
| Sections 4.1–4.2 · Complex-level validation | [SKEMPI adapter](physcoop/data.py) · [Training and validation](train.py) |
| Section 4.4 · Layer-wise analysis | [Recruitment summaries](scripts/analyze_recruitment.py) |
| Section 4.6 · Frozen external evaluation | [BindingGYM adapter](physcoop/bindinggym_data.py) · [Ensemble](scripts/run_bindinggym_inference.py) · [Metrics by mutation depth](scripts/evaluate_bindinggym_table2.py) |

## Citation

Rongjiong Xin, Yunkun Cheng, Jingsong Cui, and Rong Peng. *PhysCoop-DDG: Physics-Prior-Guided Adaptive Higher-Order Information Routing for Protein Binding Free-Energy Prediction*. Manuscript.

See [CITATION.cff](CITATION.cff) for machine-readable citation metadata.

## Dependencies and license

The [installer](tools/install_into_base.sh) uses a separate [H3-DDG checkout](https://github.com/sodaball/H3-DDG/tree/6c7a9093909215a571f359e2c915031418b631aa) for the ProteinMPNN scaffold and local quadruplet operator. This repository has no declared license. See [NOTICE.md](NOTICE.md) for third-party terms.
