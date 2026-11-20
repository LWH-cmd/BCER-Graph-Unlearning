# Batch-Coupled Endpoint Residual Repair for Graph Edge Unlearning

BCER repairs the representations of nodes incident to a batch of requested edge deletions. It freezes the original encoder and scorer, constructs post-deletion representations, and optimizes one shared residual per affected node. BCER-Z targets zero deleted-edge scores. BCER-M uses a training-only margin. BCER-MR applies relation-specific margins with RGCN and DistMult.

This research snapshot accompanies the Neurocomputing V26 manuscript. The exact manuscript archive fingerprint is in [paper_version.json](manifests/paper_version.json).

## Installation

Use Python 3.10. Install PyTorch 2.7.0 for your system and then install the pinned dependencies. The checked environment used PyTorch 2.7.0 with CUDA 12.6 and PyG 2.6.1. The commands below use CPU by default.

```bash
python -m pip install -r requirements.txt
```

## Data and protocols

CoraFull and DBLP use PyG CitationFull. The relational benchmark uses WN18RR. The dataset helper resolves the upstream files and verifies their SHA-256 digests. Original download URLs and hashes are listed in [raw_datasets.json](manifests/raw_datasets.json).

```bash
python scripts/prepare_data.py Cora
python scripts/prepare_data.py DBLP
python scripts/prepare_data.py WN18RR
```

[experiments.json](manifests/experiments.json) lists all 258 formal BCER runs, including split and request bindings where the tensor fingerprints could be verified. Prepared inputs are included for three seed-42 settings, spanning GCN, GAT and RGCN. The Cora examples obtain node features from the checksum-verified upstream dataset. See [reproduction.md](docs/reproduction.md) for the bundle contract and seed, deletion and selection rules.

## Run BCER

Starting at the repository root, score the selected BCER-M residual on the formal CoraFull/GAT setting:

```bash
python -m bcer.run --cell cora__gat__ed_in__2.5__seed42__bcer-m --selected --output outputs/cora-gat-m
```

Omit the selected-state switch to optimize the residual from zero under the formal update and validation schedule. Use a fresh output directory for each invocation. For any other cell, look up its exact key and available assets in the experiment manifest. Cells without a packaged prepared input require the original formal tensor bundle.

## Reproduce reported metrics

```bash
python scripts/verify_results.py
python scripts/replay_scores.py
```

The first command checks source-file digests and rebuilds the 564 main-performance CSV rows from the archived seed results. Pass an optional output path to save the regenerated CSV. The second command recomputes DT, Df and joint scores for three archived selected runs directly from their score vectors. A separate checkpoint evaluation with the run command checks the frozen backbone, graph bundle, endpoint order and scoring. See [reproduction.md](docs/reproduction.md) for which checks exercise each part of the pipeline.

## Repository layout

| Path | Contents |
| --- | --- |
| `bcer/` | Source-bound objectives, GCN/GAT/RGCN adapters, evaluation and training entry point |
| `configs/` | Formal update schedule and sensitivity design |
| `data/` | Bound split/request indices and three representative prepared inputs |
| `checkpoints/` | Archived Original model states and selected BCER endpoint residuals |
| `results/paper/` | Byte-identical V26 table fragments and CSV inputs |
| `results/formal_hub/` | Formal seed results, aggregates, ablation, structure and historical timing records |
| `results/comparators/` | Baseline records and roles |
| `results/sensitivity/` | Formal sensitivity records and setting summaries |
| `manifests/` | Paper anchor, experiment inventory, dataset fingerprints and source hashes |

See [baseline notes](docs/baselines.md) for comparison scope and attribution. Cite the accompanying manuscript by its title. The inherited GNNDelete portions carry the [upstream MIT notice](docs/licenses/GNNDelete-MIT.txt). A license for the BCER-specific material awaits the authors' decision.
