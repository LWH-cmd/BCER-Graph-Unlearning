# Reproduction guide

The main matrix covers CoraFull and DBLP with GCN and GAT, and WN18RR with RGCN/DistMult. It uses Ed_IN and Ed_OUT, deletion rates of 0.5%, 2.5% and 5%, homogeneous seeds 13, 21, 42, 87 and 100, and relational seeds 13, 21 and 42. The experiment manifest pairs each configuration with its frozen result and identifies available inputs. Cora is the historical identifier for CoraFull in the machine-readable files.

The shipped prepared inputs cover CoraFull/GAT Ed_IN, CoraFull/GCN Ed_OUT and WN18RR/RGCN Ed_IN, all at 2.5% and seed 42. The corresponding runner commands are:

```bash
python -m bcer.run --cell cora__gat__ed_in__2.5__seed42__bcer-m --selected --output outputs/gat-m
python -m bcer.run --cell cora__gcn__ed_out__2.5__seed42__bcer-z --selected --output outputs/gcn-z
python -m bcer.run --cell wn18rr__rgcn__ed_in__2.5__seed42__bcer-mr --selected --output outputs/rgcn-mr
```

The two homogeneous prepared inputs also support the other homogeneous objective. Running without the selected-state flag uses Adam, learning rate 0.0003 and no weight decay, with retention coefficient 1 and residual energy coefficient 0.2. Homogeneous runs use 3,000 updates with validation every 100. MR uses 4,800 updates with validation every 64. The first strict maximum of validation DT-AUC + Df-AUC selects the residual. The test split is scored after selection.

## External bundle contract

A supplied bundle is a tensor-only PyTorch dictionary with a `cell` key matching the experiment manifest. For homogeneous models provide `x` (formal feature matrix), `full_mp` (full message-passing edges), and `q90` (BCER-M training-only cutoff). All edge tensors have two rows with source and target in the original order. The `assets` dictionary contains:

- `df`, `endpoints`, `incident`, `dr_mp`: directed requests, sorted unique endpoints, incident retention edges, and retained message-passing graph.
- `valid_pos`, `valid_neg`, `test_pos`, `test_neg`: the fixed DT splits.
- `positions`: 500 groups of retained control positions, each of request size, in the retained message-passing domain for homogeneous runs.

For RGCN supply the entity ID vector as `x`, plus `full_mp_type`, `architecture`, `num_nodes`, `num_relations` and `relation_q90`. In the assets provide `dr`, `df_type`, `dr_type`, `dr_mp_type`, `incident_type`, `valid_type`, `test_type`, `retain_positive`, `retain_type` and `teacher_retain_probability`. Control positions index `dr` in the relational path. The main message graph includes reverse relations for RGCN and the documented backbone-specific edge ordering for homogeneous runs. Preserve the native arrays and the training-only threshold associated with the Original checkpoint. An external bundle and checkpoint can be supplied via the bundle and original flags.

## Metrics and evidence

DT uses held-out positives and negatives. Df treats requested edges as negatives and each group of retained edges as positives. AUC and average precision are computed per group and averaged. At each seed, J-AUC and J-AUP are the arithmetic means of the corresponding DT and Df metrics. Setting summaries use the mean and sample SD across seeds. DT in the native homogeneous evaluator applies the sigmoid to logits. The independent archived-score path uses a float64 sigmoid, which can resolve ties differently at floating-point precision.

The exact paper data under `results/paper/` include main performance, ablation, state growth, workload and convergence inputs, plus TeX table snapshots. Runtime is a logged measurement tied to the recorded hardware and timing boundaries. The results verifier regenerates the main summary. Supplementary CSVs and table fragments are archived with checksums. Score replay and checkpoint evaluation do not repeat formal training.

All 258 formal seed records are included. The release contains 258 matched residual checkpoints and 23 Original backbone states. Some archived residuals require a separately supplied Original checkpoint and formal bundle. Exact prepared bundles outside the three representative settings, full baseline execution, and full training across the matrix remain outside the verified replay coverage.
