# Comparator scope and attribution

The V26 main tables draw on the formal baseline records in `results/comparators/`. GNNDelete, SCGU, UtU, D2D and GradAscent are compared in both domains. INPO-S and GIF are homogeneous comparisons. Original and Retrain are references. GraphEditor uses a separate linear protocol. The method role file separates references, ranked methods and auxiliary controls.

For scholarly sources, see [baseline_references.bib](baseline_references.bib). The GNNDelete framework is available from its [upstream project](https://github.com/mims-harvard/GNNDelete). This archive includes the comparator data needed to regenerate the V26 main tables. Retraining third-party baselines requires their upstream implementations and the corresponding formal protocols. The included BCER runner has no third-party baseline dispatcher.

The inherited model and evaluation portions retain the upstream terms in [GNNDelete-MIT.txt](licenses/GNNDelete-MIT.txt).
