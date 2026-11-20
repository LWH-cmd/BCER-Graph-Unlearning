"""Recompute metrics from the archived test logits, without model training."""
import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bcer.homogeneous_metrics import independent_metrics_from_raw
from bcer.relational import metrics_from_raw

def main():
    records = json.loads((ROOT / "manifests/experiments.json").read_text(encoding="utf-8"))
    replayable = {key: entry for key, entry in records.items() if "score_vectors" in entry}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell", choices=replayable)
    args = parser.parse_args()
    for cell, entry in replayable.items():
        if args.cell and args.cell != cell:
            continue
        raw = {key: torch.load(ROOT / path, weights_only=True, map_location="cpu")
               for key, path in entry["score_vectors"].items()}
        if entry["backbone"] == "RGCN":
            result = metrics_from_raw(raw)
        else:
            result = independent_metrics_from_raw(raw["deleted"], raw["retained_control"], raw["dt_pos"], raw["dt_neg"])
        error = max(abs(result[k] - v) for k, v in entry["metrics"].items())
        if error > 1e-6:
            raise RuntimeError(f"{cell}: score replay differs from the formal record by {error}")
        print(json.dumps({"cell": cell, "metrics": result, "max_abs_error_vs_formal": error}))

if __name__ == "__main__":
    main()
