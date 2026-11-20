"""Verify source digests and regenerate the V26 main-performance data from seed rows."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean, stdev

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("AUC", "AUP")

def rows(path):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

def key(dataset, model, location, ratio, method):
    return (dataset.lower().replace("wordnet18rr", "wn18rr"), model.upper(),
            location.lower(), float(ratio.rstrip("%")), method)

def verify():
    manifest = json.loads((ROOT / "manifests/source_files.json").read_text(encoding="utf-8"))
    for name, record in manifest.items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != record["sha256"]:
            raise ValueError(f"Source digest mismatch: {name}")
    paths = (
        "formal_hub/BCER_HOMO_SEED_LEVEL.csv", "formal_hub/BCER_RGCN_SEED_LEVEL.csv",
        "comparators/HOMO_ALL_METHODS_SEED_LEVEL.csv", "comparators/CURRENT_RGCN_BASELINES.csv",
    )
    groups = defaultdict(dict)
    for path in paths:
        for row in rows("results/" + path):
            setting = key(*(row[k] for k in ("Dataset", "Backbone", "DeletionType", "Ratio", "Method")))
            values = []
            for m in METRICS:
                v = (float(row[f"DT_{m}"]) + float(row[f"Df_{m}"])) / 2
                if abs(v - float(row[f"J_{m}"])) > 1e-10:
                    raise ValueError(f"Inconsistent J at {setting}, seed {row['Seed']}")
                values.append(v)
            seed = int(row["Seed"])
            if seed in groups[setting] and any(abs(a - b) > 1e-10 for a, b in zip(values, groups[setting][seed])):
                raise ValueError(f"Conflicting seed records at {setting}, seed {seed}")
            groups[setting][seed] = values
    regenerated = []
    for row in rows("results/paper/data/main_performance.csv"):
        setting = key(*(row[k] for k in ("dataset", "model", "location", "ratio", "method")))
        vals = [v[METRICS.index(row["metric"].removeprefix("J_"))] for v in groups[setting].values()]
        expected_n = 3 if setting[1] == "RGCN" else 5
        if len(vals) != expected_n:
            raise ValueError(f"{setting}: expected {expected_n} seeds, found {len(vals)}")
        mean, sd = fmean(vals), stdev(vals)
        if max(abs(mean - float(row["mean"])), abs(sd - float(row["sd"]))) > 1e-10:
            raise ValueError(f"V26 summary mismatch: {setting}/{row['metric']}")
        regenerated.append(dict(row, mean=mean, sd=sd))
    print(f"Verified {len(manifest)} source files and regenerated {len(regenerated)} V26 summary rows.")
    return regenerated

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optional path for regenerated main performance CSV")
    args = parser.parse_args()
    data = verify()
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)

if __name__ == "__main__":
    main()
