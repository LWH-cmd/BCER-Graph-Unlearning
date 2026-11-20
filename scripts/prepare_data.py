"""Fetch an upstream dataset and verify its raw checksums."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bcer.datasets import prepare_dataset

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("Cora", "DBLP", "WN18RR"))
    parser.add_argument("--cache", type=Path, default=ROOT / ".cache/data")
    args = parser.parse_args()
    dataset = prepare_dataset(args.dataset, args.cache)
    print(f"{args.dataset}: verified upstream raw files in {dataset.raw_dir}")

if __name__ == "__main__":
    main()
