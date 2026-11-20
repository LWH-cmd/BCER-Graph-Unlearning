"""Resolve and fingerprint the upstream benchmark data."""
import hashlib
import json
from pathlib import Path

from torch_geometric.datasets import CitationFull, WordNet18RR
from torch_geometric.transforms import NormalizeFeatures

ROOT = Path(__file__).resolve().parents[1]

def prepare_dataset(name, cache):
    if name == "WN18RR":
        dataset = WordNet18RR(str(cache / "wn18rr"))
    else:
        dataset = CitationFull(str(cache / name), name, transform=NormalizeFeatures())
    entries = json.loads((ROOT / "manifests/raw_datasets.json").read_text(encoding="utf-8"))
    for entry in entries:
        if entry["dataset"] == name:
            path = Path(dataset.raw_dir) / entry["filename"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
                raise ValueError(f"Dataset source digest mismatch: {path.name}")
    return dataset
