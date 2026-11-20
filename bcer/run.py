"""Run BCER on a prepared, protocol-bound tensor bundle."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch_geometric.seed import seed_everything

from .homogeneous_evaluator import evaluate_full
from .homogeneous_metrics import tensor_hash
from .datasets import prepare_dataset
from .relational_evaluator import evaluate_fn
from .relational import loss_terms as relational_loss
from .models.gat import build_common_gat
from .models.gcn import GCN
from .models.rgcn import RGCN
from ._homogeneous_loss import objective

ROOT = Path(__file__).resolve().parents[1]

def make_model(backbone, bundle, seed, device):
    if backbone == "RGCN":
        args = SimpleNamespace(**bundle["architecture"])
        return RGCN(args, bundle["num_nodes"], bundle["num_relations"]).to(device)
    if backbone == "GAT":
        return build_common_gat(bundle["x"].size(1), seed=seed, device=device)
    args = SimpleNamespace(in_dim=bundle["x"].size(1), hidden_dim=128, out_dim=64)
    return GCN(args, input_mode="feature_matrix", expected_layer_dims=(128, 64)).to(device)

def load_model(backbone, bundle, seed, device, checkpoint):
    model = make_model(backbone, bundle, seed, device)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = payload.get("model_state", payload.get("state_dict", payload))
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False)

class FixedEmbedding:
    def __init__(self, model, embedding):
        self.decode = model.decode
        self.embedding = embedding

    def eval(self):
        return self

    def __call__(self, *_):
        return self.embedding

def metric_names(raw):
    result = {name: raw[name.lower()] for name in ("DT_AUC", "Df_AUC", "DT_AUP", "Df_AUP")}
    for metric in ("AUC", "AUP"):
        result[f"J_{metric}"] = (result[f"DT_{metric}"] + result[f"Df_{metric}"]) / 2.0
    return result

def prepare(model, variant, bundle, device):
    a = bundle["assets"]
    relational = variant == "MR"
    endpoint = a["endpoints"].long().to(device)
    if not torch.equal(endpoint.cpu(), torch.unique(a["df"].reshape(-1).cpu(), sorted=True)):
        raise ValueError("Expected one residual per sorted unique requested endpoint")
    if a["positions"].shape != (500, a["df"].size(1)):
        raise ValueError("Expected 500 retained-control groups of request size")
    x = bundle["x"].to(device)
    full_mp = bundle["full_mp"].to(device)
    retained_mp = a["dr_mp"].to(device)
    incident = a["incident"].to(device)
    with torch.no_grad():
        if relational:
            z_original = model(x, full_mp, bundle["full_mp_type"].to(device))
            z_retained = model(x, retained_mp, a["dr_mp_type"].to(device))
            targets = model.decode(z_original, incident, a["incident_type"].to(device))
        else:
            z_original = model(x, full_mp)
            z_retained = model(x, retained_mp)
            targets = model.decode(z_original, incident)
    if relational:
        thresholds = bundle["relation_q90"]
        def loss(delta):
            return relational_loss(model, z_retained, delta, a, variant, thresholds, 0.0, targets, device)

        def evaluate(z, split):
            b = dict(a, teacher_h2=z_original, df_retained_group_positions=a["positions"])
            return evaluate_fn(FixedEmbedding(model, z), False, x, b, split, None)
    else:
        tau = torch.as_tensor(bundle.get("q90", 0.0), dtype=z_retained.dtype, device=device)
        _, loss = objective(z_retained, endpoint, model, a["df"].to(device), variant, tau, incident, targets)
        graph = {"df_edges": a["df"], "domains": SimpleNamespace(dr_mp_edge_index=a["dr_mp"])}
        evaluation = SimpleNamespace(
            validation_pos=a["valid_pos"], validation_neg=a["valid_neg"],
            test_pos=a["test_pos"], test_neg=a["test_neg"], df_retained_group_positions=a["positions"],
        )
        def evaluate(z, split):
            return evaluate_full(model=model, z=z, graph=graph, evaluation_bundle=evaluation,
                                 split="validation" if split == "valid" else split,
                                 original_model=model, original_z=z_original)
    return z_retained, endpoint, loss, evaluate

def optimize(variant, seed, retained, endpoint, loss, evaluate, updates, cadence):
    seed_everything(seed)
    delta = torch.nn.Parameter(retained.new_zeros((endpoint.numel(), retained.size(1))))
    optimizer = torch.optim.Adam([delta], lr=3e-4, weight_decay=0.0)
    best = None
    trace = []
    for step in range(1, updates + 1):
        optimizer.zero_grad(set_to_none=True)
        terms = loss(delta)
        if not all(torch.isfinite(v).all() for v in terms.values()):
            raise RuntimeError(f"{variant}: nonfinite loss at update {step}")
        terms["total"].backward()
        if delta.grad is None or not torch.isfinite(delta.grad).all():
            raise RuntimeError(f"{variant}: missing or nonfinite gradient at update {step}")
        optimizer.step()
        if step % cadence == 0:
            with torch.no_grad():
                metrics = metric_names(evaluate(retained.index_add(0, endpoint, delta), "valid"))
            event = {"step": step, **metrics}
            trace.append(event)
            score = metrics["DT_AUC"] + metrics["Df_AUC"]
            if best is None or score > best[0]:
                best = (score, step, delta.detach().clone())
    if best is None:
        raise ValueError("No validation checkpoint")
    return best[1], best[2], trace

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", type=Path, help="Default: the prepared asset linked in the cell manifest")
    p.add_argument("--original", type=Path, help="Default: the Original checkpoint linked in the cell manifest")
    p.add_argument("--cache", type=Path, default=ROOT / ".cache/data")
    p.add_argument("--cell", required=True, help="Key in manifests/experiments.json")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--selected", action="store_true", help="Score the archived selected residual instead of optimizing")
    args = p.parse_args()
    configs = json.loads((ROOT / "configs/main.json").read_text(encoding="utf-8-sig"))
    entry = json.loads((ROOT / "manifests/experiments.json").read_text(encoding="utf-8"))[args.cell]
    variant = entry["method"].removeprefix("BCER-")
    protocol = configs[variant]
    bundle_path = args.bundle or (ROOT / entry["prepared"] if "prepared" in entry else None)
    original_path = args.original or (ROOT / entry["original"] if "original" in entry else None)
    if bundle_path is None or original_path is None:
        p.error("This cell requires its formal --bundle and --original")
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=True)
    if args.bundle and bundle.get("cell") != args.cell:
        p.error("A supplied bundle must identify the requested manifest cell")
    if "x" not in bundle:
        data = prepare_dataset(entry["dataset"].upper() if entry["dataset"] == "dblp" else "Cora", args.cache)[0]
        if tensor_hash(data.x) != bundle["feature_sha256"]:
            p.error("Prepared input feature fingerprint differs from the upstream data")
        bundle["x"] = data.x
    if variant == "M" and "q90" not in bundle:
        p.error("BCER-M requires the frozen training-only Q90 threshold")
    device = torch.device(args.device)
    model = load_model(entry["backbone"], bundle, entry["seed"], device, original_path)
    retained, endpoints, loss, evaluate = prepare(model, variant, bundle, device)
    if args.selected:
        if "delta.pt" not in entry:
            p.error("No score-bound checkpoint for this cell")
        delta = torch.load(ROOT / entry["delta.pt"], map_location=device, weights_only=True)
        saved = torch.load(ROOT / entry["endpoints.pt"], map_location=device, weights_only=True)
        if not torch.equal(saved, endpoints) or delta.shape != (endpoints.numel(), retained.size(1)):
            p.error("Archived residual and bundle endpoint order or dimensions differ")
        step, trace = entry["selected_step"], []
    else:
        step, delta, trace = optimize(variant, entry["seed"], retained, endpoints, loss, evaluate,
                                      protocol["updates"], protocol["validation_every"])
    with torch.no_grad():
        test = metric_names(evaluate(retained.index_add(0, endpoints, delta), "test"))
    args.output.mkdir(parents=True, exist_ok=False)
    torch.save(delta.cpu(), args.output / "selected_delta.pt")
    (args.output / "metrics.json").write_text(json.dumps({"selected_step": step, "test": test, "validation": trace}, indent=2) + "\n", encoding="utf-8")

if __name__ == "__main__":
    main()
