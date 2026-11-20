from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

def decode_chunks(model: Any, z: torch.Tensor, edges: torch.Tensor, relations: torch.Tensor) -> torch.Tensor:
    values = []
    for start in range(0, edges.size(1), 250_000):
        stop = min(start + 250_000, edges.size(1))
        values.append(model.decode(z, edges[:, start:stop].to(z.device), relations[start:stop].to(z.device)).detach().cpu())
    return torch.cat(values)


@torch.no_grad()
def evaluate_fn(model: Any, is_operator: bool, x: torch.Tensor, assets: dict[str, Any], stage: str, gates: SupportGateBundle) -> dict[str, float]:
    model.eval()
    edge, edge_type = assets["dr_mp"].to(x.device), assets["dr_mp_type"].to(x.device)
    z = model(x, edge, edge_type, gates) if is_operator else model(x, edge, edge_type)
    pos, neg, relation = (assets[f"{stage}_{name}"].to(x.device) for name in ("pos", "neg", "type"))
    pos_logits = model.decode(z, pos, relation)
    neg_logits = model.decode(z, neg, relation)
    logits = torch.cat((pos_logits, neg_logits)).cpu().numpy()
    labels = np.concatenate((np.ones(pos_logits.numel()), np.zeros(neg_logits.numel())))
    df_logits = decode_chunks(model, z, assets["df"], assets["df_type"])
    positions = assets["df_retained_group_positions"]
    retained_edges = assets["dr"][:, positions.reshape(-1)]
    retained_type = assets["dr_type"][positions.reshape(-1)]
    retained_logits = decode_chunks(model, z, retained_edges, retained_type).reshape(positions.shape)
    df_values = df_logits.numpy()
    df_labels = np.concatenate((np.zeros(df_logits.numel()), np.ones(df_logits.numel())))
    aucs, aups = [], []
    for group in retained_logits:
        values = np.concatenate((df_values, group.numpy()))
        aucs.append(roc_auc_score(df_labels, values))
        aups.append(average_precision_score(df_labels, values))
    retain_logits = model.decode(z, assets["retain_positive"].to(x.device), assets["retain_type"].to(x.device))
    retain_mse = float(F.mse_loss(torch.sigmoid(retain_logits), assets["teacher_retain_probability"].to(x.device)))
    candidate_edges = torch.cat((pos, neg), dim=1)
    candidate_type = torch.cat((relation, relation))
    original_logits = model.decode(assets["teacher_h2"].to(x.device), candidate_edges, candidate_type)
    prediction_drift = float((torch.sigmoid(torch.cat((pos_logits, neg_logits))) - torch.sigmoid(original_logits)).abs().mean())
    result = {
        "dt_auc": float(roc_auc_score(labels, logits)), "dt_aup": float(average_precision_score(labels, logits)),
        "df_auc": float(np.mean(aucs)), "df_aup": float(np.mean(aups)),
        "retain_mse": retain_mse, "prediction_drift": prediction_drift,
    }
    if not all(math.isfinite(value) for value in result.values()):
        raise RuntimeError("non-finite evaluation")
    return result
