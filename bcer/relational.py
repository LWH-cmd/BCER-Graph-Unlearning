from typing import Any, Mapping

import numpy as np
import torch
from torch import nn

LAMBDA_RETAIN = 1.0
LAMBDA_ENERGY = 0.2

def metrics_from_raw(raw: Mapping[str, torch.Tensor]) -> dict[str, float]:
    from sklearn.metrics import average_precision_score, roc_auc_score

    pos = raw["dt_pos"].detach().cpu().numpy()
    neg = raw["dt_neg"].detach().cpu().numpy()
    dt_scores = np.concatenate((pos, neg))
    dt_labels = np.concatenate((np.ones(pos.size, dtype=np.int64), np.zeros(neg.size, dtype=np.int64)))
    df = raw["deleted"].detach().cpu().numpy()
    controls = raw["retained_control"].detach().cpu().numpy()
    df_labels = np.concatenate((np.zeros(df.size, dtype=np.int64), np.ones(df.size, dtype=np.int64)))
    aucs, aups = [], []
    for group in controls:
        scores = np.concatenate((df, group))
        aucs.append(roc_auc_score(df_labels, scores))
        aups.append(average_precision_score(df_labels, scores))
    result = {
        "DT_AUC": float(roc_auc_score(dt_labels, dt_scores)),
        "Df_AUC": float(np.mean(aucs)),
        "DT_AUP": float(average_precision_score(dt_labels, dt_scores)),
        "Df_AUP": float(np.mean(aups)),
    }
    result["J_AUC"] = (result["DT_AUC"] + result["Df_AUC"]) / 2.0
    result["J_AUP"] = (result["DT_AUP"] + result["Df_AUP"]) / 2.0
    return result


def loss_terms(
    model: nn.Module,
    z_retained: torch.Tensor,
    delta: torch.Tensor,
    assets: Mapping[str, Any],
    variant: str,
    thresholds: torch.Tensor,
    global_q90: float,
    target_retain: torch.Tensor,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    endpoint = assets["endpoints"].to(device)
    z = z_retained.index_add(0, endpoint, delta)
    deleted = model.decode(z, assets["df"].to(device), assets["df_type"].to(device))
    if variant == "Z":
        forget = deleted.pow(2).mean()
        name = "L_Z"
    elif variant == "M-Global":
        forget = torch.relu(deleted - torch.tensor(global_q90, dtype=z.dtype, device=device)).pow(2).mean()
        name = "L_M-Global"
    elif variant == "MR":
        tau = thresholds.to(device)[assets["df_type"].to(device)]
        forget = torch.relu(deleted - tau).pow(2).mean()
        name = "L_MR"
    else:
        raise ValueError(variant)
    incident = model.decode(z, assets["incident"].to(device), assets["incident_type"].to(device))
    retain = (incident - target_retain).pow(2).mean()
    energy = delta.pow(2).sum(dim=1).mean()
    return {
        name: forget,
        "L_retain": retain,
        "L_energy": energy,
        "total": forget + LAMBDA_RETAIN * retain + LAMBDA_ENERGY * energy,
    }
