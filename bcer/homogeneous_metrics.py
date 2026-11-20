import hashlib
import json
import math

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

def tensor_hash(value: torch.Tensor) -> str:
    tensor = value.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(tensor.dtype).encode("utf-8"))
    digest.update(json.dumps(list(tensor.shape), separators=(",", ":")).encode("ascii"))
    digest.update(tensor.numpy().tobytes(order="C"))
    return digest.hexdigest()


def independent_metrics_from_raw(
    deleted: torch.Tensor,
    controls: torch.Tensor,
    dt_pos: torch.Tensor,
    dt_neg: torch.Tensor,
) -> dict[str, float]:
    deleted_np = deleted.detach().cpu().numpy().astype(np.float64, copy=False).reshape(-1)
    controls_np = controls.detach().cpu().numpy().astype(np.float64, copy=False)
    pos_np = dt_pos.detach().cpu().numpy().astype(np.float64, copy=False).reshape(-1)
    neg_np = dt_neg.detach().cpu().numpy().astype(np.float64, copy=False).reshape(-1)
    probabilities = 1.0 / (1.0 + np.exp(-np.concatenate([pos_np, neg_np])))
    labels = np.concatenate([np.ones(pos_np.size, dtype=np.int64), np.zeros(neg_np.size, dtype=np.int64)])
    dt_auc = float(roc_auc_score(labels, probabilities))
    dt_aup = float(average_precision_score(labels, probabilities))
    df_labels = np.concatenate([np.zeros(deleted_np.size, dtype=np.int64), np.ones(deleted_np.size, dtype=np.int64)])
    aucs: list[float] = []
    aups: list[float] = []
    for group in controls_np:
        values = np.concatenate([deleted_np, group])
        aucs.append(float(roc_auc_score(df_labels, values)))
        aups.append(float(average_precision_score(df_labels, values)))
    result = {
        "DT_AUC": dt_auc,
        "Df_AUC": float(np.mean(aucs)),
        "J_AUC": (dt_auc + float(np.mean(aucs))) / 2.0,
        "DT_AUP": dt_aup,
        "Df_AUP": float(np.mean(aups)),
        "J_AUP": (dt_aup + float(np.mean(aups))) / 2.0,
    }
    if not all(math.isfinite(value) for value in result.values()):
        raise RuntimeError(f"non-finite independent metrics: {result}")
    return result
