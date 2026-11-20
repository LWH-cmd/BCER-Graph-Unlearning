from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

def decode_output_bundle(
    model,
    z: torch.Tensor,
    *,
    positive: torch.Tensor,
    negative: torch.Tensor,
    directed_df: torch.Tensor,
) -> torch.Tensor:
    return torch.cat(
        [
            model.decode(z, positive),
            model.decode(z, negative),
            model.decode(z, directed_df),
        ]
    )


@torch.no_grad()
def evaluate_dt_only(
    model,
    z: torch.Tensor,
    *,
    positive: torch.Tensor,
    negative: torch.Tensor,
) -> dict[str, float]:
    positive_logits = model.decode(z, positive)
    negative_logits = model.decode(z, negative)
    logits = torch.cat([positive_logits, negative_logits])
    labels = torch.cat(
        [torch.ones_like(positive_logits), torch.zeros_like(negative_logits)]
    )
    probabilities = torch.sigmoid(logits).cpu().numpy()
    labels_numpy = labels.cpu().numpy()
    values = {
        "loss": float(F.binary_cross_entropy_with_logits(logits, labels)),
        "dt_auc": float(roc_auc_score(labels_numpy, probabilities)),
        "dt_aup": float(average_precision_score(labels_numpy, probabilities)),
    }
    if not all(math.isfinite(value) for value in values.values()):
        raise RuntimeError("DT evaluation produced NaN/Inf")
    return values


@torch.no_grad()
def evaluate_full(
    *,
    model,
    z: torch.Tensor,
    graph: Mapping[str, Any],
    evaluation_bundle,
    split: str,
    original_model: GCN | None = None,
    original_z: torch.Tensor | None = None,
    retrain_model: GCN | None = None,
    retrain_z: torch.Tensor | None = None,
) -> dict[str, float]:
    device = z.device
    if split == "validation":
        positive = evaluation_bundle.validation_pos.to(device)
        negative = evaluation_bundle.validation_neg.to(device)
        loss_name = "validation_loss"
    elif split == "test":
        positive = evaluation_bundle.test_pos.to(device)
        negative = evaluation_bundle.test_neg.to(device)
        loss_name = "test_loss"
    else:
        raise ValueError("split must be validation or test")
    directed_df = graph["df_edges"].to(device)
    dt = evaluate_dt_only(
        model, z, positive=positive, negative=negative
    )
    df_logits = model.decode(z, directed_df).detach().cpu()
    positions = evaluation_bundle.df_retained_group_positions
    flat_edges = graph["domains"].dr_mp_edge_index[
        :, positions.reshape(-1)
    ].to(device)
    retained_logits = (
        model.decode(z, flat_edges).detach().cpu().reshape(positions.shape)
    )
    group_labels = np.concatenate(
        [
            np.zeros(df_logits.numel(), dtype=np.int64),
            np.ones(df_logits.numel(), dtype=np.int64),
        ]
    )
    df_values = df_logits.numpy()
    df_auc_values = []
    df_aup_values = []
    for group in retained_logits:
        values = np.concatenate([df_values, group.numpy()])
        df_auc_values.append(roc_auc_score(group_labels, values))
        df_aup_values.append(average_precision_score(group_labels, values))
    result = {
        loss_name: dt["loss"],
        "dt_auc": dt["dt_auc"],
        "dt_aup": dt["dt_aup"],
        "df_auc": float(np.mean(df_auc_values)),
        "df_aup": float(np.mean(df_aup_values)),
        "df_logit_mean": float(df_logits.mean()),
        "df_logit_std": float(df_logits.std(unbiased=False)),
        "dr_control_logit_mean": float(retained_logits.mean()),
        "dr_control_logit_std": float(
            retained_logits.std(unbiased=False)
        ),
    }
    if original_model is not None and original_z is not None:
        original_retained = (
            original_model.decode(original_z, flat_edges)
            .detach()
            .cpu()
            .reshape(positions.shape)
        )
        probability_difference = (
            torch.sigmoid(retained_logits)
            - torch.sigmoid(original_retained)
        )
        result["retain_probability_mse"] = float(
            probability_difference.pow(2).mean()
        )
        result["retain_probability_abs_drift_mean"] = float(
            probability_difference.abs().mean()
        )
        original_df = original_model.decode(
            original_z, directed_df
        ).detach().cpu()
        result["df_logit_l1_to_original_mean"] = float(
            (df_logits - original_df).abs().mean()
        )
        output = decode_output_bundle(
            model,
            z,
            positive=positive,
            negative=negative,
            directed_df=directed_df,
        )
        original_output = decode_output_bundle(
            original_model,
            original_z,
            positive=positive,
            negative=negative,
            directed_df=directed_df,
        )
        result["output_logit_l1_to_original_mean"] = float(
            (output - original_output).abs().mean()
        )
    if retrain_model is not None and retrain_z is not None:
        retrain_df = retrain_model.decode(
            retrain_z, directed_df
        ).detach().cpu()
        result["df_logit_l1_to_retrain_mean"] = float(
            (df_logits - retrain_df).abs().mean()
        )
        output = decode_output_bundle(
            model,
            z,
            positive=positive,
            negative=negative,
            directed_df=directed_df,
        )
        retrain_output = decode_output_bundle(
            retrain_model,
            retrain_z,
            positive=positive,
            negative=negative,
            directed_df=directed_df,
        )
        result["output_logit_l1_to_retrain_mean"] = float(
            (output - retrain_output).abs().mean()
        )
    if not all(math.isfinite(float(value)) for value in result.values()):
        raise RuntimeError(f"{split} full evaluation produced NaN/Inf")
    return result
