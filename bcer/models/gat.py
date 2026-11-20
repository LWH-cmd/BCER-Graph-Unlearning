"""Frozen COMMON-GAT-v1 backbone and decoder.

This module is architecture infrastructure only. It contains no data loading,
training loop, evaluation loop, checkpoint selection, or runtime benchmark.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv


COMMON_GAT_VERSION = "COMMON-GAT-v1"
HIDDEN_DIM = 128
OUTPUT_DIM = 64
HEADS_LAYER1 = 1
HEADS_LAYER2 = 1
CONCAT_LAYER1 = True
CONCAT_LAYER2 = True
NEGATIVE_SLOPE = 0.2
FEATURE_DROPOUT = 0.0
ATTENTION_DROPOUT = 0.0


@dataclass(frozen=True)
class GATRepresentations:
    """Exact frozen representation semantics for one forward pass."""

    h0: torch.Tensor
    h1: torch.Tensor
    h1_activated: torch.Tensor
    h2: torch.Tensor


class DotProductDecoder(nn.Module):
    """Parameter-free frozen link-prediction decoder."""

    def forward(self, z: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        if z.dim() != 2:
            raise ValueError(f"z must have shape [N,D], got {tuple(z.shape)}")
        if edge_index.dim() != 2 or edge_index.size(0) != 2:
            raise ValueError("edge_index must have shape [2,E]")
        if edge_index.dtype != torch.long:
            raise TypeError("edge_index must use torch.long")
        if edge_index.device != z.device:
            raise TypeError("edge_index and z must be on the same device")
        return (z[edge_index[0]] * z[edge_index[1]]).sum(dim=-1)


class CommonGAT(nn.Module):
    """Two-layer single-head Common GAT shared by every Phase 3 GAT arm."""

    architecture_version = COMMON_GAT_VERSION
    hidden_dim = HIDDEN_DIM
    output_dim = OUTPUT_DIM

    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        if self.input_dim <= 0:
            raise ValueError("input_dim must be positive")
        self.conv1 = GATConv(
            self.input_dim,
            HIDDEN_DIM,
            heads=HEADS_LAYER1,
            concat=CONCAT_LAYER1,
            negative_slope=NEGATIVE_SLOPE,
            dropout=ATTENTION_DROPOUT,
            add_self_loops=True,
            bias=True,
        )
        self.conv2 = GATConv(
            HIDDEN_DIM,
            OUTPUT_DIM,
            heads=HEADS_LAYER2,
            concat=CONCAT_LAYER2,
            negative_slope=NEGATIVE_SLOPE,
            dropout=ATTENTION_DROPOUT,
            add_self_loops=True,
            bias=True,
        )
        self.decoder = DotProductDecoder()

    @staticmethod
    def _validate_inputs(x: torch.Tensor, edge_index: torch.Tensor, input_dim: int) -> None:
        if x.dim() != 2 or x.size(1) != input_dim:
            raise ValueError(f"x must have shape [N,{input_dim}], got {tuple(x.shape)}")
        if not x.is_floating_point():
            raise TypeError("x must use a floating dtype")
        if edge_index.dim() != 2 or edge_index.size(0) != 2:
            raise ValueError("edge_index must have shape [2,E]")
        if edge_index.dtype != torch.long:
            raise TypeError("edge_index must use torch.long")
        if edge_index.device != x.device:
            raise TypeError("x and edge_index must be on the same device")

    def representations(self, x: torch.Tensor, edge_index: torch.Tensor) -> GATRepresentations:
        self._validate_inputs(x, edge_index, self.input_dim)
        h0 = x
        h1 = self.conv1(h0, edge_index)
        h1_activated = F.relu(h1)
        h2 = self.conv2(h1_activated, edge_index)
        return GATRepresentations(h0=h0, h1=h1, h1_activated=h1_activated, h2=h2)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        *,
        return_representations: bool = False,
    ) -> torch.Tensor | GATRepresentations:
        representations = self.representations(x, edge_index)
        return representations if return_representations else representations.h2

    def decode(
        self,
        z: torch.Tensor,
        positive_edge_index: torch.Tensor,
        negative_edge_index: torch.Tensor | None = None,
    ) -> torch.Tensor:
        edge_index = positive_edge_index
        if negative_edge_index is not None:
            edge_index = torch.cat((positive_edge_index, negative_edge_index), dim=1)
        return self.decoder(z, edge_index)

    def freeze(self) -> None:
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        self.eval()

    def parameter_names(self) -> tuple[str, ...]:
        return tuple(name for name, _ in self.named_parameters())

    def attention_parameter_names(self) -> tuple[str, ...]:
        tokens = ("att_src", "att_dst", "att_edge", "lin", "lin_src", "lin_dst", "res")
        return tuple(name for name, _ in self.named_parameters() if any(token in name for token in tokens))

    def total_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def trainable_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)


def build_common_gat(
    input_dim: int,
    *,
    seed: int,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    freeze: bool = False,
) -> CommonGAT:
    """Build deterministically without perturbing the caller's CPU/CUDA RNG state."""

    resolved_device = torch.device(device)
    cuda_devices: Iterable[int] = ()
    if resolved_device.type == "cuda":
        index = resolved_device.index
        cuda_devices = (torch.cuda.current_device() if index is None else index,)
    with torch.random.fork_rng(devices=list(cuda_devices), enabled=True):
        torch.manual_seed(int(seed))
        if resolved_device.type == "cuda":
            torch.cuda.manual_seed(int(seed))
        model = CommonGAT(input_dim).to(device=resolved_device, dtype=dtype)
    if freeze:
        model.freeze()
    return model
