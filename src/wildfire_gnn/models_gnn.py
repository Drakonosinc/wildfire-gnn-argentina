"""Modular neural architectures for wildfire prediction: MLP, GCN, GraphSAGE, and GATv2 ablations."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _require_pyg():
    try:
        from torch_geometric.nn import GATv2Conv, GCNConv, SAGEConv
    except ImportError as exc:
        raise ImportError(
            "torch_geometric is required for graph neural network architectures. "
            "Run on Google Colab GPU or install torch_geometric."
        ) from exc
    return GATv2Conv, GCNConv, SAGEConv


class _NodeHead(nn.Module):
    """Shared classification head producing one raw logit per spatial cell."""

    def __init__(self, hidden_channels: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_channels, 32),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class WildfireMLP(nn.Module):
    """Residual MLP without graph message passing, matched in depth/width to GNNs."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 64,
        n_layers: int = 2,
        dropout: float = 0.115,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(in_channels, hidden_channels)
        self.input_norm = nn.LayerNorm(hidden_channels)
        self.layers = nn.ModuleList([nn.Linear(hidden_channels, hidden_channels) for _ in range(n_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_channels) for _ in range(n_layers)])
        self.dropout = nn.Dropout(dropout)
        self.head = _NodeHead(hidden_channels, dropout)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor | None = None,
        edge_attr: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del edge_index, edge_attr
        h = F.silu(self.input_norm(self.input_proj(x)))
        for layer, norm in zip(self.layers, self.norms):
            h = h + self.dropout(F.silu(norm(layer(h))))
        return self.head(h)


class WildfireGCN(nn.Module):
    """Homogeneous GCN baseline over spatial adjacency without edge attributes."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 64,
        n_layers: int = 2,
        dropout: float = 0.115,
    ) -> None:
        super().__init__()
        _, GCNConv, _ = _require_pyg()
        self.input_proj = nn.Linear(in_channels, hidden_channels)
        self.input_norm = nn.LayerNorm(hidden_channels)
        self.convs = nn.ModuleList([GCNConv(hidden_channels, hidden_channels) for _ in range(n_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_channels) for _ in range(n_layers)])
        self.dropout = nn.Dropout(dropout)
        self.head = _NodeHead(hidden_channels, dropout)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del edge_attr
        h = F.silu(self.input_norm(self.input_proj(x)))
        for conv, norm in zip(self.convs, self.norms):
            h = h + self.dropout(F.silu(norm(conv(h, edge_index))))
        return self.head(h)


class WildfireGraphSAGE(nn.Module):
    """Inductive GraphSAGE baseline aggregating self + mean neighbor representations."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 64,
        n_layers: int = 2,
        dropout: float = 0.115,
    ) -> None:
        super().__init__()
        _, _, SAGEConv = _require_pyg()
        self.input_proj = nn.Linear(in_channels, hidden_channels)
        self.input_norm = nn.LayerNorm(hidden_channels)
        self.convs = nn.ModuleList([SAGEConv(hidden_channels, hidden_channels) for _ in range(n_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_channels) for _ in range(n_layers)])
        self.dropout = nn.Dropout(dropout)
        self.head = _NodeHead(hidden_channels, dropout)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del edge_attr
        h = F.silu(self.input_norm(self.input_proj(x)))
        for conv, norm in zip(self.convs, self.norms):
            h = h + self.dropout(F.silu(norm(conv(h, edge_index))))
        return self.head(h)


class WildfireGATv2(nn.Module):
    """Edge-aware GATv2 matching TunableWildfireGATv2_OG with edge-ablation & attention hooks."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 64,
        heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.1147,
        edge_dim: int | None = 3,
    ) -> None:
        super().__init__()
        GATv2Conv, _, _ = _require_pyg()
        self.edge_dim = edge_dim
        self.input_proj = nn.Linear(in_channels, hidden_channels)
        self.input_norm = nn.LayerNorm(hidden_channels)
        self.convs = nn.ModuleList(
            [
                GATv2Conv(
                    hidden_channels,
                    hidden_channels,
                    heads=heads,
                    concat=False,
                    edge_dim=edge_dim,
                    dropout=dropout,
                    add_self_loops=False,
                    residual=True,
                )
                for _ in range(n_layers)
            ]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_channels) for _ in range(n_layers)])
        self.dropout = nn.Dropout(dropout)
        self.head = _NodeHead(hidden_channels, dropout)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor | None = None,
        return_attention: bool = False,
    ):
        h = F.silu(self.input_norm(self.input_proj(x)))
        ea = edge_attr if self.edge_dim is not None else None
        attn_tuple = None
        last_idx = len(self.convs) - 1
        for i, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            if return_attention and i == last_idx:
                h_out, attn_tuple = conv(h, edge_index, ea, return_attention_weights=True)
            else:
                h_out = conv(h, edge_index, ea)
            h = self.dropout(F.silu(norm(h_out)))
        logits = self.head(h)
        if return_attention:
            return logits, attn_tuple
        return logits


def build_neural_model(arch: str, in_channels: int, gnn_hp: dict) -> nn.Module:
    """Factory for neural baselines and GATv2 ablations."""
    hidden = int(gnn_hp["hidden_channels"])
    heads = int(gnn_hp["heads"])
    n_layers = int(gnn_hp["n_layers"])
    dropout = float(gnn_hp["dropout"])

    if arch == "mlp":
        return WildfireMLP(in_channels, hidden, n_layers, dropout)
    if arch == "gcn":
        return WildfireGCN(in_channels, hidden, n_layers, dropout)
    if arch == "graphsage":
        return WildfireGraphSAGE(in_channels, hidden, n_layers, dropout)
    if arch == "gatv2_full":
        return WildfireGATv2(in_channels, hidden, heads, n_layers, dropout, edge_dim=3)
    if arch == "gatv2_1layer":
        return WildfireGATv2(in_channels, hidden, heads, 1, dropout, edge_dim=3)
    if arch == "gatv2_nowind":
        return WildfireGATv2(in_channels, hidden, heads, n_layers, dropout, edge_dim=2)
    if arch in ("gatv2_dist_only", "gatv2_elev_only"):
        return WildfireGATv2(in_channels, hidden, heads, n_layers, dropout, edge_dim=1)
    if arch == "gatv2_noedge_attr":
        return WildfireGATv2(in_channels, hidden, heads, n_layers, dropout, edge_dim=None)
    raise ValueError(f"Unknown neural architecture: {arch}")
