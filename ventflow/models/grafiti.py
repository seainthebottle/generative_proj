"""GraFITi graph encoder (Yalavarthi et al., AAAI 2024, equations 3, 5–6 and 9–13)."""
from __future__ import annotations

import torch
from torch import nn

from .config import ModelConfig


def gather_nodes(nodes: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    return nodes.gather(1, ids.unsqueeze(-1).expand(-1, -1, nodes.shape[-1]))


class NeighborhoodAttention(nn.Module):
    """Multihead attention over incident edges, normalized separately for each node."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d = cfg.d_model
        self.heads = cfg.n_heads
        self.width = d // self.heads
        if self.width * self.heads != d:
            raise ValueError("GraFITi requires d_model divisible by n_heads")
        self.query = nn.Linear(d, d)
        self.keys_values = nn.Linear(2 * d, 2 * d)
        self.project = nn.Linear(d, d)
        self.norm1 = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, cfg.dim_ff), nn.GELU(), nn.Dropout(cfg.dropout),
                                nn.Linear(cfg.dim_ff, d))
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, nodes, neighbors, edges, ids, valid):
        B, N, D = nodes.shape
        q = gather_nodes(self.query(nodes), ids).reshape(B, -1, self.heads, self.width)
        k, v = self.keys_values(torch.cat((neighbors, edges), dim=-1)).chunk(2, dim=-1)
        k, v = (x.reshape(B, -1, self.heads, self.width) for x in (k, v))
        logits = (q * k).sum(-1) * self.width ** -0.5
        index = ids.unsqueeze(-1).expand_as(logits)
        valid = valid.unsqueeze(-1)
        logits = logits.masked_fill(~valid, float("-inf"))
        maxes = logits.new_full((B, N, self.heads), float("-inf"))
        maxes.scatter_reduce_(1, index, logits.detach(), reduce="amax")
        edge_max = maxes.gather(1, index).masked_fill(~valid, 0)
        weights = (logits - edge_max).exp()
        masses = weights.new_zeros(B, N, self.heads).scatter_add_(1, index, weights)
        weights = weights / masses.gather(1, index).clamp_min(torch.finfo(weights.dtype).tiny)
        messages = (self.drop(weights).unsqueeze(-1) * v).reshape(B, -1, D)
        pooled = nodes.new_zeros(B, N, D).scatter_add_(1, ids.unsqueeze(-1).expand_as(messages), messages)
        hidden = self.norm1(nodes + self.drop(self.project(pooled)))
        return self.norm2(hidden + self.drop(self.ff(hidden)))


class GraFITiLayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.channel_attention = NeighborhoodAttention(cfg)
        self.time_attention = NeighborhoodAttention(cfg)
        self.update_edge = nn.Linear(3 * cfg.d_model, cfg.d_model)
        self.activation = nn.GELU()

    def forward(self, channels, times, edges, channel_ids, time_ids, valid):
        edge_channels = gather_nodes(channels, channel_ids)
        edge_times = gather_nodes(times, time_ids)
        next_channels = self.channel_attention(channels, edge_times, edges, channel_ids, valid)
        next_times = self.time_attention(times, edge_channels, edges, time_ids, valid)
        edges = self.activation(edges + self.update_edge(torch.cat((edge_channels, edge_times, edges), dim=-1)))
        return next_channels, next_times, edges


class GraFITiEncoder(nn.Module):
    """Keep the query-edge embedding for the conditional NF or FM instead of a scalar head."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        if cfg.n_hist_feats < 1 or cfg.n_enc_layers < 1:
            raise ValueError("GraFITi requires measurement times and at least one graph layer")
        d = cfg.d_model
        channels = cfg.grafiti_query_channels or tuple(cfg.n_hist_vars + 1 + i for i in range(cfg.n_out_vars))
        if len(channels) != cfg.n_out_vars or min(channels) < 1 or max(channels) > cfg.n_hist_vars + cfg.n_out_vars:
            raise ValueError("invalid GraFITi query channel mapping")
        self.register_buffer("query_channels", torch.tensor(channels), persistent=False)
        self.channel = nn.Embedding(max(cfg.n_hist_vars, max(channels)) + 1, d)
        self.time = nn.Linear(1, d)
        self.edge = nn.Linear(2, d)
        self.delay = nn.Linear(cfg.n_hist_feats - 1, d, bias=False) if cfg.n_hist_feats > 1 else None
        self.static = nn.Linear(cfg.n_static, d) if cfg.n_static else None
        self.static_base = nn.Parameter(torch.zeros(d))
        self.categories = nn.ModuleList(nn.Embedding(c, d) for c in cfg.static_cat_cardinalities)
        self.strategy = nn.Embedding(cfg.n_strategies, d) if cfg.n_strategies else None
        self.strategy_null = nn.Parameter(torch.zeros(d)) if cfg.n_strategies and cfg.cfg_drop else None
        self.anchor = nn.Linear(3, d)
        self.layers = nn.ModuleList(GraFITiLayer(cfg) for _ in range(cfg.n_enc_layers))
        self.norm = nn.LayerNorm(d)
        self.horizon = cfg.horizon_hours

    def context(self, batch):
        context = self.static_base.expand(batch.batch_size, -1)
        if self.static is not None:
            context = context + self.static(batch.static)
        for i, embedding in enumerate(self.categories):
            context = context + embedding(batch.static_cat[:, i])
        if self.strategy is not None:
            unknown = batch.strategy < 0
            if self.strategy_null is None and unknown.any():
                raise ValueError("strategy-conditioned GraFITi requires a strategy")
            strategy = self.strategy(batch.strategy.clamp_min(0))
            if self.strategy_null is not None:
                strategy = torch.where(unknown.unsqueeze(-1), self.strategy_null, strategy)
            context = context + strategy
        return context

    @staticmethod
    def time_nodes(time, valid):
        ordered, permutation = time.masked_fill(~valid, float("inf")).sort(dim=1)
        positions = torch.arange(time.shape[1], device=time.device).expand_as(permutation)
        starts = torch.cat((torch.ones_like(valid[:, :1]), ordered[:, 1:] != ordered[:, :-1]), dim=1)
        sorted_ids = torch.where(starts, positions, 0).cummax(dim=1).values
        ids = torch.empty_like(permutation).scatter_(1, permutation, sorted_ids)
        return ordered.masked_fill(~ordered.isfinite(), 0), ids

    def graph(self, batch, query_time=None, query_var=None, query_mask=None):
        context = self.context(batch)
        channels = self.channel.weight.unsqueeze(0).expand(batch.batch_size, -1, -1) + context[:, None]
        history_time = -torch.expm1(batch.hist_feat[..., 0])
        history_edges = self.edge(torch.stack((batch.hist_value, batch.hist_mask.to(batch.hist_value.dtype)), dim=-1))
        if self.delay is not None:
            history_edges = history_edges + self.delay(batch.hist_feat[..., 1:])
        time, time_ids = self.time_nodes(history_time, batch.hist_mask)
        edges, variables, valid = history_edges, batch.hist_var, batch.hist_mask
        if query_time is not None:
            future_time, future_ids = self.time_nodes(query_time, query_mask)
            time_ids = torch.cat((time_ids, future_ids + time.shape[1]), dim=1)
            time = torch.cat((time, future_time), dim=1)
            variables = torch.cat((variables, self.query_channels[query_var]), dim=1)
            valid = torch.cat((valid, query_mask), dim=1)
            targets = self.edge(query_time.new_zeros((*query_time.shape, 2)))
            edges = torch.cat((edges, targets), dim=1)
        times = self.time((time / self.horizon).unsqueeze(-1)).sin()
        edges = edges.masked_fill(~valid.unsqueeze(-1), 0)
        for layer in self.layers:
            channels, times, edges = layer(channels, times, edges, variables, time_ids, valid)
        anchors = self.anchor(batch.anchor) + channels.index_select(1, self.query_channels)
        length = batch.hist_var.shape[1]
        memory = self.norm(torch.cat((context[:, None], anchors, edges[:, :length]), dim=1))
        prefix = batch.hist_mask.new_ones((batch.batch_size, 1 + anchors.shape[1]))
        memory_valid = torch.cat((prefix, batch.hist_mask), dim=1)
        return edges[:, length:], anchors, memory, memory_valid

    def encode_history(self, batch):
        _, _, memory, valid = self.graph(batch)
        return memory, valid

    def encode_condition(self, batch, time, variables, mask):
        edges, anchors, memory, valid = self.graph(batch, time, variables, mask)
        h = self.norm(edges + gather_nodes(anchors, variables))
        return h.masked_fill(~mask.unsqueeze(-1), 0), memory, valid
