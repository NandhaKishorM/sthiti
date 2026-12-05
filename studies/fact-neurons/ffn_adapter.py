"""The feed-forward units of any decoder model behind one interface: dense MLPs and mixture-of-experts layers.

A knowledge write needs units that can fire on one name and nowhere else; in a standard checkpoint only
feed-forward units can do that. Every family has them, under different names and layouts:
  dense   gate/up/down (Llama, Qwen, Mistral, Gemma), w1/w3/w2 (LFM2), fc1/fc2 with a bias (GPT-2, Phi)
  experts a router plus fused expert tensors: gate_up_proj [E, 2f, d] (first half gate, second half up) and
          down_proj [E, d, f] (Qwen3-MoE, OLMoE, LFM2-MoE in transformers 5); each expert's output is scaled by
          its routing weight
Two ways to place a fact's units:
  recycle overwrite the units that contribute least on ordinary text: no shape changes, so any loader, GGUF
          converter and quantiser takes the checkpoint as it is (the universal path, and the only sane one for
          MoE, where growing would pad every expert)
  grow    add units (dense only): nothing is overwritten, but every layer must be padded to keep one width
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

FFN_NAMES = ("mlp", "feed_forward", "ffn", "block_sparse_moe")
DENSE_TRIPLES = (("gate_proj", "up_proj", "down_proj"), ("w1", "w3", "w2"))


def find_ffn(layer: nn.Module) -> nn.Module:
    for name in FFN_NAMES:
        if hasattr(layer, name):
            return getattr(layer, name)
    raise ValueError("no feed-forward module in %s" % type(layer).__name__)


class DenseBank:
    kind = "dense"

    def __init__(self, ffn: nn.Module):
        self.ffn = ffn
        for g, u, d in DENSE_TRIPLES:
            if hasattr(ffn, g) and hasattr(ffn, d):
                self.names = (g, u, d)
                break
        else:
            raise ValueError("unknown dense MLP layout: %s" % [n for n, _ in ffn.named_children()])

    @property
    def gate(self):
        return getattr(self.ffn, self.names[0])

    @property
    def up(self):
        return getattr(self.ffn, self.names[1])

    @property
    def down(self):
        return getattr(self.ffn, self.names[2])

    @property
    def width(self) -> int:
        return self.gate.out_features

    @torch.no_grad()
    def contribution(self, x: torch.Tensor) -> torch.Tensor:
        """Mean |output| each unit writes over the tokens x (N x d): how much it is used."""
        out = torch.zeros(self.width, device=x.device)
        dn = self.down.weight.float().norm(dim=0)
        for i in range(0, x.shape[0], 2048):
            xb = x[i:i + 2048].to(self.gate.weight.dtype)
            h = F.silu(self.gate(xb).float()) * self.up(xb).float()
            out += h.abs().sum(0)
        return out / x.shape[0] * dn

    @torch.no_grad()
    def write(self, idx: torch.Tensor, gate_rows, up_rows, down_cols) -> None:
        self.gate.weight[idx] = gate_rows.to(self.gate.weight.dtype)
        self.up.weight[idx] = up_rows.to(self.up.weight.dtype)
        self.down.weight[:, idx] = down_cols.to(self.down.weight.dtype)

    def grow(self, K: int) -> torch.Tensor:
        """Add K units (zeros); returns their indices."""
        g, u, d = self.gate, self.up, self.down
        new = {}
        for name, old in ((self.names[0], g), (self.names[1], u)):
            lin = nn.Linear(old.in_features, old.out_features + K, bias=old.bias is not None,
                            device=old.weight.device, dtype=old.weight.dtype)
            with torch.no_grad():
                lin.weight.zero_()
                lin.weight[:old.out_features] = old.weight
                if old.bias is not None:
                    lin.bias.zero_()
                    lin.bias[:old.out_features] = old.bias
            new[name] = lin
        lin = nn.Linear(d.in_features + K, d.out_features, bias=d.bias is not None, device=d.weight.device,
                        dtype=d.weight.dtype)
        with torch.no_grad():
            lin.weight.zero_()
            lin.weight[:, :d.in_features] = d.weight
            if d.bias is not None:
                lin.bias.copy_(d.bias)
        new[self.names[2]] = lin
        start = g.out_features
        for name, lin in new.items():
            setattr(self.ffn, name, lin)
        return torch.arange(start, start + K, device=lin.weight.device)


class ExpertBank:
    kind = "experts"

    def __init__(self, ffn: nn.Module):
        self.ffn = ffn
        self.experts = ffn.experts
        self.router = ffn.gate                      # its forward returns (logits, weights, indices) in these models
        if not (hasattr(self.experts, "gate_up_proj") and hasattr(self.experts, "down_proj")):
            raise ValueError("unknown expert layout: %s" % [n for n, _ in self.experts.named_parameters()])

    @property
    def n_experts(self) -> int:
        return self.experts.gate_up_proj.shape[0]

    @property
    def width(self) -> int:
        return self.experts.gate_up_proj.shape[1] // 2

    @torch.no_grad()
    def contribution(self, x: torch.Tensor, chosen: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """E x f: mean |routing weight x output| each expert unit writes over the tokens routed to it."""
        E, f = self.n_experts, self.width
        out = torch.zeros(E, f, device=x.device)
        cnt = torch.zeros(E, device=x.device)
        gu, dn = self.experts.gate_up_proj, self.experts.down_proj
        for e in range(E):
            tok_i, slot = (chosen == e).nonzero(as_tuple=True)
            if tok_i.numel() == 0:
                continue
            xe = x[tok_i].to(gu.dtype)
            g, u = F.linear(xe, gu[e]).float().chunk(2, dim=-1)
            h = (F.silu(g) * u).abs() * weights[tok_i, slot, None].float()
            out[e] = h.sum(0) * dn[e].float().norm(dim=0)
            cnt[e] = tok_i.numel()
        return out / cnt.clamp(min=1)[:, None]

    @torch.no_grad()
    def write(self, expert: int, idx: torch.Tensor, gate_rows, up_rows, down_cols) -> None:
        gu, dn = self.experts.gate_up_proj, self.experts.down_proj
        f = self.width
        gu[expert, idx] = gate_rows.to(gu.dtype)
        gu[expert, f + idx] = up_rows.to(gu.dtype)
        dn[expert][:, idx] = down_cols.to(dn.dtype)


def bank_of(layer: nn.Module):
    ffn = find_ffn(layer)
    if hasattr(ffn, "experts"):
        return ExpertBank(ffn)
    return DenseBank(ffn)


class RouterTap:
    """Records the experts chosen (and their weights) by one MoE layer's router during a forward pass."""

    def __init__(self, bank: ExpertBank):
        self.bank, self.rec = bank, []
        self.h = bank.router.register_forward_hook(self._hook)

    def _hook(self, m, i, o):
        _, w, idx = o
        self.rec.append((w.detach(), idx.detach()))

    def close(self):
        self.h.remove()


def recycle_slots(contrib: torch.Tensor, k: int, taken: Optional[torch.Tensor] = None) -> torch.Tensor:
    """The k least-used units (1-D contribution), never one already taken."""
    c = contrib.clone()
    if taken is not None and taken.numel():
        c[taken] = float("inf")
    return torch.topk(c, k, largest=False).indices
