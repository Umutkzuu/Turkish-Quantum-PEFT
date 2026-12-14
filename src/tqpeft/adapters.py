"""Bottleneck adapters with interchangeable cores, for a fair classical-vs-quantum comparison.

Every adapter has the same shape:
    y = W x  +  scale * B( f( A x ) )
        A: d_in -> r   (down projection, trainable)
        f: r  -> r     (the core being compared)
        B: r  -> d_out (up projection, trainable, initialised to zero so training starts at the base model)

Cores:
    "linear"     f = identity                     -> exactly LoRA with rank r
    "mlp"        f = small tanh MLP               -> classical nonlinear control, sized to match the PQC
    "pqc"        f = PQC with entanglement        -> quantum adapter
    "pqc_noent"  f = same PQC, no CNOTs           -> ablation: is entanglement what matters?

Because A and B are identical across cores, the only difference between models is f.
The parameter-count table in the paper should always report A+B and f separately.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from .pqc import PQC


def matched_mlp_hidden(r: int, target_params: int) -> int:
    """Hidden width h for an r -> h -> r tanh MLP (with biases) whose size is closest to target_params."""
    best_h, best_gap = 1, float("inf")
    for h in range(1, 512):
        p = r * h + h + h * r + r
        gap = abs(p - target_params)
        if gap < best_gap:
            best_h, best_gap = h, gap
    return best_h


class MLPCore(nn.Module):
    def __init__(self, r: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(r, hidden), nn.Tanh(), nn.Linear(hidden, r))

    def forward(self, x):
        return self.net(x)


def make_core(kind: str, r: int, n_layers: int = 4) -> nn.Module:
    if kind == "linear":
        return nn.Identity()
    if kind == "pqc":
        return PQC(n_qubits=r, n_layers=n_layers, entangle=True)
    if kind == "pqc_noent":
        return PQC(n_qubits=r, n_layers=n_layers, entangle=False)
    if kind == "mlp":
        target = 3 * r * n_layers  # same budget as the PQC
        return MLPCore(r, matched_mlp_hidden(r, target))
    raise ValueError(f"unknown core: {kind}")


class AdapterLinear(nn.Module):
    """Wraps a frozen (possibly 4-bit) linear layer and adds a bottleneck adapter."""

    def __init__(self, base: nn.Module, in_features: int, out_features: int,
                 core: str = "pqc", r: int = 8, n_layers: int = 4, alpha: float = 16.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.core_kind = core
        self.down = nn.Linear(in_features, r, bias=False)
        self.core = make_core(core, r, n_layers)
        self.up = nn.Linear(r, out_features, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)
        self.scale = alpha / r

    def forward(self, x):
        y = self.base(x)
        h = self.down(x.to(self.down.weight.dtype))
        h = self.core(h).to(self.up.weight.dtype)
        return y + (self.scale * self.up(h)).to(y.dtype)

    def param_breakdown(self) -> dict:
        proj = self.down.weight.numel() + self.up.weight.numel()
        core = sum(p.numel() for p in self.core.parameters())
        return {"projections": proj, "core": core, "total": proj + core}


def inject_adapters(model: nn.Module, target_names=("q_proj", "v_proj"), layer_ids=None,
                    **adapter_kwargs) -> list[str]:
    """Replace target linear sub-modules with AdapterLinear. Returns the list of wrapped module names.

    layer_ids: optional set of transformer block indices to adapt (None = all blocks).
    Works with bitsandbytes Linear4bit because it exposes in_features / out_features.
    """
    wrapped = []
    for name, module in list(model.named_modules()):
        leaf = name.rsplit(".", 1)[-1]
        if leaf not in target_names:
            continue
        if layer_ids is not None:
            nums = [int(t) for t in name.split(".") if t.isdigit()]
            if not nums or nums[0] not in layer_ids:
                continue
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        dev = next(module.parameters()).device
        new = AdapterLinear(module, module.in_features, module.out_features, **adapter_kwargs).to(dev)
        setattr(parent, child, new)
        wrapped.append(name)
    for n, p in model.named_parameters():
        if not any(k in n for k in (".down.", ".up.", ".core.")):
            p.requires_grad_(False)
    return wrapped


def count_trainable(model: nn.Module) -> dict:
    proj = core = 0
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if ".core." in n:
            core += p.numel()
        else:
            proj += p.numel()
    return {"projections": proj, "core": core, "total": proj + core}
