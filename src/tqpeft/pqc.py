"""Batched, differentiable state-vector simulation of a small parametric quantum circuit (PQC).

Written directly in PyTorch so that thousands of circuits (one per token) run as a single
tensor operation on GPU. PennyLane is used only as an independent reference in tests.

Circuit (per forward pass, for each sample in the batch):
    1. Angle encoding:  RY(pi * tanh(x_i)) on qubit i          (data, not trained)
    2. L variational layers, each:
         Rot(phi, theta, omega) = RZ(omega) RY(theta) RZ(phi)  on every qubit  (3 params / qubit)
         ring of CNOTs (i -> i+1 mod n)                         (skipped if entangle=False)
    3. Readout: <Z_i> for every qubit  ->  n real outputs in [-1, 1]

Trainable parameters: 3 * n_qubits * n_layers.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


def _apply_1q(state: torch.Tensor, gate: torch.Tensor, q: int) -> torch.Tensor:
    """Apply a single-qubit gate to qubit q.

    state: (B, 2, 2, ..., 2) complex, qubit q lives on axis q + 1.
    gate:  (2, 2) shared gate, or (B, 2, 2) per-sample gate.
    """
    s = torch.movedim(state, q + 1, -1)  # (B, ..., 2)
    if gate.dim() == 2:
        s = s @ gate.transpose(0, 1)
    else:
        shape = s.shape
        s = s.reshape(shape[0], -1, 2)
        s = torch.bmm(s, gate.transpose(1, 2)).reshape(shape)
    return torch.movedim(s, -1, q + 1)


def _apply_cnot(state: torch.Tensor, c: int, t: int) -> torch.Tensor:
    """CNOT with control c and target t (differentiable, no matrices)."""
    s0 = state.select(c + 1, 0)
    s1 = state.select(c + 1, 1)
    t_axis = t + 1 if t < c else t  # axis index after removing the control axis
    s1 = s1.flip(t_axis)
    return torch.stack([s0, s1], dim=c + 1)


def _ry(theta: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(theta / 2), torch.sin(theta / 2)
    row0 = torch.stack([c, -s], dim=-1)
    row1 = torch.stack([s, c], dim=-1)
    return torch.stack([row0, row1], dim=-2).to(torch.complex64)


def _rz(phi: torch.Tensor) -> torch.Tensor:
    zero = torch.zeros_like(phi)
    e_minus = torch.polar(torch.ones_like(phi), -phi / 2)
    e_plus = torch.polar(torch.ones_like(phi), phi / 2)
    row0 = torch.stack([e_minus, zero.to(e_minus.dtype)], dim=-1)
    row1 = torch.stack([zero.to(e_plus.dtype), e_plus], dim=-1)
    return torch.stack([row0, row1], dim=-2)


def _rot(phi: torch.Tensor, theta: torch.Tensor, omega: torch.Tensor) -> torch.Tensor:
    """PennyLane convention: Rot(phi, theta, omega) = RZ(omega) RY(theta) RZ(phi)."""
    return _rz(omega) @ _ry(theta) @ _rz(phi)


class PQC(nn.Module):
    """Parametric quantum circuit layer: R^n -> R^n (one input angle and one <Z> per qubit)."""

    def __init__(self, n_qubits: int = 8, n_layers: int = 4, entangle: bool = True,
                 init_scale: float = 0.1):
        super().__init__()
        if n_qubits > 16:
            raise ValueError("State-vector simulation above 16 qubits per token is not intended here.")
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.entangle = entangle
        # Small init keeps the circuit near identity at the start of training.
        self.weights = nn.Parameter(init_scale * torch.randn(n_layers, n_qubits, 3))

    @property
    def n_params(self) -> int:
        return self.weights.numel()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lead = x.shape[:-1]
        x = x.reshape(-1, self.n_qubits).float()
        b, n = x.shape[0], self.n_qubits

        state = torch.zeros((b,) + (2,) * n, dtype=torch.complex64, device=x.device)
        state[(slice(None),) + (0,) * n] = 1.0

        angles = math.pi * torch.tanh(x)  # bounded encoding
        for q in range(n):
            state = _apply_1q(state, _ry(angles[:, q]), q)

        for layer in range(self.n_layers):
            for q in range(n):
                w = self.weights[layer, q]
                state = _apply_1q(state, _rot(w[0], w[1], w[2]), q)
            if self.entangle and n > 1:
                for q in range(n):
                    if n == 2 and q == 1:
                        break  # avoid applying the same pair twice for n=2
                    state = _apply_cnot(state, q, (q + 1) % n)

        probs = state.real ** 2 + state.imag ** 2  # (B, 2, ..., 2)
        z = []
        for q in range(n):
            p = probs.movedim(q + 1, 1).reshape(b, 2, -1).sum(-1)
            z.append(p[:, 0] - p[:, 1])
        out = torch.stack(z, dim=-1)
        return out.reshape(*lead, n)
