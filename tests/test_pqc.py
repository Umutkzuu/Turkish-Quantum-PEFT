"""Checks the torch PQC against an independent dense-matrix reference (numpy Kronecker products).

Run:  python -m pytest tests -q     (or: python tests/test_pqc.py)
"""
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from tqpeft.pqc import PQC  # noqa: E402
from tqpeft.adapters import AdapterLinear, matched_mlp_hidden  # noqa: E402

I2 = np.eye(2)
Z = np.diag([1.0, -1.0])


def ry(t):
    c, s = math.cos(t / 2), math.sin(t / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def rz(p):
    return np.diag([np.exp(-1j * p / 2), np.exp(1j * p / 2)])


def op_on(gate, q, n):
    m = np.array([[1.0]])
    for k in range(n):
        m = np.kron(m, gate if k == q else I2)
    return m


def cnot(c, t, n):
    dim = 2 ** n
    m = np.zeros((dim, dim))
    for i in range(dim):
        bits = [(i >> (n - 1 - k)) & 1 for k in range(n)]
        if bits[c]:
            bits[t] ^= 1
        j = sum(b << (n - 1 - k) for k, b in enumerate(bits))
        m[j, i] = 1
    return m


def reference(x, w, entangle):
    n = len(x)
    L = w.shape[0]
    psi = np.zeros(2 ** n, dtype=complex)
    psi[0] = 1
    for q in range(n):
        psi = op_on(ry(math.pi * math.tanh(x[q])), q, n) @ psi
    for layer in range(L):
        for q in range(n):
            phi, th, om = w[layer, q]
            psi = op_on(rz(om) @ ry(th) @ rz(phi), q, n) @ psi
        if entangle and n > 1:
            for q in range(n):
                if n == 2 and q == 1:
                    break
                psi = cnot(q, (q + 1) % n, n) @ psi
    return np.array([np.real(psi.conj() @ op_on(Z, q, n) @ psi) for q in range(n)])


def test_matches_reference():
    torch.manual_seed(0)
    for n, L, ent in [(2, 2, True), (3, 2, True), (4, 3, True), (4, 3, False), (6, 2, True)]:
        m = PQC(n, L, entangle=ent, init_scale=1.0)
        x = torch.randn(5, n)
        out = m(x).detach().numpy()
        for b in range(5):
            ref = reference(x[b].numpy().astype(float), m.weights.detach().numpy().astype(float), ent)
            assert np.allclose(out[b], ref, atol=1e-5), (n, L, ent, out[b], ref)


def test_gradients_and_shapes():
    m = PQC(8, 4)
    x = torch.randn(2, 7, 8, requires_grad=True)
    y = m(x)
    assert y.shape == (2, 7, 8)
    y.sum().backward()
    assert m.weights.grad is not None and torch.isfinite(m.weights.grad).all()
    assert x.grad is not None and m.n_params == 96


def test_adapter_starts_as_identity_and_budgets_match():
    base = torch.nn.Linear(64, 64)
    for core in ["linear", "mlp", "pqc", "pqc_noent"]:
        a = AdapterLinear(base, 64, 64, core=core, r=8, n_layers=4)
        x = torch.randn(3, 64)
        assert torch.allclose(a(x), base(x)), core  # up-projection starts at zero
        pb = a.param_breakdown()
        assert pb["projections"] == 2 * 64 * 8
        if core != "linear":
            assert abs(pb["core"] - 96) <= 8, (core, pb)
    assert matched_mlp_hidden(8, 96) == 5


if __name__ == "__main__":
    test_matches_reference()
    test_gradients_and_shapes()
    test_adapter_starts_as_identity_and_budgets_match()
    print("all tests passed")
