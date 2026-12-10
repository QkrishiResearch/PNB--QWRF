"""Q3: QUBO to Ising conversion (Issue #77).

With x_i = (1 - z_i) / 2 (x_i = 1 <-> z_i = -1, the Qiskit convention for bit 1):

    const + sum_i l_i x_i + sum_{i<j} q_ij x_i x_j
  = offset + sum_i h_i z_i + sum_{i<j} J_ij z_i z_j

    J_ij   = q_ij / 4
    h_i    = -l_i / 2 - sum_{j != i} q_ij / 4
    offset = const + sum_i l_i / 2 + sum_{i<j} q_ij / 4
"""
from __future__ import annotations

import numpy as np


def qubo_to_ising(lin: np.ndarray, quad: np.ndarray, const: float) -> tuple[np.ndarray, np.ndarray, float]:
    lin = np.asarray(lin, float)
    q = np.triu(np.asarray(quad, float), 1)
    if not np.allclose(np.tril(np.asarray(quad, float)), 0):
        raise ValueError("quad must be strictly upper triangular")
    sym = q + q.T
    J = q / 4.0
    h = -lin / 2.0 - sym.sum(axis=1) / 4.0
    offset = float(const + lin.sum() / 2.0 + q.sum() / 4.0)
    return h, J, offset


def ising_energy(h: np.ndarray, J: np.ndarray, offset: float, Z: np.ndarray) -> np.ndarray:
    Z = np.atleast_2d(Z).astype(float)
    return offset + Z @ h + np.einsum("bi,ij,bj->b", Z, J, Z)


def spins(X: np.ndarray) -> np.ndarray:
    """Bits to spins: 0 -> +1, 1 -> -1."""
    return 1 - 2 * np.atleast_2d(X).astype(int)
