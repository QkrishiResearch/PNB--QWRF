"""Problem B demonstration QUBO: blocks of area each choose one crop (Issue #98).

Variables y[j, c] = 1 if area block j (of J equal blocks) is given to crop c.
Crop share x_c = (1/J) * sum_j y[j, c].

    E(y) = x' Sigma x                       plan risk (variance of relative yield)
         + mu * sum_c (x_c - h_c)^2          closeness to the current mix h
         + P  * sum_j (sum_c y[j, c] - 1)^2  one-hot: each block grows exactly one crop

mu is the reviewer's closeness weight, the quadratic stand-in for the design note's
distance limit D. P is set from the objective's range so that every infeasible
assignment costs more than every feasible one (see `safe_penalty`).
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np


@dataclass
class Qubo:
    """E(y) = const + lin . y + sum_{i<j} quad[i, j] y_i y_j (y binary)."""
    lin: np.ndarray
    quad: np.ndarray  # strictly upper triangular
    const: float
    n_blocks: int
    crops: list[str]

    @property
    def n(self) -> int:
        return len(self.lin)

    def index(self, block: int, crop: int) -> int:
        return block * len(self.crops) + crop


def _dense_to_qubo(Q: np.ndarray, lin: np.ndarray, const: float, J: int, crops: list[str]) -> Qubo:
    """Fold a symmetric quadratic form y'Qy + lin.y + const into QUBO form (y_i^2 = y_i)."""
    lin = lin + np.diag(Q)
    quad = np.triu(Q + Q.T, k=1)
    return Qubo(lin=lin, quad=quad, const=const, n_blocks=J, crops=crops)


def objective_parts(sigma: np.ndarray, h: np.ndarray, mu: float, J: int, crops: list[str]) -> Qubo:
    """Risk + closeness only (no one-hot penalty)."""
    K = len(crops)
    n = J * K
    A = np.zeros((K, n))  # x = A y
    for j in range(J):
        for c in range(K):
            A[c, j * K + c] = 1.0 / J
    Q = A.T @ (sigma + mu * np.eye(K)) @ A
    lin = -2.0 * mu * (A.T @ h)
    const = mu * float(h @ h)
    return _dense_to_qubo(Q, lin, const, J, crops)


def onehot_penalty(J: int, K: int, P: float) -> tuple[np.ndarray, np.ndarray, float]:
    """P * sum_j (sum_c y_jc - 1)^2 as (Q, lin, const)."""
    n = J * K
    Q = np.zeros((n, n))
    lin = np.zeros(n)
    for j in range(J):
        idx = [j * K + c for c in range(K)]
        for a in idx:
            for b in idx:
                Q[a, b] += P
            lin[a] -= 2 * P
    return Q, lin, float(P * J)


def energies(q: Qubo) -> np.ndarray:
    """Energy of every one of the 2^n assignments (bit i of the index = y_i)."""
    n = q.n
    idx = np.arange(2 ** n, dtype=np.int64)
    bits = [((idx >> i) & 1).astype(np.float64) for i in range(n)]
    e = np.full(2 ** n, q.const)
    for i in range(n):
        if q.lin[i]:
            e += q.lin[i] * bits[i]
    ii, jj = np.nonzero(q.quad)
    for i, j in zip(ii, jj):
        e += q.quad[i, j] * bits[i] * bits[j]
    return e


def safe_penalty(obj: Qubo) -> float:
    """P larger than the objective's full range over all 2^n assignments.

    Any infeasible assignment violates at least one block, so its penalty is >= P,
    which exceeds (max objective - min objective): it therefore costs more than every
    feasible assignment, and the QUBO optimum is feasible (checked by brute force).
    """
    e = energies(obj)
    return float(e.max() - e.min()) + 1.0


def build_qubo(sigma: np.ndarray, h: np.ndarray, mu: float, J: int, crops: list[str]) -> tuple[Qubo, Qubo, float]:
    """Return (full QUBO, objective-only QUBO, penalty P)."""
    obj = objective_parts(sigma, h, mu, J, crops)
    P = safe_penalty(obj)
    K = len(crops)
    pen = _dense_to_qubo(*onehot_penalty(J, K, P), J, crops)
    full = Qubo(lin=obj.lin + pen.lin, quad=obj.quad + pen.quad, const=obj.const + pen.const,
                n_blocks=J, crops=crops)
    return full, obj, P


def decode(state: int, J: int, K: int) -> np.ndarray:
    """Bits of `state` as a J x K matrix."""
    return np.array([[(state >> (j * K + c)) & 1 for c in range(K)] for j in range(J)])


def is_feasible(state: int, J: int, K: int) -> bool:
    return bool((decode(state, J, K).sum(axis=1) == 1).all())


def shares(state: int, J: int, K: int) -> np.ndarray:
    return decode(state, J, K).sum(axis=0) / J


def feasible_plans(J: int, K: int) -> list[tuple[int, ...]]:
    """All distinct share vectors (counts per crop summing to J)."""
    return sorted({tuple(np.bincount(choice, minlength=K)) for choice in product(range(K), repeat=J)})


def plan_objective(counts: np.ndarray, sigma: np.ndarray, h: np.ndarray, mu: float, J: int) -> float:
    x = np.asarray(counts, dtype=float) / J
    return float(x @ sigma @ x + mu * np.sum((x - h) ** 2))
