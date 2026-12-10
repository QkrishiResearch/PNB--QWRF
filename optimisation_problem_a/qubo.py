"""Q2: Problem A QUBO builder, exact evaluation objective, hard checks and penalty sweep (Issue #77).

Two objectives are kept apart (decision 4 in the README):

- QUBO energy (minimised, penalised, dimensionless):
      E(x) = - sum_g b_g x_g
             + beta   * sum_{g<h} o_gh x_g x_h
             + gamma  * sum_m ( sum_{g in m} k_g x_g - t_m )^2
             + lambda * ( sum_g k_g x_g - 1 )^2
  with b_g = a_g / max(a), k_g = c_g / K, t_m = T_m / K.
- Evaluation objective (maximised, rupees, hard limits enforced):
      f(x) = sum_g a_g x_g - beta * max(a) * sum_{g<h} o_gh x_g x_h
  if total effort <= K_max and every branch is within its hour cap, otherwise infeasible.

Capacity enters the QUBO only as a soft quadratic penalty with no slack variables, so the
QUBO minimum need not be the best feasible plan. Infeasible plans are discarded, never repaired.

Bit order: bit i of an integer index is x_i (group i of the instance).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Instance:
    group_ids: list[str]
    a: np.ndarray            # benefit a_g, rupees
    c: np.ndarray            # effort c_g, hours
    overlap: np.ndarray      # o_gh in {0, 1}, symmetric, zero diagonal
    circle_of: list[str]     # balancing unit (manager) of each group
    T: dict[str, float]      # T_m, hours
    K: float
    K_max: float
    branch_hours: np.ndarray  # branches x groups, hours
    branches: list[str]
    branch_cap: float
    beta: float
    gamma: float
    lam: float
    meta: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.a)

    @property
    def A(self) -> float:
        return float(self.a.max()) if self.n and self.a.max() > 0 else 1.0


def make_instance(sel: pd.DataFrame, branch_hours: pd.DataFrame, cfg: dict, lam: float | None = None) -> Instance:
    """Instance for the selected groups. K, K_max and T_m follow the config rules."""
    ids = sel["group_id"].tolist()
    bh = branch_hours[branch_hours["group_id"].isin(ids)]
    branches = sorted(bh["branch"].unique())
    B = np.zeros((len(branches), len(ids)))
    for _, r in bh.iterrows():
        B[branches.index(r["branch"]), ids.index(r["group_id"])] += r["hours"]
    sets = [set(b.split(";")) for b in sel["branches"]]
    O = np.array([[1.0 if i != j and sets[i] & sets[j] else 0.0 for j in range(len(ids))] for i in range(len(ids))])
    c = sel["effort_hours"].to_numpy(float)
    total = c.sum()
    cap = cfg["capacity"]
    K, K_max = cap["K_share"] * total, cap["K_max_share"] * total
    circles = sel["circle"].tolist()
    T = {m: K * c[[x == m for x in circles]].sum() / total for m in sorted(set(circles))}
    w = cfg["qubo_weights"]
    return Instance(ids, sel["benefit_a_g"].to_numpy(float), c, O, circles, T, K, K_max, B, branches,
                    cap["branch_cap_hours"], w["beta"], w["gamma"], w["lambda"] if lam is None else lam)


def qubo_terms(inst: Instance) -> tuple[np.ndarray, np.ndarray, float]:
    """(lin, quad, const): E(x) = const + lin.x + sum_{i<j} quad[i, j] x_i x_j, quad strictly upper."""
    n = inst.n
    b, k = inst.a / inst.A, inst.c / inst.K
    lin = -b.copy()
    Q = inst.beta * np.triu(inst.overlap, 1)
    const = 0.0

    def add_square(mask: np.ndarray, target: float, weight: float):
        nonlocal const
        kk = np.where(mask, k, 0.0)
        lin[:] += weight * (kk ** 2 - 2 * target * kk)
        Q[:] += weight * 2 * np.triu(np.outer(kk, kk), 1)
        const += weight * target ** 2

    for m, t in inst.T.items():
        add_square(np.array([x == m for x in inst.circle_of]), t / inst.K, inst.gamma)
    add_square(np.ones(n, bool), 1.0, inst.lam)
    return lin, Q, const


def bitstrings(n: int, idx: np.ndarray | None = None) -> np.ndarray:
    idx = np.arange(2 ** n, dtype=np.int64) if idx is None else np.asarray(idx, dtype=np.int64)
    return ((idx[:, None] >> np.arange(n)) & 1).astype(np.int8)


def energy(terms: tuple[np.ndarray, np.ndarray, float], X: np.ndarray) -> np.ndarray:
    lin, Q, const = terms
    X = np.atleast_2d(X).astype(float)
    return const + X @ lin + np.einsum("bi,ij,bj->b", X, Q, X)


def energy_direct(inst: Instance, x) -> float:
    """The QUBO energy written term by term from the definition (used to test qubo_terms)."""
    x = np.asarray(x, float)
    b, k = inst.a / inst.A, inst.c / inst.K
    e = -b @ x + inst.beta * sum(inst.overlap[i, j] * x[i] * x[j] for i in range(inst.n) for j in range(i + 1, inst.n))
    for m, t in inst.T.items():
        mask = np.array([c == m for c in inst.circle_of])
        e += inst.gamma * ((k * mask) @ x - t / inst.K) ** 2
    return float(e + inst.lam * (k @ x - 1.0) ** 2)


def evaluate(inst: Instance, X: np.ndarray) -> dict[str, np.ndarray]:
    """Exact objective f, effort and hard-limit checks for each row of X."""
    X = np.atleast_2d(X).astype(float)
    overlap = np.einsum("bi,ij,bj->b", X, np.triu(inst.overlap, 1), X)
    f = X @ inst.a - inst.beta * inst.A * overlap
    effort = X @ inst.c
    bh = X @ inst.branch_hours.T if len(inst.branches) else np.zeros((len(X), 0))
    ok_total = effort <= inst.K_max + 1e-9
    ok_branch = (bh <= inst.branch_cap + 1e-9).all(axis=1)
    return {"f": f, "effort": effort, "feasible": ok_total & ok_branch, "ok_total": ok_total, "ok_branch": ok_branch,
            "overlap_pairs": overlap, "max_branch_hours": bh.max(axis=1) if bh.shape[1] else np.zeros(len(X))}


def brute_force(inst: Instance, max_n: int = 22) -> dict:
    """Exact best feasible plan by enumeration, and the QUBO minimum."""
    if inst.n > max_n:
        raise ValueError(f"brute force is limited to {max_n} variables here")
    X = bitstrings(inst.n)
    ev = evaluate(inst, X)
    E = energy(qubo_terms(inst), X)
    f = np.where(ev["feasible"], ev["f"], -np.inf)
    best = int(np.argmax(f))
    return {"X": X, "energy": E, "eval": ev, "best_index": best, "best_f": float(f[best]),
            "n_feasible": int(ev["feasible"].sum()), "qubo_min_index": int(np.argmin(E))}


def penalty_sweep(inst: Instance, lambdas, pool: int) -> pd.DataFrame:
    """For each lambda: is the QUBO minimum feasible, how far is it from the best feasible plan,
    and what share of the `pool` lowest-energy bitstrings is feasible."""
    X = bitstrings(inst.n)
    ev = evaluate(inst, X)
    f = np.where(ev["feasible"], ev["f"], -np.inf)
    best = float(f.max())
    rows = []
    for lam in lambdas:
        inst.lam = float(lam)
        E = energy(qubo_terms(inst), X)
        order = np.argsort(E, kind="stable")
        i0, top = int(order[0]), order[:pool]
        rows.append({"lambda": float(lam), "qubo_min_bitstring": format(i0, f"0{inst.n}b")[::-1],
                     "qubo_min_feasible": bool(ev["feasible"][i0]), "qubo_min_effort_hours": float(ev["effort"][i0]),
                     "qubo_min_f": float(ev["f"][i0]), "best_feasible_f": best,
                     "qubo_min_gap_to_best": float((best - ev["f"][i0]) / best) if ev["feasible"][i0] and best > 0 else np.nan,
                     "qubo_min_is_best_feasible": bool(ev["feasible"][i0] and np.isclose(ev["f"][i0], best)),
                     "feasible_share_low_energy_pool": float(ev["feasible"][top].mean()), "pool_size": int(len(top))})
    return pd.DataFrame(rows)


def instance_hash(inst: Instance) -> str:
    payload = {"ids": inst.group_ids, "a": np.round(inst.a, 6).tolist(), "c": inst.c.tolist(), "K": inst.K,
               "K_max": inst.K_max, "T": inst.T, "cap": inst.branch_cap, "beta": inst.beta, "gamma": inst.gamma,
               "lambda": inst.lam, "o": inst.overlap.tolist(), "bh": np.round(inst.branch_hours, 6).tolist()}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]
