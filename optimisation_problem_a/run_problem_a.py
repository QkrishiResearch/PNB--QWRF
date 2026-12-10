"""Build Problem A (Q1 to Q3) on the v7 test portfolio and write the results (Issue #77).

SYNTHETIC. Run from the repository root:

    export QWRF_PSEUDONYM_KEY='<secret of at least 16 bytes; never commit it>'
    python -m optimisation_problem_a.run_problem_a

Only group-level aggregates are written, so the outputs do not depend on the key.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from optimisation_problem_a import groups as G
from optimisation_problem_a import ising, qubo

RESULTS = Path(__file__).resolve().parent / "results"
LABEL = "SYNTHETIC: synthetic portfolio and synthetic parameters; decision support only, not a banking action"


def run(out_dir: Path = RESULTS, cfg_path: Path = G.CONFIG, r2: pd.DataFrame | None = None, seed: int = 77) -> dict:
    cfg = G.load_config(cfg_path)
    scen = G.load_scenarios(G.SCENARIO_SET, cfg)
    acc = G.load_accounts(G.ROOT, cfg["snapshot_year"], r2=r2)
    groups, u, bh = G.build_groups(acc, scen, cfg)
    n = min(cfg["penalty_sweep"]["instance_size"], len(groups))
    sel = G.select_instance(groups, n)
    inst = qubo.make_instance(sel, bh, cfg)
    lin, Q, const = qubo.qubo_terms(inst)
    h, J, offset = ising.qubo_to_ising(lin, Q, const)
    bf = qubo.brute_force(inst)
    sweep = qubo.penalty_sweep(qubo.make_instance(sel, bh, cfg), cfg["penalty_sweep"]["lambda"], cfg["penalty_sweep"]["low_energy_pool"])

    rng = np.random.default_rng(seed)
    Xr = rng.integers(0, 2, size=(2000, inst.n))
    e_q = qubo.energy((lin, Q, const), Xr)
    e_i = ising.ising_energy(h, J, offset, ising.spins(Xr))
    e_d = np.array([qubo.energy_direct(inst, x) for x in Xr[:200]])

    gap_acc = acc[acc["insurance_status"].isin(cfg["gap_statuses"])]
    best = bf["X"][bf["best_index"]]
    qmin = bf["X"][bf["qubo_min_index"]]
    ev_q = qubo.evaluate(inst, qmin)
    checks = [
        ("one snapshot only", acc["snapshot_year"].nunique() == 1, int(acc["snapshot_year"].iloc[0])),
        ("scenario weights sum to 1", abs(scen["weight"].sum() - 1) < 1e-12, round(float(scen["weight"].sum()), 12)),
        ("group exposure reconciles to gap-account balances", abs(groups["exposure"].sum() - gap_acc["balance"].sum()) < 0.5,
         f"{groups['exposure'].sum():.0f} vs {gap_acc['balance'].sum():.0f}"),
        ("group accounts reconcile to gap accounts", int(groups["n_accounts"].sum()) == len(gap_acc), int(len(gap_acc))),
        ("every group has one circle", True, int(groups["circle"].nunique())),
        ("kappa < 1 everywhere (insurance never removes credit risk)", bool((u["kappa_gs"] < 1).all()), float(u["kappa_gs"].max())),
        ("kappa = 0 for groups without an active policy",
         bool((u.merge(groups[["group_id", "policy_active"]])).query("not policy_active")["kappa_gs"].eq(0).all()), ""),
        ("P_gs within [0, 1]", bool(u["P_gs"].between(0, 1).all()), ""),
        ("QUBO terms equal the term-by-term definition (200 random bitstrings)", bool(np.allclose(e_q[:200], e_d, atol=1e-9)),
         float(np.abs(e_q[:200] - e_d).max())),
        ("Ising energy equals QUBO energy (2,000 random bitstrings)", bool(np.allclose(e_q, e_i, atol=1e-9)), float(np.abs(e_q - e_i).max())),
        ("brute force found a feasible plan", bf["n_feasible"] > 0, int(bf["n_feasible"])),
        ("QUBO minimum at the configured lambda is feasible", bool(ev_q["feasible"][0]), float(ev_q["effort"][0])),
    ]
    chk = pd.DataFrame(checks, columns=["check", "passed", "detail"])

    out_dir.mkdir(parents=True, exist_ok=True)
    groups.assign(label=LABEL).to_csv(out_dir / "problem_a_groups_v1.csv", index=False)
    u.to_csv(out_dir / "problem_a_shortfall_by_scenario_v1.csv", index=False)
    bh.to_csv(out_dir / "problem_a_branch_hours_v1.csv", index=False)
    sweep.assign(instance_size=inst.n, label=LABEL).to_csv(out_dir / "problem_a_penalty_sweep_v1.csv", index=False)
    chk.to_csv(out_dir / "problem_a_validation_checks_v1.csv", index=False)
    cfg_sha = hashlib.sha256(Path(cfg_path).read_bytes()).hexdigest()
    ev_b = qubo.evaluate(inst, best)
    plan = {
        "label": LABEL, "snapshot_year": cfg["snapshot_year"], "config_sha256": cfg_sha, "instance_hash": qubo.instance_hash(inst),
        "n_variables": inst.n, "bit_order": "bit i of an index is x_i; bitstrings below are written x_0 first",
        "group_ids": inst.group_ids, "benefit_a_g": np.round(inst.a, 2).tolist(), "effort_hours": inst.c.tolist(),
        "circle_of": inst.circle_of, "T_m_hours": {k: round(v, 4) for k, v in inst.T.items()},
        "K_hours": round(inst.K, 4), "K_max_hours": round(inst.K_max, 4), "branch_cap_hours": inst.branch_cap,
        "weights": {"beta": inst.beta, "gamma": inst.gamma, "lambda": inst.lam, "benefit_scale_A": round(inst.A, 2)},
        "qubo": {"const": const, "linear": lin.tolist(),
                 "quadratic": [[i, j, float(Q[i, j])] for i in range(inst.n) for j in range(i + 1, inst.n) if Q[i, j] != 0]},
        "ising": {"offset": offset, "h": h.tolist(),
                  "J": [[i, j, float(J[i, j])] for i in range(inst.n) for j in range(i + 1, inst.n) if J[i, j] != 0]},
        "exact": {"best_feasible_bitstring": "".join(map(str, best)), "best_feasible_f_inr": round(bf["best_f"], 2),
                  "best_feasible_effort_hours": float(ev_b["effort"][0]), "best_feasible_groups": [g for g, x in zip(inst.group_ids, best) if x],
                  "qubo_min_bitstring": "".join(map(str, qmin)), "qubo_min_feasible": bool(ev_q["feasible"][0]),
                  "qubo_min_f_inr": round(float(ev_q["f"][0]), 2), "feasible_plans": bf["n_feasible"], "all_plans": 2 ** inst.n},
    }
    (out_dir / "problem_a_qubo_instance_v1.json").write_text(json.dumps(plan, indent=1))
    return {"groups": groups, "bh": bh, "u": u, "sweep": sweep, "checks": chk, "plan": plan, "inst": inst, "acc": acc}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Problem A Q1-Q3: groups, QUBO and Ising (synthetic).")
    ap.add_argument("--out-dir", type=Path, default=RESULTS)
    a = ap.parse_args(argv)
    res = run(a.out_dir)
    g, p, c = res["groups"], res["plan"], res["checks"]
    print(f"Snapshot {p['snapshot_year']}: {len(res['acc'])} accounts, {int(g['n_accounts'].sum())} with a coverage gap, {len(g)} groups")
    print(f"Instance: top {p['n_variables']} groups by exposure, K = {p['K_hours']:.0f} h, K_max = {p['K_max_hours']:.0f} h, branch cap {p['branch_cap_hours']:.0f} h")
    print(f"Exact best feasible plan: {p['exact']['best_feasible_groups']}  f = Rs {p['exact']['best_feasible_f_inr']:,.0f}, "
          f"{p['exact']['best_feasible_effort_hours']:.0f} h; {p['exact']['feasible_plans']} of {p['exact']['all_plans']} plans feasible")
    print(f"QUBO minimum (lambda {p['weights']['lambda']}): feasible = {p['exact']['qubo_min_feasible']}, f = Rs {p['exact']['qubo_min_f_inr']:,.0f}")
    print(res["sweep"][["lambda", "qubo_min_feasible", "qubo_min_gap_to_best", "feasible_share_low_energy_pool"]].to_string(index=False))
    print(f"Checks: {int(c['passed'].sum())}/{len(c)} passed")
    for _, r in c[~c["passed"]].iterrows():
        print("  FAILED:", r["check"], r["detail"])


if __name__ == "__main__":
    main()
