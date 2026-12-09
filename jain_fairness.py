"""Jain's fairness index of the per-UD device energy (Section 7 of the paper, "Limitations").

x_m = E_m / (kappa * f_max,m^2 * C_m)  (energy relative to fully local execution at f_max),
J   = (sum_m x_m)^2 / (M * sum_m x_m^2),
averaged over the 30 evaluation scenarios (M = 10) and the 10 heterogeneous scenarios (E7), at the latency
anchor x_lat (T*) and at the least-energy ACE-SQP ladder point within (1 + beta) T*, beta = 0.10 and 0.25.
ACE-SQP is deterministic; the settings are those of results/config.json.

Usage:  python jain_fairness.py            ->  results/jain_fairness.json
Paper values: 0.985 / 0.865 / 0.788 (evaluation scenarios), 0.662 / 0.571 (heterogeneous devices).
"""
import json, os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import methods as M
from model import Scenario, components, latency_optimal, SlackRepair, MECProblem

CFG = json.load(open(os.path.join(HERE, "results", "config.json")))
SETS = {"E1": [dict(M=10, seed=s) for s in [2026] + list(range(6001, 6030))],
        "hetero": [dict(M=10, seed=s, TS_range=(2e6, 20e6), fmax_range=(0.5e9, 2.0e9)) for s in range(7001, 7011)]}


def jain(X, sc):
    x = components(X, sc)["E"] / (sc.kappa * sc.f_maxm ** 2 * sc.C)
    return x.sum(1) ** 2 / (sc.M * (x ** 2).sum(1))


def main():
    res = {}
    for name, kws in SETS.items():
        rows = []
        for kw in kws:
            sc = Scenario(**kw)
            T, x_lat = latency_optimal(sc)
            F, X, _, _ = M.run_ace(sc, 0, shape=CFG["ace"]["shape"], borrow=CFG["ace"]["borrow"])
            row = dict(seed=kw["seed"], T=T, J_xlat=float(jain(x_lat[None], sc)[0]),
                       J_xlat_repaired=float(jain(SlackRepair()._do(MECProblem(sc), x_lat[None].copy()), sc)[0]))
            for b in (0.10, 0.25):
                ok = np.where(F[:, 0] <= T * (1 + b) * (1 + 1e-6))[0]
                row[f"J_{int(round(b * 100))}"] = float(jain(X[ok[np.argmin(F[ok, 1])]][None], sc)[0])
            rows.append(row)
        keys = [k for k in rows[0] if k.startswith("J_")]
        res[name] = dict(mean={k: float(np.mean([r[k] for r in rows])) for k in keys}, rows=rows)
        print(name, {k: round(v, 3) for k, v in res[name]["mean"].items()}, flush=True)
    out = os.path.join(HERE, "results", "jain_fairness.json")
    json.dump(res, open(out, "w"), indent=1)
    print("written", out)


if __name__ == "__main__":
    main()
