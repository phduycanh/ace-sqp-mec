"""Energy savings on the heterogeneous scenarios (E7, Section 6.3 of the paper; Section S8 of the Supplement).

For the 10 heterogeneous scenarios: the energy saved within a 10% latency budget by ACE-SQP and NBI-SQP,
relative to x_lat (paper: 61.7% / 53.8%) and relative to the slack-repaired latency anchor
(paper: 47.7% / 35.7%), and the saving of the slack repair of x_lat alone (Supplement S8: 27.8%).
Both methods are deterministic; the settings are those of results/config.json.

Usage:  python hetero_savings.py           ->  results/hetero_savings.json
"""
import json, os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import methods as M
from model import Scenario, latency_optimal, objectives, SlackRepair, MECProblem

CFG = json.load(open(os.path.join(HERE, "results", "config.json")))


def main():
    rows = []
    for s in range(7001, 7011):
        sc = Scenario(M=10, seed=s, TS_range=(2e6, 20e6), fmax_range=(0.5e9, 2.0e9))
        T, x_lat = latency_optimal(sc)
        E_lat = float(objectives(x_lat[None], sc)[0, 1])
        E_rep = float(objectives(SlackRepair()._do(MECProblem(sc), x_lat[None].copy()), sc)[0, 1])
        Fa = M.run_ace(sc, 0, shape=CFG["ace"]["shape"], borrow=CFG["ace"]["borrow"])[0]
        Fn = M.run_nbi_sqp(sc, 0)[0]
        best = lambda F: float(F[F[:, 0] <= T * 1.10 * (1 + 1e-6), 1].min())
        ea, en = best(Fa), best(Fn)
        rows.append(dict(seed=s, repair=100 * (1 - E_rep / E_lat),
                         ace_vs_xlat=100 * (1 - ea / E_lat), nbi_vs_xlat=100 * (1 - en / E_lat),
                         ace_vs_repaired=100 * (1 - ea / E_rep), nbi_vs_repaired=100 * (1 - en / E_rep)))
        print(s, {k: round(v, 2) for k, v in rows[-1].items() if k != "seed"}, flush=True)
    mean = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "seed"}
    print("MEAN", {k: round(v, 2) for k, v in mean.items()})
    out = os.path.join(HERE, "results", "hetero_savings.json")
    json.dump(dict(mean=mean, rows=rows), open(out, "w"), indent=1)
    print("written", out)


if __name__ == "__main__":
    main()
