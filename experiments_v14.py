"""
V14 (revision for JCNC, Nov 2026): two additions requested by the critique of the IEEE Access version.
  small   (item M2) 30 fresh scenarios with small tasks (0.1-1 MB instead of 8-12 MB), i.e., latencies of a few
          hundred milliseconds instead of seconds; seeds 9601-9630, used only once.
  e1      (item M4) the 30 evaluation scenarios of E1 with two newer baselines and a second NLP solver:
          SR-SMS-EMOA / SMS-EMOA+S  hypervolume-based SMS-EMOA (pymoo), with the anchors in the initial population,
                                    with and without the slack repair of Proposition 3;
          ACE-IP                    ACE-SQP with every SLSQP solve replaced by SciPy's interior-point method
                                    (trust-constr, BFGS Hessian approximations), same gradients, scaling, budget.
  tune    SBX/PM distribution indices of SMS-EMOA selected on the five tuning scenarios (3001-3005), with the grid
          and seeds of tuning.py; written to results/config_v14.json.
  timing  sequential run times of ACE-SQP and ACE-IP on three scenarios of each set.
The original code and result files are not modified; raw results go to results/raw_v14_<block>.pkl.
  single  a single operating point at (1 + delta) T* on the small-task scenarios (routine of experiments_v12.py).
  small_var   NBI-SQP with the activation restart and ACE-SQP without it on the small-task scenarios.
  single_seq  the single operating point on the small-task scenarios, run sequentially (timings for the paper).
  timing_small  sequential run time of ACE-SQP including both anchors, ten small-task scenarios.
Usage: python experiments_v14.py [tune] [e1] [small] [timing] [single] [small_var] [single_seq] [timing_small]
"""
import json, os, pickle, sys, time
from multiprocessing import Pool
import numpy as np
from scipy.optimize import minimize as sp_minimize, NonlinearConstraint, Bounds, BFGS
from pymoo.algorithms.moo.sms import SMSEMOA
from pymoo.indicators.hv import HV
from pymoo.optimize import minimize
import methods as M
import sqp_core as S
from model import Scenario, MECProblem, SlackRepair
from model_ext import seed_population_exact

R = M.RESULTS
CFG = json.load(open(os.path.join(R, "config.json")))
SH, BR = CFG["ace"]["shape"], CFG["ace"]["borrow"]
SEEDS = list(range(5))
PROCS = 10
SMALL = dict(TS_range=(0.1e6, 1.0e6))
TUNE_SCEN, TUNE_SEEDS = [3001, 3002, 3003, 3004, 3005], [0, 1, 2]
OPS = [dict(sbx_eta=a, pm_eta=b) for a in (5, 15, 30) for b in (5, 20)]
BLOCKS = {
    "e1": [dict(M=10, seed=s) for s in [2026] + list(range(6001, 6030))],
    "small": [dict(M=10, seed=s, **SMALL) for s in range(9601, 9631)],
}
METHODS = {
    "e1": ["ACE-SQP", "NBI-SQP", "WS-SQP", "SR-NSGA-II", "SR-SMS-EMOA", "SMS-EMOA+S", "ACE-IP"],
    "small": ["ACE-SQP", "NBI-SQP", "AEC-SQP", "WS-SQP", "BCD-eps", "SR-NSGA-II", "SR-SMS-EMOA", "ACE-IP"],
    "small_var": ["NBI-SQP+act", "ACE-SQP w/o restart"],     # restart versus scalarization on the small tasks
}
BLOCKS["small_var"] = BLOCKS["small"]
STOCH = {"WS-SQP", "SR-NSGA-II", "SR-SMS-EMOA", "SMS-EMOA+S"}


# ------------------------------------------------------------------ interior-point solve of one eps-level
def solve_eps_ip(z0, eps, sc, cnt, max_evals, E_ref, use_grad=True, ftol=None, restarts=S.RESTARTS):
    """Drop-in replacement of sqp_core.solve_eps: same objective, constraints, closed-form gradients, scaling, and
    evaluation counter, solved by trust-constr (interior point for inequality constraints)."""
    lb, ub = S.bounds_z(sc)
    s = ub
    A = S.budget_jac(sc)

    def obj(y):
        cnt.tick(y)
        return S.model(y * s, sc)["E"] / E_ref

    def grad(y):
        cnt.tick(y)
        return S.energy_grad(y * s, sc) * s / E_ref

    def con(y):
        cnt.tick(y)
        z = y * s
        m = S.model(z, sc)
        return np.concatenate([1 - m["Tl"] / eps, 1 - (m["Tt"] + m["Tm"]) / eps, S.budget_values(z, sc)])

    def jac(y):
        cnt.tick(y)
        Jl, Jo = S.time_jacobians(y * s, sc)
        return np.vstack([-Jl * s / eps, -Jo * s / eps, A * s])

    # interior-point methods need a start strictly inside the bounds: push the warm start 1% of each range inside,
    # as IPOPT's default bound_push = 0.01 does; keep_feasible keeps the iterates inside (the rate needs B > 0)
    lo, hi = lb / s, ub / s
    push = 0.01 * (hi - lo)
    y = np.clip(np.clip(z0, lb, ub) / s, lo + push, hi - push)
    bnds = Bounds(lo, hi, keep_feasible=True)
    nlc = NonlinearConstraint(con, 0.0, np.inf, jac=jac, hess=BFGS())
    per_iter = 4

    class _R:
        status, nit = 9, 0
    res, nit, n0 = _R(), 0, cnt.n
    for _ in range(restarts + 1):
        left = max_evals - (cnt.n - n0)
        if left < per_iter:
            break
        try:
            r = sp_minimize(obj, y, jac=grad, hess=BFGS(), method="trust-constr", bounds=bnds, constraints=[nlc],
                            options=dict(maxiter=max(1, left // per_iter), gtol=1e-6, xtol=1e-10,
                                         initial_barrier_parameter=1e-3, verbose=0))
        except S.BudgetExceeded:
            if cnt.last is not None:
                y = np.clip(cnt.last, lb / s, ub / s)
            break
        y = np.clip(r.x, lo, hi)
        nit += r.nit
        res = _R()
        res.status = 0 if r.status in (1, 2) else 9        # 1: gtol, 2: xtol reached; 0: iteration limit
        if res.status == 0:
            break
    res.nit = nit
    return y * s, res, nit


def run_ace_ip(sc):
    old = M.solve_eps
    M.solve_eps = solve_eps_ip
    try:
        return M.run_ace(sc, 0, shape=SH, borrow=BR)
    finally:
        M.solve_eps = old


# ------------------------------------------------------------------ SMS-EMOA
def ops_sms():
    p = os.path.join(R, "config_v14.json")
    return json.load(open(p))["ops"] if os.path.exists(p) else {}


def run_sms(sc, seed, ops, repair):
    seeded = seed_population_exact(sc, M.POP, np.random.default_rng(seed))
    kw = dict(repair=SlackRepair()) if repair else {}
    alg = SMSEMOA(pop_size=M.POP, sampling=seeded, **kw, **M.ops_kwargs(ops))
    res = minimize(MECProblem(sc), alg, ("n_eval", M.TOTAL), seed=seed, verbose=False)
    return M.nondom(res.F)


# ------------------------------------------------------------------ one job
def job(a):
    name, kw, seed = a
    sc = Scenario(**kw)
    t0 = time.time()
    evals, conv = None, None
    if name == "ACE-IP":
        F, X, evals, st = run_ace_ip(sc)
        F = M.nondom(F)
        conv = (sum(x["status"] == 0 for x in st["levels"]), len(st["levels"]))
    elif name == "ACE-SQP w/o restart":
        F, X, evals, st = M.run_ace(sc, 0, shape=SH, borrow=BR, activation=False)
        F = M.nondom(F)
        conv = (sum(x["status"] == 0 for x in st["levels"]), len(st["levels"]))
    elif name in ("SR-SMS-EMOA", "SMS-EMOA+S"):
        ops = ops_sms().get(name)
        F = run_sms(sc, seed, ops, repair=(name == "SR-SMS-EMOA"))
        evals = M.TOTAL
    else:
        r = M.run_method(name, sc, seed, CFG)
        F, evals = r["F"], r.get("evals")
        st = r.get("sqp_stats")
        if st and "levels" in st:
            conv = (sum(x["status"] == 0 for x in st["levels"]), len(st["levels"]))
    return dict(name=name, kw=kw, seed=seed, F=F, time=time.time() - t0, evals=evals, conv=conv)


def tune_job(a):
    name, ops, s, seed = a
    sc = Scenario(M=10, seed=s)
    return name, json.dumps(ops), s, seed, run_sms(sc, seed, ops, repair=(name == "SR-SMS-EMOA"))


def pool_map(fn, jobs):
    out = []
    with Pool(PROCS, initializer=M.init_worker, maxtasksperchild=20) as p:
        for i, r in enumerate(p.imap_unordered(fn, jobs, chunksize=1)):
            out.append(r)
            if i % 25 == 0:
                print("  ", fn.__name__, i, "/", len(jobs), time.strftime("%H:%M:%S"), flush=True)
    return out


def do_tune():
    jobs = [(n, o, s, d) for n in ("SR-SMS-EMOA", "SMS-EMOA+S") for o in OPS for s in TUNE_SCEN for d in TUNE_SEEDS]
    out = pool_map(tune_job, jobs)
    hv = HV(ref_point=np.array([1.1, 1.1]))
    score = {}
    for s in TUNE_SCEN:
        sub = [o for o in out if o[2] == s]
        ref = M.nondom(np.vstack([o[4] for o in sub]))
        lo, hi = ref.min(0), ref.max(0)
        for o in sub:
            score.setdefault((o[0], o[1]), []).append(hv((o[4] - lo) / (hi - lo)))
    table = {f"{n}|{o}": float(np.mean(v)) for (n, o), v in score.items()}
    best = {n: json.loads(max(((o, np.mean(v)) for (m, o), v in score.items() if m == n), key=lambda t: t[1])[0])
            for n in ("SR-SMS-EMOA", "SMS-EMOA+S")}
    json.dump(dict(ops=best, tuning_mean_hv=table), open(os.path.join(R, "config_v14.json"), "w"), indent=1)
    print("tuned:", best, flush=True)


def do_block(b):
    jobs = [(n, kw, d) for kw in BLOCKS[b] for n in METHODS[b] for d in (SEEDS if n in STOCH else [0])]
    out = pool_map(job, jobs)
    pickle.dump(out, open(os.path.join(R, f"raw_v14_{b}.pkl"), "wb"))


def do_single():
    """Single operating point at (1 + delta) T* on the small-task scenarios (routine of experiments_v12.py), one
    scenario per worker, each solve timed sequentially inside its worker (indicative timings)."""
    import experiments_v12 as X12
    with Pool(PROCS, initializer=M.init_worker) as p:
        out = list(p.imap_unordered(X12.single_job, BLOCKS["small"], chunksize=1))
    pickle.dump(out, open(os.path.join(R, "raw_v14_single.pkl"), "wb"))


def do_single_seq():
    """The same single-operating-point routine, run sequentially in this process (no other load), for timing."""
    import experiments_v12 as X12
    out = [X12.single_job(kw) for kw in BLOCKS["small"]]
    pickle.dump(out, open(os.path.join(R, "raw_v14_single_seq.pkl"), "wb"))


def do_timing_small():
    """Sequential run time of ACE-SQP including both exact anchors (as in the paper), first ten small-task scenarios;
    each scenario is fresh, so the anchors are computed inside the timed region."""
    rows = []
    for kw in BLOCKS["small"][:10]:
        sc = Scenario(**kw)
        t0 = time.perf_counter(); M.latency_optimal(sc); tl = time.perf_counter() - t0
        t0 = time.perf_counter(); M.energy_optimal(sc); te = time.perf_counter() - t0
        t0 = time.perf_counter(); M.run_ace(sc, 0, shape=SH, borrow=BR); ta = time.perf_counter() - t0
        rows.append(dict(seed=kw["seed"], latency_anchor=tl, energy_anchor=te, ladder=ta, total=tl + te + ta))
    json.dump(rows, open(os.path.join(R, "timing_v14_small.json"), "w"), indent=1)


def do_timing():
    """Sequential timing (no other load), three scenarios per set, ACE-SQP and ACE-IP, two runs each."""
    rows = []
    for b in ("e1", "small"):
        for kw in BLOCKS[b][:3]:
            sc = Scenario(**kw)
            M.latency_optimal(sc); M.energy_optimal(sc)                      # anchors cached, as in the paper
            for name in ("ACE-SQP", "ACE-IP"):
                for _ in range(2):
                    t0 = time.time()
                    if name == "ACE-SQP":
                        M.run_ace(sc, 0, shape=SH, borrow=BR)
                    else:
                        run_ace_ip(sc)
                    rows.append(dict(block=b, seed=kw["seed"], name=name, time=time.time() - t0))
    json.dump(rows, open(os.path.join(R, "timing_v14.json"), "w"), indent=1)


if __name__ == "__main__":
    os.environ["OMP_NUM_THREADS"] = "1"
    which = sys.argv[1:] or ["tune", "e1", "small", "timing"]
    t0 = time.time()
    for b in which:
        if os.path.exists(os.path.join(R, f"v14_{b}.done")):
            print(b, "already done", flush=True)
            continue
        if b == "tune":
            do_tune()
        elif b == "timing":
            do_timing()
        elif b == "single":
            do_single()
        elif b == "single_seq":
            do_single_seq()
        elif b == "timing_small":
            do_timing_small()
        else:
            do_block(b)
        open(os.path.join(R, f"v14_{b}.done"), "w").write("ok")
        print(b, "done", round(time.time() - t0), "s", time.strftime("%H:%M:%S"), flush=True)
    print("ALL DONE", round(time.time() - t0), "s", flush=True)
