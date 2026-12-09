"""
Analysis of experiments_v14.py (small tasks; SMS-EMOA and interior-point baselines on E1).
Indicators as in the paper: per scenario, the reference front is the non-dominated union of all methods and runs of
the block, objectives are normalized by its extreme points, HV uses the reference point (1.1, 1.1), HV_2T* is the HV
of the region J1 <= 2T*, stochastic methods are averaged over their five runs, and ACE-SQP is compared with every
other method by the one-sided Wilcoxon signed-rank test over scenarios with Holm correction.
Energy savings within (1 + delta) T* are relative to the latency anchor x_lat (every UD at f_max), as in Table 4.
Output: results/summary_v14.json and a printed summary.
"""
import json, os, pickle
import numpy as np
from scipy.stats import wilcoxon
import methods as M
from model import Scenario, latency_optimal, objectives, components, SlackRepair, MECProblem
from analysis import metric_fns, holm, HV_

R = M.RESULTS
PROP = "ACE-SQP"


def hv_low(F, ref, T, fac=2.0):
    r = ref[ref[:, 0] <= fac * T]
    lo = np.array([T, r[:, 1].min()]); hi = np.array([fac * T, r[:, 1].max()])
    G = F[F[:, 0] <= fac * T]
    return float(HV_((G - lo) / (hi - lo))) if len(G) else 0.0


def min_e(F, x):
    ok = F[F[:, 0] <= x * (1 + 1e-6), 1]
    return ok.min() if len(ok) else np.nan


def analyze(block):
    out = pickle.load(open(os.path.join(R, f"raw_v14_{block}.pkl"), "rb"))
    extra = os.path.join(R, f"raw_v14_{block}_var.pkl")
    if os.path.exists(extra):                       # restart variants share the reference front of the block
        out = out + pickle.load(open(extra, "rb"))
    scen = sorted({o["kw"]["seed"] for o in out})
    names = list(dict.fromkeys(o["name"] for o in out))
    per = {n: {k: [] for k in ("HV", "IGD", "HVlow", "s10", "s25", "r10", "r25", "evals", "time")} for n in names}
    info = dict(T_star=[], E_lat=[], idle=[], E_star=[], repair_gain=[])
    for s in scen:
        sub = [o for o in out if o["kw"]["seed"] == s]
        sc = Scenario(**sub[0]["kw"])
        T, x_lat = latency_optimal(sc)
        E0 = float(objectives(x_lat[None], sc)[0, 1])
        c = components(x_lat[None], sc)
        info["T_star"].append(T); info["E_lat"].append(E0); info["idle"].append(int((c["P"][0] < 1e-3).sum()))
        E_rep = float(objectives(SlackRepair()._do(MECProblem(sc), x_lat[None].copy()), sc)[0, 1])   # Prop. 3 on x_lat
        info["repair_gain"].append(100 * (1 - E_rep / E0))
        ref = M.nondom(np.vstack([o["F"] for o in sub]))
        info["E_star"].append(float(ref[:, 1].min()))
        ev, _ = metric_fns(ref)
        for n in names:
            runs = [o for o in sub if o["name"] == n]
            hv_igd = [ev(o["F"]) for o in runs]
            per[n]["HV"].append(np.mean([h for h, _ in hv_igd]))
            per[n]["IGD"].append(np.mean([g for _, g in hv_igd]))
            per[n]["HVlow"].append(np.mean([hv_low(o["F"], ref, T) for o in runs]))
            per[n]["s10"].append(np.mean([100 * (1 - min_e(o["F"], 1.10 * T) / E0) for o in runs]))
            per[n]["s25"].append(np.mean([100 * (1 - min_e(o["F"], 1.25 * T) / E0) for o in runs]))
            per[n]["r10"].append(np.mean([100 * (1 - min_e(o["F"], 1.10 * T) / E_rep) for o in runs]))
            per[n]["r25"].append(np.mean([100 * (1 - min_e(o["F"], 1.25 * T) / E_rep) for o in runs]))
            per[n]["evals"].append(np.mean([o["evals"] or M.TOTAL for o in runs]))
            per[n]["time"].extend([o["time"] for o in runs])
    others = [n for n in names if n != PROP]
    p_hv = dict(zip(others, holm([1.0 if np.allclose(np.subtract(per[PROP]["HV"], per[n]["HV"]), 0)
                                  else wilcoxon(per[PROP]["HV"], per[n]["HV"], alternative="greater").pvalue for n in others])))
    p_low = dict(zip(others, holm([1.0 if np.allclose(np.subtract(per[PROP]["HVlow"], per[n]["HVlow"]), 0)
                                   else wilcoxon(per[PROP]["HVlow"], per[n]["HVlow"], alternative="greater").pvalue for n in others])))
    tab = {}
    for n in names:
        d = per[n]
        tab[n] = dict(HV=float(np.mean(d["HV"])), HV_sd=float(np.std(d["HV"], ddof=1)), HVlow=float(np.mean(d["HVlow"])),
                      IGD=float(np.mean(d["IGD"])), save10=float(np.nanmean(d["s10"])), save25=float(np.nanmean(d["s25"])),
                      save10_repaired=float(np.nanmean(d["r10"])), save25_repaired=float(np.nanmean(d["r25"])),
                      reached10=int(np.sum(~np.isnan(d["s10"]))), evals=float(np.mean(d["evals"])),
                      time_median=float(np.median(d["time"])),
                      ace_wins_HV=None if n == PROP else int(np.sum(np.array(per[PROP]["HV"]) > np.array(d["HV"]))),
                      p_HV=None if n == PROP else float(p_hv[n]), p_HVlow=None if n == PROP else float(p_low[n]))
    conv = {n: [o["conv"] for o in out if o["name"] == n and o["conv"]] for n in names}
    conv = {n: float(sum(a for a, _ in v) / max(1, sum(b for _, b in v))) for n, v in conv.items() if v}
    inf = dict(n_scen=len(scen), T_star_mean=float(np.mean(info["T_star"])), T_star_min=float(np.min(info["T_star"])),
               T_star_max=float(np.max(info["T_star"])), E_lat_mean=float(np.mean(info["E_lat"])),
               idle_mean=float(np.mean(info["idle"])), scen_with_idle=int(np.sum(np.array(info["idle"]) > 0)),
               repair_gain_mean=float(np.mean(info["repair_gain"])),
               conv_share=conv)
    return dict(table=tab, info=inf)


if __name__ == "__main__":
    res = {b: analyze(b) for b in ("e1", "small") if os.path.exists(os.path.join(R, f"raw_v14_{b}.pkl"))}
    p = os.path.join(R, "timing_v14.json")
    if os.path.exists(p):
        rows = json.load(open(p))
        res["timing"] = {f"{b}|{n}": float(np.median([r["time"] for r in rows if r["block"] == b and r["name"] == n]))
                         for b in ("e1", "small") for n in ("ACE-SQP", "ACE-IP")}
    p = os.path.join(R, "timing_v14_small.json")
    if os.path.exists(p):
        rows = json.load(open(p))
        res["timing_small"] = {k: float(np.median([r[k] for r in rows])) for k in ("latency_anchor", "energy_anchor", "ladder", "total")}
    p = os.path.join(R, "config_v14.json")
    if os.path.exists(p):
        res["sms_ops"] = json.load(open(p))["ops"]
    p = os.path.join(R, "raw_v14_single_seq.pkl")               # sequential timings (preferred)
    if not os.path.exists(p):
        p = os.path.join(R, "raw_v14_single.pkl")
    if os.path.exists(p):
        sg = pickle.load(open(p, "rb"))
        res["single_small"] = {}
        for d in (0.05, 0.10, 0.25):
            for act in (False, True):
                pts = [(o["E0"], q) for o in sg for q in o["pts"] if q["delta"] == d and q["act"] == act]
                res["single_small"][f"{d}|{'restart' if act else 'no restart'}"] = dict(
                    time_median_ms=float(1000 * np.median([q["time"] for _, q in pts])),
                    time_max_ms=float(1000 * np.max([q["time"] for _, q in pts])),
                    vs_ladder_pct=float(np.mean([100 * (q["E"] / q["ladder"] - 1) for _, q in pts])),
                    worse_than_ladder_1pct=int(np.sum([q["E"] > 1.01 * q["ladder"] for _, q in pts])))
        res["single_small"]["ladder_time_median_s"] = float(np.median([o["t_ace"] for o in sg]))
    json.dump(res, open(os.path.join(R, "summary_v14.json"), "w"), indent=1)
    for b in ("e1", "small"):
        if b not in res:
            continue
        print(f"\n=== {b}  {res[b]['info']}")
        print(f"{'method':14s} {'HV':>7s} {'sd':>6s} {'HV2T*':>7s} {'IGD+':>7s} {'s10%':>6s} {'s25%':>6s} {'reach':>5s} "
              f"{'evals':>7s} {'t_med':>6s} {'wins':>4s} {'p_HV':>8s} {'p_low':>8s}")
        for n, d in res[b]["table"].items():
            print(f"{n:14s} {d['HV']:7.4f} {d['HV_sd']:6.4f} {d['HVlow']:7.4f} {d['IGD']:7.4f} {d['save10']:6.1f} {d['save25']:6.1f} "
                  f"{d['reached10']:5d} {d['evals']:7.0f} {d['time_median']:6.2f} {str(d['ace_wins_HV']):>4s} "
                  f"{(d['p_HV'] if d['p_HV'] is not None else float('nan')):8.1e} {(d['p_HVlow'] if d['p_HVlow'] is not None else float('nan')):8.1e}")
    print("\ntiming (sequential, median s):", res.get("timing"), "\nSMS-EMOA ops:", res.get("sms_ops"))
    for b in ("e1", "small"):
        if b in res:
            print(b, "savings vs repaired anchor (+10%, +25%):",
                  {n: (round(d["save10_repaired"], 1), round(d["save25_repaired"], 1)) for n, d in res[b]["table"].items()},
                  "| repair gain at T* %:", round(res[b]["info"]["repair_gain_mean"], 2))
    print("single operating point (small tasks):", json.dumps(res.get("single_small"), indent=1))
