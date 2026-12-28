"""
Stochastic D*: recovery-probability thresholds over sampled runs.
================================================================

Input: chart_ctrl.py runs with --temp > 0 --reps N (draws per restoration set)
and, optionally, the greedy run of the same model and variant (--greedy).
For a threshold tau, restoration R "recovers" when the fraction of draws that
return the true value is >= tau.  A trial is decisive when restoring
everything recovers and restoring nothing does not; D*_tau is the family of
minimal recovering sets.  We report the decisive count, identifiability
(D*_tau == {F}), the share of trials whose D*_tau is unchanged across the
thresholds, and agreement with the greedy D* on the same seeds.
"""
import argparse, json, glob
import numpy as np

FULL = "struct,visual"


def dstar(p, tau):
    if p.get(FULL, 0) < tau or p.get("none", 0) >= tau:
        return None
    good = [frozenset(k.split(",")) for k, v in p.items() if k != "none" and v >= tau]
    return sorted(sorted(R) for R in good if not any(Q < R for Q in good))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", nargs="+", required=True)
    ap.add_argument("--greedy", default=None)
    ap.add_argument("--taus", default="0.5,0.7,0.9")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    taus = [float(t) for t in a.taus.split(",")]
    greedy = {}
    if a.greedy:
        for r in json.load(open(a.greedy))["rows"]:
            if r.get("decisive"):
                greedy[r["seed"]] = r["minimal_decisive"]
    res = {}
    for f in sum([glob.glob(x) for x in a.inp], []):
        D = json.load(open(f))
        rows = [r for r in D["rows"] if "draws" in r]
        per = {}
        stable = []
        for r in rows:
            p = {k: float(np.mean([v == r["truth"] for v in vs])) for k, vs in r["draws"].items()}
            ds = {t: dstar(p, t) for t in taus}
            r["_ds"] = ds
            got = [json.dumps(ds[t]) for t in taus if ds[t] is not None]
            if got:
                stable.append(int(len(set(got)) == 1 and len(got) == len(taus)))
        for t in taus:
            dec = [r for r in rows if r["_ds"][t] is not None]
            ide = [int(r["_ds"][t] == [["struct", "visual"]]) for r in dec]
            agree = [int(r["_ds"][t] == greedy[r["seed"]]) for r in dec if r["seed"] in greedy]
            per[str(t)] = {"n_decisive": len(dec),
                           "identifiable": float(np.mean(ide)) if ide else None,
                           "agree_greedy": float(np.mean(agree)) if agree else None,
                           "n_agree_base": len(agree)}
        res[f.split("/")[-1]] = {"args": D["args"], "n": len(rows), "by_tau": per,
                                 "stable_across_taus": float(np.mean(stable)) if stable else None}
    json.dump(res, open(a.out, "w"), indent=1)
    for k, v in res.items():
        print(k, v["n"], v["stable_across_taus"], json.dumps(v["by_tau"]))


if __name__ == "__main__":
    main()
