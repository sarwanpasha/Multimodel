"""
Multi-step chart episodes with error propagation.
=================================================

An episode has T steps.  Each step shows a bar chart (image channel) and a
table (structured channel) in one of the chart_ctrl.py formats.  The agent's
plan is chained: the item looked up at step t+1 is chosen from the value read
at step t (item index = value mod n_{t+1}), so a misread early in the episode
changes which item every later step queries.  The episode succeeds when the
final read equals the final value of the true chain.

Faults use the swap mechanism of chart_ctrl.py: at a faulted step a corrupted
channel reports the decoy item's entry for the item the true chain queries.
Faults hit both channels at each of --n_fault_steps steps, so the corrupted
set F has k = 2 * n_fault_steps sites.  For each failing episode all 2^k
restorations are run (with caching), giving the exact minimal decisive family
D* across steps.  We also record the size-ordered search (Coupled), the
all-minimal-at-smallest-size variant, independent ablation, the number of
reader calls each needs and wall time, and the full trace for the judge pass.
"""
import argparse, itertools, json, random, time
import numpy as np

import chart_split as CS
import chart_ctrl as CC

CHANNELS = ("visual", "struct")


def make_episode(seed, T, info):
    rng = random.Random(seed)
    steps = [CC.make_item(seed * 1000 + t) for t in range(T)]
    start = rng.randrange(len(steps[0]["names"]))
    return {"steps": steps, "start": start, "info": info, "seed": seed}


def true_chain(ep):
    idx, out = ep["start"], []
    for t, it in enumerate(ep["steps"]):
        if t > 0:
            idx = out[-1][1] % len(it["names"])
        out.append((idx, it["values"][idx]))
    return out


def step_view(it, q_idx, true_idx, faulted, info):
    """Copy of step item that queries q_idx; a fault swaps the true target
    with the step's decoy (chosen != true target)."""
    v = dict(it)
    v["tgt"] = true_idx
    dec = it["dec"] if it["dec"] != true_idx else (true_idx + 1) % len(it["names"])
    v["dec"] = dec
    others = [i for i in range(len(it["names"])) if i not in (true_idx, dec)]
    v["dec2"] = it["dec2"] if it.get("dec2") in others else others[0]
    return v, q_idx


class Runner:
    def __init__(self, reader, ep, faults, info, gen_kwargs=None):
        self.reader, self.ep, self.info = reader, ep, info
        self.faults = faults          # {t: set(channels)}
        self.truth = true_chain(ep)
        self.cache, self.imgs = {}, {}
        self.calls = 0
        self.gk = gen_kwargs

    def read(self, t, q_idx, faulted):
        key = (t, q_idx, tuple(sorted(faulted)))
        if key in self.cache:
            return self.cache[key]
        it = self.ep["steps"][t]
        true_idx = self.truth[t][0]
        v, _ = step_view(it, q_idx, true_idx, faulted, self.info)
        ik = (t, "visual" in faulted)
        if ik not in self.imgs:
            sub = {}
            self.imgs[ik] = CC.image_of(v, self.info, "visual" in faulted, sub)
        table = CC.table_of(v, self.info, "struct" in faulted)
        name = it["names"][q_idx]
        self.calls += 1
        val = CC.ask(self.reader, self.imgs[ik], table, name, self.info, self.gk)
        self.cache[key] = val
        return val

    def run(self, restored=frozenset()):
        idx, reads = self.ep["start"], []
        for t, it in enumerate(self.ep["steps"]):
            if t > 0:
                if reads[-1][1] is None:
                    return None, reads
                idx = reads[-1][1] % len(it["names"])
            f = set(self.faults.get(t, ())) - {c for (s, c) in restored if s == t}
            reads.append((idx, self.read(t, idx, f)))
        return reads[-1][1], reads



def responsibility(F, win):
    """Repair-restricted degree of responsibility of every corrupted site.

    win maps each nonempty restoration set S (a frozenset of sites) to 1 if
    restoring S repairs the failure.  A site x is critical under a contingency
    W (a set of other corrupted sites that are restored) when restoring W
    leaves the failure and restoring W plus x repairs it; dr(x) = 1/(1 + min |W|)
    over such W, and 0 if there is none.  This direct form needs no
    monotonicity.  The closed form 1/min{|R| : R minimal repair, x in R} is
    returned alongside it; the two agree whenever repair is monotone."""
    w = dict(win)
    w[frozenset()] = 0
    good = [S for S, v in w.items() if v]
    dmin = [S for S in good if not any(Q < S for Q in good)]
    direct, closed = {}, {}
    for x in sorted(F):
        rest = sorted(set(F) - {x})
        k = None
        for r in range(0, len(rest) + 1):
            for W in itertools.combinations(rest, r):
                W = frozenset(W)
                if not w.get(W, 0) and w.get(W | {x}, 0):
                    k = r
                    break
            if k is not None:
                break
        direct[x] = 0.0 if k is None else 1.0 / (1 + k)
        sizes = [len(R) for R in dmin if x in R]
        closed[x] = 1.0 / min(sizes) if sizes else 0.0
    return direct, closed


def site_key(x):
    return "%s:%s" % x


def subsets(F):
    F = sorted(F)
    return [frozenset(c) for r in range(len(F) + 1)
            for c in itertools.combinations(F, r)]


def run_episode(reader, args, seed):
    ep = make_episode(seed, args.T, args.info)
    truth = true_chain(ep)
    answer = truth[-1][1]
    rng = random.Random(seed * 7 + 3)
    if args.fault_steps == "early":
        fsteps = list(range(args.n_fault_steps))
    else:
        fsteps = sorted(rng.sample(range(args.T), args.n_fault_steps))
    faults = {t: set(CHANNELS) for t in fsteps}
    F = frozenset((t, c) for t in fsteps for c in CHANNELS)

    clean = Runner(reader, ep, {}, args.info)
    y0, reads0 = clean.run()
    out = {"seed": seed, "T": args.T, "info": args.info, "fault_steps": fsteps,
           "answer": answer, "truth": truth}
    if y0 != answer:
        out["clean_ok"] = 0
        out["clean_reads"] = reads0
        return out
    out["clean_ok"] = 1

    R = Runner(reader, ep, faults, args.info)
    y, reads = R.run()
    out["faulted_reads"] = reads
    out["fail"] = int(y != answer)
    if not out["fail"]:
        out["calls"] = R.calls
        return out

    # first diverging step of the faulted trace (Who&When-style "when")
    div = next((t for t, (a, b) in enumerate(zip(reads, truth)) if a != b), None)
    out["first_divergence"] = div

    # full enumeration
    t0, c0 = time.time(), R.calls
    win = {}
    for S in subsets(F):
        if not S:
            continue
        win[S] = int(R.run(S)[0] == answer)
    t_enum, calls_enum = time.time() - t0, R.calls - c0
    good = [S for S, w in win.items() if w]
    out["decisive_sets"] = sorted(sorted(site_key(x) for x in S) for S in good)
    _dd, _dc = responsibility(F, win)
    out["dr_direct"] = {site_key(x): v for x, v in _dd.items()}
    out["dr_closed"] = {site_key(x): v for x, v in _dc.items()}
    out["dr_agree"] = int(all(abs(_dd[x] - _dc[x]) < 1e-9 for x in _dd))
    Dm = [S for S in good if not any(Q < S for Q in good)]
    out["n_good"] = len(good)
    out["monotone"] = int(all(win.get(Q, 0) for S in good for Q in subsets(F)
                              if S < Q))
    out["Dstar"] = [sorted(map(list, S)) for S in Dm]
    out["Dstar_sizes"] = sorted(len(S) for S in Dm)
    out["identifiable"] = int(Dm == [F])
    out["union_Dstar"] = sorted(map(list, set().union(*Dm))) if Dm else []
    out["union_eq_F"] = int(bool(Dm) and set().union(*Dm) == set(F))
    out["Dstar_steps"] = sorted({t for S in Dm for (t, c) in S})
    out["enum_seconds"] = t_enum
    out["enum_calls_uncached"] = calls_enum
    out["enum_interventions"] = len(subsets(F)) - 1

    # size-ordered search (Coupled): interventions it issues before stopping
    tried, cpl, cpl_all = 0, None, []
    for size in range(1, len(F) + 1):
        level = [S for S in subsets(F) if len(S) == size]
        hits = []
        for S in level:
            tried += 1
            if win[S]:
                hits.append(S)
                if cpl is None:
                    cpl = S
        if hits:
            cpl_all = hits
            break
    out["coupled_interventions"] = tried
    out["coupled_pred"] = sorted(map(list, cpl)) if cpl else []
    out["coupled_in_Dstar"] = int(cpl in Dm) if cpl else 0
    out["coupled_eq_F"] = int(cpl == F) if cpl else 0
    # family recovery of the all-at-smallest-size variant
    A, B = set(cpl_all), set(Dm)
    out["family_precision"] = len(A & B) / len(A) if A else 0.0
    out["family_recall"] = len(A & B) / len(B) if B else 0.0
    out["family_exact"] = int(A == B)
    # independent ablation: singletons that recover, else predict F
    singles = [S for S in subsets(F) if len(S) == 1 and win[S]]
    ind = singles[-1] if singles else frozenset()
    out["indep_pred"] = sorted(map(list, ind))
    out["indep_in_Dstar"] = int(ind in Dm)
    out["calls"] = R.calls
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2-VL-7B-Instruct")
    ap.add_argument("--info", default="codedup", choices=CC.VARIANTS)
    ap.add_argument("--T", type=int, default=5)
    ap.add_argument("--n_fault_steps", type=int, default=2)
    ap.add_argument("--fault_steps", default="random", choices=["random", "early"])
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    reader = CS.Reader(a.model, device="cuda")
    rows, t0 = [], time.time()
    for i in range(a.episodes):
        try:
            rows.append(run_episode(reader, a, a.seed + i))
        except Exception as e:
            rows.append({"seed": a.seed + i,
                         "error": "%s: %s" % (type(e).__name__, str(e)[:160])})
        if i % 20 == 0:
            print("[%d] %.1f min" % (i, (time.time() - t0) / 60), flush=True)
    ok = [r for r in rows if r.get("clean_ok")]
    fail = [r for r in ok if r.get("fail")]

    def m(k, rs=fail):
        v = [r[k] for r in rs if k in r and r[k] is not None]
        return float(np.mean(v)) if v else None
    summ = {"n": len(rows), "clean_acc": len(ok) / max(1, len(rows)),
            "fail_rate": len(fail) / max(1, len(ok)), "n_fail": len(fail),
            "identifiable": m("identifiable"),
            "identifiable_ci": CS.wilson(sum(r["identifiable"] for r in fail), len(fail)) if fail else None,
            "union_eq_F": m("union_eq_F"), "monotone": m("monotone"),
            "coupled_in_Dstar": m("coupled_in_Dstar"), "coupled_eq_F": m("coupled_eq_F"),
            "indep_in_Dstar": m("indep_in_Dstar"),
            "family_precision": m("family_precision"), "family_recall": m("family_recall"),
            "family_exact": m("family_exact"),
            "mean_Dstar_size": float(np.mean([len(r["Dstar"]) for r in fail])) if fail else None,
            "mixed_size_families": float(np.mean([len(set(r["Dstar_sizes"])) > 1 for r in fail])) if fail else None,
            "multi_step_Dstar": float(np.mean([len(r["Dstar_steps"]) > 1 for r in fail])) if fail else None,
            "enum_interventions": m("enum_interventions"),
            "coupled_interventions": m("coupled_interventions"),
            "enum_seconds": m("enum_seconds"), "mean_calls": m("calls", ok)}
    json.dump({"args": vars(a), "summary": summ, "rows": rows}, open(a.out, "w"))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
