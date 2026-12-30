#!/usr/bin/env python3
"""
Recompute every number reported in the paper from the row-level result files.

usage: python paper_tables.py RESULTS_DIR OUT.json
Prints one compact line per table row; writes the full set to OUT.json.
"""
import glob, json, math, os, sys
from collections import Counter

R = sys.argv[1]
OUT = {}


def wilson(k, n):
    if n == 0:
        return [None, None]
    z = 1.96
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]


def rows_of(j):
    for k in ("items", "steps", "results", "trials", "rows"):
        if isinstance(j.get(k), list):
            return j[k]
    return []


def load(name):
    p = os.path.join(R, name + ".json")
    return json.load(open(p)) if os.path.exists(p) else None


def fr(x):
    return None if x is None else round(x, 3)


def blame(P, D):
    U = set().union(*D)
    return {"exact": int(any(P == R for R in D)),
            "misdir": int(bool(P - U)),
            "under": int(len(P) < min(len(R) for R in D)),
            "missed": int(not any(R <= P for R in D))}


def single_step(name, natural=False):
    """injected double faults (base_*) or natural failures (organic)."""
    j = load(name)
    if j is None:
        return None
    rows = [r for r in rows_of(j) if isinstance(r, dict) and not r.get("skipped")]
    dec = [r for r in rows if r.get("flipped") and r.get("minimal_decisive")]
    n_all, n = len(rows), len(dec)
    out = {"n_clean": n_all, "n": n, "flip": fr(n / n_all) if n_all else None}
    if not n:
        return out
    ide = 0; two = 0; uni = 0; nosingle = 0; mono = []
    meth = {m: Counter() for m in ("coupled", "indep", "anomaly", "shapley")}
    cnt = Counter()
    for r in dec:
        D = [set(x) for x in r["minimal_decisive"]]
        F = set(r.get("injected") or set().union(*D))
        ide += int(len(D) == 1 and D[0] == F)
        two += int(len(D) >= 2 and all(len(x) == 1 for x in D))
        uni += int(set().union(*D) == F)
        nosingle += int(min(len(x) for x in D) >= 2)
        if "monotone_ok" in r:
            mono.append(r["monotone_ok"])
        for m in ("coupled", "indep", "anomaly"):
            v = r.get(m + "_pred")
            if isinstance(v, list):
                P = set(v)
                b = blame(P, D)
                for k, x in b.items():
                    meth[m][k] += x
                meth[m]["vsF"] += int(P == F)
                meth[m]["n"] += 1
        if r.get("shapley_top1"):
            P = {r["shapley_top1"]}
            for k, x in blame(P, D).items():
                meth["shapley"][k] += x
            meth["shapley"]["n"] += 1
    out.update(two=fr(two / n), ident=fr(ide / n), ident_ci=wilson(ide, n),
               uncond=fr(ide / n_all), union=fr(uni / n),
               nosingle=fr(nosingle / n), nosingle_ci=wilson(nosingle, n),
               monotone_viol=(len(mono) - sum(mono)) if mono else None)
    for m, c in meth.items():
        if c["n"]:
            out[m] = {k: fr(c[k] / c["n"]) for k in ("exact", "misdir", "under", "missed")}
            if m != "shapley":
                out[m]["vsF"] = fr(c["vsF"] / c["n"])
    return out


TAG = {"q2vl2": "Qwen2-VL-2B", "q2vl7": "Qwen2-VL-7B", "q25vl7": "Qwen2.5-VL-7B",
       "q25vl32": "Qwen2.5-VL-32B", "q25vl72": "Qwen2.5-VL-72B", "idf3": "Idefics3-8B", "pix12": "Pixtral-12B"}

# ---------------------------------------------------------------- injected
inj = {}
for setting, pat in (("DocVQA", "base_docvqa_v3_%s"), ("Receipts", "base_cord_v3_%s"),
                     ("Web", "base_m2w_s4_c2_%s"), ("Web3", "base_m2w_s4_c3_%s")):
    for t in TAG:
        x = single_step(pat % t)
        if x:
            inj["%s|%s" % (setting, TAG[t])] = x
OUT["injected"] = inj

# ---------------------------------------------------------------- natural
nat = {}
for setting, pat in (("DocVQA", "base_docvqa_organic_%s"), ("Web3", "base_m2w_organic_%s")):
    for t in TAG:
        j = load(pat % t)
        if not j:
            continue
        rows = [r for r in rows_of(j) if isinstance(r, dict) and not r.get("skipped")]
        x = single_step(pat % t, natural=True)
        x["n_fail"] = len(rows)
        x["repairable"] = fr(x["n"] / len(rows)) if rows else None
        x["repairable_ci"] = wilson(x["n"], len(rows))
        nat["%s|%s" % (setting, TAG[t])] = x
# receipts natural: large veridical run, deployed 800 px, reference 1600 px
for t in ("q2vl2", "q2vl7", "q25vl7", "idf3"):
    j = load("veridL_cord_lo800_%s" % t)
    if not j:
        continue
    F = [r for r in j["rows"] if r.get("fails_at_lo")]
    dec = [r["dstar_by_ref"]["1600"]["Dstar"] for r in F if r["dstar_by_ref"]["1600"]["Dstar"]]
    ide = sum(d == [["struct", "visual"]] for d in dec)
    nat["Receipts|%s" % TAG[t]] = {"n_fail": len(F), "n": len(dec),
                                   "repairable": fr(len(dec) / len(F)) if F else None,
                                   "ident": fr(ide / len(dec)) if dec else None,
                                   "ident_ci": wilson(ide, len(dec)),
                                   "two": fr(sum(len(d) == 2 for d in dec) / len(dec)) if dec else None}
OUT["natural"] = nat

# ---------------------------------------------------------------- controlled charts
ctrl = {}
for f in sorted(glob.glob(os.path.join(R, "ctrl_*.json"))):
    b = os.path.basename(f)[5:-5]
    v, t = b.split("_", 1)
    j = json.load(open(f))
    rows = [r for r in j["rows"] if "clean_ok" in r]
    cl = [r for r in rows if r["clean_ok"]]
    dec = [r for r in cl if r["decisive"]]
    ide = sum(r["identifiable"] for r in dec)
    ctrl["%s|%s" % (v, TAG[t])] = {
        "n": len(rows), "clean": fr(len(cl) / len(rows)),
        "vflip": fr(sum(1 - r["vis_only_fault_ok"] for r in cl) / len(cl)),
        "sflip": fr(sum(1 - r["struct_only_fault_ok"] for r in cl) / len(cl)),
        "n_dec": len(dec), "ident": fr(ide / len(dec)) if dec else None,
        "ident_ci": wilson(ide, len(dec)),
        "two": fr(sum(r["n_minimal"] == 2 for r in dec) / len(dec)) if dec else None}
OUT["ctrl"] = ctrl

# ---------------------------------------------------------------- multi-step charts
chain = {}
for f in sorted(glob.glob(os.path.join(R, "chain_*.json"))):
    b = os.path.basename(f)[6:-5]
    j = json.load(open(f))
    s = j["summary"]
    fail = [r for r in j["rows"] if r.get("clean_ok") and r.get("fail")]
    chain[b] = {k: fr(s[k]) if isinstance(s[k], float) else s[k] for k in s}
    chain[b]["n_ep"] = len(j["rows"])
    if fail:
        chain[b]["monotone_viol"] = sum(1 - r["monotone"] for r in fail)
OUT["chain"] = chain

judge = {}
for f in sorted(glob.glob(os.path.join(R, "judge*.json"))):
    s = json.load(open(f))["summary"]
    judge[os.path.basename(f)[:-5]] = {k: fr(v) if isinstance(v, float) else v for k, v in s.items()}
OUT["judge"] = judge

m2wms = {}
for f in sorted(glob.glob(os.path.join(R, "m2wms_*.json"))):
    j = json.load(open(f))
    s = j["summary"]
    m2wms[os.path.basename(f)[6:-5]] = {k: fr(v) if isinstance(v, float) else v for k, v in s.items()}
OUT["m2wms"] = m2wms

stoch = {}
for f in sorted(glob.glob(os.path.join(R, "stochsum_*.json"))):
    stoch[os.path.basename(f)[9:-5]] = json.load(open(f))
OUT["stoch"] = stoch

verid = {}
for f in sorted(glob.glob(os.path.join(R, "verid_docvqa_*.json"))) + \
        sorted(glob.glob(os.path.join(R, "veridL_cord_*.json"))):
    b = os.path.basename(f)[:-5]
    if b[-3:-1] == "_s":
        continue
    verid[b] = json.load(open(f))["summary"]
OUT["verid"] = verid

json.dump(OUT, open(sys.argv[2], "w"), indent=1)
print("ok", {k: len(v) for k, v in OUT.items()})
