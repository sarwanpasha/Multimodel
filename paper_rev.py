#!/usr/bin/env python3
"""
Additional analyses over saved result files (no model calls).

  * natural failures with the corrupted set defined by the readings that differ
    from their references (DocVQA: the transcript is excluded from F when the
    low- and high-resolution transcripts are identical);
  * natural versus injected identifiability: per-reader Fisher exact tests with
    Holm correction, Mantel-Haenszel pooled odds ratios with item-clustered
    bootstrap intervals (items are shared across readers and conditions);
  * exclusion flow per setting and reader;
  * repair-restricted responsibility computed directly from the decisive sets,
    and its agreement with the closed form 1/min|R|;
  * Shapley attribution scored as the set of channels with positive value;
  * language-model judges with partial credit and trivial baselines.

usage: python paper_rev.py RESULTS_DIR [REV_DIR] > report.json
"""
import glob, itertools, json, math, os, random, sys
from collections import Counter, defaultdict

import numpy as np
from scipy.stats import fisher_exact

R = sys.argv[1]
REV = sys.argv[2] if len(sys.argv) > 2 else None
OUT = {}
TAG = {"q2vl2": "Qwen2-VL-2B", "q2vl7": "Qwen2-VL-7B", "q25vl7": "Qwen2.5-VL-7B",
       "q25vl32": "Qwen2.5-VL-32B", "q25vl72": "Qwen2.5-VL-72B", "idf3": "Idefics3-8B", "pix12": "Pixtral-12B"}


def load(p):
    return json.load(open(p)) if os.path.exists(p) else None


def rows_of(j):
    for k in ("items", "steps", "results", "trials", "rows"):
        if isinstance(j.get(k), list):
            return j[k]
    return []


def wilson(k, n):
    if n == 0:
        return [None, None]
    z = 1.96
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0] * len(ps), 0.0
    m = len(ps)
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[i]))
        adj[i] = run
    return adj


def ident(D, F):
    return int(len(D) == 1 and set(D[0]) == set(F))


# ------------------------------------------------------- per-item records
def inj_items(name):
    j = load(os.path.join(R, name + ".json"))
    if not j:
        return None
    out = []
    for r in rows_of(j):
        if r.get("skipped") or not r.get("flipped") or not r.get("minimal_decisive"):
            continue
        F = r.get("injected") or sorted(set().union(*map(set, r["minimal_decisive"])))
        out.append((r.get("ds_index"), ident(r["minimal_decisive"], F)))
    return out


def nat_docvqa(name, refine):
    j = load(os.path.join(R, name + ".json"))
    if not j:
        return None
    out = []
    for r in rows_of(j):
        if r.get("skipped") or not r.get("flipped") or not r.get("minimal_decisive"):
            continue
        F = ["struct", "visual"]
        if refine and r.get("transcripts_equal"):
            F = ["visual"]
        out.append((r.get("ds_index"), ident(r["minimal_decisive"], F)))
    return out


def nat_web(name):
    j = load(os.path.join(R, name + ".json"))
    if not j:
        return None
    return [(r.get("ds_index"), ident(r["minimal_decisive"], r["injected"]))
            for r in rows_of(j) if not r.get("skipped") and r.get("flipped")
            and r.get("minimal_decisive")]


def nat_cord(t):
    j = load(os.path.join(R, "veridL_cord_lo800_%s.json" % t))
    if not j:
        return None
    out = []
    for r in j["rows"]:
        if not r.get("fails_at_lo"):
            continue
        D = r["dstar_by_ref"]["1600"]["Dstar"]
        if D:
            out.append((r["i"], int(D == [["struct", "visual"]])))
    return out


def mh_or(strata):
    num = den = 0.0
    for nat, inj in strata:
        a = sum(nat); b = len(nat) - a; c = sum(inj); d = len(inj) - c
        n = a + b + c + d
        if n == 0:
            continue
        num += a * d / n
        den += b * c / n
    return num / den if den > 0 else float("inf")


def compare(setting, pairs, B=2000, seed=0):
    """pairs: {reader: (natural items, injected items)}, items = [(id, ident)]."""
    res = {"per_reader": {}}
    ps = []
    for rd, (nat, inj) in pairs.items():
        a = sum(x for _, x in nat); n1 = len(nat)
        c = sum(x for _, x in inj); n2 = len(inj)
        p = fisher_exact([[a, n1 - a], [c, n2 - c]])[1]
        ps.append(p)
        res["per_reader"][rd] = {"nat": [a, n1], "inj": [c, n2], "p": round(p, 4)}
    for (rd, v), q in zip(res["per_reader"].items(), holm(ps)):
        v["p_holm"] = round(q, 4)
    strata = [([x for _, x in nat], [x for _, x in inj]) for nat, inj in pairs.values()]
    res["mh_or"] = round(mh_or(strata), 3)
    # item-clustered bootstrap: resample item ids shared across readers/conditions
    ids = sorted({i for nat, inj in pairs.values() for i, _ in nat + inj}, key=str)
    rng = random.Random(seed)
    boots = []
    for _ in range(B):
        w = Counter(rng.choice(ids) for _ in ids)
        st = []
        for nat, inj in pairs.values():
            st.append(([x for i, x in nat for _ in range(w.get(i, 0))],
                       [x for i, x in inj for _ in range(w.get(i, 0))]))
        o = mh_or(st)
        if math.isfinite(o):
            boots.append(o)
    if boots:
        res["mh_or_ci"] = [round(float(np.percentile(boots, 2.5)), 3),
                           round(float(np.percentile(boots, 97.5)), 3)]
        res["boot_p_or_le_1"] = round(float(np.mean([b <= 1 for b in boots])), 4)
        res["n_boot_finite"] = len(boots)
    return res


cmp = {}
d = {}
for t in ("q2vl7", "q25vl7", "idf3"):
    nat = nat_docvqa("base_docvqa_organic_%s" % t, refine=False)
    inj = inj_items("base_docvqa_v3_%s" % t)
    if nat and inj:
        d[TAG[t]] = (nat, inj)
cmp["DocVQA"] = compare("DocVQA", d)
d = {}
for t in ("q2vl7", "q25vl7", "idf3"):
    nat = nat_docvqa("base_docvqa_organic_%s" % t, refine=True)
    inj = inj_items("base_docvqa_v3_%s" % t)
    if nat and inj:
        d[TAG[t]] = (nat, inj)
cmp["DocVQA_refinedF"] = compare("DocVQA_refinedF", d)
d = {}
for t in ("q25vl72",):
    nat = nat_docvqa("base_docvqa_organic_%s" % t, refine=False)
    inj = inj_items("base_docvqa_v3_%s" % t)
    if nat and inj:
        d[TAG[t]] = (nat, inj)
cmp["DocVQA_72B"] = compare("DocVQA_72B", d)
d = {}
for t in ("q2vl2", "q2vl7", "q25vl7", "idf3"):
    nat = nat_cord(t)
    inj = inj_items("base_cord_v3_%s" % t)
    if nat and inj:
        d[TAG[t]] = (nat, inj)
cmp["Receipts"] = compare("Receipts", d)
d = {}
for t in ("q2vl7", "q25vl7"):
    nat = nat_web("base_m2w_organic_%s" % t)
    inj = inj_items("base_m2w_s4_c3_%s" % t)
    if nat and inj:
        d[TAG[t]] = (nat, inj)
cmp["Web3"] = compare("Web3", d)
OUT["natural_vs_injected"] = cmp

# transcripts identical in natural DocVQA
te = {}
for t in ("q2vl7", "q25vl7", "q25vl72", "idf3"):
    j = load(os.path.join(R, "base_docvqa_organic_%s.json" % t))
    if not j:
        continue
    rs = [r for r in rows_of(j) if not r.get("skipped") and r.get("flipped")]
    te[TAG[t]] = {"repairable": len(rs), "transcripts_equal": sum(int(r.get("transcripts_equal", 0)) for r in rs)}
OUT["docvqa_natural_transcripts_equal"] = te

# ------------------------------------------------------- exclusion flow
flow = {}
for f in sorted(glob.glob(os.path.join(R, "base_*.json"))):
    j = load(f)
    s = j.get("summary", {})
    rows = rows_of(j)
    sk = Counter(r.get("reason", "?") if r.get("skipped") else "kept" for r in rows)
    kept = [r for r in rows if not r.get("skipped")]
    flow[os.path.basename(f)[5:-5]] = {
        "records": len(rows), "kept": len(kept),
        "flipped": sum(1 for r in kept if r.get("flipped")),
        "skips": {k: v for k, v in sk.items() if k != "kept"}}
OUT["exclusion_flow"] = flow

# ------------------------------------------------------- responsibility (3 channels)
def resp_direct(F, dec):
    win = {frozenset(S): 1 for S in dec}
    out = {}
    for x in F:
        rest = [y for y in F if y != x]
        k = None
        for r in range(0, len(rest) + 1):
            for W in itertools.combinations(rest, r):
                W = frozenset(W)
                if not win.get(W, 0) and win.get(W | {x}, 0):
                    k = r
                    break
            if k is not None:
                break
        out[x] = 0.0 if k is None else 1.0 / (1 + k)
    return out


def resp_closed(F, D):
    out = {}
    for x in F:
        s = [len(R_) for R_ in D if x in R_]
        out[x] = 1.0 / min(s) if s else 0.0
    return out


resp = {}
for f in sorted(glob.glob(os.path.join(R, "base_m2w_*c3*.json")) + glob.glob(os.path.join(R, "base_m2w_organic_*.json"))):
    j = load(f)
    agree = prof = 0
    profiles = Counter()
    n = 0
    for r in rows_of(j):
        if r.get("skipped") or not r.get("flipped") or "decisive_sets" not in r:
            continue
        F = r["injected"]
        dd = resp_direct(F, r["decisive_sets"])
        dc = resp_closed(F, [set(x) for x in r["minimal_decisive"]])
        n += 1
        agree += int(all(abs(dd[x] - dc[x]) < 1e-9 for x in F))
        profiles[tuple(sorted(round(v, 2) for v in dd.values()))] += 1
    resp[os.path.basename(f)[5:-5]] = {"n": n, "closed_form_agrees": round(agree / n, 3) if n else None,
                                       "profiles": {str(k): v for k, v in profiles.most_common(8)}}
OUT["responsibility_3ch"] = resp

# ------------------------------------------------------- Shapley positive set
shp = {}
for f in sorted(glob.glob(os.path.join(R, "base_m2w_*c3*.json")) + glob.glob(os.path.join(R, "base_m2w_organic_*.json"))):
    j = load(f)
    c = Counter()
    for r in rows_of(j):
        if r.get("skipped") or not r.get("flipped") or "shapley" not in r or not r.get("minimal_decisive"):
            continue
        D = [set(x) for x in r["minimal_decisive"]]
        U = set().union(*D)
        P = {k for k, v in r["shapley"].items() if v > 1e-9}
        top = r.get("shapley_top1")
        c["n"] += 1
        c["pos_exact"] += int(P in D)
        c["pos_covers"] += int(any(R_ <= P for R_ in D))
        c["pos_eq_union"] += int(P == U)
        c["top_in_union"] += int(top in U)
    if c["n"]:
        shp[os.path.basename(f)[5:-5]] = {k: (round(v / c["n"], 3) if k != "n" else v) for k, v in c.items()}
OUT["shapley_sets"] = shp

# ------------------------------------------------------- judges
def judge_report(chain_dir, judge_glob):
    rep = {}
    for f in sorted(glob.glob(os.path.join(chain_dir, judge_glob))):
        b = os.path.basename(f)[:-5]
        parts = b.split("_")
        chain_name = "chain_%s_T5_f2_%s.json" % (parts[1], parts[-1])
        ch = load(os.path.join(chain_dir, chain_name))
        if not ch:
            continue
        T = ch["args"]["T"]
        byseed = {r["seed"]: r for r in ch["rows"] if r.get("clean_ok") and r.get("fail")}
        jr = load(f)["rows"]
        c = defaultdict(float)
        for x in jr:
            r = byseed.get(x["seed"])
            if r is None:
                continue
            D = [set(map(tuple, S)) for S in r["Dstar"]]
            U = set().union(*D) if D else set()
            P = set(map(tuple, x["pred"]))
            c["n"] += 1
            c["size"] += len(P)
            c["in_D"] += int(P in D)
            c["covers"] += int(any(S <= P for S in D))
            c["jacc"] += max((len(P & S) / len(P | S) for S in D), default=0.0) if P else 0.0
            c["prec_U"] += (len(P & U) / len(P)) if P else 0.0
            c["rec_U"] += len(P & U) / len(U) if U else 0.0
        if c["n"]:
            rep[b] = {k: (round(v / c["n"], 3) if k != "n" else int(v)) for k, v in c.items()}
    return rep


def baselines(chain_dir):
    rep = {}
    rng = random.Random(0)
    for f in sorted(glob.glob(os.path.join(chain_dir, "chain_*_T5_f2_q*.json"))):
        ch = load(f)
        T = ch["args"]["T"]
        fails = [r for r in ch["rows"] if r.get("clean_ok") and r.get("fail")]
        c = defaultdict(float)
        for r in fails:
            D = [set(map(tuple, S)) for S in r["Dstar"]]
            F = {(t, ch_) for t in r["fault_steps"] for ch_ in ("visual", "struct")}
            preds = {
                "all_F": F,
                "image_at_faulted": {(t, "visual") for t in r["fault_steps"]},
                "table_at_faulted": {(t, "struct") for t in r["fault_steps"]},
                "first_faulted_both": {(min(r["fault_steps"]), "visual"), (min(r["fault_steps"]), "struct")},
                "random_pair": {(rng.randrange(T), rng.choice(["visual", "struct"]))},
            }
            c["n"] += 1
            for k, P in preds.items():
                c[k + "_eqF"] += int(P == F)
                c[k + "_inD"] += int(P in D)
                c[k + "_covers"] += int(any(S <= P for S in D))
        if c["n"]:
            rep[os.path.basename(f)[6:-5]] = {k: (round(v / c["n"], 3) if k != "n" else int(v)) for k, v in c.items()}
    return rep


OUT["judges"] = judge_report(R, "judge*_T5_f2_*.json")
OUT["judge_baselines"] = baselines(R)
if REV:
    OUT["judges_rev"] = judge_report(REV, "judge*_T5_f2_*.json")
    rr = {}
    for f in sorted(glob.glob(os.path.join(REV, "chain_*.json")) + glob.glob(os.path.join(REV, "m2wms_*.json"))):
        j = load(f)
        fails = [r for r in j["rows"] if r.get("dr_agree") is not None]
        if not fails:
            continue
        prof = Counter(tuple(sorted(r["dr_direct"].values())) for r in fails)
        rr[os.path.basename(f)[:-5]] = {
            "n": len(fails), "closed_form_agrees": round(float(np.mean([r["dr_agree"] for r in fails])), 3),
            "mean_dr": round(float(np.mean([v for r in fails for v in r["dr_direct"].values()])), 3),
            "frac_sites_dr0": round(float(np.mean([v == 0 for r in fails for v in r["dr_direct"].values()])), 3),
            "top_profiles": {str(k): v for k, v in prof.most_common(5)}}
    OUT["responsibility_multistep"] = rr

print(json.dumps(OUT, indent=1, default=str))
