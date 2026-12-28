"""
Multi-step Mind2Web replay: blame across consecutive steps of one task.
=====================================================================

An episode is a window of K consecutive annotated steps of one Mind2Web task.
At each step the agent sees the task, its OWN action history (descriptions of
the elements it chose at earlier steps of the window) and the step's channels
(numbered screenshot crop, candidate listing, and optionally OCR text), built
exactly as in m2w_stage4.py.  The episode succeeds when every step picks the
annotated element.  Because the history is the agent's own, a wrong pick at
step t is written into the prompt of every later step, which is how a
perception fault can propagate offline.

Faults (stage-4 recipes) corrupt every channel at --n_fault_steps steps of the
window, so F has k = channels * n_fault_steps sites.  For each failing episode
all 2^k restorations are executed (cached by step, faulted channels and the
history string), giving the exact minimal decisive family D* over (step,
channel) sites.  We also record history-induced errors (wrong picks at steps
with no fault), whether a single upstream repair also clears them, the
size-ordered search (Coupled) and family recovery, independent ablation, and
the number of interventions and reader calls.

Usage
  python m2w_multistep.py --model Qwen/Qwen2.5-VL-7B-Instruct --K 3 \
      --n_fault_steps 2 --channels 2 --episodes 150 --out X.json
"""
import argparse, itertools, json, random, re, time
from types import SimpleNamespace
import numpy as np

import m2w_stage4 as M


def choose(reader, task, history, img, listing, ocr_text, n, use_ocr):
    import torch
    parts = ["You are a web agent. Task: %s" % task]
    if history:
        parts.append("Actions you have taken so far in this task:\n" +
                     "\n".join("%d. %s" % (i + 1, h) for i, h in enumerate(history)))
    else:
        parts.append("This is the first action of the task.")
    parts.append("The screenshot shows candidate elements outlined and "
                 "numbered 0-%d. A list of the candidates' page descriptions "
                 "is given below." % (n - 1))
    if use_ocr:
        parts.append("The text read from inside each candidate's box by an OCR "
                     "module is also given below.")
    parts.append("Which element should be acted on next to progress the task?")
    prompt = "\n".join(parts) + "\n\nCandidates:\n" + listing
    if use_ocr:
        prompt += "\n\nOCR text per candidate:\n" + ocr_text
    prompt += "\n\nAnswer with ONLY the number."
    p = reader.processor
    content = [{"type": "image"}, {"type": "text", "text": prompt}]
    chat = p.apply_chat_template([{"role": "user", "content": content}],
                                 tokenize=False, add_generation_prompt=True)
    try:
        inp = p(text=[chat], images=[img], padding=True, return_tensors="pt").to(reader.device)
    except (ValueError, TypeError):
        inp = p(text=[chat], images=[[img]], padding=True, return_tensors="pt").to(reader.device)
    inp = M._cast_inputs(inp, reader.model)
    with torch.no_grad():
        out = reader.model.generate(**inp, max_new_tokens=8, do_sample=False)
    ans = p.batch_decode(out[:, inp.input_ids.shape[1]:], skip_special_tokens=True)[0]
    m = re.search(r"\d+", ans)
    if m is None:
        return None
    i = int(m.group())
    return i if 0 <= i < n else None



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


class Episode:
    def __init__(self, reader, task, items, descs, faults, use_ocr):
        self.reader, self.task, self.items, self.descs = reader, task, items, descs
        self.faults, self.use_ocr = faults, use_ocr
        self.cache, self.calls = {}, 0

    def step(self, t, faulted, history):
        key = (t, tuple(sorted(faulted)), tuple(history))
        if key in self.cache:
            return self.cache[key]
        it = self.items[t]
        img = it["img_bad"] if "visual" in faulted else it["img_ok"]
        lst = it["listing_bad"] if "struct" in faulted else it["listing_ok"]
        ocr = it["ocr_bad"] if "ocr" in faulted else it["ocr_ok"]
        self.calls += 1
        y = choose(self.reader, self.task, list(history), img, lst, ocr, it["n"], self.use_ocr)
        self.cache[key] = y
        return y

    def run(self, faults, restored=frozenset()):
        hist, picks = [], []
        for t in range(len(self.items)):
            f = set(faults.get(t, ())) - {c for (s, c) in restored if s == t}
            y = self.step(t, f, hist)
            picks.append(y)
            hist.append(self.descs[t][y] if y is not None else "(no action)")
        ok = all(p == it["gt"] for p, it in zip(picks, self.items))
        return ok, picks


def episodes_from(ds, K, seed):
    meta = ds.select_columns(["annotation_id", "target_action_index"])
    by = {}
    for i, (a, t) in enumerate(zip(meta["annotation_id"], meta["target_action_index"])):
        by.setdefault(a, []).append((int(t), i))
    rng = random.Random(seed)
    eps = []
    for a, lst in by.items():
        lst.sort()
        idx = [i for _, i in lst]
        steps = [t for t, _ in lst]
        if len(idx) < K:
            continue
        # windows of K consecutive annotated steps
        starts = [s for s in range(len(idx) - K + 1)
                  if steps[s + K - 1] - steps[s] == K - 1]
        # all non-overlapping windows of the task
        last = -K
        for s in starts:
            if s >= last + K:
                eps.append((a, idx[s:s + K]))
                last = s
    rng.shuffle(eps)
    return eps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--splits", default="test_task,test_website,test_domain")
    ap.add_argument("--K", type=int, default=3)
    ap.add_argument("--n_fault_steps", type=int, default=2)
    ap.add_argument("--channels", type=int, default=2, choices=[2, 3])
    ap.add_argument("--episodes", type=int, default=150, help="failing episodes to collect")
    ap.add_argument("--max_tries", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    M._OCR_GPU = False
    margs = SimpleNamespace(k_negatives=9, max_side=1280, channels=a.channels,
                            visual_fault="blur_grey", struct_fault="decoy_swap",
                            ocr_fault="decoy_swap", struct_style="plain")
    chans = ("visual", "struct", "ocr") if a.channels == 3 else ("visual", "struct")
    from datasets import load_dataset
    from datasets import concatenate_datasets
    ds = concatenate_datasets([load_dataset("osunlp/Multimodal-Mind2Web", split=sp)
                               for sp in a.splits.split(",")])
    eps = episodes_from(ds, a.K, a.seed)
    print("windows available:", len(eps), flush=True)
    reader = M.Reader(a.model, device="cuda")
    rows, kept, t0 = [], 0, time.time()
    for e, (ann, idxs) in enumerate(eps[:a.max_tries]):
        if kept >= a.episodes:
            break
        try:
            rng = random.Random(a.seed * 100003 + e)
            items, descs, task, why = [], [], None, None
            for i in idxs:
                row = ds[i]
                task = task or row.get("confirmed_task", "")
                it, why = M.build_item(row, margs, rng)
                if it is None:
                    break
                # descriptions in the order shown, for the history
                choices = [l.split(": ", 1)[1] if ": " in l else l
                           for l in it["listing_ok"].split("\n")]
                items.append(it)
                descs.append(choices)
            if len(items) < a.K:
                rows.append({"ep": e, "skipped": True, "reason": why or "short"})
                continue
            E = Episode(reader, task, items, descs, {}, a.channels == 3)
            ok0, picks0 = E.run({})
            r = {"ep": e, "annotation_id": ann, "ds_idx": idxs, "skipped": False,
                 "clean_ok": int(ok0), "clean_picks": picks0,
                 "gts": [it["gt"] for it in items]}
            if not ok0:
                r["calls"] = E.calls
                rows.append(r)
                continue
            fsteps = sorted(rng.sample(range(a.K), a.n_fault_steps))
            faults = {t: set(chans) for t in fsteps}
            F = frozenset((t, c) for t in fsteps for c in chans)
            okf, picks = E.run(faults)
            r.update(fault_steps=fsteps, faulted_picks=picks, fail=int(not okf))
            wrong = [t for t, (p, it) in enumerate(zip(picks, items)) if p != it["gt"]]
            r["wrong_steps"] = wrong
            r["history_induced"] = [t for t in wrong if t not in fsteps]
            if okf:
                r["calls"] = E.calls
                rows.append(r)
                continue
            kept += 1
            c0, s0 = E.calls, time.time()
            win = {S: int(E.run(faults, S)[0]) for S in subsets(F) if S}
            r["enum_calls_uncached"] = E.calls - c0
            r["enum_seconds"] = time.time() - s0
            r["enum_interventions"] = len(win)
            good = [S for S, w in win.items() if w]
            r["decisive_sets"] = sorted(sorted(site_key(x) for x in S) for S in good)
            _dd, _dc = responsibility(F, win)
            r["dr_direct"] = {site_key(x): v for x, v in _dd.items()}
            r["dr_closed"] = {site_key(x): v for x, v in _dc.items()}
            r["dr_agree"] = int(all(abs(_dd[x] - _dc[x]) < 1e-9 for x in _dd))
            Dm = [S for S in good if not any(Q < S for Q in good)]
            r["Dstar"] = [sorted(map(list, S)) for S in Dm]
            r["Dstar_sizes"] = sorted(len(S) for S in Dm)
            r["identifiable"] = int(Dm == [F])
            r["union_eq_F"] = int(bool(Dm) and set().union(*Dm) == set(F))
            r["monotone"] = int(all(win.get(Q, 0) for S in good for Q in subsets(F) if S < Q))
            r["Dstar_steps"] = sorted({t for S in Dm for (t, c) in S})
            # does repairing only the faulted step upstream of a history-induced
            # error also clear it?  (propagation check)
            if r["history_induced"]:
                up = [t for t in fsteps if t < min(r["history_induced"])]
                if up:
                    S = frozenset((t, c) for t in up for c in chans)
                    _, pk = E.run(faults, S)
                    r["upstream_repair_clears_induced"] = int(all(
                        pk[t] == items[t]["gt"] for t in r["history_induced"]))
            tried, cpl, hits = 0, None, []
            for size in range(1, len(F) + 1):
                for S in [S for S in subsets(F) if len(S) == size]:
                    tried += 1
                    if win[S]:
                        hits.append(S)
                        cpl = cpl or S
                if hits:
                    break
            r["coupled_interventions"] = tried
            r["coupled_in_Dstar"] = int(cpl in Dm) if cpl else 0
            r["coupled_eq_F"] = int(cpl == F) if cpl else 0
            A, B = set(hits), set(Dm)
            r["family_precision"] = len(A & B) / len(A) if A else 0.0
            r["family_recall"] = len(A & B) / len(B) if B else 0.0
            r["family_exact"] = int(A == B)
            singles = [S for S in subsets(F) if len(S) == 1 and win[S]]
            r["indep_in_Dstar"] = int((singles[-1] if singles else frozenset()) in Dm)
            r["calls"] = E.calls
            rows.append(r)
        except Exception as ex:
            rows.append({"ep": e, "skipped": True,
                         "reason": "error:%s: %s" % (type(ex).__name__, str(ex)[:160])})
        if e % 20 == 0:
            print("[%d] kept=%d %.1f min" % (e, kept, (time.time() - t0) / 60), flush=True)

    ok = [r for r in rows if not r.get("skipped")]
    cl = [r for r in ok if r["clean_ok"]]
    fl = [r for r in cl if r.get("fail")]

    def m(k, rs=fl):
        v = [r[k] for r in rs if k in r and r[k] is not None]
        return float(np.mean(v)) if v else None
    summ = {"n_windows_tried": len(rows), "n_built": len(ok),
            "clean_episode_acc": len(cl) / max(1, len(ok)),
            "fail_rate": len(fl) / max(1, len(cl)), "n_fail": len(fl),
            "identifiable": m("identifiable"),
            "identifiable_ci": M.wilson(sum(r["identifiable"] for r in fl), len(fl)) if fl else None,
            "union_eq_F": m("union_eq_F"), "monotone": m("monotone"),
            "history_induced_rate": float(np.mean([bool(r["history_induced"]) for r in cl if "history_induced" in r])) if cl else None,
            "upstream_repair_clears_induced": m("upstream_repair_clears_induced"),
            "multi_step_Dstar": float(np.mean([len(r["Dstar_steps"]) > 1 for r in fl])) if fl else None,
            "mixed_size_families": float(np.mean([len(set(r["Dstar_sizes"])) > 1 for r in fl])) if fl else None,
            "coupled_in_Dstar": m("coupled_in_Dstar"), "coupled_eq_F": m("coupled_eq_F"),
            "indep_in_Dstar": m("indep_in_Dstar"),
            "family_precision": m("family_precision"), "family_recall": m("family_recall"),
            "family_exact": m("family_exact"),
            "enum_interventions": m("enum_interventions"),
            "coupled_interventions": m("coupled_interventions"),
            "enum_seconds": m("enum_seconds"), "mean_calls": m("calls", ok)}
    json.dump({"args": vars(a), "summary": summ, "rows": rows}, open(a.out, "w"), default=str)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
