"""
How veridical are the "veridical" readings?  Validation against gold, plus
sensitivity of D* to the choice of reference fidelity.
=========================================================================

For DocVQA pages we render each page at several longer-side resolutions
(--sides) and OCR each rendering.  Per item and side we record
  * gold_in_ocr    : some gold answer occurs (normalized) in the transcript,
  * agent_ok       : the reader is correct with image and transcript at that side.
This measures how often the reference readings used for restoration actually
carry the answer, independently of the agent.

For items that fail at the deployed fidelity --lo_side, we then recompute D*
with each larger side in turn serving as the veridical reference, and report
how often D* (and identifiability) agree across reference choices.
"""
import argparse, json, random, re
import numpy as np

import docvqa_v2 as D
import docvqa_v3 as V
import docvqa_organic as O


def norm(s):
    return " ".join(D.norm(str(s)).split())


def _cord_total(gt):
    try:
        g = json.loads(gt)["gt_parse"]
    except Exception:
        return None
    t = g.get("total")
    if isinstance(t, list):
        t = t[0] if t else None
    if not isinstance(t, dict):
        return None
    v = t.get("total_price")
    if isinstance(v, list):
        v = v[0] if v else None
    if not v or not re.search(r"\d", str(v)):
        return None
    return str(v).strip()


def amount_key(s):
    s = re.sub(r"[^\d.,]", "", str(s))
    s = re.sub(r"[.,]00$", "", s)
    return re.sub(r"\D", "", s)


def load_cord(seed):
    from datasets import load_dataset
    rows = []
    for split in ("train", "validation", "test"):
        d = load_dataset("naver-clova-ix/cord-v2", split=split)
        gts = d["ground_truth"]
        for j in range(len(d)):
            tot = _cord_total(gts[j])
            if tot is not None:
                rows.append((d, j, tot))
    random.Random(seed).shuffle(rows)

    class _L:
        def __len__(self):
            return len(rows)

        def __getitem__(self, i):
            d, j, tot = rows[i]
            return {"image": d[j]["image"], "answers": [tot],
                    "question": "What is the total amount on this receipt?"}
    return _L()


def dstar(reader, img_lo, txt_lo, img_hi, txt_hi, q, golds, rm):
    item = {"img": img_hi, "img_bad": img_lo, "txt": txt_hi, "txt_bad": txt_lo,
            "question": q, "golds": golds}
    cache = {}
    win = {}
    for R in (frozenset({"visual"}), frozenset({"struct"}),
              frozenset({"visual", "struct"})):
        faulted = {"visual", "struct"} - R
        win[R] = int(D.correct(D.run_under(reader, item, faulted, cache, rm), golds))
    good = [R for R, w in win.items() if w]
    Dm = [R for R in good if not any(Q < R for Q in good)]
    return sorted(sorted(R) for R in Dm), win


def summarize(rows, sides, lo_side):
    ok = [r for r in rows if "per_side" in r]
    summ = {"n": len(ok), "by_side": {}}
    for s in sides:
        summ["by_side"][s] = {
            "gold_in_ocr": float(np.mean([r["per_side"][s]["gold_in_ocr"] for r in ok])),
            "agent_ok": float(np.mean([r["per_side"][s]["agent_ok"] for r in ok]))}
    F = [r for r in ok if r.get("fails_at_lo")]
    refs = [s for s in sides if s > lo_side]
    summ["n_fail_lo"] = len(F)
    if F and len(refs) > 1:
        rep = [r for r in F if any(v["Dstar"] for v in r["dstar_by_ref"].values())]
        agree = [int(len({json.dumps(r["dstar_by_ref"][str(s)]["Dstar"]) for s in refs}) == 1) for r in rep]
        summ["n_repairable_any_ref"] = len(rep)
        summ["dstar_agree_all_refs"] = float(np.mean(agree)) if agree else None
        for s in refs:
            rs = [r["dstar_by_ref"][str(s)] for r in F]
            dec = [x for x in rs if x["Dstar"]]
            summ["ref_%d" % s] = {
                "repairable": len(dec) / len(F),
                "identifiable": float(np.mean([x["Dstar"] == [["struct", "visual"]] for x in dec])) if dec else None,
                "two_singletons": float(np.mean([len(x["Dstar"]) == 2 for x in dec])) if dec else None}
        # gold check restricted to failures: does the reference carry the answer?
        for s in refs:
            summ["ref_%d" % s]["gold_in_ref_ocr_on_failures"] = float(np.mean([r["per_side"][s]["gold_in_ocr"] for r in F]))
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2-VL-7B-Instruct")
    ap.add_argument("--n_items", type=int, default=400)
    ap.add_argument("--lo_side", type=int, default=1000)
    ap.add_argument("--sides", default="1000,1400,2000,2800")
    ap.add_argument("--read_mode", default="fused")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default="docvqa", choices=["docvqa", "cord"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--merge", nargs="*", default=None,
                    help="shard outputs to merge into --out (no model run)")
    a = ap.parse_args()
    sides = [int(s) for s in a.sides.split(",")]
    if a.merge:
        rows = []
        for f in a.merge:
            for r in json.load(open(f))["rows"]:
                if "per_side" in r:
                    r["per_side"] = {int(k): v for k, v in r["per_side"].items()}
                rows.append(r)
        summ = summarize(rows, sides, a.lo_side)
        json.dump({"args": vars(a), "summary": summ, "rows": rows}, open(a.out, "w"), default=str)
        print(json.dumps(summ, indent=1, default=str))
        return
    D.get_ocr = O._cpu_ocr
    if a.data == "cord":
        ds = load_cord(a.seed)

        def correct(pred, golds, tau=0.5):
            p = amount_key(pred)
            return bool(p) and any(p == amount_key(g) for g in golds)
        D.correct = correct
        V.D.correct = correct
        global norm
        norm = amount_key
    else:
        from datasets import load_dataset
        ds = load_dataset("lmms-lab/DocVQA", "DocVQA", split="validation").shuffle(seed=a.seed)
    if not a.model.lower().startswith("qwen/"):
        D.ask = V.ask_generic
    reader = V.Reader(a.model, device="cuda")
    rows = []
    for i in range(a.shard, min(a.n_items, len(ds)), a.nshards):
        raw = ds[i]
        try:
            img = raw["image"].convert("RGB")
            golds = raw["answers"] if isinstance(raw["answers"], list) else [raw["answers"]]
            golds = [g for g in golds if str(g).strip()]
            q = raw["question"]
            per = {}
            rend = {}
            for s in sides:
                im = O.rescale(img, s)
                tx = D.transcript(D.ocr_tokens(im))
                rend[s] = (im, tx)
                nt = norm(tx)
                pred = D.run_under(reader, {"img": im, "img_bad": im, "txt": tx,
                                            "txt_bad": tx, "question": q,
                                            "golds": golds}, set(), {}, a.read_mode)
                per[s] = {"gold_in_ocr": int(any(norm(g) and norm(g) in nt for g in golds)),
                          "agent_ok": int(D.correct(pred, golds)), "pred": str(pred)[:60]}
            row = {"i": i, "per_side": per, "golds": golds[:3]}
            if a.lo_side in rend and not per[a.lo_side]["agent_ok"]:
                lo_im, lo_tx = rend[a.lo_side]
                row["fails_at_lo"] = 1
                row["dstar_by_ref"] = {}
                for s in sides:
                    if s <= a.lo_side:
                        continue
                    Dm, win = dstar(reader, lo_im, lo_tx, rend[s][0], rend[s][1], q, golds, a.read_mode)
                    row["dstar_by_ref"][str(s)] = {"Dstar": Dm, "win": {",".join(sorted(k)): v for k, v in win.items()}}
            rows.append(row)
        except Exception as e:
            rows.append({"i": i, "error": "%s: %s" % (type(e).__name__, str(e)[:160])})
        if len(rows) % 25 == 0:
            print("[%d]" % i, flush=True)
    summ = summarize(rows, sides, a.lo_side)
    json.dump({"args": vars(a), "summary": summ, "rows": rows}, open(a.out, "w"), default=str)
    print(json.dumps(summ, indent=1, default=str))


if __name__ == "__main__":
    main()
