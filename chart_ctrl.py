"""
Redundancy control for bar-chart reads with one fixed fault mechanism.
=======================================================================

Every variant uses the same generator, values, decoy choice, reader, prompt
skeleton and, crucially, the same corruption: a fault in a channel swaps the
target item's entry with the decoy item's entry *inside that channel*, so the
corrupted channel reports the decoy's value for the target.  The variants
differ only in which information each channel carries.  The two channels use
different decoys (visual: dec, structured: dec2), so a double fault never
cancels through the code join:

  dup        axis: item names            table: "A = 57"
             -> both channels answer alone (no cross-modal matching needed)
  codedup    axis: "K4 / A" (code+name)  table: "A -> bar K4, value 57"
             -> both channels answer alone, but codes are present in both,
                so the representation matches the split variant
  split      axis: codes                 table: "A -> bar K4"
             -> neither channel answers alone (cross-modal matching needed)
  codeonly   axis: codes                 table: "A -> bar K4, value 57"
             -> only the table answers alone (asymmetric control)

codedup vs split holds the coded representation and the matching
opportunity fixed and changes only independent sufficiency.  The visual fault
swaps the two bars' axis labels and the chart is re-rendered, so bar heights,
printed values and labels stay internally consistent.  The structured fault
swaps the two items' table entries.

For each trial we record clean accuracy, each single-channel fault, the
double fault, and the full restoration map, so that D* is exact.
"""
import argparse, io, itertools, json, random, re, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

import chart_split as CS

CHANNELS = ("visual", "struct")
CODE_LETTERS = "KMRTVWZ"
VARIANTS = ("dup", "codedup", "split", "codeonly")


def render(values, labels, title, seed):
    rng = random.Random(seed)
    fig, ax = plt.subplots(figsize=(4.4, 3.2), dpi=100)
    colors = [(rng.random() * 0.5 + 0.2, rng.random() * 0.5 + 0.2,
               rng.random() * 0.6 + 0.3) for _ in values]
    xs = list(range(len(values)))
    ax.bar(xs, values, color=colors)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_title(title, fontsize=11)
    ax.set_ylim(0, max(values) * 1.25)
    for x, v in zip(xs, values):
        ax.text(x, v + max(values) * 0.02, str(v), ha="center", fontsize=10)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def make_item(seed):
    rng = random.Random(seed)
    n = rng.randint(4, 5)
    names = [chr(ord("A") + i) for i in range(n)]
    values = rng.sample(range(10, 91), n)          # distinct values
    codes = []
    while len(codes) < n:
        c = rng.choice(CODE_LETTERS) + str(rng.randint(1, 9))
        if c not in codes:
            codes.append(c)
    tgt = rng.randrange(n)
    dec = rng.choice([i for i in range(n) if i != tgt])
    order = list(range(n))
    rng.shuffle(order)                               # bar order on the axis
    dec2 = rng.choice([i for i in range(n) if i not in (tgt, dec)])
    return {"names": names, "values": values, "codes": codes, "tgt": tgt,
            "dec": dec, "dec2": dec2, "order": order, "seed": seed}


def axis_labels(it, info, swapped):
    lab = {}
    for i in range(len(it["names"])):
        if info == "dup":
            lab[i] = it["names"][i]
        elif info == "codedup":
            lab[i] = "%s / %s" % (it["codes"][i], it["names"][i])
        else:
            lab[i] = it["codes"][i]
    if swapped:
        t, d = it["tgt"], it["dec"]
        lab[t], lab[d] = lab[d], lab[t]
    return [lab[i] for i in it["order"]]


def image_of(it, info, faulted, cache):
    k = (info, faulted)
    if k not in cache:
        vals = [it["values"][i] for i in it["order"]]
        cache[k] = render(vals, axis_labels(it, info, faulted), "Chart",
                          it["seed"])
    return cache[k]


def table_of(it, info, faulted):
    n = len(it["names"])
    name, code, val = list(it["names"]), list(it["codes"]), list(it["values"])
    if faulted:
        # the structured fault swaps the target with its OWN decoy (dec2), distinct
        # from the visual decoy; otherwise in the coded variants the two swaps
        # compose through the code join and cancel under a double fault
        t, d = it["tgt"], it.get("dec2", it["dec"])
        code[t], code[d] = code[d], code[t]
        val[t], val[d] = val[d], val[t]
    rows = []
    for i in range(n):
        if info == "dup":
            rows.append("%s = %d" % (name[i], val[i]))
        elif info in ("codedup", "codeonly"):
            rows.append("%s -> bar %s, value %d" % (name[i], code[i], val[i]))
        else:
            rows.append("%s -> bar %s" % (name[i], code[i]))
    return "; ".join(rows)


PROMPT = {
    "dup": ("Each bar is labelled with an item name on the x axis and its value "
            "is printed above it.", "A table gives each item's value."),
    "codedup": ("Each bar is labelled on the x axis with a bar code and an item "
                "name, and its value is printed above it.",
                "A table gives each item's bar code and value."),
    "split": ("Each bar is labelled on the x axis with a bar code, and its value "
              "is printed above it.", "A table gives which bar code belongs to "
              "each item."),
    "codeonly": ("Each bar is labelled on the x axis with a bar code, and its "
                 "value is printed above it.", "A table gives each item's bar "
                 "code and value."),
}


def ask(reader, img, table, target, info, gen_kwargs=None):
    import torch
    p_img, p_tab = PROMPT[info]
    prompt = ("You are reading a bar chart. The chart is in the image. " + p_img +
              " " + p_tab + ' What is the value for item "%s"?\n\n%s\n\n'
              "Answer with ONLY the number." % (target, table))
    content = [{"type": "image"}, {"type": "text", "text": prompt}]
    proc = reader.processor
    chat = proc.apply_chat_template([{"role": "user", "content": content}],
                                    tokenize=False, add_generation_prompt=True)
    try:
        inputs = proc(text=[chat], images=[img], padding=True,
                      return_tensors="pt").to(reader.device)
    except (ValueError, TypeError):
        inputs = proc(text=[chat], images=[[img]], padding=True,
                      return_tensors="pt").to(reader.device)
    inputs = CS._cast_inputs(inputs, reader.model)
    kw = dict(max_new_tokens=8, do_sample=False)
    if gen_kwargs:
        kw.update(gen_kwargs)
    with torch.no_grad():
        out = reader.model.generate(**inputs, **kw)
    ans = proc.batch_decode(out[:, inputs.input_ids.shape[1]:],
                            skip_special_tokens=True)[0]
    m = re.search(r"-?\d+", ans)
    return int(m.group()) if m else None


def subsets(F):
    F = sorted(F)
    return [frozenset(c) for r in range(len(F) + 1)
            for c in itertools.combinations(F, r)]


def run_trial(reader, info, seed, gen_kwargs=None, reps=1):
    it = make_item(seed)
    target = it["names"][it["tgt"]]
    truth = it["values"][it["tgt"]]
    imgs = {}

    def run(faulted, r=0):
        """faulted: set of corrupted channels"""
        if gen_kwargs:
            import torch
            torch.manual_seed(seed * 1009 + 17 * r + 3 * len(faulted)
                              + (5 if "visual" in faulted else 0))
        return ask(reader, image_of(it, info, "visual" in faulted, imgs),
                   table_of(it, info, "struct" in faulted), target, info,
                   gen_kwargs)

    F = frozenset(CHANNELS)
    out = {"seed": seed, "info": info, "truth": truth,
           "decoy": it["values"][it["dec"]]}
    if reps == 1:
        preds = {",".join(sorted(F - R)) or "none_faulted": run(set(F - R))
                 for R in subsets(F)}
        out["preds"] = preds
        rec = {",".join(sorted(R)) or "none": int(preds[",".join(sorted(F - R)) or "none_faulted"] == truth)
               for R in subsets(F)}
        out["recovers"] = rec           # keyed by restoration set R
        out["clean_ok"] = rec["struct,visual"]
        out["vis_only_fault_ok"] = rec["struct"]      # restore struct -> only visual faulted
        out["struct_only_fault_ok"] = rec["visual"]   # restore visual -> only struct faulted
        out["double_fault_ok"] = rec["none"]
        if out["clean_ok"] and not out["double_fault_ok"]:
            win = [R for R in subsets(F) if R and rec[",".join(sorted(R))]]
            Dm = [R for R in win if not any(Q < R for Q in win)]
            out["decisive"] = 1
            out["minimal_decisive"] = [sorted(R) for R in Dm]
            out["identifiable"] = int(Dm == [F])
            out["union_equals_F"] = int(set().union(*Dm) == set(F))
            out["n_minimal"] = len(Dm)
        else:
            out["decisive"] = 0
    else:
        draws = {}
        for R in subsets(F):
            k = ",".join(sorted(R)) or "none"
            draws[k] = [run(set(F - R), r) for r in range(reps)]
        out["draws"] = draws
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2-VL-7B-Instruct")
    ap.add_argument("--device", default="cuda",
                    help="'auto' spreads a large model over GPU and CPU memory")
    ap.add_argument("--info", default="split", choices=VARIANTS)
    ap.add_argument("--trials", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    reader = CS.Reader(a.model, device=a.device)
    gk = None
    if a.temp > 0:
        gk = dict(do_sample=True, temperature=a.temp, top_p=1.0, top_k=0)
    rows, t0 = [], time.time()
    for i in range(a.trials):
        try:
            rows.append(run_trial(reader, a.info, a.seed + i, gk, a.reps))
        except Exception as e:
            rows.append({"seed": a.seed + i, "error": "%s: %s" % (type(e).__name__, str(e)[:160])})
        if i % 25 == 0:
            print("[%d] %.1f min" % (i, (time.time() - t0) / 60), flush=True)
    summ = {}
    if a.reps == 1:
        ok = [r for r in rows if "clean_ok" in r]
        cl = [r for r in ok if r["clean_ok"]]
        dec = [r for r in cl if r["decisive"]]
        summ = {"n": len(ok), "clean_acc": len(cl) / max(1, len(ok)),
                "vis_fault_flip": float(np.mean([1 - r["vis_only_fault_ok"] for r in cl])) if cl else None,
                "struct_fault_flip": float(np.mean([1 - r["struct_only_fault_ok"] for r in cl])) if cl else None,
                "double_flip": len(dec) / max(1, len(cl)), "n_dec": len(dec),
                "identifiable": float(np.mean([r["identifiable"] for r in dec])) if dec else None,
                "identifiable_ci": CS.wilson(sum(r["identifiable"] for r in dec), len(dec)) if dec else None,
                "two_singletons": float(np.mean([r["n_minimal"] == 2 for r in dec])) if dec else None,
                "union_equals_F": float(np.mean([r["union_equals_F"] for r in dec])) if dec else None}
    json.dump({"args": vars(a), "summary": summ, "rows": rows,
               "model_revision": getattr(reader.model.config, "_commit_hash", None)},
              open(a.out, "w"))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
