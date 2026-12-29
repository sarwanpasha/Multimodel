"""
LLM-judge attribution on multi-step chart episodes, scored against F and D*.
===========================================================================

Reads a chain_chart.py output file, regenerates each failing episode from its
seed, and shows a judge the faulted trace: for every step the chart image (as
the agent saw it), the table, the queried item and the value read, plus the
correct final answer.  The judge names the responsible (step, input) pairs.

Judges
  --judge_model <hf id>   local VLM judge with all step images (multi-image)
  --api deepseek          text-only judge (tables and reads, no images), via
                          the OpenAI-compatible endpoint; key from
                          DEEPSEEK_API_KEY
Scores per episode: prediction == F, prediction in D*, prediction within the
union of D*, step set == faulted steps, first predicted step == first fault.
"""
import argparse, json, os, re, time
import numpy as np

import chart_ctrl as CC
import chain_chart as CH

CH_NAME = {"visual": "image", "struct": "table"}


def trace(ep, row):
    truth = CH.true_chain(ep)
    faults = {t: set(CH.CHANNELS) for t in row["fault_steps"]}
    steps = []
    for t, (q_idx, val) in enumerate(row["faulted_reads"]):
        it = ep["steps"][t]
        f = faults.get(t, set())
        v, _ = CH.step_view(it, q_idx, truth[t][0], f, ep["info"])
        img = CC.image_of(v, ep["info"], "visual" in f, {})
        tab = CC.table_of(v, ep["info"], "struct" in f)
        steps.append({"t": t, "img": img, "table": tab,
                      "item": it["names"][q_idx], "read": val,
                      "n": len(it["names"])})
    return steps


def prompt_text(steps, answer, with_images):
    s = ["An agent solved a multi-step lookup task. At each step it read the "
         "value of one item from a bar chart (image) and a table. The item for "
         "step 1 was given; for each later step the item is the one at position "
         "(previous value mod number of items) in alphabetical order. The final "
         "answer is the value read at the last step.\n"]
    for st in steps:
        s.append("Step %d: %stable: %s | item queried: %s | value read: %s" % (
            st["t"] + 1, "chart shown as image %d; " % (st["t"] + 1) if with_images else "",
            st["table"], st["item"], st["read"]))
    s.append("\nThe agent's final answer was %s but the correct answer is %s. "
             "Some step inputs were corrupted. Which (step, input) pairs are "
             "responsible for the failure, i.e. which inputs would need to be "
             "fixed to make the agent succeed? Answer ONLY with a list like "
             "[[2, \"image\"], [2, \"table\"]] using input names image or table."
             % (steps[-1]["read"], answer))
    return "\n".join(s)


def parse(ans, T):
    out = set()
    for m in re.finditer(r"\[\s*(\d+)\s*,\s*\"?(image|table)\"?\s*\]", ans, re.I):
        t = int(m.group(1)) - 1
        if 0 <= t < T:
            out.add((t, "visual" if m.group(2).lower() == "image" else "struct"))
    return frozenset(out)


class VLMJudge:
    def __init__(self, mid):
        import chart_split as CS
        self.r = CS.Reader(mid, device="auto" if "32B" in mid or "72B" in mid else "cuda")

    def __call__(self, steps, answer):
        import torch
        txt = prompt_text(steps, answer, True)
        content = [{"type": "image"} for _ in steps] + [{"type": "text", "text": txt}]
        p = self.r.processor
        chat = p.apply_chat_template([{"role": "user", "content": content}],
                                     tokenize=False, add_generation_prompt=True)
        imgs = [s["img"] for s in steps]
        try:
            inp = p(text=[chat], images=imgs, padding=True, return_tensors="pt")
        except (ValueError, TypeError):
            inp = p(text=[chat], images=[imgs], padding=True, return_tensors="pt")
        inp = inp.to(self.r.model.device)
        import chart_split as CS
        inp = CS._cast_inputs(inp, self.r.model)
        with torch.no_grad():
            o = self.r.model.generate(**inp, max_new_tokens=80, do_sample=False)
        return p.batch_decode(o[:, inp.input_ids.shape[1]:], skip_special_tokens=True)[0]


class APIJudge:
    def __init__(self, model, thinking="disabled", max_tokens=None):
        from openai import OpenAI
        self.c = OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"],
                        base_url="https://api.deepseek.com")
        self.m = model
        self.thinking = thinking
        self.max_tokens = max_tokens or (120 if thinking == "disabled" else 32768)

    def call(self, steps, answer):
        """Return (text, status); status is the finish reason or the last error."""
        txt = prompt_text(steps, answer, False)
        status = ""
        for k in range(6):
            try:
                r = self.c.chat.completions.create(
                    model=self.m, messages=[{"role": "user", "content": txt}],
                    max_tokens=self.max_tokens,
                    temperature=0,
                    extra_body={"thinking": {"type": self.thinking}})
                return r.choices[0].message.content or "", r.choices[0].finish_reason
            except Exception as e:
                status = "%s: %s" % (type(e).__name__, str(e)[:120])
                time.sleep(10 * (k + 1))
        return "", status

    def __call__(self, steps, answer):
        return self.call(steps, answer)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", required=True)
    ap.add_argument("--judge_model", default=None)
    ap.add_argument("--api", default=None)
    ap.add_argument("--api_model", default="deepseek-flash")
    ap.add_argument("--api_thinking", default="disabled", choices=["disabled", "enabled"])
    ap.add_argument("--api_max_tokens", type=int, default=None,
                    help="completion budget; defaults to 120, or 32768 with thinking enabled")
    ap.add_argument("--workers", type=int, default=1,
                    help="parallel requests for the API judge")
    ap.add_argument("--resume", default=None,
                    help="earlier output; rows with an answer are kept and only blank ones are re-queried")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    D = json.load(open(a.inp))
    info, T = D["args"]["info"], D["args"]["T"]
    judge = APIJudge(a.api_model, a.api_thinking, a.api_max_tokens) if a.api else VLMJudge(a.judge_model)
    todo = []
    for r in D["rows"]:
        if not (r.get("clean_ok") and r.get("fail")):
            continue
        ep = CH.make_episode(r["seed"], T, info)
        todo.append((r, trace(ep, r)))
    keep = {}
    if a.resume and os.path.exists(a.resume):
        keep = {x["seed"]: x for x in json.load(open(a.resume))["rows"] if x.get("raw")}
    run = [x for x in todo if x[0]["seed"] not in keep]
    if a.api:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max(1, a.workers)) as ex:
            res = list(ex.map(lambda x: judge.call(x[1], x[0]["answer"]), run))
    else:
        res = [(judge(st, r["answer"]), "") for r, st in run]
    got = {x[0]["seed"]: y for x, y in zip(run, res)}
    rows = []
    for r, st in todo:
        if r["seed"] in keep:
            rows.append(keep[r["seed"]])
            continue
        ans, status = got[r["seed"]]
        pred = parse(ans, T)
        F = frozenset((t, c) for t in r["fault_steps"] for c in CH.CHANNELS)
        Ds = [frozenset(map(tuple, S)) for S in r["Dstar"]]
        U = frozenset(map(tuple, r["union_Dstar"]))
        psteps = sorted({t for t, _ in pred})
        rows.append({"seed": r["seed"], "raw": ans[:200],
                     "pred": sorted(map(list, pred)),
                     "eq_F": int(pred == F), "in_Dstar": int(pred in Ds),
                     "within_union": int(bool(pred) and pred <= U),
                     "steps_eq_faulted": int(psteps == sorted(r["fault_steps"])),
                     "first_step_ok": int(bool(psteps) and psteps[0] == min(r["fault_steps"])),
                     "identifiable": r["identifiable"], "empty": int(not pred),
                     "status": status})
    def m(k, rs=rows):
        return float(np.mean([x[k] for x in rs])) if rs else None
    ide = [x for x in rows if x["identifiable"]]
    non = [x for x in rows if not x["identifiable"]]
    summ = {"n": len(rows), "eq_F": m("eq_F"), "in_Dstar": m("in_Dstar"),
            "within_union": m("within_union"), "steps_eq_faulted": m("steps_eq_faulted"),
            "first_step_ok": m("first_step_ok"), "empty": m("empty"),
            "eq_F_identifiable": m("eq_F", ide), "in_Dstar_nonidentifiable": m("in_Dstar", non),
            "eq_F_nonidentifiable": m("eq_F", non), "n_identifiable": len(ide),
            "no_answer": int(sum(1 for x in rows if not x.get("raw")))}
    json.dump({"args": vars(a), "summary": summ, "rows": rows}, open(a.out, "w"))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
