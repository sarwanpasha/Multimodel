"""
Manipulation check for the controlled charts: can each channel answer alone?
===========================================================================

For each trial of chart_ctrl.py (same seeds, same items) the reader is asked
for the target value three times on clean channels: with the chart image only,
with the table only, and with both.  The variants are designed so that both
channels answer alone (dup, codedup), only the table answers alone (codeonly),
or neither answers alone (split); this script measures whether the readers
behave accordingly.

Usage
  python ctrl_manip.py --model Qwen/Qwen2-VL-7B-Instruct --info split --trials 300 --out manip_split.json
"""
import argparse, json, re, time
import numpy as np

import chart_split as CS
import chart_ctrl as CC


def ask(reader, img, table, target, info):
    import torch
    p_img, p_tab = CC.PROMPT[info]
    parts = ["You are reading a bar chart."]
    if img is not None:
        parts.append("The chart is in the image. " + p_img)
    if table is not None:
        parts.append(p_tab)
    prompt = " ".join(parts) + ' What is the value for item "%s"?' % target
    if table is not None:
        prompt += "\n\n" + table
    prompt += "\n\nAnswer with ONLY the number."
    content = ([{"type": "image"}] if img is not None else []) + [{"type": "text", "text": prompt}]
    proc = reader.processor
    chat = proc.apply_chat_template([{"role": "user", "content": content}],
                                    tokenize=False, add_generation_prompt=True)
    imgs = [img] if img is not None else None
    try:
        inputs = proc(text=[chat], images=imgs, padding=True, return_tensors="pt").to(reader.device)
    except (ValueError, TypeError):
        inputs = proc(text=[chat], images=[imgs] if imgs else None, padding=True,
                      return_tensors="pt").to(reader.device)
    inputs = CS._cast_inputs(inputs, reader.model)
    with torch.no_grad():
        out = reader.model.generate(**inputs, max_new_tokens=8, do_sample=False)
    ans = proc.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
    m = re.search(r"-?\d+", ans)
    return int(m.group()) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2-VL-7B-Instruct")
    ap.add_argument("--device", default="cuda",
                    help="'auto' spreads a large model over GPU and CPU memory")
    ap.add_argument("--info", default="split", choices=CC.VARIANTS)
    ap.add_argument("--trials", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    reader = CS.Reader(a.model, device=a.device)
    rows, t0 = [], time.time()
    for i in range(a.trials):
        seed = a.seed + i
        try:
            it = CC.make_item(seed)
            target = it["names"][it["tgt"]]
            truth = it["values"][it["tgt"]]
            img = CC.image_of(it, a.info, False, {})
            tab = CC.table_of(it, a.info, False)
            r = {"seed": seed, "truth": truth}
            for mode, (im, tb) in {"image": (img, None), "table": (None, tab),
                                   "both": (img, tab)}.items():
                v = ask(reader, im, tb, target, a.info)
                r[mode] = v
                r[mode + "_ok"] = int(v == truth)
            rows.append(r)
        except Exception as e:
            rows.append({"seed": seed, "error": "%s: %s" % (type(e).__name__, str(e)[:160])})
        if i % 50 == 0:
            print("[%d] %.1f min" % (i, (time.time() - t0) / 60), flush=True)
    ok = [r for r in rows if "both_ok" in r]
    summ = {m: (float(np.mean([r[m + "_ok"] for r in ok])) if ok else None)
            for m in ("image", "table", "both")}
    summ["n"] = len(ok)
    summ.update({m + "_ci": CS.wilson(sum(r[m + "_ok"] for r in ok), len(ok)) if ok else None
                 for m in ("image", "table", "both")})
    json.dump({"args": vars(a), "summary": summ, "rows": rows}, open(a.out, "w"))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
