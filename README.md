# Multimodel

Code for measuring how blame can be assigned when a multimodal agent fails.

An agent reads a task through several perception channels, for example an image,
an OCR transcript, and a structured description of a web page. When the agent
fails, the scripts restore every subset of the corrupted channels to a reference
("veridical") reading, rerun the agent with greedy decoding, and record which
restorations repair the failure. From these rollouts they compute

- the **minimal decisive family** D\*, the set of all minimal repairs;
- whether the **corrupted set** F is identifiable, that is, whether D\* = {F};
- the **degree of responsibility** of each corrupted site, which under monotone
  repair equals 1 / (size of the smallest minimal repair that contains it), and
  0 for a site that belongs to no minimal repair;
- the output and the errors of common blame procedures: a size-ordered
  counterfactual search (`coupled`), independent single-channel ablation
  (`indep`), anomaly-based attribution (`anomaly`), Shapley attribution, and
  language-model judges.

## Minimal working example

`mwe.py` needs only the Python standard library and runs in a second. It defines
a toy agent that reads one value through an image and a table, applies three
fusion rules, and prints D\*, identifiability, responsibility, and what the
size-ordered search returns.

```bash
python mwe.py
```

Expected output (abridged):

```
rule=substitutable F={img@1, tab@1}
  minimal repairs D*  : {img@1}, {tab@1}
  F identifiable      : False
  responsibility      : img@1=1.00, tab@1=1.00
rule=dominant      F={img@1, tab@1}
  minimal repairs D*  : {img@1, tab@1}
  F identifiable      : True
  responsibility      : img@1=0.50, tab@1=0.50
rule=image_first   F={img@1, tab@1}
  minimal repairs D*  : {img@1}
  responsibility      : img@1=1.00, tab@1=0.00
```

When either channel can be repaired alone, each corruption is a but-for cause
(responsibility 1) and the corrupted set is not the unique minimal repair. When
only the joint repair works, the corrupted set is identifiable and each
corruption has responsibility 1/2.

A first run with a real vision-language reader (one GPU, about a minute after
the model download):

```bash
pip install -r requirements.txt
python chart_ctrl.py --model Qwen/Qwen2-VL-2B-Instruct --info split --trials 10 --out demo_split.json
```

The summary printed at the end reports clean accuracy, how often each single
fault and the double fault break the reader, and the fraction of decisive
double faults with D\* = {F}.

## Settings and scripts

| Setting | Script | Notes |
|---|---|---|
| Controlled charts | `chart_ctrl.py`, `ctrl_manip.py` | `--info dup`, `codedup`, `split`, or `codeonly`; same fault mechanism in all four; `--temp` and `--reps` for sampled decoding; `ctrl_manip.py` checks what the chart alone and the table alone can answer; `--device auto` splits a model too large for one GPU between GPU and CPU memory |
| Multi-step chart episodes | `chain_chart.py` | chained lookups so that an early misread changes later steps; `--T` steps, `--n_fault_steps`, `--fault_steps early`; stores every decisive restoration set and the repair-restricted responsibility of each corrupted site |
| Language-model judges | `judge_attr.py` | scores a local VLM judge (`--judge_model`) or an API judge (`--api deepseek`) against F and D\* on `chain_chart.py` output |
| DocVQA, injected faults | `docvqa_v3.py` (uses `docvqa_v2.py`) | image and OCR transcript |
| DocVQA, natural failures | `docvqa_organic.py` | low- vs high-resolution page and OCR |
| Reference-reading checks | `veridical_check.py` | gold answer in the OCR at several resolutions, and D\* under each reference; `--data cord` for receipts; `--shard`/`--merge` |
| Web steps (Mind2Web) | `m2w_stage4.py` (uses `m2w_stage3.py`) | 2 or 3 channels |
| Web steps, natural failures | `m2w_organic.py` | |
| Multi-step web episodes | `m2w_multistep.py` | consecutive steps of one task with the agent's own action history |
| Receipts (CORD), API reader, sharding | `harness.py` | wraps the DocVQA and web scripts |
| Original split-chart design | `chart_split.py` | |
| Earlier chart episodes | `percept_vlm_pilot.py`, `percept_vlm_v2.py`, `percept_vlm_v3.py` | |
| Analysis | `stoch_analysis.py`, `blame_errors.py`, `paper_tables.py`, `paper_rev.py`, `analyze_stability.py`, `sampling_stability.py` | run on saved result files, except `sampling_stability.py` |
| Utilities | `merge_shards.py`, `merge_api.py`, `analyze_r3.py` | merging shards, bootstrap summaries |

## Setup

Python 3.11 with PyTorch, Hugging Face `transformers` (tested with 4.56.2) and
`datasets`, EasyOCR, Pillow, NumPy, Matplotlib, and the OpenAI Python client
(only for API readers and judges). See `requirements.txt`. The experiments were
run with PyTorch 2.11 and CUDA 12.8 on NVIDIA GH200 GPUs; a single GPU with
24 GB is enough for the 2B to 8B readers.

Datasets are downloaded from the Hugging Face Hub on first use:
`lmms-lab/DocVQA`, `osunlp/Multimodal-Mind2Web`, and `naver-clova-ix/cord-v2`.
The chart settings are generated from seeds and need no download.

API judges and readers read the key from the `DEEPSEEK_API_KEY` environment
variable.

## Running the experiments

```bash
# Controlled charts, 300 trials per variant
for v in dup codedup codeonly split; do
  python chart_ctrl.py --model Qwen/Qwen2-VL-7B-Instruct --info $v --trials 300 --out ctrl_${v}.json
done

# Sampled decoding, then thresholded minimal repairs against the greedy run
python chart_ctrl.py --model Qwen/Qwen2-VL-7B-Instruct --info split --trials 150 --temp 0.7 --reps 10 --out stoch_split_t0.7.json
python stoch_analysis.py --inp "stoch_split_t*.json" --greedy ctrl_split.json --out stoch_summary.json

# Multi-step chart episodes and a judge
python chain_chart.py --model Qwen/Qwen2-VL-7B-Instruct --info split --T 5 --n_fault_steps 2 --episodes 300 --out chain_split.json
python judge_attr.py --inp chain_split.json --judge_model Qwen/Qwen2.5-VL-7B-Instruct --out judge_split.json
python judge_attr.py --inp chain_split.json --api deepseek --out judge_split_api.json
# reasoning mode, 16 parallel requests; --resume re-queries only blank answers
python judge_attr.py --inp chain_split.json --api deepseek --api_thinking enabled --workers 16 --resume judge_split_think.json --out judge_split_think.json

# Documents, receipts, and web steps with injected double faults
python docvqa_v3.py --model Qwen/Qwen2-VL-7B-Instruct --n_items 300 --out docvqa.json
python harness.py --target docvqa_v3 --data cord -- --model Qwen/Qwen2-VL-7B-Instruct --n_items 300 --out receipts.json
python m2w_stage4.py --model Qwen/Qwen2.5-VL-7B-Instruct --channels 2 --n_steps 200 --out web_2ch.json
python m2w_stage4.py --model Qwen/Qwen2.5-VL-7B-Instruct --channels 3 --n_steps 200 --out web_3ch.json

# Natural failures
python docvqa_organic.py --model Qwen/Qwen2-VL-7B-Instruct --n_items 150 --out docvqa_natural.json
python m2w_organic.py --model Qwen/Qwen2.5-VL-7B-Instruct --channels 3 --n_steps 150 --out web_natural.json

# Multi-step web episodes
python m2w_multistep.py --model Qwen/Qwen2.5-VL-7B-Instruct --K 3 --n_fault_steps 2 --channels 2 --episodes 250 --out web_multistep.json

# Reference readings: receipts in 4 shards, then merge
for s in 0 1 2 3; do
  python veridical_check.py --model Qwen/Qwen2-VL-7B-Instruct --data cord --n_items 2000 \
      --lo_side 800 --sides 800,1200,1600,2400 --shard $s --nshards 4 --out verid_cord_s$s.json
done
python veridical_check.py --merge verid_cord_s?.json --lo_side 800 --sides 800,1200,1600,2400 --out verid_cord.json

# Blame errors over saved results
python blame_errors.py blame_errors.json docvqa.json web_3ch.json web_natural.json
```

Each script writes a JSON file with its arguments, a summary, and one record per
trial, including the minimal repairs and the output of each blame procedure.
`paper_rev.py RESULTS_DIR [REV_DIR]` adds item-clustered bootstrap intervals for natural versus injected comparisons, Holm-adjusted Fisher tests, exclusion counts, responsibility computed directly from the repair map, Shapley sets, and judge scores with partial credit and trivial baselines.
`paper_tables.py RESULTS_DIR OUT.json` recomputes every summary statistic
(rates, Wilson intervals, blame-error breakdowns) from a directory of these
files, using the output names of the commands above with a reader suffix
(for example `base_docvqa_v3_q2vl7.json`, `ctrl_split_q2vl7.json`); see the
script for the expected names.

## Reproducibility

Every trial uses a seed derived from its index, which fixes chart values,
decoys, faulted steps, and distractor sampling, and dataset items are taken in
an order fixed by a seeded shuffle. With greedy decoding, the minimal repairs
of every trial are a deterministic function of these choices. EasyOCR runs on
the CPU in the natural-failure and web conditions so that the OCR output does
not depend on the GPU type.

## License

MIT; see `LICENSE`.
