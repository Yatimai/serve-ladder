# serve-ladder

Serving a 120-billion-parameter model on two rented GPUs: how many requests per second hold a fixed response-time
target, what a million tokens then costs, where the slowest requests lose their time, and which serving settings
raise the rate.

Result: two copies of the model hold 4.8 requests/s within the target, at $0.56 per million tokens, input and
output. Two serving settings raise this to 19.1 requests/s, at $0.15, with the same model on the same GPUs: prompts
read in chunks of 1,280 tokens, and a router that also counts the tokens each copy still has to read. What limits
the reference: a step that reads a long prompt lasts over 40 ms, and every answer in progress waits.

- **Model**: `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4`, the NVFP4 quantization published by NVIDIA, served
  as published. It is a hybrid model, with Mamba layers and attention layers, and a mixture of experts: 12 of its
  120 billion parameters are active for each token.
- **Serving**: vLLM 0.34.0, one copy of the model on each of two NVIDIA B200 GPUs rented from Modal, behind
  vllm-router 0.1.17, which sends each request to the copy with fewer requests in progress. The load generator
  (`vllm bench serve`) runs in the same container and sends each prompt as token ids to the completions endpoint.
- **Traffic**: 4,000 requests that replay a slice of the Azure LLM inference trace 2024 (conversations) for the
  arrival times and the lengths, with prompts taken from WildChat-1M.
- **Target** (SLO): at most 450 ms to the first token (TTFT) and at most 40 ms per output token (TPOT: each
  answer's average after its first token), judged on each run by an early-stopping rule: a run holds when at most
  25 of its 4,000 requests are over the first limit, and at most 25 over the second. The limits and the rule come
  from a public benchmark, named in the note at the end of this page.

## Result

![Requests per second held within the target, one bar per rung](figure/ladder.svg)

The figure is drawn from the table below by `figure/ladder_figure.py`
(`python3 -I -B figure/ladder_figure.py README.md figure/ladder.svg`).

| rung | setup | requests/s held | $ per million tokens, input and output | $ per million output tokens |
|---|---|---|---|---|
| reference | `nvidia-nvfp4-2x1`: two copies; an engine step reads up to 16,384 prompt tokens (vLLM's default on a B200) | 4.8 | 0.56 | 9.26 |
| smaller chunks | `nvidia-nvfp4-2x1-chunk1024`: prompts read in chunks of 1,024 tokens (chunked prefill) | 9.5 | | |
| split | `nvidia-nvfp4-1p1d`: one GPU reads the prompts, the other writes the answers (prefill/decode disaggregation) | 8.0 | | |
| smaller chunks and routing | `nvidia-nvfp4-2x1-chunk1024-kv`: chunks of 1,024 tokens, and the router also counts the tokens each copy still has to read (load-aware routing, counted in tokens) | 16.0 | | |
| chunks of 1,280 and routing | `nvidia-nvfp4-2x1-chunk1280-kv`: the same with chunks of 1,280 tokens | 19.1 | 0.15 | 2.39 |

A rate is held when all the runs at that rate hold the target: 5 runs per machine, each in its own server start.
The reference and the winner were measured on two machines (10 runs), the three other rungs on one (5 runs). The
cost is computed for the reference and for the winner.

**What limits the reference.** The engine writes all the answers in progress together, one token per engine step,
and a step lasts about 5 ms. When a step also reads the prompt of a new request, it lasts longer: over 40 ms for a
long prompt, and every answer in progress waits. A long answer hardly notices one slow token. An answer of 2 to 8
tokens does: its average goes over the limit, and 600 of the 4,000 requests ask for 8 tokens or fewer. So the
reference is not limited by GPUs that are full: at its limit each GPU is busy about 86% of the time, but nearly all
its steps write for 1 to 4 answers, and a step that writes for 5 to 8 takes only a quarter longer (step 3, table
C). The remedies read the prompts in smaller chunks and spread the requests better. The ladder therefore shows what
holds under this rule and on this traffic; it is not a gain of the same size in the raw capacity of the two GPUs.

**What each remedy changes.** Every rung is judged by the same rule.

- Smaller chunks (9.5 requests/s). An engine step reads up to 1,024 prompt tokens, so the steps that read stay
  short: at most 3 requests per run are over 40 ms per token, compared with 7 to 20 for the reference. From this
  rung on, the limit that fails first is the one on the first token: a long prompt now takes several steps to read
  (the longest, 7,962 tokens, at least 8). One step heavier, at 11.3 requests/s, 29 requests are over 450 ms to the
  first token, where 25 are allowed.
- Routing (16.0). The router also counts the prompt tokens each copy still has to read, not only its requests in
  progress. At 11.3 requests/s, 7 requests are over 450 ms to the first token, where 25 are allowed.
- Chunks of 1,280 (19.1). Between two tokens there is room left: with chunks of 1,024 tokens, 95% of the steps that
  read a prompt take 30.7 ms or less, where 40 ms are allowed. Larger chunks use it: a long prompt is read in fewer
  steps.
- The split (8.0). One GPU reads the prompts and the other writes the answers. It was measured alone and holds a
  lower rate than the smaller chunks.

The winner is the rung that holds the highest rate; it was then measured again on a second machine, which confirms
it.

The routing rule of vllm-router is called kv_aware, after the cache (KV) of each copy. The Azure trace publishes
neither the text of its requests nor a fingerprint of it. These runs are therefore the case where the cache does
not help: the prompts were assigned so that no request reuses what another one left in it (for this model, vLLM
0.34.0 reuses the start of a prompt in whole blocks of 4,224 tokens, and no two prompts share more than 564), and
the server reads every token of every prompt.

The cost is the rent of the machine ($18.54 to $18.60 an hour) divided by the tokens it serves in a run, counted
over the run's measured time up to its last answer; the costliest run is published, rounded up to the cent. The
last column divides the same rent by the output tokens alone.

## The four steps

Each step has its own page; its tables are the program's output, unedited.

### 1. Quality: is this the model NVIDIA published? ([page](docs/step1_quality.md))

With NVIDIA's own evaluation tool and settings (NeMo Evaluator, nemo-skills container 26.03), our serving setup
(vLLM 0.34.0 on one B200) reproduces NVIDIA's published scores for NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4 on 2 of
2 benchmarks (MMLU-Pro, GPQA Diamond without tools). A score counts as reproduced when it differs from NVIDIA's
score by less than two standard errors of the difference, sampling noise counted on both sides. All differences,
allowed ranges and widths are computed before rounding. IFBench, measured in the same run, is reported below
without a verdict.

- MMLU-Pro: NVIDIA 83.33, ours 83.65 (standard error 0.17, estimated from a second sample on 2,000 random
  questions), difference +0.32, allowed ±0.48: reproduced.
- GPQA Diamond: NVIDIA 79.42, ours 79.67 (standard error 0.62; the evaluation tool's own estimate, from the spread
  of its 8 runs: 0.76), difference +0.25, allowed ±1.77: reproduced.
- IFBench gets no verdict: NVIDIA's card gives 73.30 for "IFBench (prompt)" without saying whether this is the
  strict or the loose prompt-level score. Ours: strict 63.01 (standard error 0.64), loose 72.24 (standard error
  0.65).

LiveCodeBench, also on NVIDIA's card, was not run: the page says why. Steps 2 to 4 serve the same model with the
same server options, except the context length (10,240 tokens for the trace instead of 262,144) and, in step 4, the
options of each remedy.

### 2. Cost: the rate two copies hold, and its price ([page](docs/step2_cost.md))

- At 4.8 requests/s, nvidia-nvfp4-2x1 held the SLO in all 10 runs on two machines (requests over 40 ms per output
  token: 7 to 20; over 450 ms to the first token: 0; 25 allowed for each); one step heavier, at 5.7 requests/s, in
  8 of 10.

### 3. The slowest 1%: where the milliseconds go ([page](docs/step3_tail.md))

One run with a recorder of the engine's steps inside vLLM, at step 2's published rate.

Take the 40 slowest requests by time per output token (the slowest 1%) and, for each, its longest gap between two
tokens. For 37 of the 40, that gap falls on an engine step that also read another request's prompt. Such steps are
rare: only 1.4% of all the gaps of the run fall on one. Yet 72.3% of its gaps over 40 ms do. On the GPU, these
steps lasted 14.6 times as long (median) as steps that wrote for the same number of answers without reading a
prompt.

### 4. Remedies: serving settings that raise the rate ([page](docs/step4_remedies.md))

- At 19.1 requests/s, nvidia-nvfp4-2x1-chunk1280-kv held the SLO in all 10 runs on two machines (requests over 40
  ms per output token: 1 to 6; over 450 ms to the first token: 11 to 21; 25 allowed for each). The run that found
  this rate, in the search of the first machine, also held, with 25 requests over 450 ms to the first token:
  exactly the number allowed.
- One step heavier, at 22.7 requests/s, nvidia-nvfp4-2x1-chunk1280-kv failed in the search of its first machine
  (one run).

The remedies of this step are serving settings only: chunk size, routing, split. None changes the model or its
numeric recipe, so every rate is measured with the model and the recipe whose quality step 1 checked. MTP (the
model drafts several tokens ahead to write faster) is off, as in NVIDIA's published evaluation settings: in vLLM
0.34.0, with its default Mamba kernel, turning it on drops the stochastic rounding that is part of that recipe.

In production, the routing and the split exist on Kubernetes in llm-d and NVIDIA Dynamo. Their routing also prefers
a copy that already holds the start of the prompt; this traffic was built with nothing to reuse.

## How to read these numbers

- One slice of traffic. Every run replays the same 4,000 requests of the trace (88 s of real traffic), stretched in
  time to set the rate; the prompts change from one run to the next of a server start. The stretch factors form a
  grid whose neighbours differ by a factor of 1.19: "one step heavier" is the next rate of that grid. A run lasts a
  whole number of seconds, so at some rates it also plays the next few requests of the trace. The slice was picked
  by a rule, not by hand. First an ordinary hour of the week: half of the week's hours are busier, half are
  quieter. Then, in that hour, an ordinary slice of 4,000 requests: half of the hour's slices are faster, half are
  slower. Mean input 1,819 tokens, mean output 115. Another slice could give another figure.
- The rule is stricter than a 99th percentile here. With 4,000 requests per run (up to 4,010 at some rates), the
  early-stopping rule allows 25 requests over each limit (0.625%), about the 99.4th percentile rather than the
  99th. One percent of 4,000 requests would be 40: the rule allows fewer so that one run of this size shows, with
  99% confidence, that the limit holds for 99% of requests.
- Each answer has the length the trace gives: the client asks for that many tokens and the server ignores the end
  of text.
- The cost assumes a machine that serves at its published rate all the time. It is the bill of the whole rented
  container (two B200, 32 CPU cores, 262,144 MiB of memory) divided by the tokens served. A machine that serves
  half of the time costs twice as much per token.
- Two kinds of processors. The B200 containers Modal gave us had one of two kinds of processors, told apart by a
  fixed computation timed at each container's start (`cpu_fingerprint_s`; fast below 0.20 s; the values are in
  [docs/data.md](docs/data.md)). Step 2's first machine had a fast one, its second machine and step 3's machine a
  slow one. Step 4's launcher refuses a container with a slow processor, so that a difference between two rungs
  comes from the remedy and not from the processor. Both runs of the reference that failed at 5.7 requests/s are on
  step 2's first machine, the fast one; with one machine of each kind, this does not tell whether the processor is
  the cause. Step 4's figures hold for fast processors only, and are compared with step 2's first machine.

## Reproducing

The programs that read the published data use Python's standard library only (run here with Python 3.12). The clone
is large: `data/` holds 456 MB in 247 files, 6 of them over 50 MB (the largest: 88 MB).

```
# step 2: the tables of docs/step2_cost.md
echo '{}' > /tmp/no_prices.json   # stays empty: the published records hold each machine's price per second
python3 -I -B step2_cost/summarize_cost.py /tmp/no_prices.json data/step1/verdict_public.json \
    data/step2/step2_machine1_20261201_1 data/step2/step2_machine2_20261202_1
```

The pages of steps 2 to 4 give the commands that rebuild their tables from `data/`; step 1's page quotes the
sentences of `data/step1/verdict_public.json`. Each page also lists the tests of its programs.

A new measurement needs a Modal account, two B200 GPUs, the trace file and the text sets (the prompts), which this
repository does not hold: [docs/data.md](docs/data.md) says how they are made.

## Layout

| folder | what it holds |
|---|---|
| `step1_quality/` | step 1: NVIDIA's evaluation tool run against our server, and the rule of the verdict |
| `step2_cost/` | step 2: the launcher (two copies, router, client), the search of the rate, the tables |
| `step3_tail/` | step 3: the recorder of the engine's steps (vLLM plugins), the analysis of the slowest requests, the tables |
| `step4_remedies/` | step 4: the remedies' launcher, the reading rules, the ranking, the tables |
| `bench/`, `trace/` | the client side: the trace, the text sets, the checks of a run |
| `settings/` | the settings of step 4's machines; `step3-base.json`, the common settings (servers, client, loads) they are written from. Step 2's commands are recorded in `data/step2/`. |
| `data/` | the records of every run that counts in a published number |
| `docs/` | one page per step, and the data guide |
| `figure/` | the figure of this page, and the program that draws it |

## Licence

MIT for this repository's own code and texts: see [LICENSE](LICENSE). Files that come from other projects keep
their licence: see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Note on the benchmark behind the target

The two limits (those of its Llama 2 70B interactive scenario) and the early-stopping rule used here are taken
from the rules of the MLPerf® Inference benchmark. These are not MLPerf® results: the model, the traffic and the
load generator are not the benchmark's, and nothing here was submitted to MLCommons Association. Result not verified
by MLCommons Association.

The MLPerf name and logo are registered and unregistered trademarks of MLCommons Association in the United States
and other countries. All rights reserved. Unauthorized use strictly prohibited. See www.mlcommons.org for more
information.
