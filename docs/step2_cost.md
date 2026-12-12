# Step 2. Cost: the rate two copies hold, and its price

Two copies of the model, one per B200, behind vllm-router. The client replays the trace at a chosen speed; a run
holds when the early-stopping rule accepts both limits (450 ms to the first token, 40 ms per output token). The
published rate is the highest one that held in every run, with a margin measured one step heavier.

## Result

Two copies hold 4.8 requests/s: at that rate all
10 runs, on two machines, hold. One step heavier, at
5.7 requests/s,
8 of 10 hold. At the published rate a million tokens, input and output, costs
$0.56
($9.26 per million output tokens).

The time per output token is what stops this setup, not the first token: at the published rate,
7 to 20 requests per run are over 40 ms per output token and
0 over 450 ms to the first token, for
25 allowed each. Every one of these slow requests is an answer of
2 to 8 output tokens.

## The setup

- Servers: two `vllm serve` processes, one per GPU, each with
  `--kv-cache-dtype fp8 --mamba-ssm-cache-dtype float16 --enable-mamba-cache-stochastic-rounding --mamba-cache-philox-rounds 5 --max-model-len 10240 --reasoning-parser-plugin <model folder>/super_v3_reasoning_parser.py --reasoning-parser super_v3 --max-num-seqs 512 --max-num-batched-tokens 16384 --enable-chunked-prefill`.
- Router: vllm-router 0.1.17, policy PowerOfTwo.
- Client: vllm bench serve, --endpoint /v1/completions, --ignore-eos, --dataset-name timed_trace, sent to the router at 127.0.0.1, in the same container as the servers. Every table of step 4 gives the
  lag of the client's sends behind the trace's schedule.
- The commands each machine recorded are in `data/step2/*/expected_commands.json`.

## Words

- **load (m)**: the factor by which the trace's times are stretched; a smaller m is a heavier load. The column
  requests/s gives the rate that results, rounded down to 0.1. Two neighbouring loads of the grid differ by a factor
  1.19: "one step heavier" is the next load of that grid.
- **run**: the trace replayed at one load for the whole number of seconds that sends 4,000 requests; every request
  whose time falls within that duration is sent, hence 4,000 requests or a few more. A run at the published rate
  lasts 827 s.
- **time to first token, time per output token**: as the client measures them for each request; the time per output
  token of a request is (its total time - its time to first token) / (its output tokens - 1), for the requests of
  more than one output token. `TTFT`, `TPOT` and `SLO` in the sentences below are these two times and the target.
- **text set**: the prompts of a run, as token ids, one per request of the trace. Each run of a server start plays
  another text set, and no two prompts of the sets share a whole cache block: a run finds nothing in the server's
  prefix cache, whatever ran before it (`trace/fill_texts.py`, `trace/check_texts.py`).
- **block**: one start of the servers, then its runs. A margin block plays the heavier load, then the published one.
- **machine**: one rented container (two B200). The first machine ran the search, then its margin blocks; the
  second machine ran margin blocks at the same two loads.
- **search**: the block that finds the two loads of the margin. Its
  3 long runs: at
  9.5 and 8.0 requests/s the run fails
  (46 and 33 requests over 40 ms per output token), at
  5.7 it holds
  (21). The margin blocks play that load and the next lighter one.

## Tables

Written by `step2_cost/summarize_cost.py` from `data/step2/`. Two things to know before reading them:

- The cost of a load is computed on each of its runs (the machine's price per second over the tokens per second
  of the run); the highest is published, rounded up to the cent. The four machines with a published cost (the two of
  this step and the two of step 4's winner) cost
  $18.54 to $18.60 an hour.
- The table "gap run" compares prompts of random tokens with the WildChat prompts: four runs at the heavier load,
  on one server start (margin 5 of step2_machine2_20261202_1).

| load (m) | requests/s | runs held | runs | over 40 ms per output token | over 450 ms to the first token | machines |
|---|---|---|---|---|---|---|
| 7.92 | 5.7 | 8 | 10 | 10 to 27 | 0 | 1, 2 |
| 9.42 | 4.8 | 10 | 10 | 7 to 20 | 0 | 1, 2 |

| machine | block | load (m) | requests/s | held | over 40 ms per output token | over 450 ms to the first token |
|---|---|---|---|---|---|---|
| 1 | 1 | 7.92 | 5.7 | no | 27 | 0 |
| 1 | 1 | 9.42 | 4.8 | yes | 19 | 0 |
| 1 | 2 | 7.92 | 5.7 | yes | 19 | 0 |
| 1 | 2 | 9.42 | 4.8 | yes | 20 | 0 |
| 1 | 3 | 7.92 | 5.7 | yes | 20 | 0 |
| 1 | 3 | 9.42 | 4.8 | yes | 17 | 0 |
| 1 | 4 | 7.92 | 5.7 | yes | 24 | 0 |
| 1 | 4 | 9.42 | 4.8 | yes | 20 | 0 |
| 1 | 5 | 7.92 | 5.7 | no | 26 | 0 |
| 1 | 5 | 9.42 | 4.8 | yes | 17 | 0 |
| 2 | 1 | 7.92 | 5.7 | yes | 16 | 0 |
| 2 | 1 | 9.42 | 4.8 | yes | 12 | 0 |
| 2 | 2 | 7.92 | 5.7 | yes | 13 | 0 |
| 2 | 2 | 9.42 | 4.8 | yes | 15 | 0 |
| 2 | 3 | 7.92 | 5.7 | yes | 15 | 0 |
| 2 | 3 | 9.42 | 4.8 | yes | 15 | 0 |
| 2 | 4 | 7.92 | 5.7 | yes | 15 | 0 |
| 2 | 4 | 9.42 | 4.8 | yes | 7 | 0 |
| 2 | 5 | 7.92 | 5.7 | yes | 10 | 0 |
| 2 | 5 | 9.42 | 4.8 | yes | 10 | 0 |

- With 4,000 requests per run (4,005 at 5.7 requests/s), the early-stopping rule allows 25 requests over each limit (0.625%), about the 99.4th percentile rather than the 99th: the two runs that failed at 5.7 requests/s had their p99 time per output token under 40 ms, but 27 and 26 requests over it.

| setup | max_rate_within_slo_rps | cost_per_m_tokens_usd | cost_per_m_output_tokens_usd | quality (step 1) |
|---|---|---|---|---|
| nvidia-nvfp4-2x1 | 4.8 | 0.56 | 9.26 | MMLU-Pro reproduced; GPQA Diamond reproduced; IFBench no verdict |

- nvidia-nvfp4-2x1 sustains 4.8 requests/s within the SLO under the early-stopping rule (p99 TTFT <= 450 ms, p99 TPOT <= 40 ms), at $0.56 per million tokens, input and output ($9.26 per million output tokens).
- At 4.8 requests/s, nvidia-nvfp4-2x1 held the SLO in all 10 runs on two machines (requests over 40 ms per output token: 7 to 20; over 450 ms to the first token: 0; 25 allowed for each); one step heavier, at 5.7 requests/s, in 8 of 10.
- Real text or random tokens: on one server start, two runs of each gave about the same number of slow requests, and a mean time per output token within 5% (real text slightly slower). Every other figure of this project uses real text.

| gap run | prompts | over 40 ms per output token | over 450 ms to the first token | mean time per output token (ms) | mean time to first token (ms) | output tokens/s |
|---|---|---|---|---|---|---|
| 1 | random tokens | 17 | 0 | 6.50 | 80.5 | 662.3 |
| 2 | WildChat | 17 | 0 | 6.67 | 82.7 | 662.2 |
| 3 | WildChat | 13 | 0 | 6.68 | 82.1 | 662.3 |
| 4 | random tokens | 12 | 0 | 6.37 | 83.9 | 662.3 |

- In the 20 runs listed above, every request over 40 ms per output token had 2 to 8 output tokens (333 of 337 had 5 or fewer), and no request took over 450 ms to the first token.
- The server keeps vLLM's default token budget per step on B200 (max_num_batched_tokens, 16,384 tokens); smaller budgets are measured in step 4.

| requests/s | runs | p99 time to first token, per run (ms) | p99 time per output token, per run (ms) | input tokens/s (two GPUs) | output tokens/s (two GPUs) | requests in flight at once (two GPUs), at most |
|---|---|---|---|---|---|---|
| 5.7 | 10 | 188.7 to 203.4 | 26.8 to 33.6 | 10,441 to 10,443 | 662 | 17 to 19 |
| 4.8 | 10 | 184.0 to 198.6 | 23.9 to 32.5 | 8,778 to 8,779 | 556 | 16 to 17 |

Machines: machine 1 step2_machine1_20261201_1 ($0.0051519 per second, rounded to 7 decimals), machine 2 step2_machine2_20261202_1 ($0.0051510 per second, rounded to 7 decimals).
vLLM 0.34.0; vllm-router 0.1.17; trace 208a9e83; text sets meta 26f8be88.
Quality: step 1's verdict_public.json (md5 072af298).

## Rebuilding the tables

```
echo '{}' > /tmp/no_prices.json
python3 -I -B step2_cost/summarize_cost.py /tmp/no_prices.json data/step1/verdict_public.json \
    data/step2/step2_machine1_20261201_1 data/step2/step2_machine2_20261202_1
```

The prices file stays empty: the published records hold each machine's price per second.

## What is published

`data/step2/` holds, for each machine, the records that remake every number above: the settings that make the
result, each block's summary, and the client's per-request results of every run that counts, reduced to the fields
the tables read. The raw logs, the prompts and the answers are not published. `expected_commands.json` holds the
commands each machine recorded; `step2_cost/test_commands.py` checks that the launcher emits exactly these.

## Running the tests

```
python3 -I -B step2_cost/test_search.py
python3 -I -B step2_cost/test_summarize_cost.py <empty work folder>
python3 -I -B step2_cost/test_public_copy.py <empty work folder>
```

`test_commands.py`, `test_cost_parts.py` and `test_run_local.py` also take the trace file (see
[data.md](data.md)) and need the modal package; their first lines give their arguments. For example, from
`step2_cost/`, with `D=../data/step2`:

```
python -I -B test_commands.py <trace.jsonl> <empty work folder> \
    $D/step2_machine1_20261201_1/expected_commands.json $D/step2_machine1_20261201_1/run_summary.json \
    $D/step2_machine2_20261202_1/expected_commands.json $D/step2_machine2_20261202_1/run_summary.json
```
