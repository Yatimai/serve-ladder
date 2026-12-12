# Step 4. Remedies: serving settings that raise the rate

Step 3 shows where the slowest requests lose their time: on engine steps that also read another request's prompt.
This step measures serving settings that act on that, each on a machine like step 2's first one, judged by step 2's
rule. The words load, run, block, machine and text set are defined on [step 2's page](step2_cost.md#words).

## Result

| setup | requests/s held |
|---|---|
| `nvidia-nvfp4-2x1` (the reference) | 4.8 |
| `nvidia-nvfp4-2x1-chunk1024` | 9.5 |
| `nvidia-nvfp4-1p1d` | 8.0 |
| `nvidia-nvfp4-2x1-chunk1024-kv` | 16.0 |
| `nvidia-nvfp4-2x1-chunk1280-kv` (the winner, two machines) | 19.1 |

What each remedy changes. Every rung is judged by the same rule.

- Smaller chunks (9.5 requests/s).
  An engine step reads up to 1,024 prompt tokens, so the steps that read stay short: at most
  3 requests per run are over 40 ms per token, compared with
  7 to 20 for the reference. From this rung on, the limit that fails first is the one on the first token: a long prompt now
  takes several steps to read (the longest,
  7,962 tokens, at least
  8). One step heavier, at
  11.3 requests/s,
  29 requests are over 450 ms to the first token, where
  25 are allowed.
- Routing (16.0).
  The router also counts the prompt tokens each copy still has to read, not only its requests in progress. At
  11.3 requests/s,
  7 requests are over 450 ms to the first token, where
  25 are allowed.
- Chunks of 1,280 (19.1).
  The section "Why 1,280" below gives the reason for this size.
- The split (8.0).
  One GPU reads the prompts and the other writes the answers. It was measured alone and holds a lower rate than the smaller chunks.

## The setups

In a setup's name, `2x1` is two copies of one GPU each, and `1p1d` one GPU that reads the prompts (prefill) and one
that writes the answers (decode).

- `nvidia-nvfp4-2x1`: step 2's setup, the reference. Two copies, vLLM's default token budget per step.
- `nvidia-nvfp4-2x1-chunk{S}`: the smaller chunks (chunked prefill). The same, with a token budget of S per engine step
  (`--max-num-scheduled-tokens S`, where step 2's servers keep 16,384), so that a step reads at most S prompt
  tokens.
- `nvidia-nvfp4-1p1d`: the split (prefill/decode disaggregation). One GPU reads the prompts, the other writes
  the answers; vLLM's NixlConnector carries each prompt's cache from the first to the second.
- `nvidia-nvfp4-2x1-chunk{S}-kv`: the smaller chunks with the routing (load-aware routing, counted in tokens). vllm-router 0.1.17 sends
  each request to the least loaded copy, counting the tokens left to read and the requests in flight
  (`--policy kv_aware` instead of `--policy power_of_two`).
- A setup whose name ends in `-tail` runs with step 3's step recorder; its runs are not part of any limit.

vLLM's prefix cache is on in every run and its counters show no hit: for this model, vLLM 0.34.0 reuses the start of a prompt in whole blocks of 4,224 tokens, and no two prompts of this traffic share more than 564. The prompts were assigned for that (`trace/fill_texts.py`, its rule 4 bis; `trace/check_texts.py` proves it); the 564 is counted on the text sets, which are not published.

The remedies of this step are serving settings only: chunk size, routing, split. None changes the model or its
numeric recipe, so every rate is measured with the model and the recipe whose quality step 1 checked. MTP (the
model drafts several tokens ahead to write faster) is off, as in NVIDIA's published evaluation settings: in vLLM
0.34.0, with its default Mamba kernel, turning it on drops the stochastic rounding that is part of that recipe.

## Why 1,280

With chunks of 1,024 and routing by tokens, the bottleneck is the first token: at
16.0 requests/s,
17 to 23 requests exceed the limit on the first token, where
25 are allowed, compared with
1 or 2 for the limit between two tokens. So there is room between two tokens: on the reference,
95% of the steps that read a prompt and hold 513 to 1,024 tokens take
27.47 ms or less, where 40 ms are allowed (the table of the mixed steps by size, below). A larger chunk uses that room: a long prompt is read in
fewer steps, so its first token comes sooner. For steps of 1,025 to 2,048 tokens that time is
43.60 ms, which is too much. 1,280 lies between the two; it is the only other size that was tried.

## Runs that were run again

A run is judged only if it was measured cleanly. Two signs, set before the runs, mark a disturbed run: its
requests were sent behind schedule, or the whole machine paused. Such a run is run again once, with the same
texts, whatever its result, so that neither attempt is kept or dropped by choice. It happened to
3 of the 74 published runs of step 4; all
three first attempts were within the limits too. The second attempt counts; the published records
hold both.

- Requests sent behind schedule: the lag of the sends behind the trace's schedule is over 10 ms at its 99th
  percentile, or over 100 ms at its largest (step 2's rule, `step2_cost/search.py`).
  2 runs, both at the winner's rate on its first machine; the tables mark them
  "run again: the client was late on the first attempt". The same client, at the same loads, was late on the
  first machine only: on the second machine it sent all
  10 runs on time (largest send lag: 5.0 ms).
  - block_04, load 2.38: first attempt, largest send lag 127.7 ms (limit: 100 ms), 2 requests over 40 ms per output token and 15 over 450 ms to the first token; second attempt, which counts: largest send lag 21.8 ms, 5 and 11
  - block_05, load 2.38: first attempt, largest send lag 112.8 ms (limit: 100 ms), 4 requests over 40 ms per output token and 21 over 450 ms to the first token; second attempt, which counts: largest send lag 56.9 ms, 6 and 17
- A pause of the whole machine: 1 run; the rule is the second sentence of the tables below, which also give its
  numbers.

## Costs

As in step 2, the cost of a load is computed on each of its runs and the highest is published, rounded up to the
cent. The bill of each of the winner's two machines includes a first container that the launcher refused at its
start for its slow processor. Without that rent, the winner's cost per million output tokens would be one cent lower,
and its cost per million tokens, input and output, would not change.

## Tables

Written by `step4_remedies/summarize_remedies.py` from `data/step4/`.

- A request is slow when it is over 450 ms to the first token or over 40 ms per output token; each request is counted once.
- A run is called frozen when its trace reads as a pause of the rented machine under the programs, not as a stop of the engine alone; it is then run again once, with the same texts; both attempts are reported, and the second one counts. The rule, written before the runs: one answer stays silent at least 300 ms between two of its tokens (the wait for the first token is not counted) and, in the same run, another program is late too: the API server (an answer receives at least 8 more tokens than stream messages) or the client (a request is sent at least 15 ms behind the trace's schedule). Such a silence without either sign is read as a stop of the engine alone, not as a freeze of the machine: the run counts.

The mixed steps of nvidia-nvfp4-2x1-tail by size, at 4.8 requests/s, with the step recorder, on a fast processor (measured). A mixed step reads prompt tokens and holds at least one answer; it counts for the size T when it holds more than T/2 and at most T tokens in all. Idle + busy is a step's time in the words of step 3's tables: the time the GPU waits for the CPU before the step (idle), then the step on the GPU stream (busy).

| size (tokens) | mixed steps | 95th percentile of idle + busy (ms) |
|---|---|---|
| 8,192 | 445 | 122.44 |
| 4,096 | 741 | 70.73 |
| 2,048 | 391 | 43.60 |
| 1,024 | 877 | 27.47 |
| 512 | 408 | 21.23 |

- One run of 4,000 requests in one container, at its first server start.
- The chunk size of step 4, 1,024 tokens, is read from this table by a rule written before the run: the largest size with at least 30 mixed steps whose 95th percentile of idle + busy stays under 40 ms.
- The rule that gives the chunk size looks only at the 40 ms allowed per output token, not at the time to the first token. Smaller chunks spread the reading of a long prompt over more steps: the longest prompt of these runs, 7,962 tokens, takes at least 8 steps at 1,024 tokens per step. The requests over 450 ms to the first token are counted in every run, and the figures of nvidia-nvfp4-2x1-chunk1024 are those of chunks of 1,024 tokens, not of smaller chunks in general.

The longest gaps between two tokens of the 1% slowest requests by time per output token, at 4.8 requests/s, with the step recorder, on fast processors: step 2's setup and the smaller chunks, both run in step 4, each in its own container (measured; one run each)

| setup | requests in the list | longest gaps on a step that also read another request's prompt | share of the longest gaps' time spent on the GPU stream, in each gap's own step |
|---|---|---|---|
| nvidia-nvfp4-2x1-tail | 40 | 40 | 98.0% |
| nvidia-nvfp4-2x1-chunk1024-tail | 40 | 39 | 81.2% |

- In these two runs, in the same order: longest gaps of the list over 40 ms on such a step, 40 and 0; 95th percentile of idle + busy of all the mixed steps, whatever their size, 97.0 ms over 3,042 steps and 30.7 ms over 7,158 steps.
- The two runs are in two containers: the run of step 2's setup follows its container's first server start, the run of the smaller chunks a restart of its own; what a first start changes in these numbers was not measured.
- With the step recorder, over the 455,349 engine steps of the smaller chunks' block, none read more than 1,024 prompt tokens (the most: 1,024).
- nvidia-nvfp4-2x1-tail, with the step recorder, at 5.7 requests/s: 22 requests over 40 ms per output token, 0 over 450 ms to the first token (one run; it is not part of any limit).
- nvidia-nvfp4-2x1-tail, with the step recorder, at 4.8 requests/s: 22 requests over 40 ms per output token, 0 over 450 ms to the first token (one run; it is not part of any limit).
- nvidia-nvfp4-2x1-chunk1024-tail, with the step recorder, at 5.7 requests/s: 0 requests over 40 ms per output token, 9 over 450 ms to the first token (one run; it is not part of any limit).
- nvidia-nvfp4-2x1-chunk1024-tail, with the step recorder, at 4.8 requests/s: 0 requests over 40 ms per output token, 4 over 450 ms to the first token (one run; it is not part of any limit).

- nvidia-nvfp4-2x1-chunk1024, on one machine, held 9.5 requests/s within the SLO under the early-stopping rule: the highest rate it held in all its runs, below every rate at which one of its runs failed. By the same rule, step 2's machine 1 (nvidia-nvfp4-2x1, without a remedy) held 4.8 requests/s.

nvidia-nvfp4-2x1-chunk1024: its margin runs, by load

| load (m) | requests/s | runs held | runs | over 40 ms per output token | over 450 ms to the first token | machines |
|---|---|---|---|---|---|---|
| 4.76 | 9.5 | 5 | 5 | 0 to 1 | 10 to 16 | 1 |
| 5.66 | 8.0 | 5 | 5 | 0 to 2 | 7 to 19 | 1 |

nvidia-nvfp4-2x1-chunk1024: every run that counts in its figure

| machine | block | load (m) | requests/s | held | over 40 ms per output token | over 450 ms to the first token | server start | client send lag, p99 and max (ms) | notes |
|---|---|---|---|---|---|---|---|---|---|
| 1 | search 1 | 7.92 | 5.7 | yes | 0 | 5 | 1 | 2.0, 3.0 |  |
| 1 | search 1 | 6.7 | 6.8 | yes | 0 | 8 | 1 | 1.9, 2.9 |  |
| 1 | search 1 | 5.66 | 8.0 | yes | 1 | 14 | 1 | 2.0, 3.6 |  |
| 1 | search 1 | 4.76 | 9.5 | yes | 3 | 16 | 1 | 1.9, 2.9 | run again: the first attempt was frozen |
| 1 | search 1 | 4 | 11.3 | no | 0 | 29 | 1 | 2.0, 2.9 | after a run that was run again in the same server start |
| 1 | margin 1 | 4.76 | 9.5 | yes | 0 | 10 | 2 | 2.0, 2.8 |  |
| 1 | margin 1 | 5.66 | 8.0 | yes | 0 | 8 | 2 | 2.0, 3.9 |  |
| 1 | margin 2 | 4.76 | 9.5 | yes | 0 | 13 | 3 | 1.9, 3.0 |  |
| 1 | margin 2 | 5.66 | 8.0 | yes | 2 | 7 | 3 | 2.1, 7.5 |  |
| 1 | margin 3 | 4.76 | 9.5 | yes | 1 | 10 | 4 | 2.2, 4.3 |  |
| 1 | margin 3 | 5.66 | 8.0 | yes | 1 | 19 | 4 | 2.3, 4.6 |  |
| 1 | margin 4 | 4.76 | 9.5 | yes | 0 | 10 | 5 | 2.2, 4.2 |  |
| 1 | margin 4 | 5.66 | 8.0 | yes | 0 | 13 | 5 | 2.1, 3.2 |  |
| 1 | margin 5 | 4.76 | 9.5 | yes | 1 | 16 | 6 | 2.3, 20.2 |  |
| 1 | margin 5 | 5.66 | 8.0 | yes | 2 | 10 | 6 | 2.4, 10.2 |  |

- With 4,000 requests per run (4,005 at 5.7 requests/s; 4,010 at 11.3 requests/s), the early-stopping rule allows 25 requests over each limit (0.625%), about the 99.4th percentile rather than the 99th.
- nvidia-nvfp4-2x1-chunk1024, search 1, at 9.5 requests/s: the first attempt was frozen (longest silence between two tokens: 421.4 ms; answers that caught up: 12; largest lag of a send behind schedule: 89.3 ms) and does not count; the run was run again with the same texts, and the second attempt counts.

nvidia-nvfp4-2x1-chunk1024 beside step 2's machine 1 (nvidia-nvfp4-2x1, without a remedy): the requests over each limit, run by run, where both were sent the same inputs (same trace, text set, place in the server start, load, number of requests and lengths)

| runs | load (m) | requests/s | nvidia-nvfp4-2x1-chunk1024: over 40 ms per output token | nvidia-nvfp4-2x1-chunk1024: over 450 ms to the first token | step 2's machine 1: over 40 ms per output token | step 2's machine 1: over 450 ms to the first token |
|---|---|---|---|---|---|---|
| search | 7.92 | 5.7 | 0 | 5 | 27, 19, 20, 24, 26 | 0, 0, 0, 0, 0 |

- A first server start beside restarts: on step 2's machine 1, at 5.7 requests/s, the mean time per output token was 7.46 ms at the first server start, 7.25 ms at the second and 6.93 to 7.02 ms at the four later ones (the run of the first start was sent another text set, at another place in the server start); the requests over 40 ms per output token were 21, 27 and 19 to 26.

- nvidia-nvfp4-1p1d, on one machine, held 8.0 requests/s within the SLO under the early-stopping rule: the highest rate it held in all its runs, below every rate at which one of its runs failed. By the same rule, step 2's machine 1 (nvidia-nvfp4-2x1, without a remedy) held 4.8 requests/s.

nvidia-nvfp4-1p1d: its margin runs, by load

| load (m) | requests/s | runs held | runs | over 40 ms per output token | over 450 ms to the first token | machines |
|---|---|---|---|---|---|---|
| 5.66 | 8.0 | 5 | 5 | 0 | 13 to 18 | 1 |
| 6.7 | 6.8 | 5 | 5 | 0 | 9 to 11 | 1 |

nvidia-nvfp4-1p1d: every run that counts in its figure

| machine | block | load (m) | requests/s | held | over 40 ms per output token | over 450 ms to the first token | server start | client send lag, p99 and max (ms) | notes |
|---|---|---|---|---|---|---|---|---|---|
| 1 | search 1 | 7.92 | 5.7 | yes | 0 | 9 | 1 | 2.0, 5.1 |  |
| 1 | search 1 | 6.7 | 6.8 | yes | 0 | 10 | 1 | 1.9, 5.5 |  |
| 1 | search 1 | 5.66 | 8.0 | yes | 0 | 18 | 1 | 1.9, 4.8 |  |
| 1 | search 1 | 4.76 | 9.5 | no | 0 | 26 | 1 | 1.9, 4.5 |  |
| 1 | margin 1 | 5.66 | 8.0 | yes | 0 | 13 | 2 | 2.0, 5.6 |  |
| 1 | margin 1 | 6.7 | 6.8 | yes | 0 | 11 | 2 | 2.0, 6.2 |  |
| 1 | margin 2 | 5.66 | 8.0 | yes | 0 | 15 | 3 | 1.9, 5.4 |  |
| 1 | margin 2 | 6.7 | 6.8 | yes | 0 | 9 | 3 | 1.9, 5.1 |  |
| 1 | margin 3 | 5.66 | 8.0 | yes | 0 | 15 | 4 | 2.0, 4.2 |  |
| 1 | margin 3 | 6.7 | 6.8 | yes | 0 | 10 | 4 | 2.0, 4.2 |  |
| 1 | margin 4 | 5.66 | 8.0 | yes | 0 | 18 | 5 | 1.9, 5.2 |  |
| 1 | margin 4 | 6.7 | 6.8 | yes | 0 | 9 | 5 | 2.0, 5.5 |  |
| 1 | margin 5 | 5.66 | 8.0 | yes | 0 | 18 | 6 | 2.0, 6.6 |  |
| 1 | margin 5 | 6.7 | 6.8 | yes | 0 | 9 | 6 | 2.0, 5.3 |  |

- With 4,000 requests per run (4,005 at 5.7 requests/s), the early-stopping rule allows 25 requests over each limit (0.625%), about the 99.4th percentile rather than the 99th.

nvidia-nvfp4-1p1d beside step 2's machine 1 (nvidia-nvfp4-2x1, without a remedy): the requests over each limit, run by run, where both were sent the same inputs (same trace, text set, place in the server start, load, number of requests and lengths)

| runs | load (m) | requests/s | nvidia-nvfp4-1p1d: over 40 ms per output token | nvidia-nvfp4-1p1d: over 450 ms to the first token | step 2's machine 1: over 40 ms per output token | step 2's machine 1: over 450 ms to the first token |
|---|---|---|---|---|---|---|
| search | 7.92 | 5.7 | 0 | 9 | 27, 19, 20, 24, 26 | 0, 0, 0, 0, 0 |

- A first server start beside restarts: on step 2's machine 1, at 5.7 requests/s, the mean time per output token was 7.46 ms at the first server start, 7.25 ms at the second and 6.93 to 7.02 ms at the four later ones (the run of the first start was sent another text set, at another place in the server start); the requests over 40 ms per output token were 21, 27 and 19 to 26.

- nvidia-nvfp4-2x1-chunk1024-kv, on one machine, held 16.0 requests/s within the SLO under the early-stopping rule: the highest rate it held in all its runs, below every rate at which one of its runs failed. By the same rule, step 2's machine 1 (nvidia-nvfp4-2x1, without a remedy) held 4.8 requests/s.

nvidia-nvfp4-2x1-chunk1024-kv: its margin runs, by load

| load (m) | requests/s | runs held | runs | over 40 ms per output token | over 450 ms to the first token | machines |
|---|---|---|---|---|---|---|
| 2.83 | 16.0 | 5 | 5 | 1 to 2 | 17 to 23 | 1 |
| 3.36 | 13.5 | 5 | 5 | 0 to 2 | 9 to 11 | 1 |

nvidia-nvfp4-2x1-chunk1024-kv: every run that counts in its figure

| machine | block | load (m) | requests/s | held | over 40 ms per output token | over 450 ms to the first token | server start | client send lag, p99 and max (ms) | notes |
|---|---|---|---|---|---|---|---|---|---|
| 1 | search 1 | 4.76 | 9.5 | yes | 0 | 6 | 1 | 2.0, 2.9 |  |
| 1 | search 1 | 4 | 11.3 | yes | 1 | 7 | 1 | 2.0, 3.2 |  |
| 1 | search 1 | 3.36 | 13.5 | yes | 2 | 13 | 1 | 2.1, 2.8 |  |
| 1 | search 1 | 2.83 | 16.0 | yes | 1 | 20 | 1 | 2.1, 3.0 |  |
| 1 | search 1 | 2.38 | 19.1 | no | 1 | 66 | 1 | 2.3, 3.1 |  |
| 1 | margin 1 | 2.83 | 16.0 | yes | 1 | 23 | 2 | 2.0, 3.0 |  |
| 1 | margin 1 | 3.36 | 13.5 | yes | 2 | 9 | 2 | 2.0, 2.8 |  |
| 1 | margin 2 | 2.83 | 16.0 | yes | 1 | 17 | 3 | 2.1, 3.1 |  |
| 1 | margin 2 | 3.36 | 13.5 | yes | 1 | 10 | 3 | 2.0, 2.8 |  |
| 1 | margin 3 | 2.83 | 16.0 | yes | 2 | 18 | 4 | 2.1, 2.9 |  |
| 1 | margin 3 | 3.36 | 13.5 | yes | 0 | 11 | 4 | 2.1, 3.1 |  |
| 1 | margin 4 | 2.83 | 16.0 | yes | 1 | 19 | 5 | 2.1, 2.9 |  |
| 1 | margin 4 | 3.36 | 13.5 | yes | 1 | 11 | 5 | 2.0, 5.6 |  |
| 1 | margin 5 | 2.83 | 16.0 | yes | 2 | 18 | 6 | 2.1, 3.1 |  |
| 1 | margin 5 | 3.36 | 13.5 | yes | 1 | 9 | 6 | 2.0, 3.0 |  |

- With 4,008 requests per run (4,000 at 9.5 requests/s; 4,010 at 11.3 requests/s; 4,000 at 13.5 requests/s; 4,000 at 19.1 requests/s), the early-stopping rule allows 25 requests over each limit (0.624%), about the 99.4th percentile rather than the 99th.

- nvidia-nvfp4-2x1-chunk1280-kv, on one machine, held 19.1 requests/s within the SLO under the early-stopping rule: the highest rate it held in all its runs, below every rate at which one of its runs failed. By the same rule, step 2's machine 1 (nvidia-nvfp4-2x1, without a remedy) held 4.8 requests/s.
- nvidia-nvfp4-2x1-chunk1280-kv is the winner: it held the highest rate on its one machine, 19.1 requests/s.

nvidia-nvfp4-2x1-chunk1280-kv: its margin runs, by load

| load (m) | requests/s | runs held | runs | over 40 ms per output token | over 450 ms to the first token | machines |
|---|---|---|---|---|---|---|
| 2.38 | 19.1 | 10 | 10 | 1 to 6 | 11 to 21 | 1, 2 |
| 2.83 | 16.0 | 10 | 10 | 1 to 2 | 5 to 11 | 1, 2 |

nvidia-nvfp4-2x1-chunk1280-kv: every run that counts in its figure

| machine | block | load (m) | requests/s | held | over 40 ms per output token | over 450 ms to the first token | server start | client send lag, p99 and max (ms) | notes |
|---|---|---|---|---|---|---|---|---|---|
| 1 | search 1 | 4.76 | 9.5 | yes | 0 | 0 | 1 | 2.1, 3.1 | used to choose this setup |
| 1 | search 1 | 4 | 11.3 | yes | 1 | 1 | 1 | 2.0, 9.0 | used to choose this setup |
| 1 | search 1 | 3.36 | 13.5 | yes | 1 | 4 | 1 | 2.1, 3.1 | used to choose this setup |
| 1 | search 1 | 2.83 | 16.0 | yes | 3 | 9 | 1 | 2.0, 17.9 | used to choose this setup |
| 1 | search 1 | 2.38 | 19.1 | yes | 1 | 25 | 1 | 2.3, 5.0 | used to choose this setup |
| 1 | search 1 | 2 | 22.7 | no | 7 | 50 | 1 | 2.6, 47.7 | used to choose this setup |
| 1 | margin 1 | 2.38 | 19.1 | yes | 5 | 17 | 2 | 2.3, 14.4 | used to choose this setup |
| 1 | margin 1 | 2.83 | 16.0 | yes | 2 | 10 | 2 | 2.1, 3.2 | used to choose this setup |
| 1 | margin 2 | 2.38 | 19.1 | yes | 2 | 20 | 3 | 2.1, 5.6 | used to choose this setup |
| 1 | margin 2 | 2.83 | 16.0 | yes | 1 | 5 | 3 | 2.2, 2.9 | used to choose this setup |
| 1 | margin 3 | 2.38 | 19.1 | yes | 2 | 15 | 4 | 2.1, 3.4 | used to choose this setup |
| 1 | margin 3 | 2.83 | 16.0 | yes | 1 | 6 | 4 | 2.1, 3.0 | used to choose this setup |
| 1 | margin 4 | 2.38 | 19.1 | yes | 5 | 11 | 5 | 2.3, 21.8 | run again: the client was late on the first attempt; used to choose this setup |
| 1 | margin 4 | 2.83 | 16.0 | yes | 1 | 6 | 5 | 2.2, 3.4 | after a run that was run again in the same server start; used to choose this setup |
| 1 | margin 5 | 2.38 | 19.1 | yes | 6 | 17 | 6 | 2.4, 56.9 | run again: the client was late on the first attempt; used to choose this setup |
| 1 | margin 5 | 2.83 | 16.0 | yes | 1 | 5 | 6 | 2.5, 10.5 | after a run that was run again in the same server start; used to choose this setup |
| 2 | margin 1 | 2.38 | 19.1 | yes | 2 | 21 | 1 | 2.2, 5.0 |  |
| 2 | margin 1 | 2.83 | 16.0 | yes | 2 | 11 | 1 | 2.0, 2.8 |  |
| 2 | margin 2 | 2.38 | 19.1 | yes | 6 | 17 | 2 | 2.4, 4.2 |  |
| 2 | margin 2 | 2.83 | 16.0 | yes | 2 | 8 | 2 | 2.1, 4.4 |  |
| 2 | margin 3 | 2.38 | 19.1 | yes | 3 | 16 | 3 | 2.1, 3.1 |  |
| 2 | margin 3 | 2.83 | 16.0 | yes | 2 | 6 | 3 | 2.2, 3.1 |  |
| 2 | margin 4 | 2.38 | 19.1 | yes | 1 | 13 | 4 | 2.2, 3.4 |  |
| 2 | margin 4 | 2.83 | 16.0 | yes | 1 | 11 | 4 | 2.0, 2.7 |  |
| 2 | margin 5 | 2.38 | 19.1 | yes | 1 | 16 | 5 | 2.0, 2.9 |  |
| 2 | margin 5 | 2.83 | 16.0 | yes | 2 | 8 | 5 | 2.0, 2.9 |  |

- With 4,000 requests per run (4,010 at 11.3 requests/s; 4,008 at 16.0 requests/s; 4,010 at 22.7 requests/s), the early-stopping rule allows 25 requests over each limit (0.625%), about the 99.4th percentile rather than the 99th.

- nvidia-nvfp4-2x1-chunk1280-kv sustains 19.1 requests/s within the SLO under the early-stopping rule (p99 TTFT <= 450 ms, p99 TPOT <= 40 ms), at $0.15 per million tokens, input and output ($2.39 per million output tokens).
- At 19.1 requests/s, nvidia-nvfp4-2x1-chunk1280-kv held the SLO in all 10 runs on two machines (requests over 40 ms per output token: 1 to 6; over 450 ms to the first token: 11 to 21; 25 allowed for each).
- One step heavier, at 22.7 requests/s, nvidia-nvfp4-2x1-chunk1280-kv failed in the search of its first machine (one run).

- Beside it, step 2's published figure, without a remedy: nvidia-nvfp4-2x1 sustains 4.8 requests/s, at $0.56 per million tokens, input and output ($9.26 per million output tokens), over two machines; step 2's machine 1 alone, by the same rule: 4.8 requests/s.
- On the second machine, the first block follows the container's first server start; the others follow restarts.

Machines: machine 1 step4_routing_1280_machine1 ($0.0051573 per second, rounded to 7 decimals), machine 2 step4_routing_1280_machine2 ($0.0051658 per second, rounded to 7 decimals).
- A first server start beside restarts: on step 2's machine 1, at 5.7 requests/s, the mean time per output token was 7.46 ms at the first server start, 7.25 ms at the second and 6.93 to 7.02 ms at the four later ones (the run of the first start was sent another text set, at another place in the server start); the requests over 40 ms per output token were 21, 27 and 19 to 26.
Processors (cpu_fingerprint_s, in seconds): step4_chunks_machine1 0.158, step4_split_machine1 0.163, step4_routing_1280_machine1 0.164, step4_routing_1024_machine1 0.160, step4_routing_1280_machine2 0.162.
vLLM 0.34.0; vllm-router 0.1.17; trace 208a9e83; text sets meta 26f8be88.

- In the published runs of step 4, this rule saw 1 frozen run; it was run again once.

## Rebuilding the tables

```
echo '{}' > /tmp/no_prices.json
D=data/step4
python3 -I -B step2_cost/summarize_cost.py /tmp/no_prices.json data/step1/verdict_public.json \
    data/step2/step2_machine1_20261201_1 data/step2/step2_machine2_20261202_1 > /tmp/step2_tables.md
python3 -I -B step4_remedies/summarize_remedies.py step4_remedies/fixed_texts.json /tmp/no_prices.json \
    /tmp/step2_tables.md $D/step2_machine1_20261201_1 \
    chunks=$D/step4_chunks_machine1 split=$D/step4_split_machine1 routing=$D/step4_routing_1280_machine1 \
    --also $D/step4_routing_1024_machine1 --second $D/step4_routing_1280_machine2 --size $D/step4_size_machine1
```

The prices file stays empty: the published records of the machines with a published cost (step 2's two and the
winner's two) hold their price per second. The program also prints a
few lines that start with `note:` on its error output; they are not part of the tables.

## What is published

`data/step4/` holds one folder per machine, laid out as the reading programs read a run folder
(`step4_remedies/reading4/rules.py`), each file reduced to the fields that remake the numbers above. The reading
rules and the ranking rule (`step4_remedies/reading4/rank_remedies.py`) were written before the runs they read.

## Running the tests

```
cd step4_remedies/reading4; M1=../../data/step4/step2_machine1_20261201_1
W=<new work folder, as an absolute path>; mkdir -p $W
python3 -I -B test_mw.py
python3 -I -B test_routing_choices.py $W/routing_choices          # each of these folders must not exist yet
python3 -I -B test_rank_remedies.py $W/rank $M1
python3 -I -B test_rules.py $W/rules $M1                          # about five minutes
python3 -I -B test_inquiry.py $W/inquiry ../../data/step3/step3_measure_machine1
python3 -I -B test_chunk_size.py $W/size
python3 -I -B test_same_inputs.py $W/same
cd ..
python3 -I -B test_summarize_remedies.py fixed_texts.json $W/summarize
python3 -I -B test_public_copy4.py $W/public_copy4
for t in accuracy4 freeze4 machine_state check_english; do mkdir $W/$t; python3 -I -B test_$t.py $W/$t; done
```

`test_machine_state.py` leaves about 400 MB of small files in its work folder.

`test_check_bench4.py` also takes the trace file (see [data.md](data.md)); `test_make_step4_settings.py` and
`test_modal_remedies.py` need the modal package; their first lines give their arguments.
