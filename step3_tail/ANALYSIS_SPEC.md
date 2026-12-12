# step3_tail: specification of analyze_tail.py (written before any step-3 measurement)

The program reads the files of one block folder of a step-3 run (as copied from the Modal volume) and, for each level
of that block, measures the GPU time of the engine's steps by type (section 8, the main result), splits the
time of every request into named lines, then writes the tables for the 1% slowest requests by TTFT and by TPOT (the
estimate). It runs locally, on processors only, with the Python standard library only (no numpy), under
`PYTHONDONTWRITEBYTECODE=1 python3 -I -B`.

What is published of step 3 is written by other programs of this folder, which read the same files with this
program's functions and run its checks first; each one's docstring is its rule: gap_tables.py (the tables "where the
milliseconds go" of the longest gap between two tokens and of the time to the first token, the measured sentence, the
table of section 8), ab_check.py (the runs with and without the plugin), kernel_table.py (the kernels per step type,
from nsys's reports), remedies_rule.py (the step size to try next) and write_tables.py (the publishable output:
what is measured only). The estimate of this program (the stages, the step model) is never published: its two output
files stay private.

## 1. Inputs (one block folder)

- `summary.json`: `steps.levels`, a list of levels, each with `name` (e.g. `level_02_m2p83`, `warmup_01_m4`), `kind`
  (`warmup`, `fingerprint`, `fixed`, `search`, `long`), `t0`, `t1` (wall clock, `time.time()`, when the client run started
  and ended), `num_prompts`, `completed`, `over_ttft`, `over_tpot`. Only levels whose kind is not `warmup` or
  `fingerprint` are analysed (the warm-up is analysed only with `--all-levels`).
- `settings.json` (optional): the block's settings; only `slo_ms` is read (`ttft` and `tpot`, the limits in ms).
- `<level name>.json`: the client's result (vLLM's `vllm bench serve --save-detailed`), arrays in the order of the
  trace's lines (index i = rank of the request in the level): `start_times` (the client's `time.perf_counter()` when it
  sent the request, seconds), `ttfts` (s), `itls` (list of inter-token gaps per request, s), `latencies` (s),
  `input_lens`, `output_lens`, `errors` (empty string when fine), and, when the server returned them,
  `server_queue_times` and `server_ttfts` (may be absent or contain None; seconds).
- `steps_gpu<g>_pid<pid>.jsonl`: one file per engine core process (copy on GPU g). JSON lines of six kinds:
  - `{"h": {...}}` header (pid, cuda_visible_devices, scheduler_class, async_scheduling, plugin_md5, clock,
    `cuda_events` (whether the plugin could create CUDA events), and the engine's `max_num_batched_tokens`,
    `block_size`, `mamba_block_size`, `mamba_cache_mode`, `enable_prefix_caching`, read by section 7's measures);
  - `{"c": {"wall": , "mono": , "perf": }}` the three clocks read together (at most one per second);
  - `{"engine": {...}}` once;
  - `{"a": n, "id": internal request name, "t": monotonic time at the start of Scheduler.add_request (the engine's
    loop took the request), "p": prompt tokens, "i0", "i1": monotonic times of the start and the end of
    EngineCore.preprocess_add_request in the engine's input thread (the Request object built there, its block hashes
    computed; the message is decoded just before i0)}`;
  - a "g" line `{"g": k, "busy": ms from D_k to F_k, "fwd": ms from P_k to F_k (null without P_k),
    "idle": ms from the previous F event to D_k (null for the first, and after a CUDA error at the record of the
    previous D or F), "empty": whether that previous F was complete when D_k was recorded (null likewise), "seen":
    monotonic time when the plugin saw F_k complete, "err": the number of CUDA errors the plugin has met so far (on
    every line written after the first one)}`. With one GPU per copy, three CUDA events per step on the compute stream:
    D_k recorded at the start of execute_model (after e0_k is read), P_k when vLLM starts the forward pass inside it
    (where vLLM 0.34.0 calls StepTimingCollector.forward_start), F_k when sample_tokens returns; never synchronized,
    read when the plugin sees F_k complete (it looks at the end of each update_from_output). busy is the time step k
    occupied the stream, not its kernels' time alone: it holds every gap where the stream waited for the CPU inside the
    step, those of fwd (below) and those where it waited for the CPU's preparation of the step inside execute_model
    (vLLM prepares the step before its forward), all of that preparation when the stream was empty at D_k, part of it
    when the previous step ended before the preparation did; fwd holds the
    forward, the sampling and the kernels that vLLM 0.34.0's sample_tokens launches after the sampling, before it
    returns (postprocess_sampled, model_runner.py:2350: the step's bookkeeping), with the gaps where the GPU waited for
    the CPU from P_k to F_k, after the sampling too, but not what comes before the forward: busy - fwd is the
    stream's time from D_k to P_k, the CPU's preparation where the GPU waited for it and GPU work queued before the
    forward; busy, fwd and idle come from the GPU's clock, so only durations are compared with the CPU's
    times. A step without sampling (no `p0`), or with a CUDA error at the record of D_k or F_k or at the reading,
    has no "g" line; an error at the record of P_k keeps the line, with fwd null. A "g" line is joined to its step
    by k only, never by its place in the file: it can come before the step's own line (the plugin saw F_k before the
    bookkeeping of k-1 ended);
  - a step line `{"k": rank, "s0", "s1" (schedule() start and end), "e0", "e1" (execute_model call), "p0", "p1"
    (sample_tokens call), "w0", "w1" (the wait for this step's result), "u0", "u1" (update_from_output), "nw", "nr"
    (queue lengths after scheduling), "tok" (tokens of the step), "r": [[n, scheduled tokens, computed before, prompt
    tokens], ...]}`, the entries of `r` in the order the scheduler gave them their tokens. A key is absent when the call
    did not happen for that step. Step lines are written in the order of their `u0` (result processing), which is the
    order of `k`. All times: `time.monotonic()` of that process.
- `finished_gpu<g>_pid<pid>.jsonl`: one file per API server process: `{"h": ...}`, `{"c": ...}`, and one line per
  finished request `{"f": external name, "ts": wall time of the iteration, "e2e", "q", "pf", "dc", "inf", "tpot", "np",
  "ng", "nc", "pre", "fr", "mt"}`. The arrival at the API server, wall clock, is `ts - e2e`.
- `gpu_clocks.csv` (optional): nvidia-smi lines `timestamp, index, clocks.sm, clocks.mem, power.draw,
  temperature.gpu, clocks_event_reasons.active`.

Names. The client sends `x-request-id: <level name>-<i>`. vLLM names the request `cmpl-<level name>-<i>-0` (external,
in finished lines) and `cmpl-<level name>-<i>-0-<8 hex>` (internal, in `a` lines). Parse with
`^cmpl-(?P<level>.+)-(?P<i>\d+)-0(?:-[0-9a-f]{8})?$`. A request belongs to the copy whose files hold its name.

Clocks. Under Linux, `time.perf_counter()` and `time.monotonic()` both read CLOCK_MONOTONIC, so client and engine times
are compared as they are. The wall clock of an API server process is turned into its monotonic clock with the offset
`wall - mono` of that process's `c` lines (the median of the lines of the level's window); the spread of these offsets
(max - min) is reported. The program never assumes: it checks (section 4).

## 2. The engine's intervals and the GPU's time (per copy and level)

Sort the copy's step lines by `k`. For step k, `R_k = w1_k` (its result is in hand). The engine's time is cut into
consecutive intervals `I_k = (R_{k-1}, R_k]`. During `I_k` the GPU runs step k (launched before `R_{k-1}`, the queue
holding two steps) and the engine's thread does the bookkeeping of k-1, schedules and launches k+1, then waits for k.
- If `e0_k > R_{k-1}` (nothing was in flight: the engine had been idle, or its queue empty), the part
  `(R_{k-1}, e0_k]` of the interval is CPU time; the rest, `(e0_k, R_k]`, follows the rules below. Otherwise the rules
  apply to the whole interval.
- `I_k` is GPU-bound when the wait waited: `w1_k - w0_k >= WAIT_MIN` (WAIT_MIN = 0.2 ms); the (rest of the) interval
  is then the step's: its GPU time is the whole rest, or `fwd_k` of it when the step's "g" line has fwd, the remainder
  being CPU time (below). For a step launched on an idle GPU (`e0_k > R_{k-1}`) without fwd, that rest also holds
  the CPU work of execute_model before the step's first kernel, counted in gpu (at most `p1_k - e0_k`).
- Otherwise it is CPU-bound: the GPU finished k before the thread asked. Its GPU time is measured, by one of the
  two rules below, chosen per window of a request (section 3).

The GPU's busy periods. The "g" line of step k gives `busy_k` and `idle_k` (section 1).
The step of the previous F event is the last step before k whose sampling ran (`p0` present), when no step line is
missing in between. Each step's busy period is placed on the CPU clock: it starts at `e0_k` when the stream was empty at
D_k (`empty` true: D_k completed at once), else where the placed period of the step of the previous F ended, plus
`idle_k` (about 0 then: the GPU's own measure of the gap); it lasts `busy_k`. A step that can be neither (no "g" line,
`idle_k` null, or that step not placed) is not placed. The GPU time of a step is its `fwd_k` when its "g" line has
it, else its `busy_k` (section 9 counts the steps without fwd); `busy_k - fwd_k`, the stream's time from D_k to P_k (the
CPU's preparation where the GPU waited for it, and GPU work queued before the forward: copies, small kernels, the Mamba
state copies of the align mode), is counted as CPU time in this estimate; it is neither CPU time nor GPU time
alone, so the measured tables of gap_tables.py give it its own row, and section 9 prints it by the state of the step
at its launch. So a GPU-bound interval's GPU time is
`fwd_k` capped at its rest (the rest of the rest is CPU time), and a placed period's GPU part is its last `fwd_k`. A
window of a request is measured when every one of its own steps of the window (k1..kf for TTFT, kf+1..kl for TPOT) is
placed:
- in a CPU-bound interval `I_k` of the window, the time of the placed GPU parts of the request's own steps k and k+1 of
  the window (the only steps that can run there) inside the interval's rest is GPU time (an overlap counted once); the
  rest of the interval is CPU time when the request is in step k, queue when it is not (so a preparation that falls in
  an interval without the request stays in queue);
- in the TTFT window, when `I_{k1-1}` is CPU-bound, the time of the placed GPU part of k1 before `T1` (section 3) is GPU
  time instead of queue;
- a GPU-bound interval and the idle part follow the rules above.
A measured window needs no bound. A full per-instant split (the GPU on a step without the request counted as queue,
an idle GPU as cpu, whatever the interval) is not used: it would change what queue and cpu mean (section 3).

Any other window follows the interval rule: in a CPU-bound interval whose step has a "g" line, its GPU time (`fwd_k`,
else `busy_k`) capped at the rest of the interval; for a step without a "g" line, the step model's estimate, capped
at the rest and floored at 0 (without a model that serves, that rest is unattributed); the remainder of the rest is CPU
time; a GPU-bound interval as above. Under this rule the GPU may already run step k+1 after its launch began
(`e0_{k+1}`, inside `I_k`): at most `R_k - e0_{k+1}` of that rest is then GPU time of k+1; symmetrically, when `I_{k-1}`
is CPU-bound too, the GPU may have started step k before `R_{k-1}` (after `e0_k`): then up to `R_{k-1} - e0_k` of the
GPU time counted in `I_k` lies before the interval, and the gpu counted in `I_k` holds as much time the GPU spent idle,
which cpu misses. The program reports the bound of section 5 for these windows only. The md says how many windows
follow each rule; section 9 how many steps have no "g" line.

- The step model (per copy and level): least squares over the GPU-bound intervals of the level whose step was launched
  before `R_{k-1}` (`e0_k <= R_{k-1}`) and whose previous interval was GPU-bound too
  (`w1_{k-1} - w0_{k-1} >= WAIT_MIN`): the GPU ran k-1 until `R_{k-1}` with k already queued, so the step's duration is
  `R_k - R_{k-1}`. A step launched on an idle GPU is not counted: `R_k - e0_k` also holds the CPU work of
  execute_model before the step's first kernel; so is the engine's first step. Model:
  `duration = a + b * prefill_tokens + c * decode_requests`, where for each request entry `[n, s, before, prompt]` of
  the step: its prefill tokens are `max(0, min(prompt, before + s) - before)` when `before < prompt`, else 0; it is a
  decode request when `before >= prompt`. Report a, b, c, the standard error of b (ordinary least squares), the number
  of intervals, R², and the 5th, 50th and 95th percentiles of the residuals. If fewer than 50 intervals enter the fit,
  the model is unavailable. The model's gate: it serves only if R² >= 0.9 and the relative standard error of b,
  SE(b) / |b|, is at most 10%; a model that does not serve is used nowhere. The model gives only the batching
  part, and the GPU time of the CPU-bound intervals of steps without a "g" line.
- The conflict ("batching"): the part of a step's GPU time due to the OTHER requests' prefill tokens is
  `b * (prefill tokens of the others)` over the step's GPU time (`fwd_k`, else `busy_k`; without a "g" line, the GPU
  time counted in the interval), floored at 0 and capped at 1, times the step's GPU time counted for the request (a
  step whose GPU time falls in two intervals splits its batching in proportion); the rest of that GPU time is "gpu".
  Without a model that serves, batching is 0 and all the GPU time is "gpu".

## 3. The lines of one request

Times (monotonic): `t_send` = start_times[i]; `t_arrive` = API arrival (section 1, clocks); `t_in` = the `i1` of the
`a` line (the engine's input thread had the request ready); `t_add` = the `t` of the `a` line; `k1` = its first step,
`kf` = the step that completes its prefill (the first step where `before + s >= prompt`), `kl` = its last step;
`t_first` = t_send + ttft; `t_last` = t_send + latency.

TTFT window [t_send, t_first], lines (their sum must equal the client's TTFT; the difference, if any, is the line
"unattributed"):
1. routing (out): `t_arrive - t_send` (the client's serialization of the request, the router, the network, and the API
   server's reading and validation of the request: vLLM records the arrival only after them, renderers/base.py:1323,
   before tokenization);
2. cpu (API): `t_in - t_arrive` (tokenization and input processing in the API server, transfer to the engine core
   process, decoding and preprocessing there, block hashes included);
3. queue: `T1 - t_in`, with `T1 = max(R_{k1-1}, e0_{k1}, t_add)` (waiting for the engine's loop to take it: the loop
   takes new requests only between steps, and with one GPU per copy its wait for a step's result does not read them;
   then in the engine's queue, being scheduled, then behind the step in flight);
4. for every interval `I_k` with `k1 <= k <= kf`, clipped to start at `T1`, by the window's rule (section 2): if the
   request is in step k: its GPU time split into "batching" (the others' prefill, section 2) and "gpu" (the rest), and
   its CPU time in "cpu"; if the request is not in step k (preempted, or skipped by the scheduler): the interval in
   "queue" (in a measured window, less the GPU time of the request's next step there, which is "batching" and "gpu");
   in a measured window, the GPU time of k1 before `T1` moves from line 3 to "batching" and "gpu" (section 2);
5. the engine's bookkeeping of step kf, `u1_kf - R_kf` (update_from_output, u0 to u1, after the wait), in "cpu";
6. routing (back): `t_first - u1_kf` (the transfer to the API server, detokenization, the stream, the router). If
   negative (clocks), it goes to "unattributed" with its sign, and the request is flagged.

TPOT window [t_first, t_last], the intervals kf+1..kl by the same rules (from `R_kf` to `R_kl`), then the routing
difference `(t_last - R_kl) - (t_first - R_kf)` in "routing" (line 5 counts the first token's step only: this
difference still holds `(u1_kl - R_kl) - (u1_kf - R_kf)`). TPOT itself is `(latency - ttft) / (output_len - 1)`
(requests with fewer than 2 output tokens have no TPOT, are not in the TPOT list, and are counted).

The five stages of the estimate:
routing (lines 1 and 6, and the TPOT routing difference), queue, batching, gpu, cpu (lines 2 and 5 and the CPU time
between steps; the block hashing is in it). "unattributed" is shown beside them, never folded into one.
These shares are an estimate (batching comes from the step model), written after the measured table of section 8.

## 4. Checks (each prints a count and the program's exit code is 2 if one fails)

- joined: share of the level's requests found in the client file, an `a` line and a finished line, each in exactly
  one copy (required: 100% of the completed requests);
- order: for every joined request, `t_send <= t_arrive <= t_in <= t_add <= s0 of k1 <= R_kf <= t_first`, with a
  margin of 5 ms on the two comparisons that go through the wall clock (`t_send <= t_arrive` and `t_arrive <= t_in`)
  and none on the others, which use one clock only, and `i0 <= i1`; a time that is missing is a violation (an
  `a` line without `i0` or `i1` fails the check); count the violations (required: 0);
- continuity: for every joined request without preemption (`pre == 0` on its finished line; the others are
  counted, not checked): `p` of its `a` line equals `input_lens[i]`; its first entry has `before == nc` (the cached
  tokens of its finished line); each next entry has `before` equal to the previous entry's `before + s`; the last has
  `before + s == p + output_lens[i] - 1`. Exact integers, no threshold (required: 0 failures). The server's own
  measures, `server_queue_times[i]` against `s0 of k1 - t_add` and `server_ttfts[i]` against `u1_kf - s0 of k1`, are
  printed as information only (comparing them would need a threshold);
- server_queue_times present for at least 99% of the requests;
- clock offsets: spread of the API offsets per process below 5 ms;
- every step of a joined request present (no gap in `k` within its life, from k1 - 1: report gaps), with the times its
  lines need (`w0`, `w1`, `e0`; `w1` of k1 - 1; `u1` of kf);
- the GPU events' checks of section 9.

## 5. Outputs (in the block folder, beside the inputs, never overwriting a file the program did not write)

- `tail_<level>.json`: per request (index i): copy, the lines of its TTFT window and of its TPOT window (ms), the rule
  each window followed (measured or interval, section 2), the checks' flags, its preparation `i1 - i0` and its wait for
  the engine's loop `t_add - t_in` (part of queue), its part of the margin, of the bound below and of section 7's
  measures, the server's own measures against the step lines (section 4), and for the slowest lists the state of
  both copies when the client sent it (the router chooses the copy just after): `nw`, `nr` of each copy's last step
  whose `s1` is at or before `t_send`; and for the level: the checks of sections 4 and 9, section 9's controls, the
  step models, section 8's table and the steps of the slowest requests, the references of the measured sentence (per
  exact number of answers: the median fwd and busy of the reference steps and their number, section 8), the lists,
  the align mode's measures;
- `tail_<level>.md`: first what is measured, section 8 (the main result): the tables by step type (busy
  and fwd), the steps of the requests of each 1% list, and the measured sentences. Then the estimate:
  for each list (1% slowest by TTFT, then by TPOT; the 1% is the ceiling of 1% of the requests with a value), a table:
  stage, share of the time (%) in the list, the same share for the median request of the level; the shares are rounded
  down to the tenth, like the estimated sentence's integer. Under each table:
  - how many requests of the list are over the limit: TTFT above `slo_ms.ttft`, TPOT above `slo_ms.tpot` (ms,
    settings.json; "limit unknown" without it) (the TTFT list may explain slow requests that are still
    within the limit);
  - how many of the list's windows are measured (section 2);
  - the margin of the estimate: the batching share recomputed with `b - 2 SE(b)` and `b + 2 SE(b)` (the
    project's two standard errors), the gpu share moving the other way;
  - the bound of section 2, over the list's windows that follow the interval rule only (none needed when all are
    measured): the CPU-bound intervals in those windows, the cpu they hold, and the most of the windows' cpu and queue
    that may be GPU time of a step already launched. Per window: for each CPU-bound interval `I_k` holding the
    request, the smaller of the cpu counted from its rest and `R_k - max(e0_{k+1}, start of its part in the window)`
    (the GPU may run k+1 there); for each CPU-bound interval `I_j` whose part in the window is counted as queue (the
    request not in step j, or the part before `T1`, which `I_{k1-1}` ends) and whose next step holds the request, the
    smaller of that queue and `R_j - max(e0_{j+1}, start of its part)` (the GPU may run the request's step j+1 there;
    when that step's interval is CPU-bound, this GPU time is already counted in its gpu, and what the queue holds is
    then missing from cpu, not from gpu). Without step k+1, the whole cpu counted from the rest is taken. The md also
    says that the gpu of an interval may hold time the GPU spent idle when its step started before it.

  Then, beside the tables (never in the sentences): the distribution of `i1 - i0` (the engine's preparation of a
  request: the Request object built in the engine's input thread, block hashing included; the message is decoded
  just before i0) and the align mode's measures (section 7); then the estimated sentences, written only from the table's
  numbers, one per list, with the largest stage:
  "Among the 1% slowest requests by TTFT, an estimated {share}% of the time goes to {stage}." ({share} rounded down
  to an integer; the TPOT one alike). For both sentences (the measured one of section 8 and the
  estimated one): a sentence is written only when every request of the list has its lines and every check of sections
  4 and 9 holds; the estimated one also needs every copy to have a fitted step model, the measured one does not;
  for the estimated one only: not when the largest stage is batching or gpu and the step model of a
  copy does not serve. Otherwise each reason is written in its place. Then section 9's checks and information; then the
  checks' results; then the step model's fit (with SE(b) and whether it serves); then notes.
- Exit code 0 when every check of sections 4 and 9 holds, 2 when one fails (the files are still written, with the
  failure written in them).

## 6. Tests (test_analyze_tail.py, standard library only)

A generator of synthetic block folders (two copies, a few hundred requests, steps with known durations, CPU-bound and
GPU-bound intervals, a preempted request, a request with one output token, a chunked prefill over three steps, a
failed request, waits for the engine's loop after the input thread had the request ready, prefill chunks rounded down
to a block boundary by the align mode, admissions held back by it, the three CUDA events of each step as a stream would
complete them, except that the GPU runs nothing of the step's preparation between D_k and P_k, and
the plugin's "g" lines written at its own poll, some before their step's line) where the expected lines are known by
construction; the tests check the lines to 0.01 ms by each window's rule (measured; the interval rule without "g"
lines, with a "g" line lost, and without a model; with fwd, and with fwd missing on some lines), the sum equal to the
client's TTFT and TPOT windows, section 8's tables, the steps of the slowest requests and the measured sentence
against the world's, every check firing on a broken folder (a missing finished line, a time out of order, an `a` line
without `i0`/`i1`, a gap in k, a missing `u1` of kf, the order margins, a broken continuity, and each of
section 9's (a) to (g): too few "g" lines, a busy time longer than e0 to seen, idle times off on the waited pairs and on
the pairs at an empty stream, busy times 0.2% long over a level of more than 30 s of waited steps, too few lines with
fwd or a fwd above busy, an error as the plugin writes it (err on every later line, from before the level), a negative
idle) with no sentence and its reason, levels with fewer than 100 pairs of a kind or under 30 s of waited steps (not
enough, not a failure), a world with realistic noise (R_k after the end of the step by 0 to 0.35 ms while F_k comes
0.05 ms after it, the GPU's clock 20 ppm fast) where every check holds, the model's gate (points, an
independent SE(b), and a noisy world), the margin in a lightly noisy world whose model serves, the guards that
consistent data never reach (a wrong "empty" flag, overlapping periods, the step of the previous F across a step
without sampling or a missing line, the rounding of x, the bucket edges), each threshold of section 9 and the 10
reference steps tried just inside and just outside its edge on the program's own functions, section 7's measures against
the world's own roundings and held-back admissions and the branches the world never takes, and that the program
never writes outside the block folder. A second world whose GPU starts each launched step as soon as it is free (a
CUDA stream) after the launch's own CPU work: the step model recovers its true a, b, c; with the events, every
window is measured and exact; without them, in every request window the program's cpu and queue hold no more GPU time
than the printed bound, which is the formula of section 5.

## 7. The align mode: the prefill chunks the "align" mode shortens or holds back, and schedule()'s time

Per copy and level, over the requests of the level, from the step lines and the header (`block_size` bs,
`max_num_batched_tokens` B, `mamba_cache_mode`). In "align" mode vLLM 0.34.0 rounds the end of a prefill chunk that does
not finish the prompt down to a multiple of `block_size` (scheduler.py, `_mamba_block_aligned_split`).
- A prefill chunk is an entry `[n, s, before, prompt]` with `before < prompt`. Its budget at its turn is B minus the
  tokens of the entries listed before it in the same step.
- A chunk is "shortened by the align mode" when the mode is "align", the prompt is not finished after it
  (`before + s < prompt`), it ends on a block boundary (`(before + s) mod bs = 0`), and it got fewer tokens than both
  what remained of its prompt and its budget at its turn (`s < min(prompt - before, budget at its turn)`). Its tokens
  not taken are `min(prompt - before, budget at its turn) - s`. A chunk that got fewer tokens than both but does not end
  on a block boundary (or with the mode off) is counted apart, as "cut short by another limit" (expected 0).
- A prefill run is a sequence of chunks of one request, each starting where the previous ended. A step "holds a
  request back" when the align mode gives its chunk zero tokens: (a) at admission: the step left between 1 and bs - 1
  tokens of its budget unused (`B - tok`), the request was the head of the waiting queue (the first added, by its `a`
  line, of the requests added before the step's `s0` and not scheduled yet), and the prompt it had left
  (`prompt - before` of its first chunk) exceeded the unused budget: vLLM rounds its first chunk down to zero tokens and
  admits no request behind it; (b) in the middle of a run: the request is absent from a step between two of its chunks,
  the step left 1 to bs - 1 tokens unused, and what remained of its run exceeded them (not expected with one token
  budget and the FCFS policy, counted if seen). The tokens not taken are `min(what remained, B - tok)`: exact at
  admission (nothing is scheduled after the head), a lower bound in a run. A step of the level with 1 to bs - 1 unused
  tokens and a request waiting that the rule cannot attribute (the head would have fitted, or a request the scheduler
  took back is waiting: it goes first) is counted as "unexplained".
- Extra steps of a run: the step of its last chunk minus the step where it would have ended if every chunk had got
  `min(what remained, its budget at its turn)` (a chunk cut short by another limit keeps its own size) and every step
  that held it back its unused budget, counting from the first step that held it back; summed over the runs.
- schedule()'s time: `s1 - s0` of the level's steps (those holding a request of the level): count, sum, and the 50th,
  90th and 99th percentiles.

Reported per copy: the prefill chunks, the shortened chunks, the steps that held a request back, the tokens not taken,
the requests affected (and how many of them are in the 1% slowest by TTFT), the extra steps, the chunks cut short by
another limit, the unexplained steps; and schedule()'s time. In tail_<level>.json, each request the align mode
shortened or held back carries its own shortened chunks, held-back steps, tokens not taken and extra steps. Written
beside the tables, never in the sentences. Without "align" in the header, no chunk is shortened by it; without bs or
B in the header, these measures are "unknown".

## 8. The GPU time of the steps by type (the main result, measured)

Over the level's steps (those holding a request of the level) of both copies, pooled (per copy in tail_<level>.json),
that have a "g" line and no entry the plugin could not fill. Two tables of the same shape: busy (the time the step
occupied the compute stream, not its kernels' time alone, section 1: the md says so above the table) and fwd (the
forward, the sampling and the bookkeeping kernels sample_tokens launches after it, with the gaps where the GPU waited
for the CPU from P_k to F_k, without the preparation before the forward; section 1; over the steps that have
it). In these tables a step is decode-only when it holds no prefill token, mixed when it holds prefill tokens and at
least one decode. Buckets (written before the measurement): decodes 1-4, 5-8, 9-16, 17-32, >32; prefill tokens 0
(decode-only), 1-512, 513-1024, 1025-2048, 2049-4096, then more than 4096 prefill tokens with at most 8192 tokens in
all, then more than 8192 tokens in all. The last bucket is read on all the tokens of the step (`tok` of its line, else
its prefill tokens plus one per decode), whatever its prefill tokens: vLLM 0.34.0 chooses a step's CUDA graph on all
its tokens and captures graphs up to 8192, so a step over 8192 tokens in all runs without one; a step without prefill
tokens stays in the bucket 0. For each cell (decode bucket, prefill bucket), and for all the mixed steps of a decode
bucket: the number of steps, the median and the 95th percentile. Counted apart: the steps without a "g" line, those
with an entry the plugin could not fill, those without decodes (prefill only), those without fwd; and how many steps of
the table had an empty stream at D_k (their busy holds all of the CPU's preparation of the step; another step's may
hold part of it).

The measured sentence, one per list (it counts requests, over all their steps; it stays in this program's two
private files: the sentence that is published counts longest gaps, and is gap_tables.py's):
"Among the 1% slowest requests by {TTFT|TPOT}, {n} of {m} shared at least one step with the reading of another
request's prompt; on the GPU, such mixed steps lasted {x} times as long as steps without prompt reading that held the
same number of answers (median)."
- {m}: the size of the list (section 5).
- A mixed step of a request: one of its own steps during the judged time (TTFT: from its first step to the step that
  ends the reading of its prompt, k1..kf; TPOT: from the next step to its last step, kf+1..kl) that also holds a
  prefill chunk of another request (the prefill tokens of the step minus the request's own, above 0, read in the step
  lines, a "g" line or not). {n}: the requests of the list with at least one mixed step.
- An answer of a step: a request whose prompt is already read and that produces a token there (a decode request,
  `before >= prompt`). The time of a step on the GPU: fwd.
- For each distinct mixed step of the list's requests (counted once if it serves two of them) that has fwd and at least
  one answer, its reference is the median fwd of the level's steps without prompt reading (no prefill token), both
  copies together, that hold exactly the same number of answers and have fwd, when there are at least 10 of them; its
  ratio is its fwd over its reference. {x} is the median of these ratios, rounded down to the tenth (after adding
  1e-9).
- The mixed steps without fwd, without an answer or without a reference do not count in {x}; their numbers are written
  beside, as are the same ratios computed with busy (its busy over the median busy of the same reference steps), never
  in the sentence. Without any step that counts, no sentence, and the reason is written in its place.
- The measured sentence does not need the step model: only the list complete and every check holding.
Section 8's tables keep their buckets; the sentence's references use the exact number of answers.

For each 1% list, measured facts per request, over its own steps of the judged time: how many steps, how many without
a "g" line, mixed, counted, without fwd, without an answer, without a reference, and the median of its ratios on fwd
and on busy; then the list's totals (n, m, the distinct mixed steps counted and apart, x before and after its
rounding, the median ratio on busy). Written in section 8's part of the md, the measured sentences last, before the
estimate.

## 9. The GPU events' checks ((a) to (g); in the exit code)

Per copy, over its steps of the level (those holding at least
one request of the level; `R_k = w1_k`; a step waited for its result when `w1 - w0 >= WAIT_MIN`, 0.2 ms, as in point
4; a copy without any step of the level is not counted):
- (a) at least 99% of the steps of the level have their "g" line;
- (b) the busy of each step fits between e0 and the moment F was seen complete: `busy_k <= seen_k - e0_k` (in ms,
  `1000 x (seen_k - e0_k)`; no tolerance; a step without `e0` fails);
- (c) for at least 95% of the comparable pairs (at least 100 pairs per kind, otherwise "not enough pairs", written as
  such, not a failure), `R_k - R_{k-1}` and `idle + busy` differ by less than 1 ms; a pair (k-1, k) is two steps of the
  level that follow each other, each with its "g" line, `idle_k` not null; two kinds:
  - both steps waited for their result: `|(R_k - R_{k-1}) - (idle_k + busy_k)| < 1 ms`;
  - the stream was empty at the record of D_{k-1} and at that of D_k (`empty` true on both lines):
    `|(e0_k - e0_{k-1}) - (busy_{k-1} + idle_k)| < 1 ms`;
- (d) the drift between the sum of the GPU's durations and the CPU's duration over the level stays below 0.1%: on
  each run of steps of the level that follow each other, all with their "g" line, no idle null, from its first to its
  last steps i and j that waited for their result, S = the sum of `idle_k + busy_k` of the steps k after i up to j
  (the GPU's duration from F_i to F_j) and T = `R_j - R_i` (the CPU's); S and T summed over the runs,
  `|S - T| < 0.001 x T`; when T is under 30 s: "not enough waited steps", written as such, not a failure;
- (e) at least 99% of the level's "g" lines carry fwd (not null), and `0 <= fwd <= busy` on each of them;
- (f) no "g" line of the level carries "err" (the plugin writes it on every line after its first CUDA error, so an
  error before the level fails it too);
- (g) `idle >= 0` on every "g" line of the level that has one (same stream, order guaranteed: a negative idle
  points to a defect of the plugin).
The numbers of (a) to (g) (shares, pairs and the share within 1 ms per kind, S, T and the drift, the lines with fwd,
the lines with err, the lines with a negative idle) are written in the md's check table and in tail_<level>.json.
Printed as information, never in the exit code: the header's `cuda_events`;
the steps without a "g" line (their intervals follow the interval rule with the step model), the steps placed at `e0`
and chained, those with a "g" line not placed, those with a "g" line without fwd (their GPU time is busy); `idle_k`
where the step was launched before the previous result and that wait waited (about 0; a step launched after it found
the stream empty, its `idle_k` is the GPU waiting for the CPU): count, maximum, how many at or above 0.2 ms; the placed
periods outside `[e0_k, seen_k]`; R_k minus the placed end of the step's period at the placed steps whose wait waited
(0 without drift: n, min, median, 99th percentile, max, how many beyond 0.5 ms) and the longest chain placed without an
anchor (steps and seconds); busy - fwd by the state of the step at its launch, three states: the GPU was the
bottleneck (the step launched before the previous result after a wait that waited: the condition of the step model's
fit, section 2); else the stream was empty at D_k (`empty` true: the GPU waited for the whole preparation); else
another state; for each state n, median, 90th and 99th percentiles, max, and its share of fwd (the sum of busy - fwd
over the sum of fwd of these steps); the "g" lines written twice (that step then has none) or without a step line; the
largest `err`; and per level the windows measured and under the interval rule.
