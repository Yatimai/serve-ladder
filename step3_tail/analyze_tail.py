"""serve-ladder step3_tail: analyze_tail.py, the breakdown of the time of every request of a step-3 block, the tables of
the 1% slowest requests by TTFT and by TPOT, and the GPU time of the engine's steps by type. It implements
ANALYSIS_SPEC.md (this folder), the contract written before any step-3 measurement; the section numbers below are the
spec's.

Usage: PYTHONDONTWRITEBYTECODE=1 python3 -I -B analyze_tail.py <block folder> [--all-levels]

It reads one block folder as copied from the Modal volume (section 1): summary.json, the client's file of each level
(<level name>.json), the engine step files of the plugin (steps_gpu<g>_pid<pid>.jsonl, with the "g" lines of its CUDA
events), the API server files (finished_gpu<g>_pid<pid>.jsonl) and, if present, settings.json (the limits,
slo_ms) and gpu_clocks.csv. Levels whose kind is warmup or fingerprint are not read unless --all-levels is given. For each
level analysed it writes two files beside the inputs, and nothing else:
  tail_<level>.json   per request: copy, the lines of its TTFT window and of its TPOT window (ms), the rule each window
                      followed, the checks' flags, its preparation in the engine and its wait for the engine's loop, its
                      part of the margin, of the bound, of section 7's measures, and for the slowest lists the state of
                      every copy when the client sent it; plus the level's checks, the GPU events' checks and controls,
                      the step models, the GPU time of the steps by type, the references of the measured sentence,
                      the steps of the slowest requests, the clock offsets, the lists and section 7's measures;
  tail_<level>.md     first what is measured (section 8, the main result): the GPU time of the steps by
                      type (busy and fwd), the steps of the 1% slowest requests, and the measured sentences when
                      allowed; then the estimate: the two tables (stage, share of the time in the list, share
                      for the median request), with under each the requests over the limit, the margin and the bound;
                      beside them the engine's preparation times and section 7's measures; the estimated sentences when
                      allowed; the GPU events' checks (section 9); the checks' results; the
                      step models' fits; and notes.
It may overwrite those two files only when they carry its own signature (it wrote them before); it refuses any other
file. When a required input is missing or unreadable, it prints what is missing and exits with code 2 without writing
anything. Otherwise it writes the files and exits with 0 when every check of sections 4 and 9 holds, 2 when one fails
(the failure is written in the files). Python standard library only.

How the time is cut (sections 2 and 3). Engine times are time.monotonic() of the engine core process, client times are
the client's time.perf_counter(): both CLOCK_MONOTONIC under Linux, compared as they are. The arrival at the API server
(ts - e2e of the finished line, wall clock) is moved to the monotonic clock with the median wall - mono of that API
process's clock lines inside the level's window [t0, t1] of summary.json. In each copy, step k's result is in hand at
R_k = w1_k; I_k = (R_{k-1}, R_k]. Its part (R_{k-1}, e0_k], when e0_k > R_{k-1}, is CPU time. The plugin's CUDA events
per step give the step's time on the GPU's stream, busy_k (from D_k, recorded at the start of execute_model,
to F_k, recorded when sample_tokens returns: its kernels and every gap where the stream waited for the CPU inside the
step, those of the step's preparation included, not the kernels' time alone), fwd_k (from P_k, the forward's start, to
F_k; it too holds the bookkeeping kernels sample_tokens launches after the sampling, and the gaps where the GPU waited
for the CPU from P_k to F_k), and idle_k, the gap from the previous F to D_k. The step's GPU time is fwd_k when the
line has it, else busy_k; busy_k - fwd_k is counted as CPU time. The rest
of an interval is the step's GPU time when the wait waited (w1 - w0 >= WAIT_MIN_S: the interval is GPU-bound), fwd_k of
it when the step has fwd, the remainder CPU time. Each step's busy period is placed on the CPU clock: it starts at
e0_k when the stream was empty at D_k, else where the busy period of the step of that previous F ended, plus idle_k; it
lasts busy_k; its GPU part is its end, as long as the step's GPU time. A window whose own steps are all placed is
measured: in a CPU-bound interval, the placed GPU part of the request's own steps of the window (k, and k+1 launched
there) is GPU time and the rest is cpu when the request is in step k, queue when it is not; before T1, the placed GPU
part of the request's first step is GPU time too. Another window follows the interval rule: a CPU-bound interval's GPU
time is the step's GPU time (fwd_k, else busy_k) capped at its rest or, for a step without a "g" line, the step
model's estimate; the remainder is CPU time; the program reports for these windows the bound of
the GPU time their cpu and queue may hold (section 5). The step model, per copy and level, is a least-squares fit over
the GPU-bound intervals whose step was launched before R_{k-1} and whose previous interval waited too: duration = a
+ b * prefill tokens + c * decode requests; it serves only when R2 >= 0.9 and SE(b) / |b| <= 10%, and gives
the batching part of a step's GPU time: b * the others' prefill tokens, over the step's GPU time, capped at the whole.
TTFT window [t_send, t_first]: routing (out) t_arrive - t_send; cpu (API) t_in - t_arrive, t_in being the end of the
engine input thread's preparation of the request (i1); queue T1 - t_in with T1 = max(R_{k1-1}, e0_{k1}, t_add); then the
intervals k1..kf clipped to start at T1 (request in the step: GPU time split into batching and gpu, CPU time in cpu;
request not in the step: queue); cpu also u1_kf - R_kf, the engine's bookkeeping of the step that gives the first token;
routing (back) t_first - u1_kf, moved to unattributed with its sign when negative (the request is flagged).
TPOT window [t_first, t_last]: the intervals kf+1..kl by the same rules, then routing (t_last - R_kl) - (t_first -
R_kf). unattributed = the window minus the sum of the other lines. The five stages: routing (out + back), queue,
batching, gpu, cpu (API + between steps); unattributed beside them. Section 8 is measured without any model: the busy
and fwd times of the level's steps by number of decodes and prefill tokens, and, for the steps of the slowest requests,
the mixed steps' fwd against the median fwd of the steps without prompt reading that hold exactly as many answers.

Points read in the spec (where it is silent or could be read two ways: the literal reading taken, and why)
 1. --all-levels analyses every level, the fingerprint level included (the spec names only the warm-up; "all" is all).
 2. A copy is the GPU label <g> of the file names. One engine step file per label (two step files for one label stop
    the program, exit 2, nothing written: their step ranks would mix); several finished files per label are allowed,
    each API process with its own clock offset.
 3. A request is completed when errors[i] == "" (section 1: "empty string when fine"); the joined check also requires
    that this count equals the client's own "completed" value (vLLM's client can fail a request with an empty error).
 4. joined: exactly one `a` line and exactly one finished line over all copies, both in the same copy ("a request
    belongs to the copy whose files hold its name"). Requests that are not completed are not required.
 5. The level's window for the clock offsets is [t0, t1] of summary.json. Every API process with clock lines in the
    window must spread below 5 ms; an API process holding finished lines of the level but no clock line in the window
    fails the clock check (its arrivals cannot be placed).
 6. The steps "of the level" (step model, schedule()'s time, the events' checks, section 8) are, per copy, the steps
    that hold at least one request of the level (named by the `a` lines); steps with a request entry the plugin could
    not fill (None) are not counted in the fit nor in section 8's table.
 7. The first step of an engine (k = 0) has no previous result: its interval starts at e0_0, with no idle part, and it
    is not fitted (launched on an idle GPU). A step k > 0 whose step k-1 is missing has no interval.
 8. The CPU time of an interval holding the request is its idle part (R_{k-1}, e0_k] plus the rest minus the GPU time
    (a GPU-bound interval gives cpu too: its rest minus fwd_k); both go to cpu (section 2 calls both CPU
    time). Under the interval rule, only the second part of a CPU-bound interval can hold GPU time of step k+1 (the
    GPU is idle in the first): the bound covers it; and when I_{k-1} is CPU-bound too, the GPU may have started step k
    before R_{k-1}: then the gpu counted in I_k holds as much time the GPU spent idle, and cpu misses it (a
    measured window has neither error).
 9. The GPU time of a CPU-bound interval under the interval rule, the step's GPU time (fwd_k, else busy_k) or the
    model's estimate, is capped at the rest of the interval (after the idle part) and floored at 0 (a duration cannot
    be negative).
10. No step model, or a model that does not serve (fewer than 50 intervals in the fit, intervals whose prefill tokens
    and decode requests do not determine a, b, c, or its gate): batching is 0 and all the GPU time is in gpu (the
    md says batching was not separated); under the interval rule the rest of a CPU-bound interval whose step has no "g"
    line goes to unattributed (section 2).
11. The steps check covers k1-1 to kl (R_{k1-1} is needed by T1) and also fails when a step the lines need lacks w0, w1
    or e0 (or k1-1 lacks w1, or kf lacks u1), or when a step rank is written twice; a request without any
    step, or without a step that completes its prefill, fails it too. The absence of w0/w1 is reported in so many
    words.
12. Only routing (back) moves to unattributed when negative (section 3). Other lines keep their sign: a negative
    routing (out) or cpu (API) can only come from the clocks, and the order check counts it. The TPOT routing
    difference keeps its sign (a difference of two return trips, not a clock fault). Line 5 counts the step that gives
    the first token: the TPOT routing difference still holds (u1_kl - R_kl) - (u1_kf - R_kf).
13. unattributed is computed as the window minus the sum of the other lines: it holds the negative routing (back), the
    rests without a model, and float dust, so the sum always equals the client's window.
14. Share of a stage in a list = the stage's time summed over the list's requests that have lines / their windows
    summed (TTFT windows for the TTFT list, TPOT windows [t_first, t_last] for the TPOT list, not per token).
15. The median request of the level: the request at index (n - 1) // 2 of the requests with a value sorted by value
    (ties by index), i.e. the lower median; its own shares are shown (n/a when it has no lines or a zero window).
16. The largest stage is taken among the five stages only; a tie goes to the first in the order routing, queue,
    batching, gpu, cpu; the share is rounded down after adding 1e-9 (float dust). The table rounds down to the tenth
    with the same 1e-9, so a table's 41.0 never sits beside a sentence's 40%; |x| < 1e-9 is shown as 0.0. No
    sentence unless every request of the list has its lines and every check of sections 4 and 9 holds; the
    estimated one also needs every copy with a step file to have a fitted step model, the measured one does not;
    for the estimate only: no sentence when the largest stage is batching or gpu and the model of
    any copy does not serve. Each reason is written in the sentence's place.
17. "Each copy's last step whose s1 is at or before t_send" (section 5): s1 is the end of scheduling, when nw and nr
    were read; t_send is on the engine's clock (CLOCK_MONOTONIC), no wall clock involved.
18. Percentiles (residuals, preparation times, schedule()'s times, section 8's GPU times): linear interpolation between
    the closest ranks.
19. The 1% list size is ceil(n / 100) computed in integers, n the requests with a value; equal values ranked by index.
20. Order check: a joined request one of whose times cannot be computed counts as a violation; "i0 <= i1" is checked
    so that a missing i0 fails it too (section 4). The 5 ms margin is on t_send <= t_arrive and
    t_arrive <= t_in only (t_arrive comes from the wall clock); R(kf) <= t_first has none.
21. Required inputs: summary.json, at least one steps_*.jsonl, at least one finished_*.jsonl, and the client file of
    each level analysed, with the keys start_times, ttfts, latencies, output_lens, errors. A missing or unreadable one,
    a level with no valid name, t0, t1 or num_prompts, or no level to analyse: message, exit 2, nothing written.
    settings.json is optional: without it, or without slo_ms, the limit is "unknown". input_lens is read by the
    continuity check only (a request without it fails that check).
22. Lines of the plugins' files that are not JSON objects (a last line cut by a hard kill) are counted and reported,
    not fatal: a lost line shows in the checks. A "g" line without a whole g, a number busy and seen, an idle that is a
    number or null, a fwd that is a number or null, or an empty that is true, false or null, is counted the same way.
    A negative busy or idle is kept: section 9 (e) fails a busy below its fwd, (g) a negative idle.
23. gpu_clocks.csv: the spec lists it but gives it no use; only its presence and line count are reported. The names of
    plugin_errors_*.txt files, if any, are listed in the notes.
24. Reported beside the spec's outputs, as information, never as checks: the largest |perf - mono| of the clock lines
    (the spec's claim that both read CLOCK_MONOTONIC), each copy's header and engine line, each finished request's
    preemptions and cached tokens, the server's own queue time and TTFT against the step lines (information
    only, a comparison would need a threshold), and the largest "err" of the "g" lines (a running count of the
    plugin's CUDA errors).
25. server_queue_times check: entries that are present and not None, over the level's num_prompts (summary.json).
26. The step model's "duration" of an exact interval is R_k - R_{k-1}, the rest of the interval (section 2).
27. Over the limit: a TTFT strictly above slo_ms.ttft, a TPOT strictly above slo_ms.tpot, in ms, as step 2 counts
    them (step2_cost/search.py, count_over).
28. The bound (section 5) is computed only for the windows that follow the interval rule (the measured windows place
    the GPU time). It covers, besides their cpu, the queue that may hold GPU time of the request's next step (the part
    before T1, and the intervals where the request is not in the step but is in the next one). When that next step's
    interval is CPU-bound, its whole GPU time is already counted there, so what the queue holds is then missing from
    cpu, not from gpu. It is reported as two numbers, never moved between lines.
29. Section 7: the step's entries are in the scheduler's order (vLLM 0.34.0 fills num_scheduled_tokens in the
    order it serves requests; with the FCFS policy no entry is taken back), so a chunk's budget at its turn is
    max_num_batched_tokens minus the tokens listed before it. The steps that hold a request back with a chunk of zero
    tokens are counted too (section 7: a chunk shortened to nothing; under FCFS with one budget this happens at
    admission, to the head of the waiting queue, the request then waits one more step): leaving them out would miss
    what is likely the align mode's main cost when block_size is large. The head of the waiting queue is the first
    request added (a-line number) among those added before the step's s0 and not scheduled yet; when a request the
    scheduler took back is waiting (it would go first), or the head would have fitted, the step is "unexplained".
30. "g" lines are joined to their steps by k only, never by their place in the file (the plugin writes g_k when it
    sees F_k complete, which can be before step k's line). A step with two "g" lines has neither (counted). The plugin
    measures idle_k from the last F it recorded, which is step k-1's only when k-1 sampled: the step of that F is taken
    as the last step before k whose sampling ran (p0 present), with no step line missing in between; a period is
    chained from it only when that step has a placed period. empty is null for the first event of an engine (no
    previous F): such a step is not anchored. To "the step starts at the end of the previous one" the program
    adds idle_k, the GPU's own measure of the gap (about 0 when the stream was not empty).
31. A window is measured only when every own step of it (k1..kf for TTFT, kf+1..kl for TPOT) is placed; otherwise the
    whole window follows the interval rule, where a step with a "g" line uses its GPU time and a step without one
    the model. A step's GPU time is fwd_k when the "g" line has it (from the forward's start to F_k), else busy_k
    (counted in section 9's controls); busy_k - fwd_k, the stream's time before the forward (the CPU's preparation
    where the GPU waited for it, and GPU work queued before the forward), is counted as CPU time: in a GPU-bound
    interval the GPU time is fwd_k capped at the rest (the rest of the rest is cpu), and in a measured window the
    placed period's GPU part is its last fwd_k. In a measured window, a CPU-bound interval uses the GPU parts of steps
    k and k+1 (the only ones that can run in it; an overlap of two parts is counted once); the remainder of an interval
    is cpu when the request is in the step, queue when not, so a preparation that falls in an interval without the
    request, or before T1, stays in queue; the idle part (R_{k-1}, e0_k] is CPU time as before. A full per-instant
    split (the GPU on another step counted as queue, an idle GPU as cpu, whether the request is in the step or not) is
    not done: it would change what queue and cpu mean (section 3).
32. Batching of a step: b * the others' prefill tokens over the step's GPU time (fwd_k, else busy_k; without a "g"
    line, the GPU time counted in the interval), capped at 1, times the GPU time counted in a piece: a step's GPU time
    split over two intervals splits its batching in proportion. Without a "g" line this is the earlier rule,
    min(g, b * the others' prefill tokens).
33. The margin of the estimate (section 5): batching recomputed with b - 2 SE(b) and b + 2 SE(b) (two
    standard errors), the gpu share moving the other way; plus the bound of the windows under the interval rule.
34. The gate: the relative standard error of b is SE(b) / |b| (b = 0 does not serve); SE(b) is the ordinary least
    squares one, sqrt(SSR / (n - 3) * the (b, b) term of the inverse of the centered normal matrix).
35. Continuity: checked for each joined request whose finished line says pre == 0 (a preempted request, or one
    without pre, is counted apart, not checked): p == input_lens[i], the first entry's before == nc (a missing nc
    fails), each next entry's before == the previous before + s, the last entry's before + s == p + output_lens[i] - 1.
    Exact integers, no threshold.
36. Section 9's checks, per copy over its steps of the
    level (point 6's steps of the level, those holding a request of the level; a copy without any is skipped): (a)
    >= 99% of them with their "g" line; (b) busy_k <= seen_k - e0_k on every step (no tolerance; a step without e0
    fails); (c) two kinds of pairs (k-1, k) of steps of the level that follow each other, each with its "g" line,
    idle_k not null: both waits waited, |(R_k - R_{k-1}) - (idle_k + busy_k)| < 1 ms; the stream empty at both
    records, |(e0_k - e0_{k-1}) - (busy_{k-1} + idle_k)| < 1 ms; at least 95% within 1 ms for each kind with at least
    100 pairs, otherwise "not enough pairs", written as such and not a failure; (d) over the runs of steps of the
    level that follow each other, each with its "g" line and a non-null idle, from the first to the last step of a run
    whose wait waited, S the sum of idle + busy after the first up to the last, T = R_last - R_first, summed over the
    runs, |S - T| < 0.1% of T; T under 30 s: "not enough waited steps", written as such, not a failure; (e) >= 99% of
    the level's "g" lines with a non-null fwd, and 0 <= fwd <= busy on each of them; (f) no "g" line of the level with
    "err" (on every line written after the plugin's first CUDA error, so an error before the level fails it too); (g)
    idle >= 0 on every "g" line of the level that has one. The seven are in the exit code. idle_k where the step was
    launched before the previous result and that wait waited (about 0), the steps without fwd, the
    placed periods outside [e0_k, seen_k], R_k minus the placed end at the waited steps and the longest chain without
    an anchor, and busy - fwd by the state of the step at its launch (the GPU the bottleneck: exact_duration; the
    stream empty; other) are printed as information only.
37. Section 8 pools both copies (one table per measure; per copy in the json), over the steps of the level with a "g"
    line and no unknown entry; a step without decodes (prefill only) has no decode bucket and is counted apart. busy
    is the time the step occupied the stream, not its kernels' time alone: it holds every gap where the stream waited
    for the CPU inside the step, those of fwd and the CPU's preparation of the step inside execute_model where the
    stream waited for it, all of it when the stream was empty at D_k (those steps are kept and counted), part of it
    when the previous step ended before that preparation did; fwd is
    given beside it, over the steps that have it: it leaves out the preparation before the forward but holds the
    bookkeeping kernels sample_tokens launches after the sampling, and the gaps where the GPU waited for the CPU from
    P_k to F_k. In section 8's tables, a mixed step is a step with prefill tokens and at least one decode.
38. The measured sentence: m, the size of the
    list; n, its requests with at least one mixed step among their own steps of the judged time (k1..kf for TTFT,
    kf+1..kl for TPOT), a mixed step holding a prefill chunk of another request (prefill tokens of the step minus the
    request's own, above 0; read in the step lines, a "g" line or not); an answer of a step, a decode request (its
    prompt already read, a token produced there); a distinct mixed step of the list (counted once though it served
    two requests) counts when it has fwd, at least one answer, and a reference: the median fwd of the level's steps
    without prompt reading (no prefill token), both copies together, that hold exactly as many answers and have fwd,
    when there are at least 10 of them; its ratio is its fwd over that reference; x is the median of the ratios,
    rounded down to the tenth after adding 1e-9. The mixed steps without fwd, without an answer or without a reference
    are counted beside, with the same ratios on busy (busy over the median busy of the same reference steps), never
    in the sentence. No step that counts: no sentence, with the reason. Section 8's tables keep their buckets.
"""
import bisect
import hashlib
import heapq
import json
import math
import os
import re
import statistics
import sys

WAIT_MIN_S = 0.0002  # section 2: a wait at least this long waited, the interval is GPU-bound
ORDER_SLACK_S = 0.005  # section 4: on t_send <= t_arrive and t_arrive <= t_in only; 0 on the others
OFFSET_SPREAD_MAX_S = 0.005  # section 4: spread of the API offsets per process below 5 ms
QUEUE_TIMES_MIN_SHARE = 0.99  # section 4: server_queue_times present for at least 99% of the requests
MODEL_MIN_INTERVALS = 50  # section 2: fewer intervals in the fit, no step model
MODEL_MIN_R2 = 0.9  # the step model serves only with R2 at least this
MODEL_MAX_REL_SE_B = 0.10  # ... and a relative standard error of b at most this
MARGIN_SE = 2.0  # section 5: the margin of the estimate, b plus or minus two standard errors
REFERENCE_MIN_STEPS = 10  # a reference needs at least 10 steps without prompt reading, same number of answers
EVENTS_MIN_SHARE = 0.99  # section 9 (a) and (e): steps of the level with a "g" line, "g" lines with fwd, per copy
COHERENCE_TOL_S = 0.001  # section 9: |(R_k - R_{k-1}) - (idle_k + busy_k)| below 1 ms ...
COHERENCE_MIN_SHARE = 0.95  # ... for at least 95% of the comparable pairs (both waits waited)
PAIRS_MIN = 100  # section 9: with fewer comparable pairs, "not enough pairs", written as such, not a failure
DRIFT_MAX = 0.001  # section 9 (d): |S - T| below 0.1% of T ...
DRIFT_MIN_T_S = 30.0  # ... when T is at least 30 s (otherwise: not enough waited steps, not a failure)
PLACED_SLACK_S = 0.000001  # information only: a placed period more than 1 us outside [e0_k, seen_k] is counted
DECODE_BUCKETS = ((1, 4, "1-4"), (5, 8, "5-8"), (9, 16, "9-16"), (17, 32, "17-32"), (33, None, ">32"))  # section 8
PREFILL_BUCKETS = ((0, 0, "0"), (1, 512, "1-512"), (513, 1024, "513-1024"), (1025, 2048, "1025-2048"),
                   (2049, 4096, "2049-4096"), (4097, None, ">4096, at most 8192 in all"))  # section 8, prefill tokens
NO_GRAPH_TOKENS = 8192  # section 8: the largest CUDA graph vLLM 0.34.0 captures; it chooses the graph on all the tokens
NO_GRAPH_BUCKET = ">8192 in all"  # section 8: a step with prefill tokens and more than 8192 tokens in all
PREFILL_LABELS = tuple(p for _, _, p in PREFILL_BUCKETS) + (NO_GRAPH_BUCKET,)
LAUNCH_STATES = ("gpu_bottleneck_at_launch", "stream_empty_at_launch", "other")  # section 9: busy - fwd by state
STAGES = ("routing", "queue", "batching", "gpu", "cpu")  # the stages, in the order that breaks ties
SKIPPED_KINDS = ("warmup", "fingerprint")
REQUEST_NAME = re.compile(r"^cmpl-(?P<level>.+)-(?P<i>\d+)-0(?:-[0-9a-f]{8})?$")  # section 1, Names
# the process number is optional in a name: a published copy may not keep it
STEPS_FILE = re.compile(r"^steps_gpu(?P<gpu>.+?)(?:_pid(?P<pid>\d+))?\.jsonl$")
FINISHED_FILE = re.compile(r"^finished_gpu(?P<gpu>.+?)(?:_pid(?P<pid>\d+))?\.jsonl$")
LEVEL_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")  # a level name that stays a plain file name
CLIENT_KEYS = ("start_times", "ttfts", "latencies", "output_lens", "errors")
JSON_SIGNATURE = '{\n "written_by": "analyze_tail.py"'
MD_TITLE = "# Tail breakdown of level %s (written by analyze_tail.py)"
TTFT_LINES = ("routing_out", "cpu_api", "queue", "batching", "gpu", "cpu_steps", "routing_back")
TPOT_LINES = ("queue", "batching", "gpu", "cpu_steps", "routing")
DUST = 1e-9  # in % for the shares (section 5): float dust, never a rounding step
ALIGN_KEYS = ("prefill_chunks", "shortened_chunks", "held_back_steps", "tokens_not_taken", "extra_steps",
            "cut_short_by_another_limit")  # section 7, per copy; the four in the middle also per request


class InputError(Exception):
    """A required input is missing or unreadable: nothing is written."""


# ---------------------------------------------------------------------------------------------------------- reading
def num(x):
    """A finite number as a float; None for anything else (absent key, None, text, boolean)."""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def whole(x):
    """An integer (not a boolean), else None."""
    return x if isinstance(x, int) and not isinstance(x, bool) else None


def json_lines(path):
    """Each non-empty line of a JSON-lines file: a dict, or None when the line is not a JSON object."""
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                yield None
                continue
            yield rec if isinstance(rec, dict) else None


def clock_line(rec):
    """(wall, mono, perf) of a {"c": ...} line, or None."""
    c = rec.get("c")
    if not isinstance(c, dict):
        return None
    wall, mono = num(c.get("wall")), num(c.get("mono"))
    return None if wall is None or mono is None else (wall, mono, num(c.get("perf")))


def prefill_tokens(s, before, prompt):
    """Prefill tokens of one request entry [n, s, before, prompt] of a step (section 2)."""
    return max(0, min(prompt, before + s) - before) if before < prompt else 0


class Step:
    """One step line, reduced to what the rules need."""
    __slots__ = ("k", "s0", "s1", "e0", "e1", "p0", "w0", "w1", "u1", "nw", "nr", "tok", "prefill", "decode",
                 "unknown")


def add_step(eng, rec):
    """A step line; each request entry is kept as (k, s, before, prompt, tokens of the entries before it in the
    step)."""
    k = whole(rec.get("k"))
    if k is None:
        eng["bad_lines"] += 1
        return
    if k in eng["steps"]:
        eng["duplicate_steps"].add(k)
        return
    st = Step()
    st.k = k
    st.s0, st.s1, st.e0, st.e1, st.p0, st.w0, st.w1, st.u1 = (num(rec.get(x)) for x in (
        "s0", "s1", "e0", "e1", "p0", "w0", "w1", "u1"))
    st.nw, st.nr, st.tok = whole(rec.get("nw")), whole(rec.get("nr")), whole(rec.get("tok"))
    st.prefill = st.decode = st.unknown = 0
    entries, used = rec.get("r"), 0
    for e in entries if isinstance(entries, list) else []:
        n, s, before, prompt = (whole(x) for x in e) if isinstance(e, list) and len(e) == 4 else (None,) * 4
        if n is not None:
            eng["entries"].setdefault(n, []).append((k, s, before, prompt, used))
        used += s or 0
        if s is None or before is None or prompt is None:
            st.unknown += 1
        elif before < prompt:
            st.prefill += prefill_tokens(s, before, prompt)
        else:
            st.decode += 1
    if not isinstance(entries, list):
        st.unknown += 1
    eng["steps"][k] = st


def add_gpu_line(eng, rec):
    """A "g" line: step k's busy, idle and fwd times on the GPU's clock (ms, kept in s), whether the stream
    was empty when D_k was recorded, when the plugin saw F_k complete, and whether it carries "err". Joined to the step
    by k only (point 30)."""
    k, busy, seen, idle, empty = whole(rec.get("g")), num(rec.get("busy")), num(rec.get("seen")), rec.get("idle"), \
        rec.get("empty")
    fwd = rec.get("fwd")
    if k is None or busy is None or seen is None or (idle is not None and num(idle) is None) \
            or not (empty is None or isinstance(empty, bool)) or (fwd is not None and num(fwd) is None):
        eng["bad_lines"] += 1
        return
    if "err" in rec:  # a running count of the plugin's CUDA errors, on every line after the first one (section 9)
        eng["g_err"][k] = rec["err"]
        if whole(rec["err"]) is not None:
            eng["event_errors"] = max(eng["event_errors"], rec["err"])
    if k in eng["gpu"] or k in eng["duplicate_g"]:
        eng["duplicate_g"].add(k)
        return
    eng["gpu"][k] = (busy / 1000.0, None if idle is None else num(idle) / 1000.0, empty, seen)
    if fwd is not None:
        eng["fwd"][k] = num(fwd) / 1000.0


def add_request_line(eng, rec):
    n, name = whole(rec.get("a")), rec.get("id")
    if n is None or not isinstance(name, str):
        eng["bad_lines"] += 1
        return
    if n in eng["adds"]:
        eng["duplicate_adds"].append(n)
        return
    m = REQUEST_NAME.match(name)
    eng["adds"][n] = {"id": name, "t": num(rec.get("t")), "p": whole(rec.get("p")), "i0": num(rec.get("i0")),
                      "i1": num(rec.get("i1")), "key": (m.group("level"), int(m.group("i"))) if m else None}


def load_engine(path, gpu):
    """One engine core process's step file (steps.py of the plugins)."""
    eng = {"label": gpu, "file": os.path.basename(path), "header": None, "engine": None, "clocks": [], "adds": {},
           "steps": {}, "entries": {}, "gpu": {}, "fwd": {}, "g_err": {}, "bad_lines": 0, "other_lines": 0,
           "duplicate_adds": [], "duplicate_steps": set(), "duplicate_g": set(), "event_errors": 0}
    for rec in json_lines(path):
        if rec is None:
            eng["bad_lines"] += 1
        elif "k" in rec:
            add_step(eng, rec)
        elif "g" in rec:
            add_gpu_line(eng, rec)
        elif "a" in rec:
            add_request_line(eng, rec)
        elif "c" in rec:
            add_clock(eng, rec)
        elif "h" in rec:
            eng["header"] = eng["header"] or rec["h"]
        elif "engine" in rec:
            eng["engine"] = eng["engine"] or rec["engine"]
        else:
            eng["other_lines"] += 1
    for k in eng["duplicate_g"]:
        eng["gpu"].pop(k, None)
        eng["fwd"].pop(k, None)
    for occ in eng["entries"].values():
        occ.sort(key=lambda o: o[0])
    pairs = sorted((st.s1, st.k) for st in eng["steps"].values() if st.s1 is not None)
    eng["s1_times"], eng["s1_ranks"] = [p[0] for p in pairs], [p[1] for p in pairs]
    eng["prev_sampled"] = previous_sampled(eng)
    return eng


def previous_sampled(eng):
    """{k: j}: the step of the last F event recorded before D_k, i.e. the last step before k whose sampling ran (p0
    present), when no step line is missing in between; None otherwise (point 30)."""
    out, last, prev_k = {}, None, None
    for k in sorted(eng["steps"]):
        if prev_k is not None and k != prev_k + 1:
            last = None
        out[k] = last
        if eng["steps"][k].p0 is not None:
            last = k
        prev_k = k
    return out


def load_api(path, gpu):
    """One API server process's finished file (finished.py of the plugins)."""
    api = {"gpu": gpu, "file": os.path.basename(path), "header": None, "clocks": [], "finished": {}, "bad_lines": 0,
           "other_lines": 0, "other_names": 0}
    for rec in json_lines(path):
        if rec is None:
            api["bad_lines"] += 1
        elif "f" in rec:
            m = REQUEST_NAME.match(rec["f"]) if isinstance(rec["f"], str) else None
            if m:
                api["finished"].setdefault((m.group("level"), int(m.group("i"))), []).append(rec)
            else:
                api["other_names"] += 1
        elif "c" in rec:
            add_clock(api, rec)
        elif "h" in rec:
            api["header"] = api["header"] or rec["h"]
        else:
            api["other_lines"] += 1
    return api


def add_clock(holder, rec):
    c = clock_line(rec)
    if c is None:
        holder["bad_lines"] += 1
    else:
        holder["clocks"].append(c)


def read_json(path, what):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        raise InputError("missing: %s (%s)" % (os.path.basename(path), what))
    except (OSError, ValueError) as e:
        raise InputError("unreadable: %s (%s): %s" % (os.path.basename(path), what, str(e)[:200]))


def read_limits(folder):
    """slo_ms of the block's settings.json (optional): {"ttft": ms, "tpot": ms}, or None."""
    try:
        with open(os.path.join(folder, "settings.json"), encoding="utf-8") as f:
            slo = json.load(f).get("slo_ms")
    except (OSError, ValueError, AttributeError):
        return None
    if not isinstance(slo, dict):
        return None
    return {k: num(slo.get(k)) for k in ("ttft", "tpot")}


def level_problem(lv):
    """Why a summary level chosen for the analysis cannot be analysed, or None."""
    if not isinstance(lv.get("name"), str) or not LEVEL_NAME.match(lv["name"]):
        return "a level without a plain name: %r" % (lv.get("name"),)
    if num(lv.get("t0")) is None or num(lv.get("t1")) is None:
        return "level %s: t0 or t1 is not a time" % lv["name"]
    if whole(lv.get("num_prompts")) is None or lv["num_prompts"] < 0:
        return "level %s: num_prompts is not a count" % lv["name"]
    return None


def inventory(folder, all_levels):
    """The block's inputs; raises InputError listing every missing or unreadable required file."""
    problems = []
    try:
        summary = read_json(os.path.join(folder, "summary.json"), "the block's summary")
    except InputError as e:
        summary, problems = None, [str(e)]
    names = sorted(os.listdir(folder))
    steps_files = [(n, STEPS_FILE.match(n).group("gpu")) for n in names if STEPS_FILE.match(n)]
    finished_files = [(n, FINISHED_FILE.match(n).group("gpu")) for n in names if FINISHED_FILE.match(n)]
    if not steps_files:
        problems.append("missing: steps_gpu<g>_pid<pid>.jsonl (the engine step files of the plugin steps.py): none "
                        "in the folder")
    if not finished_files:
        problems.append("missing: finished_gpu<g>_pid<pid>.jsonl (the API server files of the plugin finished.py): "
                        "none in the folder")
    gpus = [g for _, g in steps_files]
    for g in sorted(set(x for x in gpus if gpus.count(x) > 1)):
        problems.append("two engine step files for GPU %s: %s (one engine per copy expected)"
                        % (g, ", ".join(n for n, x in steps_files if x == g)))
    levels = []
    if summary is not None:
        steps = summary.get("steps") if isinstance(summary, dict) else None
        all_lv = steps.get("levels") if isinstance(steps, dict) else None
        if not isinstance(all_lv, list):
            all_lv = None
            problems.append("unreadable: summary.json has no steps.levels list")
        chosen = [lv for lv in all_lv or [] if not isinstance(lv, dict) or all_levels
                  or lv.get("kind") not in SKIPPED_KINDS]
        for lv in chosen:
            p = level_problem(lv) if isinstance(lv, dict) else "unreadable: a level of summary.json is not an object"
            if p:
                problems.append(p)
            else:
                levels.append(lv)
        seen = [lv["name"] for lv in levels]
        twice = sorted(set(x for x in seen if seen.count(x) > 1))
        problems += ["level %s listed twice in summary.json" % n for n in twice]
        if all_lv is not None and not chosen:
            problems.append("no level to analyse in summary.json (kinds warmup and fingerprint need --all-levels)")
    clients = {}
    for lv in levels:
        try:
            clients[lv["name"]] = read_client(folder, lv["name"])
        except InputError as e:
            problems.append(str(e))
    if problems:
        raise InputError("\n".join(problems))
    return summary, levels, clients, steps_files, finished_files


def read_client(folder, name):
    c = read_json(os.path.join(folder, name + ".json"), "the client's result of level %s" % name)
    if not isinstance(c, dict):
        raise InputError("unreadable: %s.json is not a JSON object" % name)
    lacking = [k for k in CLIENT_KEYS if not isinstance(c.get(k), list)]
    if lacking:
        raise InputError("unreadable: %s.json lacks the lists %s (vllm bench serve --save-detailed)"
                         % (name, ", ".join(lacking)))
    return c


# --------------------------------------------------------------------------------------------------------- the clocks
def api_offset(api, t0, t1):
    """Median and spread of wall - mono over the process's clock lines inside the window [t0, t1] (wall clock)."""
    offs = [w - m for w, m, _ in api["clocks"] if t0 <= w <= t1]
    if not offs:
        return None
    return {"offset_s": statistics.median(offs), "spread_s": max(offs) - min(offs), "lines": len(offs)}


def perf_minus_mono(engines, apis):
    vals = [abs(p - m) for x in list(engines.values()) + apis for _, m, p in x["clocks"] if p is not None]
    return max(vals) if vals else None


# ------------------------------------------------------------------------------------------------ the engine's model
def interval(eng, k, clip=None):
    """I_k = (R_{k-1}, R_k] after the time clip (None: whole): (idle, rest, start) in s, idle being the CPU part
    (R_{k-1}, e0_k] when e0_k > R_{k-1}, rest the part that follows the two rules, start where the part begins; None if
    a step or a time is missing."""
    st = eng["steps"].get(k)
    if st is None or st.e0 is None or st.w0 is None or st.w1 is None:
        return None
    lo = None
    if k > 0:
        prev = eng["steps"].get(k - 1)
        if prev is None or prev.w1 is None:
            return None
        lo = prev.w1
    start = st.e0 if lo is None else lo
    if clip is not None and clip > start:
        start = clip
    idle = max(0.0, min(st.e0, st.w1) - start) if lo is not None else 0.0
    rest = max(0.0, st.w1 - max(start, st.e0))
    return idle, rest, start


def gpu_bound(st):
    return st.w1 - st.w0 >= WAIT_MIN_S


def exact_duration(eng, k):
    """Section 2: step k was launched before R_{k-1} and the previous interval waited too, so the GPU ran k-1 until
    R_{k-1} and then k at once: a GPU-bound I_k is exactly the step's duration. A step launched on an idle GPU is left
    out: R_k - e0_k also holds the CPU work of execute_model before the step's first kernel."""
    if k == 0:
        return False
    prev, st = eng["steps"].get(k - 1), eng["steps"][k]
    if prev is None or prev.w1 is None or prev.w0 is None:
        return False
    return st.e0 <= prev.w1 and gpu_bound(prev)


def percentile(values, q):
    """Linear interpolation between the closest ranks of the sorted values."""
    if not values:
        return None
    pos = (len(values) - 1) * q / 100.0
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (pos - lo)


def least_squares(points):
    """duration = a + b * prefill + c * decode over (prefill, decode, duration) points, on centered sums: (a, b, c, R2,
    SE(b), sorted residuals); None when the prefill tokens and decode requests do not determine b and c."""
    n = len(points)
    mp, md, my = (sum(p[j] for p in points) / n for j in range(3))
    spp = sum((p - mp) ** 2 for p, _, _ in points)
    sdd = sum((d - md) ** 2 for _, d, _ in points)
    spd = sum((p - mp) * (d - md) for p, d, _ in points)
    spy = sum((p - mp) * (y - my) for p, _, y in points)
    sdy = sum((d - md) * (y - my) for _, d, y in points)
    syy = sum((y - my) ** 2 for _, _, y in points)
    det = spp * sdd - spd * spd
    if n <= 3 or spp <= 0 or sdd <= 0 or det <= 1e-12 * spp * sdd:
        return None
    b = (spy * sdd - sdy * spd) / det
    c = (sdy * spp - spy * spd) / det
    a = my - b * mp - c * md
    res = sorted(y - (a + b * p + c * d) for p, d, y in points)
    ssr = sum(r * r for r in res)
    r2 = 1.0 - ssr / syy if syy > 0 else None
    se_b = math.sqrt(ssr / (n - 3) * sdd / det)  # point 34
    return a, b, c, r2, se_b, res


def fit_model(eng, ranks):
    """Section 2's step model of one copy over the given steps of a level, with its gate."""
    points, n_all, n_bound = [], 0, 0
    for k in sorted(ranks):
        parts = interval(eng, k)
        if parts is None:
            continue
        n_all += 1
        st = eng["steps"][k]
        if not gpu_bound(st):
            continue
        n_bound += 1
        if st.unknown == 0 and exact_duration(eng, k):
            points.append((st.prefill, st.decode, parts[1]))
    out = {"available": False, "serves": False, "steps_of_level": len(ranks), "intervals": n_all,
           "gpu_bound_intervals": n_bound, "fitted_intervals": len(points)}
    if len(points) < MODEL_MIN_INTERVALS:
        out["reason"] = "fewer than %d intervals in the fit (%d)" % (MODEL_MIN_INTERVALS, len(points))
        return out
    fit = least_squares(points)
    if fit is None:
        out["reason"] = "the fitted intervals do not vary enough in prefill tokens and decode requests"
        return out
    a, b, c, r2, se_b, res = fit
    rel = se_b / abs(b) if b != 0 else None
    out.update({"available": True, "a": a, "b": b, "c": c, "r2": r2, "se_b": se_b, "rel_se_b": rel,
                "residual_p5": percentile(res, 5), "residual_p50": percentile(res, 50),
                "residual_p95": percentile(res, 95)})
    weak = []
    if r2 is None or r2 < MODEL_MIN_R2:
        weak.append("R2 %s below %g" % ("n/a" if r2 is None else "%.4f" % r2, MODEL_MIN_R2))
    if rel is None or rel > MODEL_MAX_REL_SE_B:
        weak.append("relative standard error of b %s above %g%%" % (
            "n/a" if rel is None else "%.2f%%" % (100.0 * rel), 100 * MODEL_MAX_REL_SE_B))
    out["serves"] = not weak
    if weak:
        out["reason"] = "the gate: " + "; ".join(weak)
    return out


# ----------------------------------------------------------------------------------------------- the GPU's busy times
def place_steps(eng):
    """Each step's busy period on the CPU clock, {k: (start, end)} in s, and how it was placed. A step whose
    stream was empty when D_k was recorded starts at e0_k (anchored); another starts where the busy period of the step
    of the previous F event ended, plus idle_k (chained); a step that can be neither is not placed (point 30)."""
    placed, how = {}, {}
    for k in sorted(eng["gpu"]):
        st = eng["steps"].get(k)
        if st is None or st.e0 is None:
            continue
        busy, idle, empty, _ = eng["gpu"][k]
        j = eng["prev_sampled"].get(k)
        if empty is True:
            start, how[k] = st.e0, "anchored"
        elif idle is not None and j is not None and j in placed:
            start, how[k] = placed[j][1] + idle, "chained"
        else:
            continue
        placed[k] = (start, start + busy)
    return placed, how


def copy_context(eng, ranks):
    """What the lines of one copy need: its step model, its steps' measured busy and fwd times, their placed periods,
    and the GPU part of each placed period (its last fwd_k when the step has fwd: the forward, the sampling and
    the bookkeeping kernels after it; the part before, the stream's time before the forward, is counted as CPU time)."""
    placed, how = place_steps(eng)
    fwd = {k: f for k, f in eng["fwd"].items() if k in eng["gpu"]}
    part = {k: (max(a, b - fwd[k]), b) if k in fwd else (a, b) for k, (a, b) in placed.items()}
    return {"model": fit_model(eng, ranks), "busy": {k: v[0] for k, v in eng["gpu"].items()}, "fwd": fwd,
            "placed": placed, "gpu_part": part, "how": how}


def gpu_time(cp, k):
    """The GPU's own time of step k when measured: fwd_k when present, else busy_k; None without a "g"
    line."""
    return cp["fwd"].get(k, cp["busy"].get(k))


def gpu_inside(placed, ks, lo, hi):
    """[(k, s)]: the time of each placed busy period of the steps ks inside (lo, hi], an overlap counted once."""
    out, edge = [], lo
    for k in sorted(ks):
        a, b = placed[k]
        x = min(b, hi) - max(a, edge)
        if x > 0:
            out.append((k, x))
            edge = min(b, hi)
    return out


# -------------------------------------------------------------------------------------------------------- the lines
def batching_part(others, g, dur, b):
    """Point 32: the part of g, GPU time of a step counted for the request, due to the others' prefill tokens."""
    if b is None or g <= 0 or dur <= 0:
        return 0.0
    return g * min(1.0, max(0.0, b * others) / dur)


def add_gpu(acc, margin, eng, cp, own, k, g):
    """g s of step k's GPU time counted for the request: its batching part in batching, the rest in gpu; the margin's
    batching at b - 2 SE(b) and b + 2 SE(b) (point 33)."""
    model = cp["model"]
    others = eng["steps"][k].prefill - own[k]
    dur = gpu_time(cp, k)
    dur = g if dur is None else dur
    if not model["serves"]:
        acc["gpu"] += g
        return
    bat = batching_part(others, g, dur, model["b"])
    acc["batching"] += bat
    acc["gpu"] += g - bat
    spread = MARGIN_SE * model["se_b"]
    margin["batching_low"] += batching_part(others, g, dur, model["b"] - spread)
    margin["batching_high"] += batching_part(others, g, dur, model["b"] + spread)


def split_rest(st, rest, cp, k):
    """Interval rule: (gpu, cpu, unattributed) of an interval's rest: when GPU-bound, all GPU, or fwd_k of it when the
    step has fwd (the rest, the stream's time before the forward, is counted as CPU time); else the
    step's GPU time, fwd_k or busy_k, or, without a "g" line, the model's estimate, capped at the rest and floored
    at 0, the remainder CPU; without either, all unattributed."""
    if gpu_bound(st):
        g = min(rest, cp["fwd"][k]) if k in cp["fwd"] else rest
        return g, rest - g, 0.0
    busy, model = gpu_time(cp, k), cp["model"]
    if busy is not None:
        g = min(rest, busy)
    elif model["serves"]:
        g = min(rest, max(0.0, model["a"] + model["b"] * st.prefill + model["c"] * st.decode))
    else:
        return 0.0, 0.0, rest
    return g, rest - g, 0.0


def launch_tail(eng, k, start):
    """The part of I_k after the launch of step k+1 began, where the GPU may already run k+1; None without k+1."""
    nxt = eng["steps"].get(k + 1)
    if nxt is None or nxt.e0 is None:
        return None
    return max(0.0, eng["steps"][k].w1 - max(nxt.e0, start))


def new_bound():
    """Section 5's bound for one window under the interval rule: CPU-bound intervals holding the request, the cpu they
    hold, and the most of the window's cpu and queue that may be GPU time of a step already launched (s)."""
    return {"intervals": 0, "cpu_held": 0.0, "cpu_may_be_gpu": 0.0, "queue_may_be_gpu": 0.0}


def new_margin():
    return {"batching_low": 0.0, "batching_high": 0.0}


def walk_interval(eng, cp, own, k_from, k_to, clip, acc, bound, margin):
    """The interval rule (section 2): add the intervals k_from..k_to to the lines acc and to the bound; own maps each
    step holding the request to its own prefill tokens there. False when an interval is missing."""
    for k in range(k_from, k_to + 1):
        parts = interval(eng, k, clip if k == k_from else None)
        if parts is None:
            return False
        idle, rest, start = parts
        st = eng["steps"][k]
        tail = launch_tail(eng, k, start)
        if k not in own:
            acc["queue"] += idle + rest
            if not gpu_bound(st) and k + 1 in own:  # the GPU may run the request's next step here
                bound["queue_may_be_gpu"] += idle + rest if tail is None else min(idle + rest, tail)
            continue
        g, cpu, _ = split_rest(st, rest, cp, k)
        add_gpu(acc, margin, eng, cp, own, k, g)
        acc["cpu_steps"] += idle + cpu
        if not gpu_bound(st):
            bound["intervals"] += 1
            bound["cpu_held"] += idle + cpu
            bound["cpu_may_be_gpu"] += cpu if tail is None else min(cpu, tail)
    return True


def walk_measured(eng, cp, own, k_from, k_to, clip, acc, margin):
    """A measured window (section 2): add the intervals k_from..k_to to the lines acc. A GPU-bound interval's rest
    is step k's GPU time (fwd_k of it when the step has fwd, the rest cpu); in a CPU-bound one, the placed GPU part of
    the request's own steps k and k+1 of the window is GPU time, the rest cpu when the request is in step k, queue when
    not (point 31). False when an interval is missing."""
    for k in range(k_from, k_to + 1):
        parts = interval(eng, k, clip if k == k_from else None)
        if parts is None:
            return False
        idle, rest, start = parts
        st = eng["steps"][k]
        other = "cpu_steps" if k in own else "queue"
        acc[other] += idle
        if gpu_bound(st):
            if k in own:
                g = min(rest, cp["fwd"][k]) if k in cp["fwd"] else rest
                add_gpu(acc, margin, eng, cp, own, k, g)
                acc["cpu_steps"] += rest - g
            else:
                acc["queue"] += rest
            continue
        got = gpu_inside(cp["gpu_part"], [j for j in (k, k + 1) if j in own and k_from <= j <= k_to],
                         max(start, st.e0), st.w1)
        for j, x in got:
            add_gpu(acc, margin, eng, cp, own, j, x)
        acc[other] += rest - sum(x for _, x in got)
    return True


# ------------------------------------------------------------------------------------------------------- the requests
def client_value(c, key, i):
    v = c.get(key)
    return v[i] if isinstance(v, list) and i < len(v) else None


def step_problems(eng, occ, kf):
    """Gaps, missing times and duplicates over k1-1..kl of a request (section 4, last check; point 11)."""
    k1, kl = occ[0][0], occ[-1][0]
    gaps, missing = [], []
    for k in range(max(k1 - 1, 0), kl + 1):
        st = eng["steps"].get(k)
        if st is None:
            gaps.append(k)
        elif st.w1 is None or (k >= k1 and (st.w0 is None or st.e0 is None)) or (k == kf and st.u1 is None):
            missing.append(k)
    dups = sorted(k for k in eng["duplicate_steps"] if max(k1 - 1, 0) <= k <= kl)
    return gaps, missing, dups


def prefill_end(occ):
    """kf: the first step where before + s >= prompt (section 3)."""
    for k, s, before, prompt, _ in occ:
        if None not in (s, before, prompt) and before + s >= prompt:
            return k
    return None


def own_prefill(occ):
    return {k: prefill_tokens(s, b, p) if None not in (s, b, p) else 0 for k, s, b, p, _ in occ}


def order_violations(t):
    """Section 4's order check over t_send, t_arrive, i0, t_in (= i1), t_add, s0 of k1, R_kf, t_first."""
    pairs = (("t_send <= t_arrive + 5 ms", "send", "arrive", ORDER_SLACK_S),
             ("t_arrive <= t_in + 5 ms", "arrive", "in", ORDER_SLACK_S), ("i0 <= i1", "i0", "in", 0.0),
             ("t_in <= t_add", "in", "add", 0.0), ("t_add <= s0(k1)", "add", "s0", 0.0),
             ("s0(k1) <= R(kf)", "s0", "r_kf", 0.0), ("R(kf) <= t_first", "r_kf", "first", 0.0))
    return [name for name, x, y, slack in pairs if t[x] is None or t[y] is None or t[x] > t[y] + slack]


def continuity(occ, add, rec, input_len, output_len):
    """Point 35: None when not checked (pre is not 0); else the equalities that fail (an empty list: holds)."""
    if whole(rec.get("pre")) != 0:
        return None
    p, nc, bad = add["p"], whole(rec.get("nc")), []
    if p is None or p != input_len:
        bad.append("p == input_lens[i]")
    if not occ:
        return bad + ["an entry"]
    if occ[0][2] is None or occ[0][2] != nc:
        bad.append("first before == nc")
    for a, b in zip(occ, occ[1:]):
        if None in (a[1], a[2], b[2]) or b[2] != a[2] + a[1]:
            bad.append("before == previous before + s (step %d)" % b[0])
            break
    last = occ[-1]
    if None in (last[1], last[2], p, output_len) or last[2] + last[1] != p + output_len - 1:
        bad.append("last before + s == p + output_len - 1")
    return bad


def ttft_lines(eng, cp, occ, kf, t, measured):
    """Section 3's TTFT lines (s) of a request whose times t are known, with the negative-back flag, the bound and the
    margin; None lines if an interval is missing."""
    k1 = occ[0][0]
    prev = eng["steps"][k1 - 1] if k1 > 0 else None
    first = eng["steps"][k1]
    t1 = max(x for x in (prev.w1 if prev else None, first.e0, t["add"]) if x is not None)
    acc = {"routing_out": t["arrive"] - t["send"], "cpu_api": t["in"] - t["arrive"], "queue": t1 - t["in"],
           "batching": 0.0, "gpu": 0.0, "cpu_steps": 0.0, "routing_back": 0.0}
    bound, margin, own = new_bound(), new_margin(), own_prefill(occ)
    early = prev is not None and (prev.w0 is None or not gpu_bound(prev))  # the GPU may start k1 before R_{k1-1}
    if measured:
        for j, x in gpu_inside(cp["gpu_part"], [k1], t["in"], t1) if early else []:
            add_gpu(acc, margin, eng, cp, own, j, x)
            acc["queue"] -= x
        ok = walk_measured(eng, cp, own, k1, kf, t1, acc, margin)
    else:
        if early:
            bound["queue_may_be_gpu"] += min(t1 - t["in"], max(0.0, prev.w1 - max(first.e0, t["in"])))
        ok = walk_interval(eng, cp, own, k1, kf, t1, acc, bound, margin)
    if not ok:
        return None, False, None, None
    last = eng["steps"][kf]
    acc["cpu_steps"] += last.u1 - last.w1  # the bookkeeping of the step that gives the first token
    back = t["first"] - last.u1
    negative = back < 0
    acc["routing_back"] = 0.0 if negative else back
    acc["unattributed"] = t["ttft"] - sum(acc[x] for x in TTFT_LINES)
    return acc, negative, bound, margin


def tpot_lines(eng, cp, occ, kf, t, measured):
    """Section 3's TPOT lines (s), kf+1..kl then the routing difference, with the bound and the margin; Nones if an
    interval is missing."""
    kl = occ[-1][0]
    acc = {"queue": 0.0, "batching": 0.0, "gpu": 0.0, "cpu_steps": 0.0, "routing": 0.0}
    bound, margin, own = new_bound(), new_margin(), own_prefill(occ)
    if measured:
        ok = walk_measured(eng, cp, own, kf + 1, kl, None, acc, margin)
    else:
        ok = walk_interval(eng, cp, own, kf + 1, kl, None, acc, bound, margin)
    if not ok:
        return None, None, None
    acc["routing"] = (t["last"] - eng["steps"][kl].w1) - (t["first"] - eng["steps"][kf].w1)
    acc["unattributed"] = (t["latency"] - t["ttft"]) - sum(acc[x] for x in TPOT_LINES)
    return acc, bound, margin


def stages(lines, kind):
    if lines is None:
        return None
    if kind == "ttft":
        return {"routing": lines["routing_out"] + lines["routing_back"], "queue": lines["queue"],
                "batching": lines["batching"], "gpu": lines["gpu"], "cpu": lines["cpu_api"] + lines["cpu_steps"],
                "unattributed": lines["unattributed"]}
    return {"routing": lines["routing"], "queue": lines["queue"], "batching": lines["batching"], "gpu": lines["gpu"],
            "cpu": lines["cpu_steps"], "unattributed": lines["unattributed"]}


def join(completed, a_list, f_list):
    """(joined, problem) of section 4's first check for one request."""
    if not completed:
        return False, "not completed"
    if len(a_list) != 1:
        return False, "%d a lines" % len(a_list)
    if len(f_list) != 1:
        return False, "%d finished lines" % len(f_list)
    if a_list[0][0] != f_list[0][0]["gpu"]:
        return False, "a line in copy %s, finished line in copy %s" % (a_list[0][0], f_list[0][0]["gpu"])
    return True, None


def one_request(i, ctx):
    """Everything about request i of the level: values, join, times, lines, flags."""
    c = ctx["client"]
    err = client_value(c, "errors", i)
    completed = i < ctx["n_client"] and err == ""
    ttft, lat, n_out = (num(client_value(c, k, i)) for k in ("ttfts", "latencies", "output_lens"))
    r = {"i": i, "completed": completed, "copy": None, "number": None, "ttft_s": ttft if completed else None,
         "tpot_s": None, "output_len": n_out, "lines": None, "tpot_lines": None, "bounds": None, "margins": None,
         "rules": None, "server": None, "t_send": num(client_value(c, "start_times", i)), "prep_s": None,
         "loop_wait_s": None, "server_gaps": None}
    if completed and n_out is not None and n_out >= 2 and ttft is not None and lat is not None:
        r["tpot_s"] = (lat - ttft) / (n_out - 1)
    sqt = client_value(c, "server_queue_times", i)
    flags = {"joined": False, "join_problem": None, "order_violations": [], "routing_back_negative": False,
             "step_gaps": [], "steps_missing_times": [], "duplicate_steps": [], "step_problem": None,
             "continuity": None, "no_tpot": completed and r["tpot_s"] is None,
             "server_queue_time": num(sqt) is not None}
    r["flags"] = flags
    a_list, f_list = ctx["a_of"].get(i, []), ctx["f_of"].get(i, [])
    flags["joined"], flags["join_problem"] = join(completed, a_list, f_list)
    if a_list:
        r["copy"], r["number"] = a_list[0]
    if f_list:
        rec = f_list[0][1]
        r["server"] = {"preemptions": rec.get("pre"), "cached_tokens": rec.get("nc"), "finish_reason": rec.get("fr")}
    if not flags["joined"]:
        return r
    request_times(r, ctx, a_list[0], f_list[0])
    return r


def request_times(r, ctx, a_item, f_item):
    """The times of a joined request, its step checks, its order and continuity checks, then its lines and bounds."""
    flags = r["flags"]
    g, n = a_item
    eng, cp, add = ctx["engines"][g], ctx["copies"][g], ctx["engines"][g]["adds"][n]
    api, rec = f_item
    i, c = r["i"], ctx["client"]
    off = ctx["offsets"].get(api["file"])
    ts, e2e = num(rec.get("ts")), num(rec.get("e2e"))
    t = {"send": r["t_send"], "add": add["t"], "i0": add["i0"], "in": add["i1"], "ttft": r["ttft_s"],
         "latency": num(client_value(c, "latencies", i)),
         "arrive": (ts - e2e - off["offset_s"]) if (off and ts is not None and e2e is not None) else None}
    t["first"] = t["send"] + t["ttft"] if t["send"] is not None and t["ttft"] is not None else None
    t["last"] = t["send"] + t["latency"] if t["send"] is not None and t["latency"] is not None else None
    if t["i0"] is not None and t["in"] is not None:
        r["prep_s"] = t["in"] - t["i0"]
    if t["in"] is not None and t["add"] is not None:
        r["loop_wait_s"] = t["add"] - t["in"]
    occ = eng["entries"].get(n)
    kf = prefill_end(occ) if occ else None
    flags["continuity"] = continuity(occ or [], add, rec, whole(client_value(c, "input_lens", i)),
                                     whole(client_value(c, "output_lens", i)))
    if not occ:
        flags["step_problem"] = "no step holds the request"
    else:
        flags["step_gaps"], flags["steps_missing_times"], flags["duplicate_steps"] = step_problems(eng, occ, kf)
        if kf is None:
            flags["step_problem"] = "no step completes its prefill"
        r["steps"] = {"k1": occ[0][0], "kf": kf, "kl": occ[-1][0], "in_steps": len(occ)}
    t["s0"] = eng["steps"][occ[0][0]].s0 if occ and occ[0][0] in eng["steps"] else None
    t["r_kf"] = eng["steps"][kf].w1 if kf is not None and kf in eng["steps"] else None
    flags["order_violations"] = order_violations(t)
    server_gaps(r, c, t, eng, kf)
    steps_ok = not (flags["step_problem"] or flags["step_gaps"] or flags["steps_missing_times"]
                    or flags["duplicate_steps"])
    if not steps_ok or None in (t["send"], t["arrive"], t["in"], t["add"], t["ttft"], t["latency"]):
        return
    own_ks = [o[0] for o in occ]
    r["rules"] = {"ttft": "measured" if all(k in cp["placed"] for k in own_ks if k <= kf) else "interval",
                  "tpot": None}
    r["lines"], flags["routing_back_negative"], ttft_bound, ttft_margin = ttft_lines(
        eng, cp, occ, kf, t, r["rules"]["ttft"] == "measured")
    r["bounds"], r["margins"] = {"ttft": ttft_bound, "tpot": None}, {"ttft": ttft_margin, "tpot": None}
    if r["lines"] is None:
        r["rules"]["ttft"] = None
    if r["tpot_s"] is not None and r["lines"] is not None:
        r["rules"]["tpot"] = "measured" if all(k in cp["placed"] for k in own_ks if k > kf) else "interval"
        r["tpot_lines"], r["bounds"]["tpot"], r["margins"]["tpot"] = tpot_lines(
            eng, cp, occ, kf, t, r["rules"]["tpot"] == "measured")
        if r["tpot_lines"] is None:
            r["rules"]["tpot"] = None


def server_gaps(r, c, t, eng, kf):
    """Information only: the server's queue time against s0(k1) - t_add, and its TTFT against u1(kf) - s0(k1)
    (its first token's time is taken in update_from_output of kf), in s."""
    sq, sf = num(client_value(c, "server_queue_times", r["i"])), num(client_value(c, "server_ttfts", r["i"]))
    u1 = eng["steps"][kf].u1 if kf is not None and kf in eng["steps"] else None
    r["server_gaps"] = {
        "queue": None if None in (sq, t["s0"], t["add"]) else sq - (t["s0"] - t["add"]),
        "ttft": None if None in (sf, u1, t["s0"]) else sf - (u1 - t["s0"])}


def copies_at(engines, t):
    """Section 5: nw and nr of each copy's last step whose s1 is at or before t (t_send, point 17)."""
    out = {}
    for g, eng in sorted(engines.items()):
        j = bisect.bisect_right(eng["s1_times"], t) - 1
        if j < 0:
            out[g] = None
            continue
        st = eng["steps"][eng["s1_ranks"][j]]
        out[g] = {"k": st.k, "nw": st.nw, "nr": st.nr, "ms_before_send": (t - st.s1) * 1000.0}
    return out


# --------------------------------------------------------------------------------------------------------- the level
def server_names(name, engines, apis):
    """i -> [(copy, number)] from the a lines, i -> [(api, record)] from the finished lines, of this level."""
    a_of, f_of = {}, {}
    for g, eng in sorted(engines.items()):
        for n, add in eng["adds"].items():
            if add["key"] and add["key"][0] == name:
                a_of.setdefault(add["key"][1], []).append((g, n))
    for api in apis:
        for (lv, i), recs in api["finished"].items():
            if lv == name:
                f_of.setdefault(i, []).extend((api, rec) for rec in recs)
    return a_of, f_of


def level_numbers(engines, a_of):
    """Per copy, number -> rank i of the level's requests named by its a lines."""
    out = {g: {} for g in engines}
    for i, items in a_of.items():
        for g, n in items:
            out[g][n] = i
    return out


def level_ranks(engines, numbers):
    """Per copy, the steps of the level: those holding at least one of its requests (point 6)."""
    return {g: {o[0] for n in numbers[g] for o in eng["entries"].get(n, [])} for g, eng in engines.items()}


def analyse_level(level, client, engines, apis, slo):
    name, total = level["name"], level["num_prompts"]
    a_of, f_of = server_names(name, engines, apis)
    numbers = level_numbers(engines, a_of)
    ranks = level_ranks(engines, numbers)
    copies = {g: copy_context(eng, ranks[g]) for g, eng in sorted(engines.items())}
    ctx = {"client": client, "engines": engines, "a_of": a_of, "f_of": f_of, "copies": copies,
           "n_client": min(len(client[k]) for k in CLIENT_KEYS),
           "offsets": {api["file"]: api_offset(api, level["t0"], level["t1"]) for api in apis}}
    reqs = [one_request(i, ctx) for i in range(total)]
    lists = {"ttft": slow_list(reqs, "ttft", slo), "tpot": slow_list(reqs, "tpot", slo)}
    for kind in ("ttft", "tpot"):
        for i in lists[kind]["indexes"]:
            if reqs[i]["t_send"] is not None and reqs[i]["flags"]["joined"]:
                reqs[i]["copies_at_send"] = copies_at(engines, reqs[i]["t_send"])
    in_ttft_list = set(lists["ttft"]["indexes"])
    slow_ttft = {g: {n for n, i in numbers[g].items() if i in in_ttft_list} for g in engines}
    extra = sorted(set(i for i in list(a_of) + list(f_of) if i >= total))
    checks = level_checks(level, client, reqs, ctx, apis, f_of)
    events = event_checks(engines, ranks, copies)
    types = step_types(engines, ranks)
    refs = answer_references(engines, ranks)
    for kind in ("ttft", "tpot"):
        lists[kind]["steps"] = list_steps(reqs, kind, lists[kind], engines, refs)
        measured_sentence(lists[kind], kind, checks + events)
        estimated_sentence(lists[kind], kind, checks + events, copies)
    align = {g: align_copy(eng, numbers[g], ranks[g], slow_ttft[g]) for g, eng in sorted(engines.items())}
    for g, d in align.items():
        for n, mine in d.pop("per_request", {}).items():
            if numbers[g][n] < total:
                reqs[numbers[g][n]]["align_mode"] = mine
    return {"level": level, "requests": reqs, "lists": lists, "checks": checks, "event_checks": events,
            "gpu_events": event_controls(engines, ranks, copies, reqs), "step_types": types, "answer_references": refs,
            "models": {g: cp["model"] for g, cp in copies.items()}, "offsets": ctx["offsets"],
            "names_beyond_client": extra, "preparation": preparation(engines, numbers), "align_mode": align,
            "server_measures": server_measures(reqs)}


def slow_list(reqs, kind, slo):
    """The 1% slowest by TTFT or TPOT, the shares of the time in the list, the median request, the requests over the
    limit, the margin and the bound (section 5)."""
    key, lines_key = ("ttft_s", "lines") if kind == "ttft" else ("tpot_s", "tpot_lines")
    values = [(r[key], r["i"]) for r in reqs if r[key] is not None]
    size = (len(values) + 99) // 100
    ranked = sorted(values, key=lambda v: (-v[0], v[1]))
    chosen = [i for _, i in ranked[:size]]
    with_lines = [reqs[i] for i in chosen if reqs[i][lines_key] is not None]
    sums = {s: 0.0 for s in STAGES + ("unattributed",)}
    bound, margin, window = new_bound(), new_margin(), 0.0
    for r in with_lines:
        st = stages(r[lines_key], kind)
        for s in sums:
            sums[s] += st[s]
        window += sum(st.values())
        for b, v in r["bounds"][kind].items():
            bound[b] += v
        for b, v in r["margins"][kind].items():
            margin[b] += v
    shares = {s: (100.0 * v / window if window > 0 else None) for s, v in sums.items()}
    ordered = sorted(values, key=lambda v: (v[0], v[1]))
    median_i = ordered[(len(ordered) - 1) // 2][1] if ordered else None
    median_shares = None
    if median_i is not None and reqs[median_i][lines_key] is not None:
        st = stages(reqs[median_i][lines_key], kind)
        w = sum(st.values())
        median_shares = {s: (100.0 * v / w if w > 0 else None) for s, v in st.items()}
    limit = slo.get(kind) if slo else None
    may = bound["cpu_may_be_gpu"] + bound["queue_may_be_gpu"]
    gpu_all = sums["batching"] + sums["gpu"]
    out = {"with_value": len(values), "size": size, "indexes": chosen, "with_lines": len(with_lines),
           "measured_windows": sum(1 for r in with_lines if r["rules"][kind] == "measured"),
           "window_ms": window * 1000.0, "shares_pct": shares, "median_request": median_i,
           "median_shares_pct": median_shares, "largest_stage": None, "measured_sentence": None,
           "measured_no_sentence": None, "sentence": None, "no_sentence": None,
           "limit_ms": limit, "over_limit": None if limit is None else sum(
               1 for i in chosen if reqs[i][key] * 1000.0 > limit),
           "margin": None if window <= 0 else {
               "batching_low_pct": 100.0 * margin["batching_low"] / window,
               "batching_high_pct": 100.0 * margin["batching_high"] / window,
               "gpu_low_pct": 100.0 * (gpu_all - margin["batching_high"]) / window,
               "gpu_high_pct": 100.0 * (gpu_all - margin["batching_low"]) / window},
           "bound": {"cpu_bound_intervals": bound["intervals"], "cpu_held_ms": bound["cpu_held"] * 1000.0,
                     "cpu_may_be_gpu_ms": bound["cpu_may_be_gpu"] * 1000.0,
                     "queue_may_be_gpu_ms": bound["queue_may_be_gpu"] * 1000.0,
                     "share_of_windows_pct": 100.0 * may / window if window > 0 else None}}
    if kind == "tpot":
        out["fewer_than_2_output_tokens"] = sum(1 for r in reqs if r["flags"]["no_tpot"])
    if with_lines and window > 0:
        out["largest_stage"] = max(STAGES, key=lambda s: (shares[s], -STAGES.index(s)))
    return out


def list_and_check_reasons(lst, all_checks):
    """The conditions both sentences share: every request of the list has its lines, every
    check holds."""
    reasons = []
    if lst["size"] == 0:
        reasons.append("the list is empty")
    elif lst["with_lines"] < lst["size"]:
        reasons.append("%d of the %d requests of the list have no lines" % (lst["size"] - lst["with_lines"],
                                                                            lst["size"]))
    failing = [c["name"] for c in all_checks if not c["ok"]]
    if failing:
        reasons.append("a check fails (%s)" % ", ".join(failing))
    return reasons


def estimated_sentence(lst, kind, all_checks, copies):
    """The estimated sentence of a list, or the reasons it is not written (point 16): the
    shared conditions, every copy with a fitted step model, and the model's gate when the largest stage is batching or
    gpu."""
    reasons = list_and_check_reasons(lst, all_checks)
    missing = [g for g, cp in sorted(copies.items()) if not cp["model"]["available"]]
    if missing:
        reasons.append("no step model for copy %s" % ", ".join(missing))
    weak = [g for g, cp in sorted(copies.items()) if cp["model"]["available"] and not cp["model"]["serves"]]
    if weak and lst["largest_stage"] in ("batching", "gpu"):
        reasons.append("the largest stage is %s and the step model of copy %s does not serve (%s)" % (
            lst["largest_stage"], ", ".join(weak), "; ".join(copies[g]["model"]["reason"] for g in weak)))
    if lst["largest_stage"] is None and not reasons:
        reasons.append("the list's windows add up to no time")
    if reasons:
        lst["no_sentence"] = reasons
        return
    best = lst["largest_stage"]
    lst["sentence"] = "Among the 1%% slowest requests by %s, an estimated %d%% of the time goes to %s." % (
        kind.upper(), int(math.floor(lst["shares_pct"][best] + DUST)), best)


def distribution_ms(values):
    """n, 50th, 90th, 99th percentiles and max, in ms, of durations in s."""
    v = sorted(values)
    if not v:
        return {"n": 0}
    return {"n": len(v), "p50": percentile(v, 50) * 1e3, "p90": percentile(v, 90) * 1e3,
            "p99": percentile(v, 99) * 1e3, "max": v[-1] * 1e3}


def preparation(engines, numbers):
    """i1 - i0 of the level's requests per copy (the engine's preparation, block hashing included)."""
    out = {}
    for g, eng in sorted(engines.items()):
        adds = [eng["adds"][n] for n in numbers[g]]
        out[g] = distribution_ms([a["i1"] - a["i0"] for a in adds if a["i0"] is not None and a["i1"] is not None])
        out[g]["without_i0_i1"] = sum(1 for a in adds if a["i0"] is None or a["i1"] is None)
    return out


def server_measures(reqs):
    """Information only: the server's own queue time and TTFT against the step lines, over the joined
    requests (ms)."""
    out = {}
    for key in ("queue", "ttft"):
        gaps = sorted(r["server_gaps"][key] for r in reqs if r["flags"]["joined"] and r["server_gaps"]
                      and r["server_gaps"][key] is not None)
        out[key] = {"n": len(gaps)} if not gaps else {
            "n": len(gaps), "p50_ms": percentile(gaps, 50) * 1e3, "p99_ms": percentile(gaps, 99) * 1e3,
            "min_ms": gaps[0] * 1e3, "max_ms": gaps[-1] * 1e3}
    return out


# ---------------------------------------------------------------------------------------- section 8: the step types
def bucket_of(x, buckets):
    for lo, hi, label in buckets:
        if x >= lo and (hi is None or x <= hi):
            return label
    return None


def step_tokens(st):
    """The tokens of a step in all: the plugin's count, else its prefill tokens plus one per decode."""
    return st.tok if st.tok is not None else st.prefill + st.decode


def prefill_bucket(st):
    """Section 8: the prefill bucket of a step: by its prefill tokens, except that a step with prefill tokens and
    more than 8192 tokens in all is in the last bucket, whatever its prefill tokens (no CUDA graph)."""
    if st.prefill and step_tokens(st) > NO_GRAPH_TOKENS:
        return NO_GRAPH_BUCKET
    return bucket_of(st.prefill, PREFILL_BUCKETS)


def cell_record(items):
    """A cell of section 8: n, median and 95th percentile (ms) of its steps' busy, how many had an empty stream at D_k,
    and the same percentiles of fwd over its steps that have fwd."""
    v = sorted(b for b, _, _ in items)
    f = sorted(x for _, _, x in items if x is not None)
    return {"n": len(v), "p50_ms": percentile(v, 50) * 1e3 if v else None,
            "p95_ms": percentile(v, 95) * 1e3 if v else None, "empty_stream": sum(1 for _, e, _ in items if e),
            "n_fwd": len(f), "fwd_p50_ms": percentile(f, 50) * 1e3 if f else None,
            "fwd_p95_ms": percentile(f, 95) * 1e3 if f else None}


def step_types(engines, ranks):
    """Section 8: the busy and fwd times of the level's steps by decode bucket and prefill-token
    bucket."""
    pooled, per_copy = {}, {}
    counts = dict.fromkeys(("steps_of_level", "unknown_entries", "without_g_line", "without_decodes", "in_table",
                            "empty_stream", "without_fwd"), 0)
    for g, eng in sorted(engines.items()):
        mine = per_copy.setdefault(g, {})
        for k in sorted(ranks[g]):
            counts["steps_of_level"] += 1
            st = eng["steps"][k]
            if st.unknown:
                counts["unknown_entries"] += 1
                continue
            if k not in eng["gpu"]:
                counts["without_g_line"] += 1
                continue
            d = bucket_of(st.decode, DECODE_BUCKETS)
            if d is None:
                counts["without_decodes"] += 1
                continue
            busy, _, empty, _ = eng["gpu"][k]
            item = (busy, empty is True, eng["fwd"].get(k))
            for cells in (pooled, mine):
                cells.setdefault((d, prefill_bucket(st)), []).append(item)
            counts["in_table"] += 1
            counts["empty_stream"] += empty is True
            counts["without_fwd"] += k not in eng["fwd"]

    def table(cells):
        rows = []
        for _, _, d in DECODE_BUCKETS:
            row = {"decodes": d, "cells": {p: cell_record(cells.get((d, p), [])) for p in PREFILL_LABELS}}
            row["mixed_all"] = cell_record([x for p in PREFILL_LABELS[1:] for x in cells.get((d, p), [])])
            rows.append(row)
        return rows
    return {"decode_buckets": [d for _, _, d in DECODE_BUCKETS], "prefill_buckets": list(PREFILL_LABELS),
            "counts": counts, "rows": table(pooled), "per_copy": {g: table(c) for g, c in per_copy.items()}}


def answer_references(engines, ranks):
    """Per exact number of answers (decode requests: prompt already read, a token produced in the step), the fwd
    and busy times of the level's steps without prompt reading (no prefill token), both copies together, with fwd;
    {answers: (median fwd, median busy, count)}, a median only with at least 10 steps."""
    groups = {}
    for g, eng in sorted(engines.items()):
        for k in ranks[g]:
            st = eng["steps"][k]
            if st.unknown or st.prefill or not st.decode or k not in eng["fwd"]:
                continue
            groups.setdefault(st.decode, []).append((eng["fwd"][k], eng["gpu"][k][0]))
    out = {}
    for d, v in groups.items():
        fwd, busy = sorted(x for x, _ in v), sorted(y for _, y in v)
        out[d] = (percentile(fwd, 50), percentile(busy, 50), len(v)) if len(v) >= REFERENCE_MIN_STEPS else \
            (None, None, len(v))
    return out


def list_steps(reqs, kind, lst, engines, refs):
    """Section 8: for each request of a 1% list, its own steps of the judged time (k1..kf for TTFT, kf+1..kl
    for TPOT), the mixed ones (holding a prefill chunk of another request), and among them those that count (fwd, at
    least one answer, a reference); for the list, the numbers of the measured sentence: n of m, and x, the median of
    the ratios fwd / reference over the list's distinct mixed steps that count; the same ratios with busy beside."""
    rows, chosen, apart = [], {}, {}
    for i in lst["indexes"]:
        r = reqs[i]
        steps = r.get("steps") if r["flags"]["joined"] else None
        if not steps or steps["kf"] is None:
            rows.append({"i": i, "copy": r["copy"], "steps": None})
            continue
        eng = engines[r["copy"]]
        occ = eng["entries"][r["number"]]
        own = own_prefill(occ)
        lo, hi = (steps["k1"], steps["kf"]) if kind == "ttft" else (steps["kf"] + 1, steps["kl"])
        ks = [o[0] for o in occ if lo <= o[0] <= hi]
        row = dict.fromkeys(("without_g_line", "mixed", "counted", "without_fwd", "without_answer",
                             "without_reference", "unknown"), 0)
        row.update({"i": i, "copy": r["copy"], "steps": len(ks)})
        ratios = []
        for k in ks:
            st = eng["steps"].get(k)
            row["without_g_line"] += k not in eng["gpu"]
            if st is None or st.unknown:
                row["unknown"] += 1
                continue
            if st.prefill - own[k] <= 0:  # no prefill chunk of another request in the step
                continue
            row["mixed"] += 1
            why = "without_fwd" if k not in eng["fwd"] else "without_answer" if not st.decode else \
                "without_reference" if refs.get(st.decode, (None,))[0] is None else None
            if why:
                row[why] += 1
                apart[(r["copy"], k)] = why
                continue
            row["counted"] += 1
            ref_fwd, ref_busy, _ = refs[st.decode]
            ratio = (eng["fwd"][k] / ref_fwd, eng["gpu"][k][0] / ref_busy)
            ratios.append(ratio)
            chosen[(r["copy"], k)] = ratio
        row["median_ratio_fwd"] = percentile(sorted(x for x, _ in ratios), 50) if ratios else None
        row["median_ratio_busy"] = percentile(sorted(y for _, y in ratios), 50) if ratios else None
        rows.append(row)
    done = [x for x in rows if x["steps"] is not None]
    fwd = sorted(x for x, _ in chosen.values())
    busy = sorted(y for _, y in chosen.values())
    x = percentile(fwd, 50) if fwd else None
    totals = {"m": len(lst["indexes"]), "n": sum(1 for row in done if row["mixed"]),
              "requests_with_steps": len(done), "steps": sum(row["steps"] for row in done),
              "mixed": sum(row["mixed"] for row in done), "distinct_mixed_counted": len(chosen),
              "distinct_mixed_apart": {w: sum(1 for v in apart.values() if v == w)
                                       for w in ("without_fwd", "without_answer", "without_reference")},
              "x": x, "x_rounded_down": None if x is None else tenth_down(x),
              "x_busy": percentile(busy, 50) if busy else None}
    return {"rows": rows, "totals": totals}


def tenth_down(x):
    """The measured sentence's x: rounded down to one decimal, after adding 1e-9 (float dust)."""
    return math.floor(x * 10 + 1e-9) / 10


def measured_sentence(lst, kind, all_checks):
    """The measured sentence of a list, or the reasons it is not written: the list complete and every check
    holding (not the step model), and at least one step that counts (point 38)."""
    tot = lst["steps"]["totals"]
    reasons = list_and_check_reasons(lst, all_checks)
    if tot["x"] is None:
        reasons.append("no mixed step of the list with fwd, an answer and a reference")
    if reasons:
        lst["measured_no_sentence"] = reasons
        return
    lst["measured_sentence"] = (
        "Among the 1%% slowest requests by %s, %d of %d shared at least one step with the reading of another request's "
        "prompt; on the GPU, such mixed steps lasted %.1f times as long as steps without prompt reading that held the "
        "same number of answers (median)." % (kind.upper(), tot["n"], tot["m"], tot["x_rounded_down"]))


# -------------------------------------------------------------------------------------------- section 9: the events
def level_runs(eng, level):
    """Section 9 (d): the runs of steps of the level that follow one another (k, k + 1, ...), each with its "g" line and
    a non-null idle."""
    runs, cur = [], []
    for k in level:
        ok = k in eng["gpu"] and eng["gpu"][k][1] is not None
        if ok and cur and k == cur[-1] + 1:
            cur.append(k)
            continue
        if cur:
            runs.append(cur)
        cur = [k] if ok else []
    return runs + ([cur] if cur else [])


def waited(st):
    return st is not None and st.w0 is not None and st.w1 is not None and gpu_bound(st)


def copy_events(eng, ranks):
    """Section 9's numbers for one copy over its steps of the level, (a) to (g)."""
    level = sorted(ranks)
    lset = set(level)
    with_g = [k for k in level if k in eng["gpu"]]
    over, kinds = [], {"waited": [0, 0], "empty": [0, 0]}
    for k in with_g:
        busy, idle, empty, seen = eng["gpu"][k]
        st = eng["steps"][k]
        if st.e0 is None or busy > seen - st.e0:  # (b)
            over.append(k)
        if idle is None or k - 1 not in lset or k - 1 not in eng["gpu"]:  # (c): a pair is two steps of the level
            continue
        prev, before = eng["steps"][k - 1], eng["gpu"][k - 1]
        if waited(st) and waited(prev):
            kinds["waited"][0] += 1
            kinds["waited"][1] += abs((st.w1 - prev.w1) - (idle + busy)) < COHERENCE_TOL_S
        if empty is True and before[2] is True and st.e0 is not None and prev.e0 is not None:
            kinds["empty"][0] += 1
            kinds["empty"][1] += abs((st.e0 - prev.e0) - (before[0] + idle)) < COHERENCE_TOL_S
    s_sum = t_sum = 0.0
    for run in level_runs(eng, level):  # (d)
        anchors = [k for k in run if waited(eng["steps"][k])]
        if len(anchors) < 2:
            continue
        i, j = anchors[0], anchors[-1]
        s_sum += sum(eng["gpu"][k][1] + eng["gpu"][k][0] for k in run if i < k <= j)
        t_sum += eng["steps"][j].w1 - eng["steps"][i].w1
    with_fwd = [k for k in with_g if k in eng["fwd"]]
    pairs = {kind: {"pairs": n, "within_1ms": close, "within_share": close / n if n else None,
                    "enough": n >= PAIRS_MIN, "holds": n < PAIRS_MIN or close / n >= COHERENCE_MIN_SHARE}
             for kind, (n, close) in kinds.items()}
    return {"steps_of_level": len(level), "with_g_line": len(with_g),
            "share": len(with_g) / len(level) if level else None, "busy_outside_e0_seen": over, "pairs": pairs,
            "drift_s_ms": s_sum * 1e3, "drift_t_ms": t_sum * 1e3,
            "drift": (s_sum - t_sum) / t_sum if t_sum >= DRIFT_MIN_T_S else None,
            "g_lines": len(with_g), "with_fwd": len(with_fwd),
            "fwd_share": len(with_fwd) / len(with_g) if with_g else None,
            "fwd_outside_0_busy": [k for k in with_fwd if not 0 <= eng["fwd"][k] <= eng["gpu"][k][0]],
            "err_lines": [k for k in with_g if k in eng["g_err"]],
            "idle_below_0": [k for k in with_g if eng["gpu"][k][1] is not None and eng["gpu"][k][1] < 0]}


def check(name, ok, count, required, detail=None):
    return {"name": name, "ok": bool(ok), "count": count, "required": required, "detail": detail or {}}


def pairs_text(x):
    return ", ".join("%s pairs %s" % (kind, "%d/%d within 1 ms" % (p["within_1ms"], p["pairs"]) if p["enough"] else
                                      "not enough pairs (%d)" % p["pairs"]) for kind, p in x["pairs"].items())


def drift_text(x):
    if x["drift"] is None:
        return "S %.3f ms, T %.3f ms: not enough waited steps (T under 30 s; not a failure)" % (
            x["drift_s_ms"], x["drift_t_ms"])
    return "S %.3f ms, T %.3f ms: drift %+.4f%%" % (x["drift_s_ms"], x["drift_t_ms"], 100.0 * x["drift"])


def event_checks(engines, ranks, copies):
    """Section 9: the checks (a) to (g), per copy with steps of the
    level."""
    rows = {g: copy_events(eng, ranks[g]) for g, eng in sorted(engines.items()) if ranks[g]}
    detail = {g: dict(x, busy_outside_e0_seen=x["busy_outside_e0_seen"][:20],
                      steps_busy_outside_e0_seen=len(x["busy_outside_e0_seen"]),
                      fwd_outside_0_busy=x["fwd_outside_0_busy"][:20], lines_fwd_outside=len(x["fwd_outside_0_busy"]),
                      err_lines=x["err_lines"][:20], lines_with_err=len(x["err_lines"]),
                      idle_below_0=x["idle_below_0"][:20], lines_idle_below_0=len(x["idle_below_0"]))
              for g, x in rows.items()}

    def each(fn):
        return bool(rows) and all(fn(x) for x in rows.values())

    def per_copy(fn):
        return "; ".join("copy %s: %s" % (g, fn(x)) for g, x in rows.items()) or "no copy with steps of the level"
    return [
        check("events_presence", each(lambda x: x["share"] >= EVENTS_MIN_SHARE), per_copy(
            lambda x: "%d/%d steps with a g line (%.2f%%)" % (x["with_g_line"], x["steps_of_level"],
                                                               100.0 * x["share"])),
            "(a) >= 99% of each copy's steps of the level have their g line", {"copies": detail}),
        check("events_busy", each(lambda x: not x["busy_outside_e0_seen"]), per_copy(
            lambda x: "%d busy above seen - e0" % len(x["busy_outside_e0_seen"])),
            "(b) busy_k <= seen_k - e0_k on every step", {"copies": detail}),
        check("events_pairs", each(lambda x: all(p["holds"] for p in x["pairs"].values())), per_copy(pairs_text),
            "(c) >= 95% within 1 ms for each kind of pairs (both waits waited; the stream empty at both records) "
            "with at least 100 (otherwise: not enough pairs, not a failure)", {"copies": detail}),
        check("events_drift", each(lambda x: x["drift"] is None or abs(x["drift"]) < DRIFT_MAX), per_copy(drift_text),
            "(d) |S - T| < 0.1% of T, T >= 30 s (otherwise: not enough waited steps, not a failure)",
            {"copies": detail}),
        check("events_fwd", each(lambda x: x["fwd_share"] is not None and x["fwd_share"] >= EVENTS_MIN_SHARE
                                 and not x["fwd_outside_0_busy"]), per_copy(
            lambda x: "%d/%d g lines with fwd (%s%%), %d with fwd outside [0, busy]" % (
                x["with_fwd"], x["g_lines"], "n/a" if x["fwd_share"] is None else "%.2f" % (100.0 * x["fwd_share"]),
                len(x["fwd_outside_0_busy"]))),
            "(e) >= 99% of the level's g lines with fwd, and 0 <= fwd <= busy on each", {"copies": detail}),
        check("events_err", each(lambda x: not x["err_lines"]), per_copy(
            lambda x: "%d g lines with err" % len(x["err_lines"])), "(f) no g line of the level with err",
            {"copies": detail}),
        check("events_idle", each(lambda x: not x["idle_below_0"]), per_copy(
            lambda x: "%d g lines with idle below 0" % len(x["idle_below_0"])),
            "(g) idle >= 0 on every g line of the level that has one", {"copies": detail})]


def chain_lengths(eng, cp):
    """For each placed step, the number of chained placements since its anchor and the time since the anchor's
    start (s); a step placed at e0 starts a chain."""
    out = {}
    for k in sorted(cp["placed"]):
        if cp["how"][k] == "anchored":
            out[k] = (0, cp["placed"][k][0])
        else:
            j = eng["prev_sampled"].get(k)
            n, start = out.get(j, (0, cp["placed"][k][0]))
            out[k] = (n + 1, start)
    return out


def launch_state(eng, k, empty):
    """The state of step k at its launch: the GPU was the bottleneck (the step launched before the previous result,
    after a wait that waited: exact_duration); else the stream was empty at D_k; else another state."""
    if exact_duration(eng, k):
        return LAUNCH_STATES[0]
    return LAUNCH_STATES[1] if empty is True else LAUNCH_STATES[2]


def event_controls(engines, ranks, copies, reqs):
    """Section 9's information: per copy, the steps placed or not, idle_k where the step was launched
    before the previous result and the previous interval waited (about 0), the placed periods outside [e0_k, seen_k],
    R_k minus the placed end at the steps whose wait waited and the longest chain placed without an anchor, and
    busy - fwd by the state of the step at its launch (launch_state), with its share of fwd; per level,
    the windows measured or under the interval rule."""
    out = {}
    for g, eng in sorted(engines.items()):
        cp, level = copies[g], sorted(ranks[g])
        idles, gaps, prep = [], [], {state: [] for state in LAUNCH_STATES}
        outside = 0
        chains = chain_lengths(eng, cp)
        for k in level:
            if k not in eng["gpu"]:
                continue
            busy, idle, empty, seen = eng["gpu"][k]
            st, prev = eng["steps"][k], eng["steps"].get(k - 1)
            if idle is not None and eng["prev_sampled"].get(k) == k - 1 and waited(prev) \
                    and st.e0 is not None and st.e0 <= prev.w1:
                idles.append(idle)
            if k in cp["placed"]:
                a, b = cp["placed"][k]
                outside += a < st.e0 - PLACED_SLACK_S or b > seen + PLACED_SLACK_S
                if waited(st):
                    gaps.append(st.w1 - b)
            if k in eng["fwd"] and st.e0 is not None:
                prep[launch_state(eng, k, empty)].append((busy - eng["fwd"][k], eng["fwd"][k]))
        idles.sort()
        gaps.sort()
        placed_level = [chains[k] + (cp["placed"][k][1],) for k in level if k in chains]
        out[g] = {"cuda_events_header": (eng["header"] or {}).get("cuda_events") if isinstance(eng["header"], dict)
                  else None, "steps_of_level": len(level),
                  "with_g_line": sum(1 for k in level if k in eng["gpu"]),
                  "without_g_line": sum(1 for k in level if k not in eng["gpu"]),
                  "placed_anchored": sum(1 for k in level if cp["how"].get(k) == "anchored"),
                  "placed_chained": sum(1 for k in level if cp["how"].get(k) == "chained"),
                  "with_g_line_not_placed": sum(1 for k in level if k in eng["gpu"] and k not in cp["placed"]),
                  "with_g_line_without_fwd": sum(1 for k in level if k in eng["gpu"] and k not in cp["fwd"]),
                  "idle_after_waited": {"n": len(idles), "max_ms": idles[-1] * 1e3 if idles else None,
                                        "at_or_above_wait_min": sum(1 for x in idles if x >= WAIT_MIN_S)},
                  "placed_outside_e0_seen": outside,
                  "r_minus_placed_end_ms": dict(spread_ms(gaps), beyond_0_5_ms=sum(1 for x in gaps if abs(x) > 0.0005)),
                  "longest_chain": {"steps": max((n for n, _, _ in placed_level), default=0),
                                    "s": max((end - start for _, start, end in placed_level), default=0.0)},
                  "busy_minus_fwd_ms": {state: dict(spread_ms([x for x, _ in v]), share_of_fwd=(
                      sum(x for x, _ in v) / sum(f for _, f in v) if sum(f for _, f in v) > 0 else None))
                      for state, v in prep.items()},
                  "duplicate_g_lines": len(eng["duplicate_g"]),
                  "g_lines_without_step": sum(1 for k in eng["gpu"] if k not in eng["steps"]),
                  "plugin_event_errors": eng["event_errors"]}
    windows = {}
    for kind in ("ttft", "tpot"):
        rules = [r["rules"][kind] for r in reqs if r["rules"] and r["rules"][kind]]
        windows[kind] = {"measured": rules.count("measured"), "interval": rules.count("interval")}
    return {"copies": out, "windows": windows}


def spread_ms(values):
    """n, min, 50th, 90th, 99th percentiles and max, in ms, of times in s (information)."""
    v = sorted(values)
    if not v:
        return {"n": 0}
    return {"n": len(v), "min": v[0] * 1e3, "p50": percentile(v, 50) * 1e3, "p90": percentile(v, 90) * 1e3,
            "p99": percentile(v, 99) * 1e3, "max": v[-1] * 1e3}


# -------------------------------------------------------------------------------------------------- the align mode
def prefill_runs(occ):
    """Section 7: a request's prefill chunks, in runs each starting where the previous chunk ended."""
    runs = []
    for o in occ:
        _, s, before, prompt, _ = o
        if None in (s, before, prompt) or before >= prompt:
            continue
        last = runs[-1][-1] if runs else None
        if last is not None and last[2] + last[1] == before and last[3] == prompt:
            runs[-1].append(o)
        else:
            runs.append([o])
    return runs


def unused(eng, k, budget):
    """B - tok of step k, or None."""
    st = eng["steps"].get(k)
    return None if st is None or st.tok is None else budget - st.tok


def taken_back_steps(eng):
    """The steps where a request the scheduler took back (its tokens computed again later) was waiting."""
    out = set()
    for occ in eng["entries"].values():
        for a, b in zip(occ, occ[1:]):
            if None not in (a[1], a[2], b[2]) and b[2] < a[2] + a[1]:
                out.update(range(a[0] + 1, b[0]))
    return out


def held_at_admission(eng, bs, budget):
    """Section 7 (a): {number: {k: unused budget}} of the steps where the align mode held back the head of the waiting
    queue, and the steps with 1 to bs - 1 unused tokens and a request waiting that the rule cannot attribute."""
    started = {n: occ[0] for n, occ in eng["entries"].items() if occ}
    order = sorted((a["t"], n) for n, a in eng["adds"].items() if a["t"] is not None and n in started)
    taken_back, waiting, j, held, unexplained = taken_back_steps(eng), [], 0, {}, set()
    for k in sorted(eng["steps"]):
        st = eng["steps"][k]
        if st.s0 is None or st.tok is None:
            continue
        while j < len(order) and order[j][0] < st.s0:
            heapq.heappush(waiting, order[j][1])
            j += 1
        while waiting and started[waiting[0]][0] <= k:
            heapq.heappop(waiting)
        spare = budget - st.tok
        if not 0 < spare < bs or not (waiting or k in taken_back):
            continue
        first = started[waiting[0]] if waiting else None
        if k in taken_back or first is None or None in (first[2], first[3]) or first[3] - first[2] <= spare:
            unexplained.add(k)
            continue
        held.setdefault(waiting[0], {})[k] = spare
    return held, unexplained


def measure_run(eng, run, held, bs, budget, align, acc):
    """Section 7 on one run, with the steps that held it back before its first chunk: its chunks, shortened chunks,
    held-back steps, tokens not taken, extra steps; returns whether the align mode shortened or held it back."""
    prompt, target = run[0][3], run[-1][2] + run[-1][1]
    by_k = {o[0]: o for o in run}
    pos_cf, pos, end_k, hit = run[0][2], run[0][2], None, False
    for k in range(min([run[0][0]] + list(held)), run[-1][0] + 1):
        o, allowance = by_k.get(k), 0
        if o is not None:
            _, s, before, _, used = o
            room = min(prompt - before, budget - used)
            short = s < room and before + s < prompt
            aligned = short and align and (before + s) % bs == 0
            acc["prefill_chunks"] += 1
            if aligned:
                acc["shortened_chunks"] += 1
                acc["tokens_not_taken"] += room - s
            elif short:
                acc["cut_short_by_another_limit"] += 1
            allowance, pos, hit = (s if short and not aligned else budget - used), before + s, hit or aligned
        else:
            spare = held.get(k) if k < run[0][0] else unused(eng, k, budget)
            if align and spare is not None and 0 < spare < bs and target - pos > spare:
                acc["held_back_steps"] += 1
                acc["tokens_not_taken"] += spare
                allowance, hit = spare, True
        if end_k is None:
            pos_cf += min(max(allowance, 0), target - pos_cf)
            end_k = k if pos_cf >= target else None
    acc["extra_steps"] += run[-1][0] - (end_k if end_k is not None else run[-1][0])
    return hit


def align_copy(eng, numbers, ranks, slow_numbers):
    """Section 7 for one copy and level: the chunks the align mode shortens or holds back, and schedule()'s time."""
    head = eng["header"] if isinstance(eng["header"], dict) else {}
    bs, budget, mode = whole(head.get("block_size")), whole(head.get("max_num_batched_tokens")), head.get(
        "mamba_cache_mode")
    times = [eng["steps"][k].s1 - eng["steps"][k].s0 for k in ranks
             if eng["steps"][k].s0 is not None and eng["steps"][k].s1 is not None]
    out = {"block_size": bs, "mamba_block_size": head.get("mamba_block_size"), "max_num_batched_tokens": budget,
           "mamba_cache_mode": mode, "enable_prefix_caching": head.get("enable_prefix_caching"),
           "schedule_ms": dict(distribution_ms(times), total=sum(times) * 1e3)}
    if bs is None or budget is None or bs <= 0:
        out["unknown"] = "the engine header lacks block_size or max_num_batched_tokens"
        return out
    align = mode == "align"
    held, unexplained = held_at_admission(eng, bs, budget) if align else ({}, set())
    acc = dict.fromkeys(ALIGN_KEYS, 0)
    acc.update({"requests_affected": 0, "affected_in_slowest_ttft": 0, "unexplained_steps": len(unexplained & ranks)})
    per_request = {}
    for n in sorted(numbers):
        mine, hit = dict.fromkeys(ALIGN_KEYS, 0), False
        for j, run in enumerate(prefill_runs(eng["entries"].get(n, []))):
            hit = measure_run(eng, run, held.get(n, {}) if j == 0 else {}, bs, budget, align, mine) or hit
        for key in ALIGN_KEYS:
            acc[key] += mine[key]
        if hit:
            acc["requests_affected"] += 1
            acc["affected_in_slowest_ttft"] += n in slow_numbers
            per_request[n] = {k: mine[k] for k in ALIGN_KEYS[1:5]}
    out.update(acc)
    out["per_request"] = per_request
    return out


# -------------------------------------------------------------------------------------------------------- the checks
def level_checks(level, client, reqs, ctx, apis, f_of):
    total = level["num_prompts"]
    completed = [r for r in reqs if r["completed"]]
    joined = [r for r in completed if r["flags"]["joined"]]
    stated = client.get("completed")
    problems = {}
    for r in completed:
        if not r["flags"]["joined"]:
            problems[r["flags"]["join_problem"]] = problems.get(r["flags"]["join_problem"], 0) + 1
    count_ok = stated is None or stated == len(completed)
    out = [check("joined", len(joined) == len(completed) and count_ok,
                 "%d/%d completed requests joined" % (len(joined), len(completed)), "100% of the completed requests",
                 {"not_joined": problems, "completed_by_errors": len(completed), "client_completed": stated,
                  "requests_in_level": total, "requests_in_client_file": ctx["n_client"],
                  "not_in_client_file": max(0, total - ctx["n_client"]),
                  "first_not_joined": [r["i"] for r in completed if not r["flags"]["joined"]][:20]})]
    bad = [r for r in joined if r["flags"]["order_violations"]]
    per = {}
    for r in bad:
        for v in r["flags"]["order_violations"]:
            per[v] = per.get(v, 0) + 1
    out.append(check("order", not bad, "%d joined requests with a time out of order" % len(bad), "0",
                     {"per_inequality": per, "first": [r["i"] for r in bad][:20]}))
    out.append(continuity_check(joined))
    present = sum(1 for r in reqs if r["flags"]["server_queue_time"])
    share = present / total if total else 0.0
    out.append(check("server_queue_times", total > 0 and share >= QUEUE_TIMES_MIN_SHARE,
                     "%d/%d requests (%.2f%%)" % (present, total, 100.0 * share), ">= 99% of the requests"))
    out.append(clock_check(ctx["offsets"], apis, f_of))
    out.append(steps_check(joined, ctx["engines"]))
    return out


def continuity_check(joined):
    """The entries of each joined request without preemption follow on exactly (point 35)."""
    checked = [r for r in joined if r["flags"]["continuity"] is not None]
    bad = [r for r in checked if r["flags"]["continuity"]]
    per = {}
    for r in bad:
        for v in r["flags"]["continuity"]:
            v = v.split(" (step")[0]
            per[v] = per.get(v, 0) + 1
    return check("continuity", not bad, "%d of %d checked requests break the continuity of their entries (%d not "
                 "checked: preempted or pre unknown)" % (len(bad), len(checked), len(joined) - len(checked)), "0",
                 {"per_equality": per, "first": [r["i"] for r in bad][:20]})


def clock_check(offsets, apis, f_of):
    holders = {api["file"] for items in f_of.values() for api, _ in items}
    bad, rows = [], {}
    for api in apis:
        off = offsets.get(api["file"])
        rows[api["file"]] = None if off is None else {"spread_ms": off["spread_s"] * 1000.0, "lines": off["lines"]}
        if off is None and api["file"] in holders:
            bad.append("%s: no clock line in the level's window" % api["file"])
        elif off is not None and off["spread_s"] >= OFFSET_SPREAD_MAX_S:
            bad.append("%s: spread %.3f ms" % (api["file"], off["spread_s"] * 1000.0))
    spreads = [v["spread_ms"] for v in rows.values() if v]
    return check("clock_offsets", not bad, "largest spread %s over %d API processes with clock lines in the window"
                 % ("%.3f ms" % max(spreads) if spreads else "n/a", len(spreads)), "< 5 ms per process",
                 {"processes": rows, "failures": bad})


def steps_check(joined, engines):
    gaps = [r for r in joined if r["flags"]["step_gaps"]]
    times = [r for r in joined if r["flags"]["steps_missing_times"]]
    dups = [r for r in joined if r["flags"]["duplicate_steps"]]
    other = [r for r in joined if r["flags"]["step_problem"]]
    all_steps = sum(len(e["steps"]) for e in engines.values())
    no_wait = sum(1 for e in engines.values() for st in e["steps"].values() if st.w0 is None or st.w1 is None)
    detail = {"requests_with_gaps": len(gaps), "requests_needing_missing_times": len(times),
              "requests_on_duplicate_steps": len(dups), "requests_without_steps_or_prefill_end": len(other),
              "gaps_first": [[r["i"], r["copy"], r["flags"]["step_gaps"][:10]] for r in gaps][:20],
              "steps_without_w0_or_w1": no_wait, "steps": all_steps}
    if no_wait:
        detail["note"] = ("%d of %d step lines have no w0/w1: the wait for the step's result was not recorded, so R_k "
                          "is unknown for them" % (no_wait, all_steps))
    bad = len(gaps) + len(times) + len(dups) + len(other)
    return check("steps", bad == 0, "%d joined requests with a gap in k, a missing time or a missing step" % bad,
                 "0", detail)


# ------------------------------------------------------------------------------------------------------- the outputs
def ms(x):
    return None if x is None else round(x * 1000.0, 6)


def ms_dict(d):
    return None if d is None else {k: ms(v) for k, v in d.items()}


def bound_record(b):
    if b is None:
        return None
    return {"cpu_bound_intervals": b["intervals"], "cpu_held_ms": ms(b["cpu_held"]),
            "cpu_may_be_gpu_ms": ms(b["cpu_may_be_gpu"]), "queue_may_be_gpu_ms": ms(b["queue_may_be_gpu"])}


def request_record(r):
    out = {"i": r["i"], "copy": r["copy"], "completed": r["completed"], "ttft_ms": ms(r["ttft_s"]),
           "tpot_ms": ms(r["tpot_s"]), "output_len": r["output_len"], "steps": r.get("steps"), "rules": r["rules"],
           "ttft_lines_ms": ms_dict(r["lines"]), "ttft_stages_ms": ms_dict(stages(r["lines"], "ttft")),
           "tpot_lines_ms": ms_dict(r["tpot_lines"]), "tpot_stages_ms": ms_dict(stages(r["tpot_lines"], "tpot")),
           "prep_ms": ms(r["prep_s"]), "loop_wait_ms": ms(r["loop_wait_s"]),
           "bound_ms": None if r["bounds"] is None else {k: bound_record(v) for k, v in r["bounds"].items()},
           "margin_ms": None if r["margins"] is None else {k: ms_dict(v) for k, v in r["margins"].items()},
           "server_gaps_ms": ms_dict(r["server_gaps"]), "align_mode": r.get("align_mode"), "flags": r["flags"],
           "server": r["server"]}
    if "copies_at_send" in r:
        out["copies_at_send"] = r["copies_at_send"]
    return out


def model_record(m):
    if not m["available"]:
        return dict(m)
    return {"available": True, "serves": m["serves"], "reason": m.get("reason"), "a_ms": m["a"] * 1000.0,
            "b_ms_per_prefill_token": m["b"] * 1000.0, "se_b_ms_per_prefill_token": m["se_b"] * 1000.0,
            "rel_se_b": m["rel_se_b"], "c_ms_per_decode_request": m["c"] * 1000.0, "r2": m["r2"],
            "steps_of_level": m["steps_of_level"], "intervals": m["intervals"],
            "gpu_bound_intervals": m["gpu_bound_intervals"], "fitted_intervals": m["fitted_intervals"],
            "residual_ms": {"p5": ms(m["residual_p5"]), "p50": ms(m["residual_p50"]), "p95": ms(m["residual_p95"])}}


def references_record(refs):
    """The references of the measured sentence (point 38), per exact number of answers: the median fwd and busy
    (ms) of the level's steps without prompt reading that hold that many answers and have fwd, both copies together,
    and their number; no median under REFERENCE_MIN_STEPS steps."""
    return [{"answers": d, "steps": n, "fwd_p50_ms": None if f is None else f * 1e3,
             "busy_p50_ms": None if b is None else b * 1e3} for d, (f, b, n) in sorted(refs.items())]


def finite(x):
    """The same structure with every non-finite float replaced by None (strict JSON)."""
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [finite(v) for v in x]
    return x


def json_document(res, block):
    lv = res["level"]
    checks = res["checks"] + res["event_checks"]
    return finite({"written_by": "analyze_tail.py", "spec": "ANALYSIS_SPEC.md", "program_md5": block["md5"],
                   "block_folder": block["name"], "level": lv["name"], "kind": lv.get("kind"),
                   "constants": {"wait_min_ms": WAIT_MIN_S * 1000, "order_slack_ms": ORDER_SLACK_S * 1000,
                                 "offset_spread_max_ms": OFFSET_SPREAD_MAX_S * 1000,
                                 "queue_times_min_share": QUEUE_TIMES_MIN_SHARE,
                                 "model_min_intervals": MODEL_MIN_INTERVALS, "model_min_r2": MODEL_MIN_R2,
                                 "model_max_rel_se_b": MODEL_MAX_REL_SE_B, "margin_standard_errors": MARGIN_SE,
                                 "events_min_share": EVENTS_MIN_SHARE, "coherence_tol_ms": COHERENCE_TOL_S * 1000,
                                 "coherence_min_share": COHERENCE_MIN_SHARE, "pairs_min": PAIRS_MIN,
                                 "drift_max": DRIFT_MAX, "drift_min_t_s": DRIFT_MIN_T_S,
                                 "reference_min_steps": REFERENCE_MIN_STEPS,
                                 "decode_buckets": [d for _, _, d in DECODE_BUCKETS],
                                 "prefill_buckets": list(PREFILL_LABELS), "no_graph_tokens": NO_GRAPH_TOKENS},
                   "checks": res["checks"], "event_checks": res["event_checks"],
                   "all_checks_hold": all(c["ok"] for c in checks), "gpu_events": res["gpu_events"],
                   "step_types": res["step_types"], "answer_references": references_record(res["answer_references"]),
                   "lists": res["lists"],
                   "step_models": {g: model_record(m) for g, m in res["models"].items()},
                   "preparation_ms": res["preparation"], "align_mode": res["align_mode"],
                   "server_measures": res["server_measures"],
                   "api_offsets": {f: (None if o is None else {"offset_s": o["offset_s"], "spread_ms": o["spread_s"]
                                                                * 1000.0, "lines": o["lines"]})
                                   for f, o in res["offsets"].items()},
                   "names_beyond_client_file": res["names_beyond_client"], "inputs": block["inputs"],
                   "requests": [request_record(r) for r in res["requests"]]})


def pct(x):
    """A share in %, rounded down to the tenth like the estimated sentence's integer; |x| < 1e-9 shows as 0.0."""
    if x is None:
        return "n/a"
    x = 0.0 if abs(x) < DUST else x
    return "%.1f" % (math.floor((x + DUST) * 10) / 10)


def fmt(x, spec="%.3f"):
    """A number for the md; a value that rounds to zero is written without a sign (never -0.000)."""
    if x is None:
        return "n/a"
    text = spec % x
    return spec % 0.0 if float(text) == 0 else text


def md_cells(ty, key, n_key):
    """The rows of one of section 8's tables: median / 95th percentile in ms (number of steps)."""
    out = []
    for row in ty["rows"]:
        cells = [row["cells"][p] for p in ty["prefill_buckets"]] + [row["mixed_all"]]
        out.append("| %s | %s |" % (row["decodes"], " | ".join(
            "-" if not c[n_key] else "%s / %s (%d)" % (fmt(c[key + "p50_ms"]), fmt(c[key + "p95_ms"]), c[n_key])
            for c in cells)))
    return out


def md_types(res):
    """Section 8: the measured tables by step type, the steps of the slowest requests, and the measured sentences."""
    ty = res["step_types"]
    n = ty["counts"]
    mixed = ty["prefill_buckets"][1:]
    head = ["| decodes | decode only (0 prefill tokens) | %s | mixed, all |" % " | ".join("mixed, " + p for p in mixed),
            "|---|---|%s---|" % ("---|" * len(mixed))]
    out = ["## Measured: the GPU time of the steps by type (ANALYSIS_SPEC.md, section 8: the main result)",
           "", "busy: the time a step occupied the compute stream, from D_k (recorded at the start of execute_model) "
           "to F_k (when sample_tokens returns), on the GPU's clock: its kernels, and every gap where the stream "
           "waited for the CPU inside the step: those of fwd (below), and those where it waited for the CPU's "
           "preparation of the step inside execute_model (all of it when the stream was empty at D_k, part of it when "
           "the previous step ended before that preparation did); not the kernels' time alone. Each cell: median / "
           "95th percentile in ms (number of steps), over the level's steps of both copies.",
           ""] + head + \
        md_cells(ty, "", "n") + [
        "", "fwd: from P_k (the forward's start, where vLLM calls forward_start) to F_k (when sample_tokens returns): "
            "the forward, the sampling and the bookkeeping kernels vLLM launches after it, with the gaps where the GPU "
            "waited for the CPU between P_k and F_k, but without the preparation before the forward; over the "
            "steps that have it:", ""] + head + \
        md_cells(ty, "fwd_", "n_fwd") + [
        "", "Not counted: %d steps without a \"g\" line, %d with an entry the plugin could not fill, %d without "
            "decodes (prefill only). %d of the %d steps in the tables had an empty stream at D_k: their busy holds "
            "all of the CPU's preparation of the step; %d have no fwd." % (
                n["without_g_line"], n["unknown_entries"], n["without_decodes"], n["empty_stream"], n["in_table"],
                n["without_fwd"]), ""]
    sentences = []
    for kind, label in (("ttft", "TTFT"), ("tpot", "TPOT")):
        lst = res["lists"][kind]
        tot = lst["steps"]["totals"]
        out += ["### The steps of the 1%% slowest requests by %s (measured)" % label, "",
                "Own steps of the judged time (%s); a mixed step holds a prefill chunk of another request; it counts "
                "when it has fwd, at least one answer, and a reference: the median fwd of the level's steps without "
                "prompt reading holding exactly as many answers, both copies, at least 10 of them. Ratio: its "
                "fwd over that reference; the same with busy beside, never in the sentence." % label, "",
                "| request | copy | steps | without a \"g\" line | mixed | counted | without fwd | without an answer | "
                "without a reference | median ratio, fwd | median ratio, busy |",
                "|---|---|---|---|---|---|---|---|---|---|---|"]
        for x in lst["steps"]["rows"]:
            if x["steps"] is None:
                out.append("| %d | %s | n/a | | | | | | | | |" % (x["i"], x["copy"]))
                continue
            out.append("| %d | %s | %d | %d | %d | %d | %d | %d | %d | %s | %s |" % (
                x["i"], x["copy"], x["steps"], x["without_g_line"], x["mixed"], x["counted"], x["without_fwd"],
                x["without_answer"], x["without_reference"], fmt(x["median_ratio_fwd"], "%.4f"),
                fmt(x["median_ratio_busy"], "%.4f")))
        apart = tot["distinct_mixed_apart"]
        out += ["", "%s list: %d of the %d requests had a mixed step; %d distinct mixed steps counted (apart: %d "
                    "without fwd, %d without an answer, %d without a reference); x, the median of their ratios on fwd, "
                    "%s, rounded down to the tenth: %s; the same ratios on busy (beside, never in the sentence): "
                    "median %s." % (label, tot["n"], tot["m"], tot["distinct_mixed_counted"], apart["without_fwd"],
                             apart["without_answer"], apart["without_reference"], fmt(tot["x"], "%.4f"),
                             fmt(tot["x_rounded_down"], "%.1f"), fmt(tot["x_busy"], "%.4f")), ""]
        sentences.append(lst["measured_sentence"] or "(no measured %s sentence: %s)" % (
            label, "; ".join(lst["measured_no_sentence"])))
    out += ["### The measured sentences", ""] + sentences + [""]
    return out


def md_list_notes(lst, kind, any_serves):
    label = kind.upper()
    if lst["limit_ms"] is None:
        over = "Over the limit: limit unknown (settings.json gives no slo_ms)."
    else:
        over = "Over the limit (a %s above %g ms): %d of the %d requests of the list." % (
            label, lst["limit_ms"], lst["over_limit"], lst["size"])
    rule = ("Windows measured from the GPU events (section 2): %d of the %d with lines; the others follow the interval "
            "rule." % (lst["measured_windows"], lst["with_lines"]))
    m = lst["margin"]
    if m is None:
        margin = "Margin: n/a (no window of the list has its lines)."
    elif not any_serves:
        margin = "Margin: batching is not separated from gpu (no step model serves)."
    else:
        margin = ("Margin (b plus or minus two standard errors, the step model's): batching %s to %s%%, gpu %s to "
                  "%s%%." % (pct(m["batching_low_pct"]), pct(m["batching_high_pct"]), pct(m["gpu_low_pct"]),
                             pct(m["gpu_high_pct"])))
    b = lst["bound"]
    if lst["measured_windows"] == lst["with_lines"]:
        bound = "Bound: none needed, every window with lines is measured."
    else:
        bound = ("Bound, over the windows under the interval rule: CPU-bound intervals: %d; the cpu they hold: "
                 "%s ms; at most %s ms of that cpu and %s ms of queue (%s%% of the list's windows) may be GPU time of "
                 "a step already launched (the GPU starts a launched step as soon as it is free); when that step's own "
                 "interval is CPU-bound, its whole GPU time is already counted there, and the time is then missing "
                 "from cpu, not from gpu. Symmetrically, the gpu of an interval may hold time the GPU spent idle when "
                 "its step started before the interval." % (
                     b["cpu_bound_intervals"], fmt(b["cpu_held_ms"]), fmt(b["cpu_may_be_gpu_ms"]),
                     fmt(b["queue_may_be_gpu_ms"]), fmt(b["share_of_windows_pct"], "%.2f")))
    return ["Shares rounded down to the tenth (the estimated sentence rounds down to the unit). An estimate: "
            "batching comes from the step model's b.", "", over, "", rule, "", margin, "", bound, ""]


def md_lists(res):
    out = []
    weak = [g for g, m in sorted(res["models"].items()) if not m["serves"]]
    any_serves = len(weak) < len(res["models"])
    for kind, label in (("ttft", "TTFT"), ("tpot", "TPOT")):
        lst = res["lists"][kind]
        out += ["## Estimate: the 1%% slowest requests by %s" % label, "",
                "%d requests in the list (the ceiling of 1%% of %d requests with a %s), %d of them with their lines; "
                "median request of the level: %s." % (lst["size"], lst["with_value"], label, lst["with_lines"],
                                                      lst["median_request"])]
        if kind == "tpot":
            out[-1] += " %d completed requests with fewer than 2 output tokens have no TPOT and are not counted." \
                       % lst["fewer_than_2_output_tokens"]
        out += ["", "| stage | share of the time in the list (%) | same share for the median request (%) |",
                "|---|---|---|"]
        med = lst["median_shares_pct"] or {}
        for s in STAGES + ("unattributed",):
            out.append("| %s | %s | %s |" % (s, pct(lst["shares_pct"][s]), pct(med.get(s))))
        out += [""] + md_list_notes(lst, kind, any_serves)
    if weak:
        out += ["The step model does not serve for copy %s (%s): batching is not separated from gpu there, and under "
                "the interval rule the GPU time of a CPU-bound interval whose step has no \"g\" line is in "
                "unattributed." % (", ".join(weak), "; ".join(res["models"][g]["reason"] for g in weak)), ""]
    return out


def md_beside(res):
    """The measures written beside the tables, never in the sentences: preparation and section 7."""
    out = ["## Beside the tables (never in the sentences)", "",
           "The engine's preparation of a request, i1 - i0 (the Request object built in the engine's input thread, "
           "block hashing included; the message is decoded just before i0), over the level's requests:", "",
           "| copy | requests | p50 (ms) | p90 (ms) | p99 (ms) | max (ms) | without i0/i1 |",
           "|---|---|---|---|---|---|---|"]
    for g, d in sorted(res["preparation"].items()):
        out.append("| %s | %d | %s | %s | %s | %s | %d |" % (g, d["n"], fmt(d.get("p50")), fmt(d.get("p90")),
                                                             fmt(d.get("p99")), fmt(d.get("max")), d["without_i0_i1"]))
    out += ["", "The align mode (ANALYSIS_SPEC.md, section 7): the prefill chunks it shortens or holds back, over the "
                "level's requests:", "",
            "| copy | mode | block_size | budget | prefill chunks | shortened | steps holding a request back | tokens "
            "not taken | requests affected (in the TTFT list) | extra steps | cut short by another limit | unexplained "
            "steps |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for g, d in sorted(res["align_mode"].items()):
        if "unknown" in d:
            out.append("| %s | %s | %s | %s | unknown: %s | | | | | | | |" % (
                g, d["mamba_cache_mode"], d["block_size"], d["max_num_batched_tokens"], d["unknown"]))
            continue
        out.append("| %s | %s | %s | %s | %d | %d | %d | %d | %d (%d) | %d | %d | %d |" % (
            g, d["mamba_cache_mode"], d["block_size"], d["max_num_batched_tokens"], d["prefill_chunks"],
            d["shortened_chunks"], d["held_back_steps"], d["tokens_not_taken"], d["requests_affected"],
            d["affected_in_slowest_ttft"], d["extra_steps"], d["cut_short_by_another_limit"], d["unexplained_steps"]))
    out += ["", "schedule()'s time (s1 - s0) over the level's steps:", "",
            "| copy | steps | total (ms) | p50 (ms) | p90 (ms) | p99 (ms) |", "|---|---|---|---|---|---|"]
    for g, d in sorted(res["align_mode"].items()):
        t = d["schedule_ms"]
        out.append("| %s | %d | %s | %s | %s | %s |" % (g, t["n"], fmt(t["total"]), fmt(t.get("p50")),
                                                       fmt(t.get("p90")), fmt(t.get("p99"))))
    return out + [""]


def md_checks(title, checks):
    lines = [title, "", "| check | count | required | result |", "|---|---|---|---|"]
    for c in checks:
        lines.append("| %s | %s | %s | %s |" % (c["name"], c["count"], c["required"], "holds" if c["ok"] else "FAILS"))
    for c in checks:
        if not c["ok"]:
            lines += ["", "%s fails: %s" % (c["name"], json.dumps(finite(c["detail"]), sort_keys=True)[:2000])]
    return lines


def md_events(res):
    """Section 9: the GPU events' checks, then the information."""
    ev = res["gpu_events"]
    lines = md_checks("## GPU events (ANALYSIS_SPEC.md, section 9: the checks (a) to (g))",
                      res["event_checks"]) + [""]
    for g, x in sorted(ev["copies"].items()):
        idle = x["idle_after_waited"]
        lines.append("- copy %s: header cuda_events %s; %d steps of the level, %d with a \"g\" line, %d without (their "
                     "intervals follow the interval rule with the step model); placed %d at e0 (stream empty) and %d "
                     "chained, %d with a \"g\" line not placed, %d with a \"g\" line without fwd (their GPU "
                     "time is busy); idle_k where the step was launched before the "
                     "previous result and the previous interval waited (about 0): %d steps, max %s ms, %d at or above "
                     "0.2 ms; placed periods outside [e0_k, seen_k]: %d; duplicate \"g\" "
                     "lines %d; \"g\" lines without a step line %d; plugin CUDA errors (err) %d" % (
                         g, x["cuda_events_header"], x["steps_of_level"], x["with_g_line"], x["without_g_line"],
                         x["placed_anchored"], x["placed_chained"], x["with_g_line_not_placed"],
                         x["with_g_line_without_fwd"], idle["n"],
                         fmt(idle["max_ms"]), idle["at_or_above_wait_min"], x["placed_outside_e0_seen"],
                         x["duplicate_g_lines"], x["g_lines_without_step"], x["plugin_event_errors"]))
    w = ev["windows"]
    lines.append("- windows measured from the events: TTFT %d, TPOT %d; under the interval rule: TTFT %d, TPOT %d" % (
        w["ttft"]["measured"], w["tpot"]["measured"], w["ttft"]["interval"], w["tpot"]["interval"]))
    lines += ["", "Information (never in the exit code): R_k minus the placed end of the step's period, "
                  "at the placed steps whose wait waited (0 without drift), the longest chain placed without an "
                  "anchor, and busy - fwd by the state of the step at its launch (the GPU the bottleneck: the step "
                  "launched before the previous result and the previous wait waited; else the stream empty at D_k; "
                  "else other), with its share of fwd:", "",
              "| copy | R_k - placed end: n, min / p50 / p99 / max (ms), beyond 0.5 ms | longest chain without an "
              "anchor (steps, s) | busy - fwd, GPU bottleneck at launch: n, p50 / p90 / p99 / max (ms), share of fwd "
              "| busy - fwd, stream empty at launch: n, p50 / p90 / p99 / max (ms), share of fwd | busy - fwd, "
              "other steps: n, p50 / p90 / p99 / max (ms), share of fwd |", "|---|---|---|---|---|---|"]
    for g, x in sorted(ev["copies"].items()):
        r, c = x["r_minus_placed_end_ms"], x["longest_chain"]
        cells = ["%d, %s / %s / %s / %s, %d" % (r["n"], fmt(r.get("min")), fmt(r.get("p50")), fmt(r.get("p99")),
                                                fmt(r.get("max")), r["beyond_0_5_ms"])]
        cells.append("%d, %s" % (c["steps"], fmt(c["s"])))
        for key in LAUNCH_STATES:
            d = x["busy_minus_fwd_ms"][key]
            cells.append("%d, %s / %s / %s / %s, %s" % (
                d["n"], fmt(d.get("p50")), fmt(d.get("p90")), fmt(d.get("p99")), fmt(d.get("max")),
                "n/a" if d["share_of_fwd"] is None else "%.2f%%" % (100.0 * d["share_of_fwd"])))
        lines.append("| %s | %s |" % (g, " | ".join(cells)))
    return lines + [""]


def md_text(res, block):
    lv = res["level"]
    lines = [MD_TITLE % lv["name"], "",
             "Block folder %s; level kind %s; %d requests; ANALYSIS_SPEC.md; analyze_tail.py md5 %s." % (
                 block["name"], lv.get("kind"), lv["num_prompts"], block["md5"]), ""]
    lines += md_types(res)
    lines += md_lists(res)
    lines += md_beside(res)
    lines += ["## The estimated sentences", ""]
    for kind in ("ttft", "tpot"):
        lst = res["lists"][kind]
        lines.append(lst["sentence"] if lst["sentence"] else "(no estimated %s sentence: %s)" % (
            kind.upper(), "; ".join(lst["no_sentence"])))
    lines += [""] + md_events(res)
    lines += md_checks("## Checks", res["checks"])
    lines += ["", "## Step model (per copy, GPU-bound intervals of the level whose step was launched before R_{k-1} "
                  "and whose previous interval waited too)", "",
              "| copy | fit | intervals in the fit (GPU-bound, all) | a (ms) | b (ms per prefill token) | SE(b) / b "
              "| c (ms per decode request) | R2 | residual p5 / p50 / p95 (ms) | serves |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for g, m in sorted(res["models"].items()):
        counts = "%d (%d, %d)" % (m["fitted_intervals"], m["gpu_bound_intervals"], m["intervals"])
        if m["available"]:
            lines.append("| %s | yes | %s | %s | %s | %s | %s | %s | %s / %s / %s | %s |" % (
                g, counts, fmt(m["a"] * 1e3, "%.4f"), fmt(m["b"] * 1e3, "%.7f"),
                "n/a" if m["rel_se_b"] is None else "%.2f%%" % (100.0 * m["rel_se_b"]), fmt(m["c"] * 1e3, "%.4f"),
                fmt(m["r2"], "%.4f"), fmt(m["residual_p5"] * 1e3, "%.4f"), fmt(m["residual_p50"] * 1e3, "%.4f"),
                fmt(m["residual_p95"] * 1e3, "%.4f"), "yes" if m["serves"] else "no: " + m["reason"]))
        else:
            lines.append("| %s | unavailable: %s | %s | | | | | | | no |" % (g, m["reason"], counts))
    lines += ["", "## Notes", ""] + md_notes(res, block)
    return "\n".join(lines) + "\n"


def md_notes(res, block):
    out = []
    for f, o in sorted(res["offsets"].items()):
        out.append("- API clock offset %s: %s" % (f, "no clock line in the window" if o is None else
                   "median wall - mono %.6f s, spread %.3f ms over %d lines" % (o["offset_s"], o["spread_s"] * 1e3,
                                                                                o["lines"])))
    inp = block["inputs"]
    for g, e in sorted(inp["engines"].items()):
        out.append("- copy %s engine file %s: %d steps, %d \"g\" lines, %d a lines, %d unreadable lines; header %s; "
                   "engine line %s" % (g, e["file"], e["steps"], e["g_lines"], e["adds"], e["bad_lines"],
                                       json.dumps(e["header"], sort_keys=True)[:600],
                                       json.dumps(e["engine"]) if e["engine"] is not None else "absent"))
    for a in inp["apis"]:
        out.append("- API file %s (copy %s): %d finished lines of named requests, %d unreadable lines" % (
            a["file"], a["gpu"], a["finished"], a["bad_lines"]))
    out.append("- largest |perf - mono| of the clock lines: %s" % (
        "n/a" if inp["perf_minus_mono_s"] is None else "%.6f ms" % (inp["perf_minus_mono_s"] * 1e3)))
    out.append("- gpu_clocks.csv: %s" % ("absent" if inp["gpu_clocks_lines"] is None else
                                         "present, %d lines (not used by the spec)" % inp["gpu_clocks_lines"]))
    if inp["plugin_errors"]:
        out.append("- plugin error files: %s" % ", ".join(inp["plugin_errors"]))
    if res["names_beyond_client"]:
        out.append("- %d request ranks of this level in the server files are beyond the client's file" %
                   len(res["names_beyond_client"]))
    neg = sum(1 for r in res["requests"] if r["flags"]["routing_back_negative"])
    out.append("- requests flagged with a negative routing (back), moved to unattributed: %d" % neg)
    sm = res["server_measures"]
    out.append("- the server's own measures against the step lines (information): queue time minus (s0(k1) - "
               "t_add): %s; TTFT minus (u1(kf) - s0(k1)): %s" % tuple(
                   "n/a" if not sm[x]["n"] else "p50 %s ms, p99 %s ms, from %s to %s ms over %d requests" % (
                       fmt(sm[x]["p50_ms"]), fmt(sm[x]["p99_ms"]), fmt(sm[x]["min_ms"]), fmt(sm[x]["max_ms"]),
                       sm[x]["n"]) for x in ("queue", "ttft")))
    return out


# --------------------------------------------------------------------------------------------------------- writing
def own_file(path):
    """True when the file at path carries this program's signature (it wrote it)."""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            head = f.read(4096)
    except OSError:
        return False
    if path.endswith(".json"):
        return head.startswith(JSON_SIGNATURE)
    first = head.split("\n", 1)[0]
    return first.startswith("# Tail breakdown of level ") and first.endswith("(written by analyze_tail.py)")


def targets(folder, names):
    """The output paths, checked: inside the block folder, and new or written by this program before."""
    real = os.path.realpath(folder)
    out, refused = [], []
    for name in names:
        for ext in (".json", ".md"):
            path = os.path.join(folder, "tail_%s%s" % (name, ext))
            if os.path.dirname(os.path.realpath(path)) != real:
                refused.append("%s would leave the block folder" % path)
            elif os.path.lexists(path) and (os.path.islink(path) or not os.path.isfile(path) or not own_file(path)):
                refused.append("%s exists and was not written by analyze_tail.py: not overwritten" % path)
            out.append(path)
    return out, refused


def block_inputs(engines, apis, folder):
    clocks = os.path.join(folder, "gpu_clocks.csv")
    n_clock = None
    if os.path.isfile(clocks):
        with open(clocks, encoding="utf-8", errors="replace") as f:
            n_clock = sum(1 for line in f if line.strip())
    return {"engines": {g: {"file": e["file"], "steps": len(e["steps"]), "g_lines": len(e["gpu"]),
                            "adds": len(e["adds"]), "bad_lines": e["bad_lines"], "other_lines": e["other_lines"],
                            "duplicate_steps": len(e["duplicate_steps"]), "duplicate_adds": len(e["duplicate_adds"]),
                            "duplicate_g_lines": len(e["duplicate_g"]), "header": e["header"], "engine": e["engine"]}
                        for g, e in sorted(engines.items())},
            "apis": [{"file": a["file"], "gpu": a["gpu"], "finished": sum(len(v) for v in a["finished"].values()),
                      "other_names": a["other_names"], "bad_lines": a["bad_lines"], "header": a["header"]}
                     for a in apis],
            "perf_minus_mono_s": perf_minus_mono(engines, apis), "gpu_clocks_lines": n_clock,
            "plugin_errors": sorted(n for n in os.listdir(folder) if n.startswith("plugin_errors"))}


def program_md5():
    with open(os.path.abspath(__file__), "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def main(argv):
    args = [a for a in argv if a != "--all-levels"]
    if len(args) != 1 or any(a.startswith("--") for a in args):
        print("usage: python3 -I -B analyze_tail.py <block folder> [--all-levels]")
        return 2
    folder = args[0]
    if not os.path.isdir(folder):
        print("not a folder: %s" % folder)
        return 2
    try:
        _, levels, clients, steps_files, finished_files = inventory(folder, "--all-levels" in argv)
        engines = {g: load_engine(os.path.join(folder, n), g) for n, g in steps_files}
        apis = [load_api(os.path.join(folder, n), g) for n, g in finished_files]
    except (InputError, OSError) as e:
        print("analyze_tail.py: nothing written; the block folder lacks what the analysis needs:\n%s" % e)
        return 2
    block = {"name": os.path.basename(os.path.normpath(folder)), "md5": program_md5(),
             "inputs": block_inputs(engines, apis, folder)}
    slo = read_limits(folder)
    results = [analyse_level(lv, clients[lv["name"]], engines, apis, slo) for lv in levels]
    paths, refused = targets(folder, [lv["name"] for lv in levels])
    if refused:
        print("analyze_tail.py: nothing written:\n" + "\n".join(refused))
        return 2
    for res, (json_path, md_path) in zip(results, zip(paths[0::2], paths[1::2])):
        with open(json_path, "w", encoding="utf-8") as f:
            f.write(json_text(json_document(res, block)))
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(md_text(res, block))
    return report(results, paths)


def json_text(doc):
    """The document indented, except its requests: one per line (a level holds thousands)."""
    reqs = doc.pop("requests")
    head = json.dumps(doc, indent=1, allow_nan=False)
    body = ",\n".join("  " + json.dumps(r, separators=(",", ":"), allow_nan=False) for r in reqs)
    return head[:-2] + ',\n "requests": [\n' + body + "\n ]\n}\n"


def report(results, paths):
    ok = True
    for res in results:
        print("level %s:" % res["level"]["name"])
        for c in res["checks"] + res["event_checks"]:
            print("  %-18s %s: %s (required %s)" % (c["name"], "holds" if c["ok"] else "FAILS", c["count"],
                                                    c["required"]))
            if c["name"] == "steps" and "note" in c["detail"]:
                print("  %-18s %s" % ("", c["detail"]["note"]))
            ok = ok and c["ok"]
        for kind in ("ttft", "tpot"):
            lst = res["lists"][kind]
            print("  %s" % (lst["measured_sentence"] or "(no measured %s sentence: %s)" % (
                kind.upper(), "; ".join(lst["measured_no_sentence"]))))
        for kind in ("ttft", "tpot"):
            lst = res["lists"][kind]
            print("  %s" % (lst["sentence"] or "(no estimated %s sentence: %s)" % (
                kind.upper(), "; ".join(lst["no_sentence"]))))
    print("written: %s" % ", ".join(os.path.basename(p) for p in paths))
    print("exit code %d: %s" % (0 if ok else 2, "every check holds" if ok else "a check fails"))
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
