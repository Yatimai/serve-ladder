"""serve-ladder step3_tail: tests of analyze_tail.py (ANALYSIS_SPEC.md, section 6), standard library only, without
Modal, GPU or vLLM.

A generator builds synthetic block folders in the formats of the real writers: the plugins' steps.py and finished.py
through writer.py (compact JSON lines, a clock line before a record at most once per second, the header first, with
cuda_events; the "a" line with the input thread's i0 and i1; the header with the engine's budget, block size and Mamba
cache mode; the "g" line of each step written when the plugin's poll at the end of an update_from_output sees its F
event complete, so sometimes before the step's own line), the client file of vLLM 0.34.0's `vllm bench serve
--save-detailed` (json.dump, same keys and order, a failed request as the client records it), step 2's summary.json
(json.dump indent=1, Block.level's keys) and the block's settings.json (slo_ms). The folders come from a small simulated
world: two copies; per copy an engine loop that follows vLLM 0.34.0's step_with_batch_queue with a queue of two steps
(inputs, schedule and launch step k+1, then wait for step k and update it), the engine's input thread preparing each
request (i0 to i1) before the loop takes it between two steps, a scheduler that serves running requests first (prefill
chunks within a token budget, one token per decode, no extra step once max_tokens is scheduled) then waiting ones, in
"align" mode (a chunk that does not end the prefill is rounded down to a block boundary; rounded to zero, the request
waits); a GPU that runs step k from max(R_{k-1}, e0_k) for exactly a + b * prefill tokens + c * decode requests; a
stream whose three CUDA events per step complete as a real stream's would (D_k recorded at e0_k completes once the
previous F has; P_k, the forward's start, when the step's kernels can start; F_k, recorded when sampling returns, once
the step's work is done), except that the GPU runs nothing of the step's preparation between D_k and P_k,
so a step's busy time also holds the time its work waited after D_k, and fwd does not; optionally a realistic
noise on the events (the result in hand 0 to 0.35 ms after the work ends while F_k comes 0.05 ms after it, the GPU's
clock 20 ppm fast); slow bookkeeping on some steps (CPU-bound intervals); now and then a wait for the step in flight
before the next is scheduled (idle parts inside the requests' windows); the client receiving each token
after the engine's update_from_output of its step. Every delay is chosen by the world, so the lines of each request are
known by construction (the step's true duration and stream period, which requests it held, the delays), and the program
must find them from the files alone. A second world lets the GPU start each launched step as soon as it is free (a CUDA
stream) after the launch's own CPU work, with a slower processor: there the step model's fit, the measured lines and,
without the events, the printed bound are checked against the GPU's true busy time.

| case | what must come out |
|---|---|
| the generator | the world holds what section 6 asks: two copies, a few hundred requests, GPU-bound and CPU-bound intervals, a preempted request, a request with one output token, a chunked prefill over three steps, a failed request, waits for the engine's loop, chunks rounded down and admissions held back by the align mode, idle parts at first steps and inside windows, steps placed at e0 and chained, and a "g" line written before its step's line |
| good block | exit code 0; every check holds (sections 4 and 9, seven of them in 9, (a) to (g)); the step model recovers a, b, c (R2 = 1) and serves; R_k minus the placed end is 0 at the waited steps, a chain without an anchor is measured, and busy - fwd by the state of the step at its launch, with its share of fwd, is the world's (information) |
| lines to 0.01 ms | every joined request's TTFT and TPOT windows are measured, and their lines equal the world's within 0.01 ms (the stream periods placed on the CPU clock, their GPU part from P_k; cpu (API) to i1, queue from i1, the bookkeeping of kf in cpu, routing back from u1) |
| sums | the lines of every request add up to the client's TTFT and to its TPOT window (latency - ttft) |
| rare cases | the preempted request's absent steps are queue; the one-token request has no TPOT and is counted; the three-step prefill's TTFT holds its three intervals; the failed request has no lines and is not required; a first token received before the end of the bookkeeping of its step: routing back negative, to unattributed, flagged, no order violation |
| lists and sentences | the 1% lists are the ceiling of 1% of the requests with a value, slowest first; their shares and the estimated sentences ("an estimated") match the expected lines; the median request is the lower median; the table rounds down to the tenth (never -0.0); the requests over the limit are counted; the margin equals batching when SE(b) is 0; the md's order |
| copies at send | the slowest requests carry nw and nr of both copies' last step before t_send |
| beside the tables | the preparation i1 - i0, the align mode's chunks (shortened, held back, tokens not taken, extra steps) and schedule()'s times equal the world's; with a header block size the world did not round to, no chunk counts as shortened by the align mode; without the align mode, none; a head that would have fitted is unexplained; a hold in the middle of a run is counted |
| section 8 | the busy and fwd times of the steps by type (cells, medians, 95th percentiles, counts) and the steps of the slowest requests (mixed when they hold another request's prefill; counted with fwd, an answer and a reference: at least 10 steps without prompt reading with exactly as many answers) equal the world's; the measured sentence is written word for word, x the median of the fwd ratios, the busy ratios beside; the json's references (per exact number of answers: the median fwd and busy and the number of steps, no median under 10) equal the world's |
| server measures | the server's own queue time and TTFT against the step lines are printed as the world made them |
| --all-levels | the warm-up is analysed too, its lines exact; it has no step model (its exactly known steps are all decodes) and no sentence |
| no step model | fewer than 50 fitted intervals: the model is unavailable, batching 0, no estimated sentence (the measured one does not ask for the model); fewer than 100 pairs of each kind is not a failure; without the events, the rest of CPU-bound intervals is unattributed; no slo_ms: limit unknown |
| interval rule | without "g" lines, every window follows the interval rule with the model, its lines exact; the presence check fails, the md says how many steps had none |
| a dropped "g" line | the windows whose own steps are not all placed follow the interval rule (the step's GPU time (fwd_k, else busy_k) where a step has a "g" line, the model where not), the others stay measured, every line exact; in the chained world too, where busy_k and the model's duration differ |
| guards | a step wrongly marked as launched on an empty stream after a wait that waited gives no GPU time before T1; two overlapping placed periods are counted once; the step of the previous F skips a step without sampling and stops at a missing step line; the measured x rounded down to one decimal; section 8's bucket edges |
| chained GPU | with the events: the fit recovers a, b, c, the lines are exact, no window needs a bound; without them: in every window, the GPU time counted in cpu and queue stays under the printed bound, which is section 5's formula, and the world does put some there |
| events' checks | (a) to (g), each failing alone on its defect, with neither sentence (estimated, measured) and the failing check as the reason: (a) 2% of the steps without a "g" line; (b) a busy time longer than e0 to seen; (c) idle times 2 ms off on the waited pairs; (e) a fwd above its busy, fwd missing on 2% of the lines (their GPU time is then busy, counted, every line exact); (f) an err on a line of the level, and an error before the level written as the plugin writes it (err on every later line); (g) a negative idle; a "g" line written twice and an err on one isolated line before the level (a form the plugin never writes) are reported, not failed |
| a processor-bound level | fewer than 100 waited pairs: "not enough pairs", written as such, not a failure, while the pairs at an empty stream hold; idle times 2 ms off at those pairs fail (c), with neither sentence; where no wait waits, the drift is "not enough waited steps", not a failure |
| realistic noise | a long level (more than 30 s of waited steps) with noise on the events: every check holds and the drift is measured; R_k minus the placed end stays within the noise; the json's references, whose fwd and busy medians differ here, are the world's; then busy times 0.2% long fail (d) alone, with neither sentence |
| events' edges | each threshold of section 9 and the 10 reference steps, just inside and just outside its edge, on the program's own functions: (a) and (e) 990 of 1000 hold, 989 fail; (e) a fwd of 0.0 and one equal to its busy hold, -1 us and its busy + 1 us fail; (b) a busy 1 us longer than seen - e0 fails, 1 us shorter holds, a step without e0 fails; (c) pairs 0.9 ms off hold and 1.1 ms off fail, for each kind; 95 of 100 waited pairs within 1 ms hold, 94 fail; 99 pairs are not enough, not a failure; (d) a drift of +0.09% over T = 31 s holds, +0.11% and -0.11% fail, +0.2% over 29 s is not judged, a step outside the level splits a run; (g) an idle of 0.0 holds, -1 us fails; a reference needs 10 steps of the level; a mixed step without an answer is counted as such |
| model gate | R2 below 0.9 or SE(b) / b above 10%: the model does not serve, with its reason; SE(b) equals an independent computation; in a noisy world, no sentence for a list whose largest stage is batching or gpu, and without events the model is used nowhere |
| margin | in a lightly noisy world whose models serve with SE(b) > 0, the lines follow the fitted b and every window's margin is the batching at b plus or minus two standard errors |
| order margins | t_arrive 3 ms after t_in or 3 ms before t_send passes, 6 ms after t_in fails; i1 0.1 ms after t_add fails; a first token before R_kf fails |
| continuity | a request's middle chunk lost, a prompt length that differs from the client's, or cached tokens its first entry did not skip: the continuity check fails; preempted requests are not checked |
| broken: a missing finished line | the joined check fails, exit code 2, files still written, no sentence and the reason |
| broken: a time out of order | the order check fails (t_add late; an a line without i0 and i1) |
| broken: a gap in k | the steps check fails (a gap inside a request's life, or at the step before its first step; a step line written twice) |
| broken: completed | the client's completed count differs from its errors: the joined check fails |
| broken: server_queue_times | under 99% present: that check fails |
| broken: clock offsets | a 6 ms jump in an API process's clock lines: the clock check fails |
| broken: w0/w1 absent | the steps check fails and says the wait was not recorded |
| broken: copies | a finished line in the other copy, or a request's a line in both copies: the joined check fails |
| a list incomplete | a request of the TTFT list without lines: no sentence, the reason says how many |
| clock window | a 6 ms jump in a clock line outside the level's window [t0, t1] does not fail the level |
| missing plugin files | exit code 2, a message naming the missing files, nothing written |
| foreign tail file | a tail file the program did not write is not overwritten: exit code 2, nothing written |
| other inputs | no level to analyse, or two engine files for one GPU: exit code 2, nothing written; a truncated last line is counted and the analysis holds |
| never outside the block folder | two runs change nothing outside the block folder (cwd, HOME, TMPDIR, siblings) and add only tail_<level>.json and .md |

Usage: PYTHONDONTWRITEBYTECODE=1 python3 -I -B test_analyze_tail.py <empty work dir>   (exit code 0 if every case holds)
"""
import collections
import hashlib
import importlib.util
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROGRAM = os.path.join(HERE, "analyze_tail.py")
RESULTS = []

MONO0 = 11000.0  # the world's monotonic clock at its start (s)
OFFSET = 1795593600.123456  # wall - monotonic of the machine (s)
TRUE = {"a": 0.003, "b": 0.00002, "c": 0.0002}  # the GPU: a + b * prefill tokens + c * decode requests (s)
BUDGET = 2048  # tokens per step (max_num_batched_tokens)
BLOCK = 256  # the align mode's block size (block_size)
MAX_RUNNING = 64
COST = {"add": 0.00005, "schedule": 0.0003, "per_entry": 0.000002, "launch": 0.0002, "sample": 0.0001,
        "update": 0.0003, "stall": 0.012}
WAIT_EPS = 0.00002  # how long a wait lasts when the result is already there
WAIT_MIN = 0.0002  # the spec's WAIT_MIN
EV_LAT = 0.000002  # an event recorded behind running work completes this long after that work (2 us)
EV_TRAIL, EV_JITTER, EV_PPM = 0.00005, 0.00035, 20e-6  # the noise world: see Engine.ev_noise
LEVEL, WARMUP = "level_02_m2p83", "warmup_01_m4"
TOL_MS = 0.01
DECODES = ((1, 4, "1-4"), (5, 8, "5-8"), (9, 16, "9-16"), (17, 32, "17-32"), (33, None, ">32"))  # section 8
PREFILLS = ((0, 0, "0"), (1, 512, "1-512"), (513, 1024, "513-1024"), (1025, 2048, "1025-2048"),
            (2049, 4096, "2049-4096"), (4097, None, ">4096, at most 8192 in all"))  # by prefill tokens; and, read on
NO_GRAPH = (8192, ">8192 in all")  # all the tokens of a step with prefill tokens: no CUDA graph over 8192


def case(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print("%s %s%s" % ("ok  " if ok else "FAIL", name, (": " + str(detail)[:600]) if detail and not ok else ""))


def own_prefill(s, before, prompt):
    return max(0, min(prompt, before + s) - before) if before < prompt else 0


def percentile(values, q):
    v = sorted(values)
    pos = (len(v) - 1) * q / 100.0
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def floor_tenth(x):
    """The md table's rounding: down to the tenth, 1e-9 of dust, never -0.0."""
    if x is None:
        return "n/a"
    x = 0.0 if abs(x) < 1e-9 else x
    return "%.1f" % (math.floor((x + 1e-9) * 10) / 10)


def bucket(x, buckets):
    for lo, hi, label in buckets:
        if x >= lo and (hi is None or x <= hi):
            return label
    return None


def prefill_label(st):
    """The prefill bucket of a world's step: the last one is read on all its tokens."""
    return NO_GRAPH[1] if st["prefill"] and st["tok"] > NO_GRAPH[0] else bucket(st["prefill"], PREFILLS)


# ------------------------------------------------------------------------------------------------------ the writers
class Writer:
    """writer.LineWriter as it writes: compact JSON, a clock line before a record at most once per second."""

    def __init__(self, jitter=None):
        self.lines, self.last_clock = [], 0.0
        self.jitter = jitter or (lambda mono: 0.0)

    def clocks(self, mono):
        return {"wall": mono + OFFSET + self.jitter(mono), "mono": mono, "perf": mono + 1e-6}

    def put(self, mono, record):
        if mono - self.last_clock >= 1.0:
            self.last_clock = mono
            self.lines.append(json.dumps({"c": self.clocks(mono)}, separators=(",", ":")))
        self.lines.append(json.dumps(record, separators=(",", ":")))

    def save(self, path):
        with open(path, "w") as f:
            f.write("\n".join(self.lines) + "\n")


def api_jitter(mono):
    """Two read outliers of an API process's clock lines inside the level (+0.6 ms, then -0.2 ms; clock lines are at
    least 1 s apart, so at most one per 1-s slot): the median offset stays exact (a mean would be off by about
    0.06 ms), the spread is 0.8 ms."""
    t = mono - (MONO0 + 15.0)
    return 0.0006 if 2.0 <= t < 3.0 else (-0.0002 if 4.0 <= t < 5.0 else 0.0)


# --------------------------------------------------------------------------------------------------------- the world
class Req:
    def __init__(self, level, i, prompt, out, t_send, copy, rng):
        self.level, self.i, self.P, self.O, self.copy, self.t_send = level, i, prompt, out, copy, t_send
        self.d_out = 0.0003 + rng.random() * 0.0004
        self.t_arrive = t_send + self.d_out
        t_engine = self.t_arrive + 0.0003 + prompt * 1e-7 + rng.random() * 0.0002  # API work, transfer, decoding
        self.i0 = t_engine + 0.00002  # the input thread starts preprocess_add_request
        self.i1 = self.i0 + 0.00005 + prompt * 2e-8  # ... and ends it, block hashes included
        self.t_in = self.i1  # the loop can take it from now on
        # the return trips after the end of the engine's update_from_output of the token's step
        self.back_first, self.back_mid = 0.0005 + rng.random() * 0.0003, 0.0004
        self.back_last = 0.0006 + rng.random() * 0.0003
        tag = "%08x" % rng.getrandbits(32)
        self.ext = ("cmpl-%s-%d-0" % (level, i)) if level else "chatcmpl-%032x" % rng.getrandbits(128)
        self.internal = self.ext + "-" + tag
        self.fail, self.preempt = False, False
        self.n = self.t_add = self.finish = None
        self.computed, self.target, self.tokens, self.hold, self.preemptions = 0, prompt, 0, 0, 0
        self.entries, self.token_steps = [], []
        self.chunk_log, self.hold_log = [], []  # (k, s, before, raw, budget at its turn); (k, budget at its turn)


class Engine:
    """One copy's engine core: vLLM 0.34.0's step_with_batch_queue with a queue of two steps."""

    def __init__(self, gpu, pid, reqs, stall_every, drain_every, chain=False, cpu_scale=1.0, noise=None,
                 ev_noise=None):
        self.gpu, self.pid, self.stall_every, self.drain_every, self.chain = gpu, pid, stall_every, drain_every, chain
        # (random.Random) or None: realistic noise on the events: the result in hand 0 to 0.35 ms after the
        # step's work ends, F_k 0.05 ms after it (trailing kernels), the GPU's clock 20 ppm fast
        self.ev_noise = ev_noise
        self.cost = {k: v * (cpu_scale if k in ("schedule", "launch", "sample", "update") else 1.0)
                     for k, v in COST.items()}
        self.noise = noise  # (random.Random, sigma in s): the step's duration off the linear model (the case of the model's gate)
        self.stalls_after_preemption = set()  # chained world: slow bookkeeping while a preempted request is away
        self.pending = collections.deque(sorted((r for r in reqs if not r.fail), key=lambda r: r.t_in))
        self.waiting, self.running, self.queue = collections.deque(), [], collections.deque()
        self.steps, self.R, self.G, self.writer, self.added, self.drained = [], {}, {}, Writer(), [], None
        self.evq, self.last_f = collections.deque(), None  # steps.py's queue of F events; the last F recorded
        self.header_done = self.engine_done = self.finished_pending = False

    def put(self, mono, rec):
        if not self.header_done:  # steps._writer: the header is the writer's first record
            self.header_done = True
            self.writer.put(mono, {"h": {"pid": self.pid, "cuda_visible_devices": self.gpu, "plugin_md5": "0" * 32,
                                         "scheduler_class": "AsyncScheduler", "async_scheduling": True,
                                         "max_num_batched_tokens": BUDGET, "block_size": BLOCK,
                                         "mamba_block_size": BLOCK, "mamba_cache_mode": "align",
                                         "enable_prefix_caching": True, "clock": self.writer.clocks(mono),
                                         "vllm_version": "0.34.0",
                                         "executors": ["UniProcExecutor", "MultiprocExecutor"],
                                         "engines": ["EngineCore", "EngineCoreProc"], "cuda_events": True}})
        self.writer.put(mono, rec)

    def has_requests(self):
        return bool(self.waiting or self.running) or self.finished_pending

    def drain_now(self):
        """Now and then the engine waits for the step in flight before scheduling the next one: the next interval
        then has an idle part (R_{k-1}, e0_k], inside the windows of the running requests."""
        k = len(self.steps)
        if self.drain_every and self.queue and k % self.drain_every == self.drain_every // 2 and self.drained != k:
            self.drained = k
            return True
        return False

    def run(self, now):
        while self.pending or self.waiting or self.running or self.queue:
            now = self.inputs(now)
            if self.has_requests():
                if self.drain_now():
                    now = self.update(self.wait(self.queue.pop(), now))
                    continue
                st = self.schedule(now)
                now = self.launch(st)
                self.queue.appendleft(st)
                if len(self.queue) < 2 and (st["tok"] > 0 or self.has_requests()):
                    continue
            elif not self.queue:
                if not self.pending:
                    break
                now = max(now, self.pending[0].t_in)  # idle until the next request is ready
                continue
            now = self.update(self.wait(self.queue.pop(), now))
        return now

    def inputs(self, now):
        """The loop takes the requests its input thread has ready (i1 <= now), only here, between two steps; steps.py
        reads t before add_request and puts the line after it."""
        while self.pending and self.pending[0].t_in <= now:
            r = self.pending.popleft()
            r.t_add, r.n = now, len(self.added)
            self.added.append(r)
            now += self.cost["add"]
            self.put(now, {"a": r.n, "id": r.internal, "t": r.t_add, "p": r.P, "i0": r.i0, "i1": r.i1})
            self.waiting.append(r)
        return now

    def take(self, r, k, s, entries):
        before = r.computed
        r.computed += s
        entries.append([r.n, s, before, r.P])
        r.entries.append((k, s, before))
        if before + s >= r.target:  # the step ends the prefill (or the recompute), or decodes: a token
            r.tokens += 1
            r.token_steps.append(k)
        return s

    def chunk(self, r, budget):
        """(raw, s): the tokens a prefill chunk would get, min(what remains, the budget at its turn), and what the align
        mode leaves it: when it does not end the prefill, its end rounded down to a block boundary."""
        raw = min(r.target - r.computed, budget)
        if r.computed + raw >= r.target:
            return raw, raw
        return raw, max(0, (r.computed + raw) // BLOCK * BLOCK - r.computed)

    def schedule(self, now):
        k, s0 = len(self.steps), now
        self.finished_pending = False
        for r in self.waiting:
            r.hold = max(0, r.hold - 1)
        for r in list(self.running):  # the preempted request of the world leaves after its fourth token
            if r.preempt and r.preemptions == 0 and r.tokens >= 4:
                self.running.remove(r)
                r.computed, r.target, r.hold, r.preemptions = 0, r.P + r.tokens, 3, 1
                self.waiting.appendleft(r)
                if self.chain:  # the interval before it comes back is then CPU-bound, the GPU already on its step
                    self.stalls_after_preemption.update(range(k + 1, k + 7))
        budget, entries, held = BUDGET, [], []
        for r in list(self.running):
            if budget <= 0:
                break
            if r.computed < r.target:
                raw, s = self.chunk(r, budget)
                if s == 0:  # the align mode passes it by this step
                    r.hold_log.append((k, budget))
                    continue
                r.chunk_log.append((k, s, r.computed, raw, budget))
                budget -= self.take(r, k, s, entries)
            elif r.tokens < r.O:
                budget -= self.take(r, k, 1, entries)
            else:
                continue
            held.append(r)
        for r in list(self.waiting):
            if budget <= 0 or len(self.running) >= MAX_RUNNING:
                break
            if r.hold > 0:  # the preempted request waits its turn without holding the others back
                continue
            raw, s = self.chunk(r, budget)
            if s == 0:  # the align mode rounds its first chunk to nothing: no admission after it
                r.hold_log.append((k, budget))
                break
            self.waiting.remove(r)
            self.running.append(r)
            r.chunk_log.append((k, s, r.computed, raw, budget))
            budget -= self.take(r, k, s, entries)
            held.append(r)
        prefill = sum(own_prefill(s, b, p) for _, s, b, p in entries)
        decode = sum(1 for _, s, b, p in entries if b >= p)
        tok = BUDGET - budget
        dur = TRUE["a"] + TRUE["b"] * prefill + TRUE["c"] * decode if tok else 0.0
        if self.noise and tok:
            dur = max(0.0005, dur + self.noise[0].gauss(0.0, self.noise[1]))
        st = {"k": k, "s0": s0, "s1": now + self.cost["schedule"] + self.cost["per_entry"] * len(entries),
              "nw": len(self.waiting), "nr": len(self.running), "tok": tok, "r": entries, "prefill": prefill,
              "decode": decode, "reqs": held, "D": dur}
        self.steps.append(st)
        return st

    def launch(self, st):
        st["e0"] = st["s1"]
        st["e1"] = st["e0"] + self.cost["launch"]
        now = st["e1"]
        if st["tok"] > 0:
            st["p0"], st["p1"] = now, now + self.cost["sample"]
            now = st["p1"]
            self.evq.append(st)  # steps.py: F_k recorded when sample_tokens returns, queued for the poll
        return now

    def time_gpu(self, st):
        """Once per step: the GPU's run of step k, and its three CUDA events. D_k, recorded at e0_k, completes at once
        on an empty stream, else EV_LAT after the previous F (so idle_k is not 0 on a chained step); P_k, the forward's
        start, when the step's kernels can start; F_k, recorded at p1_k, when the step's work is done."""
        if "gpu_start" in st:
            return
        k = st["k"]
        lo = (self.G if self.chain else self.R).get(k - 1)  # chained: the GPU starts k as soon as it finished k-1
        # chained: the step's first kernel waits for execute_model's CPU work: 0.1 ms + 20 ns per prefill token
        prep = 0.0001 + 2e-8 * st["prefill"] if self.chain else 0.0
        st["gpu_start"] = st["e0"] + prep if lo is None else max(lo, st["e0"] + prep)
        self.G[k] = st["gpu_start"] + st["D"]
        if st["tok"] > 0:
            prev = self.last_f
            d = st["e0"] if prev is None or prev[1] <= st["e0"] else prev[1] + EV_LAT
            trail = EV_TRAIL if self.ev_noise else 0.0
            st["ev"] = {"D": d, "P": max(d, st["gpu_start"]), "F": max(self.G[k] + trail, st["p1"]),
                        "empty": None if prev is None else prev[1] <= st["e0"],
                        "idle": None if prev is None else d - prev[1]}
            self.last_f = (k, st["ev"]["F"])

    def wait(self, st, now):
        k = st["k"]
        self.time_gpu(st)
        end = self.G[k] + (self.ev_noise.uniform(0.0, EV_JITTER) if self.ev_noise else 0.0)
        st["w0"], st["w1"] = now, (end if end > now else now + WAIT_EPS)
        self.R[k] = st["w1"]
        if not self.engine_done:  # the engine line, written by the wait wrapper at the first wait
            self.engine_done = True
            self.put(st["w1"], {"engine": {"batch_queue_size": 2, "engine_class": "EngineCoreProc"}})
        return st

    def poll(self, now):
        """steps.py's _poll_events at the end of update_from_output: a "g" line for each step whose F is complete, in
        the steps' order, never waiting; the step launched just before may be seen before its own line is written."""
        while self.evq:
            st = self.evq[0]
            self.time_gpu(st)
            ev = st["ev"]
            if ev["F"] > now:
                return
            self.evq.popleft()
            ev["seen"] = now
            rate = 1000.0 * (1.0 + EV_PPM if self.ev_noise else 1.0)  # ms on the GPU's clock
            self.put(now, {"g": st["k"], "busy": (ev["F"] - ev["D"]) * rate, "fwd": (ev["F"] - ev["P"]) * rate,
                           "idle": None if ev["idle"] is None else ev["idle"] * rate, "empty": ev["empty"],
                           "seen": now})

    def update(self, st):
        st["u0"] = st["w1"] + 0.00001
        stall = st["k"] % self.stall_every == self.stall_every - 1 or st["k"] in self.stalls_after_preemption
        # slow bookkeeping: the next interval is CPU-bound
        st["u1"] = st["u0"] + (self.cost["stall"] if stall else self.cost["update"])
        rec = {x: st[x] for x in ("k", "s0", "s1", "nw", "nr", "tok", "r", "e0", "e1", "p0", "p1", "w0", "w1", "u0",
                                  "u1") if x in st}
        self.put(st["u1"], rec)
        self.poll(st["u1"])
        for r in st["reqs"]:
            if r.tokens == r.O and r.token_steps[-1] == st["k"] and r in self.running:
                self.running.remove(r)
                self.finished_pending = True
        return st["u1"]


def client_times(r, eng):
    """The client receives each token after the engine's bookkeeping of its step (u1) and the return trip; the server's
    own queue time and TTFT as vLLM computes them (queued at the end of add_request, the first token stamped in the
    update of kf)."""
    arr = []
    for j, k in enumerate(r.token_steps):
        back = r.back_first if j == 0 else (r.back_last if j == r.O - 1 else r.back_mid)
        arr.append(eng.steps[k]["u1"] + back)
    r.arrivals, r.t_first, r.t_last = arr, arr[0], arr[-1]
    r.finish = eng.steps[r.token_steps[-1]]["u1"] + 0.0004
    s0 = eng.steps[r.entries[0][0]]["s0"]
    r.server_queue = (s0 - r.t_add) - 0.00005
    r.server_ttft = (eng.steps[r.token_steps[0]]["u1"] - 0.00002) - s0


def make_requests(rng, level, n, t0, spacing, prompts, outs):
    reqs, t = [], t0
    for i in range(n):
        reqs.append(Req(level, i, prompts(i), outs(i), t, str(i % 2), rng))
        t += spacing(i)
    return reqs


# rank: (prompt, output). Copy 1 serves the odd ranks: after a quiet moment, 5 decodes while 7 is prefilled in three
# chunks rounded down by the align mode, 9 and 11 wait behind 7 (the align mode holds them back at admission), and 11's
# prompt takes one step more than it would without the rounding; 5 is preempted meanwhile (a request taken back is
# waiting: some steps are unexplained). 13 has one output token; 41, 78, 133 and 202 are preempted too; 150 fails, 60
# receives its first token before the end of the bookkeeping of its step.
SPECIAL = {5: (300, 40), 7: (5000, 12), 9: (2500, 10), 11: (4000, 10), 13: (400, 1), 41: (400, 30), 78: (400, 30),
           133: (600, 30), 202: (300, 30)}
PREEMPTED = (5, 41, 78, 133, 202)
GAPS = {4: 0.3, 5: 0.001, 6: 0.001, 7: 0.001, 8: 0.001, 9: 0.001, 10: 0.001}  # seconds after these ranks: 9 and
# 11 both wait while 9 is held back


def level_spacing(rng):
    return lambda i: GAPS[i] if i in GAPS else 0.01 + rng.random() * 0.02


def build_world(seed, n_level, stall_every, drain_every, tiny=False, chain=False, cpu_scale=1.0, noise=None,
                ev_noise=False):
    rng = random.Random(seed)
    chat = [Req(None, j, 30, 5, MONO0 + 1.0 + 0.05 * j, str(j % 2), rng) for j in range(4)]
    if tiny:
        warm = []
        level = make_requests(rng, LEVEL, n_level, MONO0 + 4.0, lambda i: 0.4, lambda i: 300 + 50 * i, lambda i: 6)
    else:
        warm = make_requests(rng, WARMUP, 30, MONO0 + 4.0, lambda i: 0.1, lambda i: rng.randint(100, 500),
                             lambda i: rng.randint(5, 20))
        level = make_requests(
            rng, LEVEL, n_level, MONO0 + 15.0, level_spacing(rng),
            lambda i: SPECIAL[i][0] if i in SPECIAL else rng.choice((rng.randint(100, 1500), rng.randint(100, 800),
                                                                      2500)),
            lambda i: SPECIAL[i][1] if i in SPECIAL else rng.randint(2, 40))
        for i in PREEMPTED:
            level[i].preempt = True
        level[150].fail = True
        level[60].back_first = -0.0002  # before u1 of its step, after R_kf (u1 - R >= 0.31 ms): no order violation
    engines = {g: Engine(g, 4101 + int(g), [r for r in chat + warm + level if r.copy == g], stall_every, drain_every,
                         chain, cpu_scale, None if noise is None else (random.Random(seed + int(g)), noise),
                         random.Random(seed + 10 + int(g)) if ev_noise else None)
               for g in ("0", "1")}
    for eng in engines.values():
        eng.run(MONO0 + 0.9)
    for r in chat + warm + level:
        if not r.fail:
            client_times(r, engines[r.copy])
    world = {"engines": engines, "chat": chat, "levels": [(WARMUP, "warmup", warm), (LEVEL, "fixed", level)]
             if warm else [(LEVEL, "fixed", level)], "tiny": tiny}
    world["slo"] = None if tiny else limits_with_one_over(level)
    return world


def limits_with_one_over(level):
    """slo_ms for settings.json such that exactly one request of each 1% list is over the limit."""
    ok = [r for r in level if not r.fail]
    ttft = sorted(((r.t_first - r.t_send) * 1000.0 for r in ok), reverse=True)
    tpot = sorted((((r.t_last - r.t_send) - (r.t_first - r.t_send)) / (r.O - 1) * 1000.0 for r in ok if r.O >= 2),
                  reverse=True)
    return {"ttft": (ttft[0] + ttft[1]) / 2, "tpot": (tpot[0] + tpot[1]) / 2}


# ------------------------------------------------------------------------------------------- the world's block folder
def finished_record(r, eng):
    st = eng.steps
    k1 = r.entries[0][0]
    kf, kl = r.token_steps[0], r.token_steps[-1]
    arrival_wall = r.t_arrive + OFFSET
    ts = r.finish + OFFSET
    dc = eng.R[kl] - eng.R[kf]
    return {"f": r.ext, "ts": ts, "e2e": ts - arrival_wall, "q": st[k1]["s0"] - r.t_add,
            "pf": eng.R[kf] - st[k1]["s0"], "dc": dc, "inf": eng.R[kl] - st[k1]["s0"],
            "tpot": dc / (r.O - 1) if r.O > 1 else 0, "np": r.P, "ng": r.O, "nc": 0, "pre": r.preemptions,
            "fr": "length", "mt": r.O}


def write_finished(folder, world):
    for g, eng in world["engines"].items():
        w = Writer(None if world["tiny"] else api_jitter)
        start = MONO0 + 0.5
        w.put(start, {"h": {"pid": 5100 + int(g), "engine_index": 0, "plugin_md5": "1" * 32,
                            "cuda_visible_devices": g, "clock": w.clocks(start)}})
        done = [r for r in world["chat"] + [r for _, _, lv in world["levels"] for r in lv]
                if r.copy == g and not r.fail]
        for r in sorted(done, key=lambda x: x.finish):
            w.put(r.finish, finished_record(r, eng))
        w.save(os.path.join(folder, "finished_gpu%s_pid%d.jsonl" % (g, 5100 + int(g))))


def client_document(reqs):
    ok = [r for r in reqs if not r.fail]
    ttft = [(r.t_first - r.t_send) if not r.fail else 0.0 for r in reqs]
    lat = [(r.t_last - r.t_send) if not r.fail else 0.0 for r in reqs]
    dur = max(r.t_last for r in ok) - min(r.t_send for r in reqs)
    doc = {"date": "20261127-101500", "endpoint_type": "openai", "backend": "openai", "label": None,
           "model_id": "super", "tokenizer_id": "/models/super-nvfp4-aggressive-2dc98e2afe4f",
           "num_prompts": len(reqs), "request_rate": "inf", "burstiness": 1.0, "max_concurrency": None, "duration": dur,
           "completed": len(ok), "failed": len(reqs) - len(ok), "total_input_tokens": sum(r.P for r in ok),
           "total_output_tokens": sum(r.O for r in ok), "request_throughput": len(ok) / dur,
           "request_goodput": len(ok) / dur, "output_throughput": sum(r.O for r in ok) / dur,
           "total_token_throughput": sum(r.P + r.O for r in ok) / dur,
           "input_lens": [r.P for r in reqs], "output_lens": [0 if r.fail else r.O for r in reqs], "ttfts": ttft,
           "itls": [[] if r.fail else [b - a for a, b in zip(r.arrivals, r.arrivals[1:])] for r in reqs],
           "latencies": lat, "start_times": [r.t_send for r in reqs], "queue_times": [0.0] * len(reqs),
           "generated_texts": ["" if r.fail else "x" * r.O for r in reqs],
           "errors": ["Bad Request" if r.fail else "" for r in reqs], "max_output_tokens_per_s": 900.0,
           "max_concurrent_requests": 12, "rtfx": 0.0,
           "server_queue_times": [None if r.fail else r.server_queue for r in reqs],
           "server_ttfts": [None if r.fail else r.server_ttft for r in reqs]}
    good = sorted(x for x, r in zip(ttft, reqs) if not r.fail)
    doc.update({"mean_ttft_ms": 1000 * sum(good) / len(good), "median_ttft_ms": 1000 * good[len(good) // 2],
                "p99_ttft_ms": 1000 * good[min(len(good) - 1, int(0.99 * len(good)))]})
    return doc


def summary_level(name, kind, reqs, k):
    ok = [r for r in reqs if not r.fail]
    t0 = min(r.t_send for r in reqs) - 2.0 + OFFSET
    t1 = max(r.t_last for r in ok) + 0.5 + OFFSET
    failed = len(reqs) - len(ok)
    return {"name": name, "kind": kind, "sec_multiplier": 2.83 if kind != "warmup" else 4, "seconds": 120,
            "num_prompts": len(reqs), "trace_rate_rps": 14.8, "max_concurrency": None, "rc": 0, "t0": t0, "t1": t1,
            "python_hash_seed": 30 + k, "errors": failed, "client_on_time": True, "lag_ms": {"p99": 0.9, "max": 2.4},
            "completed": None if failed else len(ok), "over_ttft": None if failed else 0,
            "over_tpot": None if failed else 0, "p99_ttft_ms": 200.0, "p99_tpot_ms": 30.0,
            "output_throughput": 1700.0, "request_throughput": 14.6, "duration_s": t1 - t0,
            "per_copy": {"8001": {"finished": len([r for r in ok if r.copy == "0"]), "max_running": 20.0},
                         "8002": {"finished": len([r for r in ok if r.copy == "1"]), "max_running": 18.0}}}


def write_block(folder, world):
    os.makedirs(folder)
    for g, eng in world["engines"].items():
        eng.writer.save(os.path.join(folder, "steps_gpu%s_pid%d.jsonl" % (g, eng.pid)))
    write_finished(folder, world)
    levels = []
    for k, (name, kind, reqs) in enumerate(world["levels"]):
        with open(os.path.join(folder, name + ".json"), "w") as f:
            json.dump(client_document(reqs), f)
        with open(os.path.join(folder, "client_%s.log" % name), "w") as f:
            f.write("$ vllm bench serve ... --request-id-prefix %s-\n" % name)
        levels.append(summary_level(name, kind, reqs, k))
    summary = {"run_id": "test_tail", "block": 0, "setup": "c-tail", "kind": "fixed", "start": "2026-11-27 10:15:00",
               "gpus": ["0, GPU-x, NVIDIA B200", "1, GPU-y, NVIDIA B200"], "steps": {"levels": levels,
                                                                                    "servers_ready_s": 400},
               "other_runs": [], "tail": {"setup_tail": "on"}, "end": "2026-11-27 10:30:00"}
    with open(os.path.join(folder, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    settings = {"name": "step3-test", "block": {"setup": "c-tail", "kind": "fixed"}}
    if world["slo"]:
        settings["slo_ms"] = world["slo"]
    with open(os.path.join(folder, "settings.json"), "w") as f:
        json.dump(settings, f, indent=1)
    with open(os.path.join(folder, "gpu_clocks.csv"), "w") as f:
        f.write("".join("2026/01/01 10:15:%02d.000, %d, 1965, 3996, 650.00, 45, 0x0000000000000000\n" % (s, g)
                        for s in range(5) for g in (0, 1)))


# --------------------------------------------------------------------------------------------- the expected lines
def busy_of(step):
    return step["ev"]["F"] - step["ev"]["D"]


def gpu_part(step, k, no_fwd):
    """The GPU part of a step's stream period: from P_k to F_k, or the whole period without fwd."""
    return (step["ev"]["D"] if k in no_fwd else step["ev"]["P"]), step["ev"]["F"]


def overlap(a, b, lo, hi):
    return max(0.0, min(b, hi) - max(a, lo))


def add_own(acc, eng, k, own, g, model, no_g, b=TRUE["b"], no_fwd=frozenset()):
    """g s of step k's GPU time for the request: its batching part (b * the others' prefill tokens over the step's GPU
    time, fwd_k, else busy_k, else g without a "g" line; capped at 1) in batching, the rest in gpu."""
    st = eng.steps[k]
    a, f = gpu_part(st, k, no_fwd) if k not in no_g else (0.0, g)
    dur = f - a
    bat = g * min(1.0, max(0.0, b * (st["prefill"] - own[k])) / dur) if model and g > 0 and dur > 0 else 0.0
    acc["batching"] += bat
    acc["gpu"] += g - bat


def expected_walk(acc, eng, own, ks, clip, rule, model, no_g, b=TRUE["b"], no_fwd=frozenset()):
    """The world's truth for the intervals ks (the first clipped at clip) by section 2's rule: "measured" (the steps'
    stream periods [D, F]) or "interval" (busy_k for a step with a "g" line, its true duration (the model is
    exact) for one without; no model: unattributed)."""
    st, R = eng.steps, eng.R
    for k in ks:
        s = st[k]
        start = R[k - 1] if k > 0 else s["e0"]
        if clip is not None and k == ks[0]:
            start = max(start, clip)
        idle = max(0.0, min(s["e0"], R[k]) - start) if k > 0 else 0.0
        rest_lo = max(start, s["e0"])
        rest = max(0.0, R[k] - rest_lo)
        mine = k in own
        acc["cpu_steps" if mine else "queue"] += idle
        if s["w1"] - s["w0"] >= WAIT_MIN:
            if mine:
                g = rest if k in no_g or k in no_fwd else min(rest, s["ev"]["F"] - s["ev"]["P"])
                add_own(acc, eng, k, own, g, model, no_g, b, no_fwd)
                acc["cpu_steps"] += rest - g
            else:
                acc["queue"] += rest
            continue
        if rule == "measured":
            got = 0.0
            for j in (k, k + 1):
                if j in own and ks[0] <= j <= ks[-1]:
                    x = overlap(*gpu_part(st[j], j, no_fwd), rest_lo, R[k])
                    add_own(acc, eng, j, own, x, model, no_g, b, no_fwd)
                    got += x
            acc["cpu_steps" if mine else "queue"] += rest - got
        elif not mine:
            acc["queue"] += rest
        elif k not in no_g or model:
            a, f = gpu_part(s, k, no_fwd) if k not in no_g else (0.0, s["D"])
            g = min(rest, f - a)
            add_own(acc, eng, k, own, g, model, no_g, b, no_fwd)
            acc["cpu_steps"] += rest - g
        else:
            acc["unattributed"] += rest


def expected_lines(r, eng, model=True, rules=("measured", "measured"), no_g=frozenset(), b=TRUE["b"],
                   no_fwd=frozenset()):
    """The TTFT and TPOT lines of request r by the rule of each window (section 3), from the world's own records."""
    st, R = eng.steps, eng.R
    k1, kf, kl = r.entries[0][0], r.token_steps[0], r.token_steps[-1]
    own = {k: own_prefill(s, b, r.P) for k, s, b in r.entries}
    t1 = max(x for x in (R.get(k1 - 1), st[k1]["e0"], r.t_add) if x is not None)
    t = {"routing_out": r.t_arrive - r.t_send, "cpu_api": r.i1 - r.t_arrive, "queue": t1 - r.i1,
         "batching": 0.0, "gpu": 0.0, "cpu_steps": 0.0, "routing_back": 0.0, "unattributed": 0.0}
    prev = st[k1 - 1] if k1 > 0 else None
    if rules[0] == "measured" and prev is not None and prev["w1"] - prev["w0"] < WAIT_MIN:
        x = overlap(*gpu_part(st[k1], k1, no_fwd), r.i1, t1)  # k1 ran on the GPU before T1
        add_own(t, eng, k1, own, x, model, no_g, b, no_fwd)
        t["queue"] -= x
    expected_walk(t, eng, own, list(range(k1, kf + 1)), t1, rules[0], model, no_g, b, no_fwd)
    t["cpu_steps"] += st[kf]["u1"] - R[kf]  # the bookkeeping of the first token's step
    back = r.t_first - st[kf]["u1"]
    t["routing_back"], t["unattributed"] = max(0.0, back), t["unattributed"] + min(0.0, back)
    if r.O < 2:
        return t, None
    p = {"queue": 0.0, "batching": 0.0, "gpu": 0.0, "cpu_steps": 0.0, "routing": 0.0, "unattributed": 0.0}
    expected_walk(p, eng, own, list(range(kf + 1, kl + 1)), None, rules[1], model, no_g, b, no_fwd)
    p["routing"] = (r.t_last - R[kl]) - (r.t_first - R[kf])
    return t, p


def world_placed(eng, no_g=frozenset()):
    """The steps the program can place when the steps no_g have no "g" line: at e0 when the stream was empty,
    else chained from the last earlier sampled step, if that one is placed."""
    placed, last = set(), None
    for st in eng.steps:
        k = st["k"]
        if "ev" not in st:
            continue
        if k not in no_g and (st["ev"]["empty"] is True or (st["ev"]["idle"] is not None and last in placed)):
            placed.add(k)
        last = k
    return placed


def window_rules(r, placed):
    kf = r.token_steps[0]
    own = [k for k, _, _ in r.entries]
    return ("measured" if all(k in placed for k in own if k <= kf) else "interval",
            "measured" if all(k in placed for k in own if k > kf) else "interval")


def stage_sums(lines, kind):
    if kind == "ttft":
        return {"routing": lines["routing_out"] + lines["routing_back"], "queue": lines["queue"],
                "batching": lines["batching"], "gpu": lines["gpu"], "cpu": lines["cpu_api"] + lines["cpu_steps"],
                "unattributed": lines["unattributed"]}
    return {"routing": lines["routing"], "queue": lines["queue"], "batching": lines["batching"], "gpu": lines["gpu"],
            "cpu": lines["cpu_steps"], "unattributed": lines["unattributed"]}


def compare_level(doc, reqs, engines, model=True, no_g=None, b=None, no_fwd=None):
    """Every completed request: its windows' rules and lines against the expected ones; returns (worst gap in ms, worst
    sum gap, bad). no_g: per copy, the steps without a "g" line (None: none; "all": every step); b: per copy, the b of
    the batching (None: the world's); no_fwd: per copy, the steps whose "g" line has no fwd."""
    by_i = {x["i"]: x for x in doc["requests"]}
    worst, worst_sum, bad = 0.0, 0.0, []
    for r in reqs:
        got = by_i[r.i]
        if r.fail:
            if got["ttft_lines_ms"] is not None or got["completed"]:
                bad.append((r.i, "failed request with lines"))
            continue
        eng = engines[r.copy]
        missing = frozenset(st["k"] for st in eng.steps) if no_g == "all" else frozenset((no_g or {}).get(r.copy, ()))
        rules = window_rules(r, world_placed(eng, missing))
        exp_t, exp_p = expected_lines(r, eng, model, rules, missing, TRUE["b"] if b is None else b[r.copy],
                                      frozenset((no_fwd or {}).get(r.copy, ())))
        if got["ttft_lines_ms"] is None or (exp_p is None) != (got["tpot_lines_ms"] is None):
            bad.append((r.i, "lines missing"))
            continue
        if got["rules"] != {"ttft": rules[0], "tpot": rules[1] if exp_p is not None else None}:
            bad.append((r.i, "rules", got["rules"], rules))
        for exp, key in ((exp_t, "ttft_lines_ms"), (exp_p, "tpot_lines_ms")):
            if exp is None:
                continue
            for line, v in exp.items():
                gap = abs(got[key][line] - v * 1000.0)
                worst = max(worst, gap)
                if gap > TOL_MS:
                    bad.append((r.i, key, line, got[key][line], round(v * 1000.0, 6)))
        worst_sum = max(worst_sum, abs(sum(got["ttft_lines_ms"].values()) - (r.t_first - r.t_send) * 1000.0))
        if exp_p is not None:
            worst_sum = max(worst_sum, abs(sum(got["tpot_lines_ms"].values()) - (r.t_last - r.t_first) * 1000.0))
    return worst, worst_sum, bad


def expected_list(reqs, engines, kind):
    """The 1% list, its shares and the estimated sentence, from the world's values and expected lines (all measured)."""
    vals = []
    for r in reqs:
        if r.fail:
            continue
        if kind == "ttft":
            vals.append((r.t_first - r.t_send, r.i))
        elif r.O >= 2:
            vals.append(((r.t_last - r.t_send - (r.t_first - r.t_send)) / (r.O - 1), r.i))
    size = (len(vals) + 99) // 100
    chosen = [i for _, i in sorted(vals, key=lambda v: (-v[0], v[1]))[:size]]
    by_i = {r.i: r for r in reqs}
    sums = collections.Counter()
    for i in chosen:
        t, p = expected_lines(by_i[i], engines[by_i[i].copy])
        for s, v in stage_sums(t if kind == "ttft" else p, kind).items():
            sums[s] += v
    window = sum(sums.values())
    shares = {s: 100.0 * v / window for s, v in sums.items()}
    stages = ("routing", "queue", "batching", "gpu", "cpu")
    best = max(stages, key=lambda s: (shares[s], -stages.index(s)))
    sentence = "Among the 1%% slowest requests by %s, an estimated %d%% of the time goes to %s." % (
        kind.upper(), int(math.floor(shares[best] + 1e-9)), best)
    return chosen, shares, sentence


# ------------------------------------------------------------------------------------- the world's align-mode and bound truth
def world_runs(r):
    """The request's prefill chunks (k, s, before, raw, budget at its turn) in runs, each starting where the last
    ended."""
    runs = []
    for c in r.chunk_log:
        if c[2] >= r.P:
            continue
        if runs and runs[-1][-1][2] + runs[-1][-1][1] == c[2]:
            runs[-1].append(c)
        else:
            runs.append([c])
    return runs


def taken_back(level, eng):
    """The steps where the world's preempted request waited (it would go first: the head is not known there)."""
    out = set()
    for r in level:
        if r.copy == eng.gpu and r.preemptions and not r.fail:
            for a, b in zip(r.entries, r.entries[1:]):
                if b[2] < a[2] + a[1]:
                    out.update(range(a[0] + 1, b[0]))
    return out


def expected_align(level, eng, g, ttft_list):
    """Section 7 from the world's own records: the budget each chunk had at its turn, the chunks it rounded down, the
    heads it held back."""
    reqs = [r for r in level if r.copy == g and not r.fail]
    unused = {st["k"]: BUDGET - st["tok"] for st in eng.steps}
    waiting_back = taken_back(level, eng)
    acc = collections.Counter(dict.fromkeys(
        ("prefill_chunks", "shortened_chunks", "held_back_steps", "tokens_not_taken", "extra_steps",
         "requests_affected", "affected_in_slowest_ttft"), 0))
    per_request = {}
    for r in reqs:
        held = {k: unused[k] for k, b in r.hold_log if k not in waiting_back and 0 < unused[k] < BLOCK}
        hit, before_r = False, dict(acc)
        for j, run in enumerate(world_runs(r)):
            hits = held if j == 0 else {}
            target, pos, pos_cf, end_k = run[-1][2] + run[-1][1], run[0][2], run[0][2], None
            by_k = {c[0]: c for c in run}
            for k in range(min([run[0][0]] + list(hits)), run[-1][0] + 1):
                allowance = 0
                if k in by_k:
                    _, s, before, raw, budget = by_k[k]
                    acc["prefill_chunks"] += 1
                    if s < raw:
                        acc["shortened_chunks"] += 1
                        acc["tokens_not_taken"] += min(r.P - before, budget) - s
                        hit = True
                    allowance, pos = budget, before + s
                elif k in hits:
                    acc["held_back_steps"] += 1
                    acc["tokens_not_taken"] += hits[k]
                    allowance, hit = hits[k], True
                if end_k is None:
                    pos_cf += min(allowance, target - pos_cf)
                    end_k = k if pos_cf >= target else None
            acc["extra_steps"] += run[-1][0] - end_k
        if hit:
            acc["requests_affected"] += 1
            acc["affected_in_slowest_ttft"] += r.i in ttft_list
            per_request[r.i] = {k: acc[k] - before_r[k] for k in ("shortened_chunks", "held_back_steps",
                                                                   "tokens_not_taken", "extra_steps")}
    ranks = {k for r in reqs for k, _, _ in r.entries}
    acc["unexplained_steps"] = sum(1 for k in waiting_back & ranks if 0 < unused[k] < BLOCK)
    acc["cut_short_by_another_limit"] = 0
    return dict(acc, per_request=per_request)


def busy(eng, lo, hi, ks):
    """The GPU's time on the steps ks inside (lo, hi]."""
    out = 0.0
    for j in ks:
        if 0 <= j < len(eng.steps) and "gpu_start" in eng.steps[j]:
            a = eng.steps[j]["gpu_start"]
            out += max(0.0, min(a + eng.steps[j]["D"], hi) - max(a, lo))
    return out


def chain_truth(r, eng):
    """In the chained world without events, per window: the cpu the program counts from the CPU-bound intervals holding
    the request (its model exact), the GPU's true idle time there, the GPU time of the request's next step inside its
    queue, and the bound of section 5 computed from the world (ms)."""
    st, R = eng.steps, eng.R
    own = {k for k, _, _ in r.entries}
    k1, kf, kl = r.entries[0][0], r.token_steps[0], r.token_steps[-1]
    t1 = max(R[k1 - 1], st[k1]["e0"], r.t_add)

    def cpu_bound(k):
        return st[k]["w1"] - st[k]["w0"] < WAIT_MIN

    def tail(k, lo):
        return max(0.0, R[k] - max(st[k + 1]["e0"], lo)) if k + 1 < len(st) else None
    out = {}
    for w, ks, first in (("ttft", range(k1, kf + 1), t1), ("tpot", range(kf + 1, kl + 1), None)):
        if w == "tpot" and r.O < 2:
            continue
        held = idle = unseen = b_cpu = b_queue = 0.0
        if w == "ttft":
            unseen += busy(eng, r.i1, t1, [k1])
            if cpu_bound(k1 - 1):
                b_queue += min(t1 - r.i1, max(0.0, R[k1 - 1] - max(st[k1]["e0"], r.i1)))
        for k in ks:
            lo = first if k == k1 and first is not None else R[k - 1]
            if k in own and cpu_bound(k):
                rest = R[k] - max(lo, st[k]["e0"])
                cpu = rest - min(rest, st[k]["D"])
                held += max(0.0, st[k]["e0"] - lo) + cpu
                idle += (R[k] - lo) - busy(eng, lo, R[k], [k, k + 1])
                b_cpu += cpu if tail(k, lo) is None else min(cpu, tail(k, lo))
            elif k not in own and cpu_bound(k) and k + 1 in own:
                unseen += busy(eng, lo, R[k], [k + 1])
                b_queue += min(R[k] - lo, tail(k, lo))
        out[w] = tuple(x * 1e3 for x in (held, idle, unseen, b_cpu, b_queue))
    return out


def expected_types(level, engines):
    """Section 8 from the world: per (decode bucket, prefill bucket), the busy and fwd times (ms) of the level's
    steps."""
    cells = collections.defaultdict(list)
    for g, eng in engines.items():
        ranks = {k for r in level if r.copy == g and not r.fail for k, _, _ in r.entries}
        for k in ranks:
            st = eng.steps[k]
            d = bucket(st["decode"], DECODES)
            if d is not None:
                cells[(d, prefill_label(st))].append((busy_of(st) * 1e3,
                                                                     (st["ev"]["F"] - st["ev"]["P"]) * 1e3))
    return cells


def answer_refs(level, engines):
    """The references from the world: per exact number of answers (decode requests), the median fwd and the median busy (ms) of
    the level's steps without prompt reading, both copies, when there are at least 10 of them."""
    groups = collections.defaultdict(list)
    for g, eng in engines.items():
        for k in {k for r in level if r.copy == g and not r.fail for k, _, _ in r.entries}:
            st = eng.steps[k]
            if not st["prefill"] and st["decode"]:
                groups[st["decode"]].append(((st["ev"]["F"] - st["ev"]["P"]) * 1e3, busy_of(st) * 1e3))
    return {d: (percentile([f for f, _ in v], 50), percentile([b for _, b in v], 50)) for d, v in groups.items()
            if len(v) >= 10}


def measured_numbers(level, engines, kind, indexes, refs):
    """The measured sentence from the world: per request of the list, its own steps of the judged time holding
    another request's prefill (mixed), those that count (an answer, a reference; fwd is always there), their median
    ratios; n, m, x (the median of the distinct mixed steps' fwd ratios) and the same median on busy."""
    rows, chosen, n = {}, {}, 0
    for i in indexes:
        r = level[i]
        eng = engines[r.copy]
        kf = r.token_steps[0]
        own = {k: own_prefill(s, b, r.P) for k, s, b in r.entries}
        ks = [k for k, _, _ in r.entries if (k <= kf if kind == "ttft" else k > kf)]
        mixed = [k for k in ks if eng.steps[k]["prefill"] - own[k] > 0]
        counted = [k for k in mixed if eng.steps[k]["decode"] in refs]
        ratios = [((eng.steps[k]["ev"]["F"] - eng.steps[k]["ev"]["P"]) * 1e3 / refs[eng.steps[k]["decode"]][0],
                   busy_of(eng.steps[k]) * 1e3 / refs[eng.steps[k]["decode"]][1]) for k in counted]
        n += bool(mixed)
        rows[i] = {"steps": len(ks), "mixed": len(mixed), "counted": len(counted), "without_fwd": 0,
                   "without_answer": sum(1 for k in mixed if not eng.steps[k]["decode"]),
                   "without_reference": sum(1 for k in mixed if eng.steps[k]["decode"]
                                            and eng.steps[k]["decode"] not in refs)}
        for k, ratio in zip(counted, ratios):
            chosen[(r.copy, k)] = ratio
    fwd = [v[0] for v in chosen.values()]
    busy = [v[1] for v in chosen.values()]
    return rows, n, len(indexes), (percentile(fwd, 50) if fwd else None), (percentile(busy, 50) if busy else None)


# ------------------------------------------------------------------------------------------------ running the program
def run(folder, *extra, cwd=None, env_dirs=None):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    if env_dirs:
        env.update(env_dirs)
    p = subprocess.run([sys.executable, "-I", "-B", PROGRAM, folder] + list(extra), capture_output=True, text=True,
                       cwd=cwd or folder, env=env, timeout=600)
    return p.returncode, p.stdout + p.stderr


def load_doc(folder, name=LEVEL):
    path = os.path.join(folder, "tail_%s.json" % name)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def read_md(folder, name=LEVEL):
    path = os.path.join(folder, "tail_%s.md" % name)
    return open(path).read() if os.path.exists(path) else ""


def check_of(doc, name):
    return next(c for c in doc["checks"] + doc["event_checks"] if c["name"] == name)


def md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def snapshot(root):
    out = {}
    for d, dirs, files in os.walk(root):
        for name in dirs:
            out[os.path.relpath(os.path.join(d, name), root)] = "dir"
        for name in files:
            p = os.path.join(d, name)
            st = os.lstat(p)
            out[os.path.relpath(p, root)] = (st.st_size, st.st_mtime_ns, md5(p))
    return out


def copy_block(src, dst):
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("tail_*"))
    return dst


def edit_lines(path, fn):
    """Rewrite a JSON-lines file: fn(record) returns the record to keep (possibly changed) or None to drop it."""
    with open(path) as f:
        recs = [json.loads(line) for line in f if line.strip()]
    kept = [x for x in (fn(r) for r in recs) if x is not None]
    with open(path, "w") as f:
        f.write("\n".join(json.dumps(r, separators=(",", ":")) for r in kept) + "\n")


def edit_client(folder, fn, name=LEVEL):
    path = os.path.join(folder, name + ".json")
    with open(path) as f:
        c = json.load(f)
    fn(c)
    with open(path, "w") as f:
        json.dump(c, f)


def file_of(folder, prefix, gpu):
    names = sorted(os.listdir(folder))
    return os.path.join(folder, next(n for n in names if n.startswith("%s_gpu%s_" % (prefix, gpu))))


def no_events(folder):
    """The block as the plugin writes it without CUDA events: no "g" lines, cuda_events false."""
    for g in ("0", "1"):
        edit_lines(file_of(folder, "steps", g), lambda x: None if "g" in x else (
            {"h": dict(x["h"], cuda_events=False)} if "h" in x else x))


def no_sentence(md, kind, reason, which="estimated"):
    """The md writes, in place of the measured or estimated sentence of a list, a reason that holds the text."""
    marker = "(no %s %s sentence:" % (which, kind)
    return marker in md and reason in md.split(marker)[1].split("\n")[0]


def program():
    spec = importlib.util.spec_from_file_location("analyze_tail_under_test", PROGRAM)
    prog = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prog)
    return prog


# ---------------------------------------------------------------------------------------------------------- the cases
def test_generator(world):
    level = dict((n, r) for n, _, r in world["levels"])[LEVEL]
    engines = world["engines"]
    case("the generator: two copies, a few hundred requests", len(engines) == 2 and len(level) == 300
         and all(any(r.copy == g for r in level) for g in engines))
    ranks = {g: {k for r in level if r.copy == g and not r.fail for k, _, _ in r.entries} for g in engines}
    bound = {g: sum(1 for k in ranks[g] if engines[g].steps[k]["w1"] - engines[g].steps[k]["w0"] >= WAIT_MIN)
             for g in engines}
    cpu = {g: len(ranks[g]) - bound[g] for g in engines}
    case("the generator: GPU-bound and CPU-bound intervals in each copy", all(bound[g] >= 50 and cpu[g] >= 3
                                                                              for g in engines), (bound, cpu))
    r41, r7, r13 = level[41], level[7], level[13]
    present = {k for k, _, _ in r41.entries}
    absent = [k for k in range(r41.token_steps[0] + 1, r41.token_steps[-1] + 1) if k not in present]
    resumed = [c for c in r41.chunk_log if c[2] == 0][-1]
    case("the generator: a preempted request, absent from steps of its TPOT window, its recompute not rounded",
         r41.preemptions == 1 and len(absent) >= 3 and resumed[1] == resumed[3], (absent, resumed))
    chunks = [(k, s, b) for k, s, b in r7.entries if b < r7.P]
    case("the generator: a chunked prefill over three steps", len(chunks) == 3 and chunks[-1][1] + chunks[-1][2]
         == r7.P and r7.token_steps[0] == chunks[-1][0], chunks)
    case("the generator: a request with one output token, a failed request", r13.O == 1 and len(r13.token_steps) == 1
         and level[150].fail and level[150].n is None)
    idle_in = [r.i for r in level if not r.fail and any(
        engines[r.copy].steps[k]["e0"] > engines[r.copy].R[k - 1]
        for k in range(r.entries[0][0] + 1, r.token_steps[-1] + 1))]
    idle_first = [r.i for r in level if not r.fail and engines[r.copy].steps[r.entries[0][0]]["e0"]
                  > engines[r.copy].R[r.entries[0][0] - 1]]
    case("the generator: idle parts (e0_k > R_{k-1}) at a first step and inside windows", len(idle_in) >= 5
         and len(idle_first) >= 2, (len(idle_in), len(idle_first)))
    waits = [r.t_add - r.i1 for r in level if not r.fail]
    case("the generator: requests wait for the engine's loop after the input thread had them ready",
         sum(1 for w in waits if w > 0.0005) >= 50 and min(waits) >= 0, sum(1 for w in waits if w > 0.0005))
    rounded = sum(1 for r in level for c in r.chunk_log if c[1] < c[3])
    holds = sum(len(r.hold_log) for r in level)
    extra = [g for g in engines if expected_align(level, engines[g], g, set())["extra_steps"] > 0]
    case("the generator: the align mode rounds chunks down, holds admissions back, and costs a step somewhere",
         rounded >= 10 and holds >= 2 and extra and level[9].hold_log and level[11].hold_log,
         (rounded, holds, extra, level[9].hold_log, level[11].hold_log))
    early, kinds = [], collections.Counter()
    for g, eng in engines.items():
        lines = [json.loads(x) for x in eng.writer.lines]
        at = {("g" if "g" in x else "k", x.get("g", x.get("k"))): j for j, x in enumerate(lines)
              if "g" in x or "k" in x}
        early += [(g, k) for (kind, k), j in at.items() if kind == "g" and j < at[("k", k)]]
        kinds.update("empty" if st["ev"]["empty"] else "chained" for st in eng.steps if "ev" in st
                     and st["ev"]["empty"] is not None)
    case("the generator: the stream is empty at some steps and not at others, and a \"g\" line comes before its "
         "step's line (the plugin saw F_k before the bookkeeping of k-1 ended)", early and kinds["empty"] >= 10
         and kinds["chained"] >= 100, (early[:3], kinds))
    late = [r.i for r in level if not r.fail and r.i != 60
            and r.t_first < engines[r.copy].steps[r.token_steps[0]]["u1"]]
    case("the generator: every first token reaches the client after the engine's update of its step, but request 60's",
         not late and level[60].t_first < engines[level[60].copy].steps[level[60].token_steps[0]]["u1"], late[:5])


def test_good(work, world):
    folder = os.path.join(work, "good", "block_02_c-tail")
    os.makedirs(os.path.dirname(folder))
    write_block(folder, world)
    shutil.copytree(folder, os.path.join(work, "pristine"))
    rc, out = run(folder)
    doc = load_doc(folder)
    case("good block: exit code 0, every check holds (sections 4 and 9)", rc == 0 and doc and doc["all_checks_hold"]
         and len(doc["event_checks"]) == 7, out[-1500:])
    if not doc:
        return
    level = dict((n, r) for n, _, r in world["levels"])[LEVEL]
    engines = world["engines"]
    case("good block: the step model recovers a, b, c (R2 = 1) and serves", fit_exact(doc), doc["step_models"])
    idle = [x["idle_after_waited"] for x in doc["gpu_events"]["copies"].values()]
    case("good block: idle_k is about 0 where a step was launched before the previous result and that wait waited "
         "(the event's 2 us), every step placed", all(x["n"] > 100 and x["at_or_above_wait_min"] == 0
                                                                    and abs(x["max_ms"] - EV_LAT * 1e3) < 1e-6
                                            for x in idle) and all(
        x["with_g_line_not_placed"] == 0 and x["placed_anchored"] >= 10 for x in doc["gpu_events"]["copies"].values()),
         idle)
    ev, want = doc["gpu_events"]["copies"], {}
    for g, eng in engines.items():
        prep = {"gpu_bottleneck_at_launch": [], "stream_empty_at_launch": [], "other": []}
        for k in sorted({k for r in level if r.copy == g and not r.fail for k, _, _ in r.entries}):
            st, prev = eng.steps[k], eng.steps[k - 1]
            exact = prev["w1"] - prev["w0"] >= WAIT_MIN and st["e0"] <= prev["w1"]
            state = "gpu_bottleneck_at_launch" if exact else "stream_empty_at_launch" if st["ev"]["empty"] else "other"
            prep[state].append(((st["ev"]["P"] - st["ev"]["D"]) * 1e3, (st["ev"]["F"] - st["ev"]["P"]) * 1e3))
        want[g] = {c: (len(v), max(x for x, _ in v) if v else None,
                       sum(x for x, _ in v) / sum(f for _, f in v) if v else None) for c, v in prep.items()}
    got = {g: {c: (d["n"], d.get("max"), d["share_of_fwd"]) for c, d in x["busy_minus_fwd_ms"].items()}
           for g, x in ev.items()}
    near = lambda a, b, tol: (a is None and b is None) or (a is not None and b is not None and abs(a - b) < tol)  # noqa: E731
    case("good block: the information: R_k minus the placed end is 0 at the waited steps (no drift), "
         "the longest chain placed without an anchor, and busy - fwd by the state at the step's launch (the GPU the "
         "bottleneck, the stream empty, other) with its share of fwd, as the world ran them", all(
             x["r_minus_placed_end_ms"]["n"] > 100 and abs(x["r_minus_placed_end_ms"]["min"]) < 1e-6
             and abs(x["r_minus_placed_end_ms"]["max"]) < 1e-6 and x["longest_chain"]["steps"] > 5
             and x["longest_chain"]["s"] > 0.1 for x in ev.values())
         and all(sorted(got[g]) == sorted(want[g]) and got[g][c][0] == want[g][c][0]
                 and near(got[g][c][1], want[g][c][1], 1e-6) and near(got[g][c][2], want[g][c][2], 1e-9)
                 for g in want for c in want[g])
         and all(want[g]["stream_empty_at_launch"][0] >= 10 and want[g]["gpu_bottleneck_at_launch"][0] >= 100
                 for g in want), (got, want))
    worst, worst_sum, bad = compare_level(doc, level, engines)
    case("lines to 0.01 ms: every request's windows measured, their TTFT and TPOT lines exact", not bad and all(
        x["rules"]["ttft"] == "measured" for x in doc["requests"] if x["ttft_lines_ms"]), "worst %.6f ms; %s" % (
        worst, bad[:5]))
    case("sums: the lines add up to the client's TTFT and TPOT windows", worst_sum < 1e-5, worst_sum)
    test_rare(doc, level, engines)
    test_lists(doc, level, engines, folder, world)
    test_beside(doc, level, engines)
    test_types(doc, level, engines, folder)
    sm = doc["server_measures"]
    case("server measures: the server's queue time and TTFT against the step lines, as the world made them",
         abs(sm["queue"]["p50_ms"] + 0.05) < 1e-6 and abs(sm["ttft"]["p50_ms"] + 0.02) < 1e-6
         and sm["queue"]["n"] == 299 and "the server's own measures against the step lines" in read_md(folder), sm)


def fit_exact(doc):
    return all(m["available"] and m["serves"] and abs(m["a_ms"] - TRUE["a"] * 1e3) < 1e-6 and
               abs(m["b_ms_per_prefill_token"] - TRUE["b"] * 1e3) < 1e-9 and
               abs(m["c_ms_per_decode_request"] - TRUE["c"] * 1e3) < 1e-6 and m["r2"] > 1 - 1e-9
               for m in doc["step_models"].values())


def test_rare(doc, level, engines):
    by_i = {x["i"]: x for x in doc["requests"]}
    r41, g41 = level[41], by_i[41]
    exp_t, exp_p = expected_lines(r41, engines[r41.copy])
    case("rare: the preempted request, its absent steps in queue", g41["server"]["preemptions"] == 1 and
         g41["tpot_lines_ms"]["queue"] > 1.0 and abs(g41["tpot_lines_ms"]["queue"] - exp_p["queue"] * 1e3) < TOL_MS,
         g41["tpot_lines_ms"])
    g13 = by_i[13]
    tp = doc["lists"]["tpot"]
    case("rare: the one-token request has no TPOT and is counted", g13["tpot_ms"] is None and g13["flags"]["no_tpot"]
         and g13["ttft_lines_ms"] is not None and tp["fewer_than_2_output_tokens"] == 1 and 13 not in tp["indexes"]
         and tp["with_value"] == 298)
    g7 = by_i[7]
    case("rare: the three-step prefill", g7["steps"]["kf"] - g7["steps"]["k1"] >= 2 and g7["ttft_lines_ms"]["gpu"]
         > 3 * TRUE["a"] * 1e3 and g7["copy"] == "1", g7["steps"])
    g150 = by_i[150]
    case("rare: the failed request has no lines and is not required", not g150["completed"] and
         g150["ttft_lines_ms"] is None and check_of(doc, "joined")["count"].startswith("299/299"))
    g60, r60 = by_i[60], level[60]
    book = engines[r60.copy].steps[r60.token_steps[0]]
    case("rare: a first token before the end of its step's bookkeeping: routing back negative, to unattributed, "
         "flagged, the bookkeeping in cpu, no order violation", g60["flags"]["routing_back_negative"] and
         g60["ttft_lines_ms"]["routing_back"] == 0 and abs(g60["ttft_lines_ms"]["unattributed"] + 0.2) < TOL_MS
         and not g60["flags"]["order_violations"] and book["u1"] - book["w1"] > 0.0003, g60["ttft_lines_ms"])
    waits = [(abs(by_i[r.i]["loop_wait_ms"] - (r.t_add - r.i1) * 1e3), abs(by_i[r.i]["prep_ms"] - (r.i1 - r.i0) * 1e3))
             for r in level if not r.fail]
    case("rare: each request's wait for the engine's loop and its preparation", max(max(w) for w in waits) < 1e-6)


def table_rows(md):
    return re.findall(r"^\| (routing|queue|batching|gpu|cpu|unattributed) \| (\S+) \| (\S+) \|$", md, re.M)


def test_lists(doc, level, engines, folder, world):
    md = read_md(folder)
    ok, detail = True, []
    for kind in ("ttft", "tpot"):
        chosen, shares, sentence = expected_list(level, engines, kind)
        got = doc["lists"][kind]
        # shares to 1e-3 points: the arrival comes from wall-clock floats near 1.8e9 s (resolution about 0.24 us)
        same = (got["indexes"] == chosen and got["size"] == 3 and got["sentence"] == sentence and sentence in md
                and all(abs(got["shares_pct"][s] - shares[s]) < 1e-3 for s in shares)
                and got["measured_windows"] == 3 and got["no_sentence"] is None)
        ok = ok and same
        detail.append((kind, chosen, got["indexes"], sentence, got["sentence"]))
    order = [md.find(x) for x in ("## Measured: the GPU time", "### The measured sentences", "## Estimate: the 1% "
                                  "slowest requests by TTFT", "## Estimate: the 1% slowest requests by TPOT",
                                  "## Beside the tables", "## The estimated sentences", "## GPU events", "## Checks",
                                  "## Step model", "## Notes")]
    case("lists and sentences: the 1% lists, their shares, the sentences, the md's order", ok and order == sorted(order)
         and -1 not in order, (detail, order))
    rows = table_rows(md)
    want = [(s, floor_tenth(doc["lists"][kind]["shares_pct"][s]),
             floor_tenth((doc["lists"][kind]["median_shares_pct"] or {}).get(s)))
            for kind in ("ttft", "tpot") for s in ("routing", "queue", "batching", "gpu", "cpu", "unattributed")]
    case("lists: the table rounds down to the tenth, like the sentence, and never shows -0.0", rows == want
         and len(rows) == 12 and not any("-0.0" in x for row in rows for x in row[1:]), (rows, want))
    medians = []
    for kind in ("ttft", "tpot"):
        vals = sorted((x["%s_ms" % kind], x["i"]) for x in doc["requests"] if x["%s_ms" % kind] is not None)
        medians.append((doc["lists"][kind]["median_request"], vals[(len(vals) - 1) // 2][1], len(vals)))
    case("lists: the median request is the lower median (298 TPOT values: an even count)",
         all(a == b for a, b, _ in medians) and medians[1][2] % 2 == 0, medians)
    lists = doc["lists"]
    case("lists: the requests over the limit (settings.json slo_ms)", lists["ttft"]["over_limit"] == 1
         and lists["tpot"]["over_limit"] == 1 and abs(lists["ttft"]["limit_ms"] - world["slo"]["ttft"]) < 1e-9
         and abs(lists["tpot"]["limit_ms"] - world["slo"]["tpot"]) < 1e-9
         and re.search(r"Over the limit \(a TTFT above [0-9.]+ ms\): 1 of the 3 requests of the list\.", md),
         (lists["ttft"]["over_limit"], lists["tpot"]["over_limit"]))
    margins = [(lists[k]["margin"]["batching_low_pct"], lists[k]["shares_pct"]["batching"],
                lists[k]["margin"]["batching_high_pct"]) for k in ("ttft", "tpot")]
    case("lists: the margin is b plus or minus two standard errors (0 here: batching itself), and no bound is needed "
         "when every window is measured", all(abs(lo - b) < 1e-6 and abs(hi - b) < 1e-6 for lo, b, hi in margins)
         and md.count("Bound: none needed, every window with lines is measured.") == 2, margins)
    by_i = {x["i"]: x for x in doc["requests"]}
    slow = set(lists["ttft"]["indexes"] + lists["tpot"]["indexes"])
    good = True
    for i in slow:
        r, at = level[i], by_i[i].get("copies_at_send")
        for g, eng in engines.items():
            before = [st for st in eng.steps if st["s1"] <= r.t_send]
            want = {"k": before[-1]["k"], "nw": before[-1]["nw"], "nr": before[-1]["nr"]} if before else None
            have = None if not at or at.get(g) is None else {x: at[g][x] for x in ("k", "nw", "nr")}
            good = good and have == want
    case("copies at send: nw and nr of both copies' last step before t_send", good and len(slow) >= 3)


def test_beside(doc, level, engines):
    ttft_list = set(doc["lists"]["ttft"]["indexes"])
    prep_ok, sched_ok, align_ok, detail = True, True, True, []
    for g, eng in engines.items():
        reqs = [r for r in level if r.copy == g and not r.fail]
        got = doc["preparation_ms"][g]
        prep = [(r.i1 - r.i0) for r in reqs]
        prep_ok = prep_ok and got["n"] == len(prep) and all(
            abs(got[q] - percentile(prep, p) * 1e3) < 1e-6 for q, p in (("p50", 50), ("p90", 90), ("p99", 99)))
        ranks = sorted({k for r in reqs for k, _, _ in r.entries})
        times = [eng.steps[k]["s1"] - eng.steps[k]["s0"] for k in ranks]
        got = doc["align_mode"][g]["schedule_ms"]
        sched_ok = sched_ok and got["n"] == len(times) and abs(got["total"] - sum(times) * 1e3) < 1e-6 and all(
            abs(got[q] - percentile(times, p) * 1e3) < 1e-6 for q, p in (("p50", 50), ("p90", 90), ("p99", 99)))
        want = expected_align(level, eng, g, ttft_list)
        want_req = want.pop("per_request")
        have = {k: doc["align_mode"][g][k] for k in want}
        have_req = {x["i"]: x["align_mode"] for x in doc["requests"] if x["align_mode"] is not None and x["copy"] == g}
        align_ok = align_ok and have == want and have_req == want_req
        differ = sorted(i for i in set(want_req) | set(have_req) if want_req.get(i) != have_req.get(i))
        detail.append((g, want, have, differ))
    case("beside: the engine's preparation i1 - i0 per copy", prep_ok)
    case("beside: schedule()'s time per copy (count, total, 50th, 90th, 99th percentiles)", sched_ok)
    case("beside: the align mode's chunks shortened and held back, tokens not taken, extra steps, per copy and per request, as "
         "the world rounded them", align_ok and all(d[1]["shortened_chunks"] > 0 for d in detail), detail)


def test_types(doc, level, engines, folder):
    """Section 8 against the world: the tables by step type (busy and fwd), the steps of the slowest requests, and the
    measured sentence."""
    cells = expected_types(level, engines)
    ty, bad = doc["step_types"], []
    for row in ty["rows"]:
        for p, c in row["cells"].items():
            v = cells.get((row["decodes"], p), [])
            busy, fwd = [b for b, _ in v], [f for _, f in v]
            if c["n"] != len(v) or c["n_fwd"] != len(fwd) or (v and (
                    abs(c["p50_ms"] - percentile(busy, 50)) > 1e-6 or abs(c["p95_ms"] - percentile(busy, 95)) > 1e-6
                    or abs(c["fwd_p50_ms"] - percentile(fwd, 50)) > 1e-6
                    or abs(c["fwd_p95_ms"] - percentile(fwd, 95)) > 1e-6)):
                bad.append((row["decodes"], p, c, len(v)))
        mixed = [v for (d, p), vals in cells.items() if d == row["decodes"] and p != "0" for v in vals]
        if row["mixed_all"]["n"] != len(mixed):
            bad.append((row["decodes"], "mixed_all", row["mixed_all"]["n"], len(mixed)))
    filled = sum(1 for v in cells.values() if v)
    no_dec = sum(1 for g, eng in engines.items() for k in {k for r in level if r.copy == g and not r.fail
                                                           for k, _, _ in r.entries} if eng.steps[k]["decode"] == 0)
    case("section 8: the busy and fwd times of the steps by type, cell by cell, as the world ran them", not bad
         and filled >= 6 and ty["counts"]["without_decodes"] == no_dec and ty["counts"]["without_g_line"] == 0
         and ty["counts"]["without_fwd"] == 0, bad[:4])
    refs = answer_refs(level, engines)
    md, bad, seen = read_md(folder), [], []
    for kind in ("ttft", "tpot"):
        lst = doc["lists"][kind]
        rows, n, m, x, x_busy = measured_numbers(level, engines, kind, lst["indexes"], refs)
        for row in lst["steps"]["rows"]:
            for key, v in rows[row["i"]].items():
                if row[key] != v:
                    bad.append((kind, row["i"], key, row[key], v))
        tot = lst["steps"]["totals"]
        want = ("Among the 1%% slowest requests by %s, %d of %d shared at least one step with the reading of another "
                "request's prompt; on the GPU, such mixed steps lasted %.1f times as long as steps without prompt "
                "reading that held the same number of answers (median)." % (
                    kind.upper(), n, m, math.floor(x * 10 + 1e-9) / 10))
        seen.append((n, m, x, tot["x"], tot["x_busy"]))
        if tot["n"] != n or tot["m"] != m or abs(tot["x"] - x) > 1e-9 * x \
                or abs(tot["x_busy"] - x_busy) > 1e-9 * x_busy or lst["measured_sentence"] != want or want not in md:
            bad.append((kind, tot, n, m, x, x_busy, lst["measured_sentence"], want))
    case("section 8: the steps of the slowest requests (mixed when they hold another request's prefill), and the "
         "measured sentence word for word: x the median of the distinct mixed steps' ratios fwd over the median "
         "fwd of the steps without prompt reading holding exactly as many answers (at least 10, both copies), rounded "
         "down to the tenth; the same ratios on busy beside", not bad and all(n for n, _, _, _, _ in seen),
         (bad[:3], seen))
    off, groups = references_off(doc, level, engines, refs)
    case("section 8: the json's references of the measured sentence, per exact number of answers, are the "
         "world's: the median fwd and busy of the steps without prompt reading and their number, no median under 10; "
         "the threshold is in the constants, the earlier single reference is gone", not off and len(refs) >= 3
         and groups > len(refs) and doc["constants"].get("reference_min_steps") == 10
         and "decode_only_median_ms" not in doc["step_types"], (off[:4], len(refs), groups))


def references_off(doc, level, engines, refs, scale=1.0):
    """The numbers of answers whose reference in the json (median fwd and busy in ms, number of steps) is not the
    world's (refs, from answer_refs, times scale, the GPU's clock), and the number of the world's groups; a group of
    fewer than 10 steps has no median."""
    groups = collections.Counter(eng.steps[k]["decode"] for g, eng in engines.items()
                                 for k in {k for r in level if r.copy == g and not r.fail for k, _, _ in r.entries}
                                 if not eng.steps[k]["prefill"] and eng.steps[k]["decode"])
    have, odd = {}, []
    for x in doc.get("answer_references") or []:  # an entry with an odd key is itself off (a case fails, no crash)
        d = x.get("answers")
        if isinstance(d, int) and not isinstance(d, bool) and d not in have:
            have[d] = x
        else:
            odd.append(repr(d))

    def off(d):
        x = have.get(d)
        if x is None or x.get("steps") != groups[d]:
            return True
        f, b = x.get("fwd_p50_ms"), x.get("busy_p50_ms")
        if d not in refs:
            return f is not None or b is not None
        return f is None or b is None or abs(f - refs[d][0] * scale) > 1e-6 or abs(b - refs[d][1] * scale) > 1e-6
    return odd + sorted(d for d in set(groups) | set(have) if off(d)), len(groups)


def test_align_boundary(work, world):
    """A header whose block_size (255) is not the one the world rounded to (256): the rounded chunks no longer end on
    its block boundaries, so they count as cut short by another limit, never as shortened by the align mode."""
    folder = copy_block(os.path.join(work, "pristine"), os.path.join(work, "block_255", "block"))
    for g in ("0", "1"):
        edit_lines(file_of(folder, "steps", g), lambda x: {"h": dict(x["h"], block_size=255)} if "h" in x else x)
    rc, out = run(folder)
    doc = load_doc(folder)
    level = dict((n, r) for n, _, r in world["levels"])[LEVEL]
    rounded = {g: sum(1 for r in level if r.copy == g and not r.fail for c in r.chunk_log if c[1] < c[3])
               for g in ("0", "1")}
    got = {g: (doc["align_mode"][g]["shortened_chunks"], doc["align_mode"][g]["cut_short_by_another_limit"]) for g in ("0", "1")} \
        if doc else None
    case("beside: a chunk cut short off the header's block boundaries is not counted as shortened by the align mode",
         got == {g: (0, rounded[g]) for g in ("0", "1")} and all(rounded.values()), (got, rounded))


def test_align_branches(work, world):
    """The branches of section 7 and the notes that the world never takes."""
    level = dict((n, r) for n, _, r in world["levels"])[LEVEL]
    rounded = {g: sum(1 for r in level if r.copy == g and not r.fail for c in r.chunk_log if c[1] < c[3])
               for g in ("0", "1")}
    folder = copy_block(os.path.join(work, "pristine"), os.path.join(work, "mode_none", "block"))
    for g in ("0", "1"):
        edit_lines(file_of(folder, "steps", g), lambda x: {"h": dict(x["h"], mamba_cache_mode="none")} if "h" in x
                   else x)
    rc, out = run(folder)
    doc = load_doc(folder)
    got = {g: tuple(doc["align_mode"][g][x] for x in ("shortened_chunks", "held_back_steps", "unexplained_steps",
                                               "cut_short_by_another_limit")) for g in ("0", "1")} if doc else None
    case("beside: without the align mode in the header, no chunk is shortened or held back by it", rc == 0
         and got == {g: (0, 0, 0, rounded[g]) for g in ("0", "1")}, (got, rounded))
    folder = copy_block(os.path.join(work, "pristine"), os.path.join(work, "plugin_errors", "block"))
    with open(os.path.join(folder, "plugin_errors_steps_4101.txt"), "w") as f:
        f.write("a stand-in for a plugin's traceback\n")
    rc, out = run(folder)
    case("notes: a plugin_errors file is listed", rc == 0
         and "- plugin error files: plugin_errors_steps_4101.txt" in read_md(folder), out[-400:])
    folder = copy_block(os.path.join(work, "pristine"), os.path.join(work, "few_exact", "block"))
    for g in ("0", "1"):  # every odd step's wait made shorter than WAIT_MIN: many GPU-bound intervals, few exact
        edit_lines(file_of(folder, "steps", g), lambda x: dict(x, w0=x["w1"] - 0.0001) if "k" in x and x["k"] % 2
                   and "w1" in x else x)
    rc, out = run(folder)
    doc = load_doc(folder)
    ms = doc["step_models"].values() if doc else []
    case("no step model: fewer than 50 fitted intervals although 50 or more are GPU-bound; no estimated sentence "
         ", the measured ones written",
         doc and all(not m["available"] and m["fitted_intervals"] < 50 <= m["gpu_bound_intervals"]
                     and m["reason"].startswith("fewer than 50 intervals in the fit") for m in ms)
         and no_sentence(read_md(folder), "TTFT", "no step model for copy 0, 1")
         and all(doc["lists"][k]["measured_sentence"] for k in ("ttft", "tpot")), [dict(m) for m in ms])
    prog = program()

    def step(k, s0, tok):
        st = prog.Step()
        st.k, st.s0, st.s1, st.e0, st.w0, st.w1, st.nw, st.nr, st.tok = k, s0, s0 + 0.001, s0 + 0.001, s0 + 0.002, \
            s0 + 0.003, 0, 0, tok
        st.prefill = st.decode = st.unknown = 0
        return st
    eng = {"entries": {0: [(6, 100, 0, 100, 0)]}, "adds": {0: {"t": 1.0}},
           "steps": {5: step(5, 2.0, BUDGET - 150), 6: step(6, 3.0, 100)}}
    held, unexplained = prog.held_at_admission(eng, BLOCK, BUDGET)
    case("beside: a head that would have fitted the unused budget is unexplained, not held back",
         held == {} and unexplained == {5}, (held, unexplained))
    acc = dict.fromkeys(prog.ALIGN_KEYS, 0)
    eng = {"steps": {10: step(10, 1.0, BUDGET), 11: step(11, 2.0, BUDGET - 48), 12: step(12, 3.0, BUDGET)}}
    hit = prog.measure_run(eng, [(10, 512, 0, 2000, 0), (12, 512, 512, 2000, 100)], {}, BLOCK, BUDGET, True, acc)
    case("beside: a step that holds a request back in the middle of its run (b): its unused budget not taken",
         hit and acc["held_back_steps"] == 1 and acc["tokens_not_taken"] == (2000 - 512) + 48 + (1488 - 512), acc)


def test_chained(work):
    world = build_world(20261126, 300, 3, 37, chain=True, cpu_scale=4.0)  # a slow update one step in three
    folder = os.path.join(work, "chained", "block")
    os.makedirs(os.path.dirname(folder))
    write_block(folder, world)
    rc, out = run(folder)
    doc = load_doc(folder)
    if not doc:
        case("chained GPU: the program runs", False, out[-800:])
        return
    level = dict((n, r) for n, _, r in world["levels"])[LEVEL]
    case("chained GPU: exit code 0, the fit on exactly known durations recovers a, b, c", rc == 0 and fit_exact(doc),
         (doc["step_models"], out[-600:]))
    worst, worst_sum, bad = compare_level(doc, level, world["engines"])
    zero = all(not v["cpu_bound_intervals"] and not v["cpu_may_be_gpu_ms"] and not v["queue_may_be_gpu_ms"]
               for x in doc["requests"] if x["bound_ms"] for v in x["bound_ms"].values() if v)
    case("chained GPU, with the events: every window measured, its lines exact, no bound needed", not bad and zero
         and worst_sum < 1e-5, "worst %.6f ms; %s" % (worst, bad[:4]))
    lost = level[100].token_steps[0]  # a "g" line lost: here the windows under the interval rule meet steps whose
    # busy holds the launch's CPU work, so busy_k and the model's duration differ (the rule takes fwd_k)
    dropped = copy_block(folder, os.path.join(work, "chained_dropped_g", "block"))
    edit_lines(file_of(dropped, "steps", level[100].copy), lambda x: None if x.get("g") == lost else x)
    rc, out = run(dropped)
    doc = load_doc(dropped)
    worst, _, bad = compare_level(doc, level, world["engines"], no_g={level[100].copy: [lost]}) if doc else (
        0, 0, ["no file"])
    rules = collections.Counter(x["rules"]["tpot"] for x in doc["requests"] if x["rules"]) if doc else {}
    case("chained GPU, a \"g\" line lost: the windows under the interval rule use the step's GPU time (fwd_k, else "
         "busy_k) where a step has a \"g\" line, the model where not, every line exact", rc == 0 and not bad
         and rules["interval"] >= 1, (rc, bad[:3], rules))
    folder = copy_block(folder, os.path.join(work, "chained_no_events", "block"))
    no_events(folder)
    rc, out = run(folder)
    doc = load_doc(folder)
    by_i = {x["i"]: x for x in doc["requests"]}
    bad, excess_sum, unseen_sum, formula, inside = [], 0.0, 0.0, [], 0.0
    for r in level:
        if r.fail:
            continue
        eng, own = world["engines"][r.copy], {k for k, _, _ in r.entries}
        inside += sum(busy(eng, eng.R[k - 1], eng.R[k], [k + 1]) for k in range(r.entries[0][0], r.token_steps[-1])
                      if k not in own and k + 1 in own and eng.steps[k]["w1"] - eng.steps[k]["w0"] < WAIT_MIN)
        b = by_i[r.i]["bound_ms"]
        for w, (held, idle, unseen, b_cpu, b_queue) in chain_truth(r, world["engines"][r.copy]).items():
            excess = held - idle
            excess_sum += max(0.0, excess)
            unseen_sum += unseen
            if abs(b[w]["cpu_held_ms"] - held) > 1e-6 or excess > b[w]["cpu_may_be_gpu_ms"] + 1e-6 \
                    or unseen > b[w]["queue_may_be_gpu_ms"] + 1e-6:
                bad.append((r.i, w, round(held, 4), round(idle, 4), round(unseen, 4), b[w]))
            if abs(b[w]["cpu_may_be_gpu_ms"] - b_cpu) > 1e-6 or abs(b[w]["queue_may_be_gpu_ms"] - b_queue) > 1e-6:
                formula.append((r.i, w, round(b_cpu, 6), round(b_queue, 6), b[w]))
    case("chained GPU, without the events: in every window the GPU time counted in cpu and queue stays under the "
         "printed bound", not bad and rc == 2, bad[:3])
    case("chained GPU: the printed bound is section 5's formula, computed from the world", not formula, formula[:3])
    case("chained GPU: the world does put GPU time in cpu, in queue before a first step and inside a window",
         excess_sum > 0.1 and unseen_sum > inside > 0.0001, (excess_sum, unseen_sum, inside))


def test_all_levels(work, world):
    folder = copy_block(os.path.join(work, "pristine"), os.path.join(work, "all_levels", "block"))
    rc, out = run(folder, "--all-levels")
    doc = load_doc(folder, WARMUP)
    warm = dict((n, r) for n, _, r in world["levels"])[WARMUP]
    # the warm-up's exactly known steps are all single decodes (prefills land on an idle engine): no step model there
    no_fit = doc and all(not m["available"] for m in doc["step_models"].values())
    worst, _, bad = compare_level(doc, warm, world["engines"], model=False) if doc else (None, None, ["no file"])
    case("--all-levels: the warm-up analysed, its lines exact (no step model: its fitted steps are all decodes), no "
         "sentence", rc == 0 and doc and no_fit and not bad and load_doc(folder) is not None
         and no_sentence(read_md(folder, WARMUP), "TPOT", "no step model"), (rc, bad[:3], out[-400:]))
    folder2 = copy_block(os.path.join(work, "pristine"), os.path.join(work, "default_levels", "block"))
    run(folder2)
    case("--all-levels: without it, the warm-up is not read", load_doc(folder2, WARMUP) is None
         and load_doc(folder2) is not None)


def test_no_model(work):
    world = build_world(7, 6, 5, 0, tiny=True)
    folder = os.path.join(work, "no_model", "block")
    os.makedirs(os.path.dirname(folder))
    write_block(folder, world)
    rc, out = run(folder)
    doc = load_doc(folder)
    level = world["levels"][0][2]
    if not doc:
        case("no step model: unavailable, batching 0", False, out[-800:])
        return
    worst, worst_sum, bad = compare_level(doc, level, world["engines"], model=False)
    md = read_md(folder)
    case("no step model: unavailable, the windows measured with batching 0, no estimated sentence, and the measured "
         "sentence does not ask for the model", not any(m["available"] for m in doc["step_models"].values())
         and not bad and no_sentence(md, "TTFT", "no step model")
         and "The step model does not serve for copy 0, 1" in md
         and all("no step model" not in " ".join(doc["lists"][k]["measured_no_sentence"] or [])
                 for k in ("ttft", "tpot")), (rc, bad[:3], out[-600:]))
    co = check_of(doc, "events_pairs")
    case("a level with fewer than 100 pairs of each kind: \"not enough pairs\", written as such, not a failure "
         "(section 9), exit code 0", rc == 0 and co["ok"] and all(
             not p["enough"] for x in co["detail"]["copies"].values() for p in x["pairs"].values()),
         (rc, co["count"]))
    case("no slo_ms in settings.json: limit unknown", doc["lists"]["ttft"]["limit_ms"] is None
         and "limit unknown" in md)
    folder = copy_block(folder, os.path.join(work, "no_model_no_events", "block"))
    no_events(folder)
    rc, out = run(folder)
    doc = load_doc(folder)
    cpu_bound = sum(1 for r in level for k, _, _ in r.entries
                    if world["engines"][r.copy].steps[k]["w1"] - world["engines"][r.copy].steps[k]["w0"] < WAIT_MIN)
    worst, worst_sum, bad = compare_level(doc, level, world["engines"], model=False, no_g="all")
    unatt = sum(x["ttft_lines_ms"]["unattributed"] + (x["tpot_lines_ms"] or {}).get("unattributed", 0)
                for x in doc["requests"])
    case("no step model, no events: the rest of CPU-bound intervals is unattributed", rc == 2 and not bad
         and cpu_bound > 0 and unatt > 1.0, (rc, bad[:3], cpu_bound, unatt))


def test_interval_rule(work, world):
    """No "g" line at all: every window follows the interval rule with the step model (section 2)."""
    folder = copy_block(os.path.join(work, "pristine"), os.path.join(work, "no_events", "block"))
    no_events(folder)
    rc, out = run(folder)
    doc = load_doc(folder)
    level = dict((n, r) for n, _, r in world["levels"])[LEVEL]
    worst, worst_sum, bad = compare_level(doc, level, world["engines"], no_g="all") if doc else (0, 0, ["no file"])
    md = read_md(folder)
    ev = doc["gpu_events"]["copies"] if doc else {}
    case("interval rule: without \"g\" lines every window follows it, its lines exact; the presence check fails and "
         "the md says how many steps had none", rc == 2 and not bad and not check_of(doc, "events_presence")["ok"]
         and all(ev[g]["without_g_line"] == ev[g]["steps_of_level"] > 0 for g in ev)
         and "windows measured from the events: TTFT 0, TPOT 0" in md and no_sentence(md, "TTFT", "events_presence"),
         (rc, bad[:3]))


def test_dropped_g(work, world):
    """One "g" line lost in the middle of the level (a CUDA error): the steps chained after it are not placed until the
    stream is empty again; the windows that hold them follow the interval rule, the step's GPU time (fwd_k, else
    busy_k) where a step has a "g" line, the model where not."""
    level = dict((n, r) for n, _, r in world["levels"])[LEVEL]
    r20 = level[20]
    eng = world["engines"][r20.copy]
    lost = r20.token_steps[0]
    folder = copy_block(os.path.join(work, "pristine"), os.path.join(work, "dropped_g", "block"))
    edit_lines(file_of(folder, "steps", r20.copy), lambda x: None if x.get("g") == lost else x)
    rc, out = run(folder)
    doc = load_doc(folder)
    worst, worst_sum, bad = compare_level(doc, level, world["engines"], no_g={r20.copy: [lost]}) if doc else (
        0, 0, ["no file"])
    rules = collections.Counter(x["rules"]["ttft"] for x in doc["requests"] if x["rules"]) if doc else {}
    unplaced = len(set(st["k"] for st in eng.steps if "ev" in st) - world_placed(eng, frozenset([lost]))) - 1
    ev = doc["gpu_events"]["copies"][r20.copy] if doc else {}
    case("a dropped \"g\" line: the windows that need it or the steps chained after it follow the interval rule, the "
         "others stay measured, every line exact", rc == 0 and not bad and rules["interval"] >= 1
         and rules["measured"] >= 250 and ev["without_g_line"] == 1 and unplaced >= 1, (rc, bad[:3], rules, unplaced))


def test_events_checks(work, world):
    """Section 9: each of (a) to (g) fails on its own defect, the others holding; a doubled line
    and an err on one isolated line before the level are reported, not failed; an error before the level written as
    the plugin writes it fails (f)."""
    level = dict((n, r) for n, _, r in world["levels"])[LEVEL]
    ranks0 = sorted({k for r in level if r.copy == "0" and not r.fail for k, _, _ in r.entries})
    ranks1 = sorted({k for r in level if r.copy == "1" and not r.fail for k, _, _ in r.entries})
    gone = set(ranks0[10:10 + len(ranks0) // 50 + 1])  # about 2% of copy 0's steps of the level

    def broken_events(name, fn, fails, copy="0", base="pristine"):
        folder = copy_block(os.path.join(work, base), os.path.join(work, "events_" + name, "block"))
        edit_lines(file_of(folder, "steps", copy), fn)
        rc, out = run(folder)
        doc = load_doc(folder)
        states = {c["name"]: c["ok"] for c in doc["event_checks"]} if doc else {}
        md = read_md(folder)
        case("events' checks: %s: %s fails, the others hold, exit code 2, no sentence and the reason"
             % (name, fails), rc == 2 and states and not states[fails]
             and all(v for k, v in states.items() if k != fails)
             and "| %s |" % fails in md.split("## GPU events")[1].split("## Checks")[0]
             and all(no_sentence(md, kind, fails, which) for kind in ("TTFT", "TPOT")
                     for which in ("estimated", "measured")), (rc, states))
        return doc
    broken_events("(a) 2% of copy 0's g lines lost", lambda x: None if x.get("g") in gone else x, "events_presence")
    steps0 = {st["k"]: st for st in world["engines"]["0"].steps}
    one = min((k for k in ranks0 if steps0[k]["ev"]["empty"]), key=lambda k: steps0[k]["ev"]["seen"]
              - steps0[k]["ev"]["F"])

    def too_long(x):  # 0.05 ms longer than e0 to seen: the drift moves by little
        if x.get("g") == one:
            return dict(x, busy=(x["seen"] - steps0[one]["e0"]) * 1000.0 + 0.05)
        return x
    broken_events("(b) a busy time longer than e0 to seen", too_long, "events_busy")
    two, three = ranks0[60], ranks0[80]
    broken_events("(e) a fwd above its busy", lambda x: dict(x, fwd=x["busy"] + 0.01) if x.get("g") == two else x,
                  "events_fwd")
    lost = set(ranks1[::50])  # about 2% of copy 1's g lines of the level without fwd
    doc = broken_events("(e) fwd missing on 2% of copy 1's g lines", lambda x: dict(x, fwd=None) if x.get("g") in lost
                        else x, "events_fwd", copy="1")
    worst, _, bad = compare_level(doc, level, world["engines"], no_fwd={"1": lost}) if doc else (0, 0, ["no file"])
    ev = doc["gpu_events"]["copies"]["1"] if doc else {}
    case("fwd missing on some g lines: those steps' GPU time is busy, counted; every line exact", not bad
         and ev["with_g_line_without_fwd"] == len(lost), (bad[:3], ev.get("with_g_line_without_fwd")))
    broken_events("(f) an err on a g line of the level", lambda x: dict(x, err=1) if x.get("g") == ranks0[-1] else x,
                  "events_err")
    first_err = max(k for k in steps0 if "ev" in steps0[k] and k < ranks0[0])  # a step before the level
    broken_events("(f) an error before the level, err on every later g line as the plugin writes it",
                  lambda x: dict(x, err=1) if "g" in x and x["g"] >= first_err else x, "events_err")
    broken_events("(g) a negative idle", lambda x: dict(x, idle=-0.001) if x.get("g") == three else x, "events_idle")

    def idle_off(x):
        return dict(x, idle=x["idle"] + 2.0) if "g" in x and x["idle"] is not None and x["g"] % 2 == 0 else x
    folder = copy_block(os.path.join(work, "pristine"), os.path.join(work, "events_idle", "block"))
    edit_lines(file_of(folder, "steps", "0"), idle_off)
    rc, out = run(folder)
    doc = load_doc(folder)
    co = check_of(doc, "events_pairs") if doc else None
    case("events' checks: (c) idle times 2 ms off on half the steps: the pairs check fails (fewer than 95% of the "
         "waited pairs within 1 ms), and the control counts them; no sentence and the reason", rc == 2 and co
         and not co["ok"] and co["detail"]["copies"]["0"]["pairs"]["waited"]["within_share"] < 0.95
         and not co["detail"]["copies"]["0"]["steps_busy_outside_e0_seen"]
         and doc["gpu_events"]["copies"]["0"]["idle_after_waited"]["at_or_above_wait_min"] >= 100
         and all(no_sentence(read_md(folder), kind, "events_pairs", which) for kind in ("TTFT", "TPOT")
                 for which in ("estimated", "measured")), co and co["count"])
    folder = copy_block(os.path.join(work, "pristine"), os.path.join(work, "events_doubled", "block"))
    path = file_of(folder, "steps", "1")
    with open(path) as f:
        recs = [json.loads(x) for x in f if x.strip()]
    doubled = next(x for x in recs if "g" in x and x["g"] == ranks1[5])
    early = next(x for x in recs if "g" in x and x["g"] < ranks1[0])
    early["err"] = 2  # a form the plugin never writes: it puts err on every line after its first error
    with open(path, "w") as f:
        f.write("\n".join(json.dumps(x, separators=(",", ":")) for x in recs + [doubled]) + "\n")
    rc, out = run(folder)
    doc = load_doc(folder)
    ev = doc["gpu_events"]["copies"]["1"] if doc else {}
    case("events' checks: a \"g\" line written twice is reported and its step has none; an err on one isolated line "
         "before the level (a form the plugin never writes) is printed, not failed; every check holds", rc == 0
         and ev["plugin_event_errors"] == 2 and ev["duplicate_g_lines"] == 1 and ev["without_g_line"] == 1
         and doc["inputs"]["engines"]["1"]["duplicate_g_lines"] == 1, (rc, ev, out[-600:]))


def test_noise(work):
    """A long level (more than 30 s of waited steps) with realistic noise on the events: the result in hand 0
    to 0.35 ms after the step's work ends while F_k comes 0.05 ms after it, the GPU's clock 20 ppm fast. Every check
    holds, the drift is measured; the information shows the noise; then busy times 0.2% long fail (d) alone."""
    world = build_world(20261201, 2600, 23, 37, ev_noise=True)
    folder = os.path.join(work, "noise", "block")
    os.makedirs(os.path.dirname(folder))
    write_block(folder, world)
    rc, out = run(folder)
    doc = load_doc(folder)
    if not doc:
        case("realistic noise: the program runs", False, out[-600:])
        return
    states = {c["name"]: c["ok"] for c in doc["checks"] + doc["event_checks"]}
    copies = check_of(doc, "events_drift")["detail"]["copies"]
    gaps = [x["r_minus_placed_end_ms"] for x in doc["gpu_events"]["copies"].values()]
    case("realistic noise: every check holds (no false failure), the drift measured over more than 30 s of waited "
         "steps, R_k minus the placed end within the noise", rc == 0 and all(states.values()) and all(
             x["drift"] is not None and x["drift_t_ms"] >= 30000 for x in copies.values()) and all(
             g["n"] > 1000 and -0.07 < g["min"] and g["max"] < 0.31 and g["beyond_0_5_ms"] == 0 for g in gaps),
         (rc, [k for k, v in states.items() if not v], gaps))
    level = dict((n, r) for n, _, r in world["levels"])[LEVEL]
    refs, seen = answer_refs(level, world["engines"]), []
    for kind in ("ttft", "tpot"):
        tot = doc["lists"][kind]["steps"]["totals"]
        _, n, m, x, x_busy = measured_numbers(level, world["engines"], kind, doc["lists"][kind]["indexes"], refs)
        seen.append((tot["x"], x, tot["x_busy"], x_busy))
    case("realistic noise: the measured x on fwd and its busy ratios beside, which differ here, as the world gives "
         "them (the 20 ppm cancel in the ratios)", all(abs(a - b) < 1e-6 * b and abs(c - d) < 1e-6 * d
                                                       and abs(b - d) > 1e-3 for a, b, c, d in seen), seen)
    off, _ = references_off(doc, level, world["engines"], refs, 1.0 + EV_PPM)
    medians = [(x.get("fwd_p50_ms"), x.get("busy_p50_ms")) for x in doc.get("answer_references") or []
               if x.get("fwd_p50_ms") is not None and x.get("busy_p50_ms") is not None]
    case("realistic noise: the json's references are the world's, on the GPU's clock (20 ppm fast), where their "
         "fwd and busy medians differ", not off and medians and any(b - f > 1e-3 for f, b in medians),
         (off[:4], medians[:4]))
    nulled = copy_block(folder, os.path.join(work, "noise_null_idle", "block"))
    ranks0 = sorted({k for r in level if r.copy == "0" and not r.fail for k, _, _ in r.entries})
    gone = set(ranks0[5::100])  # about 1% of copy 0's lines: idle null, as after a CUDA error at a record
    edit_lines(file_of(nulled, "steps", "0"), lambda x: dict(x, idle=None, empty=None) if x.get("g") in gone else x)
    rc, out = run(nulled)
    doc = load_doc(nulled)
    states = {c["name"]: c["ok"] for c in doc["checks"] + doc["event_checks"]} if doc else {}
    dr = check_of(doc, "events_drift")["detail"]["copies"]["0"] if doc else {}
    case("realistic noise, idle null on 1% of the lines (a CUDA error at a record): runs and pairs break there, every "
         "check holds, the drift still measured", rc == 0 and all(states.values()) and dr["drift"] is not None,
         (rc, states, dr.get("drift_t_ms")))
    folder = copy_block(folder, os.path.join(work, "noise_drift", "block"))
    for g in ("0", "1"):
        edit_lines(file_of(folder, "steps", g), lambda x: dict(x, busy=x["busy"] * 1.002) if "g" in x else x)
    rc, out = run(folder)
    doc = load_doc(folder)
    states = {c["name"]: c["ok"] for c in doc["checks"] + doc["event_checks"]} if doc else {}
    case("realistic noise, busy times 0.2% long: (d) the drift fails, alone; no sentence and the reason", rc == 2
         and [k for k, v in states.items() if not v] == ["events_drift"]
         and all(no_sentence(read_md(folder), kind, "events_drift", which) for kind in ("TTFT", "TPOT")
                 for which in ("estimated", "measured")), (rc, states))


def test_cpu_bound(work):
    """Levels where the GPU mostly waits for the CPU (the update slow every other step, a processor 12 times slower;
    then 60 times, where no wait ever waits): the pairs at an empty stream test the events, the waited ones are "not
    enough pairs", written as such, not a failure; with no waited step, the drift is not enough
    either; idle times off at the empty pairs fail (c)."""
    world = build_world(20261129, 400, 2, 0, chain=True, cpu_scale=12.0)
    folder = os.path.join(work, "cpu_bound", "block")
    os.makedirs(os.path.dirname(folder))
    write_block(folder, world)
    rc, out = run(folder)
    doc = load_doc(folder)
    if not doc:
        case("a processor-bound level: the program runs", False, out[-600:])
        return
    level = dict((n, r) for n, _, r in world["levels"])[LEVEL]
    co = check_of(doc, "events_pairs")
    pairs = {g: x["pairs"] for g, x in co["detail"]["copies"].items()}
    worst, _, bad = compare_level(doc, level, world["engines"])
    case("a processor-bound level: fewer than 100 waited pairs, \"not enough pairs\" written as such, not a "
         "failure; the empty-stream pairs hold; every check holds and every line is exact", rc == 0 and co["ok"]
         and not bad and all(0 < p["waited"]["pairs"] < 100 and not p["waited"]["enough"] and p["empty"]["enough"]
                             and p["empty"]["within_share"] == 1.0 for p in pairs.values())
         and co["count"].count("not enough pairs") == 2, (rc, pairs, bad[:3]))
    folder = copy_block(folder, os.path.join(work, "cpu_bound_idle", "block"))
    for g in ("0", "1"):
        edit_lines(file_of(folder, "steps", g), lambda x: dict(x, idle=x["idle"] + 2.0) if "g" in x
                   and x["empty"] is True and x["idle"] is not None else x)
    rc, out = run(folder)
    doc = load_doc(folder)
    co = check_of(doc, "events_pairs") if doc else None
    case("a processor-bound level: idle times 2 ms off where the stream was empty fail the pairs check (c); no "
         "sentence and the reason", rc == 2 and co and not co["ok"] and all(
             x["pairs"]["empty"]["within_share"] < 0.95 for x in co["detail"]["copies"].values())
         and all(no_sentence(read_md(folder), kind, "events_pairs", which) for kind in ("TTFT", "TPOT")
                 for which in ("estimated", "measured")), co and co["count"])
    world = build_world(20261130, 210, 2, 0, chain=True, cpu_scale=60.0)  # no wait ever waits
    folder = os.path.join(work, "cpu_only", "block")
    os.makedirs(os.path.dirname(folder))
    write_block(folder, world)
    rc, out = run(folder)
    doc = load_doc(folder)
    level = dict((n, r) for n, _, r in world["levels"])[LEVEL]
    worst, _, bad = compare_level(doc, level, world["engines"], model=False) if doc else (0, 0, ["no file"])
    dr = check_of(doc, "events_drift") if doc else None
    case("a level where no wait waits: no waited pair and no drift to measure (not enough, written as such, not a "
         "failure), the empty-stream pairs hold, exit code 0, every line exact (no model, batching 0)", rc == 0
         and dr["ok"] and dr["count"].count("not enough waited steps (T under 30 s; not a failure)") == 2 and not bad
         and all(x["pairs"]["waited"]["pairs"] == 0 and x["pairs"]["empty"]["enough"]
                 for x in check_of(doc, "events_pairs")["detail"]["copies"].values()), (rc, dr and dr["count"],
                                                                                         bad[:3]))


def test_event_edges():
    """Each threshold of section 9
    and the 10 reference steps, just inside and just outside its edge, on the program's own
    functions (as test_guards does), in small engines built in memory where each pair's gap and the drift are known
    exactly. The shares are ratios of integers (990/1000 is exactly 0.99 in floating point), so their edges are tried;
    an exact equality of two measured time differences (1 ms, 0.1%, 30 s) does not occur, so those are not."""
    prog = program()
    ms = 0.001

    def step(k, e0, w0, w1, prefill=0, decode=1):
        st = prog.Step()
        st.k, st.s0, st.s1, st.e0, st.p0, st.w0, st.w1, st.u1 = k, e0 - 0.0004, e0, e0, e0 + 0.0002, w0, w1, w1 + 0.0003
        st.nw = st.nr = 0
        st.tok = prefill + decode
        st.prefill, st.decode, st.unknown = prefill, decode, 0
        return st

    def engine():
        return {"steps": {}, "gpu": {}, "fwd": {}, "g_err": {}}

    def chained(n, dur, d=None, factor=1.0, idle=0.000002, drop_g=(), drop_fwd=(), idle_at=None):
        """A GPU-bound engine: every wait waits, each step launched before the previous result, the stream never
        empty. Pair k's gap (R_k - R_{k-1}) - (idle_k + busy_k) is d[k] + dur * (1 - factor) exactly; S - T is
        (factor - 1) times the sum of busy (before rounding)."""
        eng, r_prev = engine(), None
        for k in range(n):
            i = None if k == 0 else (idle if idle_at is None or k not in idle_at else idle_at[k])
            if k == 0:
                r = MONO0 + dur
                e0 = MONO0 - 0.001
            else:
                r = r_prev + (i or 0.0) + dur + (d.get(k, 0.0) if d else 0.0)
                e0 = r_prev - 0.008
            eng["steps"][k] = step(k, e0, r - 0.005, r)
            busy = dur * factor
            if k not in drop_g:
                eng["gpu"][k] = (busy, i, None if k == 0 else False, r + 0.0003)
                if k not in drop_fwd:
                    eng["fwd"][k] = busy * 0.8
            r_prev = r
        return eng

    def empty_stream(n, d=None, busy=0.005, idle=0.007):
        """A CPU-bound engine: no wait waits, the stream empty at every D_k (from step 1). Pair k of the empty kind
        has the gap (e0_k - e0_{k-1}) - (busy_{k-1} + idle_k) = d[k] exactly; no waited pair."""
        eng, e_prev = engine(), None
        for k in range(n):
            e0 = MONO0 if k == 0 else e_prev + busy + idle + (d.get(k, 0.0) if d else 0.0)
            w0 = e0 + 0.010
            eng["steps"][k] = step(k, e0, w0, w0 + 0.00005)
            eng["gpu"][k] = (busy, None if k == 0 else idle, True, w0 + 0.00035)
            eng["fwd"][k] = busy * 0.8
            e_prev = e0
        return eng

    def checks(eng, ranks=None):
        ranks = set(eng["steps"]) if ranks is None else ranks
        return {c["name"]: c["ok"] for c in prog.event_checks({"0": eng}, {"0": ranks}, None)}

    def pairs_of(eng):
        return prog.copy_events(eng, set(eng["steps"]))["pairs"]

    def ref_engine(level_n, level_fwd, other_n=0, other_fwd=None, decode=3):
        eng = engine()
        for k in range(level_n + other_n):
            st = step(k, MONO0 + k, MONO0 + k + 0.01, MONO0 + k + 0.02, prefill=0, decode=decode)
            eng["steps"][k] = st
            f = level_fwd if k < level_n else other_fwd
            eng["gpu"][k] = (f * 1.25, 0.0, False, MONO0 + k + 0.03)
            eng["fwd"][k] = f
        return eng, set(range(level_n))

    e99 = chained(100, 0.010, d={k: 1.1 * ms for k in range(1, 100)})
    gap = chained(311, 0.1)
    over = chained(50, 0.010)
    _, idle, empty, seen = over["gpu"][20]
    over["gpu"][20] = (seen - over["steps"][20].e0 + 0.000001, idle, empty, seen)
    inside = chained(50, 0.010)
    _, idle, empty, seen = inside["gpu"][20]
    inside["gpu"][20] = (seen - inside["steps"][20].e0 - 0.000001, idle, empty, seen)
    no_e0 = chained(50, 0.010)
    no_e0["steps"][20].e0 = None

    def fwd_at(value):
        """(e) on chained(50, 0.010) with the fwd of step 20 set from its busy."""
        eng = chained(50, 0.010)
        eng["fwd"][20] = value(eng["gpu"][20][0])
        return checks(eng)["events_fwd"]
    refs = {}
    for name, args in (("10", (10, 0.010)), ("9", (9, 0.010)), ("outside", (10, 0.010, 10, 0.030))):
        eng, ranks = ref_engine(*args)
        refs[name] = prog.answer_references({"0": eng}, {"0": ranks})[3]
    eng = engine()  # a mixed step without any answer (two prefills, no decode)
    eng["entries"] = {1: [(5, 100, 0, 100, 0), (6, 1, 100, 100, 0)]}
    eng["steps"][5] = step(5, MONO0, MONO0 + 0.01, MONO0 + 0.02, prefill=150, decode=0)
    eng["steps"][6] = step(6, MONO0 + 0.02, MONO0 + 0.03, MONO0 + 0.04, prefill=0, decode=1)
    for k in (5, 6):
        eng["gpu"][k], eng["fwd"][k] = (0.01, 0.0, False, MONO0 + 0.05), 0.008
    reqs = [{"i": 0, "copy": "0", "number": 1, "flags": {"joined": True}, "steps": {"k1": 5, "kf": 5, "kl": 6}}]
    got = prog.list_steps(reqs, "ttft", {"indexes": [0]}, {"0": eng}, {1: (0.008, 0.01, 10)})
    row, tot = got["rows"][0], got["totals"]
    for name, ok in (
            ("(c) 100 waited pairs, each 0.9 ms off: the pairs check holds",
             checks(chained(101, 0.010, d={k: 0.9 * ms for k in range(1, 101)}))["events_pairs"] is True),
            ("(c) 100 waited pairs, each 1.1 ms off: it fails",
             checks(chained(101, 0.010, d={k: 1.1 * ms for k in range(1, 101)}))["events_pairs"] is False),
            ("(c) 95 of 100 waited pairs within 1 ms: it holds",
             checks(chained(101, 0.010, d={k: 1.1 * ms for k in range(1, 6)}))["events_pairs"] is True),
            ("(c) 94 of 100 waited pairs within 1 ms: it fails",
             checks(chained(101, 0.010, d={k: 1.1 * ms for k in range(1, 7)}))["events_pairs"] is False),
            ("(c) 99 waited pairs, all 1.1 ms off: not enough pairs, not a failure",
             checks(e99)["events_pairs"] is True and pairs_of(e99)["waited"]["pairs"] == 99),
            ("(c) 101 pairs at an empty stream, 100 of them 0.9 ms off: it holds",
             checks(empty_stream(102, d={k: 0.9 * ms for k in range(2, 102)}))["events_pairs"] is True),
            ("(c) 101 pairs at an empty stream, 100 of them 1.1 ms off: it fails",
             checks(empty_stream(102, d={k: 1.1 * ms for k in range(2, 102)}))["events_pairs"] is False),
            ("(d) a drift of +0.09% over T = 31 s: it holds",
             checks(chained(311, 0.1, factor=1.0009))["events_drift"] is True),
            ("(d) +0.11% over T = 31 s: it fails", checks(chained(311, 0.1, factor=1.0011))["events_drift"] is False),
            ("(d) -0.11% over T = 31 s: it fails", checks(chained(311, 0.1, factor=0.9989))["events_drift"] is False),
            ("(d) +0.2% over T = 29 s: not enough waited steps, not a failure",
             checks(chained(291, 0.1, factor=1.002))["events_drift"] is True),
            ("(d) +0.2% over T = 31 s: it fails", checks(chained(311, 0.1, factor=1.002))["events_drift"] is False),
            ("(d) a step outside the level in the middle: two runs, no drift, it holds",
             checks(gap, set(gap["steps"]) - {150})["events_drift"] is True),
            ("(a) 990 of 1000 steps with their g line: it holds",
             checks(chained(1000, 0.010, drop_g=set(range(100, 110))))["events_presence"] is True),
            ("(a) 989 of 1000 steps with their g line: it fails",
             checks(chained(1000, 0.010, drop_g=set(range(100, 111))))["events_presence"] is False),
            ("(e) 990 of 1000 g lines with fwd: it holds",
             checks(chained(1000, 0.010, drop_fwd=set(range(100, 110))))["events_fwd"] is True),
            ("(e) 989 of 1000 g lines with fwd: it fails",
             checks(chained(1000, 0.010, drop_fwd=set(range(100, 111))))["events_fwd"] is False),
            ("(b) a busy 1 us longer than seen - e0: it fails", checks(over)["events_busy"] is False),
            ("(b) the same engine without that 1 us: it holds", checks(chained(50, 0.010))["events_busy"] is True),
            ("(b) a busy 1 us shorter than seen - e0: it holds", checks(inside)["events_busy"] is True),
            ("(b) a step without e0: it fails", checks(no_e0)["events_busy"] is False),
            ("(e) a fwd of 0.0: it holds", fwd_at(lambda busy: 0.0) is True),
            ("(e) a fwd of -1 us: it fails", fwd_at(lambda busy: -0.000001) is False),
            ("(e) a fwd equal to its busy: it holds", fwd_at(lambda busy: busy) is True),
            ("(e) a fwd 1 us above its busy: it fails", fwd_at(lambda busy: busy + 0.000001) is False),
            ("(g) an idle of 0.0 on every line: it holds", checks(chained(50, 0.010, idle=0.0))["events_idle"] is True),
            ("(g) an idle of -1 us: it fails",
             checks(chained(50, 0.010, idle_at={20: -0.000001}))["events_idle"] is False),
            ("references: 10 steps without prompt reading with as many answers: a reference, their median",
             refs["10"][0] == 0.010),
            ("references: 9 such steps: no reference", refs["9"][0] is None),
            ("references: such steps outside the level do not change the reference", refs["outside"] == (0.010, 0.0125, 10)),
            ("references: a mixed step without any answer is counted without an answer, not without a reference",
             (row["mixed"], row["without_answer"], row["without_reference"],
              tot["distinct_mixed_apart"]["without_answer"]) == (1, 1, 0, 1))):
        case("events' edges: " + name, ok)


def test_gate(work):
    """The model's gate: the model serves only with R2 >= 0.9 and SE(b) / |b| <= 10%."""
    prog = program()

    def fitted(noise, b, seed=3):
        rng = random.Random(seed)
        steps, t, points = {}, 100.0, []
        for k in range(120):
            st = prog.Step()
            p, d = rng.choice((0, 0, 0, 300, 900, 2000)), rng.randint(1, 30)
            dur = 0.003 + b * p + 0.0002 * d + max(-0.0025, rng.gauss(0.0, noise))
            st.k, st.e0, st.w0, st.w1 = k, t - 0.001, t + dur - 0.001, t + dur
            st.prefill, st.decode, st.unknown = p, d, 0
            steps[k], t = st, t + dur
            if k:  # the engine's first step is not fitted
                points.append((p, d, dur))
        return prog.fit_model({"steps": steps}, set(range(120))), points
    (good, _), (loose, _), (weak_b, _), (fine, pts) = (fitted(0.0, 0.00002), fitted(0.012, 0.00002),
                                                       fitted(0.0003, 0.0000002), fitted(0.0003, 0.00002))
    case("model gate: exact and slightly noisy points serve; noisy ones (R2 below 0.9) and a b lost in its error "
         "(SE(b) / b above 10%) do not, with their reasons", good["serves"] and fine["serves"] and not loose["serves"]
         and "R2" in loose["reason"] and loose["r2"] < 0.9 and not weak_b["serves"]
         and "relative standard error of b" in weak_b["reason"] and weak_b["r2"] >= 0.9 and weak_b["rel_se_b"] > 0.1,
         (good.get("reason"), loose.get("reason"), weak_b.get("reason"), weak_b.get("r2")))
    se = ols_se_b(pts)
    case("model gate: SE(b) is the ordinary least squares one (an independent 3x3 inverse)", abs(fine["se_b"] - se)
         < 1e-9 * se and abs(fine["rel_se_b"] - se / fine["b"]) < 1e-9, (fine["se_b"], se))
    test_margin(work)
    world = build_world(20261127, 300, 23, 37, noise=0.008)  # R2 about 0.76 and 0.80
    folder = os.path.join(work, "noisy", "block")
    os.makedirs(os.path.dirname(folder))
    write_block(folder, world)
    rc, out = run(folder)
    doc = load_doc(folder)
    md = read_md(folder)
    ok, seen = rc == 0 and doc and not any(m["serves"] for m in doc["step_models"].values()), []
    for kind in ("ttft", "tpot"):
        lst = doc["lists"][kind] if doc else {}
        stage = lst.get("largest_stage")
        seen.append(stage)
        if stage in ("batching", "gpu"):
            ok = ok and lst["sentence"] is None and no_sentence(md, kind.upper(), "does not serve (the gate")
        else:
            ok = ok and lst["sentence"] is not None
    case("model gate: a noisy world fits models that do not serve; no estimated sentence for a list whose largest "
         "stage is batching or gpu, a sentence for the other; the measured sentences are written (the gate is the "
         "estimate's)", ok and any(s in ("batching", "gpu") for s in seen) and all(
             doc["lists"][k]["measured_sentence"] for k in ("ttft", "tpot")), (rc, seen, out[-500:]))
    level = dict((n, r) for n, _, r in world["levels"])[LEVEL]
    folder = copy_block(folder, os.path.join(work, "noisy_no_events", "block"))
    no_events(folder)
    rc, out = run(folder)
    doc = load_doc(folder)
    worst, _, bad = compare_level(doc, level, world["engines"], model=False, no_g="all") if doc else (0, 0, ["x"])
    case("model gate: a model that does not serve is used nowhere (without events, the rest of a CPU-bound interval "
         "is unattributed, batching 0), every line exact", rc == 2 and not bad, (rc, bad[:3]))


def test_guards(work, world):
    """The guards that consistent data never reach: k1's GPU time before T1 counted only when I_{k1-1} did not wait;
    an overlap of two placed periods counted once; the step of the previous F across a step without sampling or a
    missing step line; the bucket edges of section 8."""
    level = dict((n, r) for n, _, r in world["levels"])[LEVEL]
    pick = None
    for r in level:  # I_{k1-1} waited, k1 launched before R_{k1-1}: its period cannot start before T1
        if r.fail or r.entries[0][0] == 0:
            continue
        eng = world["engines"][r.copy]
        k1 = r.entries[0][0]
        prev, st = eng.steps[k1 - 1], eng.steps[k1]
        if prev["w1"] - prev["w0"] >= WAIT_MIN and st["e0"] < prev["w1"] - 0.0005 and r.i1 < st["e0"] \
                and "ev" in st and st["ev"]["empty"] is False and not r.preemptions:
            pick = r
            break
    if pick is None:
        case("guards: a request for the early-piece guard exists in the world", False)
        return
    folder = copy_block(os.path.join(work, "pristine"), os.path.join(work, "guard_early", "block"))
    k1 = pick.entries[0][0]
    edit_lines(file_of(folder, "steps", pick.copy), lambda x: dict(x, empty=True) if x.get("g") == k1 else x)
    run(folder)
    doc, good = load_doc(folder), load_doc(os.path.join(work, "good", "block_02_c-tail"))
    got = {x["i"]: x for x in doc["requests"]}[pick.i]["ttft_lines_ms"]["queue"] if doc else None
    want = {x["i"]: x for x in good["requests"]}[pick.i]["ttft_lines_ms"]["queue"]
    case("guards: a step wrongly marked as launched on an empty stream, after a wait that waited, gives no GPU time "
         "before T1 (queue unchanged)", got is not None and abs(got - want) < 1e-6, (pick.i, got, want))
    tp = good["lists"]["tpot"]
    row = next(x for x in tp["steps"]["rows"] if x["steps"] and x["mixed"])
    r = level[row["i"]]
    kf, own = r.token_steps[0], {k: own_prefill(s, b, r.P) for k, s, b in r.entries}
    eng = world["engines"][r.copy]
    lost = {k for k, _, _ in r.entries if k > kf and eng.steps[k]["prefill"] - own[k] > 0}
    folder = copy_block(os.path.join(work, "pristine"), os.path.join(work, "guard_mixed_unmeasured", "block"))
    edit_lines(file_of(folder, "steps", r.copy), lambda x: None if x.get("g") in lost else x)
    run(folder)
    doc = load_doc(folder)
    got = next(x for x in doc["lists"]["tpot"]["steps"]["rows"] if x["i"] == r.i) if doc else None
    tot = doc["lists"]["tpot"]["steps"]["totals"] if doc else None
    case("guards: a request of the list whose mixed steps all lost their \"g\" lines still counts in n (read in the "
         "step lines), not in x", got and got["mixed"] == len(lost) > 0 and got["counted"] == 0
         and got["without_fwd"] == len(lost)
         and tot["n"] == tp["steps"]["totals"]["n"], (got, tot and tot["n"]))
    prog = program()
    overlap = prog.gpu_inside({1: (0.0, 10.0), 2: (5.0, 15.0)}, [1, 2], 0.0, 20.0)
    case("guards: two placed periods that overlap are counted once", overlap == [(1, 10.0), (2, 5.0)], overlap)

    def step(k, e0, p0):
        st = prog.Step()
        st.k, st.e0, st.p0 = k, e0, p0
        return st
    eng = {"steps": {0: step(0, 1.0, 1.001), 1: step(1, 1.01, None), 2: step(2, 1.02, 1.021), 4: step(4, 1.04, 1.041)},
           "gpu": {0: (0.005, None, True, 1.1), 2: (0.004, 0.0005, False, 1.1), 4: (0.004, 0.0, False, 1.1)}}
    eng["prev_sampled"] = prog.previous_sampled(eng)
    placed, how = prog.place_steps(eng)
    case("guards: the step of the previous F skips a step without sampling and stops at a missing step line",
         eng["prev_sampled"] == {0: None, 1: 0, 2: 0, 4: None} and abs(placed[2][0] - 1.0055) < 1e-12
         and 4 not in placed and how == {0: "anchored", 2: "chained"}, (eng["prev_sampled"], placed))
    edges = [prog.bucket_of(x, prog.PREFILL_BUCKETS) for x in (0, 1, 512, 513, 1024, 1025, 2048, 2049, 4096, 4097)] + \
        [prog.bucket_of(x, prog.DECODE_BUCKETS) for x in (0, 1, 4, 5, 8, 9, 16, 17, 32, 33)]

    def in_all(prefill, decode, tok):
        st = prog.Step()
        st.prefill, st.decode, st.tok = prefill, decode, tok
        return prog.prefill_bucket(st)
    whole = [in_all(4096, 4, 4100), in_all(4097, 3, 4100), in_all(8191, 1, 8192), in_all(8192, 1, 8193),
             in_all(100, 8100, 8200), in_all(100, 8092, 8192), in_all(0, 9000, 9000), in_all(300, 8000, None),
             in_all(300, 7000, None), in_all(100, 5, 8200)]
    case("guards: the last prefill bucket is read on all the tokens of the step (over 8192: no CUDA graph), the one "
         "before on its prefill tokens with at most 8192 in all", whole == [
             "2049-4096", ">4096, at most 8192 in all", ">4096, at most 8192 in all", ">8192 in all", ">8192 in all",
             "1-512", "0", ">8192 in all", "1-512", ">8192 in all"] and prog.PREFILL_LABELS == (
             "0", "1-512", "513-1024", "1025-2048", "2049-4096", ">4096, at most 8192 in all", ">8192 in all"), whole)

    def typed(k, prefill, decode, tok):
        st = prog.Step()
        st.k, st.prefill, st.decode, st.tok, st.unknown = k, prefill, decode, tok, 0
        return st
    big = {"steps": {0: typed(0, 8100, 100, 8200), 1: typed(1, 8100, 2, 8102), 2: typed(2, 3000, 2, 3002),
                     3: typed(3, 0, 3, 3)},
           "gpu": {k: (0.01 + k / 1000.0, 0.0, False, 1.0) for k in range(4)}, "fwd": {k: 0.009 for k in range(4)}}
    ty = prog.step_types({"0": big}, {"0": {0, 1, 2, 3}})
    by = {(row["decodes"], p): c["n"] for row in ty["rows"] for p, c in row["cells"].items() if c["n"]}
    case("guards: section 8's table puts a step of 8,100 prefill tokens and 8,200 tokens in all in the last bucket, "
         "one of 8,102 tokens in all in the bucket before", by == {
             (">32", ">8192 in all"): 1, ("1-4", ">4096, at most 8192 in all"): 1, ("1-4", "2049-4096"): 1,
             ("1-4", "0"): 1} and ty["prefill_buckets"] == list(prog.PREFILL_LABELS), by)
    tenths = [prog.tenth_down(x) for x in (8.27, 8.2, 0.1 * 3, 10.6075, 7.99)]
    case("guards: the measured x is rounded down to one decimal", tenths == [8.2, 8.2, 0.3, 10.6, 7.9], tenths)
    case("guards: the bucket edges of section 8", edges == [
        "0", "1-512", "1-512", "513-1024", "513-1024", "1025-2048", "1025-2048", "2049-4096", "2049-4096",
        ">4096, at most 8192 in all", None, "1-4", "1-4", "5-8", "5-8", "9-16", "9-16", "17-32", "17-32", ">32"], edges)


def ols_se_b(points):
    """SE(b) of duration = a + b * prefill + c * decode by the normal equations' 3x3 inverse (Gauss-Jordan)."""
    rows = [(1.0, float(p), float(d)) for p, d, _ in points]
    m = [[sum(x[i] * x[j] for x in rows) for j in range(3)] + [1.0 if i == j else 0.0 for j in range(3)]
         for i in range(3)]
    for c in range(3):
        piv = max(range(c, 3), key=lambda r: abs(m[r][c]))
        m[c], m[piv] = m[piv], m[c]
        m[c] = [v / m[c][c] for v in m[c]]
        for r in range(3):
            if r != c:
                m[r] = [a - m[r][c] * b for a, b in zip(m[r], m[c])]
    inv = [row[3:] for row in m]
    xty = [sum(x[i] * y for x, (_, _, y) in zip(rows, points)) for i in range(3)]
    beta = [sum(inv[i][j] * xty[j] for j in range(3)) for i in range(3)]
    ssr = sum((y - (beta[0] + beta[1] * p + beta[2] * d)) ** 2 for p, d, y in points)
    return math.sqrt(ssr / (len(points) - 3) * inv[1][1])


def test_margin(work):
    """A lightly noisy world, whose step models serve with SE(b) > 0: the lines follow the fitted b, and the margin of
    every window is the batching at b - 2 SE(b) and b + 2 SE(b) (section 5)."""
    world = build_world(20261128, 300, 23, 37, noise=0.0003)
    folder = os.path.join(work, "light_noise", "block")
    os.makedirs(os.path.dirname(folder))
    write_block(folder, world)
    rc, out = run(folder)
    doc = load_doc(folder)
    if not doc:
        case("margin: the program runs", False, out[-600:])
        return
    level = dict((n, r) for n, _, r in world["levels"])[LEVEL]
    models = doc["step_models"]
    fit = {g: (m["b_ms_per_prefill_token"] / 1e3, m["se_b_ms_per_prefill_token"] / 1e3) for g, m in models.items()}
    worst, _, bad = compare_level(doc, level, world["engines"], b={g: v[0] for g, v in fit.items()})
    by_i, off, n = {x["i"]: x for x in doc["requests"]}, [], 0
    for r in level:
        if r.fail:
            continue
        b, se = fit[r.copy]
        low = expected_lines(r, world["engines"][r.copy], b=b - 2 * se)
        high = expected_lines(r, world["engines"][r.copy], b=b + 2 * se)
        for w, j in (("ttft", 0), ("tpot", 1)):
            if low[j] is None:
                continue
            got = by_i[r.i]["margin_ms"][w]
            n += got["batching_high"] > got["batching_low"] + 1e-6
            if abs(got["batching_low"] - low[j]["batching"] * 1e3) > TOL_MS or \
                    abs(got["batching_high"] - high[j]["batching"] * 1e3) > TOL_MS:
                off.append((r.i, w, got, low[j]["batching"] * 1e3, high[j]["batching"] * 1e3))
    m, serve = doc["lists"]["tpot"]["margin"], all(x["serves"] and x["se_b_ms_per_prefill_token"] > 0
                                                   for x in models.values())
    case("margin: with SE(b) > 0 the model serves, the lines follow the fitted b, and every window's margin is the "
         "batching at b plus or minus two standard errors", rc == 0 and serve and not bad and not off and n >= 100
         and m["batching_low_pct"] < doc["lists"]["tpot"]["shares_pct"]["batching"] < m["batching_high_pct"],
         (rc, bad[:3], off[:3], n, m))


def test_order_margins(work, world):
    """The order margins: 5 ms on t_send <= t_arrive and t_arrive <= t_in, 0 on the others."""
    level = dict((n, r) for n, _, r in world["levels"])[LEVEL]
    r21, r22, r23, r24, r27 = level[21], level[22], level[23], level[24], level[27]
    folder = copy_block(os.path.join(work, "pristine"), os.path.join(work, "margins", "block"))
    later = {r21.ext: (r21.i1 - r21.t_arrive) + 0.003, r22.ext: (r22.i1 - r22.t_arrive) + 0.006,
             r27.ext: -((r27.t_arrive - r27.t_send) + 0.003)}
    for g in ("0", "1"):  # the arrival moved after t_in by 3 ms, then by 6 ms, and before t_send by 3 ms (e2e)
        edit_lines(file_of(folder, "finished", g), lambda x: dict(x, e2e=x["e2e"] - later[x["f"]])
                   if x.get("f") in later else x)
    edit_lines(file_of(folder, "steps", r23.copy), lambda x: dict(x, i1=x["t"] + 0.0001)
               if x.get("id") == r23.internal else x)
    shift = (r24.t_first - engines_r(world, r24)) + 0.0001  # the first token 0.1 ms before R_kf

    def earlier(c):
        c["ttfts"][24] -= shift
        c["latencies"][24] -= shift
    edit_client(folder, earlier)
    rc, out = run(folder)
    doc = load_doc(folder)
    by_i = {x["i"]: x for x in doc["requests"]} if doc else {}
    got = {i: by_i[i]["flags"]["order_violations"] for i in (21, 22, 23, 24, 27)} if doc else None
    case("order margins: t_arrive 3 ms after t_in or 3 ms before t_send passes, 6 ms after t_in fails; i1 "
         "0.1 ms after t_add fails; a first token before R_kf fails", got == {
             21: [], 22: ["t_arrive <= t_in + 5 ms"], 23: ["t_in <= t_add"], 24: ["R(kf) <= t_first"], 27: []}, got)


def engines_r(world, r):
    return world["engines"][r.copy].R[r.token_steps[0]]


def test_continuity(work, world):
    """Continuity: the entries of each request without preemption follow on exactly."""
    level = dict((n, r) for n, _, r in world["levels"])[LEVEL]
    r7, r26, r28 = level[7], level[26], level[28]
    middle, last_one = [k for k, s, b in r7.entries if b < r7.P][1:3]
    folder = copy_block(os.path.join(work, "pristine"), os.path.join(work, "continuity", "block"))
    edit_lines(file_of(folder, "steps", r7.copy), lambda x: dict(x, r=[e for e in x["r"] if e[0] != r7.n])
               if x.get("k") == middle else x)

    def longer(c):
        c["input_lens"][26] += 1
    edit_client(folder, longer)
    edit_lines(file_of(folder, "finished", r28.copy), lambda x: dict(x, nc=16) if x.get("f") == r28.ext else x)
    rc, out = run(folder)
    doc = load_doc(folder)
    co = check_of(doc, "continuity") if doc else None
    by_i = {x["i"]: x for x in doc["requests"]} if doc else {}
    pre = sum(1 for r in level if not r.fail and r.preemptions)
    case("continuity: a lost middle chunk, a prompt length unlike the client's, and cached tokens that the "
         "first entry did not skip fail it; the preempted requests are not checked", rc == 2 and co and not co["ok"]
         and co["detail"]["first"] == [7, 26, 28]
         and by_i[7]["flags"]["continuity"] == ["before == previous before + s (step %d)" % last_one]
         and by_i[26]["flags"]["continuity"] == ["p == input_lens[i]"]
         and by_i[28]["flags"]["continuity"] == ["first before == nc"] and by_i[41]["flags"]["continuity"] is None
         and "(%d not checked" % pre in co["count"], co and (co["count"], co["detail"]))


def broken(work, name, edit, check_name, expect_text=None):
    folder = copy_block(os.path.join(work, "pristine"), os.path.join(work, "broken_" + name, "block"))
    edit(folder)
    rc, out = run(folder)
    doc = load_doc(folder)
    failed = doc is not None and not check_of(doc, check_name)["ok"]
    md = read_md(folder)
    text_ok = expect_text is None or expect_text in out or (doc is not None and expect_text in json.dumps(
        check_of(doc, check_name)))
    case("broken: %s: the %s check fails, exit code 2, files written, no sentence and the reason" % (
        name, check_name), rc == 2 and failed and "| %s |" % check_name in md and "FAILS" in md and text_ok
         and no_sentence(md, "TTFT", check_name) and no_sentence(md, "TPOT", "a check fails (")
         and no_sentence(md, "TTFT", check_name, "measured") and no_sentence(md, "TPOT", "a check fails (", "measured"),
         out[-800:])
    return doc


def test_broken(work, world):
    level = dict((n, r) for n, _, r in world["levels"])[LEVEL]
    r10, r20, r25, r30 = level[10], level[20], level[25], level[30]

    def no_finished(folder):
        edit_lines(file_of(folder, "finished", r10.copy), lambda x: None if x.get("f") == r10.ext else x)
    doc = broken(work, "a missing finished line", no_finished, "joined")
    case("broken: the missing finished line names its request", doc and 10 in check_of(doc, "joined")["detail"][
        "first_not_joined"])

    def late_add(folder):
        edit_lines(file_of(folder, "steps", r20.copy),
                   lambda x: dict(x, t=x["t"] + 0.05) if x.get("id") == r20.internal else x)
    doc = broken(work, "a time out of order", late_add, "order")
    case("broken: the time out of order names its request", doc and 20 in check_of(doc, "order")["detail"]["first"])

    def no_prep(folder):
        edit_lines(file_of(folder, "steps", r25.copy), lambda x: {k: v for k, v in x.items() if k not in ("i0", "i1")}
                   if x.get("id") == r25.internal else x)
    doc = broken(work, "an a line without i0 and i1", no_prep, "order")
    got = {x["i"]: x for x in doc["requests"]}[25] if doc else None
    case("broken: the a line without i0 and i1 is named, with its missing times", doc and 25 in check_of(
        doc, "order")["detail"]["first"] and {"t_arrive <= t_in + 5 ms", "i0 <= i1", "t_in <= t_add"} <= set(
        got["flags"]["order_violations"]), got and got["flags"]["order_violations"])

    gap_k = r30.entries[0][0] + 1

    def gap(folder):
        edit_lines(file_of(folder, "steps", r30.copy), lambda x: None if x.get("k") == gap_k else x)
    doc = broken(work, "a gap in k", gap, "steps")
    got = {x["i"]: x for x in doc["requests"]}[30] if doc else None
    case("broken: the gap is reported on the request", got and gap_k in got["flags"]["step_gaps"])

    r35 = level[35]
    before_k1 = r35.entries[0][0] - 1  # the step whose result R_{k1-1} the queue line needs

    def gap_before(folder):
        edit_lines(file_of(folder, "steps", r35.copy), lambda x: None if x.get("k") == before_k1 else x)
    doc = broken(work, "a gap at the step before a request's first step", gap_before, "steps")
    got = {x["i"]: x for x in doc["requests"]}[35] if doc else None
    case("broken: the gap at k1-1 is reported on the request", got and got["flags"]["step_gaps"] == [before_k1]
         and got["ttft_lines_ms"] is None, got and got["flags"])

    def twice_written(folder):
        path = file_of(folder, "steps", r30.copy)
        with open(path) as f:
            line = next(x for x in f if x.startswith('{"k":%d,' % r30.entries[0][0]))
        with open(path, "a") as f:
            f.write(line)
    doc = broken(work, "a step line written twice", twice_written, "steps")
    got = {x["i"]: x for x in doc["requests"]}[30] if doc else None
    case("broken: the step written twice is reported", got and got["flags"]["duplicate_steps"] == [
        r30.entries[0][0]])

    r31 = level[31]
    kf31 = r31.token_steps[0]

    def no_u1(folder):
        edit_lines(file_of(folder, "steps", r31.copy), lambda x: {k: v for k, v in x.items() if k != "u1"}
                   if x.get("k") == kf31 else x)
    doc = broken(work, "the step that gives a first token without u1", no_u1, "steps")
    got = {x["i"]: x for x in doc["requests"]}[31] if doc else None
    case("broken: the missing u1 of kf is named (the bookkeeping of the first token's step needs it)",
         got and kf31 in got["flags"]["steps_missing_times"])

    def completed_differs(folder):
        edit_client(folder, lambda c: c.update(completed=c["completed"] - 1))
    broken(work, "the client's completed count differs from its errors", completed_differs, "joined")

    def no_queue_times(folder):
        def five(c):
            c["server_queue_times"][:5] = [None] * 5
        edit_client(folder, five)
    broken(work, "server_queue_times under 99%", no_queue_times, "server_queue_times")

    t_mid = (min(r.t_send for r in level) + max(r.t_last for r in level if not r.fail)) / 2

    def clock_jump(folder):
        state = {"done": False}

        def fn(x):
            if "c" in x and not state["done"] and x["c"]["mono"] > t_mid:
                state["done"] = True
                return {"c": dict(x["c"], wall=x["c"]["wall"] + 0.006)}
            return x
        edit_lines(file_of(folder, "finished", "0"), fn)
    broken(work, "clock offsets spread 6 ms", clock_jump, "clock_offsets")

    def no_wait(folder):
        for g in ("0", "1"):
            edit_lines(file_of(folder, "steps", g), lambda x: None if "engine" in x else
                       {k: v for k, v in x.items() if k not in ("w0", "w1")})
    broken(work, "w0 and w1 absent (the wait not recorded)", no_wait, "steps", "the wait for the step's result was "
                                                                               "not recorded")
    test_broken_copies(work, level)
    first = dict((n, r) for n, _, r in world["levels"])[LEVEL]
    slow = sorted((r for r in first if not r.fail), key=lambda r: -(r.t_first - r.t_send))[0]
    folder = copy_block(os.path.join(work, "pristine"), os.path.join(work, "list_incomplete", "block"))
    edit_lines(file_of(folder, "steps", slow.copy), lambda x: {k: v for k, v in x.items() if k != "i1"}
               if x.get("id") == slow.internal else x)
    rc, out = run(folder)
    md = read_md(folder)
    case("a list incomplete: a request of the TTFT list without lines, no sentence and how many", rc == 2
         and no_sentence(md, "TTFT", "1 of the 3 requests of the list have no lines")
         and no_sentence(md, "TTFT", "1 of the 3 requests of the list have no lines", "measured"), out[-600:])


def test_broken_copies(work, level):
    r70, r80 = level[70], level[80]
    moved = {}

    def other_copy(folder):
        def take(x):
            if x.get("f") == r70.ext:
                moved["rec"] = x
                return None
            return x
        edit_lines(file_of(folder, "finished", r70.copy), take)
        other = "1" if r70.copy == "0" else "0"
        with open(file_of(folder, "finished", other), "a") as f:
            f.write(json.dumps(moved["rec"], separators=(",", ":")) + "\n")
    doc = broken(work, "a finished line in the other copy", other_copy, "joined")
    case("broken: the copies of its a line and finished line differ", doc and any(
        "finished line in copy" in k for k in check_of(doc, "joined")["detail"]["not_joined"]))

    def twice(folder):
        other = "1" if r80.copy == "0" else "0"
        with open(file_of(folder, "steps", other), "a") as f:
            f.write(json.dumps({"a": 99999, "id": r80.internal, "t": r80.t_add, "p": r80.P, "i0": r80.i0,
                                "i1": r80.i1}, separators=(",", ":")) + "\n")
    doc = broken(work, "a request named in both copies", twice, "joined")
    case("broken: a request's a line in both copies is not joined", doc and 80 in check_of(doc, "joined")[
        "detail"]["first_not_joined"] and "2 a lines" in check_of(doc, "joined")["detail"]["not_joined"])

    folder = copy_block(os.path.join(work, "pristine"), os.path.join(work, "clock_outside", "block"))
    state = {"done": False}

    def warm_jump(x):  # a 6 ms jump in a clock line of the warm-up, outside the level's window
        if "c" in x and not state["done"] and MONO0 + 4.0 < x["c"]["mono"] < MONO0 + 9.0:
            state["done"] = True
            return {"c": dict(x["c"], wall=x["c"]["wall"] + 0.006)}
        return x
    edit_lines(file_of(folder, "finished", "0"), warm_jump)
    rc, out = run(folder)
    doc = load_doc(folder)
    case("clock offsets: only the level's window [t0, t1] counts (a jump in the warm-up's)", state["done"] and rc == 0
         and doc and check_of(doc, "clock_offsets")["ok"], out[-600:])


def test_missing_and_foreign(work):
    folder = copy_block(os.path.join(work, "pristine"), os.path.join(work, "missing", "block"))
    for name in os.listdir(folder):
        if name.startswith(("steps_", "finished_")):
            os.remove(os.path.join(folder, name))
    before = snapshot(folder)
    rc, out = run(folder)
    case("missing plugin files: exit code 2, a message, nothing written", rc == 2 and snapshot(folder) == before
         and "missing: steps_gpu" in out and "missing: finished_gpu" in out, out[-600:])
    folder = copy_block(os.path.join(work, "pristine"), os.path.join(work, "foreign", "block"))
    with open(os.path.join(folder, "tail_%s.md" % LEVEL), "w") as f:
        f.write("a note written by hand\n")
    before = snapshot(folder)
    rc, out = run(folder)
    case("foreign tail file: not overwritten, exit code 2, nothing written", rc == 2 and snapshot(folder) == before
         and "not written by analyze_tail.py" in out, out[-600:])
    folder = copy_block(os.path.join(work, "pristine"), os.path.join(work, "no_level", "block"))
    path = os.path.join(folder, "summary.json")
    with open(path) as f:
        s = json.load(f)
    s["steps"]["levels"] = [lv for lv in s["steps"]["levels"] if lv["kind"] == "warmup"]
    with open(path, "w") as f:
        json.dump(s, f, indent=1)
    before = snapshot(folder)
    rc, out = run(folder)
    case("no level to analyse (only a warm-up, no --all-levels): exit code 2, nothing written", rc == 2
         and snapshot(folder) == before and "no level to analyse" in out, out[-600:])
    folder = copy_block(os.path.join(work, "pristine"), os.path.join(work, "two_engines", "block"))
    shutil.copy(file_of(folder, "steps", "0"), os.path.join(folder, "steps_gpu0_pid9999.jsonl"))
    before = snapshot(folder)
    rc, out = run(folder)
    case("two engine step files for one GPU: exit code 2, nothing written", rc == 2 and snapshot(folder) == before
         and "two engine step files for GPU 0" in out, out[-600:])
    folder = copy_block(os.path.join(work, "pristine"), os.path.join(work, "truncated", "block"))
    with open(file_of(folder, "steps", "1"), "a") as f:
        f.write('{"k":99999,"s0":1')  # a last line cut by a hard kill
    rc, out = run(folder)
    doc = load_doc(folder)
    case("a truncated last line: counted as unreadable, the analysis holds", rc == 0 and doc
         and doc["inputs"]["engines"]["1"]["bad_lines"] == 1, out[-600:])


def test_never_outside(work):
    root = os.path.join(work, "outside")
    folder = copy_block(os.path.join(work, "pristine"), os.path.join(root, "block"))
    os.makedirs(os.path.join(root, "sibling"))
    with open(os.path.join(root, "sibling", "keep.txt"), "w") as f:
        f.write("untouched\n")
    dirs = {"cwd": os.path.join(root, "cwd"), "HOME": os.path.join(root, "home"), "TMPDIR": os.path.join(root, "tmp")}
    for d in dirs.values():
        os.makedirs(d)
    before = snapshot(root)
    codes = []
    for _ in range(2):  # the second run overwrites its own files
        rc, _ = run(folder, cwd=dirs["cwd"], env_dirs={"HOME": dirs["HOME"], "TMPDIR": dirs["TMPDIR"]})
        codes.append(rc)
    after = snapshot(root)
    changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    allowed = ["block/tail_%s.json" % LEVEL, "block/tail_%s.md" % LEVEL]
    case("never outside the block folder: only tail_<level>.json and .md added", codes == [0, 0]
         and changed == allowed, (codes, changed))


def main():
    work = os.path.abspath(sys.argv[1])
    if os.listdir(work):
        raise SystemExit("the work dir must be empty")
    world = build_world(20261126, 300, 23, 37)
    test_generator(world)
    test_good(work, world)
    test_align_boundary(work, world)
    test_align_branches(work, world)
    test_chained(work)
    test_all_levels(work, world)
    test_no_model(work)
    test_interval_rule(work, world)
    test_dropped_g(work, world)
    test_guards(work, world)
    test_events_checks(work, world)
    test_cpu_bound(work)
    test_noise(work)
    test_event_edges()
    test_gate(work)
    test_order_margins(work, world)
    test_continuity(work, world)
    test_broken(work, world)
    test_missing_and_foreign(work)
    test_never_outside(work)
    print("%d/%d cases hold" % (sum(RESULTS), len(RESULTS)))
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
