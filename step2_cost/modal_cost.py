"""serve-ladder step2_cost: the cost under the service levels. One call runs one settings file
(copied into the run folder) in one container of two B200, block after block: a block
starts the servers of the setup, checks them, runs its client work, then stops them. Built on the validated bench
(bench/modal_bench.py: same image, same server keep-alive, same counter sampling, same way of replaying a trace; the
client command adds the plugin of the hybrid traffic).

The setup: nvidia-nvfp4-2x1, two copies of NVIDIA's NVFP4 (one B200 each, its own HOME for its compile caches)
behind vllm-router (settings "router": power_of_two of 0.1.17, retries disabled; the version is read in the container
and power_of_two is refused below 0.1.17); each copy runs step 1's command with --max-model-len 10240 (settings
"formats"; the GPU memory is never set, nor the MoE kernel; no --speculative-config).

The traffic: the new trace (median_slice.py) replayed by vllm bench serve's timed_trace, with the plugin
bench/hybrid_trace.py in the client command (CLIENT): level k of a server start (its k-th level, warm-up included)
takes text set k of the settings ("texts", fill_texts.py), so the warm-up always takes set 1; a level of random tokens
(the gap's) takes none. Before a level that would need a 17th set or more lines than a set holds, the machine stops
(TextsExhausted). After each level the container reads the plugin's proof line in the client's log: with a set, the
set file's md5 (the settings'), the prompts replaced (all the requests) and the md5 of the prompts sent (the set's
first n lines); without one, "no set, 0 prompts replaced"; a missing or other line counts the level in error.

A block (settings "schedule", in order):
  1. checks that every GPU it uses is empty (memory used below 1 GiB, waiting up to 120 s), since vLLM 0.34 sizes its
     cache on the free memory it measures; starts the GPU sampler (nvidia-smi every gpu_clocks_ms: clocks, power,
     temperature, clock-event reasons, into gpu_clocks.csv; a side measure: if it cannot start the block goes
     on and says so);
  2. starts the servers (each in its own process group), waits until they answer, then runs step 1's start checks on
     each copy (step1_quality/modal_nemo_eval.py, e1_checks): its options line equal to step 1's but for the
     length and the port, the MoE and NVFP4 kernels of step 1 without a slow fallback, files holding the
     stochastic-rounding instruction in the copy's triton cache, at least five_questions_min_right right answers to
     the five questions, the reasoning parser's md5: any failure stops the block; then the router;
  3. runs the warm-up level (settings "warmup_level"), never counted; in the first block of a container it is named
     "fingerprint" and keeps one fixed seed (and always set 1), so it marks the machine;
  4. runs its kind: "search" (search.py: the margin loads L, H, Lp = L x step and Lpp = Lp x step, step the
     margin_step, three digits as search.round3, kept in state.json); "margin" (one run at L then one at Lp;
     with "gap": true, then four long levels at L: random tokens, texts, texts, random tokens);
     "exit" (the exit door: one run at Lpp, only when the door is open: a run failed at Lp on this
     machine, or the settings say "door_open"); "fixed" (its "levels" and "runs" only). A margin or exit block
     without margin loads is skipped.
A level of the trace replays the first requests of the trace whose replayed arrival time is below the level's duration
(as the bench does), with --ignore-eos and --save-detailed, and its own PYTHONHASHSEED (a counter over the whole run,
kept in state.json). Long levels last long enough for at least long_min_requests requests (and long_min_seconds).
Right after each level, the container checks what makes the level's load the one written in the file: no failed
request, every request with the trace's lengths, the lag of each send behind the trace's time (p99 <= 10 ms, max <=
100 ms, as check C1, on the raw values), the plugin's proof line; it records, per copy, the requests the server
finished and the most it ran at once (from its counters), the router's "Power-of-two selection" lines of the level
(how many, the gap between the two loads it compared, the copy chosen), the role of the level (search, margin, exit,
gap) and its traffic (texts or random), and counts, request by request, the requests over each limit, by which a
level holds or not (MLPerf's early stopping, search.py). A long level whose client was late runs once more
(search._level); two late in a row, or failed requests, break a margin, exit or gap block, which then runs again
once. The full checks C1 and C2 (check_bench.py) run locally afterwards on every block folder.

Files: on the volume serve-ladder-results, runs/<run_id>/ holds settings.json, state.json (with the md5 of the code
that ran, the router's version, the margin loads, each finished block's long levels, whether the exit door opened)
and one folder per block, block_<k>_<setup>/, laid out like a bench run (settings.json, summary.json with
steps.levels, level_*.json, client and server logs, router.log, metrics_samples.jsonl, gpu_clocks.csv), so
check_bench.py reads it as it is. The level_*.json files keep the model's answers (generated_texts): never published
as they are (public_copy.py writes the publishable copy).

Interruptions and broken blocks: a run_id runs in one container
only. If Modal starts the call again (a preemption), the new container finds the earlier one in state.json, writes
so, and stops before any block. A block that fails is run again once, at once, in the same container, if the time to
start its servers (server_ready_s) is left; the folder of the failed attempt is moved aside. state.json keeps the
outcome of each block: blocks_done; blocks_failed (failed twice; the first error in blocks_retried); blocks_cut
(stopped by the container's time, or by TextsExhausted: its pass is empty); blocks_skipped (a margin or
exit block without margin loads, an exit block whose door is closed, a block whose setup broke twice on this machine,
every block after two blocks in a row that broke twice, every block after the machine stopped).

Usage, for a run tied to the PC (client modal 1.6.3, from this folder, never interrupted with Ctrl-C; a launcher
that deploys this file and hands the run over by .spawn() frees the run from the PC):
  setsid nohup modal run --detach modal_cost.py --settings <settings file> --run-id <id> \\
      > <log file> 2>&1 < /dev/null &
"""
import collections
import gzip
import hashlib
import json
import math
import os
import re
import resource
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bench"))
sys.path.insert(0, os.path.join(HERE, "..", "step1_quality"))
import kernels  # noqa: E402
import modal_bench as bench  # noqa: E402
import nemo_eval_core as core  # noqa: E402  (step 1's start checks: the options line, the triton files)
import search  # noqa: E402

APP = modal.App("serve-ladder-cost")
MODELS = modal.Volume.from_name("serve-ladder-models", create_if_missing=True)
RESULTS = modal.Volume.from_name("serve-ladder-results", create_if_missing=True)
image = bench.image.add_local_python_source("modal_bench", "search", "kernels", "nemo_eval_core")
LOCAL = "/tmp/run"
RESULTS_DIR = "/results"  # where the volume serve-ladder-results is mounted (a test runs run() on a folder of its own)
RUN_ID = re.compile(r"^[a-z0-9][a-z0-9_.-]{2,80}$")
FINGERPRINT_SEED = 999999  # the fingerprint level keeps the same prompts in every container
FORBIDDEN_OPTIONS = ("--gpu-memory-utilization", "--kv-cache-memory", "--moe-backend", "--speculative-config")
REQUIRED = ("name", "gpu", "cpu", "memory_mib", "timeout_s", "trace", "trace_md5", "chunk_tokens_per_hash_id",
            "served_model_name", "server_ready_s", "slo_ms", "five_questions_min_right", "models", "formats", "setups",
            "schedule", "warmup_level", "search", "search_seconds", "long_min_requests", "long_min_seconds", "texts",
            "router", "start_checks", "margin_step", "gpu_clocks_ms")
KINDS = ("search", "margin", "exit", "fixed")
ROUTER_POLICIES = ("round_robin", "power_of_two")
CODE = ("modal_cost.py", "search.py", "modal_bench.py", "kernels.py", "nemo_eval_core.py", "hybrid_trace.py")
# the client: vLLM's own command with Python's garbage collector disabled (modal_bench.py), and the hybrid trace's
# plugin installed before vLLM's main (bench/hybrid_trace.py, held by the image in bench.PLUGIN_DIR)
CLIENT = [sys.executable, "-c", "import gc, sys; gc.disable(); sys.path.insert(0, %r); import hybrid_trace; "
                                "hybrid_trace.install(); sys.argv = ['vllm'] + sys.argv[1:]; "
                                "from vllm.entrypoints.cli.main import main; main()" % bench.PLUGIN_DIR]
TEXT_SET_ENV = "SERVE_LADDER_TEXT_SET"  # the plugin's variable (hybrid_trace.ENV_SET)
PROOF = "hybrid_trace:"
# the five questions of step 1 (step1_quality/modal_nemo_eval.py, QUESTIONS; test_cost_parts.py checks they are the same)
QUESTIONS = [
    ("Combien font 12 fois 7 ? Réponds par un nombre.", "84"),
    ("What is the capital of France? Answer with one word.", "Paris"),
    ("How many days are there in a week? Answer with a number.", "7"),
    ("Translate 'chat' from French to English. One word.", "cat"),
    ("What is 100 minus 37? Answer with a number.", "63"),
]
REPORTED = {"kv_cache_tokens": re.compile(r"GPU KV cache size: ([0-9,]+) tokens"),
            "requests_of_max_model_len": re.compile(r"Maximum concurrency for [0-9,]+ tokens per request: ([0-9.]+)x"),
            "kv_cache_blocks": re.compile(r"Extended KV cache to ([0-9]+) blocks"),
            "kv_cache_gib": re.compile(r"Extended KV cache to [0-9]+ blocks \(([0-9.]+) GiB\)"),
            "kv_lcm_block_sizes": re.compile(r"kv lcm block sizes:? *([0-9][0-9, ]*)")}
LOG_NOTES = re.compile(r"JIT compil|jit_monitor|sampling parameters|padd(ed|ing) .*intermediate|WARNING.*MoE",
                       re.IGNORECASE)
ROUTER_WARNING = re.compile(r"unhealthy|circuit", re.IGNORECASE)
ROUTER_ERROR = re.compile(r"Failed to send|ERROR|WARN")  # the filter extended to these words
ANSI = re.compile(r"\x1b\[[0-9;]*m")
SELECTION = re.compile(r"Power-of-two selection: (\S+?)=(\d+) vs (\S+?)=(\d+) -> selected (\S+)")
GPU_QUERY = ("timestamp,index,clocks.sm,clocks.mem,power.draw,temperature.gpu,clocks_event_reasons.active")


class BlockFailed(Exception):
    pass


class TextsExhausted(Exception):
    """A level would need a text set beyond the settings' (a 17th, or more lines than a set holds): the
    machine stops before the level starts."""


def relaunched(state):
    """A run_id runs in one container only. A container that finds earlier containers
    in state.json was started again by Modal (a preemption): it stops at once."""
    return bool(state.get("containers"))


def loads_from_limit(limit, heavier, step):
    """The margin loads: L the limit, H the failed long level just heavier, Lp = L x step and
    Lpp = Lp x step, at three digits (search.round3)."""
    lp = search.round3(limit * step)
    return {"L": limit, "H": heavier, "Lp": lp, "Lpp": search.round3(lp * step)}


def margin_loads(s, state):
    """The margin loads: the settings' (a later machine: the margin loads of machine 1's search, written in its
    settings), else those of this machine's search (state.json); None without a limit."""
    return s.get("margin_loads") or state.get("margin_loads")


def counted_levels(levels, role):
    """The long levels of one finished block that count: in a search, the last valid attempt of each speed;
    in a margin, exit or gap block, every valid run. A level that counts neither way (late,
    errors) has holds None and is left out."""
    valid = [lv for lv in levels if lv.get("holds") is not None]
    if role == "search":
        last = {}
        for lv in valid:
            last.pop(lv["m"], None)
            last[lv["m"]] = lv
        return list(last.values())
    return valid


def door_open(s, state):
    """The exit door opens when a run failed at Lp on this machine (search or margin, in a
    finished block), or when the settings say so (machine 1 opened it, or the door's own container)."""
    if s.get("door_open"):
        return True
    loads = margin_loads(s, state)
    if not loads:
        return False
    for k in state.get("blocks_done", []):
        for role, levels in state.get("block_levels", {}).get(str(k), {}).items():
            if any(lv["m"] == loads["Lp"] and lv["holds"] is False for lv in counted_levels(levels, role)):
                return True
    return False


def version_tuple(text):
    try:
        return tuple(int(x) for x in str(text).split(".")[:3])
    except ValueError:
        return None


def router_version():
    """vllm-router's version in this container (None if it is not installed)."""
    try:
        from importlib.metadata import version
        return version("vllm-router")
    except Exception:  # noqa: BLE001
        return None


def router_refused(policy, version):
    """power_of_two is refused below 0.1.17, where it draws at random."""
    if policy not in ROUTER_POLICIES:
        return "router policy %r is not one of %s" % (policy, ", ".join(ROUTER_POLICIES))
    v = version_tuple(version)
    if policy == "power_of_two" and (v is None or v < (0, 1, 17)):
        return "power_of_two needs vllm-router 0.1.17 or later, this container has %s" % version
    return None


def router_command(policy, ports, port=8000):
    """The router's command: vllm-router in front of the copies, the settings' policy, retries disabled."""
    return (["vllm-router", "--host", "127.0.0.1", "--port", str(port), "--policy", policy, "--disable-retries",
             "--worker-urls"] + ["http://127.0.0.1:%d" % p for p in ports])


def run_block_twice(make_block, state, on_end):
    """A block that fails is run again once, at once, in the same container, if the time to
    start its servers (server_ready_s) is left. make_block(attempt) builds a fresh Block; on_end(block) stops and saves
    it. Returns None when an attempt succeeded, else the last error; a block run again has its first error in
    state["blocks_retried"] (only then: a block not run again is not there). TextsExhausted is never run again: the
    block is ended and the exception goes on (the machine stops)."""
    error = None
    for attempt in (1, 2):
        block = make_block(attempt)
        try:
            block.start()
            block.run()
            error = None
        except BlockFailed as e:
            block.summary["error"] = str(e)
            error = str(e)
        except TextsExhausted as e:
            block.summary["error"] = str(e)
            block.summary["texts_exhausted"] = True
            raise
        finally:
            on_end(block)
        if error is None:
            return None
        if attempt == 1:
            if block.left() < block.s["server_ready_s"]:  # not the time to start the servers again
                return error
            state.setdefault("blocks_retried", {})[str(block.k)] = error
    return error


def fmt_m(m):
    return ("%g" % m).replace(".", "p")


def _md5(path):
    return bench._md5(path) if os.path.exists(path) else None


def _code_md5():
    """The md5 of the code that runs: next to this file in the container (/root), the plugin in bench.PLUGIN_DIR; on
    the PC, in the project's folders."""
    out = {}
    for name in CODE:
        out[name] = None
        for d in (HERE, os.path.join(HERE, "..", "bench"), os.path.join(HERE, "..", "step1_quality"),
                  bench.PLUGIN_DIR):
            if os.path.exists(os.path.join(d, name)):
                out[name] = bench._md5(os.path.join(d, name))
                break
    return out


def _nvidia_smi(query):
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=" + query, "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=60).stdout
        return [l.strip() for l in out.splitlines() if l.strip()]
    except Exception as e:  # noqa: BLE001
        return ["unknown: %s" % str(e)[:200]]


def _raise_open_files():
    """Raise this process's open-file limit to its maximum, once, before anything starts: the client and the router
    (thousands of connections) inherit it."""
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))
        return resource.getrlimit(resource.RLIMIT_NOFILE)
    except (ValueError, OSError) as e:
        return "not raised: %s" % e


def cpu_fingerprint():
    """A fixed single-core Python workload (the client is one Python process), best of three, in seconds: it lets the
    client probe's machine be compared with each B200 machine, whose processor model gVisor may hide."""
    best = None
    for _ in range(3):
        t0 = time.perf_counter()
        x = 0
        for i in range(3_000_000):
            x = (x + i * i) % 1_000_003
        d = {}
        for i in range(300_000):
            d[str(i)] = i
        json.dumps(d)
        t = time.perf_counter() - t0
        best = t if best is None else min(best, t)
    return round(best, 3)


def _commit(src_dir, vol_dir, names=None):
    """Copy the closed files of src_dir to vol_dir and commit; return an error text instead of raising."""
    try:
        os.makedirs(vol_dir, exist_ok=True)
        for name in (names or os.listdir(src_dir)):
            src = os.path.join(src_dir, name)
            if os.path.isfile(src):
                shutil.copyfile(src, os.path.join(vol_dir, name))
        RESULTS.commit()
        return None
    except Exception as e:  # noqa: BLE001
        return str(e)[:300]


def _write_json(path, data):
    with open(path, "w") as f:
        json.dump(data, f, indent=1)


def _trace_times(path):
    """The trace's times and lengths (its hash ids are not needed here)."""
    out = []
    with open(path) as f:
        for line in f:
            e = json.loads(line)
            out.append({"timestamp": e["timestamp"], "input_length": e["input_length"],
                        "output_length": e["output_length"]})
    return out


def _long_seconds(trace, m, s):
    """Duration of a long level at speed m: at least long_min_seconds, and long enough for long_min_requests."""
    n = s["long_min_requests"]
    need = trace[n - 1]["timestamp"] * m + 0.001 if n <= len(trace) else float("inf")
    return max(s["long_min_seconds"], math.ceil(need))


def _lags(result, trace, n, m):
    """Raw lags of the sends behind the trace's times (ms, counted from the first send), sorted; [] without data."""
    starts = result.get("start_times") or []
    return sorted(((st - starts[0]) - (t["timestamp"] - trace[0]["timestamp"]) * m) * 1000
                  for st, t in zip(starts, trace[:n])) if starts else []


def _check_level(result, trace, n, m, on_time_required, p99_max_ms=10, max_max_ms=100):
    """What makes the level's load the one of the file: failed requests, lengths, and the lag of each send; decided on
    the raw values, rounded only for the record."""
    errors = sum(1 for e in result.get("errors", []) if e) + max(0, n - len(result.get("errors", [])))
    lengths_ok = (list(result.get("input_lens", [])) == [t["input_length"] for t in trace[:n]]
                  and list(result.get("output_lens", [])) == [t["output_length"] for t in trace[:n]])
    lags = _lags(result, trace, n, m)
    p99 = lags[min(len(lags) - 1, int(0.99 * len(lags)))] if lags else None
    on_time = bool(lags) and p99 <= p99_max_ms and lags[-1] <= max_max_ms
    lag = {"p99": round(p99, 2), "max": round(lags[-1], 2)} if lags else None
    return errors, lengths_ok and (on_time or not on_time_required), lag


def _per_copy(samples_path, ports, t0, t1):
    """Per server, from its counters: requests finished during [t0, t1] and the most requests it ran at once."""
    out = {}
    try:
        with open(samples_path) as f:
            rows = [json.loads(l) for l in f if l.strip().endswith("}")]
    except OSError:
        return None
    for port in ports:
        series = []
        for r in rows:
            if r.get("port") != port or "lines" not in r:
                continue
            done = running = None
            for line in r["lines"]:
                metric, _, value = line.rpartition(" ")
                key = metric.split("{")[0]
                if key in ("vllm:request_success", "vllm:request_success_total"):
                    done = (done or 0.0) + float(value)
                elif key == "vllm:num_requests_running":
                    running = (running or 0.0) + float(value)
            series.append((r["t"], done, running))
        before = [d for t, d, _ in series if t <= t0 and d is not None]
        after = [d for t, d, _ in series if t >= t1 and d is not None]
        inside = [x for t, _, x in series if t0 <= t <= t1 and x is not None]
        out[str(port)] = {"finished": after[0] - before[-1] if before and after else None,
                          "max_running": max(inside) if inside else None}
    return out


def set_prefix_md5(path, n):
    """The md5 of the first n lines of a text set (the lines the plugin hashes as it sends them)."""
    h = hashlib.md5()
    with gzip.open(path, "rb") as f:
        for _ in range(n):
            line = f.readline()
            if not line:
                return None
            h.update(line)
    return h.hexdigest()


def plugin_proof(log_text, text_set, n):
    """The plugin's proof line of a level, read in its client log; ok when it is exactly the one expected
    (with a set: the settings' md5 of the set, n prompts replaced of n, the md5 of the set's first n lines; without
    one: no set, 0 prompts replaced)."""
    lines = [l[l.index(PROOF):].strip() for l in log_text.splitlines() if PROOF in l and not l.startswith("$ ")]
    if text_set is None:
        want = "%s no set, 0 prompts replaced, %d requests" % (PROOF, n)
    else:
        want = ("%s set md5 %s, lines read %d, prompts replaced %d of %d requests, md5 of the prompts sent %s"
                % (PROOF, text_set["md5"], n, n, n, set_prefix_md5(text_set["path"], n)))
    return {"ok": lines == [want], "lines": lines[:3]}


def router_selections(text):
    """The router's "Power-of-two selection" lines of a level (router.log written during it): how many, the gap
    between the two loads compared (mean, max), and how many times each copy was chosen."""
    gaps, chosen = [], collections.Counter()
    for line in text.splitlines():
        m = SELECTION.search(ANSI.sub("", line))
        if m:
            gaps.append(abs(int(m.group(2)) - int(m.group(4))))
            chosen[m.group(5)] += 1
    return {"selections": len(gaps), "load_gap_mean": round(sum(gaps) / len(gaps), 3) if gaps else None,
            "load_gap_max": max(gaps) if gaps else None, "selected": dict(sorted(chosen.items()))}


def kernels_as_expected(found, want):
    """Step 1's rule (modal_nemo_eval.kernels_as_expected, the same; test_cost_parts.py compares them): every MoE
    backend the expected one, the NVFP4 GEMM kernel among those found, no slow fallback."""
    return bool(found["slow_fallback"] is False and found["moe_backends"]
                and all(m == want["moe"] for m in found["moe_backends"]) and want["nvfp4_gemm"] in found["nvfp4_gemm"])


def copy_start_failures(check):
    """The start checks of one copy that failed, from what Block._start_checks read."""
    out = []
    if check["args_differences"]:
        out.append("server options differ from step 1's: %s" % "; ".join(check["args_differences"][:5]))
    if not check["kernels_as_expected"]:
        out.append("MoE or NVFP4 kernel not step 1's, or a slow fallback")
    if not check["cvt_rs_files"]:
        out.append("no file with the stochastic-rounding instruction in the copy's triton cache")
    if not check["five_questions_ok"]:
        out.append("too few right answers to the five questions")
    if not check["reasoning_parser_ok"]:
        out.append("reasoning parser md5 differs")
    return out


class Block:
    """One setup's servers and the client work of one block; every file of the block lives in its own folder."""

    def __init__(self, s, k, spec, run_dir_vol, state, first_in_container, deadline):
        self.s, self.k, self.spec, self.state, self.deadline = s, k, spec, state, deadline
        self.setup_name = spec["setup"]
        self.setup = s["setups"][spec["setup"]]
        self.model = s["models"][self.setup["model"]]
        self.name = "block_%02d_%s" % (k, spec["setup"])
        self.local = os.path.join(LOCAL, self.name)
        self.vol = os.path.join(run_dir_vol, self.name)
        self.first_in_container = first_in_container
        self.procs, self.logs, self.ports = [], [], []
        self.role, self.traffic, self.text_set_path = spec["kind"], "texts", None
        self.gpus = list(range(self.setup["copies"] * self.setup["tp"]))
        self.summary = {"run_id": state["run_id"], "block": k, "setup": spec["setup"], "kind": spec["kind"],
                        "gap": bool(spec.get("gap")), "start": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "gpus": _nvidia_smi("index,uuid,name,pci.bus_id,clocks.max.sm,memory.total"),
                        "router": {"policy": s.get("router", {}).get("policy"), "version": state.get("router_version")},
                        "steps": {"levels": []}, "other_runs": []}

    def left(self, margin=300):
        """Seconds the container has left, minus a margin to stop and save."""
        return self.deadline - time.time() - margin

    # servers -------------------------------------------------------------------------------------------------------
    def _gpus_empty(self):
        t0 = time.time()
        while True:
            used = _nvidia_smi("index,memory.used")
            try:
                mib = {int(l.split(",")[0]): float(l.split(",")[1]) for l in used}
            except (ValueError, IndexError):
                mib = {}
            if mib and all(mib.get(g, float("inf")) < 1024 for g in self.gpus):
                self.summary["gpu_memory_used_mib_before"] = mib
                return
            if time.time() - t0 > 120:
                self.summary["gpu_memory_used_mib_before"] = mib or used
                raise BlockFailed("a GPU of this block still holds memory before its servers start")
            time.sleep(5)

    def _start_gpu_clocks(self):
        """The GPUs' clocks, power, temperature and clock-event reasons every gpu_clocks_ms, into gpu_clocks.csv; a
        side measure: if it cannot start, the block goes on and says so."""
        try:
            self.clock_log = open(os.path.join(self.local, "gpu_clocks.err"), "w")
            self.clock_proc = subprocess.Popen(
                ["nvidia-smi", "--query-gpu=" + GPU_QUERY, "--format=csv,noheader,nounits",
                 "-lms", str(self.s["gpu_clocks_ms"]), "-f", os.path.join(self.local, "gpu_clocks.csv")],
                stdout=self.clock_log, stderr=subprocess.STDOUT, start_new_session=True)
            self.summary["gpu_clocks"] = {"file": "gpu_clocks.csv", "every_ms": self.s["gpu_clocks_ms"]}
        except OSError as e:
            self.summary["gpu_clocks"] = {"error": str(e)[:300]}

    def start(self):
        s, setup = self.s, self.setup
        os.makedirs(self.local, exist_ok=True)
        _write_json(os.path.join(self.local, "settings.json"), dict(s, block=self.spec))  # check_bench reads trace_md5
        self._gpus_empty()
        self._start_gpu_clocks()
        args = s["formats"][self.model["format"]]
        t0 = time.time()
        self.homes = []
        for i in range(setup["copies"]):
            port = 8001 + i
            env = dict(os.environ, VLLM_HTTP_TIMEOUT_KEEP_ALIVE=str(bench.SERVER_KEEP_ALIVE_S))
            cmd = ["vllm", "serve", self.model["dir"], "--served-model-name", s["served_model_name"], "--port", str(port)]
            if setup["copies"] > 1:
                env["CUDA_VISIBLE_DEVICES"] = str(i)
                env["HOME"] = "/root/copy%d" % i  # own compile caches: the two copies start at the same moment
                os.makedirs(env["HOME"], exist_ok=True)
            else:
                env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in range(setup["tp"]))
                cmd += ["--tensor-parallel-size", str(setup["tp"])]
            self.homes.append(env.get("HOME"))
            self.logs.append(open(os.path.join(self.local, "server_%d.log" % i), "w"))
            self.procs.append(subprocess.Popen(cmd + args, stdout=self.logs[-1], stderr=subprocess.STDOUT, env=env,
                                               start_new_session=True))
            self.ports.append(port)
        deadline = t0 + min(s["server_ready_s"], max(60, self.left()))
        healthy = all(bench._wait_healthy(p, deadline, proc) for p, proc in zip(self.ports, self.procs))
        self.summary["steps"]["servers_ready_s"] = round(time.time() - t0)
        self.entry_port = self.ports[0]
        self.summary["vllm_reported"] = self._reported()
        if not healthy:
            raise BlockFailed("servers not healthy (dead process or deadline)")
        self._start_checks()
        if setup["copies"] > 1:
            self.logs.append(open(os.path.join(self.local, "router.log"), "w"))
            self.procs.append(subprocess.Popen(router_command(s["router"]["policy"], self.ports),
                                               stdout=self.logs[-1], stderr=subprocess.STDOUT, start_new_session=True))
            self.entry_port = 8000
            if not bench._wait_healthy(8000, time.time() + 120, self.procs[-1]):
                raise BlockFailed("router not healthy")
        self.stop_sampler = threading.Event()
        self.sampler = threading.Thread(target=bench._sampler, daemon=True,
                                        args=(self.ports, os.path.join(self.local, "metrics_samples.jsonl"),
                                              self.stop_sampler))
        self.sampler.start()
        self.save()

    def _five_questions(self, port):
        s = self.s
        right, answers = 0, []
        for q, want in QUESTIONS:
            body = json.dumps({"model": s["served_model_name"], "messages": [{"role": "user", "content": q}],
                               "temperature": 0, "max_tokens": 64,
                               "chat_template_kwargs": {"enable_thinking": False}}).encode()
            req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % port, data=body,
                                         headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=max(5, min(120, self.left()))) as r:
                    text = json.loads(r.read())["choices"][0]["message"]["content"] or ""
            except Exception as e:  # noqa: BLE001
                text = "error: %s" % str(e)[:200]
            ok = re.search(r"(?<!\w)" + re.escape(want) + r"(?!\w)", text, re.IGNORECASE) is not None
            right += ok
            answers.append({"question": q, "expected": want, "answer": text[:300], "right": ok})
        return right, answers

    def _start_checks(self):
        """Step 1's start checks on each copy: any failure stops the block."""
        s, sc = self.s, self.s["start_checks"]
        out, failures = [], []
        parser = self.model.get("reasoning_parser_file")
        parser_ok = (parser is None
                     or _md5(os.path.join(self.model["dir"], parser)) == self.model["reasoning_parser_md5"])
        for i, port in enumerate(self.ports):
            with open(os.path.join(self.local, "server_%d.log" % i), errors="replace") as f:
                text = f.read()
            found_args = core.server_start_lines(text)["non_default_args"]
            found = kernels.read(text.splitlines())
            right, answers = self._five_questions(port)
            home = self.homes[i] or os.environ.get("HOME", "/root")
            roots = [os.environ.get("TRITON_CACHE_DIR"), os.path.join(home, ".triton"), os.path.join(home, ".cache")]
            check = {"port": port, "args_differences": core.args_differences(
                         found_args, dict(sc["expected_non_default_args"], port=port)),
                     "kernels": {k: found[k] for k in ("moe_backends", "nvfp4_gemm", "slow_fallback")},
                     "kernels_as_expected": kernels_as_expected(found, sc["kernels_expected"]),
                     "cvt_rs_files": len(core.find_pattern_files(roots, sc["cvt_rs_pattern"])),
                     "five_questions_right": right, "five_questions": answers,
                     "five_questions_ok": right >= s["five_questions_min_right"], "reasoning_parser_ok": parser_ok}
            check["failures"] = copy_start_failures(check)
            failures += ["copy %d: %s" % (i, f) for f in check["failures"]]
            out.append(check)
        self.summary["start_checks"] = out
        if failures:
            raise BlockFailed("start checks failed: " + " | ".join(failures))

    def _reported(self):
        out = []
        for i in range(self.setup["copies"]):
            path = os.path.join(self.local, "server_%d.log" % i)
            found = {}
            if os.path.exists(path):
                with open(path, errors="replace") as f:
                    text = f.read()
                for key, pattern in REPORTED.items():
                    m = pattern.findall(text)
                    if m:
                        found[key] = m[-1].strip() if isinstance(m[-1], str) else m[-1]
                found["notes"] = sorted({l.strip()[:300] for l in text.splitlines() if LOG_NOTES.search(l)})[:40]
            out.append(found)
        return out

    def alive(self):
        return all(p.poll() is None for p in self.procs)

    def stop(self):
        if hasattr(self, "stop_sampler"):
            time.sleep(3)  # at least one counter sample after the last window
            self.stop_sampler.set()
            self.sampler.join(timeout=10)
        clock = getattr(self, "clock_proc", None)
        if clock is not None:
            try:
                os.killpg(clock.pid, signal.SIGTERM)
                clock.wait(timeout=30)
            except Exception:  # noqa: BLE001
                pass
        if getattr(self, "clock_log", None) is not None:
            self.clock_log.close()
        for p in reversed(self.procs):
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass
        t0 = time.time()
        for p in self.procs:
            try:
                p.wait(timeout=max(1, 120 - (time.time() - t0)))
            except subprocess.TimeoutExpired:
                pass
        for p in self.procs:  # the whole group, children included (EngineCore, TP workers)
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        for log in self.logs:
            log.close()
        self._router_lines()

    def _router_lines(self):
        """The router log's warning and error lines ("unhealthy", "circuit", "Failed to send", "ERROR",
        "WARN")."""
        path = os.path.join(self.local, "router.log")
        if os.path.exists(path):
            with open(path, errors="replace") as f:
                lines = [ANSI.sub("", l).strip() for l in f]
            self.summary["router_warnings"] = [l[:300] for l in lines
                                               if ROUTER_WARNING.search(l) or ROUTER_ERROR.search(l)][:40]

    def save(self, names=None):
        _write_json(os.path.join(self.local, "summary.json"), self.summary)
        err = _commit(self.local, self.vol, (names + ["summary.json"]) if names else None)
        if err:
            self.summary.setdefault("save_errors", []).append(err)

    # client --------------------------------------------------------------------------------------------------------
    def _client(self, cmd, log_name, timeout, seed):
        """One client run, its time limit cut to the container's time left; "timeout" if it reached the limit. The text
        set of the level (self.text_set_path) goes to the plugin through its variable; none for random tokens."""
        timeout = int(min(timeout, self.left()))
        if timeout < 60:
            raise BlockFailed("not enough container time left for the next client run")
        env = dict(os.environ, PYTHONHASHSEED=str(seed))
        env.pop(TEXT_SET_ENV, None)
        if self.text_set_path:
            env[TEXT_SET_ENV] = self.text_set_path
        with open(os.path.join(self.local, log_name), "w") as log:
            log.write("$ " + " ".join(cmd) + "\n")
            log.flush()
            try:
                return subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=timeout, env=env).returncode
            except subprocess.TimeoutExpired:
                return "timeout"

    def _base(self):
        s = self.s
        return CLIENT + ["bench", "serve", "--backend", "openai", "--base-url",
                         "http://127.0.0.1:%d" % self.entry_port, "--endpoint", "/v1/completions",
                         "--model", s["served_model_name"], "--tokenizer", self.model["dir"], "--ignore-eos",
                         "--percentile-metrics", "ttft,tpot,itl,e2el", "--metric-percentiles", "50,90,99",
                         "--goodput", "ttft:%d" % s["slo_ms"]["ttft"], "tpot:%d" % s["slo_ms"]["tpot"],
                         "--save-result", "--save-detailed", "--result-dir", self.local, "--num-warmups", "0"]

    def _text_set(self, place, n):
        """Level number `place` of this server start takes set number `place`; refused (the machine stops)
        when there is no such set, or when the level needs more lines than a set holds."""
        t = self.s["texts"]
        if place > len(t["sets"]) or n > t["lines"]:
            raise TextsExhausted("level %d of block %d (%d requests) would need set %d of %d and %d lines of %d: the "
                                 "machine stops" % (place, self.k, n, place, len(t["sets"]), n, t["lines"]))
        entry = t["sets"][place - 1]
        return {"place": place, "file": entry["file"], "md5": entry["md5"], "path": os.path.join(t["dir"],
                                                                                                 entry["file"])}

    def _router_mark(self):
        path = os.path.join(self.local, "router.log")
        return os.path.getsize(path) if os.path.exists(path) else None

    def _router_since(self, mark):
        path = os.path.join(self.local, "router.log")
        if mark is None or not os.path.exists(path):
            return None
        with open(path, "rb") as f:
            f.seek(mark)
            return router_selections(f.read().decode(errors="replace"))

    def level(self, m, seconds=None, requests=None, max_concurrency=None, kind="fixed"):
        """One level of the trace; returns what the search needs, and records it for check_bench.py. Its traffic is
        self.traffic ("texts": the set of its place; "random": none)."""
        if not self.alive():
            raise BlockFailed("a server or the router died")
        n = requests if requests is not None else bench._requests_within(self.s["trace"], m, seconds)
        place = len(self.summary["steps"]["levels"]) + 1
        text_set = self._text_set(place, n) if self.traffic == "texts" else None  # may stop the machine
        if kind == "fingerprint":
            seed = FINGERPRINT_SEED
        else:
            self.state["levels_run"] += 1
            seed = self.state["levels_run"]
        label = {"warmup": "warmup", "fingerprint": "fingerprint"}.get(kind, "level")
        name = "%s_%02d_m%s" % (label, place, fmt_m(m))
        cmd = self._base() + ["--dataset-name", "timed_trace", "--dataset-path", self.s["trace"],
                              "--timed-trace-chunk-hash-size", str(self.s["chunk_tokens_per_hash_id"]),
                              "--timed-trace-sec-multiplier", str(m), "--num-prompts", str(n),
                              "--result-filename", name + ".json"]
        if max_concurrency:
            cmd += ["--max-concurrency", str(max_concurrency)]
        time.sleep(3)  # at least one counter sample between two windows
        self.text_set_path = text_set["path"] if text_set else None
        mark = self._router_mark()
        t0 = time.time()
        timeout = (seconds or 0) * 3 + 600 if requests is None else 300 + requests * 4
        try:
            rc = self._client(cmd, "client_%s.log" % name, timeout, seed)
        finally:
            self.text_set_path = None
        t1 = time.time()
        time.sleep(2)  # one counter sample after the window
        path = os.path.join(self.local, name + ".json")
        result = json.load(open(path)) if os.path.exists(path) else {}
        errors, on_time, lag = _check_level(result, TRACE, n, m, on_time_required=not max_concurrency)
        if rc != 0:
            errors = max(errors, 1)
        log_path = os.path.join(self.local, "client_%s.log" % name)
        with open(log_path, errors="replace") as f:
            proof = plugin_proof(f.read(), text_set, n)
        if not proof["ok"]:  # without its proof line, the level counts in error
            errors = max(errors, 1)
        counts = {"completed": None, "over_ttft": None, "over_tpot": None}
        if not errors:  # the requests over each limit, counted request by request
            try:
                counts = search.count_over(result, self.s["slo_ms"])
            except (KeyError, ValueError) as e:  # a result the counts cannot read: the block runs again
                raise BlockFailed("the client's detailed result cannot be counted: %s" % e)
        holds = None
        if not errors and on_time and kind in ("search", "long"):
            holds = search.holds(counts, self.s["slo_ms"], kind)
        out = {"name": name, "kind": kind, "role": self.role, "traffic": self.traffic, "sec_multiplier": m,
               "seconds": seconds, "num_prompts": n, "trace_rate_rps": round(n / seconds, 2) if seconds else None,
               "max_concurrency": max_concurrency, "rc": rc, "t0": t0, "t1": t1, "python_hash_seed": seed,
               "text_set": {k: v for k, v in text_set.items() if k != "path"} if text_set else None,
               "plugin_proof": proof, "errors": errors, "client_on_time": on_time, "lag_ms": lag,
               "completed": counts["completed"], "over_ttft": counts["over_ttft"], "over_tpot": counts["over_tpot"],
               "holds": holds, "p99_ttft_ms": result.get("p99_ttft_ms", float("inf")),
               "p99_tpot_ms": result.get("p99_tpot_ms", float("inf")), "mean_ttft_ms": result.get("mean_ttft_ms"),
               "mean_tpot_ms": result.get("mean_tpot_ms"), "output_throughput": result.get("output_throughput"),
               "request_throughput": result.get("request_throughput"), "duration_s": result.get("duration"),
               "router_selection": self._router_since(mark),
               "per_copy": _per_copy(os.path.join(self.local, "metrics_samples.jsonl"), self.ports, t0, t1)}
        self.summary["steps"]["levels"].append(out)
        self.save([name + ".json", "client_%s.log" % name, "metrics_samples.jsonl", "gpu_clocks.csv", "router.log"]
                  + ["server_%d.log" % i for i in range(self.setup["copies"])])
        if rc == "timeout":
            raise BlockFailed("a client run reached its time limit: the server may no longer answer")
        return out

    def measure(self, m, kind):
        seconds = self.s["search_seconds"] if kind == "search" else _long_seconds(TRACE, m, self.s)
        return self.level(m, seconds=seconds, kind=kind)

    def long_level(self, m, traffic="texts"):
        """One counted long level of a margin, exit or gap block: run again once if its client was late; failed
        requests, or late twice in a row, break the block, which runs again once."""
        self.traffic = traffic
        try:
            search._level(self.measure, m, "long", self.s["slo_ms"], [])
        except search.Stop as e:
            raise BlockFailed("a level had failed requests" if str(e) == "errors"
                              else "the client was late twice in a row at m = %g" % m)
        finally:
            self.traffic = "texts"

    def random_run(self, r):
        if not self.alive():
            raise BlockFailed("a server or the router died")
        name = "random_%02d" % (len(self.summary["other_runs"]) + 1)
        cmd = bench.CLIENT + ["bench", "serve", "--backend", r["backend"], "--base-url",
                              "http://127.0.0.1:%d" % self.entry_port, "--endpoint", r["endpoint"],
                              "--model", self.s["served_model_name"], "--tokenizer", self.model["dir"],
                              "--dataset-name", "random", "--random-input-len", str(r["input_len"]),
                              "--random-output-len", str(r["output_len"]), "--num-prompts", str(r["num_prompts"]),
                              "--max-concurrency", str(r["max_concurrency"]), "--save-result", "--save-detailed",
                              "--result-dir", self.local, "--result-filename", name + ".json"]
        t0 = time.time()
        rc = self._client(cmd, "client_%s.log" % name, r["timeout_s"], 900 + self.k)
        path = os.path.join(self.local, name + ".json")
        result = json.load(open(path)) if os.path.exists(path) else {}
        self.summary["other_runs"].append({
            "name": name, "options": r, "rc": rc, "t0": t0, "t1": time.time(),
            "completed": result.get("completed"), "failed": result.get("failed"),
            "output_throughput": result.get("output_throughput"), "mean_ttft_ms": result.get("mean_ttft_ms"),
            "mean_itl_ms": result.get("mean_itl_ms"), "mean_tpot_ms": result.get("mean_tpot_ms")})
        self.save([name + ".json", "client_%s.log" % name])
        if rc == "timeout":
            raise BlockFailed("a client run reached its time limit: the server may no longer answer")

    # the block ---------------------------------------------------------------------------------------------------------
    def run(self):
        s, spec = self.s, self.spec
        w = s["warmup_level"]
        fingerprint = self.first_in_container and self.setup_name == s["schedule"][0]["setup"]
        self.role = "warmup"
        self.level(w[0], seconds=w[1], kind="fingerprint" if fingerprint else "warmup")
        self.role = "fixed"
        for lv in spec.get("levels", []):
            if isinstance(lv, list):
                self.level(lv[0], seconds=lv[1])
            else:
                self.level(lv["m"], requests=lv.get("requests"), seconds=lv.get("seconds"),
                           max_concurrency=lv.get("max_concurrency"))
        if spec["kind"] == "search":
            self.role = "search"
            r = search.search(self.measure, s["search"], s["slo_ms"])
            self.summary["search"] = {k: v for k, v in r.items() if k != "levels"}
            if any(x["errors"] for x in r["levels"]):  # before its margin loads are kept: the block runs again
                raise BlockFailed("a level had failed requests")
            if r["status"] == "ok" and not self.state.get("margin_loads"):
                self.state["margin_loads"] = loads_from_limit(r["m_limit"], r["m_next_heavier"], s["margin_step"])
        elif spec["kind"] in ("margin", "exit"):
            loads = margin_loads(s, self.state)
            self.summary["margin_loads"] = loads
            if spec["kind"] == "margin":
                self.role = "margin"
                self.long_level(loads["L"])
                self.long_level(loads["Lp"])
                if spec.get("gap"):  # random, texts, texts, random, at L, on this server start
                    self.role = "gap"
                    for traffic in ("random", "texts", "texts", "random"):
                        self.long_level(loads["L"], traffic)
            else:
                self.role = "exit"
                self.long_level(loads["Lpp"])
        for r in spec.get("runs", []):
            self.random_run(r)

    def long_levels(self):
        """The block's long levels by role, as state.json keeps them for the exit door (door_open)."""
        out = {}
        for lv in self.summary["steps"]["levels"]:
            if lv["kind"] == "long":
                out.setdefault(lv.get("role"), []).append({"name": lv["name"], "m": lv["sec_multiplier"],
                                                           "holds": lv.get("holds"), "traffic": lv.get("traffic")})
        return out


TRACE = None


def _check_inputs(s):
    """The md5 of the trace, of each model's marker (and of its reasoning parser), of the 16 text
    sets and of their meta; any difference stops the container before any block."""
    out = {"trace_md5": bench._md5(s["trace"]) if os.path.exists(s["trace"]) else None, "models": {}, "texts": {}}
    bad = [] if out["trace_md5"] == s["trace_md5"] else ["trace"]
    for key, m in s["models"].items():
        got = _md5(os.path.join(m["dir"], m["marker"]))
        out["models"][key] = got
        if got != m["marker_md5"]:
            bad.append(key)
        if m.get("reasoning_parser_file"):
            got = _md5(os.path.join(m["dir"], m["reasoning_parser_file"]))
            out["models"][key + " reasoning parser"] = got
            if got != m["reasoning_parser_md5"]:
                bad.append(key + " reasoning parser")
    t = s["texts"]
    for entry in [t["meta"]] + t["sets"]:
        got = _md5(os.path.join(t["dir"], entry["file"]))
        out["texts"][entry["file"]] = got
        if got != entry["md5"]:
            bad.append(entry["file"])
    return out, bad


@APP.function(image=image, gpu="B200", cpu=16, memory=131072, timeout=18000, single_use_containers=True,
              volumes={"/models": MODELS, "/results": RESULTS})
def run(s, run_id):
    global TRACE
    deadline = time.time() + s["timeout_s"]
    os.makedirs(LOCAL, exist_ok=True)
    vol = os.path.join(RESULTS_DIR, "runs", run_id)
    state_path = os.path.join(vol, "state.json")
    RESULTS.reload()
    settings_md5 = hashlib.md5(json.dumps(s, sort_keys=True).encode()).hexdigest()
    if os.path.exists(state_path):
        state = json.load(open(state_path))
        if state["settings_md5"] != settings_md5:
            return {"error": "run_id used before with other settings"}
        if relaunched(state):
            state["containers"].append({"start": time.strftime("%Y-%m-%d %H:%M:%S"),
                                        "stopped": "started again by Modal: stopped before any block; a new "
                                                   "machine needs a new run_id"})
            _write_json(os.path.join(LOCAL, "state.json"), state)
            _commit(LOCAL, vol, ["state.json"])
            return {"run_id": run_id, "error": "started again by Modal: stopped"}
    else:
        state = {"run_id": run_id, "settings_md5": settings_md5, "blocks_done": [], "blocks_failed": {},
                 "levels_run": 0, "block_levels": {}, "containers": []}
    state["router_version"] = router_version()
    state["containers"].append({"start": time.strftime("%Y-%m-%d %H:%M:%S"),
                                "gpus": _nvidia_smi("index,uuid,name,pci.bus_id,clocks.max.sm,memory.total"),
                                "cpu_model": bench._cpu_model(), "cpu_count": os.cpu_count(), "code_md5": _code_md5(),
                                "open_files_limit": _raise_open_files(), "cpu_fingerprint_s": cpu_fingerprint()})
    _write_json(os.path.join(LOCAL, "settings.json"), s)
    inputs, bad = _check_inputs(s)
    state["containers"][-1]["inputs"] = inputs
    refused = router_refused(s["router"]["policy"], state["router_version"])
    if bad or refused:
        state["containers"][-1]["error"] = "; ".join(
            (["inputs differ from the settings: %s" % ", ".join(bad)] if bad else []) + ([refused] if refused else []))
        _write_json(os.path.join(LOCAL, "state.json"), state)
        _commit(LOCAL, vol, ["settings.json", "state.json"])
        return state
    TRACE = _trace_times(s["trace"])
    _write_json(os.path.join(LOCAL, "state.json"), state)
    _commit(LOCAL, vol, ["settings.json", "state.json"])
    first = True
    broke, in_a_row = [], 0  # the setups that broke twice on this machine; blocks broken twice in a row
    for k, spec in enumerate(s["schedule"]):
        key = str(k)
        if k in state["blocks_done"]:
            continue
        skip = None
        if state.get("stopped"):
            skip = "the machine stopped: " + state["stopped"]
        elif in_a_row >= 2:
            skip = "two blocks in a row broke twice: the machine stops"
        elif spec["setup"] in broke:
            skip = "its setup broke twice on this machine"
        elif spec["kind"] in ("margin", "exit") and not margin_loads(s, state):
            skip = "no margin loads: the search gave no limit"
        elif spec["kind"] == "exit" and not door_open(s, state):
            skip = "the exit door is closed: no run failed at Lp"
        if skip:
            state.setdefault("blocks_skipped", {})[key] = skip
            continue
        if deadline - time.time() - 300 < s["server_ready_s"]:  # the same threshold as to run a block again
            state.setdefault("blocks_cut", {})[key] = "not enough container time left to start this block"
            continue

        def make_block(attempt, k=k, spec=spec):
            block = Block(s, k, spec, vol, state, first, deadline)  # a retried first block keeps its fingerprint
            if os.path.exists(block.vol):  # the failed first attempt of this block: kept aside, the block runs again
                os.rename(block.vol, "%s.failed-%s" % (block.vol, time.strftime("%Y%m%d-%H%M%S")))
                RESULTS.commit()
            if os.path.isdir(block.local):
                os.rename(block.local, "%s.failed-%s" % (block.local, time.strftime("%Y%m%d-%H%M%S")))
            state["block_levels"].pop(str(k), None)
            return block

        def on_end(block):
            block.stop()
            block.summary["end"] = time.strftime("%Y-%m-%d %H:%M:%S")
            if os.path.isdir(block.local):
                block.summary["vllm_reported"] = block._reported()
                block.save()
            state["block_levels"][str(block.k)] = block.long_levels()
            _write_json(os.path.join(LOCAL, "state.json"), state)
            _commit(LOCAL, vol, ["state.json"])

        try:
            error = run_block_twice(make_block, state, on_end)
        except TextsExhausted as e:  # the machine stops; this block's pass is empty, like a cut block
            state["stopped"] = "texts exhausted: " + str(e)
            state.setdefault("blocks_cut", {})[key] = "texts exhausted: " + str(e)
            _write_json(os.path.join(LOCAL, "state.json"), state)
            _commit(LOCAL, vol, ["state.json"])
            first = False
            continue
        first = False
        if error is None:
            state["blocks_done"].append(k)
            in_a_row = 0
        elif key not in state.get("blocks_retried", {}):
            state.setdefault("blocks_cut", {})[key] = "failed once, no time left to run it again: " + error
            in_a_row = 0
        elif deadline - time.time() - 300 < 60:  # a second attempt stopped by the container's time
            state.setdefault("blocks_cut", {})[key] = "its second attempt ran out of container time: " + error
            in_a_row = 0
        else:
            state["blocks_failed"][key] = error
            broke.append(spec["setup"])
            in_a_row += 1
        _write_json(os.path.join(LOCAL, "state.json"), state)
        _commit(LOCAL, vol, ["state.json"])
    state["door_open"] = door_open(s, state)
    state["end"] = time.strftime("%Y-%m-%d %H:%M:%S")
    _write_json(os.path.join(LOCAL, "state.json"), state)
    _commit(LOCAL, vol, ["state.json"])
    return {k: state.get(k) for k in ("run_id", "blocks_done", "blocks_failed", "margin_loads", "door_open",
                                      "stopped", "levels_run", "end")}


def _level_ok(lv):
    if isinstance(lv, list):
        return len(lv) == 2 and lv[0] > 0 and lv[1] > 0
    if not isinstance(lv, dict) or not lv.get("m", 0) > 0:
        return False
    if lv.get("requests") is not None:
        return lv["requests"] > 0
    return lv.get("seconds") is not None and lv["seconds"] > 0


def _is_md5(x):
    return isinstance(x, str) and re.fullmatch(r"[0-9a-f]{32}", x) is not None


def check_settings(s, run_id):
    """Refuse, before paying, settings that cannot run as written."""
    errors = []
    missing = [k for k in REQUIRED if k not in s]
    if missing:
        return ["missing settings: %s" % ", ".join(missing)]
    gpus = {"B200": 1, "B200:2": 2}.get(s["gpu"])
    if gpus is None:
        errors.append("gpu must be 'B200' or 'B200:2'")
        gpus = 2
    if not RUN_ID.match(run_id or ""):
        errors.append("run_id must be lower case letters, digits, '_', '.', '-'")
    for name, setup in s["setups"].items():
        if setup["model"] not in s["models"]:
            errors.append("%s: unknown model %s" % (name, setup["model"]))
        elif s["models"][setup["model"]]["format"] not in s["formats"]:
            errors.append("%s: unknown format" % name)
        if setup["copies"] * setup["tp"] > gpus or min(setup["copies"], setup["tp"]) < 1 \
                or (setup["copies"] > 1 and setup["tp"] > 1):
            errors.append("%s: copies x tp must fit the container's GPUs, one of them 1" % name)
    for key, m in s["models"].items():
        if ("reasoning_parser_file" in m) != ("reasoning_parser_md5" in m):
            errors.append("model %s: reasoning_parser_file and reasoning_parser_md5 go together" % key)
    p = s["search"]
    step = s["margin_step"]
    if not (isinstance(step, (int, float)) and not isinstance(step, bool) and 1 < step < p.get("ratio", 2)):
        errors.append("margin_step must be above 1 and below the search ratio")
        step = None
    given = s.get("margin_loads")
    if given is not None:
        if not (isinstance(given, dict) and set(given) == {"L", "H", "Lp", "Lpp"}
                and all(isinstance(given[x], (int, float)) and given[x] > 0 for x in ("L", "Lp", "Lpp"))):
            errors.append("margin_loads needs exactly L, H, Lp, Lpp, positive")
        elif step and (given["Lp"] != search.round3(given["L"] * step)
                       or given["Lpp"] != search.round3(given["Lp"] * step)):
            errors.append("margin_loads: Lp must be L x margin_step and Lpp Lp x it, at three digits")
    if "door_open" in s and type(s["door_open"]) is not bool:
        errors.append("door_open must be true or false")
    seen_search, gaps = set(), 0
    for k, b in enumerate(s["schedule"]):
        if b.get("setup") not in s["setups"]:
            errors.append("block %d: unknown setup" % k)
            continue
        kind = b.get("kind")
        if kind not in KINDS:
            errors.append("block %d: unknown kind %s" % (k, kind))
            continue
        if kind == "search":
            seen_search.add(b["setup"])
        elif kind in ("margin", "exit") and given is None and b["setup"] not in seen_search:
            errors.append("block %d: a %s block needs a search before it or margin_loads" % (k, kind))
        elif kind == "fixed" and not (b.get("levels") or b.get("runs")):
            errors.append("block %d: a fixed block needs levels or runs" % k)
        if b.get("gap"):
            gaps += 1
            if kind != "margin":
                errors.append("block %d: the gap goes at the end of a margin block" % k)
        if not all(_level_ok(lv) for lv in b.get("levels", [])):
            errors.append("block %d: a level needs a positive m and positive seconds or requests" % k)
        for r in b.get("runs", []):
            if set(r) != {"backend", "endpoint", "input_len", "output_len", "num_prompts", "max_concurrency",
                          "timeout_s"}:
                errors.append("block %d: a run needs exactly backend, endpoint, input_len, output_len, num_prompts, "
                              "max_concurrency, timeout_s" % k)
    if gaps > 1:
        errors.append("the gap is measured once: at most one block with gap")
    for name, args in s["formats"].items():
        if any(a.split("=")[0].startswith(FORBIDDEN_OPTIONS) for a in args):
            errors.append("format %s: server options must not set the GPU memory or the KV cache size, the MoE "
                          "kernel nor speculative decoding" % name)
    if set(p) != {"m_start", "m_min", "m_max", "ratio", "max_extra_long"}:
        errors.append("search needs exactly m_start, m_min, m_max, ratio, max_extra_long")
    elif not (0 < p["m_min"] <= p["m_start"] <= p["m_max"] and p["ratio"] > 1
              and type(p["max_extra_long"]) is int and p["max_extra_long"] >= 0):
        errors.append("search: need 0 < m_min <= m_start <= m_max, ratio > 1, max_extra_long a whole number >= 0")
    if not isinstance(s["warmup_level"], list) or not _level_ok(s["warmup_level"]):
        errors.append("warmup_level must be [m, seconds]")
    t = s["texts"]
    if not (isinstance(t, dict) and set(t) == {"dir", "lines", "meta", "sets"} and type(t["lines"]) is int
            and t["lines"] > 0 and isinstance(t["sets"], list) and len(t["sets"]) == 16
            and all(isinstance(e, dict) and set(e) == {"file", "md5"} and _is_md5(e["md5"]) for e in t["sets"])
            and isinstance(t["meta"], dict) and set(t["meta"]) == {"file", "md5"} and _is_md5(t["meta"]["md5"])):
        errors.append("texts needs exactly dir, lines (a whole number), meta {file, md5} and 16 sets {file, md5}")
    r = s["router"]
    if not (isinstance(r, dict) and set(r) == {"policy", "version"}) or r.get("policy") not in ROUTER_POLICIES:
        errors.append("router needs exactly policy (round_robin or power_of_two) and version")
    elif router_refused(r["policy"], r["version"]):
        errors.append("router: " + router_refused(r["policy"], r["version"]))
    elif r["version"] != bench.ROUTER_VERSION:
        errors.append("router: the settings say %s, the image installs %s" % (r["version"], bench.ROUTER_VERSION))
    sc = s["start_checks"]
    if not (isinstance(sc, dict) and set(sc) == {"expected_non_default_args", "kernels_expected", "cvt_rs_pattern"}
            and isinstance(sc["expected_non_default_args"], dict) and "port" not in sc["expected_non_default_args"]
            and isinstance(sc["kernels_expected"], dict) and set(sc["kernels_expected"]) == {"moe", "nvfp4_gemm"}):
        errors.append("start_checks needs exactly expected_non_default_args (without the port), kernels_expected "
                      "{moe, nvfp4_gemm} and cvt_rs_pattern")
    if not (type(s["gpu_clocks_ms"]) is int and 50 <= s["gpu_clocks_ms"] <= 5000):
        errors.append("gpu_clocks_ms must be a whole number of milliseconds, 50 to 5000")
    return errors


@APP.local_entrypoint()
def main(settings: str, run_id: str):
    with open(settings) as f:
        s = json.load(f)
    errors = check_settings(s, run_id)
    if errors:
        raise SystemExit("; ".join(errors))
    result = run.with_options(gpu=s["gpu"], cpu=s["cpu"], memory=s["memory_mib"],
                              timeout=s["timeout_s"]).remote(s, run_id)
    print(json.dumps(result, indent=1))
