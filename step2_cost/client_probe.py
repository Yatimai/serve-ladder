"""serve-ladder step2_cost: the CPU probe of step 2: the whole client, in the image, without a GPU (the command of
modal_cost.py: vLLM's own client, Python's garbage collector off, the hybrid trace's plugin, the text set of each
level's place, read on the volume), replays the new trace through vllm-router (the settings' policy, power_of_two of
0.1.17, retries disabled: modal_cost.router_command) to two fake servers (fake_server.py, --record: each notes the md5
of every prompt it receives), which stream their answers the way vLLM does, with a fixed time to first token and a
fixed time between tokens chosen near the service levels.
The rule, written before the probe: it passes if no request failed, no connection was retried (C1's rule,
check_bench.connection_retries), the router wrote no error line ("ERROR", "Failed to send", "WARN"; its line
"Concurrency queue processor shutting down" at its stop is not one), the client was on time by C1 at every level up
to m = 1 (lag p99 <= 10 ms and max <= 100 ms on raw values; a margin, 5 and 50 ms, noted beside), and the prompts
the fake servers noted are those of the set: for a level with a set, the multiset of their md5 equals that of the
set's first n lines and the plugin's proof line is the expected one; for a level of random tokens, the line "no set,
0 prompts replaced" and none of the set's prompts. Otherwise no dry run: the cause is found and fixed first.
One call runs one settings file in one container; files on the volume
serve-ladder-results, runs/<run_id>/ (settings.json, summary.json, the result files, client_*.log, fake_server_*.log,
the fake servers' notes, router.log), copied after each level; the result files keep no answer of a model (the fake
servers answer " x").
Usage (client modal 1.6.3, from this folder; the PC stays on until the end: .remote()):
  setsid nohup modal run --detach client_probe.py --settings <settings file> --run-id <id> \\
      > <log file> 2>&1 < /dev/null &
"""
import gzip
import hashlib
import json
import os
import resource
import signal
import subprocess
import sys
import time
import urllib.request

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import modal_cost  # noqa: E402
from modal_cost import bench  # noqa: E402
import check_bench  # noqa: E402  (C1's connection retries, unchanged)

APP = modal.App("serve-ladder-client-probe")
image = (modal_cost.image.add_local_python_source("modal_cost", "check_bench")
         .add_local_file(os.path.join(HERE, "fake_server.py"), "/root/fake_server.py"))
LOCAL = "/tmp/probe"
RESULTS_DIR = "/results"  # the volume serve-ladder-results (a test runs probe() on a folder of its own)
FAKE = "/root/fake_server.py"
PORTS, ROUTER_PORT = (8001, 8002), 8000
REQUIRED = ("name", "cpu", "memory_mib", "timeout_s", "trace", "trace_md5", "chunk_tokens_per_hash_id", "texts",
            "tokenizer_dir", "served_model_name", "router", "profile", "long_min_requests", "long_min_seconds",
            "levels")
SHUTDOWN = "Concurrency queue processor shutting down"


def _save(vol, summary, names):
    modal_cost._write_json(os.path.join(LOCAL, "summary.json"), summary)
    err = modal_cost._commit(LOCAL, vol, names + ["summary.json"])
    if err:
        summary.setdefault("save_errors", []).append(err)


def set_md5s(path, n):
    """The md5 of each of the set's first n prompts, as the fake servers note them (json.dumps with no spaces)."""
    out = []
    with gzip.open(path, "rt") as f:
        for _ in range(n):
            out.append(hashlib.md5(json.dumps(json.loads(f.readline()), separators=(",", ":")).encode()).hexdigest())
    return out


def read_notes(prefix_dir, seen):
    """The fake servers' notes written since the last call (seen: file -> lines already read)."""
    new = []
    for name in sorted(os.listdir(prefix_dir)):
        if name.startswith("notes_") and name.endswith(".jsonl"):
            with open(os.path.join(prefix_dir, name)) as f:
                lines = [l for l in f if l.endswith("\n")]
            new += [json.loads(l) for l in lines[seen.get(name, 0):]]
            seen[name] = len(lines)
    return new


def prompts_check(notes, text_set, n, trace, set_path):
    """The prompts the fake servers noted are those of the set (or, without a set, none of the set's)."""
    lengths = sorted((t["input_length"], t["output_length"]) for t in trace[:n])
    got = sorted((x["size"], x["max_tokens"]) for x in notes)
    ok = len(notes) == n and got == lengths and all(x["ignore_eos"] is True for x in notes)
    first = set_md5s(set_path, n)
    if text_set is not None:
        ok = ok and sorted(x["md5"] for x in notes) == sorted(first)
    else:
        ok = ok and not set(x["md5"] for x in notes) & set(first)
    return {"ok": ok, "noted": len(notes)}


def router_errors(path):
    with open(path, errors="replace") as f:
        lines = [modal_cost.ANSI.sub("", l).strip() for l in f]
    return [l[:300] for l in lines if modal_cost.ROUTER_ERROR.search(l) and SHUTDOWN not in l]


def level_rule(lv):
    """The probe's rule for one level (on C1's thresholds; the margin is only noted)."""
    return (lv["errors"] == 0 and lv["rc"] == 0 and lv["on_time"] and not lv["connection_retries"]
            and lv["plugin_proof"]["ok"] and lv["prompts"]["ok"])


def check_probe_settings(s, run_id):
    errors = [k for k in REQUIRED if k not in s]
    if errors:
        return ["missing settings: %s" % ", ".join(errors)]
    if not modal_cost.RUN_ID.match(run_id or ""):
        errors.append("run_id must be lower case letters, digits, '_', '.', '-'")
    refused = modal_cost.router_refused(s["router"]["policy"], s["router"]["version"])
    if refused or s["router"]["version"] != bench.ROUTER_VERSION:
        errors.append("router: %s" % (refused or "not the image's version %s" % bench.ROUTER_VERSION))
    if len(s["texts"]["sets"]) != 16:
        errors.append("texts: 16 sets")
    if not 0 < len(s["levels"]) <= len(s["texts"]["sets"]):
        errors.append("levels: 1 to 16 (level k takes set k)")
    for lv in s["levels"]:
        if set(lv) - {"m", "seconds", "long", "traffic"} or not lv.get("m", 0) > 0 \
                or bool(lv.get("long")) == bool(lv.get("seconds")) or lv.get("traffic", "texts") not in ("texts",
                                                                                                       "random"):
            errors.append("a level needs m, and seconds or long true, and traffic texts or random: %s" % lv)
    return errors


@APP.function(image=image, cpu=16, memory=32768, timeout=3600, single_use_containers=True,
              volumes={"/models": modal_cost.MODELS, "/results": modal_cost.RESULTS})
def probe(s, run_id):
    os.makedirs(LOCAL, exist_ok=True)
    vol = os.path.join(RESULTS_DIR, "runs", run_id)
    t_start = time.time()
    summary = {"run_id": run_id, "settings": s["name"], "start": time.strftime("%Y-%m-%d %H:%M:%S"),
               "cpu_model": bench._cpu_model(), "cpu_count": os.cpu_count(),
               "open_files_limit": modal_cost._raise_open_files(), "cpu_fingerprint_s": modal_cost.cpu_fingerprint(),
               "code_md5": dict(modal_cost._code_md5(), **{n: modal_cost._md5(os.path.join(HERE, n)) for n in
                                                          ("client_probe.py", "fake_server.py", "check_bench.py")}),
               "router_version": modal_cost.router_version(), "levels": []}
    modal_cost._write_json(os.path.join(LOCAL, "settings.json"), s)
    s_inputs = dict(s, models={}, texts=s["texts"])
    inputs, bad = modal_cost._check_inputs(s_inputs)
    summary["inputs"] = inputs
    refused = modal_cost.router_refused(s["router"]["policy"], summary["router_version"])
    if bad or refused:
        summary["error"] = "; ".join((["inputs differ: %s" % ", ".join(bad)] if bad else []) + ([refused] if refused
                                                                                              else []))
        _save(vol, summary, ["settings.json"])
        return summary
    trace = modal_cost._trace_times(s["trace"])
    p = s["profile"]
    procs, logs = [], []
    try:
        for port in PORTS:
            logs.append(open(os.path.join(LOCAL, "fake_server_%d.log" % port), "w"))
            procs.append(subprocess.Popen(
                [sys.executable, FAKE, "--port", str(port), "--ttft-ms", str(p["ttft_ms"]), "--itl-ms",
                 str(p["itl_ms"]), "--workers", str(p["workers"]), "--record", os.path.join(LOCAL, "notes_%d" % port)],
                stdout=logs[-1], stderr=subprocess.STDOUT, start_new_session=True))
        healthy = all(bench._wait_healthy(port, time.time() + 120, proc) for port, proc in zip(PORTS, procs))
        logs.append(open(os.path.join(LOCAL, "router.log"), "w"))
        procs.append(subprocess.Popen(modal_cost.router_command(s["router"]["policy"], PORTS, ROUTER_PORT),
                                      stdout=logs[-1], stderr=subprocess.STDOUT, start_new_session=True))
        if not (healthy and bench._wait_healthy(ROUTER_PORT, time.time() + 120, procs[-1])):
            summary["error"] = "fake servers or router not healthy"
            return summary
        seen = {}
        for place, lv in enumerate(s["levels"], start=1):
            m = lv["m"]
            seconds = modal_cost._long_seconds(trace, m, s) if lv.get("long") else lv["seconds"]
            n = bench._requests_within(s["trace"], m, seconds)
            traffic = lv.get("traffic", "texts")
            entry = s["texts"]["sets"][place - 1]
            set_path = os.path.join(s["texts"]["dir"], entry["file"])
            text_set = dict(entry, path=set_path) if traffic == "texts" else None
            name = "level_%02d_m%s" % (place, modal_cost.fmt_m(m))
            cmd = modal_cost.CLIENT + [
                "bench", "serve", "--backend", "openai", "--base-url", "http://127.0.0.1:%d" % ROUTER_PORT,
                "--endpoint", "/v1/completions", "--model", s["served_model_name"], "--tokenizer", s["tokenizer_dir"],
                "--ignore-eos",
                "--percentile-metrics", "ttft,tpot,itl,e2el", "--metric-percentiles", "50,90,99", "--save-result",
                "--save-detailed", "--result-dir", LOCAL, "--num-warmups", "0", "--dataset-name", "timed_trace",
                "--dataset-path", s["trace"], "--timed-trace-chunk-hash-size", str(s["chunk_tokens_per_hash_id"]),
                "--timed-trace-sec-multiplier", str(m), "--num-prompts", str(n), "--result-filename", name + ".json"]
            env = dict(os.environ, PYTHONHASHSEED=str(place))
            env.pop(modal_cost.TEXT_SET_ENV, None)
            if text_set:
                env[modal_cost.TEXT_SET_ENV] = set_path
            before = resource.getrusage(resource.RUSAGE_CHILDREN)
            t0 = time.time()
            with open(os.path.join(LOCAL, "client_%s.log" % name), "w") as clog:
                clog.write("$ " + " ".join(cmd) + "\n")
                clog.flush()
                try:
                    rc = subprocess.run(cmd, stdout=clog, stderr=subprocess.STDOUT, env=env,
                                        timeout=max(60, min(seconds * 3 + 600, t_start + s["timeout_s"] - 300
                                                            - time.time()))).returncode
                except subprocess.TimeoutExpired:
                    rc = "timeout"
            t1 = time.time()
            after = resource.getrusage(resource.RUSAGE_CHILDREN)
            time.sleep(1)
            path = os.path.join(LOCAL, name + ".json")
            result = json.load(open(path)) if os.path.exists(path) else {}
            errors, on_time, lag = modal_cost._check_level(result, trace, n, m, True)
            _, margin, _ = modal_cost._check_level(result, trace, n, m, True, p99_max_ms=5, max_max_ms=50)
            ok = [not e for e in result.get("errors", [])]
            retries, others = (check_bench.connection_retries(result["start_times"], result["ttfts"], ok)
                               if result.get("start_times") else ([], 0))
            with open(os.path.join(LOCAL, "client_%s.log" % name), errors="replace") as f:
                proof = modal_cost.plugin_proof(f.read(), text_set, n)
            notes = read_notes(LOCAL, seen)
            out = {"name": name, "place": place, "traffic": traffic, "text_set": entry["file"] if text_set else None,
                   "sec_multiplier": m, "seconds": seconds, "num_prompts": n, "rc": rc, "t0": t0, "t1": t1,
                   "errors": errors, "on_time": on_time, "on_time_with_margin_d34": margin, "lag_ms": lag,
                   "connection_retries": retries, "other_ttft_outliers": others, "plugin_proof": proof,
                   "prompts": prompts_check(notes, text_set, n, trace, set_path),
                   "client_cpu_s": round((after.ru_utime + after.ru_stime) - (before.ru_utime + before.ru_stime), 1),
                   "duration_s": result.get("duration")}
            out["rule"] = level_rule(out)
            summary["levels"].append(out)
            _save(vol, summary, [name + ".json", "client_%s.log" % name, "router.log"]
                  + [n_ for n_ in os.listdir(LOCAL) if n_.startswith("notes_")])
    finally:
        for proc in reversed(procs):
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=30)
            except Exception:  # noqa: BLE001
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except Exception:  # noqa: BLE001
                    pass
        for log in logs:
            log.close()
        if os.path.exists(os.path.join(LOCAL, "router.log")):
            summary["router_errors"] = router_errors(os.path.join(LOCAL, "router.log"))
        summary["passes"] = (not summary.get("error") and len(summary["levels"]) == len(s["levels"])
                             and all(lv["rule"] for lv in summary["levels"]) and not summary.get("router_errors"))
        summary["end"] = time.strftime("%Y-%m-%d %H:%M:%S")
        _save(vol, summary, ["router.log"] + ["fake_server_%d.log" % port for port in PORTS]
              + [n_ for n_ in os.listdir(LOCAL) if n_.startswith("notes_")])
    return {k: summary.get(k) for k in ("run_id", "cpu_fingerprint_s", "router_version", "passes", "error", "end")}


@APP.local_entrypoint()
def main(settings: str, run_id: str):
    with open(settings) as f:
        s = json.load(f)
    errors = check_probe_settings(s, run_id)
    if errors:
        raise SystemExit("; ".join(errors))
    result = probe.with_options(cpu=s["cpu"], memory=s["memory_mib"], timeout=s["timeout_s"]).remote(s, run_id)
    print(json.dumps(result, indent=1))
