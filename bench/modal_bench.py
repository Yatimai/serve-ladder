"""serve-ladder bench: serve a model with vLLM v0.34.0 on Modal and replay the Azure trace with vLLM's own
client, vllm bench serve, keeping everything needed to check the bench now and to measure the setups later.

One call runs one settings file (settings/<name>.json, copied into the run folder) in one container:
  0. refuse to start if the trace on the volume or the model revision differs from the settings;
  1. start the vLLM server(s): `copies` servers of one GPU each behind vLLM's router (policy round_robin, retries
     disabled), or one server over `tp` GPUs; stop at once if a server process dies;
  2. sample the counters of each server (/metrics) every second, in the background;
  3. one request at a time: vllm bench serve on random prompts of the trace's median lengths, top_p and temperature
     1.0 like the offline run (check 3, served side);
  4. for each level of `levels_sec_multiplier`, in order: a speed m (--timed-trace-sec-multiplier m), or a pair
     [m, seconds] that also sets the level's duration (`seconds_per_level` otherwise); replay the first requests of the
     trace whose replayed arrival time is below that duration (counted from the trace itself), with --ignore-eos (each
     answer gets the trace's length) and --save-detailed; each level gets its own PYTHONHASHSEED (its index + 1), so
     the prompts of two levels differ, even at the same speed, and cannot hit the prefix cache of the other; the result
     files are named level_<index>_m<speed> (the name is kept in summary.json);
  5. stop the servers, then the same lengths offline, without a server (vllm bench latency; check 3, model side).
Files are written on the container's disk and copied to the volume serve-ladder-results under runs/<run_id>/ after
each step (summary.json, the counter samples and the server logs included), so a late failure keeps the earlier steps.
Known limit: a server that dies after it was ready is not detected here; the checks then fail (errors, counts).
The checks and the tables are computed locally from these files (check_bench.py).

Idle connections. vLLM closes an idle HTTP connection after VLLM_HTTP_TIMEOUT_KEEP_ALIVE seconds (5 by default).
Behind Modal's gVisor network stack, the side that closes first keeps the connection in TIME_WAIT for 60 s, and gVisor
drops a new SYN that reuses that connection's ports when the old connection was opened 137 to 275 s earlier (it compares
sequence numbers only; Linux also accepts a newer TCP timestamp): the client then waits for its SYN retries, 1, 3, 7,
15, 31 or 63 s, before the request reaches the server. The bench sets the server's keep-alive to SERVER_KEEP_ALIVE_S,
longer than vllm bench serve keeps idle connections (aiohttp closes them after 60 s idle, in a sweep that runs about
every 61 s, so up to about 121 s), so the client always closes first; with vLLM's router in
front of two copies, the router's own idle timeout must stay below it too. check_bench.py counts any request still
delayed that way. The CPU model reported by /proc/cpuinfo is recorded with each run, since start-up and engine speed
follow the machine (under Modal's gVisor it may read "unknown").

Client pauses. vllm bench serve is a Python program; when thousands of requests are in flight, Python's cyclic
garbage collector runs full collections that freeze the client's event loop (a probe saw a 44 ms collection with
1 284 requests in flight; a bench run saw freezes of 14, 50 and 105 ms with 853, 1 266 and 2 134 in flight), so sends
leave late and arrivals are read late. The bench therefore starts vLLM's own
client command with the collector disabled (CLIENT below; vLLM's code is not changed). Each speed runs in its own
client process, so the memory is given back at the end of each speed.

The image (one for steps 2 and 3): vLLM v0.34.0 by its digest, vllm-router 0.1.17 (power_of_two; run() below keeps
round_robin), and the client plugin of the hybrid traffic, hybrid_trace.py, copied to
PLUGIN_DIR (modal_cost.CLIENT imports it from there). METRICS_KEPT also keeps the buckets of
vllm:time_to_first_token_seconds, which say whether a request waited before reaching vLLM (check_bench.py reads only
exact names, so C1 and C2 do not change).

Usage (client modal 1.6.3, from this folder):
  modal volume put serve-ladder-models <local trace.jsonl> /traces/azure_conv_2024_median_hour.jsonl   (once)
  modal run modal_bench.py::download --repo <hf repo> --revision <sha> --dest <volume path>              (models, once)
  modal run modal_bench.py --settings ../settings/<name>.json --run-id <id>
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
APP = modal.App("serve-ladder-bench")
MODELS = modal.Volume.from_name("serve-ladder-models", create_if_missing=True)
RESULTS = modal.Volume.from_name("serve-ladder-results", create_if_missing=True)
IMAGE_VLLM = "vllm/vllm-openai@sha256:cf5b2fdd087eb4f6d261736967cc5cde974bd22ff4df50365f8fa419b6b4c484"  # v0.34.0
ROUTER_VERSION = "0.1.17"  # power_of_two needs 0.1.17 (0.1.16 draws at random)
PLUGIN_DIR = "/opt/serve-ladder"  # where the image holds hybrid_trace.py, the client plugin

image = (modal.Image.from_registry(IMAGE_VLLM)
         .run_commands("test -e /usr/local/bin/python || ln -s \"$(command -v python3)\" /usr/local/bin/python")
         .pip_install("vllm-router==" + ROUTER_VERSION)
         .entrypoint([])
         .add_local_file(os.path.join(HERE, "hybrid_trace.py"), PLUGIN_DIR + "/hybrid_trace.py", copy=True))
image_dl = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub==2.4.0")

METRICS_KEPT = ("vllm:num_requests_running", "vllm:num_requests_waiting", "vllm:kv_cache_usage_perc",
                "vllm:num_preemptions", "vllm:time_to_first_token_seconds_sum", "vllm:time_to_first_token_seconds_count",
                "vllm:request_time_per_output_token_seconds_sum", "vllm:request_time_per_output_token_seconds_count",
                "vllm:request_queue_time_seconds_sum", "vllm:request_queue_time_seconds_count",
                "vllm:prefix_cache_hits", "vllm:prefix_cache_queries", "vllm:request_success",
                "vllm:prompt_tokens_total", "vllm:generation_tokens_total", "vllm:time_to_first_token_seconds_bucket")
LOCAL = "/tmp/run"
SERVER_KEEP_ALIVE_S = 300  # above the clients' idle timeouts, see the docstring
# vLLM's own command (`vllm` = vllm.entrypoints.cli.main:main) with Python's garbage collector disabled, see the docstring
CLIENT = [sys.executable, "-c", "import gc, sys; gc.disable(); sys.argv = ['vllm'] + sys.argv[1:]; "
                                "from vllm.entrypoints.cli.main import main; main()"]


def _md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def _wait_healthy(port, deadline, proc=None):
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            return False  # the server process died: no point in waiting
        try:
            with urllib.request.urlopen("http://127.0.0.1:%d/health" % port, timeout=5) as r:
                if r.status == 200:
                    return True
        except Exception:  # noqa: BLE001
            pass
        time.sleep(2)
    return False


def _sampler(ports, path, stop):
    """Every second, keep the kept metric lines of every server, with the wall-clock time."""
    with open(path, "w") as out:
        while not stop.is_set():
            t = time.time()
            for port in ports:
                try:
                    with urllib.request.urlopen("http://127.0.0.1:%d/metrics" % port, timeout=2) as r:
                        lines = [l for l in r.read().decode().splitlines() if l.startswith(METRICS_KEPT)]
                    out.write(json.dumps({"t": t, "port": port, "lines": lines}) + "\n")
                except Exception as e:  # noqa: BLE001
                    out.write(json.dumps({"t": t, "port": port, "error": str(e)[:200]}) + "\n")
            out.flush()
            stop.wait(1.0)


def _run(cmd, log_path, timeout, env=None):
    with open(log_path, "w") as log:
        log.write("$ " + " ".join(cmd) + "\n")
        log.flush()
        try:
            return subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=timeout, env=env).returncode
        except subprocess.TimeoutExpired:
            return "timeout"


def _save(vol_out, summary, names=None):
    """Write summary.json, copy the closed files to the volume and commit; never raise."""
    try:
        with open(os.path.join(LOCAL, "summary.json"), "w") as f:
            json.dump(summary, f, indent=1)
        os.makedirs(vol_out, exist_ok=True)
        for name in (names or os.listdir(LOCAL)):
            src = os.path.join(LOCAL, name)
            if os.path.isfile(src):
                shutil.copyfile(src, os.path.join(vol_out, name))  # content only; open local files are copied as they are
        shutil.copyfile(os.path.join(LOCAL, "summary.json"), os.path.join(vol_out, "summary.json"))
        RESULTS.commit()
    except Exception as e:  # noqa: BLE001
        summary.setdefault("save_errors", []).append(str(e)[:300])


def _requests_within(trace, m, seconds):
    """Number of first requests whose replayed arrival time (timestamp x m) is below `seconds`."""
    n = 0
    with open(trace) as f:
        for line in f:
            if json.loads(line)["timestamp"] * m >= seconds:
                break
            n += 1
    return n


def _cpu_model():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return None


@APP.function(image=image, gpu="H100!", cpu=16, memory=131072, timeout=3600, single_use_containers=True,
              volumes={"/models": MODELS, "/results": RESULTS})
def run(settings, run_id):
    s = settings
    os.makedirs(LOCAL, exist_ok=True)
    vol_out = "/results/runs/%s" % run_id
    with open(os.path.join(LOCAL, "settings.json"), "w") as f:
        json.dump(s, f, indent=1)
    summary = {"run_id": run_id, "settings": s["name"], "start": time.strftime("%Y-%m-%d %H:%M:%S"), "steps": {}}
    t_start = time.time()

    # 0. inputs as declared
    md5 = _md5(s["trace"]) if os.path.exists(s["trace"]) else None
    mark = os.path.join(s["model_dir"], "REVISION_OK")
    revision = open(mark).read().strip() if os.path.exists(mark) else None
    summary["inputs"] = {"trace_md5": md5, "model_revision": revision, "server_keep_alive_s": SERVER_KEEP_ALIVE_S,
                         "client_garbage_collector": "disabled", "cpu_model": _cpu_model(), "cpu_count": os.cpu_count()}
    if md5 != s["trace_md5"] or revision != s["model_revision"]:
        summary["error"] = "trace or model revision differs from the settings"
        _save(vol_out, summary)
        return summary

    # 1. servers (and router)
    procs, ports, logs = [], [], []
    for i in range(s["copies"]):
        port = 8001 + i
        env = dict(os.environ, VLLM_HTTP_TIMEOUT_KEEP_ALIVE=str(SERVER_KEEP_ALIVE_S))
        cmd = ["vllm", "serve", s["model_dir"], "--served-model-name", s["served_model_name"], "--port", str(port)]
        if s["copies"] > 1:
            env["CUDA_VISIBLE_DEVICES"] = str(i)
        else:
            cmd += ["--tensor-parallel-size", str(s["tp"])]
        logs.append(open(os.path.join(LOCAL, "server_%d.log" % i), "w"))
        procs.append(subprocess.Popen(cmd + s["vllm_args"], stdout=logs[-1], stderr=subprocess.STDOUT, env=env))
        ports.append(port)
    deadline = t_start + s.get("server_ready_s", 1500)
    healthy = all(_wait_healthy(p, deadline, proc) for p, proc in zip(ports, procs))
    summary["steps"]["servers_ready_s"] = round(time.time() - t_start)
    entry_port = ports[0]
    if healthy and s["copies"] > 1:
        logs.append(open(os.path.join(LOCAL, "router.log"), "w"))
        procs.append(subprocess.Popen(["vllm-router", "--host", "127.0.0.1", "--port", "8000", "--policy", "round_robin",
                                       "--disable-retries", "--worker-urls"] + ["http://127.0.0.1:%d" % p for p in ports],
                                      stdout=logs[-1], stderr=subprocess.STDOUT))
        entry_port = 8000
        healthy = _wait_healthy(entry_port, time.time() + 120, procs[-1])
    if not healthy:
        summary["error"] = "servers or router not healthy (dead process or deadline)"
        for p in procs:
            p.terminate()
        for log in logs:
            log.close()
        _save(vol_out, summary)
        return summary

    stop = threading.Event()
    sampler = threading.Thread(target=_sampler, args=(ports, os.path.join(LOCAL, "metrics_samples.jsonl"), stop),
                               daemon=True)
    sampler.start()
    base = CLIENT + ["bench", "serve", "--backend", "openai", "--base-url", "http://127.0.0.1:%d" % entry_port,
            "--endpoint", "/v1/completions", "--model", s["served_model_name"], "--tokenizer", s["model_dir"],
            "--ignore-eos", "--percentile-metrics", "ttft,tpot,itl,e2el", "--metric-percentiles", "50,90,99",
            "--goodput", "ttft:%d" % s["slo_ms"]["ttft"], "tpot:%d" % s["slo_ms"]["tpot"],
            "--save-result", "--save-detailed", "--result-dir", LOCAL, "--num-warmups", "0"]

    # 3. one request at a time (served side of check 3), same sampling as the offline run
    q = s["single_request"]
    rc = _run(base + ["--dataset-name", "random", "--random-input-len", str(q["input_len"]),
                      "--random-output-len", str(q["output_len"]), "--num-prompts", str(q["num_prompts"]),
                      "--max-concurrency", "1", "--top-p", "1.0", "--temperature", "1.0",
                      "--result-filename", "single_request.json"],
              os.path.join(LOCAL, "client_single_request.log"), 900, env=dict(os.environ, PYTHONHASHSEED="1000"))
    summary["steps"]["single_request_rc"] = rc
    _save(vol_out, summary, ["single_request.json", "client_single_request.log"])

    # 4. the trace at each speed
    summary["steps"]["levels"] = []
    for k, level in enumerate(s["levels_sec_multiplier"]):
        m, seconds = (level[0], level[1]) if isinstance(level, list) else (level, s["seconds_per_level"])
        time.sleep(3)  # at least one counter sample between two windows
        n = _requests_within(s["trace"], m, seconds)
        name = "level_%02d_m%s" % (k + 1, str(m).replace(".", "p"))
        t0 = time.time()
        rc = _run(base + ["--dataset-name", "timed_trace", "--dataset-path", s["trace"],
                          "--timed-trace-chunk-hash-size", str(s["chunk_tokens_per_hash_id"]),
                          "--timed-trace-sec-multiplier", str(m), "--num-prompts", str(n),
                          "--result-filename", name + ".json"],
                  os.path.join(LOCAL, "client_%s.log" % name), int(seconds * 3 + 600),
                  env=dict(os.environ, PYTHONHASHSEED=str(k + 1)))
        t1 = time.time()
        summary["steps"]["levels"].append({"name": name, "sec_multiplier": m, "seconds": seconds, "num_prompts": n,
                                           "trace_rate_rps": round(n / seconds, 2), "rc": rc,
                                           "t0": t0, "t1": t1, "python_hash_seed": k + 1})
        _save(vol_out, summary, [name + ".json", "client_%s.log" % name, "metrics_samples.jsonl"]
              + ["server_%d.log" % i for i in range(s["copies"])])

    time.sleep(3)  # at least one counter sample after the last window
    stop.set()
    sampler.join(timeout=10)
    for p in reversed(procs):
        p.terminate()
    for p in procs:
        try:
            p.wait(timeout=120)
        except subprocess.TimeoutExpired:
            p.kill()
    for log in logs:
        log.close()

    # 5. offline, no server (model side of check 3)
    o = s["offline"]
    rc = _run(["vllm", "bench", "latency", "--model", s["model_dir"], "--input-len", str(o["input_len"]),
               "--output-len", str(o["output_len"]), "--batch-size", "1", "--num-iters", str(o["num_iters"]),
               "--num-iters-warmup", str(o["num_iters_warmup"]), "--tensor-parallel-size", str(s["tp"]),
               "--output-json", os.path.join(LOCAL, "offline_latency.json")] + s["vllm_args"],
              os.path.join(LOCAL, "offline_latency.log"), 1200)
    summary["steps"]["offline_rc"] = rc
    summary["end"] = time.strftime("%Y-%m-%d %H:%M:%S")
    summary["total_s"] = round(time.time() - t_start)
    _save(vol_out, summary)
    return summary


@APP.function(image=image_dl, cpu=4, memory=16384, timeout=2400, volumes={"/models": MODELS})
def download(repo, revision, dest):
    from huggingface_hub import snapshot_download
    mark = os.path.join(dest, "REVISION_OK")
    if os.path.exists(mark):
        return {"already_there": True, "revision": open(mark).read().strip()}
    t0 = time.time()
    snapshot_download(repo, revision=revision, local_dir=dest)
    with open(mark, "w") as f:
        f.write(revision + "\n")
    MODELS.commit()
    return {"already_there": False, "seconds": round(time.time() - t0)}


@APP.local_entrypoint()
def main(settings: str, run_id: str):
    with open(settings) as f:
        s = json.load(f)
    if s["copies"] * s["tp"] > 1 and ":" not in s["gpu"]:
        raise SystemExit("settings ask for several GPUs: write gpu as 'B200:2'")
    result = run.with_options(gpu=s["gpu"], timeout=s["timeout_s"]).remote(s, run_id)
    print(json.dumps(result, indent=1))
