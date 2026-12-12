"""Test of client_probe.py on the PC: the real probe() (probe.local), with the real fake servers
(fake_server.py --record), the real vllm-router 0.1.17 (power_of_two) and the real text sets; vLLM is not installed on
the PC, so the client command is replaced by a small client made of the unchanged copies of vLLM 0.34.0's
datasets.py and endpoint_request_func.py (test_hybrid_trace.py builds them) with our plugin installed: vLLM's own
parser, get_samples (the plugin replaces the prompts and prints its proof line) and request function, at the trace's
times, writing the fields of vLLM's result file that the probe reads. Short levels (20 s), ports 18100 to 18102, a
volume folder of the test. Checks: the probe passes (no failed request, on time, no connection retried, the proof
lines, the prompts the fake servers noted are the set's and the random level sends none of them, no router error);
every process stopped. Planted defects (each must make the probe fail by its own check, with both levels played
and every request answered): the client without the plugin; the fake servers' notes not read. Its ports (18100
to 18102, and the router's metrics port 29000) must be free: before each probe, the test stops if one of them is
still held after 30 s (one router test at a time on the PC, as for test_hybrid_trace.py).
Usage (a Python that has the modal client; nothing is sent to Modal):
  python3 -I -B test_client_probe.py <vLLM 0.34.0 wheel source: the folder vllm/> <tokenizer folder> <new trace.jsonl>
      <text sets folder> <folder of the vllm-router 0.1.17 binary>
      <python with the packages named in bench/test_hybrid_trace.py> <empty work dir>
"""
import json
import os
import sys
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "bench"))
import client_probe as cp  # noqa: E402
import modal_cost as mc  # noqa: E402
import test_hybrid_trace as th  # noqa: E402  (its copies of vLLM's files and their stubs)

FAKE_CLIENT = r'''
"""The test's client: vLLM 0.34.0's own parser, get_samples (with the plugin) and request function, at the trace's
times; writes the fields of vLLM's result file that client_probe.py reads."""
import argparse, asyncio, json, os, sys, time
root, bench_dir = sys.argv[1], sys.argv[2]
sys.path[:0] = [root, bench_dir]
import hybrid_trace
if not os.environ.get("TEST_NO_PLUGIN"):
    hybrid_trace.install()
import aiohttp
import vllm.benchmarks.datasets.datasets as D
import vllm.benchmarks.lib.endpoint_request_func as F
from transformers import AutoTokenizer
a = dict(zip(sys.argv[3:], sys.argv[4:]))
tok = AutoTokenizer.from_pretrained(a["--tokenizer"], trust_remote_code=False)
ap = argparse.ArgumentParser()
D.add_dataset_parser(ap)
args = ap.parse_args(["--dataset-name", "timed_trace", "--dataset-path", a["--dataset-path"],
                      "--timed-trace-chunk-hash-size", a["--timed-trace-chunk-hash-size"],
                      "--timed-trace-sec-multiplier", a["--timed-trace-sec-multiplier"], "--num-prompts",
                      a["--num-prompts"]])
args.backend = "openai"
reqs = D.get_samples(args, tok)
url = a["--base-url"] + a["--endpoint"]


async def go():
    conn = aiohttp.TCPConnector(limit=0, limit_per_host=0, keepalive_timeout=60, enable_cleanup_closed=True)
    async with aiohttp.ClientSession(connector=conn, timeout=aiohttp.ClientTimeout(total=600)) as s:
        start, tasks = time.time(), []
        for r in reqs:
            delay = start + r.timestamp - time.time()
            if delay > 0:
                await asyncio.sleep(delay)
            tasks.append(asyncio.create_task(F.async_request_openai_completions(F.RequestFuncInput(
                prompt=r.prompt, api_url=url, prompt_len=r.prompt_len, output_len=r.expected_output_len,
                model="super", model_name="super", ignore_eos=True), s)))
        outs = await asyncio.gather(*tasks)
        return outs, time.time() - start
outs, duration = asyncio.run(go())
res = {"duration": duration, "completed": sum(o.success for o in outs), "errors": [o.error for o in outs],
       "input_lens": [o.prompt_len for o in outs], "output_lens": [o.output_tokens for o in outs],
       "start_times": [o.start_time for o in outs], "ttfts": [o.ttft for o in outs],
       "latencies": [o.latency for o in outs]}
with open(os.path.join(a["--result-dir"], a["--result-filename"]), "w") as f:
    json.dump(res, f)
'''


def processes_of(work):
    """PIDs whose command line mentions the work folder (the probe's fake servers, clients) or the router's port."""
    out, mine, pid = [], set(), os.getpid()
    while pid > 1:  # this test and its ancestors (the shell that started it names the work folder too)
        mine.add(pid)
        with open("/proc/%d/stat" % pid) as f:
            pid = int(f.read().rsplit(")", 1)[1].split()[1])
    for d in os.listdir("/proc"):
        if d.isdigit() and int(d) not in mine:
            try:
                with open("/proc/%s/cmdline" % d, "rb") as f:
                    line = f.read()
                if work.encode() in line or b"--port\x0018100\x00" in line:
                    out.append(int(d))
            except OSError:
                pass
    return out


def main():
    wheel, tok_dir, trace, sets_dir, router_dir, tools_python, work = sys.argv[1:8]
    if os.listdir(work):
        raise SystemExit("the work folder must be empty")
    root = os.path.join(work, "vllm_copy")
    th.build_vllm(wheel, root)
    client = os.path.join(work, "fake_vllm_client.py")
    with open(client, "w") as f:
        f.write(FAKE_CLIENT)
    only = os.path.join(work, "tok_only")
    os.makedirs(only)
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        with open(os.path.join(tok_dir, name), "rb") as a, open(os.path.join(only, name), "wb") as b:
            b.write(a.read())
    os.environ["PATH"] = router_dir + ":" + os.environ.get("PATH", "")
    mc.CLIENT = [tools_python, "-I", "-B", client, root, os.path.join(HERE, "..", "bench")]
    mc.RESULTS = types.SimpleNamespace(commit=lambda: None, reload=lambda: None)
    mc.router_version = lambda: "0.1.17"  # this Python has no vllm-router; the binary used is 0.1.17's
    cp.FAKE = os.path.join(HERE, "fake_server.py")
    cp.PORTS, cp.ROUTER_PORT = (18101, 18102), 18100
    with open(os.path.join(HERE, "..", "settings", "step2-hybrid-cpu-probe.json")) as f:
        s = json.load(f)
    s = dict(s, trace=trace, texts=dict(s["texts"], dir=sets_dir), tokenizer_dir=only, timeout_s=900,
             profile={"ttft_ms": 50, "itl_ms": 2, "workers": 2},
             levels=[{"m": 8, "seconds": 20}, {"m": 4, "seconds": 20, "traffic": "random"}])
    checks = []
    errs = cp.check_probe_settings(s, "probe_test_1")
    checks.append(("the probe's settings accepted", errs == [], errs))
    real_settings = json.load(open(os.path.join(HERE, "..", "settings", "step2-hybrid-cpu-probe.json")))
    errs = cp.check_probe_settings(real_settings, "cpu_probe_20261201_1")
    checks.append(("the real probe settings accepted (levels up to m = 1, a random one)", errs == []
                   and min(lv["m"] for lv in real_settings["levels"]) == 1, errs))
    bad = dict(real_settings, router={"policy": "power_of_two", "version": "0.1.16"})
    checks.append(("refused: power_of_two below 0.1.17", any("router" in e for e in cp.check_probe_settings(
        bad, "x_probe"))))

    def probe(tag, env=None, patch=None):
        held = th.ports_held(cp.PORTS + (cp.ROUTER_PORT, th.METRICS_PORT))
        if held:
            raise SystemExit("ports %s held by another program (another router test on this PC?): run one router "
                             "test at a time" % held)
        cp.LOCAL = os.path.join(work, "local_" + tag)
        cp.RESULTS_DIR = os.path.join(work, "results_" + tag)
        os.environ.pop("TEST_NO_PLUGIN", None)
        os.environ.update(env or {})
        real = {}
        for name, fake in (patch or {}).items():
            real[name] = getattr(cp, name)
            setattr(cp, name, fake)
        try:
            ret = cp.probe.local(s, "probe_" + tag)
        finally:
            for name, fn in real.items():
                setattr(cp, name, fn)
            os.environ.pop("TEST_NO_PLUGIN", None)
        path = os.path.join(cp.RESULTS_DIR, "runs", "probe_" + tag, "summary.json")
        return ret, (json.load(open(path)) if os.path.exists(path) else {})
    t0 = time.time()
    ret, summ = probe("real")
    lv = summ.get("levels", [])
    checks.append(("the probe passes (%d s)" % (time.time() - t0), ret.get("passes") is True, ret, summ.get("error")))
    checks.append(("level with texts: on time, proof line, the set's prompts", len(lv) == 2 and lv[0]["on_time"]
                   and lv[0]["plugin_proof"]["ok"] and lv[0]["prompts"]["ok"] and lv[0]["text_set"] == "set_01.jsonl.gz"
                   and lv[0]["errors"] == 0 and not lv[0]["connection_retries"], lv[:1]))
    checks.append(("level of random tokens: the 'no set' line, none of the set's prompts", len(lv) == 2
                   and lv[1]["plugin_proof"]["ok"] and lv[1]["prompts"]["ok"] and lv[1]["text_set"] is None, lv[1:]))
    checks.append(("no router error; the files on the volume folder", summ.get("router_errors") == [] and all(
        os.path.exists(os.path.join(cp.RESULTS_DIR, "runs", "probe_real", n)) for n in (
            "summary.json", "router.log", "level_01_m8.json", "client_level_01_m8.log")), summ.get("router_errors")))
    time.sleep(1)
    left = processes_of(work)
    checks.append(("every process of the probe stopped", left == [], left))

    def played(summary):
        """Every level played and every request answered: a planted probe then fails by its defect, not because
        its fake servers or its router did not answer."""
        levels = summary.get("levels", [])
        return not summary.get("error") and len(levels) == len(s["levels"]) and all(
            x["rc"] == 0 and x["errors"] == 0 for x in levels)
    ret, summ = probe("noplugin", env={"TEST_NO_PLUGIN": "1"})
    checks.append(("planted defect seen: the client without the plugin", ret.get("passes") is False and played(summ)
                   and not any(x["plugin_proof"]["ok"] for x in summ["levels"]), ret, summ.get("error")))
    ret, summ = probe("nonotes", patch={"read_notes": lambda d, seen: []})
    checks.append(("planted defect seen: the fake servers' notes not read", ret.get("passes") is False
                   and played(summ) and all(x["plugin_proof"]["ok"] and not x["prompts"]["ok"]
                                            for x in summ["levels"]), ret, summ.get("error")))
    time.sleep(1)
    left = processes_of(work)
    checks.append(("every process of the planted probes stopped", left == [], left))
    for c in checks:
        print("%-90s %s %s" % (c[0], "ok" if c[1] else "FAILED", " ".join(str(x)[:400] for x in c[2:])
                               if not c[1] else ""))
    print("%d checks, %d failed" % (len(checks), sum(not c[1] for c in checks)))
    sys.exit(0 if all(c[1] for c in checks) else 1)


if __name__ == "__main__":
    main()
