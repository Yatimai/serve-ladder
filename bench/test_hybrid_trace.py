"""Test of the client plugin hybrid_trace.py on the PC, as far as the PC allows (vLLM
is not installed here: the whole client runs only in the CPU probe at Modal, client_probe.py).
Real code: unchanged copies of three files of vLLM 0.34.0 (datasets/datasets.py, datasets/utils.py,
lib/endpoint_request_func.py, md5 checked), vLLM's own argument parser and get_samples(), the model's tokenizer
(transformers AutoTokenizer on the three tokenizer files, as the image loads it), our plugin, our fake_server.py (two
of them, --record), vllm-router 0.1.17 (power_of_two, --disable-retries, the command of modal_cost.py). Small stubs
stand for the parts of vLLM that datasets.py imports without using them on this path (written here).
Checks: after install(), TimedTrace in vLLM's module is the subclass; with a set (SERVE_LADDER_TEXT_SET): every prompt
is the set's line (as token ids), every prompt length, output length, time (trace x m) and request id is vLLM's own,
the proof line carries the set file's md5, the counts and the md5 of the set's first n lines; without a set: the
prompts are vLLM's random tokens and the line "no set, 0 prompts replaced"; a set too short, a line of another
length, a missing set file: the client stops with an error (no silent fallback); then the prompts sent by vLLM's own
request function at the trace's times through the router reach the two fake servers exactly (the multiset of their
md5 equals the set's), with max_tokens the trace's and ignore_eos true, both servers used, every request answered with
its length, no error line in the router's log; a level without a set sends no line of the set.
Planted defects (each must make its own check fail): install() that does nothing; a plugin that falls back to random
tokens when the set is missing; a plugin that sends the text instead of the token ids; a proof line whose md5 is that
of the file read, not of the prompts sent.
Ports: 18000 to 18002, and 29000, the router's metrics port (vllm-router's default: its command does not set it, as in
modal_cost.py). Before each stack, the test stops if one of them is still held after 30 s: one router test at a
time on the PC (two at once would fail, or mix their fake servers' notes, which share a port by SO_REUSEPORT).
Usage (a Python that has aiohttp 3.14.5, transformers 5.22.2, numpy, pillow, pybase64, regex and tqdm):
  python -I -B test_hybrid_trace.py <vLLM 0.34.0 wheel source: the folder vllm/> <tokenizer folder> <new trace.jsonl>
                                    <text sets folder> <vllm-router binary> <empty work dir>
"""
import asyncio
import contextlib
import gzip
import hashlib
import io
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
VLLM_FILES = {"benchmarks/datasets/datasets.py": "b4dacae41aff4ff8323c4cd0df185d01",
              "benchmarks/datasets/utils.py": "9bcfad23fcbd95c5a321aba5681a0de2",
              "benchmarks/lib/endpoint_request_func.py": "2e1dad99865aa0c0f97f48467e7d2366"}
STUBS = {"__init__.py": "", "benchmarks/__init__.py": "", "benchmarks/datasets/__init__.py": "",
         "benchmarks/lib/__init__.py": "", "tokenizers/__init__.py": "TokenizerLike = object\n",
         "transformers_utils/__init__.py": "", "transformers_utils/repo_utils.py": "hf_api = None\n",
         "inputs/__init__.py": "MultiModalDataDict = dict\n", "multimodal/__init__.py": "",
         "multimodal/audio.py": "def get_audio_duration(*a, **k):\n    raise NotImplementedError\n",
         "multimodal/utils.py": "def encode_image_url(*a, **k):\n    raise NotImplementedError\n\n\n"
                                "def fetch_image(*a, **k):\n    raise NotImplementedError\n",
         "multimodal/image.py": "def convert_image_mode(img, mode):\n    return img\n",
         "utils/__init__.py": "", "utils/argparse_utils.py": "import argparse\nFlexibleArgumentParser = "
                                                             "argparse.ArgumentParser\n",
         "utils/import_utils.py": "class PlaceholderModule:\n    def __init__(self, name):\n        self.name = name\n\n"
                                  "    def placeholder_attr(self, attr):\n        def f(*a, **k):\n"
                                  "            raise ImportError(self.name)\n        return f\n\n"
                                  "    def __getattr__(self, attr):\n        raise ImportError(self.name)\n",
         "utils/mistral.py": "def is_mistral_tokenizer(t):\n    return False\n", "lora/__init__.py": "",
         "lora/request.py": "class LoRARequest:\n    def __init__(self, **kw):\n        self.__dict__.update(kw)\n",
         "lora/utils.py": "def get_adapter_absolute_path(p):\n    return p\n"}
CHECKS = []
M = 2.83
METRICS_PORT = 29000  # vllm-router 0.1.17's default Prometheus port (router_args.py), opened by every router


def check(name, ok, *details):
    CHECKS.append((name, bool(ok), details))


def md5_file(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def build_vllm(wheel_vllm, root):
    pkg = os.path.join(root, "vllm")
    for rel, text in STUBS.items():
        os.makedirs(os.path.dirname(os.path.join(pkg, rel)), exist_ok=True)
        with open(os.path.join(pkg, rel), "w") as f:
            f.write(text)
    for rel, md5 in VLLM_FILES.items():
        src = os.path.join(wheel_vllm, rel)
        if md5_file(src) != md5:
            raise SystemExit("%s is not vLLM 0.34.0's (md5)" % src)
        shutil.copyfile(src, os.path.join(pkg, rel))


def set_lines(path, n):
    with gzip.open(path, "rt") as f:
        return [f.readline() for _ in range(n)]


def sample(D, tok, trace, n, set_path):
    """vLLM's own parser and get_samples, with SERVE_LADDER_TEXT_SET set or not; (requests, stdout)."""
    import argparse
    ap = argparse.ArgumentParser()
    D.add_dataset_parser(ap)
    args = ap.parse_args(["--dataset-name", "timed_trace", "--dataset-path", trace, "--timed-trace-chunk-hash-size",
                          "16", "--timed-trace-sec-multiplier", str(M), "--num-prompts", str(n)])
    args.backend = "openai"
    if set_path:
        os.environ["SERVE_LADDER_TEXT_SET"] = set_path
    else:
        os.environ.pop("SERVE_LADDER_TEXT_SET", None)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        reqs = D.get_samples(args, tok)
    os.environ.pop("SERVE_LADDER_TEXT_SET", None)
    return reqs, out.getvalue()


def proof(text):
    return [l for l in text.splitlines() if l.startswith("hybrid_trace:")]


def wait_health(port, limit=60):
    t0 = time.time()
    while time.time() - t0 < limit:
        try:
            with urllib.request.urlopen("http://127.0.0.1:%d/health" % port, timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:  # noqa: BLE001
            time.sleep(0.3)
    return False


def ports_held(ports, wait_s=30):
    """The ports among `ports` that a listening socket still holds after up to wait_s seconds (a stack being stopped
    frees its own within that time). The probe socket sets SO_REUSEADDR: closed connections do not count."""
    t0 = time.time()
    while True:
        held = []
        for port in ports:
            with socket.socket() as s:
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                try:
                    s.bind(("127.0.0.1", port))
                except OSError:
                    held.append(port)
        if not held or time.time() - t0 >= wait_s:
            return held
        time.sleep(0.5)


def group_alive(pgid):
    alive = []
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                with open("/proc/%s/stat" % d) as f:
                    fields = f.read().rsplit(")", 1)[1].split()
                if int(fields[2]) == pgid:
                    alive.append(int(d))
            except (OSError, IndexError, ValueError):
                pass
    return alive


class Stack:
    """Two fake servers (--record) and the router 0.1.17 in front of them, each in its own process group."""

    def __init__(self, router_bin, work, tag):
        held = ports_held((18000, 18001, 18002, METRICS_PORT))
        if held:
            raise SystemExit("ports %s held by another program (another router test on this PC?): run one router test "
                             "at a time" % held)
        self.procs, self.logs, self.record = [], [], os.path.join(work, "record_" + tag)
        for port in (18001, 18002):  # a note prefix per port: record_<tag>_<port>.<pid>.jsonl
            log = open(os.path.join(work, "fake_%s_%d.log" % (tag, port)), "w")
            self.logs.append(log)
            self.procs.append(subprocess.Popen(
                [sys.executable, "-I", "-B", os.path.join(HERE, "..", "step2_cost", "fake_server.py"), "--port",
                 str(port), "--ttft-ms", "50", "--itl-ms", "2", "--workers", "2", "--record",
                 "%s_%d" % (self.record, port)],
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True))
        ok = all(wait_health(p) for p in (18001, 18002))
        self.router_log = os.path.join(work, "router_%s.log" % tag)
        log = open(self.router_log, "w")
        self.logs.append(log)
        self.procs.append(subprocess.Popen(
            [router_bin, "--host", "127.0.0.1", "--port", "18000", "--policy", "power_of_two", "--disable-retries",
             "--worker-urls", "http://127.0.0.1:18001", "http://127.0.0.1:18002"],
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True))
        self.ok = ok and wait_health(18000)

    def notes(self):
        out = []
        for name in sorted(os.listdir(os.path.dirname(self.record))):
            if name.startswith(os.path.basename(self.record) + "_"):
                with open(os.path.join(os.path.dirname(self.record), name)) as f:
                    out += [dict(json.loads(l), port=int(name.split("_")[-1].split(".")[0])) for l in f]
        return out

    def stop(self):
        for p in self.procs:
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        t0 = time.time()
        while time.time() - t0 < 30 and any(group_alive(p.pid) for p in self.procs):
            time.sleep(0.3)
        for p in self.procs:
            for pid in group_alive(p.pid):
                os.kill(pid, signal.SIGKILL)
            p.wait(timeout=10)
        for log in self.logs:
            log.close()
        return [pid for p in self.procs for pid in group_alive(p.pid)]


def send(reqs, func_mod, url="http://127.0.0.1:18000/v1/completions"):
    """vLLM's own request function, at the requests' times (serve.py's pacing), one session."""
    import aiohttp

    async def go():
        conn = aiohttp.TCPConnector(limit=0, limit_per_host=0, keepalive_timeout=60, enable_cleanup_closed=True)
        async with aiohttp.ClientSession(connector=conn, timeout=aiohttp.ClientTimeout(total=600)) as s:
            start, tasks = time.time(), []
            for r in reqs:
                delay = start + r.timestamp - time.time()
                if delay > 0:
                    await asyncio.sleep(delay)
                tasks.append(asyncio.create_task(func_mod.async_request_openai_completions(func_mod.RequestFuncInput(
                    prompt=r.prompt, api_url=url, prompt_len=r.prompt_len, output_len=r.expected_output_len,
                    model="super", model_name="super", ignore_eos=True, request_id=r.request_id), s)))
            return await asyncio.gather(*tasks)
    return asyncio.run(go())


def main():
    wheel_vllm, tok_dir, trace, sets_dir, router_bin, work = sys.argv[1:7]
    if os.listdir(work):
        raise SystemExit("the work folder must be empty")
    root = os.path.join(work, "vllm_copy")
    build_vllm(wheel_vllm, root)
    sys.path[:0] = [root, HERE]
    import hybrid_trace as ht
    import vllm.benchmarks.datasets.datasets as D
    import vllm.benchmarks.lib.endpoint_request_func as F
    from transformers import AutoTokenizer
    only = os.path.join(work, "tok_only")
    os.makedirs(only)
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        shutil.copyfile(os.path.join(tok_dir, name), os.path.join(only, name))
    tok = AutoTokenizer.from_pretrained(only, trust_remote_code=False)
    real_timed = D.TimedTrace
    cls = ht.install()
    check("install(): vLLM's TimedTrace is now the subclass", D.TimedTrace is cls and cls.__bases__ == (real_timed,)
          and ht.install() is cls)
    with open(trace) as f:
        rows = [json.loads(next(f)) for _ in range(400)]
    set1 = os.path.join(sets_dir, "set_01.jsonl.gz")
    n = 300
    lines = set_lines(set1, n)
    reqs, out = sample(D, tok, trace, n, set1)
    want_md5 = hashlib.md5("".join(lines).encode()).hexdigest()
    check("with a set: every prompt is the set's line, as token ids", len(reqs) == n and all(
        r.prompt == json.loads(l) for r, l in zip(reqs, lines)))
    check("with a set: lengths, output lengths, times (x m) and ids are vLLM's", all(
        r.prompt_len == len(r.prompt) == w["input_length"] and r.expected_output_len == w["output_length"]
        and abs(r.timestamp - w["timestamp"] * M) < 1e-9 and r.request_id == str(i)
        for i, (r, w) in enumerate(zip(reqs, rows))))
    check("with a set: the proof line (set md5, counts, md5 of the prompts sent)", proof(out) == [
        "hybrid_trace: set md5 %s, lines read %d, prompts replaced %d of %d requests, md5 of the prompts sent %s"
        % (md5_file(set1), n, n, n, want_md5)], proof(out))
    rand, out0 = sample(D, tok, trace, 100, None)
    check("without a set: vLLM's random prompts and the line 'no set, 0 prompts replaced'",
          proof(out0) == ["hybrid_trace: no set, 0 prompts replaced, 100 requests"]
          and all(r.prompt != json.loads(l) for r, l in zip(rand, lines)) and all(
              r.prompt_len == w["input_length"] for r, w in zip(rand, rows)), proof(out0))

    def stops(set_path, nreq):
        try:
            sample(D, tok, trace, nreq, set_path)
            return None
        except Exception as e:  # noqa: BLE001
            return "%s: %s" % (type(e).__name__, e)
    short = os.path.join(work, "short.jsonl.gz")
    with gzip.open(short, "wt") as f:
        f.writelines(lines[:50])
    msg = stops(short, 60)
    check("a set too short stops the client", msg and "has 50 lines, 60 requests" in msg, msg)
    wrong = os.path.join(work, "wrong.jsonl.gz")
    with gzip.open(wrong, "wt") as f:
        f.writelines(lines[:5] + [json.dumps(json.loads(lines[5]) + [1]) + "\n"] + lines[6:20])
    msg = stops(wrong, 20)
    check("a line of another length stops the client", msg and "set line 5" in msg, msg)
    msg = stops(os.path.join(work, "missing.jsonl.gz"), 10)
    check("a missing set file stops the client (no silent fallback)", msg and "FileNotFoundError" in msg, msg)

    # through the router 0.1.17 to two recording fake servers
    stack = Stack(router_bin, work, "real")
    check("the fake servers and the router answer", stack.ok)
    outs = send(reqs, F)
    rand_outs = send(rand, F)
    time.sleep(1)
    notes = stack.notes()
    left = stack.stop()
    check("every request answered with its lengths", all(o.success and o.output_tokens == r.expected_output_len
                                                          and o.prompt_len == r.prompt_len
                                                          for o, r in zip(outs + rand_outs, reqs + rand)),
          sum(not o.success for o in outs + rand_outs))
    set_md5s = sorted(hashlib.md5(json.dumps(json.loads(l), separators=(",", ":")).encode()).hexdigest()
                      for l in lines)
    got = sorted(x["md5"] for x in notes)
    in_set = [x for x in got if x in set(set_md5s)]
    check("the fake servers received exactly the set's prompts; the random level, none of them",
          len(notes) == n + 100 and in_set == set_md5s and len(got) - len(in_set) == 100, len(notes), len(in_set))
    check("max_tokens the trace's, ignore_eos true", sorted((x["max_tokens"], x["size"]) for x in notes) == sorted(
        [(r.expected_output_len, r.prompt_len) for r in reqs + rand]) and all(x["ignore_eos"] is True for x in notes))
    per_port = {p: sum(1 for x in notes if x["port"] == p) for p in (18001, 18002)}
    check("both fake servers used (power_of_two)", all(v > 0 for v in per_port.values()), per_port)
    with open(stack.router_log, errors="replace") as f:
        rlog = f.read()
    errors = [l for l in rlog.splitlines() if ("ERROR" in l or "Failed to send" in l or "WARN" in l)
              and "Concurrency queue processor shutting down" not in l]
    check("no error line in the router's log", not errors and "Power-of-two selection" in rlog, errors[:3])
    check("every process of the stack stopped", left == [], left)

    # planted defects
    planted = []
    D.TimedTrace = real_timed  # install() that does nothing
    r2, o2 = sample(D, tok, trace, 50, set1)
    planted.append(("install() that does nothing", not proof(o2) and r2[0].prompt != json.loads(lines[0])))
    D.TimedTrace = cls
    real_replace = ht.replace_prompts

    def fallback(requests, trace_lines, label, path=None, out=None):
        try:
            return real_replace(requests, trace_lines, label, path, out)
        except FileNotFoundError:
            return requests  # the defect: random tokens in silence
    ht.replace_prompts = fallback
    msg = stops(os.path.join(work, "missing.jsonl.gz"), 10)
    planted.append(("a fallback to random tokens when the set is missing", msg is None))
    ht.replace_prompts = real_replace

    def as_text(requests, trace_lines, label, path=None, out=None):
        requests = real_replace(requests, trace_lines, label, path, out)
        for r in requests:
            r.prompt = tok.decode(r.prompt)
        return requests
    ht.replace_prompts = as_text
    rt, _ = sample(D, tok, trace, 60, set1)
    ht.replace_prompts = real_replace
    stack = Stack(router_bin, work, "text")
    send(rt, F)
    time.sleep(1)
    notes_t = stack.notes()
    stack.stop()
    sent_ok = sorted(x["md5"] for x in notes_t) == sorted(
        hashlib.md5(json.dumps(json.loads(l), separators=(",", ":")).encode()).hexdigest() for l in lines[:60])
    # seen only on a stack that answered and noted every request (not on a stack that did not start)
    planted.append(("the text sent instead of the token ids", stack.ok and len(notes_t) == len(rt) and not sent_ok))

    def wrong_md5(requests, trace_lines, label, path=None, out=None):
        buf = io.StringIO()
        requests = real_replace(requests, trace_lines, label, path, buf)
        line = buf.getvalue().strip()
        print(line.rsplit(" ", 1)[0] + " " + ht.md5_file(os.environ["SERVE_LADDER_TEXT_SET"]), flush=True)
        return requests
    ht.replace_prompts = wrong_md5
    _, ow = sample(D, tok, trace, n, set1)
    ht.replace_prompts = real_replace
    planted.append(("a proof md5 of the file read, not of the prompts sent", not proof(ow)[0].endswith(want_md5)))
    for label, caught in planted:
        check("planted defect seen: " + label, caught)

    for name, ok, details in CHECKS:
        print("%-95s %s %s" % (name, "ok" if ok else "FAILED", "" if ok else " ".join(str(x)[:300] for x in details)))
    print("%d checks, %d failed" % (len(CHECKS), sum(not ok for _, ok, _ in CHECKS)))
    sys.exit(0 if all(ok for _, ok, _ in CHECKS) else 1)


if __name__ == "__main__":
    main()
