"""Tests of fake_chat_server.py, probe_s.py and the helpers of modal_nemo_eval.py that read their files, on the PC
(the fake server runs on a free local port; nothing goes to Modal).
Cases: the fake server answers a chat request as vLLM 0.34.0 does (content, reasoning, finish reason, usage), with
the letter forms the tool reads (\\boxed{X} for ten choices, "Answer: X" for four), one request in 13 cut like an
unclosed thinking; its counters (running, generation tokens, finished by reason); /health, /v1/models, a PUT
answered 405 (NeMo Skills' wait loop); its request log keeps the sampling fields and the kind of question, never the
text; a request closed by its client is logged as cancelled and leaves the running count; the report on stage 0's
requests (modal_nemo_eval.fake_request_report) accepts the expected settings and refuses another temperature or a
missing seed; the prompt of probe S is the one of 21/11 (lm_eval_tasks/mmlu_pro_boxed doc_to_text), built from a line
laid out as NVIDIA's prepared file; probe S against the fake server: requests sent with the regime of 21/11, ended on
time, the ones still open closed, the server empty after; the oldest open request seen in /proc/net/tcp; the cut of a
-async line and its removal by the resume; the second sample's answered questions against its input file; the
relay's log read for its chat posts. Also: the real _sh read on its standard output alone; the relay's check and
the token key, at stage 0; the decision of stage 0's fake pass, each condition alone; a request
closed by its client not counted as finished, as in vLLM 0.34.0; E1's stops decided without a server;
the volume steps of the main thread under the run's
lock, against a fake volume that refuses a commit or a reload while a file is open; run_pass with a fake tool:
the requests sent again counted on the server's side, also in a resumed pass and in the progress line, the
stop on a launch ended in error at the measure only, whatever its place among the launches,
and no stop at the measure when every launch ends without error, each launch with its
own duration; run_pass with a launch whose relay port
stays taken (not started; at the measure its exit code, a text, stops the pass; the record keeps each launch's
port_wait_s), and the waits at a pass's start (the relay ports, the second sample's included, the gate) ended
before its deadline, as those of stage 0's resume test (its relay ports, its wait for the cut).
Usage (a Python that has aiohttp and the modal client):
  PYTHONDONTWRITEBYTECODE=1 python -I -B test_fake_and_probe.py <empty folder>
"""
import asyncio
import copy
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "lm_eval_tasks", "mmlu_pro_boxed"))
import fake_chat_server as fake  # noqa: E402
import modal_nemo_eval as m  # noqa: E402
import nemo_eval_core as core  # noqa: E402
import probe_s  # noqa: E402
import utils as mmlu_pro_boxed  # noqa: E402  (the 21/11 task's prompt)

TEN = ("Answer the following multiple choice question. The last line of your response should be in the following "
       "format: 'Answer: \\boxed{A/B/C/D/E/F/G/H/I/J}' (e.g. 'Answer: \\boxed{A}').\n\nINVENTED-Q %d")
FOUR = ("Answer the following multiple choice question. The last line of your response should be in the following "
        "format: 'Answer: A/B/C/D' (e.g. 'Answer: A').\n\nINVENTED-Q %d")


def free_port():
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0))
        return sk.getsockname()[1]


def post(port, body, timeout=60):
    req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % port, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def get(port, path):
    with urllib.request.urlopen("http://127.0.0.1:%d%s" % (port, path), timeout=10) as r:
        return r.status, r.read().decode()


def tool_body(text, seed):
    """What NeMo Skills sends through the relay (openai.py _build_chat_request_params, the relay's params_to_add)."""
    return {"model": "super", "messages": [{"role": "user", "content": text}], "seed": seed, "stop": None,
            "stream": False, "logprobs": False, "top_logprobs": None, "max_completion_tokens": 131072,
            "temperature": 1.0, "top_p": 0.95, "chat_template_kwargs": {"enable_thinking": True},
            "skip_special_tokens": False}


def start_fake(port, log, delay, itl, work):
    out = open(os.path.join(work, "fake_%d.out" % port), "w")
    p = subprocess.Popen([sys.executable, "-I", "-B", os.path.join(HERE, "fake_chat_server.py"), "--port", str(port),
                          "--log", log, "--delay-s", str(delay), "--itl-ms", str(itl)], stdout=out,
                         stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
                         start_new_session=True)
    for _ in range(100):
        try:
            if get(port, "/health")[0] == 200:
                return p
        except OSError:
            time.sleep(0.1)
    raise SystemExit("the fake server did not start")


def stop(p):
    try:
        os.killpg(p.pid, signal.SIGTERM)
        p.wait(timeout=10)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        os.killpg(p.pid, signal.SIGKILL)


class FakeVolume:
    """The results volume as the container sees it with Modal 1.6.3: commit and reload refuse while a file of the
    volume is open in this process (modal/volume.py: "Reloading will fail if there are open files for the volume";
    commit reloads after it sends)."""

    def __init__(self, root):
        self.root, self.calls = root, []

    def _check(self, what):
        open_now = []
        for fd in os.listdir("/proc/self/fd"):
            try:
                path = os.readlink("/proc/self/fd/" + fd)
            except OSError:
                continue
            if path.startswith(self.root + os.sep):
                open_now.append(path)
        self.calls.append((what, len(open_now)))
        if open_now:
            raise RuntimeError("there are open files preventing the operation (%s)" % what)

    def commit(self):
        self._check("commit")

    def reload(self):
        self._check("reload")


def slow_copy_in(thread_name, event, pause_s, real):
    """shutil.copyfile that, in the named thread only, keeps its target open pause_s seconds once written."""
    def copyfile(src, dst, *a, **k):
        if threading.current_thread().name != thread_name:
            return real(src, dst, *a, **k)
        with open(src, "rb") as fi, open(dst, "wb") as fo:
            fo.write(fi.read())
            fo.flush()
            event.set()
            time.sleep(pause_s)
        return dst
    return copyfile


def write_lines(path, n):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for i in range(n):
            f.write(json.dumps({"_async_position": i, "generation": "x" * 30}) + "\n")


def lock_cases(check, s, vol_root):
    """While the copy thread holds a file of the volume open (a slow copy of Run.save), each volume step of the
    main thread waits for it (the run's lock), so that its reload or commit finds no file open; the resume test's
    middle takes the lock twice (a plain lock would never let it end)."""
    real = shutil.copyfile
    gpqa_async = os.path.join(core.OUT_ROOT, "gpqa", "eval-results", "gpqa", "output-rs0.jsonl-async")
    write_lines(gpqa_async, 3)

    def saving(run, pass_name):
        """A save started in the copy thread; returns once it holds a file of the volume open."""
        in_copy = threading.Event()
        shutil.copyfile = slow_copy_in("saver", in_copy, 0.6, real)
        run.active_pass = {"name": pass_name, "launches": ["gpqa"], "expected": {"gpqa": 1}, "t0": time.time()}
        t = threading.Thread(target=run.save, name="saver", daemon=True)
        t.start()
        started = in_copy.wait(10)
        return t, started

    def new_run(name):
        run = m.Run(s, "lock-" + name, "stage0", time.time() + 3600)
        run.vol = os.path.join(vol_root, "runs", "lock-" + name)
        return run

    # the dry run's and the measure's restore from the volume
    run = new_run("restore")
    src = os.path.join(run.vol, "e2", "launches", "mmlu_pro", "out")
    write_lines(os.path.join(src, "eval-results", "mmlu-pro", "output.jsonl-async"), 2)
    saver, started = saving(run, "e2")
    try:
        rec, err = m.restore_from_volume(run, {"mmlu_pro": src}), None
    except RuntimeError as e:
        rec, err = None, str(e)
    saver.join(10)
    shutil.copyfile = real
    check("the restore from the volume waits for the copy thread, its reload finds no file open",
          started and err is None and rec and "eval-results/mmlu-pro/output.jsonl-async" in rec["mmlu_pro"]
          and m.RESULTS.calls[-1] == ("reload", 0) and not run.summary.get("save_errors"), err,
          run.summary.get("save_errors"), m.RESULTS.calls)
    # stage 0's copy of MMLU-Pro's cache to the volume
    run = new_run("put")
    local = os.path.join(core.ROOT, "hf_download", "datasets", "TIGER-Lab___mmlu-pro")
    write_lines(os.path.join(local, "default", "0.0.0", "b189", "x.arrow"), 1)
    saver, started = saving(run, "stage0_fake")
    target = os.path.join(vol_root, "step1_data", "hf_home", "datasets", "TIGER-Lab___mmlu-pro")
    try:
        m.put_on_volume(run, local, target)
        err = None
    except RuntimeError as e:
        err = str(e)
    saver.join(10)
    shutil.copyfile = real
    check("the dataset cache put on the volume waits for the copy thread, its commit finds no file open",
          started and err is None and os.path.exists(os.path.join(target, "default", "0.0.0", "b189", "x.arrow"))
          and m.RESULTS.calls[-1] == ("commit", 0) and not run.summary.get("save_errors"), err, m.RESULTS.calls)
    # the middle of stage 0's resume test: the same folder of the volume as the copy thread's
    run = new_run("cut")
    saver, started = saving(run, "stage0_resume_cut")
    box = {}

    def middle():
        try:
            box["result"] = m.cut_copy_and_restore(run, ("gpqa",), s)
        except Exception as e:  # noqa: BLE001
            box["error"] = repr(e)

    worker = threading.Thread(target=middle, daemon=True)
    worker.start()
    worker.join(20)
    saver.join(10)
    shutil.copyfile = real
    cut, restored = box.get("result", (None, None))
    kept = core.count_lines(gpqa_async) if os.path.exists(gpqa_async) else None
    check("the resume test's middle (copy, cut, commit, reload, restore) waits for the copy thread, takes the "
          "lock twice, and ends: the cut line removed, the pass ended",
          started and not worker.is_alive() and "error" not in box and cut and cut["bytes_cut"] > 0
          and restored["gpqa"]["eval-results/gpqa/output-rs0.jsonl-async"]["bytes_removed"] > 0 and kept == 2
          and run.active_pass is None and not run.summary.get("save_errors"),
          worker.is_alive(), box.get("error"), cut, kept)
    m.move_aside(core.LAUNCHES, "after_lock_cases")


class NoServer:
    """resume_test's fake server, not started: the fake server of run_pass_cases already answers on the port."""

    def __init__(self, cmd, env, log_path):
        pass

    def wait_ready(self, port, deadline):
        return True

    def stop(self):
        pass


def copy_config(frozen, changes, target):
    """core.stage_config without yaml (the Python of these tests has none): the frozen file copied as it is."""
    shutil.copyfile(frozen, target)
    return []


FAKE_TOOL = r'''
"""A fake tool for run_pass (no question): its behaviour per launch in a JSON file (argv[1]); argv[2] is the
launch's config_ef.yaml, in the launch's own work folder."""
import json, os, sys, time, urllib.request
with open(sys.argv[1]) as f:
    b = json.load(f)
launch = os.path.basename(os.path.dirname(sys.argv[2]))
do = b["launches"][launch]
if do["kind"] == "fail":
    time.sleep(do["s"])
    sys.exit(1)
if do["kind"] == "sleep":
    time.sleep(do["s"])
    sys.exit(0)
out = os.path.join(b["out_root"], launch, "eval-results", b["bench"][launch])
os.makedirs(out, exist_ok=True)
for i in range(do["requests"]):
    body = json.dumps({"model": "super", "messages": [{"role": "user", "content": "invented %s %d" % (launch, i)}],
                       "seed": 0, "max_completion_tokens": 64}).encode()
    req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % b["port"], data=body,
                                 headers={"Content-Type": "application/json"})
    urllib.request.urlopen(req, timeout=30).read()
with open(os.path.join(out, "output-rs0.jsonl-async"), "w") as f:
    for i in range(do["lines"]):
        f.write(json.dumps({"i": i}) + "\n")
os.replace(os.path.join(out, "output-rs0.jsonl-async"), os.path.join(out, "output-rs0.jsonl"))
'''


def run_pass_cases(check, s, work):
    """run_pass with a fake tool, against the fake server: the requests sent again counted on the server's side;
    at the measure, the first launch that ends in error stops the pass at once, and
    launches that end without error stop nothing; not in a trial pass. The fake tool's
    processes are in their own groups (core.Launch), never the test's."""
    tool = os.path.join(work, "fake_tool.py")
    with open(tool, "w") as f:
        f.write(FAKE_TOOL)
    behaviour = os.path.join(work, "fake_tool_behaviour.json")
    m.TOOL_CMD = [sys.executable, "-I", "-B", tool, behaviour]
    port = free_port()
    p = start_fake(port, os.path.join(work, "requests_run_pass.jsonl"), 0.01, 0, work)
    s_t = copy.deepcopy(s)
    s_t["server"]["port"] = port

    def go(name, launches, trial, keep=False, deadline_s=3600):
        with open(behaviour, "w") as f:
            json.dump({"launches": launches, "out_root": core.OUT_ROOT, "port": port,
                       "bench": {"gpqa": "gpqa", "ifbench": "ifbench"}}, f)
        run = m.Run(s_t, "pass-" + name, "stage0", time.time() + deadline_s)
        t0 = time.time()
        record, _ = m.run_pass(run, name, tuple(launches), {"_keep_out": True} if keep else {}, trial, None, "fake",
                               poll_s=0.2)
        m.move_aside(tuple(launches), name)
        go.run = run
        return record, time.time() - t0

    try:
        record, _ = go("p_sent_again", {"gpqa": {"kind": "answer", "requests": 3, "lines": 2},
                                        "ifbench": {"kind": "answer", "requests": 2, "lines": 2}}, True)
        sr = record["server_requests"]
        check("requests sent again counted on the server's side: 5 finished, 4 answers written, 1 sent again",
              sr["finished_during"] == 5 and sr["answers_written"] == 4 and sr["sent_again"] == 1
              and all(v["rc"] == 0 for v in record["launches"].values()), sr, record["launches"])
        write_lines(os.path.join(core.OUT_ROOT, "gpqa", "eval-results", "gpqa", "output-rs0.jsonl-async"), 2)
        record, _ = go("p_resumed", {"gpqa": {"kind": "answer", "requests": 1, "lines": 3}}, True, keep=True)
        sr = record["server_requests"]
        check("a resumed pass counts only the answers it wrote (2 put back, 3 at the end, 1 request): none "
              "sent again", sr["answers_before"] == {"gpqa": 2} and sr["answers_written"] == 1
              and sr["sent_again"] == 0, sr)
        check("run_pass hands its start counts to the progress line (the answers put back, the server's counter)",
              go.run.active_pass["answers_at_start"] == {"gpqa": 2}
              and go.run.active_pass["finished_at_start"] == sr["finished_before"] is not None, go.run.active_pass)
        record, took = go("p_failed", {"gpqa": {"kind": "fail", "s": 0.5}, "ifbench": {"kind": "sleep", "s": 120}}, False)
        stopped = record.get("stopped_by_failed_launch") or {}
        check("at the measure, a launch that ends in error stops the pass at once, the others stopped",
              stopped.get("launches") == ["gpqa"] and stopped.get("rc") == {"gpqa": 1} and took < 30
              and str(record["launches"]["ifbench"]["rc"]).startswith("stopped")
              and record["launches"]["ifbench"]["left_alive"] == [], stopped, round(took, 1), record["launches"])
        # the launch in error behind one still running (at the measure, the second sample is the first launch):
        # every launch is polled at each turn, and the failed one keeps its own duration
        record, took = go("p_failed_behind", {"ifbench": {"kind": "sleep", "s": 120},
                                              "gpqa": {"kind": "fail", "s": 0.5}}, False)
        stopped = record.get("stopped_by_failed_launch") or {}
        check("a launch in error behind one still running stops the measure too, with its own duration",
              stopped.get("launches") == ["gpqa"] and stopped.get("rc") == {"gpqa": 1} and took < 30
              and record["launches"]["gpqa"]["seconds"] <= 5
              and str(record["launches"]["ifbench"]["rc"]).startswith("stopped")
              and record["launches"]["ifbench"]["left_alive"] == [], stopped, round(took, 1), record["launches"])
        record, took = go("p_failed_trial", {"gpqa": {"kind": "fail", "s": 0.5}, "ifbench": {"kind": "sleep", "s": 2}},
                          True)
        check("not in a trial pass (stage 0, the dry run): the other launches go on to their end",
              "stopped_by_failed_launch" not in record and record["launches"]["gpqa"]["rc"] == 1
              and record["launches"]["ifbench"]["rc"] == 0 and took >= 2, record["launches"], round(took, 1))
        # at the measure, launches that end without error stop nothing, each with its own duration
        # (in run_pass, only `l.rc != 0` keeps the guard from stopping a pass where every launch ends well)
        record, took = go("p_ok_measure", {"ifbench": {"kind": "sleep", "s": 2}, "gpqa": {"kind": "sleep", "s": 0.5}},
                          False)
        check("at the measure, launches that end without error stop nothing, each with its duration",
              "stopped_by_failed_launch" not in record and record["launches"]["gpqa"]["rc"] == 0
              and record["launches"]["ifbench"]["rc"] == 0 and took >= 2
              and record["launches"]["gpqa"]["seconds"] <= 1 and record["launches"]["ifbench"]["seconds"] >= 2,
              record["launches"], round(took, 1))
        # a launch whose relay port stays taken (stage 0 of 28/11: a relaunch in the same container) is not started;
        # its exit code is a text: at the measure, the guard stops the pass at once; the record keeps port_wait_s. Then
        # the waits at a pass's start end 120 s before its deadline: with 125 s left, the port (PORT_WAIT_S, 180 s) is
        # given up after about 5 s, and so is the gate (900 s) on a second-sample launch that never ends its preparation
        held = socket.socket()
        held.bind(("localhost", 0))
        held.listen()
        real_port, real_wait = s_t["tool"]["launches"]["gpqa"]["adapter_port"], core.PORT_WAIT_S
        s_t["tool"]["launches"]["gpqa"]["adapter_port"] = held.getsockname()[1]
        try:
            core.PORT_WAIT_S = 1
            try:
                record, took = go("p_port_taken", {"ifbench": {"kind": "sleep", "s": 120},
                                                   "gpqa": {"kind": "sleep", "s": 0.5}}, False)
            finally:
                core.PORT_WAIT_S = real_wait
            stopped = record.get("stopped_by_failed_launch") or {}
            g, i = record["launches"]["gpqa"], record["launches"]["ifbench"]
            check("the relay port: at the measure, a launch whose port stays taken is not started, its text exit code "
                  "stops the pass at once, the record keeps each launch's port_wait_s",
                  stopped.get("launches") == ["gpqa"] and isinstance(g["rc"], str) and "still taken" in g["rc"]
                  and "port_wait_s" in g and g["port_wait_s"] is None and g["seconds"] == 0
                  and i.get("port_wait_s") == 0.0 and str(i["rc"]).startswith("stopped") and took < 30,
                  stopped, record["launches"], round(took, 1))
            record, took = go("p_port_deadline", {"gpqa": {"kind": "sleep", "s": 0.5}}, True, deadline_s=125)
        finally:
            s_t["tool"]["launches"]["gpqa"]["adapter_port"] = real_port
            held.close()
        g = record["launches"]["gpqa"]
        check("the relay port: a taken port is given up 120 s before the pass's deadline, not after PORT_WAIT_S",
              g.get("port_wait_s", "absent") is None and "still taken after" in str(g["rc"]) and 3 <= took < 30, g,
              round(took, 1))
        # the same for the second-sample launch, started first, before the gate (E2 relaunched, the measure)
        held = socket.socket()
        held.bind(("localhost", 0))
        held.listen()
        real_port = s_t["tool"]["launches"]["mmlu_pro_seed1"]["adapter_port"]
        s_t["tool"]["launches"]["mmlu_pro_seed1"]["adapter_port"] = held.getsockname()[1]
        try:
            record, took = go("p_seed1_port_deadline", {"mmlu_pro_seed1": {"kind": "sleep", "s": 0.5}}, True,
                              deadline_s=125)
        finally:
            s_t["tool"]["launches"]["mmlu_pro_seed1"]["adapter_port"] = real_port
            held.close()
        g = record["launches"]["mmlu_pro_seed1"]
        check("the relay port: the second-sample launch, started first, also gives up its taken port 120 s before the "
              "pass's deadline", g.get("port_wait_s", "absent") is None and "still taken after" in str(g["rc"])
              and 3 <= took < 30, g, round(took, 1))
        # stage 0's resume test, with 65 s left (no time for a wait), gpqa's port held and tools that never answer: its
        # relay ports and its wait for the cut are given up at once, as in run_pass (its own fake server and the yaml
        # of its configs left out); its relaunch, a run_pass, stops 60 s before the deadline. Both limits are 0 s:
        # gpqa's port is tested once ("still taken after 0 s"), and the wait for the cut, which reads the -async
        # files at each of its turns, never reads them; a margin under about 65 s instead of 120 s fails this case
        held = socket.socket()
        held.bind(("localhost", 0))
        held.listen()
        s_r = copy.deepcopy(s_t)
        s_r["tool"]["launches"]["gpqa"]["adapter_port"] = held.getsockname()[1]
        with open(behaviour, "w") as f:
            json.dump({"launches": {n: {"kind": "sleep", "s": 120} for n in ("gpqa", "mmlu_pro")}}, f)
        real = (m.Server, core.stage_config, m.async_lines)
        reads = []  # keep_zero of each read: False in the wait for the cut, True for the count of the kept answers

        def noted_async_lines(names, settings, keep_zero=False):
            reads.append(keep_zero)
            return real[2](names, settings, keep_zero)
        m.Server, core.stage_config, m.async_lines = NoServer, copy_config, noted_async_lines
        run = m.Run(s_r, "resume-deadline", "stage0", time.time() + 65)
        run.vol = os.path.join(m.RESULTS.root, "runs", "resume-deadline")
        t0 = time.time()
        try:
            out = m.resume_test(run, os.path.join(work, "requests_run_pass.jsonl"), None, None)
        finally:
            m.Server, core.stage_config, m.async_lines = real
            held.close()
        took = time.time() - t0
        m.move_aside(("gpqa", "mmlu_pro"), "p_resume_deadline")
        check("stage 0's resume test, 65 s before the deadline: its relay ports and its wait for the cut are given up "
              "at once", "still taken after 0 s" in str(out.get("cut_rc", {}).get("gpqa")) and out.get("cut_at") == {}
              and reads == [True] and out.get("ok") is False
              and out.get("cut_port_wait_s") == {"gpqa": None, "mmlu_pro": 0.0} and took < 30, out.get("cut_rc"),
              "reads in the wait for the cut: %d" % reads.count(False), out.get("cut_port_wait_s"), out.get("why"),
              round(took, 1))
        t0, error = time.time(), None
        try:
            go("p_gate_deadline", {"mmlu_pro_seed1": {"kind": "sleep", "s": 120}}, True, deadline_s=125)
        except RuntimeError as e:
            error = str(e)
        took = time.time() - t0
        m.move_aside(("mmlu_pro_seed1",), "p_gate_deadline")
        check("the gate: a second-sample launch that never ends its preparation is given up 120 s before the pass's "
              "deadline, not after prepare_gate_timeout_s", error is not None and "preparation in time" in error
              and 3 <= took < 30, error, round(took, 1))
        # the progress line: the requests sent again counted on the server's side
        run = m.Run(s_t, "pass-progress", "stage0", time.time() + 3600)
        run.active_pass = {"name": "p_progress", "launches": ["gpqa"], "expected": {"gpqa": 8}, "t0": time.time(),
                           "finished_at_start": core.metric_total(get(port, "/metrics")[1],
                                                                  "vllm:request_success_total"),
                           "answers_at_start": core.answer_lines(core.OUT_ROOT, ["gpqa"])}
        for i in range(3):
            post(port, tool_body(FOUR % (900 + i), 0))
        write_lines(os.path.join(core.OUT_ROOT, "gpqa", "eval-results", "gpqa", "output-rs0.jsonl-async"), 2)
        run.progress({"open": 0, "oldest_s": 0})
        with open(os.path.join(m.RUN_LOCAL, "progress.jsonl")) as f:
            line = json.loads(f.read().splitlines()[-1])
        check("the progress line: the requests sent again counted on the server's side (3 finished, 2 written: 1)",
              line["server_finished_in_pass"] == 3 and line["requests_sent_again"] == 1
              and line["launches"]["gpqa"]["answers"] == 2 and "retry_log_lines" in line["launches"]["gpqa"], line)
        m.move_aside(("gpqa",), "p_progress")
    finally:
        stop(p)


def main():
    work = sys.argv[1]
    if os.listdir(work):
        sys.exit("the work folder must be empty")
    with open(os.path.join(HERE, "nemo_eval_settings.json")) as f:
        s = json.load(f)
    checks = []

    def check(name, ok, *details):
        checks.append((name, bool(ok), details))

    port = free_port()
    log = os.path.join(work, "requests.jsonl")
    p = start_fake(port, log, 0.01, 0, work)
    try:
        answers = [post(port, tool_body(TEN % i, 0)) for i in range(40)]
        contents = [a["choices"][0]["message"]["content"] for a in answers]
        cut = [a for a in answers if a["choices"][0]["finish_reason"] == "length"]
        check("ten choices: 'Answer: \\boxed{X}', X a letter A to J, or a cut answer (content null, finish length)",
              all(c is None or re.fullmatch(r"Answer: \\boxed\{[A-J]\}", c) for c in contents) and cut
              and all(a["choices"][0]["message"]["content"] is None and a["usage"]["completion_tokens"] == 131072
                      for a in cut) and len({c for c in contents if c}) > 3, len(cut))
        a4 = [post(port, tool_body(FOUR % i, i % 8)) for i in range(30)]
        check("four choices: 'Answer: X', X a letter A to D", all(
            a["choices"][0]["message"]["content"] is None
            or re.fullmatch(r"Answer: [A-D]", a["choices"][0]["message"]["content"]) for a in a4))
        o = post(port, tool_body("Write two sentences about the sea, all in lower case.", 3))
        msg = o["choices"][0]["message"]
        check("other prompts: a fixed sentence, the thinking apart in 'reasoning', usage given",
              (msg["content"] is None or msg["content"] == fake.SENTENCE) and msg["reasoning"]
              and set(o["usage"]) == {"prompt_tokens", "completion_tokens", "total_tokens"})
        same = [post(port, tool_body(TEN % 5, 0))["choices"][0]["message"]["content"] for _ in range(3)]
        check("the same question and seed always get the same answer", len(set(map(str, same))) == 1)
        st, text = get(port, "/metrics")
        done = 40 + 30 + 1 + 3
        check("counters: none running, generation tokens and finished requests by reason",
              core.metric_total(text, "vllm:num_requests_running") == 0
              and core.metric_total(text, "vllm:request_success_total") == done
              and core.metric_total(text, "vllm:generation_tokens_total") > 0, text[-300:])
        check("/v1/models lists the served name", "super" in get(port, "/v1/models")[1])
        try:
            urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % port,
                                                          method="PUT"), timeout=10)
            put_code = 200
        except urllib.error.HTTPError as e:
            put_code = e.code
        check("a PUT (NeMo Skills' wait loop through the relay) gets an answer: 405", put_code == 405, put_code)
        rows = [json.loads(line) for line in open(log)]
        posts = [r for r in rows if r.get("method") == "POST"]
        check("request log: one line per request, the kind of question and the sampling fields kept",
              len(posts) == done and {r["kind"] for r in posts} == {"ten", "four", "other"}
              and all(r["temperature"] == 1.0 and r["top_p"] == 0.95 and r["max_completion_tokens"] == 131072
                      and r["chat_template_kwargs"] == {"enable_thinking": True} and r["skip_special_tokens"] is False
                      and r["roles"] == ["user"] for r in posts)
              and any(r.get("method") == "PUT" and r["outcome"] == "other" for r in rows))
        raw = open(log).read()
        check("request log: no question text", "INVENTED-Q" not in raw and "multiple choice" not in raw
              and "the sea" not in raw)
    finally:
        stop(p)

    # a request closed by its client, and the oldest open request in /proc/net/tcp
    port2 = free_port()
    log2 = os.path.join(work, "requests2.jsonl")
    p = start_fake(port2, log2, 3.0, 0, work)
    try:
        tracker = core.OpenRequests(port2)
        sk = socket.create_connection(("127.0.0.1", port2))
        body = json.dumps(tool_body(TEN % 77, 0)).encode()
        sk.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                   b"Content-Length: %d\r\n\r\n%s" % (len(body), body))
        time.sleep(0.5)
        a = tracker.sample(now=1000.0)
        b = tracker.sample(now=1007.0)
        running = core.metric_total(get(port2, "/metrics")[1], "vllm:num_requests_running")
        sk.close()
        time.sleep(0.8)
        c = tracker.sample(now=1008.0)
        after = core.metric_total(get(port2, "/metrics")[1], "vllm:num_requests_running")
        rows = [json.loads(line) for line in open(log2)]
        check("an open request is seen in /proc/net/tcp; its age grows; closed, it is gone",
              a["open"] == 1 and a["oldest_s"] == 0 and b["oldest_s"] == 7 and c["open"] == 0, a, b, c)
        cancelled = [r for r in rows if r.get("method") == "POST" and r.get("outcome") == "cancelled"]
        check("a request closed by its client: logged cancelled, the running count back to 0",
              running == 1 and after == 0 and len(cancelled) == 1, running, after, rows[-3:])
        check("a request closed by its client is not in vllm:request_success_total, as in vLLM 0.34.0",
              core.metric_total(get(port2, "/metrics")[1], "vllm:request_success_total") == 0.0)
    finally:
        stop(p)

    # stage 0's report on the fake server's requests
    def synthetic(rows_spec, temperature=1.0):
        path = os.path.join(work, "synthetic_%d.jsonl" % len(os.listdir(work)))
        with open(path, "w") as f:
            for kind, seed, n in rows_spec:
                for _ in range(n):
                    f.write(json.dumps({"t": 10.0, "method": "POST", "kind": kind, "seed": seed,
                                        "max_completion_tokens": 131072, "temperature": temperature, "top_p": 0.95,
                                        "chat_template_kwargs": {"enable_thinking": True},
                                        "skip_special_tokens": False, "roles": ["user"]}) + "\n")
            f.write(json.dumps({"t": 10.0, "method": "PUT", "outcome": "other"}) + "\n")
        return path

    good = [("ten", 0, 2), ("ten", 1, 2)] + [("four", i, 2) for i in range(8)] + [("other", i, 2) for i in range(8)]
    r = m.fake_request_report(synthetic(good), 0, 100, s)
    check("stage 0's report: the expected settings and every seed, 2 questions each", r["ok"], r)
    r = m.fake_request_report(synthetic(good, temperature=0.7), 0, 100, s)
    check("stage 0's report refuses another temperature", not r["ok"] and r["with_other_settings"] == 36)
    r = m.fake_request_report(synthetic(good[:-1]), 0, 100, s)
    check("stage 0's report refuses a missing seed", not r["ok"])
    r = m.fake_request_report(synthetic(good), 0, 100, s)
    check("stage 0's report names the token limit's key litellm sent", r["token_keys"] == ["max_completion_tokens"],
          r["token_keys"])
    # the relay's check, made at stage 0 already: the expected settings, the pass's token limit, the seeds
    want = s["stages"]["stage0"]["expected_request_settings"]

    def relay(fields_by_launch):
        return {n: {"chat_posts": len(f), "fields": f, "log_found": True} for n, f in fields_by_launch.items()}

    def fields(seed, **over):
        f = {"temperature": want["temperature"], "top_p": want["top_p"], "max_completion_tokens": want["tokens"],
             "seed": seed, "chat_template_kwargs": want["chat_template_kwargs"],
             "skip_special_tokens": want["skip_special_tokens"]}
        f.update(over)
        return f

    ok_relay = relay({"gpqa": [fields(3), fields(7)], "mmlu_pro": [fields(0)], "mmlu_pro_seed1": [fields(1)],
                      "ifbench": [fields(5)]})
    check("relay check: the expected settings with each launch's seeds pass",
          m.relay_settings_ok(ok_relay, s, want["tokens"]) is True)
    check("relay check: another temperature, max_tokens in place of max_completion_tokens, a seed of another launch, "
          "or no request at all are refused",
          m.relay_settings_ok(relay({"gpqa": [fields(3, temperature=0.6)]}), s, want["tokens"]) is False
          and m.relay_settings_ok(relay({"gpqa": [dict(fields(3), max_completion_tokens=None, max_tokens=131072)]}),
                                  s, want["tokens"]) is False
          and m.relay_settings_ok(relay({"mmlu_pro": [fields(1)]}), s, want["tokens"]) is False
          and m.relay_settings_ok(relay({"gpqa": []}), s, want["tokens"]) is None)
    # the real _sh: the JSON read on the standard output alone, whatever the error stream says after it
    big = "x" * 7000  # longer than the 6,000 characters kept in "out" (the list of packages: 7,881)
    r = m._sh([sys.executable, "-I", "-B", "-c", "import json, sys; print(json.dumps({'rows': 12032, 'big': %r})); "
               "sys.stderr.write('Using the latest cached version of the dataset\\nFound the latest cached dataset "
               "configuration\\n')" % big])
    check("a program's JSON is read from its standard output, the warnings after it on the error stream and "
          "a line longer than the end kept do not hide it", r["rc"] == 0 and m._json_last_line(r) == {"rows": 12032,
                                                                                                     "big": big}
          and r["out"].strip().splitlines()[-1].startswith("Found the latest"), r["rc"])
    check("a missing program or a failed one gives no JSON",
          m._json_last_line(m._sh(["/nonexistent/python"])) is None
          and m._json_last_line(m._sh([sys.executable, "-c", "print('not json')"])) is None)
    # E1's stops, decided without a server
    import kernels
    start_log = os.path.join(HERE, "..", "data", "step1", "server_start_lines_20261120.log")
    want_k = s["server"]["kernels_expected"]
    with open(start_log, errors="replace") as f:
        found = kernels.read(f.read().splitlines())
    check("E1: the kernels of 20/11's log are those expected; a slow fallback, another MoE backend, none, or another "
          "NVFP4 kernel are not", m.kernels_as_expected(found, want_k) is True
          and m.kernels_as_expected(dict(found, slow_fallback=True), want_k) is False
          and m.kernels_as_expected(dict(found, moe_backends=found["moe_backends"] + ["CUTLASS"]), want_k) is False
          and m.kernels_as_expected(dict(found, moe_backends=[]), want_k) is False
          and m.kernels_as_expected(dict(found, nvfp4_gemm=["AnotherNvFp4Kernel"]), want_k) is False)
    good = {"args_differences": [], "five_questions_right": 5, "thinking_ok": True, "kernels_as_on_21_11": True}
    check("E1: no stop when everything holds, at the dry run and at the measure",
          m.e1_failures(good, s, 3, True) == [] and m.e1_failures(good, s, 3, False) == [])
    e1_cases = [(dict(good, args_differences=["port: 8002, not 8001"]), 3, "server options differ"),
                (dict(good, five_questions_right=2), 3, "fewer than 3 right answers"),
                (dict(good, thinking_ok=False), 3, "the request with thinking"),
                (good, 0, "no kernel with stochastic rounding"),
                (dict(good, kernels_as_on_21_11=False), 3, "MoE or NVFP4 kernel")]
    check("E1: each stop named alone (options, five questions, thinking, cvt.rs, kernels at the dry run)",
          all(len(m.e1_failures(o, s, n, True)) == 1 and m.e1_failures(o, s, n, True)[0].startswith(w)
              for o, n, w in e1_cases), [m.e1_failures(o, s, n, True) for o, n, _ in e1_cases])
    check("E1: 3 right answers of 5 are enough; at the measure, other kernels than 21/11's are recorded, not a stop",
          m.e1_failures(dict(good, five_questions_right=3), s, 3, True) == []
          and m.e1_failures(dict(good, kernels_as_on_21_11=False), s, 3, False) == [])

    # probe S: the prompt of 21/11, then against the fake server
    doc = {"question": "  Which of these is a prime number?\n", "options": ["4", " 7 ", "9", "12"], "answer": "B"}
    options_text = "\n".join("%s) %s" % (c, o) for c, o in zip("ABCD", doc["options"]))
    entry = {"problem": "%s\n\n%s" % (doc["question"].strip("\n"), options_text), "options": options_text,
             "expected_answer": "B", **dict(zip("ABCD", doc["options"]))}
    check("probe S's prompt is 21/11's (mmlu_pro_boxed doc_to_text), from a line of NVIDIA's prepared file",
          probe_s.prompt_21_11(entry) == mmlu_pro_boxed.doc_to_text(doc))
    test = os.path.join(work, "mmlu_test.jsonl")
    with open(test, "w") as f:
        for i in range(600):
            opts = ["opt %d-%d" % (i, k) for k in range(10)]
            ot = "\n".join("%s) %s" % (c, o) for c, o in zip("ABCDEFGHIJ", opts))
            f.write(json.dumps({"problem": "INVENTED-Q %d\n\n%s" % (i, ot), "options": ot, "expected_answer": "C",
                                **dict(zip("ABCDEFGHIJ", opts))}) + "\n")
    prompts_path = os.path.join(work, "prompts.jsonl")
    n = probe_s.build_prompts(test, 500, s["probe_s"]["draw_seed"], prompts_path)
    again = os.path.join(work, "prompts2.jsonl")
    probe_s.build_prompts(test, 500, s["probe_s"]["draw_seed"], again)
    check("probe S's questions: drawn with the written seed, the same every time", n == 500
          and open(prompts_path).read() == open(again).read())
    port3 = free_port()
    log3 = os.path.join(work, "requests3.jsonl")
    p = start_fake(port3, log3, 0.05, 10, work)
    try:
        t_probe = time.time()
        with open(prompts_path) as f:
            prompts = [json.loads(line)["prompt"] for line in f]
        res, samples = asyncio.run(probe_s.run_probe("http://127.0.0.1:%d" % port3, prompts, 10, 512,
                                                     s["probe_s"]["max_tokens"], 1.0, 0.95, True, 60))
        rep = m.probe_request_report(log3, t_probe, s)
        check("probe S: requests sent, some finished, the open ones closed at the end, ended on time",
              res["sent"] > 0 and res["finished"] > 0 and res["cancelled"] > 0 and res["ended_on_time"]
              and res["elapsed_s"] < 12 and res["errors"] == 0, {k: res[k] for k in ("sent", "finished", "cancelled",
                                                                                   "elapsed_s", "errors")})
        check("probe S: the server empty after the close (0 running, 0 waiting)", res["server_empty"],
              res["server_empty_after_close_s"])
        # a request whose answer leaves the server just as the client closes it is counted closed by the client
        # and finished by the server: the server's count of closed requests can only be lower or equal
        check("probe S: 21/11's regime in every request (16,000 tokens, 1.0, 0.95, thinking on)", rep["ok"]
              and rep["requests"] == res["sent"] and 0 < rep["cancelled"] <= res["cancelled"], rep, res["cancelled"])
        check("probe S: the counts of 21/11 and of the server's counters", res["finished_tokens_per_s"] > 0
              and res["server_generation_tokens_per_s"] > 0 and res["server_running_max"] <= 512
              and res["counter_samples"] >= 4)
        check("probe S keeps no question in its result", "INVENTED-Q" not in json.dumps(res))
    finally:
        stop(p)

    # the cut of a -async line, the resume, the second sample's input file, the relay's log
    lr = os.path.join(work, "copy", "launches")
    d = os.path.join(lr, "gpqa", "out", "eval-results", "gpqa")
    os.makedirs(d)
    with open(os.path.join(d, "output-rs0.jsonl-async"), "w") as f:
        for i in range(3):
            f.write(json.dumps({"problem": "q%d" % i, "_async_position": i, "generation": "x" * 40}) + "\n")
    cut = m.cut_one_line(lr, ("gpqa",), s)
    with open(os.path.join(d, "output-rs0.jsonl-async"), "rb") as f:
        data = f.read()
    check("the cut: the last line of a -async file cut in its middle", cut["bytes_cut"] > 0
          and not data.endswith(b"\n") and data.count(b"\n") == 2, cut)
    rec = core.restore_outputs(os.path.join(lr, "gpqa", "out"), os.path.join(work, "restored_out"))
    with open(os.path.join(work, "restored_out", "eval-results", "gpqa", "output-rs0.jsonl-async")) as f:
        check("the resume removes the cut line: 2 answers kept", len(f.read().splitlines()) == 2
              and rec["eval-results/gpqa/output-rs0.jsonl-async"]["bytes_removed"] > 0)
    inp, out = os.path.join(work, "seed1_in.jsonl"), os.path.join(work, "seed1_out.jsonl")
    with open(inp, "w") as f:
        for i in range(5):
            f.write(json.dumps({"problem": "drawn %d" % i}) + "\n")
    with open(out, "w") as f:
        for i in range(2):
            f.write(json.dumps({"problem": "drawn %d" % i, "symbolic_correct": True}) + "\n")
    check("the second sample answered its input file's first lines", m.second_sample_used(out, inp) is True)
    with open(out, "w") as f:
        f.write(json.dumps({"problem": "another question"}) + "\n")
    check("another question is seen", m.second_sample_used(out, inp) is False
          and m.second_sample_used(os.path.join(work, "none.jsonl"), inp) is None)
    pd = os.path.join(work, "pass_relay")
    for n in core.LAUNCHES:
        os.makedirs(os.path.join(pd, "launches", n, "relay_logs"))
        with open(os.path.join(pd, "launches", n, "relay_logs", "main.log.json"), "w") as f:
            f.write(json.dumps({"event": "Incoming request", "method": "PUT", "path": "/"}) + "\n")
            if n == "gpqa":
                f.write(json.dumps({"event": "Incoming request", "method": "POST", "body": tool_body("x", 3)}) + "\n")
            f.write("not json\n")
    rr = m.relay_requests(pd, s)
    check("the relay's log: chat posts counted (the PUT probe left out), their sampling fields read",
          rr["gpqa"]["chat_posts"] == 1 and rr["gpqa"]["fields"][0]["seed"] == 3
          and rr["gpqa"]["fields"][0]["chat_template_kwargs"] == {"enable_thinking": True}
          and all(rr[n]["chat_posts"] == 0 for n in core.LAUNCHES if n != "gpqa"), rr)

    # stage 0's pass against the fake server: each condition of its "ok" alone
    good = ({"valid": True}, {"ok": True}, True, {"sent_again": 0})
    check("stage 0's fake pass ok: the rule valid, the fake server's requests, the relay's settings, none sent again",
          m.stage0_fake_ok(*good) is True)
    worse = [({"valid": False},) + good[1:], (None,) + good[1:], good[:1] + ({"ok": False},) + good[2:],
             good[:2] + (None,) + good[3:], good[:2] + (False,) + good[3:], good[:3] + ({"sent_again": 1},),
             good[:3] + ({"sent_again": -1},), good[:3] + ({"sent_again": None},), good[:3] + (None,)]
    check("stage 0's fake pass not ok when one condition fails alone (the rule, the requests, the relay, the count)",
          [m.stage0_fake_ok(*w) for w in worse] == [False] * len(worse), [m.stage0_fake_ok(*w) for w in worse])

    # the container's folders moved into the work folder, and a fake volume
    saved = (core.ROOT, core.OUT_ROOT, core.WORK_ROOT, m.RUN_LOCAL, m.HF_LOCAL, m.CODE, m.TOOL_CMD, m.RESULTS,
             shutil.copyfile)
    base = os.path.join(work, "m1root")
    core.ROOT, core.OUT_ROOT, core.WORK_ROOT = base, base + "/out", base + "/work"
    m.RUN_LOCAL, m.HF_LOCAL, m.CODE = base + "/run", base + "/hf_home", HERE
    vol_root = os.path.join(work, "volume")
    m.RESULTS = FakeVolume(vol_root)
    try:
        lock_cases(check, s, vol_root)
        run_pass_cases(check, s, work)
    finally:
        (core.ROOT, core.OUT_ROOT, core.WORK_ROOT, m.RUN_LOCAL, m.HF_LOCAL, m.CODE, m.TOOL_CMD, m.RESULTS,
         shutil.copyfile) = saved

    nbad = 0
    for name, ok, details in checks:
        print("%-104s %s %s" % (name[:104], "ok" if ok else "FAILED", " ".join(str(x) for x in details)[:300]
                                if not ok else ""))
        nbad += not ok
    print("%d checks, %d failed" % (len(checks), nbad))
    sys.exit(1 if nbad else 0)


if __name__ == "__main__":
    main()
