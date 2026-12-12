"""serve-ladder, step 1: does our serving setup (vLLM 0.34.0 on one B200, the serving
settings of steps 2 to 4, the Mamba state's stochastic rounding included) serve NVIDIA's NVFP4 of Nemotron 3 Super
without harming it? NVIDIA's own tool (NeMo Evaluator, the nemo-skills container 26.03) and settings run against our
server, on MMLU-Pro and GPQA diamond (judged) and IFBench (measured, published without a verdict).
Settings: nemo_eval_settings.json.
The image: vLLM 0.34.0's, plus the five folders of NVIDIA's tool and git, which NVIDIA's image has
and NeMo Skills runs (`git rev-parse` before it picks its local executor).

One function, run(s, run_id, stage), launched by launch_nemo_eval.py (the app deployed, then .spawn(): the call goes
on without the PC); its decorator holds stage 0's resources only (8 processors, 32 GiB, 7,200 s, no GPU), the GPU is
given by with_options for the dry run and the measure (Modal 1.6.3 cannot remove by with_options a GPU
written in the decorator). Stages:
  guard    the start checks only (relaunch guard, GPUs, processors, settings), then it stops: stage 0's launcher calls
           it twice under one run name, the second call must stop as relaunched without touching any other file;
  stage0   no GPU: the tool's versions against NVIDIA's inventory (litellm 1.81.13), its environment
           against the Env field of NVIDIA's image, a litellm test (verifier_q116/q116_*.py) with the copied
           /opt/venv; the dataset cache (MMLU-Pro downloaded at its frozen revision, GPQA from the PC), copied to
           the local disk, md5 checked, read offline, prepared; then against a fake server (fake_chat_server.py): the
           three tests and MMLU-Pro's second sample, 2 questions each (a trial verdict); the client of probe S for
           30 s; the resume of a half-done seed (a test with 8 repeats and MMLU-Pro, 10 questions each, the tool
           stopped in the middle, the folder copied as the 5-minute copy with one -async line cut, put back in an
           empty folder: the fake server must receive only the missing questions);
  dry_run  one B200: E1 (the server with the settings' options, its "non-default args" line, its KV
           pages, its kernels, the kernel compiled with stochastic rounding in triton's cache, five simple questions
           and one request with thinking); S (probe_s.py, 5 minutes at 512 requests, then every request closed and the
           server empty); E2 (the three tests and the second sample, 5 questions each, at most 16,384 tokens; a trial
           verdict on these real files), then E2 again from empty output folders filled with the volume's copies:
           nothing must be asked again;
  measure  one B200: the server as in E1, the three tests and the second sample in full, then the verdict
           (verdicts.py). With s["resume_from"] (a new run), the output folders of the
           cut run are first put back from the volume.
Start of every container: the volume is read again; if runs/<run_id>/state.json exists, Modal
started the call again (preemption): "started again by Modal: stopped" is added to it and the container stops at
once; else state.json is written and committed at once. Then the GPUs are counted (none at stage 0, one B200 after)
and the processors recorded; the settings are checked (nemo_eval_core.check_settings). Every pass of the tool: the
second-sample launch first, the three tests once its data preparation has ended (nemo_eval_core: both MMLU-Pro
launches rewrite the same prepared file); each launch has its own relay port and output folder, and starts once that
port is free as the tool tests it (nemo_eval_core.PORT_WAIT_S; the waits at a pass's start end before its deadline);
every 5 minutes the output folders (caches left out), the logs, the server's counters and a progress line are copied
to the volume (each file whole, then renamed) and committed. Every 10 s the memory is read: the container's
(/proc/meminfo, max_mem_used_gib) and the sum of the processes' resident memory (max_rss_gib, too high: shared pages
count once per process).
Files on the volume serve-ladder-results: runs/<run_id>/ holds state.json, settings.json, summary.json, server.log,
metrics_samples.jsonl, progress.jsonl, triton_cvt_rs/, probe_s/, and one folder per pass of the tool (pass.json,
launches/<name>/{config_ef.yaml, tool.log, relay_logs/, out/}, verdict.json), laid out for verdicts.py. The dataset
cache: step1_data/hf_home/ (datasets/Idavidrein___gpqa put there from the PC, datasets/TIGER-Lab___mmlu-pro written by
stage 0). The models volume is mounted read only. Nothing returned or printed holds a question.
"""
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
import urllib.request

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kernels  # noqa: E402  (the kernels vLLM chose, read in its log: shared with step 2)
import nemo_eval_core as core  # noqa: E402
import verdicts  # noqa: E402

APP_NAME = "serve-ladder-step1"
APP = modal.App(APP_NAME)
MODELS = modal.Volume.from_name("serve-ladder-models").with_mount_options(read_only=True)
RESULTS = modal.Volume.from_name("serve-ladder-results")
IMAGE_VLLM = "vllm/vllm-openai@sha256:cf5b2fdd087eb4f6d261736967cc5cde974bd22ff4df50365f8fa419b6b4c484"  # v0.34.0
# NVIDIA's container, the amd64 image of tag 26.03 (list sha256:ac1b048e13fe7f2a59751b528fc23f5f471452197ad9ae40b7
# 15a77cda0a9612, launcher 0.2.6 mapping.toml lines 71 to 73)
NVIDIA_TOOL_IMAGE = ("nvcr.io/nvidia/eval-factory/nemo-skills@"
                     "sha256:0664737e7241b47403e95329a1c84a09d06a2f306dec2af5efb5af269de4f3da")
TOOL_DIRS = ("/opt/venv", "/opt/benchmarks", "/nemo_run", "/opt/metadata", "/root/nltk_data")
VENV_PY = "/opt/venv/bin/python"
DATASETS_PKG = "/opt/venv/lib/python3.12/site-packages/nemo_skills/dataset"
# the one change to NVIDIA's code: IFBench's file, the frozen one of commit c6767a19 that NVIDIA's
# container itself holds (/opt/benchmarks/IFBench, fetched at that commit: image history, step 39), md5 checked
IFBENCH_PREPARE = DATASETS_PKG + "/ifbench/prepare.py"
IFBENCH_URL_OLD = 'URL = "https://raw.githubusercontent.com/allenai/IFBench/refs/heads/main/data/IFBench_test.jsonl"'
IFBENCH_URL_NEW = 'URL = "file:///opt/benchmarks/IFBench/data/IFBench_test.jsonl"'
IFBENCH_PREPARE_MD5 = ("0e215512c4abf26828a9cf2710c9b397", "2409469d70fcba3887e41a83a2f251d4")  # NVIDIA's, ours
CODE = "/root/m1code"
RUN_LOCAL = core.ROOT + "/run"
HF_LOCAL = core.ROOT + "/hf_home"
PYTHON_LINK = 'test -e /usr/local/bin/python || ln -s "$(command -v python3)" /usr/local/bin/python'
PATCH_IFBENCH = ("python3 -c \"import sys; p, a, b = sys.argv[1:4]; t = open(p).read(); assert t.count(a) == 1; "
                 "open(p, 'w').write(t.replace(a, b))\" %s '%s' '%s'" % (IFBENCH_PREPARE, IFBENCH_URL_OLD,
                                                                         IFBENCH_URL_NEW))
# the five questions of step 1 (the same as step2_cost/modal_cost.py QUESTIONS)
QUESTIONS = [
    ("Combien font 12 fois 7 ? Réponds par un nombre.", "84"),
    ("What is the capital of France? Answer with one word.", "Paris"),
    ("How many days are there in a week? Answer with a number.", "7"),
    ("Translate 'chat' from French to English. One word.", "cat"),
    ("What is 100 minus 37? Answer with a number.", "63"),
]
THINKING_QUESTION = "What is 17 plus 25? Answer with a number."
METRICS_KEPT = ("vllm:num_requests_running", "vllm:num_requests_waiting", "vllm:kv_cache_usage_perc",
                "vllm:num_preemptions", "vllm:request_success", "vllm:prompt_tokens_total",
                "vllm:generation_tokens_total", "vllm:request_queue_time_seconds_sum",
                "vllm:request_queue_time_seconds_count")

image = (modal.Image.from_registry(IMAGE_VLLM)
         .run_commands(PYTHON_LINK)
         # NeMo Skills calls git (packager.py get_git_repo_path) and catches only CalledProcessError: without git the
         # tool dies at its start; NVIDIA's image has it (its steps 12 and 34)
         .run_commands("apt-get update && apt-get install -y --no-install-recommends git", "git --version",
                       "command -v git")
         .dockerfile_commands(["COPY --from=%s %s %s" % (NVIDIA_TOOL_IMAGE, d, d) for d in TOOL_DIRS])
         .run_commands("echo '%s  %s' | md5sum -c -" % (IFBENCH_PREPARE_MD5[0], IFBENCH_PREPARE),
                       PATCH_IFBENCH,
                       "echo '%s  %s' | md5sum -c -" % (IFBENCH_PREPARE_MD5[1], IFBENCH_PREPARE),
                       "command -v curl")  # NeMo Skills waits for its server with curl (utils.py get_server_wait_cmd)
         .entrypoint([])
         .add_local_dir(os.path.join(HERE, "nemo_configs"), CODE + "/nemo_configs")
         .add_local_dir(os.path.join(HERE, "nvidia_launcher_0.2.6"), CODE + "/nvidia_launcher_0.2.6")
         .add_local_dir(os.path.join(HERE, "verifier_q116"), CODE + "/verifier_q116")
         .add_local_file(os.path.join(HERE, "nvidia_tool_inventory.json"), CODE + "/nvidia_tool_inventory.json")
         .add_local_file(os.path.join(HERE, "fake_chat_server.py"), CODE + "/fake_chat_server.py")
         .add_local_file(os.path.join(HERE, "probe_s.py"), CODE + "/probe_s.py")
         .add_local_python_source("nemo_eval_core", "verdicts", "kernels"))


def _now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _sh(cmd, env=None, timeout=600, cwd=None, log=None):
    """A command's exit code, the end of its output (both streams) and its whole standard output, which the callers
    parse (a program's warnings on the error stream come after its JSON, and a line may be longer than the end
    kept); or the output into `log`. Never raises."""
    try:
        if log:
            with open(log, "w") as f:
                f.write("$ %s\n" % (cmd if isinstance(cmd, str) else " ".join(cmd)))
                f.flush()
                r = subprocess.run(cmd, shell=isinstance(cmd, str), stdout=f, stderr=subprocess.STDOUT, env=env,
                                   timeout=timeout, cwd=cwd)
            return {"rc": r.returncode}
        r = subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True, text=True, env=env,
                           timeout=timeout, cwd=cwd)
        return {"rc": r.returncode, "out": (r.stdout + r.stderr)[-6000:], "stdout": r.stdout}
    except subprocess.TimeoutExpired:
        return {"rc": "timeout"}
    except OSError as e:
        return {"rc": "oserror", "out": str(e)[:300]}


def _json_last_line(r):
    """The JSON a program printed last on its standard output (_sh's whole stdout, never its error stream, where
    datasets writes its warnings after the JSON; nor the end kept in "out", shorter than the list of packages); None
    when there is none."""
    try:
        return json.loads(r["stdout"].strip().splitlines()[-1])
    except (KeyError, ValueError, IndexError, AttributeError):
        return None


def _http_json(url, body=None, timeout=60):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _metrics_text(port=8001):
    try:
        with urllib.request.urlopen("http://127.0.0.1:%d/metrics" % port, timeout=10) as r:
            return r.read().decode()
    except OSError:
        return ""


class Run:
    """The state of one container: its local folders, its record (summary), its copies to the volume."""

    def __init__(self, s, run_id, stage, deadline):
        self.s, self.run_id, self.stage, self.deadline = s, run_id, stage, deadline
        self.vol = os.path.join("/results/runs", run_id)
        self.summary = {"run_id": run_id, "stage": stage, "start": _now(), "steps": {}}
        # held by every copy to the volume and around every commit or reload of the main thread: Modal 1.6.3's
        # reload fails while a file of the volume is open; re-entrant, the main thread may save
        self.lock = threading.RLock()
        self.seen = {}
        self.active_pass = None
        self.max_rss = 0
        self.max_mem = 0
        self.open_requests = core.OpenRequests(s["server"]["port"])
        self.progress_scanner = core.Scanner()
        self.last_counters = None
        self.stop_event = threading.Event()
        os.makedirs(RUN_LOCAL, exist_ok=True)

    def left(self):
        return self.deadline - time.time()

    # saving ----------------------------------------------------------------------------------------------------------
    def save(self):
        """Write summary.json, copy the run folder and the active pass's output folders to the volume, commit; never
        raises (errors kept in the summary)."""
        with self.lock:
            try:
                self.summary["saved"] = _now()
                self.summary["max_rss_gib"] = round(self.max_rss / 2 ** 30, 2)
                self.summary["max_mem_used_gib"] = round(self.max_mem / 2 ** 30, 2) if self.max_mem else None
                core.write_json(os.path.join(RUN_LOCAL, "summary.json"), self.summary)
                core.copy_tree(RUN_LOCAL, self.vol, self.seen.setdefault("run", {}))
                if self.active_pass:
                    for name in self.active_pass["launches"]:
                        dst = os.path.join(self.vol, self.active_pass["name"], "launches", name)
                        core.copy_tree(os.path.join(core.OUT_ROOT, name), os.path.join(dst, "out"),
                                       self.seen.setdefault((self.active_pass["name"], name, "out"), {}))
                        core.copy_tree(os.path.join(core.WORK_ROOT, name), dst,
                                       self.seen.setdefault((self.active_pass["name"], name, "work"), {}))
                RESULTS.commit()
            except Exception as e:  # noqa: BLE001
                self.summary.setdefault("save_errors", []).append("%s: %s" % (_now(), str(e)[:300]))

    def monitor(self):
        """Every 10 s: memory and the requests still open; every copy_every_s: a progress line and a save."""
        last_copy = time.time()
        while not self.stop_event.wait(10):
            try:
                self.max_rss = max(self.max_rss, core.rss_total_bytes())
                self.max_mem = max(self.max_mem, core.meminfo_used_bytes() or 0)
                open_now = self.open_requests.sample()
                if time.time() - last_copy >= self.s["copy_every_s"]:
                    last_copy = time.time()
                    if self.active_pass:
                        self.progress(open_now)
                    self.save()
            except Exception as e:  # noqa: BLE001
                self.summary.setdefault("monitor_errors", []).append(str(e)[:300])

    def progress(self, open_now):
        """The progress line: answers done per test, tokens per second from the server's
        counters, the oldest request still open, the requests sent again counted on the server's side (the
        requests the server finished since the pass began minus the answers written since; NeMo Skills writes each
        answer to its -async file at once, line by line, so the count is off only by an answer on its way), and the
        end foreseen in tokens. The tool's log gives only NeMo Skills' own retries ("retrying"), not those of the
        openai client, which it does not write: kept as retry_log_lines."""
        totals = self.progress_scanner.scan(core.OUT_ROOT)
        text = _metrics_text(self.s["server"]["port"])
        counters = {"t": time.time(), "gen": core.metric_total(text, "vllm:generation_tokens_total"),
                    "running": core.metric_total(text, "vllm:num_requests_running"),
                    "waiting": core.metric_total(text, "vllm:num_requests_waiting"),
                    "finished": core.metric_total(text, "vllm:request_success_total")}
        rate = None
        if self.last_counters and counters["gen"] is not None and self.last_counters["gen"] is not None:
            rate = (counters["gen"] - self.last_counters["gen"]) / max(1.0, counters["t"] - self.last_counters["t"])
        self.last_counters = counters
        sent = core.requests_sent_again(self.active_pass.get("finished_at_start"), counters["finished"],
                                        self.active_pass.get("answers_at_start"),
                                        core.answer_lines(core.OUT_ROOT, self.active_pass["launches"]))
        line = {"t": _now(), "pass": self.active_pass["name"], "tokens_per_s": round(rate, 1) if rate else rate,
                "running": counters["running"], "waiting": counters["waiting"], "open_requests": open_now["open"],
                "oldest_open_request_s": open_now["oldest_s"], "launches": {},
                "server_finished_in_pass": sent.get("finished_during"), "requests_sent_again": sent["sent_again"]}
        remaining_tokens = 0.0
        for name in self.active_pass["launches"]:
            t = totals.get(name, {"answers": 0, "tokens": 0})
            expected = self.active_pass["expected"][name]
            log = os.path.join(core.WORK_ROOT, name, "tool.log")
            line["launches"][name] = {"answers": t["answers"], "expected": expected, "tokens": t["tokens"],
                                      "retry_log_lines": core.count_patterns(log, self.s["rule"]["retry_log_patterns"]),
                                      "errors": core.count_patterns(log, self.s["rule"]["error_log_patterns"])}
            if t["answers"]:  # the mean length of the finished answers: a lower bound (the long ones end last)
                remaining_tokens += max(0, expected - t["answers"]) * t["tokens"] / t["answers"]
        line["end_foreseen_s_lower_bound"] = round(remaining_tokens / rate) if rate else None
        with open(os.path.join(RUN_LOCAL, "progress.jsonl"), "a") as f:
            f.write(json.dumps(line, sort_keys=True) + "\n")
        print("progress", json.dumps(line, sort_keys=True), flush=True)


# start checks of the model and of the tool --------------------------------------------------------------------------
def model_checks(s):
    """The model's revision (REVISION_OK, written last by its download) and the reasoning parser file."""
    m = s["model"]
    mark = os.path.join(m["dir"], "REVISION_OK")
    parser = os.path.join(m["dir"], m["reasoning_parser_file"])
    out = {"revision": open(mark).read().strip() if os.path.exists(mark) else None,
           "reasoning_parser_md5": core.md5_file(parser) if os.path.exists(parser) else None}
    out["ok"] = out["revision"] == m["revision"] and out["reasoning_parser_md5"] == m["reasoning_parser_md5"]
    return out


def tool_env(s, launch, log_dir="/tmp/unused"):
    """nemo_eval_core.tool_env on the local dataset copy, with the launch's nemo_run home made."""
    env = core.tool_env(s, launch, HF_LOCAL, log_dir)
    os.makedirs(env["NEMORUN_HOME"], exist_ok=True)
    return env


def tool_checks(run, stage):
    s = run.s
    out = {}
    env = tool_env(s, "mmlu_pro")
    out["env_differences"] = core.env_differences(env, s)
    probe = _sh([VENV_PY, "-c", "import json, os, shutil, sys, importlib.util as u; print(json.dumps({"
                 "'python': shutil.which('python'), 'prefix': sys.prefix, 'version': sys.version.split()[0], "
                 "'vllm_importable': u.find_spec('vllm') is not None, 'env_keys': sorted(os.environ)}))"], env=env)
    inside = _json_last_line(probe)
    out["inside"] = inside if isinstance(inside, dict) else {"error": {k: probe.get(k) for k in ("rc", "out")}}
    inv = _sh([VENV_PY, "-c", "import json, importlib.metadata as m; print(json.dumps({d.metadata['Name']: "
               "d.version for d in m.distributions()}))"], env=env)
    venv = _json_last_line(inv)
    venv = venv if isinstance(venv, dict) else {}
    # an unreadable list is named, not hidden behind 14 versions "None, not ..."
    out["venv_listing_error"] = None if venv else {k: inv.get(k) for k in ("rc", "out")}
    with open(os.path.join(CODE, "nvidia_tool_inventory.json")) as f:
        sbom = json.load(f)["pypi"]

    def norm(n):  # PEP 503, as nvidia_tool_inventory.json
        return re.sub(r"[-_.]+", "-", n).lower()
    sb = {norm(k): v for k, v in sbom.items()}
    vv = {norm(k): v for k, v in venv.items()}
    out["venv_packages"] = len(vv)
    out["not_in_inventory"] = sorted("%s %s" % (k, v) for k, v in vv.items() if v not in sb.get(k, []))
    out["expected_versions_differ"] = sorted("%s: %s, not %s" % (k, vv.get(norm(k)), v)
                                             for k, v in s["tool"]["versions_expected"].items()
                                             if vv.get(norm(k)) != v)
    out["file_md5_differ"] = sorted(p for p, want in s["tool"]["file_md5"].items()
                                    if not os.path.exists(p) or core.md5_file(p) != want)
    out["nemo_run_link"] = os.path.realpath("/nemo_run/code/nemo_skills")
    out["curl"] = shutil.which("curl", path=env["PATH"])
    out["git"] = shutil.which("git", path=env["PATH"])  # NeMo Skills calls git at its start
    try:  # NVIDIA runs its container with --shm-size=100g; recorded, no use by the tool found
        fs = os.statvfs("/dev/shm")
        out["dev_shm_gib"] = round(fs.f_blocks * fs.f_frsize / 2 ** 30, 1)
    except OSError:
        out["dev_shm_gib"] = None
    # LC_CTYPE: Python itself sets it when the locale is C (PEP 538), in NVIDIA's container as here
    seen = [k for k in out["inside"].get("env_keys") or [] if k != "LC_CTYPE"]
    out["env_seen_inside_is_ours"] = seen == sorted(env)
    out["ok"] = (not out["env_differences"] and out["env_seen_inside_is_ours"] and bool(venv)
                 and not out["not_in_inventory"]
                 and not out["expected_versions_differ"] and not out["file_md5_differ"] and out["curl"] is not None
                 and out["git"] is not None and out["nemo_run_link"] == DATASETS_PKG.rsplit("/dataset", 1)[0]
                 and out["inside"].get("python") == VENV_PY and out["inside"].get("prefix") == "/opt/venv"
                 and out["inside"].get("vllm_importable") is False)
    if stage == "stage0":
        out["litellm_test"] = litellm_test(env)
        out["ok"] = out["ok"] and out["litellm_test"]["ok"]
    return out


def litellm_test(env):
    """A test of litellm (verifier_q116/q116_client.py, md5 0b35e9ea6351dd7dcda28990f702af1b, and its fake
    server q116_fake_server.py, md5 da131d56bb3511d7b350198ffba9ea7a), run with
    the copied /opt/venv: the httpx client's lifetime cut to 3 s, 48 requests over two expiries, a server answering
    in 15 s; 48 of 48 must succeed (litellm 1.81.13 does not close an evicted client)."""
    d = os.path.join(core.ROOT, "q116")
    os.makedirs(d, exist_ok=True)
    srv = subprocess.Popen([VENV_PY, "-I", "-B", CODE + "/verifier_q116/q116_fake_server.py", "18999", "15",
                            d + "/server.log"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
                           start_new_session=True)
    try:
        time.sleep(3)
        r = _sh([VENV_PY, "-I", "-B", CODE + "/verifier_q116/q116_client.py", "18999", "3", d + "/client.json"],
                env=env, timeout=180)
        res = json.load(open(d + "/client.json")) if os.path.exists(d + "/client.json") else {}
    finally:
        try:
            os.killpg(srv.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    out = {k: res.get(k) for k in ("n_requests", "n_ok", "n_err", "shared_session_closed_at_end", "ttl_s")}
    out["rc"] = r["rc"]
    out["ok"] = res.get("n_requests") == 48 and res.get("n_ok") == 48 and res.get("n_err") == 0
    return out


# the dataset cache ---------------------------------------------------------------------------------------------------
def _revisions(tree_root):
    """The revision folders of a cached dataset: datasets/<name>/<config>/0.0.0/<revision>/ for every config."""
    revs = set()
    if os.path.isdir(tree_root):
        for config in os.listdir(tree_root):
            vdir = os.path.join(tree_root, config, "0.0.0")
            if os.path.isdir(vdir):
                revs.update(os.listdir(vdir))
    return sorted(revs)


def put_on_volume(run, src, dst):
    """A folder put on the volume whole (core.put_folder: under a temporary name, then renamed), then committed,
    under the run's lock."""
    with run.lock:
        core.put_folder(src, dst)
        RESULTS.commit()


def restore_from_volume(run, sources):
    """The volume read again, then each {launch: folder on the volume} put back into the empty output folder of that
    launch (core.restore_outputs), under the run's lock: no copy of the copy thread is open meanwhile.
    Returns {launch: the restore's record}; a folder missing on the volume is left out."""
    with run.lock:
        RESULTS.reload()
        return {n: core.restore_outputs(src, os.path.join(core.OUT_ROOT, n))
                for n, src in sources.items() if os.path.isdir(src)}


def datasets_cache(run, stage):
    """Copy the dataset cache from the volume to the local disk (HF_HOME of the tool), check it; at stage 0, download
    MMLU-Pro at its frozen revision first if the volume does not hold it yet (no token: a public dataset)."""
    s = run.s
    d = s["datasets"]
    vol_cache = d["cache_volume_dir"]
    out = {}
    mm = d["mmlu_pro"]
    if stage == "stage0" and not os.path.isdir(os.path.join(vol_cache, mm["dir"])):
        dl = core.ROOT + "/hf_download"
        env = dict(core.tool_env(s, "mmlu_pro", dl, "/tmp/unused"), HF_HUB_OFFLINE="0", HF_DATASETS_OFFLINE="0")
        os.makedirs(env["NEMORUN_HOME"], exist_ok=True)
        code = ("import json; from datasets import load_dataset; d = load_dataset(%r, revision=%r); "
                "print(json.dumps({k: len(v) for k, v in d.items()}))" % (mm["repo"], mm["revision"]))
        out["mmlu_pro_download"] = _sh([VENV_PY, "-c", code], env=env, timeout=1800)
        src = os.path.join(dl, mm["dir"])
        if _revisions(src) == [mm["revision"]]:
            put_on_volume(run, src, os.path.join(vol_cache, mm["dir"]))
        out["mmlu_pro_downloaded_revisions"] = _revisions(src)
    if os.path.exists(HF_LOCAL):
        shutil.rmtree(HF_LOCAL)
    with run.lock:  # read from the volume: no commit or reload of the copy thread meanwhile
        for name in ("gpqa", "mmlu_pro"):
            src = os.path.join(vol_cache, d[name]["dir"])
            dst = os.path.join(HF_LOCAL, d[name]["dir"])
            if os.path.isdir(src):
                shutil.copytree(src, dst)
    for name in ("gpqa", "mmlu_pro"):
        dst = os.path.join(HF_LOCAL, d[name]["dir"])
        md5 = {os.path.join(d[name]["dir"], k): v for k, v in core.md5_tree(dst).items()} if os.path.isdir(dst) \
            else {}
        out[name] = {"md5": md5, "revisions": _revisions(dst), "files": len(md5)}
    out["ifbench"] = {"md5": core.md5_file(d["ifbench"]["file"]) if os.path.exists(d["ifbench"]["file"]) else None}
    env = tool_env(s, "mmlu_pro")
    code = ("import json; from datasets import load_dataset; print(json.dumps({"
            "'mmlu_pro_test': len(load_dataset(%r)['test']), "
            "'gpqa_diamond': len(load_dataset('Idavidrein/gpqa', 'gpqa_diamond')['train']), "
            "'gpqa_main': len(load_dataset('Idavidrein/gpqa', 'gpqa_main')['train']), "
            "'gpqa_extended': len(load_dataset('Idavidrein/gpqa', 'gpqa_extended')['train'])}))" % mm["repo"])
    r = _sh([VENV_PY, "-c", code], env=env, timeout=900)
    rows = _json_last_line(r)  # the standard output only: datasets writes its offline warnings on the error stream
    out["offline_rows"] = rows if rows is not None else {"error": r.get("rc")}
    want_rows = {"mmlu_pro_test": mm["rows"]["test"], "gpqa_diamond": d["gpqa"]["rows"]["diamond"],
                 "gpqa_main": d["gpqa"]["rows"]["main"], "gpqa_extended": d["gpqa"]["rows"]["extended"]}
    problems = []
    if out["offline_rows"] != want_rows:
        problems.append("offline rows differ")
    for name in ("gpqa", "mmlu_pro"):
        if out[name]["revisions"] != [d[name]["revision"]]:
            problems.append("%s revision folders %s" % (name, out[name]["revisions"]))
        if d[name].get("md5") is not None and out[name]["md5"] != d[name]["md5"]:
            problems.append("%s md5 differ" % name)
        if d[name].get("md5") is None and stage != "stage0":
            problems.append("%s md5 not frozen" % name)
    if out["ifbench"]["md5"] != d["ifbench"]["md5"]:
        problems.append("ifbench file md5 differs")
    out["problems"] = problems
    out["ok"] = not problems
    return out


def prepared_files(s):
    out = {}
    for rel in s["datasets"]["prepared"]:
        p = os.path.join(DATASETS_PKG, rel)
        out[rel] = {"lines": core.count_lines(p), "md5": core.md5_file(p)} if os.path.exists(p) else {}
    return out


def prepare_datasets(run, stage):
    """NVIDIA's own preparation of the three test files (what each launch runs first), once before the launches, to
    check them and to draw MMLU-Pro's second sample from them; then the second sample's input file."""
    s = run.s
    env = tool_env(s, "mmlu_pro")
    r = _sh("cd /nemo_run/code && ns prepare_data mmlu-pro gpqa ifbench", env=env, timeout=1200,
            log=os.path.join(RUN_LOCAL, "prepare_data.log"))
    out = {"rc": r["rc"], "prepared": prepared_files(s)}
    problems = []
    for rel, want in s["datasets"]["prepared"].items():
        got = out["prepared"].get(rel) or {}
        if got.get("lines") != want["lines"]:
            problems.append("%s: %s lines" % (rel, got.get("lines")))
        if want.get("md5") is not None and got.get("md5") != want["md5"]:
            problems.append("%s md5 differs" % rel)
        if want.get("md5") is None and stage != "stage0":
            problems.append("%s md5 not frozen" % rel)
    sd = s["seed1"]
    indices = verdicts.draw_second_sample(s["datasets"]["prepared"]["mmlu-pro/test.jsonl"]["lines"],
                                          sd["questions"], sd["draw_seed"])
    try:
        md5, n = core.write_second_sample(os.path.join(DATASETS_PKG, "mmlu-pro/test.jsonl"), indices, sd["input_file"])
        out["seed1"] = {"draw_seed": sd["draw_seed"], "input_md5": md5, "test_lines": n,
                        "indices_md5": hashlib.md5(json.dumps(indices).encode()).hexdigest()}
    except (OSError, ValueError, IndexError) as e:
        problems.append("second sample: %s" % str(e)[:200])
    out["problems"] = problems
    out["ok"] = r["rc"] == 0 and not problems
    return out


def config_report(s):
    """Our four settings files against the files of NVIDIA's launcher 0.2.6 (its own dry run): every difference
    listed."""
    import yaml
    out = {}
    for name, spec in s["tool"]["launches"].items():
        with open(os.path.join(CODE, spec["config"])) as f:
            ours = yaml.safe_load(f)
        with open(os.path.join(CODE, spec["nvidia_config"])) as f:
            theirs = yaml.safe_load(f)
        out[name] = [list(x) for x in core.config_differences(theirs, ours)]
    return out


# one pass of the tool ------------------------------------------------------------------------------------------------
TOOL_CMD = ["/opt/venv/bin/nemo-evaluator", "run_eval", "--run_config"]  # then the launch's config_ef.yaml


def run_pass(run, name, launch_names, changes, trial, limit, server_kind, poll_s=5):
    """The tool's launches of one pass: the second sample first, the others once its preparation has ended; waits
    for all, or the deadline, or, at the measure only, the first launch that ends in error (the pass fails then
    anyway; stage 0 and the dry run go on, to show every problem); then
    the record, with the requests the tool sent again counted on the server's side (an internal check)."""
    s = run.s
    expected = {}
    for n in launch_names:
        spec = s["tool"]["launches"][n]
        q = min(spec["questions"], limit) if limit else spec["questions"]
        expected[n] = q * len(spec["seeds"])
    port = s["server"]["port"]
    finished0 = core.metric_total(_metrics_text(port), "vllm:request_success_total")
    answers0 = core.answer_lines(core.OUT_ROOT, launch_names)
    run.active_pass = {"name": name, "launches": list(launch_names), "expected": expected, "t0": time.time(),
                       "finished_at_start": finished0, "answers_at_start": answers0}
    record = {"kind": name, "trial": trial, "limit_samples": limit, "launches": {}, "start": _now(),
              "server": {"kind": server_kind, "log": "../server.log", "cvt_rs_dir": "../triton_cvt_rs"},
              "config_changes": {}}
    for n in launch_names:
        for root in (os.path.join(core.OUT_ROOT, n), os.path.join(core.WORK_ROOT, n)):
            if os.path.exists(root) and os.listdir(root) and not changes.get("_keep_out", False):
                raise RuntimeError("folder %s is not empty before pass %s" % (root, name))
        os.makedirs(os.path.join(core.WORK_ROOT, n, "relay_logs"), exist_ok=True)
        frozen = os.path.join(CODE, s["tool"]["launches"][n]["config"])
        target = os.path.join(core.WORK_ROOT, n, "config_ef.yaml")
        ch = dict(changes.get("all", {}), **changes.get(n, {}))
        if ch:
            record["config_changes"][n] = core.stage_config(frozen, ch, target)
        else:
            shutil.copyfile(frozen, target)
            record["config_changes"][n] = []
    launches = {}

    def make(n):
        env = tool_env(s, n, os.path.join(core.WORK_ROOT, n, "relay_logs"))
        return core.Launch(n, TOOL_CMD + [os.path.join(core.WORK_ROOT, n, "config_ef.yaml")], env,
                           os.path.join(core.WORK_ROOT, n))

    try:
        first = [n for n in launch_names if n == "mmlu_pro_seed1"]
        if first:
            # the waits at the start (the relay port, the gate) end 120 s before the deadline, itself 300 s before
            # Modal's timeout: the loop below then stops the pass and the record is written
            launches[first[0]] = make(first[0]).start(port_limit_s=run.left() - 120)
            gate = core.wait_prepare_done(launches[first[0]],
                                          max(0, min(s["tool"]["prepare_gate_timeout_s"], run.left() - 120)))
            record["seed1_prepare_done_s"] = round(time.time() - launches[first[0]].t0)
            if not gate:
                raise RuntimeError("the second-sample launch did not end its data preparation in time")
        for n in launch_names:
            if n not in launches:
                launches[n] = make(n).start(port_limit_s=run.left() - 120)
        # every launch polled at each turn: any() would stop at the first one still running, and a launch behind it
        # that had ended in error would keep rc None, unseen by the guard below
        while [n for n, l in launches.items() if l.poll() is None]:
            if run.left() < 60:
                record["stopped_by_deadline"] = _now()
                break
            failed = sorted(n for n, l in launches.items() if l.rc is not None and l.rc != 0)
            if failed and not trial:  # the measure: a launch ended in error, so the pass already fails
                record["stopped_by_failed_launch"] = {"at": _now(), "launches": failed,
                                                      "rc": {n: launches[n].rc for n in failed}}
                break
            time.sleep(poll_s)
    finally:
        for l in launches.values():
            l.stop()
        record["end"] = _now()
        record["launches"] = {n: {"rc": l.rc, "seconds": round((l.t1 or time.time()) - l.t0) if l.t0 else None,
                                  "left_alive": l.left_alive, "port_wait_s": l.port_wait_s}
                               for n, l in launches.items()}
        record["server_requests"] = core.requests_sent_again(
            finished0, core.metric_total(_metrics_text(port), "vllm:request_success_total"),
            answers0, core.answer_lines(core.OUT_ROOT, launch_names))
        record["mean_requests_running"] = mean_running(run.active_pass["t0"], time.time())
        run.summary["steps"].setdefault("passes", {})[name] = record
    return record, launches


def finish_pass(run, name, record, datasets_record, seed1_record):
    """After the launches: the prepared files again, the pass folder assembled locally, the rule, the copy."""
    s = run.s
    record["datasets"] = {"gpqa": datasets_record["gpqa"], "mmlu_pro": datasets_record["mmlu_pro"],
                          "ifbench": datasets_record["ifbench"],
                          "prepared": datasets_record["prepared"],
                          "prepared_again_same": prepared_files(s) == datasets_record["prepared"]}
    local = os.path.join(RUN_LOCAL, name)
    for n in run.active_pass["launches"]:
        core.copy_tree(os.path.join(core.OUT_ROOT, n), os.path.join(local, "launches", n, "out"))
        core.copy_tree(os.path.join(core.WORK_ROOT, n), os.path.join(local, "launches", n))
    record["seed1"] = dict(seed1_record or {})
    if "mmlu_pro_seed1" in run.active_pass["launches"]:
        record["seed1"]["input_used"] = second_sample_used(
            os.path.join(local, "launches", "mmlu_pro_seed1", "out", "eval-results", "mmlu-pro", "output.jsonl"),
            s["seed1"]["input_file"])
    core.write_json(os.path.join(local, "pass.json"), record)
    run.save()
    try:
        result = verdicts.rule(local, s) if set(run.active_pass["launches"]) == set(core.LAUNCHES) else None
    except Exception:  # noqa: BLE001  a reading failure is a failed pass, kept with its traceback
        result = {"valid": False, "error": traceback.format_exc()[-2000:]}
    if result is not None:
        core.write_json(os.path.join(local, "verdict.json"), result)
        run.summary["steps"]["passes"][name]["verdict"] = {k: result.get(k) for k in (
            "valid", "failed_checks", "reading_errors", "next_step", "reproduced_count", "trial")}
    run.active_pass = None
    run.save()
    return result


def second_sample_used(output_jsonl, input_jsonl):
    """True if the second-sample launch answered the lines of our input file, in order (the questions compared by
    their hash only); None when its output is missing."""
    if not os.path.exists(output_jsonl) or not os.path.exists(input_jsonl):
        return None
    with open(input_jsonl) as f:
        want = [verdicts.question_key(json.loads(line), "mmlu_pro") for line in f]
    with open(output_jsonl) as f:
        got = [verdicts.question_key(json.loads(line), "mmlu_pro") for line in f]
    return len(got) <= len(want) and got == want[:len(got)] and bool(got)


def move_aside(names, tag):
    """Move the output and work folders of these launches out of the way (the next pass starts empty)."""
    for n in names:
        for root in (core.OUT_ROOT, core.WORK_ROOT):
            p = os.path.join(root, n)
            if os.path.exists(p):
                dst = os.path.join(core.ROOT, "done", tag, os.path.basename(root), n)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                os.rename(p, dst)


SAMPLES = {"path": None}


def sampler(port, path, stop, every_s=2.0):
    """The server's kept counters every few seconds (bench/modal_bench.py's _sampler), one JSON line each."""
    SAMPLES["path"] = path
    with open(path, "a") as out:
        while not stop.is_set():
            t = time.time()
            text = _metrics_text(port)
            lines = [l for l in text.splitlines() if l.startswith(METRICS_KEPT)]
            out.write(json.dumps({"t": t, "lines": lines} if lines else {"t": t, "error": "unreadable"}) + "\n")
            out.flush()
            stop.wait(every_s)


def mean_running(t0, t1):
    """Mean of vllm:num_requests_running over [t0, t1] in the counter samples (the scope sentence's {n})."""
    path = SAMPLES["path"]
    if not path or not os.path.exists(path):
        return None
    vals = []
    with open(path) as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if t0 <= r.get("t", 0) <= t1 and "lines" in r:
                v = core.metric_total("\n".join(r["lines"]), "vllm:num_requests_running")
                if v is not None:
                    vals.append(v)
    return round(sum(vals) / len(vals), 1) if vals else None


# the server (E1) -----------------------------------------------------------------------------------------------------
class Server:
    def __init__(self, cmd, env, log_path):
        self.log = open(log_path, "w")
        self.log_path = log_path
        self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT, env=env, start_new_session=True)

    def alive(self):
        return self.proc.poll() is None

    def wait_ready(self, port, deadline):
        while time.time() < deadline:
            if not self.alive():
                return False
            try:
                with urllib.request.urlopen("http://127.0.0.1:%d/health" % port, timeout=5) as r:
                    if r.status == 200:
                        return True
            except OSError:
                pass
            time.sleep(3)
        return False

    def stop(self):
        for sig, wait in ((signal.SIGTERM, 120), (signal.SIGKILL, 30)):
            try:
                os.killpg(self.proc.pid, sig)
            except (ProcessLookupError, PermissionError):
                pass
            try:
                self.proc.wait(timeout=wait)
                break
            except subprocess.TimeoutExpired:
                continue
        for sig in (signal.SIGKILL,):  # the whole group, engine processes included
            try:
                os.killpg(self.proc.pid, sig)
            except (ProcessLookupError, PermissionError):
                pass
        self.log.close()


def start_vllm(run):
    s = run.s
    env = dict(os.environ, **s["server"]["env"])
    cmd = ["vllm", "serve", s["model"]["dir"]] + s["server"]["args"]
    srv = Server(cmd, env, os.path.join(RUN_LOCAL, "server.log"))
    ready = srv.wait_ready(s["server"]["port"], time.time() + min(s["server"]["ready_s"], max(60, run.left() - 600)))
    return srv, ready


def kernels_as_expected(found, want):
    """The kernels vLLM chose (kernels.read) are those of 21/11: every MoE backend the expected one, the NVFP4 GEMM
    kernel among those found, no slow fallback."""
    return bool(found["slow_fallback"] is False and found["moe_backends"]
                and all(m == want["moe"] for m in found["moe_backends"]) and want["nvfp4_gemm"] in found["nvfp4_gemm"])


def e1_failures(out, s, cvt_rs_files, strict_kernels):
    """E1's stops, from what e1_checks read: the server's options differ from the expected ones, fewer right answers
    to the five questions than the settings ask, the request with
    thinking failed, no kernel with stochastic rounding in triton's cache, and, when strict_kernels (the dry run), the
    MoE or NVFP4 kernel not that of 21/11 or a slow fallback. In a function of its own, without a server, so that the
    PC tests it."""
    failures = []
    if out["args_differences"]:
        failures.append("server options differ from the expected ones")
    if out["five_questions_right"] < s["server"]["five_questions_min_right"]:
        failures.append("fewer than %d right answers to the five questions" % s["server"]["five_questions_min_right"])
    if not out["thinking_ok"]:
        failures.append("the request with thinking did not give a separate thinking and a non-empty answer")
    if not cvt_rs_files:
        failures.append("no kernel with stochastic rounding (%s) in triton's cache" % s["server"]["cvt_rs_pattern"])
    if strict_kernels and not out["kernels_as_on_21_11"]:
        failures.append("MoE or NVFP4 kernel differs from 21/11, or a slow fallback")
    return failures


def e1_checks(run, srv, strict_kernels):
    """E1: the options line, the KV pages, the kernels, five simple questions (at
    least 3 right), one request with thinking, the kernel compiled with stochastic rounding in triton's cache."""
    s = run.s
    port = s["server"]["port"]
    with open(srv.log_path, errors="replace") as f:
        text = f.read()
    out = core.server_start_lines(text)
    out["args_differences"] = core.args_differences(out["non_default_args"], s["server"]["expected_non_default_args"])
    found = kernels.read(text.splitlines())
    out["kernels"] = {k: found[k] for k in ("moe_backends", "nvfp4_gemm", "slow_fallback")}
    want = s["server"]["kernels_expected"]
    out["kernels_as_on_21_11"] = kernels_as_expected(found, want)
    right = 0
    for q, expect in QUESTIONS:
        try:
            r = _http_json("http://127.0.0.1:%d/v1/chat/completions" % port, {
                "model": s["server"]["served_model_name"], "messages": [{"role": "user", "content": q}],
                "temperature": 0, "max_tokens": 64, "chat_template_kwargs": {"enable_thinking": False}}, timeout=120)
            content = r["choices"][0]["message"].get("content") or ""
            right += re.search(r"(?<!\w)" + re.escape(expect) + r"(?!\w)", content, re.IGNORECASE) is not None
        except Exception:  # noqa: BLE001
            pass
    out["five_questions_right"] = right
    try:
        r = _http_json("http://127.0.0.1:%d/v1/chat/completions" % port, {
            "model": s["server"]["served_model_name"], "messages": [{"role": "user", "content": THINKING_QUESTION}],
            "temperature": 0, "max_tokens": 8192, "chat_template_kwargs": {"enable_thinking": True}}, timeout=600)
        msg = r["choices"][0]["message"]
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
        out["thinking_request"] = {"content_chars": len(content), "reasoning_chars": len(reasoning),
                                   "think_end_in_content": "</think>" in content, "content_start": content[:120],
                                   "finish_reason": r["choices"][0].get("finish_reason")}
        out["thinking_ok"] = bool(content.strip()) and "</think>" not in content and bool(reasoning.strip())
    except Exception as e:  # noqa: BLE001
        out["thinking_request"] = {"error": str(e)[:300]}
        out["thinking_ok"] = False
    roots = [os.environ.get("TRITON_CACHE_DIR"), "/root/.triton", "/root/.cache"]
    hits = core.find_pattern_files(roots, s["server"]["cvt_rs_pattern"])
    kdir = os.path.join(RUN_LOCAL, "triton_cvt_rs")
    os.makedirs(kdir, exist_ok=True)
    for i, p in enumerate(hits[:20]):
        shutil.copyfile(p, os.path.join(kdir, "%02d_%s" % (i, os.path.basename(p))))
    out["cvt_rs_files"] = len(hits)
    out["failures"] = e1_failures(out, s, len(hits), strict_kernels)
    return out


def wait_server_empty(port, timeout_s):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        text = _metrics_text(port)
        running = core.metric_total(text, "vllm:num_requests_running")
        waiting = core.metric_total(text, "vllm:num_requests_waiting")
        if running == 0 and (waiting or 0) == 0:
            return round(time.time() - t0, 1)
        time.sleep(2)
    return None


def probe_s_run(run, seconds, url):
    """Probe S (probe_s.py) as a subprocess: prompts drawn from NVIDIA's prepared MMLU-Pro file with the written
    seed, then the run; its result in probe_s/."""
    p = run.s["probe_s"]
    d = os.path.join(RUN_LOCAL, "probe_s")
    os.makedirs(d, exist_ok=True)
    prompts = os.path.join(core.ROOT, "probe_s_prompts.jsonl")  # questions: kept on the local disk only
    r1 = _sh(["python3", CODE + "/probe_s.py", "prompts", "--test", os.path.join(DATASETS_PKG, "mmlu-pro/test.jsonl"),
              "--n", str(p["questions"]), "--seed", str(p["draw_seed"]), "--out", prompts], timeout=300)
    r2 = _sh(["python3", CODE + "/probe_s.py", "run", "--url", url, "--prompts", prompts, "--seconds", str(seconds),
              "--concurrency", str(p["concurrency"]), "--max-tokens", str(p["max_tokens"]),
              "--temperature", str(p["temperature"]), "--top-p", str(p["top_p"]),
              "--empty-timeout-s", str(p["empty_timeout_s"]), "--out", d + "/result.json",
              "--samples-out", d + "/samples.jsonl"], timeout=seconds + p["empty_timeout_s"] + 300,
             log=d + "/client.log")
    res = json.load(open(d + "/result.json")) if os.path.exists(d + "/result.json") else {}
    keep = ("elapsed_s", "ended_on_time", "sent", "finished", "finished_tokens", "errors", "cancelled",
            "finished_tokens_per_s", "server_generation_tokens_per_s", "server_running_mean", "server_running_max",
            "server_empty", "server_empty_after_close_s")
    out = {"prompts_rc": r1["rc"], "rc": r2["rc"], **{k: res.get(k) for k in keep}}
    ref = p["reference_21_11_finished_tokens_per_s"]
    if res.get("finished_tokens_per_s"):
        out["ratio_to_21_11_estimate"] = round(res["finished_tokens_per_s"] / ref, 3)
    out["ok"] = r2["rc"] == 0 and bool(res.get("sent")) and bool(res.get("ended_on_time"))
    return out


# the stages ----------------------------------------------------------------------------------------------------------
def stage0(run):
    s = run.s
    st = run.summary["steps"]
    sp = s["stages"]["stage0"]
    st["model"] = model_checks(s)
    st["tool"] = tool_checks(run, "stage0")
    st["configs_against_nvidia"] = config_report(s)
    st["datasets"] = datasets_cache(run, "stage0")
    st["prepare"] = prepare_datasets(run, "stage0")
    run.save()
    # stage 0 costs little: a failed check of the tool is recorded and the stage goes on, to show every problem at
    # once; without the datasets or their preparation the tool cannot run, so it stops there
    if not (st["datasets"]["ok"] and st["prepare"]["ok"]):
        st["stopped"] = "the datasets or their preparation failed: the tool cannot run"
        return
    ds = dict(st["datasets"], prepared=st["prepare"]["prepared"])
    log = os.path.join(RUN_LOCAL, "fake_requests.jsonl")
    fake = Server(["python3", CODE + "/fake_chat_server.py", "--port", str(s["server"]["port"]), "--log", log,
                   "--delay-s", str(sp["fake"]["delay_s"]), "--itl-ms", str(sp["fake"]["itl_ms"])],
                  dict(os.environ), os.path.join(RUN_LOCAL, "fake_server.log"))
    try:
        if not fake.wait_ready(s["server"]["port"], time.time() + 60):
            st["stopped"] = "the fake server did not start"
            return
        t_pass = time.time()
        record, _ = run_pass(run, "stage0_fake", core.LAUNCHES, {"all": {"config.params.limit_samples":
                                                                         sp["limit_samples"]}},
                             True, sp["limit_samples"], "fake")
        result = finish_pass(run, "stage0_fake", record, ds, st["prepare"].get("seed1"))
        st["fake_requests"] = fake_request_report(log, t_pass, time.time(), s)
        # the dry run's check of the relay's log, made here already, without a GPU
        st["relay_requests"] = relay_requests(os.path.join(RUN_LOCAL, "stage0_fake"), s)
        st["relay_settings_ok"] = relay_settings_ok(st["relay_requests"], s, sp["expected_request_settings"]["tokens"])
        st["requests_sent_again"] = record.get("server_requests")  # 0 expected against the fake server
        st["stage0_fake_ok"] = stage0_fake_ok(result, st["fake_requests"], st["relay_settings_ok"],
                                              st["requests_sent_again"])
        run.save()
        t_probe = time.time()
        st["probe_s"] = probe_s_run(run, sp["probe_s_seconds"], "http://127.0.0.1:%d" % s["server"]["port"])
        st["probe_s"]["fake_requests"] = probe_request_report(log, t_probe, s)
        st["probe_s"]["ok"] = st["probe_s"]["ok"] and st["probe_s"]["fake_requests"]["ok"]
        run.save()
    finally:
        fake.stop()
    move_aside(core.LAUNCHES, "stage0_fake")
    st["resume_test"] = resume_test(run, log, ds, st["prepare"].get("seed1"))
    st["ok"] = bool(st["model"]["ok"] and st["tool"]["ok"] and st.get("stage0_fake_ok") and st["probe_s"]["ok"]
                    and st["resume_test"].get("ok"))
    run.save()


def _requests(log, t0, t1=None):
    rows = []
    with open(log) as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("t", 0) >= t0 and (t1 is None or r["t"] <= t1):
                rows.append(r)
    return rows


def fake_request_report(log, t0, t1, s):
    """What the fake server received during stage 0's pass: every chat request with the expected settings
    (temperature 1.0, top_p 0.95, 131,072 tokens, thinking on, skip_special_tokens false, no system message), and
    the seeds per kind of question (ten choices: MMLU-Pro seed 0 and its second sample seed 1; four: GPQA seeds 0 to
    7; other: IFBench seeds 0 to 7), 2 questions each."""
    rows = [r for r in _requests(log, t0, t1) if r.get("method") == "POST"]
    want = dict(s["stages"]["stage0"]["expected_request_settings"])
    tokens = want.pop("tokens")  # litellm may send max_completion_tokens or max_tokens: vLLM reads both
    bad = [r for r in rows if any(r.get(k) != v for k, v in want.items()) or r.get("roles") != ["user"]
           or (r.get("max_completion_tokens") or r.get("max_tokens")) != tokens]
    seeds = {}
    for r in rows:
        kind = r.get("kind")
        seeds.setdefault(kind, {}).setdefault(str(r.get("seed")), 0)
        seeds[kind][str(r.get("seed"))] += 1
    limit = s["stages"]["stage0"]["limit_samples"]
    expected = {"ten": {"0": limit, "1": limit}, "four": {str(i): limit for i in range(8)},
                "other": {str(i): limit for i in range(8)}}
    # which name of the token limit litellm sent (the relay's check reads max_completion_tokens)
    token_keys = sorted({k for r in rows for k in ("max_completion_tokens", "max_tokens") if r.get(k) is not None})
    return {"chat_requests": len(rows), "with_other_settings": len(bad), "seeds_per_kind": seeds,
            "token_keys": token_keys, "ok": not bad and seeds == expected}


def probe_request_report(log, t0, s):
    """Probe S against the fake server: its requests carry the regime of 21/11."""
    p = s["probe_s"]
    rows = [r for r in _requests(log, t0) if r.get("method") == "POST"]
    bad = [r for r in rows if r.get("max_tokens") != p["max_tokens"] or r.get("temperature") != p["temperature"]
           or r.get("top_p") != p["top_p"] or r.get("chat_template_kwargs") != {"enable_thinking": True}]
    return {"requests": len(rows), "with_other_settings": len(bad),
            "cancelled": sum(r.get("outcome") == "cancelled" for r in rows), "ok": bool(rows) and not bad}


def resume_test(run, log, ds, seed1):
    """Stage 0's resume of a half-done seed: GPQA (8 repeats) and MMLU-Pro, 10 questions each,
    one request at a time per seed, a fake server answering in 1 s; the tool stopped once every seed has 3 answers
    or more; the folders copied to the volume as the 5-minute copy; the last line of one -async file cut in the
    copy; put back into empty folders (core.restore_outputs, as a resume passage); the tool run again: the fake
    server must receive exactly the missing questions, and the rule reads the whole."""
    s = run.s
    rt = s["stages"]["stage0"]["resume_test"]
    names = ("gpqa", "mmlu_pro")
    changes = {"all": {"config.params.limit_samples": rt["limit_samples"]},
               "gpqa": {"config.params.parallelism": rt["parallelism"]["gpqa"]},
               "mmlu_pro": {"config.params.parallelism": rt["parallelism"]["mmlu_pro"]}}
    out = {}
    fake = Server(["python3", CODE + "/fake_chat_server.py", "--port", str(s["server"]["port"]), "--log", log,
                   "--delay-s", str(rt["fake_delay_s"])], dict(os.environ), os.path.join(RUN_LOCAL, "fake_resume.log"))
    try:
        if not fake.wait_ready(s["server"]["port"], time.time() + 60):
            return {"ok": False, "why": "the fake server did not start"}
        expected = {n: rt["limit_samples"] * len(s["tool"]["launches"][n]["seeds"]) for n in names}
        run.active_pass = {"name": "stage0_resume_cut", "launches": list(names), "expected": expected,
                           "t0": time.time()}
        launches = {}
        for n in names:
            os.makedirs(os.path.join(core.WORK_ROOT, n, "relay_logs"), exist_ok=True)
            core.stage_config(os.path.join(CODE, s["tool"]["launches"][n]["config"]), dict(changes["all"],
                              **changes[n]), os.path.join(core.WORK_ROOT, n, "config_ef.yaml"))
            env = tool_env(s, n, os.path.join(core.WORK_ROOT, n, "relay_logs"))
            launches[n] = core.Launch(n, TOOL_CMD + [os.path.join(core.WORK_ROOT, n, "config_ef.yaml")], env,
                                      os.path.join(core.WORK_ROOT, n)).start(port_limit_s=run.left() - 120)
        t0 = time.time()
        # this test's waits (each launch's relay port above, the wait for the cut below) end 120 s before the deadline,
        # as run_pass's: stage 0 starts it even after a pass stopped by the deadline; its relaunch, a run_pass, stops
        # 60 s before the deadline
        cut_wait_s = max(0, min(rt["stop_wait_s"], run.left() - 120))
        n_files = sum(len(s["tool"]["launches"][n]["seeds"]) for n in names)  # one -async file per seed
        cut_lines, stopped, cut_at = {}, set(), {}
        while time.time() - t0 < cut_wait_s and len(stopped) < len(names):
            for n in names:  # each launch stopped as soon as each of its seeds has its first answers (they may
                if n in stopped:  # start at different times: MMLU-Pro's preparation is the longest)
                    continue
                lines = async_lines([n], s)
                if len(lines) == len(s["tool"]["launches"][n]["seeds"]) and all(
                        v >= rt["stop_after_answers"] for v in lines.values()):
                    stop_sent = _now()
                    launches[n].stop()
                    cut_at[n] = {"stop_start": stop_sent, "stop_end": _now()}
                    cut_lines.update(async_lines([n], s))
                    stopped.add(n)
                elif launches[n].poll() is not None:
                    stopped.add(n)
            time.sleep(0.5)
        for l in launches.values():
            l.stop()
        out["cut_async_lines"] = {"%s/%s" % k: v for k, v in cut_lines.items()}
        # the test means something only if the tool was cut with every seed half done
        out["cut_complete"] = (len(out["cut_async_lines"]) == n_files and all(
            rt["stop_after_answers"] <= v < rt["limit_samples"] for v in out["cut_async_lines"].values()))
        out["cut_rc"] = {n: l.rc for n, l in launches.items()}
        # when each launch was cut (its stop's start and end: its relay's port closes in between), and its own wait
        # for its port: the relaunch's port_wait_s is read against them
        out["cut_at"] = cut_at
        out["cut_port_wait_s"] = {n: l.port_wait_s for n, l in launches.items()}
        out["cut_left_alive"] = {n: l.left_alive for n, l in launches.items()}
        cut, restored = cut_copy_and_restore(run, names, s)
        out["cut_file"] = cut
        out["restored"] = {n: {rel: v for rel, v in rec.items() if rel.endswith(".jsonl-async")
                               or rel.endswith(".jsonl")} for n, rec in restored.items()}
        kept = async_lines(names, s, keep_zero=True)
        missing = {n: expected[n] - sum(v for (ln, _), v in kept.items() if ln == n) for n in names}
        out["kept_answers"] = {"%s/%s" % k: v for k, v in kept.items()}
        out["missing_expected"] = missing
        t_relaunch = time.time()
        record, _ = run_pass(run, "stage0_resume_after", names, dict(changes, _keep_out=True), True,
                             rt["limit_samples"], "fake")
        rows = [r for r in _requests(log, t_relaunch) if r.get("method") == "POST"]
        got = {"gpqa": sum(r.get("kind") == "four" for r in rows), "mmlu_pro": sum(r.get("kind") == "ten" for r in rows)}
        out["received_after_relaunch"] = got
        out["relaunch_rc"] = {n: v["rc"] for n, v in record["launches"].items()}
        view = os.path.join(RUN_LOCAL, "stage0_resume_after")
        for n in names:
            core.copy_tree(os.path.join(core.OUT_ROOT, n), os.path.join(view, "launches", n, "out"))
            core.copy_tree(os.path.join(core.WORK_ROOT, n), os.path.join(view, "launches", n))
        reads = {}
        for n in names:
            spec = s["tool"]["launches"][n]
            try:
                data = verdicts.read_launch(view, n, spec["seeds"], set(s["rule"]["finish_reasons_ok"]))
                reads[n] = {"answers_per_seed": {str(k): len(v) for k, v in data["answers"].items()},
                            "missing_seeds": data["missing_seeds"], "async_left": data["async_left"]}
            except Exception as e:  # noqa: BLE001
                reads[n] = {"error": str(e)[:300]}
        out["read_after_relaunch"] = reads
        out["ok"] = (got == missing and cut.get("bytes_cut", 0) > 0 and out["cut_complete"]
                     and all(v["rc"] == 0 for v in record["launches"].values())
                     and all(r.get("answers_per_seed") == {str(sd): rt["limit_samples"]
                                                           for sd in s["tool"]["launches"][n]["seeds"]}
                             and not r.get("missing_seeds") and not r.get("async_left") for n, r in reads.items()))
        run.active_pass = None
        run.save()
        return out
    finally:
        fake.stop()


def cut_copy_and_restore(run, names, s):
    """The middle of stage 0's resume test, under the run's lock (the copy thread would otherwise
    copy the same files to the same folder of the volume under the same temporary names, or hold one open during the
    commit or the reload): the launches' output folders copied to the volume as the 5-minute copy, the last line of
    one -async file cut there, committed; the pass ended (the copy thread no longer copies it); the local folders
    moved aside; the volume read again, the copies put back into empty output folders. Returns (the cut,
    {launch: the restore's record})."""
    vol_copy = os.path.join(run.vol, "stage0_resume_cut")
    with run.lock:
        for n in names:  # the 5-minute copy
            core.copy_tree(os.path.join(core.OUT_ROOT, n), os.path.join(vol_copy, "launches", n, "out"))
        cut = cut_one_line(os.path.join(vol_copy, "launches"), names, s)
        RESULTS.commit()
        run.active_pass = None
        move_aside(names, "stage0_resume_cut")
        restored = restore_from_volume(run, {n: os.path.join(vol_copy, "launches", n, "out") for n in names})
    return cut, restored


def async_lines(names, s, keep_zero=False):
    """Lines in each -async file of the launches' output folders: {(launch, file): lines}; with keep_zero, the
    finished output files too (output.jsonl, output-rs<seed>.jsonl): every answer kept."""
    out = {}
    for n in names:
        d = os.path.join(core.OUT_ROOT, n, "eval-results", verdicts.BENCH_OF[n])
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            finished = f == "output.jsonl" or verdicts.OUTPUT_RS.match(f)
            if f.endswith(".jsonl-async") or (keep_zero and finished):
                out[(n, f)] = core.count_lines(os.path.join(d, f))
    return out


def cut_one_line(launches_root, names, s):
    """Cut the last line of the first -async file holding two lines or more, in the middle (a copy taken while the
    tool writes): the resume must remove it."""
    for n in names:
        d = os.path.join(launches_root, n, "out", "eval-results", verdicts.BENCH_OF[n])
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            p = os.path.join(d, f)
            if f.endswith(".jsonl-async") and core.count_lines(p) >= 2:
                with open(p, "rb") as fh:
                    data = fh.read()
                start = data.rstrip(b"\n").rfind(b"\n") + 1
                keep = start + (len(data) - start) // 2
                with open(p, "wb") as fh:
                    fh.write(data[:keep])
                return {"launch": n, "file": f, "bytes_cut": len(data) - keep}
    return {"bytes_cut": 0}


def dry_run(run):
    s = run.s
    st = run.summary["steps"]
    sp = s["stages"]["dry_run"]
    st["model"] = model_checks(s)
    st["tool"] = tool_checks(run, "dry_run")
    st["configs_against_nvidia"] = config_report(s)
    st["datasets"] = datasets_cache(run, "dry_run")
    st["prepare"] = prepare_datasets(run, "dry_run")
    run.save()
    if not (st["model"]["ok"] and st["tool"]["ok"] and st["datasets"]["ok"] and st["prepare"]["ok"]):
        st["stopped"] = "a start check failed (model, tool, datasets or preparation)"
        return
    ds = dict(st["datasets"], prepared=st["prepare"]["prepared"])
    stop_sampler = threading.Event()
    srv, ready = start_vllm(run)
    threading.Thread(target=sampler, args=(s["server"]["port"], os.path.join(RUN_LOCAL, "metrics_samples.jsonl"),
                                           stop_sampler), daemon=True).start()
    try:
        st["server_ready"] = ready
        if not ready:
            st["stopped"] = "E1: the server did not start"
            return
        st["e1"] = e1_checks(run, srv, strict_kernels=True)
        run.save()
        if st["e1"]["failures"]:
            st["stopped"] = "E1: " + "; ".join(st["e1"]["failures"])
            return
        st["probe_s"] = probe_s_run(run, sp["probe_s_seconds"], "http://127.0.0.1:%d" % s["server"]["port"])
        if not srv.wait_ready(s["server"]["port"], time.time() + 60):  # the process gone, or /health not answering
            st["stopped"] = "the server fell during probe S: a failed check"
            return
        st["probe_s"]["server_empty_wait_s"] = wait_server_empty(s["server"]["port"], s["probe_s"]["empty_timeout_s"])
        run.save()
        if st["probe_s"]["server_empty_wait_s"] is None:
            st["stopped"] = "the server still runs requests after probe S"
            return
        changes = {"all": {"config.params.limit_samples": sp["limit_samples"],
                           "config.params.max_new_tokens": sp["max_new_tokens"]}}
        record, _ = run_pass(run, "e2", core.LAUNCHES, changes, True, sp["limit_samples"], "vllm")
        st["e2"] = {"verdict": (finish_pass(run, "e2", record, ds, st["prepare"].get("seed1")) or {}).get("valid")}
        st["e2"]["relay_requests"] = relay_requests(os.path.join(RUN_LOCAL, "e2"), s)
        st["e2"]["relay_settings_ok"] = relay_settings_ok(st["e2"]["relay_requests"], s, sp["max_new_tokens"])
        st["e2"]["requests_sent_again"] = record.get("server_requests")  # an internal check
        st["e1"]["kv_cache_blocks_on_20_11"] = s["server"]["kv_cache_blocks_on_20_11"]
        run.save()
        # E2 again, from empty output folders filled with the volume's copies: nothing must be asked again
        move_aside(core.LAUNCHES, "e2")
        restored = restore_from_volume(run, {n: os.path.join(run.vol, "e2", "launches", n, "out")
                                             for n in core.LAUNCHES})
        st["e2_relaunch"] = {"restored": {n: len(restored.get(n, {})) for n in core.LAUNCHES}}
        before = core.metric_total(_metrics_text(s["server"]["port"]), "vllm:request_success_total")
        record2, _ = run_pass(run, "e2_relaunch", core.LAUNCHES, dict(changes, _keep_out=True), True,
                              sp["limit_samples"], "vllm")
        after = core.metric_total(_metrics_text(s["server"]["port"]), "vllm:request_success_total")
        res2 = finish_pass(run, "e2_relaunch", record2, ds, st["prepare"].get("seed1")) or {}
        st["e2_relaunch"].update(verdict_valid=res2.get("valid"), server_requests_finished_during=(
            None if before is None or after is None else after - before),
            relay_requests=relay_requests(os.path.join(RUN_LOCAL, "e2_relaunch"), s))
        st["e2_relaunch"]["nothing_asked_again"] = (st["e2_relaunch"]["server_requests_finished_during"] == 0 and all(
            v["chat_posts"] == 0 for v in st["e2_relaunch"]["relay_requests"].values()))
        # probe S failing with the server still answering does not stop the dry run: the price of the
        # measure is then made with the estimates made before it, and said so
        st["probe_s_ok"] = st["probe_s"]["ok"]
        st["ok"] = bool(st["e2"]["verdict"] and res2.get("valid") and st["e2_relaunch"]["nothing_asked_again"]
                        and st["e2"]["relay_settings_ok"] is True)
    finally:
        stop_sampler.set()
        srv.stop()
        run.save()


def stage0_fake_ok(result, fake_requests, relay_ok, server_requests):
    """Stage 0's pass against the fake server is ok when the rule finds it valid, the fake server received the expected
    requests (fake_request_report), the relay's log holds the expected settings, and no request is
    counted as sent again (0 is expected there, the fake server's requests being already counted one by
    one; another count would mean that core.answer_lines misreads the real tool's output tree, which stage 0 shows
    first)."""
    return (bool(result and result.get("valid")) and bool(fake_requests.get("ok")) and relay_ok is True
            and (server_requests or {}).get("sent_again") == 0)


def relay_settings_ok(relay, s, tokens):
    """The requests the relay logged carry the expected settings, with the pass's token limit, each
    launch its own seeds; None when the relay logged no request."""
    want = dict(s["stages"]["stage0"]["expected_request_settings"])
    want.pop("tokens")
    seen = [f for v in relay.values() for f in v["fields"]]
    if not seen:
        return None
    return all(all(f.get(k) == x for k, x in want.items()) and f.get("max_completion_tokens") == tokens
               and f.get("seed") in s["tool"]["launches"][n]["seeds"]
               for n, v in relay.items() for f in v["fields"])


def relay_requests(pass_dir, s):
    """The requests the relay logged (its first max_logged_requests, NVIDIA's settings: 10): chat posts, and the
    sampling fields they carried (the requests leave with the right settings)."""
    out = {}
    for n in core.LAUNCHES:
        p = os.path.join(pass_dir, "launches", n, "relay_logs", "main.log.json")
        posts, fields = 0, []
        if os.path.exists(p):
            with open(p, errors="replace") as f:
                for line in f:
                    try:
                        e = json.loads(line)
                    except ValueError:
                        continue
                    if e.get("event") != "Incoming request" or e.get("method") != "POST":
                        continue
                    posts += 1
                    body = e.get("body") if isinstance(e.get("body"), dict) else {}
                    fields.append({k: body.get(k) for k in ("temperature", "top_p", "max_completion_tokens", "seed",
                                                             "chat_template_kwargs", "skip_special_tokens")})
        out[n] = {"chat_posts": posts, "fields": fields[:10], "log_found": os.path.exists(p)}
    return out


def measure(run):
    s = run.s
    st = run.summary["steps"]
    st["model"] = model_checks(s)
    st["tool"] = tool_checks(run, "measure")
    st["configs_against_nvidia"] = config_report(s)
    st["datasets"] = datasets_cache(run, "measure")
    st["prepare"] = prepare_datasets(run, "measure")
    run.save()
    if not (st["model"]["ok"] and st["tool"]["ok"] and st["datasets"]["ok"] and st["prepare"]["ok"]):
        st["stopped"] = "a start check failed (model, tool, datasets or preparation)"
        return
    ds = dict(st["datasets"], prepared=st["prepare"]["prepared"])
    stop_sampler = threading.Event()
    srv, ready = start_vllm(run)
    threading.Thread(target=sampler, args=(s["server"]["port"], os.path.join(RUN_LOCAL, "metrics_samples.jsonl"),
                                           stop_sampler), daemon=True).start()
    try:
        st["server_ready"] = ready
        if not ready:
            st["stopped"] = "the server did not start"
            return
        st["e1"] = e1_checks(run, srv, strict_kernels=False)
        run.save()
        if st["e1"]["failures"]:
            st["stopped"] = "server checks: " + "; ".join(st["e1"]["failures"])
            return
        keep = False
        if s.get("resume_from"):  # a new run that resumes a cut one
            st["resumed_from"] = {"run_id": s["resume_from"], "files": restore_from_volume(run, {
                n: os.path.join("/results/runs", s["resume_from"], "measure", "launches", n, "out")
                for n in core.LAUNCHES})}
            keep = True
        changes = {"_keep_out": keep}
        record, _ = run_pass(run, "measure", core.LAUNCHES, changes, False, None, "vllm")
        res = finish_pass(run, "measure", record, ds, st["prepare"].get("seed1")) or {}
        st["verdict"] = {k: res.get(k) for k in ("valid", "failed_checks", "next_step", "reproduced_count")}
        st["requests_sent_again"] = record.get("server_requests")  # counted, not published
    finally:
        stop_sampler.set()
        srv.stop()
        run.save()


# the function --------------------------------------------------------------------------------------------------------
@APP.function(image=image, cpu=8, memory=32768, timeout=7200, single_use_containers=True,
              volumes={"/models": MODELS, "/results": RESULTS})
def run(s, run_id, stage):
    t_start = time.time()
    spec = s["stages"]["stage0" if stage == "guard" else stage]
    vol = os.path.join("/results/runs", run_id)
    state_path = os.path.join(vol, "state.json")
    RESULTS.reload()
    status, state = core.begin_run(vol, s, run_id, stage, RESULTS.commit, _now)
    if status == "other":
        return {"run_id": run_id, "error": "run_id used before with other settings or another stage: stopped"}
    if status == "relaunched":  # only state.json was touched (stage 0's launcher checks it)
        return {"run_id": run_id, "error": "started again by Modal: stopped"}
    core.write_json(os.path.join(vol, "settings.json"), s)
    c = state["containers"][-1]
    gpus = core.gpus_from_nvidia_smi()
    c.update(gpus=gpus, cpu_count=os.cpu_count(), code_md5={n: core.md5_file(os.path.join(HERE, n)) for n in (
        "modal_nemo_eval.py", "nemo_eval_core.py", "verdicts.py", "kernels.py") if os.path.exists(os.path.join(HERE, n))})
    stop = core.gpu_mismatch(spec, gpus)
    if stop is None:
        errors = core.check_settings(s, run_id, stage, CODE)
        stop = ("settings refused: " + "; ".join(errors)) if errors else None
    if stop or stage == "guard":
        c["stopped"] = stop or "guard stage: start checks only"
        state["end"] = _now()
    core.write_json(state_path, state)  # the GPUs and processors read, written in the run's state
    RESULTS.commit()
    if stop or stage == "guard":
        return {"run_id": run_id, "stage": stage, "ok": stop is None, "stopped": c["stopped"]}
    r = Run(s, run_id, stage, t_start + spec["timeout_s"] - 300)
    r.summary["container"] = c
    os.makedirs(RUN_LOCAL, exist_ok=True)  # state.json lives on the volume only: a save never overwrites it
    core.write_json(os.path.join(RUN_LOCAL, "settings.json"), s)
    threading.Thread(target=r.monitor, daemon=True).start()
    try:
        {"stage0": stage0, "dry_run": dry_run, "measure": measure}[stage](r)
    except Exception:  # noqa: BLE001  kept in the summary, saved below
        r.summary["error"] = traceback.format_exc()[-4000:]
    finally:
        r.stop_event.set()
        r.summary["end"] = _now()
        r.summary["total_s"] = round(time.time() - t_start)
        r.save()
    steps = r.summary["steps"]
    return {"run_id": run_id, "stage": stage, "ok": steps.get("ok"), "stopped": steps.get("stopped"),
            "error": (r.summary.get("error") or "")[-500:] or None, "verdict": steps.get("verdict")}
