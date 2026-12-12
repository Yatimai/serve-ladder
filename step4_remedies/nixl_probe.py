"""serve-ladder, step 4 (remedies), feasibility probe: does vLLM 0.34.0's prefill/decode
disaggregation (NixlConnector) run inside one Modal container with two B200, for NVIDIA's Nemotron 3 Super NVFP4?

Launch (client modal 1.6.3) from serve-ladder/step4_remedies/, with a new run id each time; the PC stays on until the end
(a dead client cancels the .remote() call, even detached); never Ctrl-C (SIGINT cancels the call):
  1. first the dry run, CPU only, a few cents:
     setsid nohup modal run --detach nixl_probe.py::main --run-id <id> \\
         --part dry_run > <log file> 2>&1 < /dev/null &
  2. then, only if the dry run printed "dry_run_ok": true, the probe on two B200:
     setsid nohup modal run --detach nixl_probe.py::main --run-id <id> \\
         --part probe > <log file> 2>&1 < /dev/null &
  To stop either: modal app stop <ap-...> --yes (the app id from `modal app list`).
On the PC, without Modal (a python that has modal, for the module's imports):
  PYTHONDONTWRITEBYTECODE=1 <python> -I -B nixl_probe.py dry-run --python <venv python> --lm-eval <venv lm_eval> \\
      --tokenizer <folder> --hf-home <folder> --out <new folder>
      the same dry run, where the venv holds lm-eval[api] 0.4.13, fastapi, uvicorn, httpx, prometheus_client, datasets
      and transformers, the tokenizer folder the model's tokenizer files, and HF_HOME openai/gsm8k (main);
  PYTHONDONTWRITEBYTECODE=1 <python> -I -B nixl_probe.py rule <run folder, or a dry-run case folder>
      the rule computed again from the files of a run copied from the volume.

Parts (--part):
  check_image  CPU only, optional: is NIXL in our vLLM image (vllm/vllm-openai v0.34.0, the digest of steps 1 to 3), at
               which version? Step 1's image already listed nixl, nixl-cu12 and nixl-cu13 1.5.2,
               and the dry run and the probe check it again.
  dry_run      CPU only: the probe's image, preflight and chain (_chain) run case by case against fake vLLM
               servers (fake_vllm_server.py: two for the disaggregated phase, P and D, with fake NIXL counters, one for
               the normal phase), behind vLLM's proxy, with the trial request, lm-eval through the proxy on the first
               DRY_LIMIT questions, the files read back and the rule computed; each case must give its expected verdict
               (DRY_CASES): the rule passes when all is well, fails with no transfer, a failed transfer, an absent
               failure counter, a failed trial request, a request retried by lm-eval, an expired KV lease or an
               accuracy drop, even down to 0 in the disaggregated phase, and is inconclusive when the normal
               phase, the reference, is under the floor or gives no accuracy (its server dies at start-up); without
               that reference, a failed transfer still fails. Its summary says "dry_run_ok".
  probe        B200:2, after a preflight that stops before any server if nvidia-smi did not answer within 120 s (a
               driver that hangs would hold P, D and phase (2) until the deadline), if the model's REVISION_OK is not
               MODEL_REVISION, if nixl is not at NIXL_PINNED, or if step 1's gsm8k files cannot be copied; then two
               phases:
               (1) disaggregated: a prefill server on GPU 0 (kv_role kv_producer) and a decode server on GPU 1 (kv_role
                   kv_consumer), NixlConnector, as vLLM 0.34.0's accuracy test for hybrid Mamba models
                   (tests/v1/kv_connector/nixl_integration/config_sweep_accuracy_core_test.sh line 47, through
                   run_accuracy_test.sh: VLLM_SSM_CONV_STATE_LAYOUT=DS, VLLM_KV_CACHE_LAYOUT=HND, --block-size 128,
                   --enforce-eager, a NIXL side channel port per server); kv_both, taken by the Mamba prefix-cache
                   test, is deprecated in 0.34.0. Our step-1 settings for this model (--kv-cache-dtype fp8,
                   --mamba-ssm-cache-dtype float16, --gpu-memory-utilization 0.85), the served
                   name "super"; prefix caching and FLASHINFER attention are vLLM's own choices for this model on B200,
                   written out; vLLM raises the block size to cover the Mamba state (4224 tokens in our step-2 log).
                   Both kv-transfer-configs also set kv_connector_extra_config.ucx_backend_params =
                   {"ucx_error_handling_mode": "none"}, the setting vLLM 0.34.0 provides for this case
                   (nixl/base_worker.py, ucx_backend_params): measured at Modal, under gVisor NIXL fails with
                   the error handling that NIXL's UCX backend asks for by default, "peer" ("no active messages
                   transport ... no peer failure handler": TCP finds no /sys/class/net) and works with it
                   (handshake over sysv/memory, reads zero-copy over cuda_ipc: 3 reads of 256 MiB DONE, right bytes,
                   527 to 761 GB/s: the quick test, test_nixl_quick.py). P and D also run with UCX_PROTO_INFO=y, as that test: UCX
                   writes in their logs the protocol it picks (cuda_ipc: card to card). VLLM_PORT is set as
                   run_accuracy_test.sh does (20000 and 30000; not read with one GPU per server); every server keeps
                   idle connections VLLM_HTTP_TIMEOUT_KEEP_ALIVE=300 s, as bench/modal_bench.py (gVisor TIME_WAIT
                   trap). Then vLLM's proxy (vllm_v0.34.0/toy_proxy_server.py, copied unchanged from the v0.34.0
                   tests), which reaches P and D on 127.0.0.1; once it answers /healthcheck, a trial request through
                   it, as test_accuracy.py's run_simple_prompt (it carries the first NIXL handshake; TRIAL_TIMEOUT_S);
                   if it answers, lm-eval gsm8k, 5-shot, completions, strict match, 100 requests in flight, as
                   test_accuracy.py, on the first LIMIT questions, offline from a copy of step 1's datasets; then the
                   counters of both servers (metrics_decode.txt, metrics_prefill.txt);
               (2) normal: the same server without the connector and without the NIXL variables, on GPU 0 once it
                   holds less than 1024 MiB (at most 120 s), the same questions; skipped only when the trial request
                   failed after both servers started, or when it could not end before the deadline (less
                   than 600 s left) or GPU 0 stays busy.
               Waits and lm-eval are bounded by the deadline (TIMEOUT_S minus 300 s to stop and save; phase (1) keeps
               900 s for phase (2)); each phase's processes are stopped by SIGTERM then SIGKILL to their whole process
               group, and a save follows whatever happens.
Rule, written before the run:
  (a) lm-eval answered all LIMIT questions in (1) (exit code 0, LIMIT effective samples);
  (b) the transfers: on D (metrics_decode.txt) at least one NIXL transfer per question
      (vllm:nixl_xfer_time_seconds_count >= LIMIT), vllm:nixl_num_failed_transfers_total = 0,
      vllm:prompt_tokens_by_source_total{source="external_kv_transfer"} > 0 and {source="local_compute"} at most twice
      the finished requests (vllm:request_success_total; D recomputes one token per request for Mamba), no request
      finished as "error" or "abort"; on P (metrics_prefill.txt) vllm:nixl_num_failed_transfers_total,
      vllm:nixl_num_kv_expired_reqs_total and vllm:nixl_num_notifications_after_expiry_total = 0, no request finished as
      "error" or "abort"; in lm_eval_disagg.log no failed or retried request (FAILED_REQUEST). vLLM creates these
      counters at start-up, at 0 (create_metric_per_engine): one that is absent is unreadable, and (b) fails;
  (c) the accuracy of (1) is at least that of (2) minus TOLERANCE (0.05, test_accuracy.py's one-sided tolerance);
  floor: if the normal phase, the reference, is below FLOOR (0.5) on gsm8k
  (strict match), the probe is "inconclusive" (the installation is at fault); a low disaggregated phase is judged by (c);
  missing measure: if the normal phase gives no accuracy (skipped, server not ready, lm-eval without a result),
  unless it was skipped because the trial request failed (NIXL is at fault), or if phase (1)'s lm-eval was
  skipped for lack of time, (c) has nothing to compare: the probe is "inconclusive", as under the floor, unless NIXL
  failed on its own measure once phase (1)'s lm-eval ran (nixl_failed: a failed transfer on P or D, an expired KV
  lease on P, or such a counter absent; or that lm-eval cut by its timeout, a request that never ends,
  as a failed trial request), which fails the separation whatever the reference;
  verdict: "inconclusive" under the floor, or with a missing measure and no nixl_failed, else "passes" if (a), (b) and
  (c) hold, else "fails".
  Scope: a yes covers eager mode only; step 4 will have its own correctness check with its serving settings.
  For information, outside the rule: the transfer rate on D (bytes over transfer seconds), and the number of questions
  whose extracted answer is the same in both phases.
The rule reads only the run's saved files (rule()), so it can be computed again on the PC. Every log, counter and
lm-eval result is saved in the volume serve-ladder-results, runs/<run_id>/, at once, then every 90 s and after each
step, whatever the outcome. A run id is used once: a folder already there stops the call before anything is written
(if Modal restarts the call after a preemption, the restart finds its own folder and stops: no second full spend).
"""
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import traceback
import urllib.request

import modal

IMAGE_VLLM = "vllm/vllm-openai@sha256:cf5b2fdd087eb4f6d261736967cc5cde974bd22ff4df50365f8fa419b6b4c484"  # v0.34.0
MODEL_DIR = "/models/super-nvidia-nvfp4-ff433f5493e2"  # nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4, rev ff433f5493e2
MODEL_REVISION = "ff433f5493e25d631c9f12b5d55c674229923d02"  # the revision step 1 served
NIXL_PINNED = "1.5.2"  # vLLM 0.34.0's requirements/kv_connectors.txt
LIMIT = 200  # gsm8k questions per phase
DRY_LIMIT = 20  # gsm8k questions per phase in the dry run
DRY_CASE_S = 1200  # the deadline of one dry-run case
TOLERANCE = 0.05  # rule (c): test_accuracy.py's one-sided tolerance (RTOL)
FLOOR = 0.5  # under this accuracy in the normal phase, the probe is inconclusive
TIMEOUT_S = 2700  # the probe's Modal timeout (at worst 45 min)
TRIAL_TIMEOUT_S = 180  # the trial request
SERVER_KEEP_ALIVE_S = "300"  # bench/modal_bench.py's SERVER_KEEP_ALIVE_S
EVAL_HF_HOME = "/models/eval_data/hf_home"  # the lm-eval datasets on the models' volume, only read
LOCAL_HF_HOME = "/tmp/hf_home"  # their copy on the container's disk: nothing is written in the models' volume
GSM8K_SNAPSHOTS = LOCAL_HF_HOME + "/hub/datasets--openai--gsm8k/snapshots"
PROXY = "/root/toy_proxy_server.py"
FAKE = "/root/fake_vllm_server.py"
RUN_ID = re.compile(r"^[a-z0-9][a-z0-9_.-]{2,80}$")
# lm-eval 0.4.13 (models/api_models.py) writes "API request failed" for an HTTP error, "Exception: ..., retrying." for
# any other failure (a broken answer behind the proxy arrives as a cut stream with status 200), "Retry attempt" before
# each retry (INFO, so LMEVAL_LOG_LEVEL=INFO)
FAILED_REQUEST = re.compile(r"API request failed|Retry attempt|retrying", re.IGNORECASE)
# dry-run cases (fake_vllm_server.py): the verdict expected, the rule items expected false, the checks of (b) expected
# false (None: not checked), and whether phase (2) must be skipped
DRY_CASES = {
    "ok": {"verdict": "passes", "false": [], "b_false": []},
    "no_transfer": {"verdict": "fails", "false": ["b_transfers"],
                    "b_false": ["d_external", "d_local_compute", "d_transfers"]},
    "failed": {"verdict": "fails", "false": ["b_transfers"], "b_false": ["d_failed"]},
    "absent": {"verdict": "fails", "false": ["b_transfers"], "b_false": ["d_failed"]},
    "floor": {"verdict": "inconclusive", "false": ["floor_ok"], "b_false": []},
    "disagg_floor": {"verdict": "fails", "false": ["c_accuracy"], "b_false": []},
    "trial_fail": {"verdict": "fails", "false": ["a_all_answered", "b_transfers", "c_accuracy"], "b_false": None,
                   "normal_skipped": True},
    "retry": {"verdict": "fails", "false": ["b_transfers"], "b_false": ["lm_eval_log"]},
    "expired": {"verdict": "fails", "false": ["b_transfers"], "b_false": ["p_expired"]},
    "accuracy_drop": {"verdict": "fails", "false": ["c_accuracy"], "b_false": []},
    "normal_dies": {"verdict": "inconclusive", "false": ["c_accuracy"], "b_false": []},
    "failed_no_ref": {"verdict": "fails", "false": ["b_transfers", "c_accuracy"], "b_false": ["d_failed"]},
}

APP = modal.App("serve-ladder-nixl-probe")
MODELS = modal.Volume.from_name("serve-ladder-models")
RESULTS = modal.Volume.from_name("serve-ladder-results")

PYTHON_LINK = "test -e /usr/local/bin/python || ln -s \"$(command -v python3)\" /usr/local/bin/python"
image_plain = modal.Image.from_registry(IMAGE_VLLM).run_commands(PYTHON_LINK).entrypoint([])
# lm-eval constrained to the image's installed versions: the build fails
# rather than change a package vLLM depends on
image_probe = (modal.Image.from_registry(IMAGE_VLLM)
               .run_commands(PYTHON_LINK)
               .run_commands("python3 -m pip freeze | grep '==' > /tmp/vllm_image_versions.txt",
                             "python3 -m pip install -c /tmp/vllm_image_versions.txt 'lm-eval[api]==0.4.13'")
               .entrypoint([])
               .add_local_file("vllm_v0.34.0/toy_proxy_server.py", PROXY))
image_dry = image_probe.add_local_file("fake_vllm_server.py", FAKE)  # the same build, plus the fake server

COMMON_ARGS = ["--served-model-name", "super", "--kv-cache-dtype", "fp8", "--mamba-ssm-cache-dtype", "float16",
               "--max-model-len", "16384", "--block-size", "128", "--enforce-eager", "--enable-prefix-caching",
               "--attention-backend", "FLASHINFER", "--gpu-memory-utilization", "0.85"]
# the roles of run_accuracy_test.sh; UCX's error handling off, which NIXL needs under gVisor (see the docstring)
KV_CONFIG_P = ('{"kv_connector":"NixlConnector","kv_role":"kv_producer",'
               '"kv_connector_extra_config":{"ucx_backend_params":{"ucx_error_handling_mode":"none"}}}')
KV_CONFIG_D = ('{"kv_connector":"NixlConnector","kv_role":"kv_consumer",'
               '"kv_connector_extra_config":{"ucx_backend_params":{"ucx_error_handling_mode":"none"}}}')
SIMPLE_PROMPT = ("The best part about working on vLLM is that I got to meet so many people across "
                 "various different organizations like UCB, Google, and Meta which means")  # test_accuracy.py


def _sh(cmd, timeout=120):
    """A shell command's exit code and output; past `timeout` seconds only its shell is killed (what it started may
    run on, nothing waits for it) and rc "timeout" is recorded, never raised: the versions are read before the first
    save."""
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"cmd": cmd, "rc": "timeout", "out": ""}
    return {"cmd": cmd, "rc": r.returncode, "out": (r.stdout + r.stderr).strip()[-4000:]}


@APP.function(image=image_plain, cpu=2, memory=4096, timeout=600)
def check_image():
    """Is NIXL in the plain vLLM 0.34.0 image, and at which version (no GPU)?"""
    return [_sh("python3 -m pip show nixl"), _sh("python3 -c 'import nixl; print(nixl.__file__)'"),
            _sh("python3 -m pip show vllm | head -2"), _sh("ls /usr/local/lib/python3*/dist-packages | grep -i -E 'nixl|ucx' | head")]


class Servers:
    """The processes of one phase (servers, proxy): each started in its own process group, stopped by SIGTERM then
    SIGKILL to the whole group."""

    def __init__(self, out):
        self.out = out
        self.procs = []
        self.not_stopped = []

    def start(self, name, cmd, env_extra):
        env = dict(os.environ, **env_extra)
        log = open(os.path.join(self.out, name + ".log"), "w")
        log.write("$ " + " ".join(cmd) + "\n# env: " + json.dumps(env_extra) + "\n")
        log.flush()
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        self.procs.append((name, p, log))
        return p

    @staticmethod
    def _signal_group(pgid, sig):
        """Signal the whole group, even when its leader (the API server) has already exited; False if empty."""
        try:
            os.killpg(pgid, sig)
            return True
        except ProcessLookupError:
            return False

    def stop(self):
        """SIGTERM to every group, up to 60 s for the leaders, then SIGKILL to every group still populated (the
        engine processes included), as step2_cost/modal_cost.py; never raises: a process that outlives SIGKILL is
        only recorded."""
        for _, p, _ in self.procs:
            self._signal_group(p.pid, signal.SIGTERM)
        deadline = time.time() + 60
        for _, p, _ in self.procs:
            try:
                p.wait(timeout=max(1, deadline - time.time()))
            except subprocess.TimeoutExpired:
                pass
        for name, p, _ in self.procs:
            if self._signal_group(p.pid, signal.SIGKILL):
                try:
                    p.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    pass
                time.sleep(1)
                if self._signal_group(p.pid, 0):
                    self.not_stopped.append(name)
        for _, _, log in self.procs:
            log.close()
        self.procs = []


def _ready(port, procs, timeout_s, path="/v1/models"):
    """Wait until the server on this port answers `path`; False if one of the phase's processes died first."""
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if any(p.poll() is not None for _, p, _ in procs):
            return False
        try:
            with urllib.request.urlopen("http://127.0.0.1:%d%s" % (port, path), timeout=5) as r:
                if r.status == 200:
                    return True
        except OSError:
            pass
        time.sleep(5)
    return False


def _simple_prompt(base_url, timeout_s):
    """One completion through the proxy before lm-eval, as test_accuracy.py's run_simple_prompt; it carries the first
    NIXL handshake and transfer."""
    body = json.dumps({"model": "super", "prompt": SIMPLE_PROMPT, "max_tokens": 16, "temperature": 0}).encode()
    req = urllib.request.Request(base_url + "/completions", data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as r:
            out = json.loads(r.read().decode())
        return {"ok": bool(out.get("choices")), "s": round(time.time() - t0, 1),
                "text": out["choices"][0]["text"][:200] if out.get("choices") else None}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "s": round(time.time() - t0, 1), "error": repr(e)[:300]}


def _metrics(port):
    try:
        with urllib.request.urlopen("http://127.0.0.1:%d/metrics" % port, timeout=10) as r:
            return r.read().decode()
    except OSError as e:
        return "unreadable: %r" % e


SAMPLE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+(\S+)")
LABEL = re.compile(r'(\w+)="((?:[^"\\]|\\.)*)"')


def _total(text, name, **labels):
    """Sum of the samples of `name` whose labels include `labels`, in a /metrics text; None when there is none."""
    found = None
    for line in text.splitlines():
        m = SAMPLE.match(line)
        if m and m.group(1) == name:
            got = dict(LABEL.findall(m.group(2) or ""))
            if all(got.get(k) == v for k, v in labels.items()):
                found = (found or 0.0) + float(m.group(3))
    return found


def _nixl_counts(text):
    """The counters the rule reads, from one server's /metrics text (vLLM 0.34.0: nixl/stats.py lines 187-285,
    v1/metrics/loggers.py lines 756-819); None means absent, so unreadable."""
    def t(name, **labels):
        return _total(text, name, **labels)
    return {"transfers": t("vllm:nixl_xfer_time_seconds_count"),
            "xfer_seconds": t("vllm:nixl_xfer_time_seconds_sum"),
            "bytes": t("vllm:nixl_bytes_transferred_sum"),
            "failed": t("vllm:nixl_num_failed_transfers_total"),
            "kv_expired": t("vllm:nixl_num_kv_expired_reqs_total"),
            "after_expiry": t("vllm:nixl_num_notifications_after_expiry_total"),
            "external_kv_transfer": t("vllm:prompt_tokens_by_source_total", source="external_kv_transfer"),
            "local_compute": t("vllm:prompt_tokens_by_source_total", source="local_compute"),
            "finished": t("vllm:request_success_total"),
            "error": t("vllm:request_success_total", finished_reason="error"),
            "abort": t("vllm:request_success_total", finished_reason="abort")}


def _lm_eval(base_url, out_dir, timeout_s, recipe):
    """vLLM's accuracy test (test_accuracy.py, non-chat branch, 100 requests in flight), limited to the first
    recipe["limit"] questions, offline from recipe["hf_home"]."""
    cmd = recipe["lm_eval"] + [
        "--model", "local-completions", "--model_args",
        "model=super,base_url=%s/completions,num_concurrent=100,tokenized_requests=False,tokenizer=%s"
        % (base_url, recipe["tokenizer"]),
        "--tasks", "gsm8k", "--num_fewshot", "5", "--limit", str(recipe["limit"]), "--output_path", out_dir,
        "--log_samples"]
    env = dict(os.environ)
    env.update(recipe["env"])
    env.update(HF_HOME=recipe["hf_home"], HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", LMEVAL_LOG_LEVEL="INFO")
    with open(out_dir + ".log", "w") as log:
        log.write("$ " + " ".join(cmd) + "\n")
        log.flush()
        try:
            rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=timeout_s, env=env).returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    return _lm_eval_result(out_dir, rc)


def _lm_eval_result(out_dir, rc):
    """lm-eval's result read back from its output folder: strict match and n-samples, when it exited with 0 and left
    exactly one results file."""
    found = sorted(os.path.join(d, f) for d, _, fs in os.walk(out_dir) for f in fs
                   if f.startswith("results") and f.endswith(".json"))
    r = {"rc": rc, "results_files": [os.path.relpath(p, os.path.dirname(out_dir)) for p in found]}
    if rc != 0 or len(found) != 1:
        return r
    with open(found[0]) as f:
        res = json.load(f)
    g = res["results"]["gsm8k"]
    r.update(strict=g.get("exact_match,strict-match"), strict_stderr=g.get("exact_match_stderr,strict-match"),
             n_samples=res.get("n-samples", {}).get("gsm8k", {}))
    return r


def _extracted(out_dir):
    """doc_id -> the answer extracted by the strict-match filter, from lm-eval's samples file (--log_samples)."""
    files = [os.path.join(d, f) for d, _, fs in os.walk(out_dir) for f in fs
             if f.startswith("samples_gsm8k") and f.endswith(".jsonl")]
    if len(files) != 1:
        return None
    got = {}
    with open(files[0]) as f:
        for line in f:
            e = json.loads(line)
            if e.get("filter") == "strict-match":
                got[e["doc_id"]] = e["filtered_resps"]
    return got


def _read(path):
    try:
        with open(path, errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def rule(run_dir, s=None):
    """The rule written before the run, from the run's saved files only (summary.json,
    metrics_*.txt, lm-eval's folders and logs), so that it can be computed again on the PC from a copy of the run
    folder."""
    if s is None:
        with open(os.path.join(run_dir, "summary.json")) as f:
            s = json.load(f)
    limit = s.get("limit", LIMIT)
    d, n = s.get("phases", {}).get("disaggregated", {}), s.get("phases", {}).get("normal", {})
    de = _lm_eval_result(os.path.join(run_dir, "lm_eval_disagg"), (d.get("lm_eval") or {}).get("rc"))
    ne = _lm_eval_result(os.path.join(run_dir, "lm_eval_normal"), (n.get("lm_eval") or {}).get("rc"))
    D = _nixl_counts(_read(os.path.join(run_dir, "metrics_decode.txt")))
    P = _nixl_counts(_read(os.path.join(run_dir, "metrics_prefill.txt")))
    log = _read(os.path.join(run_dir, "lm_eval_disagg.log"))
    failed_lines = [line.strip()[:300] for line in log.splitlines() if FAILED_REQUEST.search(line)]

    # vLLM creates the NIXL counters at start-up (create_metric_per_engine), so the failure counter reads 0.0 when
    # nothing failed; the raw counters are saved in metrics_decode.txt (and metrics_prefill.txt). A counter that is
    # absent is unreadable, so its check fails.
    def zero(*values):  # None (absent) is not 0
        return all(v == 0 for v in values)

    b = {"d_transfers": D["transfers"] is not None and D["transfers"] >= limit,
         "d_failed": zero(D["failed"]),
         "d_external": D["external_kv_transfer"] is not None and D["external_kv_transfer"] > 0,
         "d_local_compute": (D["local_compute"] is not None and D["finished"] is not None
                             and D["local_compute"] <= 2 * D["finished"]),
         "d_error_abort": zero(D["error"], D["abort"]),
         "p_failed": zero(P["failed"]),
         "p_expired": zero(P["kv_expired"], P["after_expiry"]),
         "p_error_abort": zero(P["error"], P["abort"]),
         "lm_eval_log": bool(log) and not failed_lines}
    r = {"a_all_answered": de["rc"] == 0 and (de.get("n_samples") or {}).get("effective") == limit,
         "b_transfers": all(b.values()),
         "c_accuracy": (de.get("strict") is not None and ne.get("strict") is not None
                        and de["strict"] >= ne["strict"] - TOLERANCE)}
    # the floor bears on the normal phase only, the reference; a low disaggregated phase fails (c)
    under = [name for name, e in (("normal", ne),) if e.get("strict") is not None and e["strict"] < FLOOR]
    r["floor_ok"] = not under
    # with a measure missing, (c) has nothing to compare, so the probe is inconclusive, as under the floor: no
    # accuracy in the normal phase, unless it was skipped because the trial request failed after both servers started
    # (the condition of _chain), or phase (1)'s lm-eval skipped for lack of time; but once that lm-eval ran,
    # NIXL failing on its own measure (d_failed, p_failed or p_expired false; or that lm-eval cut by
    # its timeout, a request that never ends, as a failed trial request) fails the separation whatever the reference
    trial_failed = bool(d.get("servers_ready")) and not (d.get("simple_prompt") or {}).get("ok")
    missing = [name for name, ok in (("normal", ne.get("strict") is not None or trial_failed),
                                     ("disaggregated", (d.get("lm_eval") or {}).get("skipped") != "deadline"))
               if not ok]
    r["missing"] = missing
    r["nixl_failed"] = "rc" in (d.get("lm_eval") or {}) and (
        de["rc"] == "timeout" or not all(b[k] for k in ("d_failed", "p_failed", "p_expired")))
    r["verdict"] = ("inconclusive" if under or (missing and not r["nixl_failed"]) else
                    "passes" if r["a_all_answered"] and r["b_transfers"] and r["c_accuracy"] else "fails")
    r["passes"] = r["verdict"] == "passes"
    r["details"] = {"b_checks": b, "decode": D, "prefill": P, "lm_eval_failed_lines": failed_lines[:20],
                    "strict": {"disaggregated": de.get("strict"), "normal": ne.get("strict")}, "under_floor": under,
                    "limit": limit}
    r["scope"] = ("a yes covers eager mode only; step 4 has its own correctness check with its serving settings")
    info = {}  # outside the rule
    if D["bytes"] and D["xfer_seconds"]:
        info["nixl_GB_per_s"] = round(D["bytes"] / D["xfer_seconds"] / 1e9, 3)
    a1, a2 = _extracted(os.path.join(run_dir, "lm_eval_disagg")), _extracted(os.path.join(run_dir, "lm_eval_normal"))
    if a1 is not None and a2 is not None:
        info["same_extracted_answer"] = sum(1 for k in a1 if k in a2 and a1[k] == a2[k])
        info["questions_in_both"] = len(set(a1) & set(a2))
    r["information"] = info
    return r


def _nvidia_smi(query):
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=" + query, "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=60).stdout
        return [l.strip() for l in out.splitlines() if l.strip()]
    except Exception as e:  # noqa: BLE001
        return ["unknown: %s" % str(e)[:200]]


def _gpu0_empty(s):
    """Wait until GPU 0 holds less than 1024 MiB, at most 120 s, as step2_cost/modal_cost.py's _gpus_empty (it works
    under gVisor); the reading is kept in the summary."""
    t0 = time.time()
    while True:
        used = _nvidia_smi("index,memory.used")
        try:
            mib = {int(l.split(",")[0]): float(l.split(",")[1]) for l in used}
        except (ValueError, IndexError):
            mib = {}
        if mib and mib.get(0, float("inf")) < 1024:
            s["gpu_memory_used_mib_before_normal"] = mib
            return True
        if time.time() - t0 > 120:
            s["gpu_memory_used_mib_before_normal"] = mib or used
            return False
        time.sleep(5)


def _chain(s, out, save, recipe):
    """Phases (1) and (2), then the rule: the same code for the probe (vLLM on two B200) and the dry run (fake servers,
    CPU); `recipe` says what runs (commands, paths, environment, limit, deadline, GPU checks)."""
    deadline = recipe["deadline"]
    s["limit"] = recipe["limit"]
    s["phases"] = {}
    # (1) disaggregated, as config_sweep_accuracy_core_test.sh through run_accuracy_test.sh
    p1 = s["phases"]["disaggregated"] = {}
    srv = Servers(out)
    try:
        t_start1 = time.time()
        srv.start("prefill", recipe["serve"] + ["--port", "8001", "--kv-transfer-config", KV_CONFIG_P],
                  dict(recipe["env"], CUDA_VISIBLE_DEVICES="0", VLLM_SSM_CONV_STATE_LAYOUT="DS",
                       VLLM_KV_CACHE_LAYOUT="HND", VLLM_NIXL_SIDE_CHANNEL_PORT="5559",
                       VLLM_PORT="20000",  # as run_accuracy_test.sh; not read with one GPU per server
                       # as bench/modal_bench.py: the client side closes idle connections first (gVisor TIME_WAIT trap)
                       VLLM_HTTP_TIMEOUT_KEEP_ALIVE=SERVER_KEEP_ALIVE_S,
                       UCX_PROTO_INFO="y"))  # UCX logs the protocol it picks
        srv.start("decode", recipe["serve"] + ["--port", "8002", "--kv-transfer-config", KV_CONFIG_D],
                  dict(recipe["env"], CUDA_VISIBLE_DEVICES="1", VLLM_SSM_CONV_STATE_LAYOUT="DS",
                       VLLM_KV_CACHE_LAYOUT="HND", VLLM_NIXL_SIDE_CHANNEL_PORT="6000",
                       VLLM_PORT="30000",  # as run_accuracy_test.sh; not read with one GPU per server
                       # as bench/modal_bench.py: the client side closes idle connections first (gVisor TIME_WAIT trap)
                       VLLM_HTTP_TIMEOUT_KEEP_ALIVE=SERVER_KEEP_ALIVE_S,
                       UCX_PROTO_INFO="y"))  # UCX logs the protocol it picks
        ok = (_ready(8001, srv.procs, recipe["ready_s"])
              and _ready(8002, srv.procs, max(5, recipe["ready_s"] - (time.time() - t_start1))))
        p1["servers_ready"] = ok
        p1["servers_ready_s"] = round(time.time() - t_start1)
        save()
        if ok:
            srv.start("proxy", [recipe["python"], recipe["proxy"], "--port", "8192", "--prefiller-hosts", "127.0.0.1",
                                "--prefiller-ports", "8001", "--decoder-hosts", "127.0.0.1", "--decoder-ports", "8002"],
                      recipe["env"])
            p1["proxy_ready"] = _ready(8192, srv.procs, 60, "/healthcheck")
            p1["simple_prompt"] = _simple_prompt("http://127.0.0.1:8192/v1", TRIAL_TIMEOUT_S)
            save()
            budget = int(deadline - time.time()) - 900  # phase (2) keeps 900 s
            if not p1["simple_prompt"]["ok"]:
                p1["lm_eval"] = {"skipped": "the trial request failed"}
            elif budget < 180:
                p1["lm_eval"] = {"skipped": "deadline"}
            else:
                p1["lm_eval"] = _lm_eval("http://127.0.0.1:8192/v1", os.path.join(out, "lm_eval_disagg"), budget, recipe)
            m_decode, m_prefill = _metrics(8002), _metrics(8001)
            for name, text in (("metrics_decode.txt", m_decode), ("metrics_prefill.txt", m_prefill)):
                with open(os.path.join(out, name), "w") as f:
                    f.write(text)
            p1["nixl_decode"], p1["nixl_prefill"] = _nixl_counts(m_decode), _nixl_counts(m_prefill)
            nd = p1["nixl_decode"]
            if nd["bytes"] and nd["xfer_seconds"]:  # the transfer rate, for information
                p1["nixl_GB_per_s"] = round(nd["bytes"] / nd["xfer_seconds"] / 1e9, 3)
    finally:
        try:
            srv.stop()
        finally:
            p1["not_stopped"] = srv.not_stopped
            save()
    # (2) normal: the same server without the connector and without the NIXL variables, on GPU 0
    if p1.get("servers_ready") and not (p1.get("simple_prompt") or {}).get("ok"):
        s["phases"]["normal"] = {"skipped": "the trial request failed after both servers started"}
    elif deadline - time.time() < 600:
        s["phases"]["normal"] = {"skipped": "less than 600 s left"}
    elif recipe["gpu"] and not _gpu0_empty(s):
        s["phases"]["normal"] = {"skipped": "GPU 0 still holds memory after 120 s"}
    else:
        p2 = s["phases"]["normal"] = {}
        srv = Servers(out)
        try:
            t_start2 = time.time()
            # as bench/modal_bench.py: the client side closes idle connections first (gVisor TIME_WAIT trap)
            env = dict(recipe["env"], CUDA_VISIBLE_DEVICES="0", VLLM_HTTP_TIMEOUT_KEEP_ALIVE=SERVER_KEEP_ALIVE_S)
            srv.start("normal", recipe["serve"] + ["--port", "8001"], env)
            ok = _ready(8001, srv.procs, min(recipe["ready_s"], max(5, deadline - time.time())))
            p2["servers_ready"] = ok
            p2["servers_ready_s"] = round(time.time() - t_start2)
            save()
            if ok:
                budget = int(deadline - time.time())
                if budget < 180:
                    p2["lm_eval"] = {"skipped": "deadline"}
                else:
                    p2["lm_eval"] = _lm_eval("http://127.0.0.1:8001/v1", os.path.join(out, "lm_eval_normal"), budget,
                                             recipe)
        finally:
            try:
                srv.stop()
            finally:
                p2["not_stopped"] = srv.not_stopped
                save()
    # the rule written before the run, from the saved files
    s["rule"] = rule(out, s)
    save()


def _saver(s, out, sink, every_s=90):
    """save() writes summary.json, then calls sink (the probe: a copy of the run folder to the volume); it never raises
    (bench/modal_bench.py's _save). It runs at once (proof on the volume, versions included), then every every_s
    seconds in the background (none if every_s is None); the caller sets the returned event before its last save()."""
    lock = threading.Lock()

    def save():
        """Write summary.json and copy the run folder to the volume; never raises (bench/modal_bench.py's _save)."""
        with lock:
            try:
                s["end"] = time.strftime("%Y-%m-%d %H:%M:%S")
                text = json.dumps(s, indent=1)
                with open(os.path.join(out, "summary.json"), "w") as f:
                    f.write(text)
                sink()
            except Exception as e:  # noqa: BLE001
                s.setdefault("save_errors", []).append(repr(e)[:300])

    stop_saver = threading.Event()

    def saver():
        while not stop_saver.wait(every_s):
            save()

    save()  # proof on the volume at once, versions included
    if every_s:
        threading.Thread(target=saver, daemon=True).start()
    return save, stop_saver


def _copy(src, run_id):
    dst = os.path.join("/results/runs", run_id)
    os.makedirs(dst, exist_ok=True)
    subprocess.run(["cp", "-r", src + "/.", dst], check=False)
    RESULTS.commit()


def _preflight(s):
    """Before any server: the model's revision, NIXL's version and a copy of step 1's datasets with the
    gsm8k snapshot found, all kept in the summary; returns an error text, or None."""
    from importlib import metadata
    mark = os.path.join(MODEL_DIR, "REVISION_OK")
    s["model_revision"] = open(mark).read().strip() if os.path.exists(mark) else None
    s["nixl_versions"] = {}
    for name in ("nixl", "nixl-cu12", "nixl-cu13"):
        try:
            s["nixl_versions"][name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            s["nixl_versions"][name] = None
    s["eval_data_copy"] = _sh("cp -r %s %s" % (EVAL_HF_HOME, LOCAL_HF_HOME), timeout=600)
    s["gsm8k_snapshots"] = sorted(os.listdir(GSM8K_SNAPSHOTS)) if os.path.isdir(GSM8K_SNAPSHOTS) else []
    if s["model_revision"] != MODEL_REVISION:
        return "model revision %s, not %s" % (s["model_revision"], MODEL_REVISION)
    if s["nixl_versions"]["nixl"] != NIXL_PINNED:
        return "nixl %s in the image, not %s" % (s["nixl_versions"]["nixl"], NIXL_PINNED)
    if s["eval_data_copy"]["rc"] != 0 or not s["gsm8k_snapshots"]:
        return "no gsm8k snapshot in a copy of %s" % EVAL_HF_HOME
    return None


@APP.function(image=image_probe, gpu="B200:2", cpu=32, memory=262144, timeout=TIMEOUT_S, single_use_containers=True,
              volumes={"/models": MODELS, "/results": RESULTS})
def probe(run_id):
    t0 = time.time()
    if os.path.exists(os.path.join("/results/runs", run_id)):  # before anything is written
        return {"run_id": run_id, "error": "runs/%s already exists on the volume: nothing started" % run_id}
    out = "/tmp/probe"
    os.makedirs(out, exist_ok=True)
    s = {"run_id": run_id, "part": "probe", "start": time.strftime("%Y-%m-%d %H:%M:%S"), "versions": [
        _sh("python3 -m pip show nixl vllm lm_eval | grep -E '^(Name|Version)'"), _sh("nvidia-smi -L"),
        _sh("nvidia-smi topo -m")]}
    save, stop_saver = _saver(s, out, lambda: _copy(out, run_id))
    try:
        hung = [v["cmd"] for v in s["versions"] if v["cmd"].startswith("nvidia-smi") and v["rc"] == "timeout"]
        err = ("%s did not answer within 120 s" % " and ".join(hung)) if hung else _preflight(s)
        if err:
            s["error"] = err + ": nothing started"
            return s
        _chain(s, out, save, {"serve": ["vllm", "serve", MODEL_DIR, *COMMON_ARGS], "python": "python3",
                              "proxy": PROXY, "lm_eval": ["lm_eval"], "tokenizer": MODEL_DIR,
                              "hf_home": LOCAL_HF_HOME, "env": {}, "limit": LIMIT, "ready_s": 1200, "gpu": True,
                              "deadline": t0 + TIMEOUT_S - 300})
    except Exception:  # noqa: BLE001  kept in the summary, which the finally saves
        s["error"] = traceback.format_exc()[-3000:]
    finally:
        stop_saver.set()
        save()
    return s


def _dry_cases(s, out, save, cases, base):
    """Each case: the probe's chain against fake servers (fake_vllm_server.py --case <case>), then its result against
    the one expected (DRY_CASES). s["dry_run_ok"]: no preflight error and every case of DRY_CASES as expected."""
    s["cases"] = {}
    for case in cases:
        case_out = os.path.join(out, case)
        os.makedirs(case_out, exist_ok=True)
        cs = {"case": case, "start": time.strftime("%Y-%m-%d %H:%M:%S")}
        case_save, _ = _saver(cs, case_out, save, every_s=None)
        env = dict(base["env"], HF_HOME=base["hf_home"], HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1")
        recipe = dict(base, serve=[base["python"], base["fake"], "--case", case, MODEL_DIR, *COMMON_ARGS], env=env,
                    limit=DRY_LIMIT, ready_s=120, gpu=False, deadline=time.time() + DRY_CASE_S)
        try:
            _chain(cs, case_out, case_save, recipe)
        except Exception:  # noqa: BLE001
            cs["error"] = traceback.format_exc()[-3000:]
            case_save()
        r = cs.get("rule") or {}
        want = DRY_CASES[case]
        false = sorted(k for k in ("a_all_answered", "b_transfers", "c_accuracy", "floor_ok") if not r.get(k))
        b_false = sorted(k for k, v in (r.get("details") or {}).get("b_checks", {}).items() if not v)
        skipped = "skipped" in (cs.get("phases") or {}).get("normal", {})
        s["cases"][case] = {"expected": want["verdict"], "verdict": r.get("verdict"), "false": false,
                            "b_false": b_false, "normal_skipped": skipped,
                            "strict": (r.get("details") or {}).get("strict"), "error": cs.get("error"),
                            "as_expected": (r.get("verdict") == want["verdict"] and false == want["false"]
                                            and (want["b_false"] is None or b_false == want["b_false"])
                                            and skipped == want.get("normal_skipped", False))}
        save()
    s["dry_run_ok"] = (not s.get("preflight_error") and set(cases) == set(DRY_CASES)
                       and all(c["as_expected"] for c in s["cases"].values()))


@APP.function(image=image_dry, cpu=4, memory=8192, timeout=3600, single_use_containers=True,
              volumes={"/models": MODELS, "/results": RESULTS})
def dry_run(run_id, cases):
    if os.path.exists(os.path.join("/results/runs", run_id)):  # before anything is written
        return {"run_id": run_id, "error": "runs/%s already exists on the volume: nothing started" % run_id}
    out = "/tmp/dry"
    os.makedirs(out, exist_ok=True)
    s = {"run_id": run_id, "part": "dry_run", "start": time.strftime("%Y-%m-%d %H:%M:%S"),
         "versions": [_sh("python3 -m pip show nixl vllm lm_eval | grep -E '^(Name|Version)'")]}
    save, stop_saver = _saver(s, out, lambda: _copy(out, run_id))
    try:
        s["preflight_error"] = _preflight(s)  # what the probe would check; the cases need neither the model nor NIXL
        _dry_cases(s, out, save, cases, {"python": "python3", "fake": FAKE, "proxy": PROXY, "lm_eval": ["lm_eval"],
                                         "tokenizer": MODEL_DIR, "hf_home": LOCAL_HF_HOME, "env": {}})
    finally:
        stop_saver.set()
        save()
    return {k: s.get(k) for k in ("run_id", "preflight_error", "model_revision", "nixl_versions", "gsm8k_snapshots",
                                  "cases", "dry_run_ok", "save_errors")}


@APP.local_entrypoint()
def main(run_id: str, part: str = "check_image"):
    if not RUN_ID.match(run_id):
        raise SystemExit("bad run id")
    if part == "check_image":
        print(json.dumps(check_image.remote(), indent=1))
    elif part == "dry_run":
        print(json.dumps(dry_run.remote(run_id, list(DRY_CASES)), indent=1))
    elif part == "probe":
        print(json.dumps(probe.remote(run_id), indent=1))
    else:
        raise SystemExit("part must be check_image, dry_run or probe")


def _ports_free(ports):
    """On the PC, the dry run's ports must be free (another program's server would answer in place of the fakes); as
    the servers do, SO_REUSEADDR lets the bind through connections left in TIME_WAIT, so only a listening socket counts."""
    import socket
    busy = []
    for port in ports:
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("127.0.0.1", port))
            except OSError:
                busy.append(port)
    return busy


def _local(argv):
    """The PC side, without Modal: the same dry run (`dry-run`), or the rule again from a run folder (`rule`)."""
    import argparse
    ap = argparse.ArgumentParser(prog="nixl_probe.py", description="nixl_probe.py on the PC, without Modal")
    sub = ap.add_subparsers(dest="what", required=True)
    d = sub.add_parser("dry-run", help="the dry run (fake servers, vLLM's proxy, lm-eval, the rule) on this PC")
    d.add_argument("--python", required=True, help="python of a venv with lm-eval[api] 0.4.13, fastapi, uvicorn, "
                                                   "httpx, prometheus_client, datasets, transformers")
    d.add_argument("--lm-eval", required=True, help="that venv's lm_eval command")
    d.add_argument("--tokenizer", required=True, help="a folder with the model's tokenizer files")
    d.add_argument("--hf-home", required=True, help="an HF_HOME that holds openai/gsm8k (main)")
    d.add_argument("--out", required=True, help="a new folder for the files")
    d.add_argument("--cases", nargs="+", default=list(DRY_CASES), choices=list(DRY_CASES))
    r = sub.add_parser("rule", help="the rule again, from a run folder (or a dry-run case folder)")
    r.add_argument("folder")
    a = ap.parse_args(argv)
    if a.what == "rule":
        print(json.dumps(rule(a.folder), indent=1))
        return
    busy = _ports_free([5559, 6000, 8001, 8002, 8192])
    if busy:
        raise SystemExit("ports in use on this PC: %s" % busy)
    if os.path.exists(a.out):
        raise SystemExit("%s already exists: give a new folder" % a.out)
    os.makedirs(a.out)
    here = os.path.dirname(os.path.abspath(__file__))
    s = {"run_id": "pc", "part": "dry_run on the PC", "start": time.strftime("%Y-%m-%d %H:%M:%S"),
         "preflight": "not run on the PC (no volume, no NIXL)"}
    save, stop_saver = _saver(s, a.out, lambda: None)
    try:
        _dry_cases(s, a.out, save, a.cases, {
            "python": a.python, "fake": os.path.join(here, "fake_vllm_server.py"),
            "proxy": os.path.join(here, "vllm_v0.34.0", "toy_proxy_server.py"), "lm_eval": [a.lm_eval],
            "tokenizer": a.tokenizer, "hf_home": a.hf_home, "env": {"PYTHONDONTWRITEBYTECODE": "1"}})
    finally:
        stop_saver.set()
        save()
    print(json.dumps({k: s.get(k) for k in ("cases", "dry_run_ok")}, indent=1))


if __name__ == "__main__":
    _local(sys.argv[1:])
