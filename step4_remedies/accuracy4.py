"""step4_remedies: the separation's accuracy test, as the NIXL probe ran it (step4_remedies/nixl_probe.py, with the
probe's rule), with step 4's serving settings: the probe's scope said "a yes covers eager mode only; step 4 has its
own correctness check with its serving settings". The functions below
are the probe's (nixl_probe.py: _simple_prompt, _lm_eval, _lm_eval_result, _extracted, _total, _nixl_counts, rule), copied
with these changes only: the requests go through step 4's router (the separated mode for the separation, step 2's for
the reference) instead of vLLM's toy proxy; lm-eval's results and samples are copied to the block folder's top level
(step 2's Block.save keeps a block folder's files, not its sub-folders); the rule reads a block of the separation and a
block of step 2's setup, each its own folder, instead of one probe folder.
In a container (modal_remedies, block kind "accuracy"): copy_gsm8k, simple_prompt, lm_eval, metrics. On the PC: rule.
Usage on the PC: python3 -I -B accuracy4.py <separation's accuracy block folder> <step 2 setup's accuracy block folder>"""
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request

LIMIT = 200  # gsm8k questions per phase
TOLERANCE = 0.05  # rule (c): vLLM's test_accuracy.py one-sided tolerance (RTOL)
FLOOR = 0.5  # under this accuracy on step 2's setup, the test is inconclusive
TRIAL_TIMEOUT_S = 180
EVAL_HF_HOME = "/models/eval_data/hf_home"  # the lm-eval datasets on the models' volume, only read
LOCAL_HF_HOME = "/tmp/hf_home"
SIMPLE_PROMPT = ("The best part about working on vLLM is that I got to meet so many people across "
                 "various different organizations like UCB, Google, and Meta which means")  # test_accuracy.py
FAILED_REQUEST = re.compile(r"API request failed|Retry attempt|retrying", re.IGNORECASE)
SAMPLE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+(\S+)")
LABEL = re.compile(r'(\w+)="((?:[^"\\]|\\.)*)"')
RESULTS_FILE = "lm_eval_results.json"
SAMPLES_FILE = "lm_eval_samples_gsm8k.jsonl"
BEFORE = "metrics_%d_before.txt"  # a copy's /metrics just before the trial request


def copy_gsm8k(src=EVAL_HF_HOME, dst=LOCAL_HF_HOME):
    """step 1's datasets copied to the container's disk (nothing is written in the models' volume)."""
    if not os.path.isdir(dst):
        shutil.copytree(src, dst)
    return sorted(os.listdir(os.path.join(dst, "hub"))) if os.path.isdir(os.path.join(dst, "hub")) else []


def simple_prompt(base_url, timeout_s=TRIAL_TIMEOUT_S, served="super"):
    """One completion before lm-eval, as test_accuracy.py's run_simple_prompt; through the separation, it carries the
    first NIXL handshake and transfer."""
    body = json.dumps({"model": served, "prompt": SIMPLE_PROMPT, "max_tokens": 16, "temperature": 0}).encode()
    req = urllib.request.Request(base_url + "/completions", data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as r:
            out = json.loads(r.read().decode())
        return {"ok": bool(out.get("choices")), "s": round(time.time() - t0, 1),
                "text": out["choices"][0]["text"][:200] if out.get("choices") else None}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "s": round(time.time() - t0, 1), "error": repr(e)[:300]}


def lm_eval(base_url, block_dir, timeout_s, tokenizer, cmd0=("lm_eval",), hf_home=LOCAL_HF_HOME, run=subprocess.run,
            limit=LIMIT):
    """vLLM's accuracy test (test_accuracy.py, non-chat branch, 100 requests in flight), limited to the first `limit`
    questions, offline from hf_home; its output folder is block_dir/lm_eval, its log block_dir/lm_eval.log, and its
    results and samples files are copied to block_dir's top level."""
    out_dir = os.path.join(block_dir, "lm_eval")
    cmd = list(cmd0) + [
        "--model", "local-completions", "--model_args",
        "model=super,base_url=%s/completions,num_concurrent=100,tokenized_requests=False,tokenizer=%s"
        % (base_url, tokenizer),
        "--tasks", "gsm8k", "--num_fewshot", "5", "--limit", str(limit), "--output_path", out_dir, "--log_samples"]
    env = dict(os.environ, HF_HOME=hf_home, HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", LMEVAL_LOG_LEVEL="INFO")
    with open(out_dir + ".log", "w") as log:
        log.write("$ " + " ".join(cmd) + "\n")
        log.flush()
        try:
            rc = run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=timeout_s, env=env).returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    found = _found(out_dir, "results", ".json")
    if len(found) == 1:
        shutil.copyfile(found[0], os.path.join(block_dir, RESULTS_FILE))
    samples = _found(out_dir, "samples_gsm8k", ".jsonl")
    if len(samples) == 1:
        shutil.copyfile(samples[0], os.path.join(block_dir, SAMPLES_FILE))
    return dict(lm_eval_result(block_dir, rc), results_files_found=len(found))


def _found(folder, prefix, suffix):
    return sorted(os.path.join(d, f) for d, _, fs in os.walk(folder) for f in fs
                  if f.startswith(prefix) and f.endswith(suffix))


def lm_eval_result(block_dir, rc):
    """lm-eval's result read back from the block folder's copy: strict match and n-samples, when it exited with 0."""
    path = os.path.join(block_dir, RESULTS_FILE)
    r = {"rc": rc}
    if rc != 0 or not os.path.exists(path):
        return r
    with open(path) as f:
        res = json.load(f)
    g = res["results"]["gsm8k"]
    r.update(strict=g.get("exact_match,strict-match"), strict_stderr=g.get("exact_match_stderr,strict-match"),
             n_samples=res.get("n-samples", {}).get("gsm8k", {}))
    return r


def extracted(block_dir):
    """doc_id -> the answer extracted by the strict-match filter, from the samples file."""
    path = os.path.join(block_dir, SAMPLES_FILE)
    if not os.path.exists(path):
        return None
    got = {}
    with open(path) as f:
        for line in f:
            e = json.loads(line)
            if e.get("filter") == "strict-match":
                got[e["doc_id"]] = e["filtered_resps"]
    return got


def metrics(port):
    try:
        with urllib.request.urlopen("http://127.0.0.1:%d/metrics" % port, timeout=10) as r:
            return r.read().decode()
    except OSError as e:
        return "unreadable: %r" % e


def total(text, name, **labels):
    """Sum of the samples of `name` whose labels include `labels`, in a /metrics text; None when there is none."""
    found = None
    for line in text.splitlines():
        m = SAMPLE.match(line)
        if m and m.group(1) == name:
            got = dict(LABEL.findall(m.group(2) or ""))
            if all(got.get(k) == v for k, v in labels.items()):
                found = (found or 0.0) + float(m.group(3))
    return found


def nixl_counts(text):
    """The counters the rule reads, from one server's /metrics text (vLLM 0.34.0: nixl/stats.py lines 187-285,
    v1/metrics/loggers.py lines 756-819); None means absent, so unreadable."""
    def t(name, **labels):
        return total(text, name, **labels)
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


def counts_rise(block_dir, port):
    """The rise of the rule's counters on one copy over the test (the trial request and lm-eval): its /metrics at
    the end less its /metrics just before the trial request, which already holds the start checks' five questions
    (asked to each copy without the router, so read locally by the copy that writes). A counter absent at the end
    stays absent; without the file of before, the counters count from the server's start."""
    after = nixl_counts(_read(os.path.join(block_dir, "metrics_%d.txt" % port)))
    before = nixl_counts(_read(os.path.join(block_dir, BEFORE % port)))
    return {k: (None if v is None else v - (before[k] or 0.0)) for k, v in after.items()}


def before_read(block_dir, port):
    """Whether the copy's /metrics of before the trial request was written and read (else the rule counts that copy
    from its server's start: the start checks' questions are then in its counts, which is more severe, never milder)."""
    text = _read(os.path.join(block_dir, BEFORE % port))
    return bool(text.strip()) and not text.startswith("unreadable:")


def _read(path):
    try:
        with open(path, errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def rule(pd_dir, normal_dir):
    """The probe's rule on the separation's accuracy block (pd_dir: summary.json "accuracy",
    metrics_<port>.txt of its two copies, the copy that reads first) and on the reference, step 2's setup (normal_dir)."""
    def j(d):
        try:
            with open(os.path.join(d, "summary.json")) as f:
                return json.load(f).get("accuracy") or {}
        except OSError:
            return {}
    d, n = j(pd_dir), j(normal_dir)
    limit = d.get("limit", LIMIT)
    de = lm_eval_result(pd_dir, (d.get("lm_eval") or {}).get("rc"))
    ne = lm_eval_result(normal_dir, (n.get("lm_eval") or {}).get("rc"))
    ports = d.get("ports") or [8001, 8002]
    P = counts_rise(pd_dir, ports[0])
    D = counts_rise(pd_dir, ports[-1])
    log = _read(os.path.join(pd_dir, "lm_eval.log"))
    failed_lines = [line.strip()[:300] for line in log.splitlines() if FAILED_REQUEST.search(line)]

    def zero(*values):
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
    under = [name for name, e in (("normal", ne),) if e.get("strict") is not None and e["strict"] < FLOOR]
    r["floor_ok"] = not under
    trial_failed = bool(d) and not (d.get("trial_request") or {}).get("ok")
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
                    "limit": limit,
                    "before_read": {"prefill": before_read(pd_dir, ports[0]), "decode": before_read(pd_dir, ports[-1])}}
    a1, a2 = extracted(pd_dir), extracted(normal_dir)
    if a1 is not None and a2 is not None:
        r["information"] = {"same_extracted_answer": sum(1 for k in a1 if k in a2 and a1[k] == a2[k]),
                            "questions_in_both": len(set(a1) & set(a2))}
    return r


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    print(json.dumps(rule(sys.argv[1], sys.argv[2]), indent=1, sort_keys=True))
