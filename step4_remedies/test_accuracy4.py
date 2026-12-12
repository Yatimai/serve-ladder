"""step4_remedies: accuracy4.py on the PC (no Modal, no GPU): its lm-eval call with a fake lm-eval, and its rule (the NIXL
probe's) on fabricated block folders.
| case | what happens | what must come out |
|---|---|---|
| lm-eval call | a fake lm-eval writes its results and samples in nested folders | the command of the probe (local-completions through the router, gsm8k, 5-shot, 200, 100 in flight); the files copied to the block's top level; strict and n-samples read |
| passes | 200 answered, transfers on the copy that writes, none failed, accuracy 0.90 against 0.92 | passes |
| accuracy drop | 0.80 against 0.92 (beyond the tolerance of 0.05) | fails, c_accuracy false |
| no transfer | the copy that writes counts no NIXL transfer | fails, b_transfers false |
| a failed transfer | one failure on the copy that writes | fails |
| reference under the floor | the reference at 0.40 | inconclusive |
| a retried request | lm-eval's log says it retried | fails |
| the trial request failed | no lm-eval on the separation | fails (not answered), the reference not needed |
| the rise of the counters | the copy that writes holds, before the trial request, the start checks' five questions (151 tokens read locally, 5 requests) | 1 and 2 tokens read locally per transferred request pass (201 and 402 for 201), 403 fails; without the file of before, or with one that cannot be read, the rule counts from the start (fails) and says so (before_read) |
Planted defect, run on the three cases of the rise: the file of before ignored (the counters read from the start).
Usage: python3 -I -B test_accuracy4.py <empty work dir>"""
import json
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import accuracy4 as j4  # noqa: E402


def metrics_text(transfers=200, failed=0, local=200, finished=200, external=500000):
    return "\n".join([
        "vllm:nixl_xfer_time_seconds_count %s" % transfers, "vllm:nixl_xfer_time_seconds_sum 10.0",
        "vllm:nixl_bytes_transferred_sum 1e10", "vllm:nixl_num_failed_transfers_total %s" % failed,
        "vllm:nixl_num_kv_expired_reqs_total 0", "vllm:nixl_num_notifications_after_expiry_total 0",
        'vllm:prompt_tokens_by_source_total{source="external_kv_transfer"} %s' % external,
        'vllm:prompt_tokens_by_source_total{source="local_compute"} %s' % local,
        'vllm:request_success_total{finished_reason="length"} %s' % finished,
        'vllm:request_success_total{finished_reason="error"} 0', 'vllm:request_success_total{finished_reason="abort"} 0'])


def block(root, strict, pd=True, transfers=200, failed=0, retried=False, trial_ok=True, effective=200, local=200,
          finished=200, before=None):
    os.makedirs(root)
    jj = {"limit": 200, "ports": [8001, 8002], "trial_request": {"ok": trial_ok}}
    if trial_ok:
        jj["lm_eval"] = {"rc": 0}
        with open(os.path.join(root, j4.RESULTS_FILE), "w") as f:
            json.dump({"results": {"gsm8k": {"exact_match,strict-match": strict}},
                       "n-samples": {"gsm8k": {"original": 1319, "effective": effective}}}, f)
        with open(os.path.join(root, "lm_eval.log"), "w") as f:
            f.write("INFO done\n" + ("Retry attempt 1\n" if retried else ""))
    else:
        jj["lm_eval"] = {"skipped": "the trial request failed"}
    with open(os.path.join(root, "summary.json"), "w") as f:
        json.dump({"accuracy": jj}, f)
    if pd:
        with open(os.path.join(root, "metrics_8001.txt"), "w") as f:
            f.write(metrics_text(transfers=0, local=200 * 4000, external=0))
        with open(os.path.join(root, "metrics_8002.txt"), "w") as f:
            f.write(metrics_text(transfers=transfers, failed=failed, local=local, finished=finished))
        if before is not None:  # each copy's /metrics just before the trial request (modal_remedies._accuracy)
            for port in (8001, 8002):
                with open(os.path.join(root, j4.BEFORE % port), "w") as f:
                    f.write(before)
    return root


def main():
    work = sys.argv[1]
    if os.listdir(work):
        raise SystemExit("the work folder must be empty")
    checks = []

    def check(name, ok, *d):
        checks.append((name, bool(ok), d))
    # the lm-eval call, with a fake lm-eval
    seen = {}

    def fake_run(cmd, stdout=None, stderr=None, timeout=None, env=None):
        seen["cmd"], seen["env"] = cmd, env
        out = cmd[cmd.index("--output_path") + 1]
        nested = os.path.join(out, "super")
        os.makedirs(nested)
        with open(os.path.join(nested, "results_2026.json"), "w") as f:
            json.dump({"results": {"gsm8k": {"exact_match,strict-match": 0.9}},
                       "n-samples": {"gsm8k": {"original": 1319, "effective": 200}}}, f)
        with open(os.path.join(nested, "samples_gsm8k_2026.jsonl"), "w") as f:
            f.write(json.dumps({"doc_id": 0, "filter": "strict-match", "filtered_resps": ["42"]}) + "\n")
        return types.SimpleNamespace(returncode=0)
    b = os.path.join(work, "call")
    os.makedirs(b)
    r = j4.lm_eval("http://127.0.0.1:8000/v1", b, 600, tokenizer="/models/m", run=fake_run)
    cmd = seen["cmd"]
    check("lm-eval call: the probe's command through the router", cmd[cmd.index("--model") + 1] == "local-completions"
          and "base_url=http://127.0.0.1:8000/v1/completions,num_concurrent=100" in cmd[cmd.index("--model_args") + 1]
          and cmd[cmd.index("--tasks") + 1] == "gsm8k" and cmd[cmd.index("--num_fewshot") + 1] == "5"
          and cmd[cmd.index("--limit") + 1] == "200" and seen["env"]["HF_HUB_OFFLINE"] == "1", cmd)
    check("lm-eval call: results and samples copied to the block's top level, strict and n-samples read",
          os.path.exists(os.path.join(b, j4.RESULTS_FILE)) and os.path.exists(os.path.join(b, j4.SAMPLES_FILE))
          and r.get("strict") == 0.9 and r.get("n_samples", {}).get("effective") == 200, r)
    # the rule
    ref = block(os.path.join(work, "ref"), 0.92, pd=False)
    cases = (("passes", dict(strict=0.90), "passes", None),
             ("accuracy drop", dict(strict=0.80), "fails", "c_accuracy"),
             ("no transfer", dict(strict=0.90, transfers=0), "fails", "b_transfers"),
             ("a failed transfer", dict(strict=0.90, failed=1), "fails", "b_transfers"),
             ("a retried request", dict(strict=0.90, retried=True), "fails", "b_transfers"),
             ("the trial request failed", dict(strict=None, trial_ok=False), "fails", "a_all_answered"))
    for name, kw, verdict, false_key in cases:
        pd = block(os.path.join(work, name.replace(" ", "_")), **kw)
        r = j4.rule(pd, ref)
        check("rule: %s: %s" % (name, verdict), r["verdict"] == verdict and (false_key is None or r[false_key] is False),
              r["verdict"], {k: r[k] for k in ("a_all_answered", "b_transfers", "c_accuracy", "floor_ok")})
    low = block(os.path.join(work, "ref_low"), 0.40, pd=False)
    r = j4.rule(block(os.path.join(work, "under_floor"), 0.38), low)
    check("rule: reference under the floor: inconclusive", r["verdict"] == "inconclusive", r["verdict"])
    # the rule reads the rise of the counters over the test. Before the trial request the copy that writes holds
    # the start checks' five questions: 151 prompt tokens read locally, 5 requests, no transfer
    start = metrics_text(transfers=0, local=151, finished=5, external=0)

    def rise(tag, per_request, before=start):
        pd = block(os.path.join(work, "rise_" + tag), 0.90, transfers=201, local=151 + per_request * 201 + (
            1 if tag == "over" else 0), finished=206, before=before)
        r = j4.rule(pd, ref)
        return r["verdict"], r["details"]["b_checks"]["d_local_compute"], r["details"]["decode"]["local_compute"], \
            r["details"]["before_read"]["decode"]

    def rise_cases(tag):
        return (rise(tag + "one", 1), rise(tag + "two", 2), rise(tag + "over", 2))
    got = rise_cases("")
    check("rule: the rise of the counters: 201 and 402 tokens read locally for 201 requests pass, 403 fails; "
          "the file of before is said read", got == (("passes", True, 201.0, True), ("passes", True, 402.0, True),
                                                     ("fails", False, 403.0, True)), got)
    got_none = rise("nofile", 2, before=None)
    got_bad = rise("unreadable", 2, before="unreadable: OSError()")
    check("rule: without the file of before, or with one that cannot be read, the rule counts from the server's "
          "start (553 for 206: fails) and says the file was not read",
          got_none == ("fails", False, 553.0, False) and got_bad == ("fails", False, 553.0, False), got_none, got_bad)
    real_rise = j4.counts_rise
    j4.counts_rise = lambda d, port: j4.nixl_counts(j4._read(os.path.join(d, "metrics_%d.txt" % port)))
    try:
        planted = rise_cases("planted_")
    finally:
        j4.counts_rise = real_rise
    check("planted defect seen: the file of before ignored (the counters read from the server's start)",
          planted != got and planted[1][0] == "fails", planted)
    for c in checks:
        print("%-90s %s %s" % (c[0], "ok" if c[1] else "FAILED", " ".join(str(x)[:300] for x in c[2]) if not c[1] else ""))
    print("%d checks, %d failed" % (len(checks), sum(not c[1] for c in checks)))
    sys.exit(0 if all(c[1] for c in checks) else 1)


if __name__ == "__main__":
    main()
