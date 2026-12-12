"""step2_cost: test, without Modal and without a GPU, the parts of modal_cost.py that decide something before or during a
paid run. Each group of checks is a function of the module, so that planted
defects can be run against it (end of the file).
  settings: machine 1's settings (those of the copy's run_summary.json) accepted; derived from step 1's frozen settings (the options line
            of step 1 but the length and the port); the refusals (GPU memory, MoE kernel, speculative decoding, unknown
            setup or kind, margin or exit block without a search nor margin loads, the gap off a margin block
            or twice, inconsistent margin loads, texts not 16 sets with md5, router policy or version, start checks
            with a port, a reasoning parser half given, GPU sampler period, a missing key, margin step, search bounds);
  check of a level: failed requests, lengths, lag on raw values (as November); duration of a long level; speed names;
            per-copy counts; the five questions (step 1's);
  start checks: the kernels rule equal to step 1's (modal_nemo_eval.kernels_as_expected) on five cases; the failures
            named per check;
  margin loads: L 3.36, 4.00, 4.76 give Lp and Lpp; the exit door: a run failed at Lp in a
            finished margin or search block opens it, a failure at L or in an unfinished block does not, a search's
            level run again counts by its last attempt, the settings' door_open opens it, no loads closes it;
  router: power_of_two refused below 0.1.17, its command, its "Power-of-two selection" lines read with their
            colour codes, the error filter;
  the plugin's proof: the expected line with a set (md5 of the set's first n lines) and without one, any
            other or missing or double line refused;
  text sets: level k takes set k; a 17th set or more lines than a set holds stops the machine
            (TextsExhausted);
  the inputs at the container's start: trace, marker, reasoning parser, meta and sets, each named when wrong;
  the client: the plugin installed before vLLM's main, the set given to the client through its variable only for a
            level with texts (never inherited by a level of random tokens);
  the blocks: margin (L then Lp), margin with the gap (then random, texts, texts, random at L), exit (Lpp), their
            roles and traffics; a late long level runs once more, two late or failed requests break the block; the
            search sets the margin loads; the fingerprint then warm-ups; a block run again, and
            TextsExhausted never run again; the md5 of the six code files.
Usage (with the modal client installed, nothing is sent to Modal):
  python3 -I -B test_cost_parts.py <new trace.jsonl> <machine 1's run_summary.json> <empty work dir>
      (exit code 0 if every check holds)
"""
import ast
import copy
import gzip
import hashlib
import json
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import modal_cost as mc  # noqa: E402

ROOT = os.path.join(HERE, "..")
LOADS = {"L": 4.0, "H": 3.36, "Lp": 4.76, "Lpp": 5.66}


def fake_result(trace, n, m, lag_ms=0.0, late_at=None, late_ms=150.0, error_at=None, wrong_length_at=None):
    t0 = 1000.0
    starts = [t0 + (t["timestamp"] - trace[0]["timestamp"]) * m + lag_ms / 1000 for t in trace[:n]]
    if late_at is not None:
        for i in (late_at if isinstance(late_at, list) else [late_at]):
            starts[i] += late_ms / 1000
    errors = ["" for _ in range(n)]
    if error_at is not None:
        errors[error_at] = "boom"
    outs = [t["output_length"] for t in trace[:n]]
    if wrong_length_at is not None:
        outs[wrong_length_at] += 1
    return {"errors": errors, "input_lens": [t["input_length"] for t in trace[:n]], "output_lens": outs,
            "start_times": starts}


class Ctx:
    def __init__(self, trace, sdir, work):
        self.trace = mc._trace_times(trace)
        self.trace_path, self.sdir, self.work = trace, sdir, work
        with open(sdir) as f:  # machine 1's run_summary.json (the copy): its settings, its blocks' names dropped
            s = json.load(f)["settings"]
        s["schedule"] = [{k: v for k, v in spec.items() if k != "block"} for spec in s["schedule"]]
        s.update(name="step2-hybrid-machine1", timeout_s=18000)  # not settings of the result: set here
        self.settings = {"machine 1 (the copy's settings)": s}
        self.s = s


def g_settings(c):
    out = []
    for name, s in c.settings.items():
        errs = mc.check_settings(s, "m2v5_trial_1")
        out.append(("settings accepted: %s" % name, errs == [], errs))
    with open(os.path.join(ROOT, "step1_quality", "nemo_eval_settings_frozen.json")) as f:
        srv = json.load(f)["server"]
    want_args = []
    skip = 0
    for i, a in enumerate(srv["args"]):
        if skip:
            skip -= 1
            continue
        if a in ("--served-model-name", "--port"):
            skip = 1
            continue
        want_args.append("10240" if i and srv["args"][i - 1] == "--max-model-len" else a)
    s = c.s
    model = s["models"][s["setups"]["nvidia-nvfp4-2x1"]["model"]]
    out.append(("settings: the server options are step 1's but the length and the port",
                s["formats"][model["format"]] == want_args, s["formats"][model["format"]]))
    want = dict({k: v for k, v in srv["expected_non_default_args"].items() if k != "port"}, max_model_len=10240)
    out.append(("settings: the expected options line is step 1's but the length and the port",
                s["start_checks"]["expected_non_default_args"] == want
                and s["start_checks"]["kernels_expected"] == srv["kernels_expected"]))

    def refused(change, words):
        bad = copy.deepcopy(s)
        change(bad)
        errs = mc.check_settings(bad, "m2v5_trial_1")
        return any(words in e for e in errs), errs
    fmt = model["format"]
    cases = {
        "GPU memory set": (lambda b: b["formats"][fmt].extend(["--gpu-memory-utilization", "0.9"]), "GPU memory"),
        "KV cache size set": (lambda b: b["formats"][fmt].append("--kv-cache-memory-bytes=1000"), "GPU memory"),
        "MoE kernel set": (lambda b: b["formats"][fmt].extend(["--moe-backend", "triton"]), "MoE kernel"),
        "speculative decoding set": (lambda b: b["formats"][fmt].extend(["--speculative-config", "{}"]),
                                     "speculative decoding"),
        "unknown setup": (lambda b: b["schedule"].append({"setup": "nope", "kind": "search"}), "unknown setup"),
        "unknown kind": (lambda b: b["schedule"].append({"setup": "nvidia-nvfp4-2x1", "kind": "nope"}), "unknown kind"),
        "margin before search": (lambda b: b["schedule"].insert(0, {"setup": "nvidia-nvfp4-2x1", "kind": "margin"}),
                                 "needs a search before it"),
        "exit before search": (lambda b: b["schedule"].insert(0, {"setup": "nvidia-nvfp4-2x1", "kind": "exit"}),
                               "needs a search before it"),
        "the gap on an exit block": (lambda b: b["schedule"][-1].update(gap=True), "end of a margin block"),
        "two gaps": (lambda b: [b["schedule"][1].update(gap=True), b["schedule"][2].update(gap=True)], "at most one"),
        "margin loads not of the step": (lambda b: b.update(margin_loads=dict(LOADS, Lp=4.8)), "Lp must be"),
        "margin loads missing a key": (lambda b: b.update(margin_loads={"L": 4.0}), "exactly L, H, Lp, Lpp"),
        "door_open not true or false": (lambda b: b.update(door_open="yes"), "door_open"),
        "15 text sets": (lambda b: b["texts"].update(sets=b["texts"]["sets"][:15]), "16 sets"),
        "a set's md5 not an md5": (lambda b: b["texts"]["sets"][3].update(md5="xyz"), "16 sets"),
        "lines not a whole number": (lambda b: b["texts"].update(lines=5500.0), "a whole number"),
        "router policy unknown": (lambda b: b["router"].update(policy="random"), "policy"),
        "power_of_two with 0.1.16": (lambda b: b["router"].update(version="0.1.16"), "0.1.17 or later"),
        "router version not the image's": (lambda b: b["router"].update(version="0.1.18"), "the image installs"),
        "start checks with a port": (lambda b: b["start_checks"]["expected_non_default_args"].update(port=8001),
                                     "without the port"),
        "start checks without kernels": (lambda b: b["start_checks"].pop("kernels_expected"), "kernels_expected"),
        "reasoning parser half given": (lambda b: b["models"]["nvidia-nvfp4"].pop("reasoning_parser_md5"),
                                        "go together"),
        "GPU sampler every 10 ms": (lambda b: b.update(gpu_clocks_ms=10), "gpu_clocks_ms"),
        "missing key": (lambda b: b.pop("texts"), "missing settings"),
        "margin step 1.5": (lambda b: b.update(margin_step=1.5), "margin_step"),
        "margin step '1.19'": (lambda b: b.update(margin_step="1.19"), "margin_step"),
        "bad search bounds": (lambda b: b["search"].update(m_start=0.1), "m_min <= m_start"),
        "max_extra_long not a whole number": (lambda b: b["search"].update(max_extra_long=5.0), "a whole number"),
        "two GPUs on a one-GPU container": (lambda b: b.update(gpu="B200"), "must fit"),
    }
    for label, (change, words) in cases.items():
        ok, errs = refused(change, words)
        out.append(("refused: %s" % label, ok, errs))
    out.append(("refused: bad run_id", any("run_id" in e for e in mc.check_settings(s, "Bad Id"))))
    return out


def g_level(c):
    out, trace = [], c.trace
    n, m = 500, 1.0
    r = mc._check_level(fake_result(trace, n, m, lag_ms=2), trace, n, m, True)
    out.append(("level on time", r[0] == 0 and r[1] is True, r))
    r = mc._check_level(fake_result(trace, n, m, late_at=300), trace, n, m, True)
    out.append(("one send 150 ms late: not on time", r[0] == 0 and r[1] is False, r[2]))
    late = list(range(10, n, 20))[:6]
    r = mc._check_level(fake_result(trace, n, m, late_at=late, late_ms=10.004), trace, n, m, True)
    out.append(("p99 of 10.004 ms: not on time (raw values)", r[1] is False, r[2]))
    r = mc._check_level(fake_result(trace, n, m, error_at=7), trace, n, m, True)
    out.append(("one failed request counted", r[0] == 1, r[0]))
    r = mc._check_level(fake_result(trace, n, m, wrong_length_at=3), trace, n, m, True)
    out.append(("wrong length: not as the trace", r[1] is False))
    r = mc._check_level({}, trace, n, m, True)
    out.append(("no result file: every request failed", r[0] == n and r[1] is False))
    p = {"long_min_requests": 4000, "long_min_seconds": 30}
    secs = mc._long_seconds(trace, 4, p)
    within = sum(1 for t in trace if t["timestamp"] * 4 < secs)
    out.append(("long level at m = 4 on the new trace: at least 4,000 requests", within >= 4000 and secs > 30,
                secs, within))
    out.append(("speed names", [mc.fmt_m(x) for x in (1, 1.0, 0.707, 2, 0.25)] == ["1", "1", "0p707", "2", "0p25"]))
    path = os.path.join(c.work, "metrics_samples.jsonl")
    with open(path, "w") as f:
        for t, a, b, ra, rb in ((9.5, 10, 20, 0, 0), (10.5, 12, 21, 5, 7), (11.5, 60, 70, 40, 38),
                                (12.5, 110, 121, 3, 2)):
            for port, done, run in ((8001, a, ra), (8002, b, rb)):
                f.write(json.dumps({"t": t, "port": port, "lines": [
                    'vllm:request_success_total{finished_reason="length"} %d' % done,
                    'vllm:time_to_first_token_seconds_bucket{le="1.0"} 7',
                    'vllm:num_requests_running{model_name="super"} %d' % run]}) + "\n")
        f.write('{"t": 13.0, "port": 8001, "lines": ["vllm:num_req')
    got = mc._per_copy(path, [8001, 8002], 10.0, 12.0)
    out.append(("per copy: finished and most running (bucket lines ignored)", got == {
        "8001": {"finished": 100.0, "max_running": 40.0}, "8002": {"finished": 101.0, "max_running": 38.0}}, got))
    src = open(os.path.join(ROOT, "step1_quality", "modal_nemo_eval.py"), encoding="utf-8").read()
    step1 = next(ast.literal_eval(node.value) for node in ast.walk(ast.parse(src))
                 if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "QUESTIONS" for t in node.targets))
    out.append(("five questions: the same as step 1", [tuple(q) for q in step1] == mc.QUESTIONS))
    return out


def g_start_checks(c):
    out = []
    sys.path.insert(0, os.path.join(ROOT, "step1_quality"))
    import modal_nemo_eval as m1
    want = c.s["start_checks"]["kernels_expected"]
    cases = [{"slow_fallback": False, "moe_backends": ["FLASHINFER_TRTLLM"] * 2, "nvfp4_gemm": [want["nvfp4_gemm"]]},
             {"slow_fallback": False, "moe_backends": ["FLASHINFER_TRTLLM", "TRITON"], "nvfp4_gemm": [want["nvfp4_gemm"]]},
             {"slow_fallback": True, "moe_backends": ["MARLIN"], "nvfp4_gemm": [want["nvfp4_gemm"]]},
             {"slow_fallback": None, "moe_backends": [], "nvfp4_gemm": []},
             {"slow_fallback": False, "moe_backends": ["FLASHINFER_TRTLLM"], "nvfp4_gemm": ["CutlassNvFp4"]}]
    got = [mc.kernels_as_expected(x, want) for x in cases]
    out.append(("start checks: the kernels rule equals step 1's on five cases", got == [
        m1.kernels_as_expected(x, want) for x in cases] == [True, False, False, False, False], got))
    good = {"args_differences": [], "kernels_as_expected": True, "cvt_rs_files": 3, "five_questions_ok": True,
            "reasoning_parser_ok": True}
    out.append(("start checks: a good copy has no failure", mc.copy_start_failures(good) == []))
    named = {"args_differences": ["port: 8002, not 8001"], "kernels_as_expected": False, "cvt_rs_files": 0,
             "five_questions_ok": False, "reasoning_parser_ok": False}
    f = mc.copy_start_failures(named)
    out.append(("start checks: each failure named", len(f) == 5 and "options differ" in f[0] and "kernel" in f[1]
                and "stochastic-rounding" in f[2] and "five questions" in f[3] and "reasoning parser" in f[4], f))
    return out


def g_loads_and_door(c):
    out = []
    got = [mc.loads_from_limit(L, H, 1.19) for L, H in ((3.36, 2.82), (4.0, 3.36), (4.76, 4.0))]
    out.append(("margin loads (Lp, Lpp)", [(x["Lp"], x["Lpp"]) for x in got]
                == [(4.0, 4.76), (4.76, 5.66), (5.66, 6.74)], got))
    s = {"margin_loads": LOADS}

    def st(done, levels):
        return {"blocks_done": done, "block_levels": levels}
    margin_fail_lp = {"1": {"margin": [{"m": 4.0, "holds": True}, {"m": 4.76, "holds": False}]}}
    out.append(("door: a margin run failed at Lp opens it", mc.door_open(s, st([1], margin_fail_lp))))
    out.append(("door: a failure at L only does not", not mc.door_open(s, st([1], {"1": {"margin": [
        {"m": 4.0, "holds": False}, {"m": 4.76, "holds": True}]}}))))
    out.append(("door: a block not finished does not count", not mc.door_open(s, st([], margin_fail_lp))))
    out.append(("door: a late run (holds None) is not a failure", not mc.door_open(s, st([1], {"1": {"margin": [
        {"m": 4.76, "holds": None}, {"m": 4.76, "holds": True}]}}))))
    out.append(("door: a search's level run again counts by its last attempt", not mc.door_open(s, st([0], {"0": {
        "search": [{"m": 4.76, "holds": False}, {"m": 4.0, "holds": True}, {"m": 4.76, "holds": True}]}}))))
    out.append(("door: a search's long level failed at Lp opens it", mc.door_open({}, dict(st([0], {"0": {"search": [
        {"m": 4.76, "holds": False}]}}), margin_loads=LOADS))))
    out.append(("door: the settings' door_open opens it", mc.door_open(dict(s, door_open=True), st([], {}))))
    out.append(("door: no margin loads, closed", not mc.door_open({}, st([1], margin_fail_lp))))
    out.append(("margin loads: the settings' first, then the state's", mc.margin_loads(s, {"margin_loads": {}}) == LOADS
                and mc.margin_loads({}, {"margin_loads": LOADS}) == LOADS and mc.margin_loads({}, {}) is None))
    return out


def g_router(c):
    out = []
    out.append(("router: power_of_two refused below 0.1.17", mc.router_refused("power_of_two", "0.1.16") is not None
                and mc.router_refused("power_of_two", None) is not None
                and mc.router_refused("power_of_two", "0.1.17") is None
                and mc.router_refused("round_robin", "0.1.16") is None and mc.router_refused("x", "0.1.17")))
    out.append(("router: its command (power_of_two, retries disabled, the copies)", mc.router_command(
        "power_of_two", [8001, 8002]) == ["vllm-router", "--host", "127.0.0.1", "--port", "8000", "--policy",
                                          "power_of_two", "--disable-retries", "--worker-urls",
                                          "http://127.0.0.1:8001", "http://127.0.0.1:8002"]))
    esc = "\x1b[2m2026-11-29 10:51:13\x1b[0m \x1b[32m INFO\x1b[0m \x1b[2mvllm_router_rs::policies::power_of_two\x1b[0m: "
    text = "".join(esc + "Power-of-two selection: http://127.0.0.1:%d=%d vs http://127.0.0.1:%d=%d -> selected "
                         "http://127.0.0.1:%d\n" % x for x in ((8002, 3, 8001, 5, 8002), (8001, 4, 8002, 4, 8001),
                                                               (8002, 9, 8001, 2, 8001)))
    got = mc.router_selections(text + "other line\n")
    out.append(("router: its selection lines read through the colour codes", got == {
        "selections": 3, "load_gap_mean": 3.0, "load_gap_max": 7,
        "selected": {"http://127.0.0.1:8001": 2, "http://127.0.0.1:8002": 1}}, got))
    lines = ["x Failed to send request", "\x1b[33m WARN\x1b[0m queue", "ERROR boom", "INFO fine", "worker unhealthy"]
    kept = [l for l in lines if mc.ROUTER_WARNING.search(mc.ANSI.sub("", l)) or mc.ROUTER_ERROR.search(
        mc.ANSI.sub("", l))]
    out.append(("router: the filter keeps Failed to send, WARN, ERROR, unhealthy", kept == [
        lines[0], lines[1], lines[2], lines[4]], kept))
    return out


def write_set(path, rows):
    with open(path, "wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as g:
            for ids in rows:
                g.write((json.dumps(ids, separators=(",", ":")) + "\n").encode())
    return mc._md5(path)


def g_proof(c):
    out = []
    path = os.path.join(c.work, "proof_set.jsonl.gz")
    rows = [[1, 2, 3], [4, 5], [6, 7, 8, 9]]
    md5 = write_set(path, rows)
    first2 = hashlib.md5(b"[1,2,3]\n[4,5]\n").hexdigest()
    out.append(("proof: the md5 of the set's first n lines", mc.set_prefix_md5(path, 2) == first2
                and mc.set_prefix_md5(path, 4) is None))
    ts = {"md5": md5, "path": path}
    line = ("hybrid_trace: set md5 %s, lines read 2, prompts replaced 2 of 2 requests, md5 of the prompts sent %s"
            % (md5, first2))
    log = "$ python -c 'import hybrid_trace; hybrid_trace.install()' bench serve\ntimed-trace: chunk\n" + line + "\nok\n"
    out.append(("proof: the expected line with a set", mc.plugin_proof(log, ts, 2)["ok"]))
    out.append(("proof: another md5 of the prompts sent refused", not mc.plugin_proof(
        log.replace(first2, "0" * 32), ts, 2)["ok"]))
    out.append(("proof: another set md5 refused", not mc.plugin_proof(log, dict(ts, md5="1" * 32), 2)["ok"]))
    out.append(("proof: fewer prompts replaced refused", not mc.plugin_proof(
        log.replace("replaced 2 of 2", "replaced 1 of 2"), ts, 2)["ok"]))
    out.append(("proof: a missing line refused", not mc.plugin_proof("$ cmd\nno plugin here\n", ts, 2)["ok"]))
    out.append(("proof: a double line refused", not mc.plugin_proof(log + line + "\n", ts, 2)["ok"]))
    none = "x\nhybrid_trace: no set, 0 prompts replaced, 7 requests\n"
    out.append(("proof: the line without a set", mc.plugin_proof(none, None, 7)["ok"]
                and not mc.plugin_proof(none, None, 6)["ok"] and not mc.plugin_proof(log, None, 2)["ok"]))
    out.append(("proof: a set's line where none was given refused, and the reverse",
                not mc.plugin_proof(none, ts, 7)["ok"]))
    return out


def block(c, s=None, spec=None, k=3, state=None, first=False, deadline=1e12):
    s = s or c.s
    state = state if state is not None else {"run_id": "x", "levels_run": 0}
    return mc.Block(s, k, spec or {"setup": "nvidia-nvfp4-2x1", "kind": "fixed", "levels": [[1, 30]]},
                    os.path.join(c.work, "vol"), state, first, deadline)


def g_text_sets(c):
    out = []
    b = block(c)
    t = c.s["texts"]
    got = b._text_set(1, 100)
    out.append(("text sets: level 1 takes set 1", got["file"] == t["sets"][0]["file"] and got["md5"] == t["sets"][0]["md5"]
                and got["path"] == os.path.join(t["dir"], t["sets"][0]["file"]) and got["place"] == 1, got))
    out.append(("text sets: level 16 takes set 16", b._text_set(16, t["lines"])["file"] == t["sets"][15]["file"]))
    for label, place, n in (("a 17th set", 17, 100), ("more lines than a set holds", 2, t["lines"] + 1)):
        try:
            b._text_set(place, n)
            out.append(("text sets: %s stops the machine" % label, False))
        except mc.TextsExhausted as e:
            out.append(("text sets: %s stops the machine" % label, "the machine stops" in str(e), str(e)))
    return out


def g_inputs(c):
    out = []
    d = os.path.join(c.work, "inputs")
    os.makedirs(os.path.join(d, "model"), exist_ok=True)
    os.makedirs(os.path.join(d, "texts"), exist_ok=True)
    files = {}
    for rel, text in (("trace.jsonl", "t\n"), ("model/REVISION_OK", "rev\n"), ("model/parser.py", "p\n"),
                      ("texts/meta.json", "{}"), ("texts/set_01.jsonl.gz", "a"), ("texts/set_02.jsonl.gz", "b")):
        with open(os.path.join(d, rel), "w") as f:
            f.write(text)
        files[rel] = mc._md5(os.path.join(d, rel))
    s = {"trace": os.path.join(d, "trace.jsonl"), "trace_md5": files["trace.jsonl"],
         "models": {"m": {"dir": os.path.join(d, "model"), "marker": "REVISION_OK", "marker_md5": files[
             "model/REVISION_OK"], "reasoning_parser_file": "parser.py", "reasoning_parser_md5": files[
             "model/parser.py"]}},
         "texts": {"dir": os.path.join(d, "texts"), "meta": {"file": "meta.json", "md5": files["texts/meta.json"]},
                   "sets": [{"file": "set_01.jsonl.gz", "md5": files["texts/set_01.jsonl.gz"]},
                            {"file": "set_02.jsonl.gz", "md5": files["texts/set_02.jsonl.gz"]}]}}
    out.append(("inputs: all as the settings", mc._check_inputs(s)[1] == []))
    bad = copy.deepcopy(s)
    bad["trace_md5"] = "0" * 32
    bad["models"]["m"]["reasoning_parser_md5"] = "0" * 32
    bad["texts"]["meta"]["md5"] = "0" * 32
    bad["texts"]["sets"][1]["md5"] = "0" * 32
    got = mc._check_inputs(bad)[1]
    out.append(("inputs: trace, reasoning parser, meta and a set each named", got == [
        "trace", "m reasoning parser", "meta.json", "set_02.jsonl.gz"], got))
    return out


def g_client(c):
    out = []
    cmd = mc.CLIENT[2]
    out.append(("client: the plugin installed before vLLM's main", mc.CLIENT[1] == "-c"
                and cmd.index("sys.path.insert(0, %r)" % mc.bench.PLUGIN_DIR) < cmd.index("import hybrid_trace")
                < cmd.index("hybrid_trace.install()") < cmd.index("main()") and "gc.disable()" in cmd, cmd))
    seen = []
    real_sp = mc.subprocess
    mc.subprocess = types.SimpleNamespace(run=lambda cmd_, **kw: seen.append(kw["env"]) or types.SimpleNamespace(
        returncode=0), TimeoutExpired=real_sp.TimeoutExpired, STDOUT=real_sp.STDOUT, Popen=None)
    os.environ[mc.TEXT_SET_ENV] = "/inherited/set.jsonl.gz"
    try:
        b = block(c)
        os.makedirs(b.local, exist_ok=True)
        b.text_set_path = "/models/texts/x/set_03.jsonl.gz"
        b._client(["true"], "client_a.log", 600, 7)
        b.text_set_path = None
        b._client(["true"], "client_b.log", 600, 8)
    finally:
        mc.subprocess = real_sp
        os.environ.pop(mc.TEXT_SET_ENV, None)
    out.append(("client: the level's set through the plugin's variable", seen[0].get(mc.TEXT_SET_ENV)
                == "/models/texts/x/set_03.jsonl.gz" and seen[0]["PYTHONHASHSEED"] == "7"))
    out.append(("client: a level of random tokens never inherits a set", mc.TEXT_SET_ENV not in seen[1]))
    out.append(("client: the plugin's variable is the plugin's", mc.TEXT_SET_ENV == "SERVE_LADDER_TEXT_SET"))
    code = mc._code_md5()
    out.append(("code md5: the six files, found here", sorted(code) == sorted(mc.CODE) and all(code.values())
                and code["hybrid_trace.py"] == mc._md5(os.path.join(ROOT, "bench", "hybrid_trace.py")), code))
    return out


class Wired(mc.Block):
    """Block.run with fake levels: the real search, margin, exit and gap, on measures that hold, fail, are late
    or have errors; each call records (m, kind, role, traffic)."""
    calls = []

    def level(self, m, seconds=None, requests=None, max_concurrency=None, kind="fixed"):
        Wired.calls.append((m, kind, self.role, self.traffic))
        return {}

    def measure(self, m, kind):
        Wired.calls.append((m, kind, self.role, self.traffic))
        bad = self.outcome.get((m, kind), self.outcome.get(m, self.default))
        if isinstance(bad, list):
            bad = bad.pop(0) if len(bad) > 1 else bad[0]
        return {"errors": 1 if bad == "errors" else 0, "client_on_time": bad != "late", "completed": 4000,
                "over_ttft": 0, "over_tpot": 100 if bad == "fails" else 0}


def wired(c, spec, outcome, default="holds", s=None, state=None):
    st = state if state is not None else {"run_id": "x", "levels_run": 0}
    w = Wired(s or c.s, 4, dict(spec, setup="nvidia-nvfp4-2x1"), os.path.join(c.work, "vol"), st, False, 1e12)
    w.outcome, w.default = outcome, default
    del Wired.calls[:]
    try:
        w.run()
        return st, None, list(Wired.calls)
    except mc.BlockFailed as e:
        return st, str(e), list(Wired.calls)


def g_blocks(c):
    out = []
    s = dict(c.s, margin_loads=LOADS)
    st, err, calls = wired(c, {"kind": "margin"}, {}, s=s)
    out.append(("margin: warm-up, then L then Lp, texts", err is None and calls == [
        (4, "warmup", "warmup", "texts"), (4.0, "long", "margin", "texts"), (4.76, "long", "margin", "texts")], calls))
    st, err, calls = wired(c, {"kind": "margin", "gap": True}, {}, s=s)
    out.append(("margin with the gap: then random, texts, texts, random at L", err is None
                and calls[3:] == [(4.0, "long", "gap", "random"), (4.0, "long", "gap", "texts"),
                                  (4.0, "long", "gap", "texts"), (4.0, "long", "gap", "random")], calls))
    st, err, calls = wired(c, {"kind": "exit"}, {}, s=s)
    out.append(("exit: one run at Lpp", err is None and calls[1:] == [(5.66, "long", "exit", "texts")], calls))
    st, err, calls = wired(c, {"kind": "margin"}, {4.0: ["late", "holds"]}, s=s)
    out.append(("margin: a late level runs once more", err is None and [x[0] for x in calls[1:]]
                == [4.0, 4.0, 4.76], calls))
    st, err, calls = wired(c, {"kind": "margin"}, {4.76: "late"}, s=s)
    out.append(("margin: late twice in a row breaks the block", err is not None and "late twice" in err, err))
    st, err, calls = wired(c, {"kind": "margin", "gap": True}, {(4.0, "long"): ["holds", "holds", "errors"]}, s=s)
    out.append(("gap: failed requests break the block", err == "a level had failed requests", err))
    st, err, calls = wired(c, {"kind": "margin"}, {4.76: "fails"}, s=s)
    out.append(("margin: a failed level does not break the block", err is None))
    st, err, calls = wired(c, {"kind": "search"}, {2: "fails"})
    lim = st.get("margin_loads")
    out.append(("search: the margin loads from its limit", err is None and lim is not None
                and lim == mc.loads_from_limit(lim["L"], lim["H"], 1.19) and lim["H"] < lim["L"]
                and all(x[2] == "search" for x in calls[1:]), st.get("margin_loads")))
    st, err, calls = wired(c, {"kind": "search"}, {}, default="fails")
    out.append(("search without a limit: no margin loads", err is None and "margin_loads" not in st, st))
    kinds = []

    class Probe(mc.Block):
        def level(self, m, seconds=None, requests=None, max_concurrency=None, kind="fixed"):
            kinds.append(kind)
            return {}
    state = {"run_id": "x", "levels_run": 0}
    spec0 = {"setup": "nvidia-nvfp4-2x1", "kind": "fixed", "levels": [[1, 30]]}
    Probe(c.s, 0, spec0, "/tmp/none", state, True, 1e12).run()
    Probe(c.s, 1, spec0, "/tmp/none", state, False, 1e12).run()
    out.append(("first level: fingerprint, then warm-up", kinds == ["fingerprint", "fixed", "warmup", "fixed"], kinds))
    return out


def g_retry(c):
    out = []

    class Fake:
        def __init__(self, k, outcomes, left=1e9):
            self.k, self.outcomes, self.summary, self._left = k, outcomes, {}, left
            self.s = {"server_ready_s": 1200}

        def start(self):
            pass

        def run(self):
            outcome = self.outcomes.pop(0)
            if outcome == "texts":
                raise mc.TextsExhausted("level 6 would need set 17")
            if outcome:
                raise mc.BlockFailed(outcome)

        def left(self):
            return self._left

    def twice(outcomes, left=1e9):
        st, built, ended = {}, [], []

        def make(attempt):
            built.append(attempt)
            return Fake(5, outcomes, left)
        try:
            err = mc.run_block_twice(make, st, ended.append)
        except mc.TextsExhausted as e:
            err = "raised: %s" % e
        return err, built, len(ended), st
    err, built, ended, st = twice([None])
    out.append(("retry: success at once, one attempt", err is None and built == [1] and ended == 1
                and "blocks_retried" not in st))
    err, built, ended, st = twice(["boom", None])
    out.append(("retry: fails then succeeds, kept as retried", err is None and built == [1, 2] and ended == 2
                and st["blocks_retried"] == {"5": "boom"}))
    err, built, ended, st = twice(["boom", "again"])
    out.append(("retry: fails twice, the last error", err == "again" and built == [1, 2] and ended == 2))
    err, built, ended, st = twice(["boom", None], left=1199)
    out.append(("retry: no time to start the servers again, no second attempt", err == "boom" and built == [1]))
    err, built, ended, st = twice(["texts", None])
    out.append(("TextsExhausted: ended, never run again, goes on", str(err).startswith("raised") and built == [1]
                and ended == 1 and "blocks_retried" not in st, err))
    out.append(("relaunch: a second container stops", mc.relaunched({"containers": [{"start": "x"}]})
                and not mc.relaunched({"containers": []})))
    return out


GROUPS = [g_settings, g_level, g_start_checks, g_loads_and_door, g_router, g_proof, g_text_sets, g_inputs, g_client,
          g_blocks, g_retry]


def planted(c):
    """Each planted defect must make at least one check of its group fail."""
    out = []

    def run(label, group, patch, unpatch):
        patch()
        detail = ""
        try:
            got = group(c)
            caught = any(not x[1] for x in got)
            detail = [x[0] for x in got if not x[1]][:2]
        except Exception as e:  # noqa: BLE001  (a crash of the group also shows the defect)
            caught, detail = True, "the group crashed: %r" % e
        finally:
            unpatch()
        out.append(("planted defect seen: " + label, caught, detail))
    real = {k: getattr(mc, k) for k in ("counted_levels", "plugin_proof", "router_refused", "loads_from_limit",
                                        "check_settings", "_check_inputs", "CLIENT")}
    real_text_set, real_run = mc.Block._text_set, mc.Block.run

    def restore(*names):
        return lambda: [setattr(mc, n, real[n]) for n in names]
    run("the door ignores the margin's failures", g_loads_and_door,
        lambda: setattr(mc, "counted_levels", lambda levels, role: [] if role == "margin" else real["counted_levels"](
            levels, role)), restore("counted_levels"))
    run("any proof line accepted", g_proof, lambda: setattr(mc, "plugin_proof", lambda t, s, n: {"ok": True}),
        restore("plugin_proof"))
    run("power_of_two accepted with 0.1.16", g_router, lambda: setattr(mc, "router_refused", lambda p, v: None),
        restore("router_refused"))
    run("Lp = L x 1.4 (the search's ratio)", g_loads_and_door, lambda: setattr(
        mc, "loads_from_limit", lambda L, H, step: real["loads_from_limit"](L, H, 1.4)), restore("loads_from_limit"))
    run("level k takes set k + 1", g_text_sets, lambda: setattr(
        mc.Block, "_text_set", lambda self, place, n: real_text_set(self, place + 1, n)),
        lambda: setattr(mc.Block, "_text_set", real_text_set))

    def no_gap(self):
        spec = self.spec
        self.spec = dict(spec, gap=False)
        try:
            return real_run(self)
        finally:
            self.spec = spec
    run("the gap left out of the margin block", g_blocks, lambda: setattr(mc.Block, "run", no_gap),
        lambda: setattr(mc.Block, "run", real_run))

    def lax(s, run_id):
        return [e for e in real["check_settings"](s, run_id) if "speculative" not in e]
    run("speculative decoding accepted", g_settings, lambda: setattr(mc, "check_settings", lax),
        restore("check_settings"))
    run("the texts not checked at the container's start", g_inputs, lambda: setattr(
        mc, "_check_inputs", lambda s: (real["_check_inputs"](s)[0], [x for x in real["_check_inputs"](s)[1]
                                                                      if not x.endswith((".json", ".gz"))])),
        restore("_check_inputs"))
    run("the plugin not installed in the client", g_client, lambda: setattr(mc, "CLIENT", [
        sys.executable, "-c", "import gc, sys; gc.disable(); sys.argv = ['vllm'] + sys.argv[1:]; "
                              "from vllm.entrypoints.cli.main import main; main()"]), restore("CLIENT"))
    return out


def main():
    trace, sdir, work = sys.argv[1], sys.argv[2], sys.argv[3]
    if os.listdir(work):
        raise SystemExit("the work folder must be empty")
    mc.LOCAL = os.path.join(work, "local")
    c = Ctx(trace, sdir, work)
    checks = []
    for g in GROUPS:
        checks += g(c)
    checks += planted(c)
    for x in checks:
        print("%-95s %s %s" % (x[0], "ok" if x[1] else "FAILED", " ".join(str(d)[:200] for d in x[2:])
                               if not x[1] else ""))
    print("%d checks, %d failed" % (len(checks), sum(not x[1] for x in checks)))
    sys.exit(0 if all(x[1] for x in checks) else 1)


if __name__ == "__main__":
    main()
