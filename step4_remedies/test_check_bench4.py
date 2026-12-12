"""step4_remedies: check_bench4.py on fabricated block folders (no Modal, no GPU).
| case | what happens | what must come out |
|---|---|---|
| separation, counters right | both copies count the n requests; the copy that writes has the client's time per token | check_bench.py alone: C2 false (2n counted); check_bench4.py: C1 and C2 true, C2 from port 8002 |
| separation, a request lost | the copy that writes counts n - 1 | C2 false |
| separation, a prefix-cache hit | the copy that reads counts one hit | C1 false |
| not the separation | a step-2 block | check_bench.py's report as it is |
| a retry, the wait in a server | one first token at 1.2 s, its copy counted it above 0.75 and 1 s | C1 false (as it is); beside: the criterion holds |
| a retry, the wait in a server, one bucket below | one first token at 1.2 s for the client, its copy counted it above 0.75 s but not above 1 s | beside: the criterion holds (its one bucket of slack) |
| a retry, the wait outside | one first token at 1.2 s, no copy counted one above 0.75 s | C1 false; beside: the criterion does not hold |
| a retry, the separation | the same, with the separation | beside: the copies side by side, no criterion |
Usage: python3 -I -B test_check_bench4.py <trace.jsonl> <empty work dir>"""
import hashlib
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
N = 200


def md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def make_block(root, trace, pd, decode_count=N, read_hits=0, slow=None):
    os.makedirs(root)
    tr = []
    with open(trace) as f:
        for i, line in enumerate(f):
            if i >= N:
                break
            e = json.loads(line)
            tr.append(e)
    m = 7.92
    starts = [1000.0 + (e["timestamp"] - tr[0]["timestamp"]) * m for e in tr]
    outs = [e["output_length"] for e in tr]
    ttft, tpot = 0.2, 0.02
    ttfts = [ttft] * N
    if slow is not None:  # one first token 1 s late: check_bench's rule takes it for a connection retry
        ttfts[N // 2] = ttft + 1.0
    res = {"errors": [""] * N, "input_lens": [e["input_length"] for e in tr], "output_lens": outs,
           "start_times": starts, "ttfts": ttfts, "latencies": [t + tpot * max(0, o - 1) for t, o in zip(ttfts, outs)]}
    with open(os.path.join(root, "level_02_m7p92.json"), "w") as f:
        json.dump(res, f)
    t0, t1 = 999.0, starts[-1] + 100
    setup = {"copies": 2, "tp": 1, "model": "x"}
    if pd:
        setup["pd"] = {"roles": ["kv_producer", "kv_consumer"], "copies": [{}, {}]}
    settings = {"trace_md5": md5(trace), "setups": {"s": setup}, "block": {"setup": "s", "kind": "fixed"}}
    with open(os.path.join(root, "settings.json"), "w") as f:
        json.dump(settings, f)
    summary = {"run_id": "t", "start_checks": [{"port": 8001}, {"port": 8002}],
               "steps": {"levels": [{"name": "level_02_m7p92", "sec_multiplier": m, "num_prompts": N, "t0": t0,
                                     "t1": t1, "client_on_time": True, "kind": "long"}]}}
    with open(os.path.join(root, "summary.json"), "w") as f:
        json.dump(summary, f)
    n_tok = sum(max(0, o - 1) for o in outs if o > 1)
    tpots = [tpot for o in outs if o > 1]

    def buckets(port, c):
        late = 1 if (slow in ("in_server", "in_server_below") and port == 8002 and c) else 0
        late_1s = late if slow == "in_server" else 0  # "in_server_below": counted between 0.75 s and 1 s
        return ['vllm:time_to_first_token_seconds_bucket{le="0.5"} %s' % (c - late),
                'vllm:time_to_first_token_seconds_bucket{le="0.75"} %s' % (c - late),
                'vllm:time_to_first_token_seconds_bucket{le="1.0"} %s' % (c - late_1s),
                'vllm:time_to_first_token_seconds_bucket{le="2.5"} %s' % c,
                'vllm:time_to_first_token_seconds_bucket{le="+Inf"} %s' % c]

    def lines(port, after):
        if port == 8001:  # the copy that reads: one-token answers, its own counts
            c = N if after else 0
            return buckets(port, c) + ["vllm:time_to_first_token_seconds_count %s" % c, "vllm:time_to_first_token_seconds_sum %s" % (
                c * 0.15), "vllm:request_time_per_output_token_seconds_count %s" % 0,
                "vllm:request_time_per_output_token_seconds_sum 0", "vllm:prefix_cache_hits_total %s" % (
                read_hits if after else 0)]
        c = decode_count if after else 0
        return buckets(port, c) + ["vllm:time_to_first_token_seconds_count %s" % c, "vllm:time_to_first_token_seconds_sum %s" % (c * 0.19),
                "vllm:request_time_per_output_token_seconds_count %s" % (len(tpots) if after else 0),
                "vllm:request_time_per_output_token_seconds_sum %s" % (sum(tpots) if after else 0),
                "vllm:prefix_cache_hits_total 0"]
    with open(os.path.join(root, "metrics_samples.jsonl"), "w") as f:
        for port in (8001, 8002):
            f.write(json.dumps({"t": t0 - 0.5, "port": port, "lines": lines(port, False)}) + "\n")
            f.write(json.dumps({"t": t1 + 0.5, "port": port, "lines": lines(port, True)}) + "\n")
    return n_tok


def run(args):
    r = subprocess.run([sys.executable, "-I", "-B"] + args, capture_output=True, text=True,
                       env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    return r


def main():
    trace, work = sys.argv[1], sys.argv[2]
    if os.listdir(work):
        raise SystemExit("the work folder must be empty")
    checks = []
    b = os.path.join(work, "pd_ok")
    make_block(b, trace, pd=True)
    plain = run([os.path.join(HERE, "..", "bench", "check_bench.py"), b, trace])
    rep = json.load(open(os.path.join(b, "check_report.json")))
    checks.append(("separation: check_bench.py alone counts 2n: C2 false", rep["C2_pass"] is False, rep["levels"][0].get(
        "server_request_count")))
    r = run([os.path.join(HERE, "check_bench4.py"), b, trace, os.path.join(work, "scratch1")])
    rep = json.load(open(os.path.join(b, "check_report.json")))
    checks.append(("separation, counters right: C1 and C2 true, C2 from port 8002", rep["C1_pass"] and rep["C2_pass"]
                   and rep["pd"]["c2_port"] == 8002 and rep["levels"][0]["server_request_count"] == N,
                   r.stdout[-300:], r.stderr[-300:]))
    b = os.path.join(work, "pd_lost")
    make_block(b, trace, pd=True, decode_count=N - 1)
    r = run([os.path.join(HERE, "check_bench4.py"), b, trace, os.path.join(work, "scratch2")])
    rep = json.load(open(os.path.join(b, "check_report.json")))
    checks.append(("separation, a request lost on the copy that writes: C2 false", rep["C2_pass"] is False,
                   r.stdout[-200:]))
    b = os.path.join(work, "pd_hit")
    make_block(b, trace, pd=True, read_hits=1)
    r = run([os.path.join(HERE, "check_bench4.py"), b, trace, os.path.join(work, "scratch3")])
    rep = json.load(open(os.path.join(b, "check_report.json")))
    checks.append(("separation, one prefix-cache hit on the copy that reads: C1 false", rep["C1_pass"] is False,
                   r.stdout[-200:]))
    b = os.path.join(work, "plain")
    make_block(b, trace, pd=False)
    r = run([os.path.join(HERE, "check_bench4.py"), b, trace, os.path.join(work, "scratch4")])
    out = json.loads(r.stdout.strip().splitlines()[-1]) if r.stdout.strip() else {}
    checks.append(("not the separation: check_bench.py as it is (2n counted: C2 false here, as it must)",
                   out.get("pd") is None and out.get("C2_pass") is False, r.stdout[-200:]))
    for case, pd, want in (("in_server", False, True), ("in_server_below", False, True), ("outside", False, False),
                           ("in_server", True, None)):
        b = os.path.join(work, "retry_%s_%s" % (case, "pd" if pd else "plain"))
        make_block(b, trace, pd=pd, slow=case)
        r = run([os.path.join(HERE, "check_bench4.py"), b, trace, os.path.join(work, "scratch_" + os.path.basename(b))])
        rep = json.load(open(os.path.join(b, "check_report.json")))
        side = json.load(open(os.path.join(b, "c1_retries_beside.json"))) if os.path.exists(
            os.path.join(b, "c1_retries_beside.json")) else {}
        e = side.get("level_02_m7p92", {})
        ok = (rep["C1_pass"] is False and e.get("retries") == 1 and e.get("criterion") is want
              and e.get("client_above", {}).get("1.0") == 1)
        if pd:
            ok = ok and set(e.get("servers_above", {})) == {"8001", "8002"}
        checks.append(("a retry, the wait %s%s: C1 false as it is; beside, the criterion %s" % (
            {"in_server": "in a server", "in_server_below": "in a server, counted there one bucket below the "
             "client's edge (the criterion's slack)", "outside": "outside the servers"}[case],
            ", the separation" if pd else "",
            {True: "holds", False: "does not hold", None: "not computed"}[want]), ok, e, r.stdout[-200:],
            r.stderr[-300:]))
    for name, ok, *d in checks:
        print("%-90s %s %s" % (name, "ok" if ok else "FAILED", " ".join(str(x)[:300] for x in d) if not ok else ""))
    print("%d checks, %d failed" % (len(checks), sum(not c[1] for c in checks)))
    sys.exit(0 if all(c[1] for c in checks) else 1)


if __name__ == "__main__":
    main()
