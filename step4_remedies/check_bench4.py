"""step4_remedies: C1 and C2 (bench/check_bench.py, unchanged, run as it is) on one block folder of step 4, with the
separation's own reading: there, every request passes through both copies (the copy that reads answers it with one token,
the copy that writes gives the answer), so the servers' counters summed over both copies count each request twice.
For a block whose setup has "pd" (settings.json of the block folder):
  - C1 is check_bench's on the whole folder: errors, lengths, lags, and the prefix-cache hits of both copies (none);
  - C2 is check_bench's on a copy of the folder whose metrics_samples.jsonl keeps the samples of the copy that writes
    only (the last port of the block's summary.json start_checks, 8002): the count of requests and the mean time per
    output token are those of that copy, the one the client's answers come from;
  - check_report.json in the block folder holds C1 from the first and C2 from the second, each level with both, and
    "pd": {"c2_port": ...}.
For any other block, check_bench.py runs as it is.
For every block, beside C1 and for information only (C1's verdict is unchanged; what follows is decided by hand):
for each level where C1 counted a connection retry, the first tokens the client measured above each edge of the
servers' histogram from 1 s, and those each copy counted itself above every edge over the level's window
(vllm:time_to_first_token_seconds_bucket, which the sampler records each second). A connection retry waits before the
request reaches a server, which does not see that wait; a long prompt read or a transfer is seen by the server. The
criterion: at every edge from 1 s, the client measures no more first tokens above it than the
servers counted above the edge just below (one bucket of slack, for the way there and back); then no request waited
outside the servers, the retries counted are not retries. For the separation the copies' counts are written side by
side and the criterion is not computed (a wait splits between the copies: it is read again at its short trial).
Written to c1_retries_beside.json in the block folder.
Read-only, apart from check_report.json and c1_retries_beside.json in the block folder and a scratch folder given.
Usage: python3 -I -B check_bench4.py <block folder> <trace.jsonl> <empty scratch folder>"""
import json
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CHECK_BENCH = os.path.join(HERE, "..", "bench", "check_bench.py")


def run_check(folder, trace):
    """check_bench.py on one folder, as a separate process (its own sys.argv); its report, read back."""
    r = subprocess.run([sys.executable, "-I", "-B", CHECK_BENCH, folder, trace], capture_output=True, text=True,
                       env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    path = os.path.join(folder, "check_report.json")
    if r.returncode != 0 or not os.path.exists(path):
        raise SystemExit("check_bench.py failed on %s: %s" % (folder, (r.stderr or r.stdout)[-800:]))
    with open(path) as f:
        return json.load(f)


def pd_setup(block):
    with open(os.path.join(block, "settings.json")) as f:
        s = json.load(f)
    return s["setups"][s["block"]["setup"]].get("pd")


TTFT_BUCKET = "vllm:time_to_first_token_seconds_bucket"
FROM_S = 1.0  # a connection retry adds at least 1 s before the server


def above_by_edge(row):
    """{edge: the requests whose first token took more than edge seconds} in one sample of one copy's histogram
    (the +Inf bucket minus the edge's), or {} when the sample has no histogram."""
    buckets = {}
    for line in row.get("lines", []):
        if not line.startswith(TTFT_BUCKET):
            continue
        m = re.search(r'le="([^"]+)"', line)
        if not m:
            continue
        le = float("inf") if m.group(1) == "+Inf" else float(m.group(1))
        buckets[le] = buckets.get(le, 0.0) + float(line.rpartition(" ")[2])
    total = buckets.get(float("inf"))
    return {} if total is None else {le: total - v for le, v in buckets.items() if le != float("inf")}


def server_above(samples, t0, t1):
    """Per copy (port), what it counted above each edge over the window (the last sample at or before t0, the first
    at or after t1), or None for a copy whose samples do not bracket the window."""
    out = {}
    for port in sorted({s.get("port") for s in samples if "lines" in s}):
        series = [(s["t"], above_by_edge(s)) for s in samples if s.get("port") == port and "lines" in s]
        before = [v for t, v in series if t <= t0 and v]
        after = [v for t, v in series if t >= t1 and v]
        out[port] = ({le: after[0][le] - before[-1].get(le, 0.0) for le in sorted(after[0])}
                     if before and after else None)
    return out


def retries_beside(block, report, pd):
    """{level: what the client and the servers counted, and the criterion} for the levels where C1 counted a retry;
    written to c1_retries_beside.json."""
    with open(os.path.join(block, "summary.json")) as f:
        windows = {lv["name"]: lv for lv in json.load(f)["steps"].get("levels", [])}
    path = os.path.join(block, "metrics_samples.jsonl")
    samples = []
    if os.path.exists(path):
        with open(path) as f:
            samples = [json.loads(line) for line in f if line.strip().endswith("}")]
    out = {}
    for lv in report.get("levels", []):
        if not lv.get("connection_retries"):
            continue
        name, w = lv["name"], windows.get(lv["name"], {})
        with open(os.path.join(block, name + ".json")) as f:
            ttfts = [t for t in json.load(f)["ttfts"] if isinstance(t, (int, float))]
        per_port = server_above(samples, w.get("t0"), w.get("t1")) if "t0" in w and "t1" in w else {}
        edges = sorted({le for c in per_port.values() if c for le in c})
        entry = {"retries": len(lv["connection_retries"]),
                 "client_above": {str(e): sum(t > e for t in ttfts) for e in edges if e >= FROM_S},
                 "servers_above": {str(p): (None if c is None else {str(e): c[e] for e in sorted(c)})
                                   for p, c in per_port.items()}}
        if pd:
            entry["criterion"] = None
            entry["why"] = "the separation: the copies' counts side by side, read again at its short trial"
        elif not edges or any(c is None for c in per_port.values()):
            entry["criterion"] = None
            entry["why"] = "no histogram brackets the level's window"
        else:
            summed = {e: sum(c[e] for c in per_port.values()) for e in edges}
            below = {e: max([x for x in edges if x < e], default=None) for e in edges}
            entry["criterion"] = all(below[e] is not None and entry["client_above"][str(e)] <= summed[below[e]]
                                     for e in edges if e >= FROM_S)
            entry["why"] = ("every first token the client measured above an edge from 1 s, the servers counted above "
                            "the edge below: the waits were in the servers, not retries" if entry["criterion"] else
                            "the client measured more first tokens above an edge than the servers counted above the "
                            "edge below: a wait outside the servers, a retry is possible")
        out[name] = entry
    with open(os.path.join(block, "c1_retries_beside.json"), "w") as f:
        json.dump(out, f, indent=1)
    return {name: e["criterion"] for name, e in out.items()}


def c2_port(block):
    with open(os.path.join(block, "summary.json")) as f:
        summary = json.load(f)
    ports = [c["port"] for c in summary.get("start_checks") or [] if "port" in c]
    return max(ports) if ports else 8002


def main(argv):
    if len(argv) != 4:
        raise SystemExit(__doc__)
    block, trace, scratch = argv[1], argv[2], argv[3]
    if os.path.exists(scratch) and os.listdir(scratch):
        raise SystemExit("the scratch folder must be empty")
    if not pd_setup(block):
        report = run_check(block, trace)
        beside = retries_beside(block, report, False)
        print(json.dumps({"C1_pass": report.get("C1_pass"), "C2_pass": report.get("C2_pass"), "pd": None,
                          "c1_retries_beside": beside}))
        return
    whole = run_check(block, trace)
    port = c2_port(block)
    copy = os.path.join(scratch, os.path.basename(os.path.normpath(block)))
    shutil.copytree(block, copy)
    src = os.path.join(block, "metrics_samples.jsonl")
    with open(src) as f, open(os.path.join(copy, "metrics_samples.jsonl"), "w") as g:
        for line in f:
            if not line.strip().endswith("}"):
                continue
            if json.loads(line).get("port") == port:
                g.write(line)
    decode = run_check(copy, trace)
    levels = []
    for a, b in zip(whole["levels"], decode["levels"]):
        if a.get("name") != b.get("name"):
            raise SystemExit("the two reports do not list the same levels")
        lv = dict(a)
        lv["C1"] = a["C1"]
        lv["C2"] = b["C2"]
        lv["server_request_count"] = b.get("server_request_count")
        lv["tpot_mean_ms"] = b.get("tpot_mean_ms")
        lv["ttft_mean_ms"] = b.get("ttft_mean_ms")
        lv["ttft_outside_server_counter_ms"] = b.get("ttft_outside_server_counter_ms")
        levels.append(lv)
    counted = [lv for lv in levels if not lv.get("late_then_rerun")]
    report = dict(whole, levels=levels, C1_pass=all(lv["C1"] for lv in counted) and whole["C1_pass"],
                  C2_pass=all(lv["C2"] for lv in counted), pd={"c2_port": port,
                                                             "c1_from": "both copies", "c2_from": "port %d" % port})
    with open(os.path.join(block, "check_report.json"), "w") as f:
        json.dump(report, f, indent=1)
    beside = retries_beside(block, report, True)
    print(json.dumps({"C1_pass": report["C1_pass"], "C2_pass": report["C2_pass"], "pd": report["pd"],
                      "c1_retries_beside": beside}))


if __name__ == "__main__":
    main(sys.argv)
