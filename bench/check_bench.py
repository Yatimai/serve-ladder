"""Checks of the bench, computed locally from one run folder written by modal_bench.py
(modal volume get serve-ladder-results runs/<run_id> <local folder>). Run on every measurement, not only the first.

Thresholds, written with the bench before any measurement:
  C1  the trace is replayed as written and on time, at every speed:
        - no request in error, and each replayed request has the input and output lengths of the trace;
        - the lag of each request (its start time recorded by vllm bench serve, minus the time the trace asks for,
          both counted from the first request) has p99 <= 10 ms and max <= 100 ms (10 ms is about 2 % of the 450 ms
          first-token target);
        - no prefix-cache hit on the servers during the speed's window (the trace has no shared beginnings); the
          counter must be present, a missing counter fails the check;
        - no request waited before reaching the server: a request whose time to first token exceeds by more than
          0.5 s the median of the 10 requests sent nearest in time to it, and whose estimated wait x (x + the median
          time to first token of the 11 requests sent nearest to its send time + x = its own) is within 0.2 s of a SYN
          retry time (1, 3, 7, 15, 31 or 63 s), counts as a connection retry, and any retry fails the check; other such
          outliers are reported only (see "Idle connections" in modal_bench.py).
  C2  the client agrees with the server's own counters where they measure the same thing, over the window of each
      speed:
        - the server counted exactly as many requests as the client sent;
        - mean time per output token, client ((latency - ttft) / (output length - 1)) against the histogram
          vllm:request_time_per_output_token_seconds: at most 1 ms + 5 % of the client mean apart (1 ms is about 2 %
          of the 40 ms target);
        - reported only, not judged: the mean time to first token of the client minus the server's histogram
          vllm:time_to_first_token_seconds. The server's counter starts once the request has been received and
          stops when the first token is ready, so it leaves out the way in and the way out (HTTP handling, sending,
          network); this gap grows with the load (5.1 to 12.6 ms on a calm server, 37.5 to 79.2 ms on a crowded one
          in our first runs). It is time a user waits outside the server's counter, not an error of the client: a
          witness client reading ten times fewer answers measured the same times at the same moments (3.3 +/- 2.4 ms),
          and the client's clock starts just before it sends and reads each token as it arrives (vLLM 0.34.0,
          vllm/benchmarks/lib/endpoint_request_func.py).
      Limits: C2 compares means, never the published 99th percentiles. A passing C2 shows that no request was lost
      and that the time per token agrees; it says nothing about the time to first token, whose client measure rests
      on the witness test above. Answers of one token count 0 on the server side and are left out on the client side
      (the trace file has 14 of them, the first at 420.7 s, none among the requests replayed by the bench).
  C3  no threshold, reported only: what the server adds for one request at a time, i.e. the median end-to-end latency
      through the server minus the median latency of the same lengths run offline (vllm bench latency). The prefix
      cache is on in the server; at 980 tokens no cache block fills, so it cannot shorten the served request.
A level the run itself found late (client_on_time false in summary.json) and ran again at once at the same speed is
reported with late_then_rerun true and left out of C1_pass and C2_pass; its next attempt counts in its place and is
checked like any other level.
Usage: python3 -I -B check_bench.py <run_folder> <trace.jsonl>
"""
import bisect
import hashlib
import json
import os
import statistics
import sys


def quantile(values, q):
    v = sorted(values)
    return v[min(len(v) - 1, int(q * len(v)))]


def md5_of(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def counters(samples, t_from, t_to, names):
    """Per name, the sum over the servers of (value after the window - value before it), or None if the counter is
    missing on a server or no sample brackets the window."""
    per_port = {}
    for s in samples:
        if "lines" not in s:
            continue
        values = {}
        for line in s["lines"]:
            metric, _, value = line.rpartition(" ")
            key = metric.split("{")[0]
            for name in names:
                if key == name or key == name + "_total":
                    values[name] = values.get(name, 0.0) + float(value)
        per_port.setdefault(s["port"], []).append((s["t"], values))
    totals = {name: 0.0 for name in names}
    for series in per_port.values():
        before = [v for t, v in series if t <= t_from]
        after = [v for t, v in series if t >= t_to]
        if not before or not after:
            return {name: None for name in names}
        for name in names:
            if name not in before[-1] or name not in after[0] or totals[name] is None:
                totals[name] = None
            else:
                totals[name] += after[0][name] - before[-1][name]
    return totals


SYN_RETRY_TIMES_S = (1, 3, 7, 15, 31, 63)


def nearest_median(points, keys, at, k, skip=None):
    """Median time to first token of the k requests sent nearest in time to `at` (index `skip` left out)."""
    i = bisect.bisect_left(keys, at)
    lo, hi, out = i, i, []
    while len(out) < k and (lo > 0 or hi < len(points)):
        left = keys[lo - 1] if lo > 0 else None
        right = keys[hi] if hi < len(points) else None
        if right is None or (left is not None and at - left <= right - at):
            lo -= 1
            if lo != skip:
                out.append(points[lo][1])
        else:
            if hi != skip:
                out.append(points[hi][1])
            hi += 1
    return statistics.median(out)


def estimated_wait(points, keys, t, ttft):
    """x such that x + (median time to first token of the 11 requests sent nearest to t + x) = ttft, by bisection on
    [0, ttft]; None if there is no such x."""
    def f(x):
        return x + nearest_median(points, keys, t + x, 11) - ttft
    lo, hi = 0.0, ttft
    if f(lo) > 0 or f(hi) < 0:
        return None
    for _ in range(40):
        mid = (lo + hi) / 2
        if f(mid) < 0:
            lo = mid
        else:
            hi = mid
    return round((lo + hi) / 2, 2)


def connection_retries(starts, ttfts, ok):
    """Requests more than 0.5 s above the median of the 10 requests sent nearest in time, split into connection
    retries (estimated wait within 0.2 s of a SYN retry time) and other outliers."""
    points = sorted((st, t) for st, t, g in zip(starts, ttfts, ok) if g)
    keys = [p[0] for p in points]
    first = points[0][0] if points else 0.0
    retries, others = [], 0
    if len(points) < 12:
        return retries, others
    for j, (st, t) in enumerate(points):
        if t <= nearest_median(points, keys, st, 10, skip=j) + 0.5:
            continue
        x = estimated_wait(points, keys, st, t)
        if x is not None and min(abs(x - r) for r in SYN_RETRY_TIMES_S) <= 0.2:
            retries.append({"send_s": round(st - first, 2), "wait_s": x})
        else:
            others += 1
    return retries, others


def close(client, server, fixed_ms):
    return client is not None and server is not None and abs(client - server) <= fixed_ms + 0.05 * client


def main():
    run, trace_path = sys.argv[1], sys.argv[2]
    with open(os.path.join(run, "summary.json")) as f:
        summary = json.load(f)
    with open(os.path.join(run, "settings.json")) as f:
        settings = json.load(f)
    report = {"run_id": summary["run_id"], "trace_md5_local": md5_of(trace_path), "levels": [],
              "C1_pass": True, "C2_pass": True}
    if report["trace_md5_local"] != settings["trace_md5"]:
        report["error"] = "the local trace differs from the one of the run"
        print(json.dumps(report, indent=1))
        return
    samples_path = os.path.join(run, "metrics_samples.jsonl")
    samples = [json.loads(l) for l in open(samples_path)] if os.path.exists(samples_path) else []
    names = ["vllm:time_to_first_token_seconds_sum", "vllm:time_to_first_token_seconds_count",
             "vllm:request_time_per_output_token_seconds_sum", "vllm:request_time_per_output_token_seconds_count",
             "vllm:prefix_cache_hits"]
    levels = summary["steps"].get("levels", [])
    report["late_levels_rerun"] = 0
    for i, level in enumerate(levels):
        m, n = level["sec_multiplier"], level["num_prompts"]
        rerun = (level.get("client_on_time") is False and i + 1 < len(levels)
                 and levels[i + 1].get("kind") == level.get("kind") and levels[i + 1]["sec_multiplier"] == m)
        name = level.get("name") or "level_m%s" % str(m).replace(".", "p")  # the first runs had no name
        path = os.path.join(run, name + ".json")
        if not os.path.exists(path):
            report["levels"].append({"name": name, "sec_multiplier": m, "missing": True, "C1": False, "C2": False})
            report["C1_pass"] = report["C2_pass"] = False
            continue
        with open(path) as f:
            r = json.load(f)
        trace = []
        with open(trace_path) as f:
            for i, line in enumerate(f):
                if i >= n:
                    break
                e = json.loads(line)
                trace.append((e["timestamp"], e["input_length"], e["output_length"]))
        ok = [not e for e in r["errors"]]
        errors = ok.count(False)
        lengths_ok = (len(r["input_lens"]) == n and list(r["input_lens"]) == [t[1] for t in trace]
                      and list(r["output_lens"]) == [t[2] for t in trace])
        starts = r["start_times"]
        lags_ms = [((s - starts[0]) - (t[0] - trace[0][0]) * m) * 1000 for s, t in zip(starts, trace)]
        c = counters(samples, level["t0"], level["t1"], names)
        hits = c["vllm:prefix_cache_hits"]
        retries, other_outliers = connection_retries(starts, r["ttfts"], ok)
        c1 = (errors == 0 and lengths_ok and quantile(lags_ms, 0.99) <= 10 and max(lags_ms) <= 100 and hits == 0
              and not retries)

        ttfts = [t for t, g in zip(r["ttfts"], ok) if g]
        tpots = [(lat - ttft) / (out - 1) for lat, ttft, out, g in zip(r["latencies"], r["ttfts"], r["output_lens"], ok)
                 if g and out > 1]
        client_ttft = 1000 * statistics.mean(ttfts) if ttfts else None
        client_tpot = 1000 * statistics.mean(tpots) if tpots else None
        count = c["vllm:time_to_first_token_seconds_count"]
        server_ttft = 1000 * c["vllm:time_to_first_token_seconds_sum"] / count if count else None
        tcount = c["vllm:request_time_per_output_token_seconds_count"]
        server_tpot = 1000 * c["vllm:request_time_per_output_token_seconds_sum"] / tcount if tcount else None
        c2 = count == n and close(client_tpot, server_tpot, 1)
        report["levels"].append({
            "name": name, "sec_multiplier": m, "seconds": level.get("seconds"), "requests": n,
            "trace_rate_rps": level.get("trace_rate_rps"), "errors": errors,
            "lengths_as_trace": lengths_ok, "prefix_cache_hits": hits,
            "connection_retries": retries, "other_ttft_outliers": other_outliers,
            "lag_ms": {"p50": round(quantile(lags_ms, 0.5), 2), "p99": round(quantile(lags_ms, 0.99), 2),
                       "max": round(max(lags_ms), 2)},
            "server_request_count": count,
            "ttft_mean_ms": {"client": client_ttft and round(client_ttft, 2), "server": server_ttft and round(server_ttft, 2)},
            "ttft_outside_server_counter_ms": (None if client_ttft is None or server_ttft is None
                                               else round(client_ttft - server_ttft, 2)),
            "tpot_mean_ms": {"client": client_tpot and round(client_tpot, 3), "server": server_tpot and round(server_tpot, 3)},
            "C1": c1, "C2": c2, "late_then_rerun": rerun})
        if rerun:  # the next attempt counts in its place
            report["late_levels_rerun"] += 1
            continue
        report["C1_pass"] &= c1
        report["C2_pass"] &= c2
    single_path, offline_path = os.path.join(run, "single_request.json"), os.path.join(run, "offline_latency.json")
    if os.path.exists(single_path) and os.path.exists(offline_path):
        with open(single_path) as f:
            single = json.load(f)
        with open(offline_path) as f:
            offline = json.load(f)
        served_ms = single.get("median_e2el_ms")
        offline_ms = 1000 * statistics.median(offline["latencies"])
        report["C3"] = {"served_median_e2el_ms": served_ms and round(served_ms, 2),
                        "offline_median_latency_ms": round(offline_ms, 2),
                        "server_adds_ms": served_ms and round(served_ms - offline_ms, 2)}
    else:
        report["C3"] = None
    with open(os.path.join(run, "check_report.json"), "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
