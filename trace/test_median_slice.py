"""Test of median_slice.py, on the PC. On the real hour: the chunk of median rate is number 15 (line
60,000, 45.58 requests per second, 87.76 s of trace), the new trace has the 104,484 lines from it to
the end, each equal to the hour's line except the time, shifted to start at 0, and its md5 is the meta's. On a small
invented hour with known rates: the median chunk is found, an even number of chunks is refused. Planted defects (each
must make its own check fail): the first chunk taken instead of the median, the times not shifted, a length changed in
the output, a wrong md5 in the meta.
Usage: python3 -I -B test_median_slice.py <hour.jsonl> <empty work dir>   (exit code 0 if every check holds)
"""
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import median_slice as ms  # noqa: E402

CHECKS = []


def check(name, ok, *details):
    CHECKS.append((name, bool(ok), details))


def trace_checks(hour_rows, out_path, meta):
    """The checks of a new trace against its hour, by name; True when the check holds."""
    with open(out_path, "rb") as f:
        raw = f.read()
    out = [json.loads(l) for l in raw.decode().splitlines()]
    first = 60000
    t0 = hour_rows[first]["timestamp"]
    src = hour_rows[first:]
    return {
        "median chunk 15, line 60,000": meta["median_chunk"] == 15 and meta["first_line"] == first,
        "45.58 requests per second, 87.76 s": round(meta["median_chunk_rate_rps"], 2) == 45.58
        and round(meta["median_chunk_seconds"], 2) == 87.76,
        "104,484 lines": len(out) == 104484 == meta["requests"],
        "first time 0, times non-decreasing": out[0]["timestamp"] == 0
        and all(a["timestamp"] <= b["timestamp"] for a, b in zip(out, out[1:])),
        "times shifted by the chunk's first time": len(out) == len(src)
        and all(abs(a["timestamp"] - (b["timestamp"] - t0)) <= 5e-7 for a, b in zip(out, src)),
        "lengths and hash ids unchanged": len(out) == len(src) and all(
            (a["input_length"], a["output_length"], a["hash_ids"]) == (b["input_length"], b["output_length"],
                                                                      b["hash_ids"]) for a, b in zip(out, src)),
        "the meta's md5 is the file's": meta["output_md5"] == hashlib.md5(raw).hexdigest(),
    }


def small_hour(path, rates, k=10):
    """An invented hour of len(rates) chunks of k requests; chunk c spans k / rates[c] seconds from its first request
    to its last, so its rate (k / span) is rates[c]."""
    t, rows = 0.0, []
    for r in rates:
        span = k / r
        for i in range(k):
            rows.append({"timestamp": round(t + span * i / (k - 1), 6), "input_length": 5, "output_length": 2,
                         "hash_ids": [len(rows)]})
        t += span + 1.0
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")


def main():
    hour, work = sys.argv[1], sys.argv[2]
    if os.listdir(work):
        raise SystemExit("the work folder must be empty")
    with open(hour) as f:
        rows = [json.loads(l) for l in f]
    out = os.path.join(work, "new.jsonl")
    meta = ms.make(hour, out)
    for name, ok in trace_checks(rows, out, meta).items():
        check("real hour: " + name, ok, meta)
    with open(os.path.join(work, "new.meta.json")) as f:
        check("real hour: the meta file is written next to the trace", json.load(f) == meta)

    # a small invented hour: chunk rates 1, 5, 3, 4, 2 (median 3, chunk 2)
    small = os.path.join(work, "small.jsonl")
    small_hour(small, [1, 5, 3, 4, 2])
    times = [json.loads(l)["timestamp"] for l in open(small)]
    check("small hour: the chunk of median rate", ms.median_chunk(times, 10) == 2, ms.chunk_rates(times, 10))
    try:
        ms.median_chunk(times[:40], 10)
        check("small hour: an even number of chunks is refused", False)
    except SystemExit as e:
        check("small hour: an even number of chunks is refused", "not an odd number" in str(e))

    # planted defects: each must make its own check fail
    planted = []
    real_median = ms.median_chunk
    ms.median_chunk = lambda t, k=ms.CHUNK: 0
    out0 = os.path.join(work, "planted_first.jsonl")
    got = trace_checks(rows, out0, ms.make(hour, out0))
    planted.append(("the first chunk instead of the median", not got["median chunk 15, line 60,000"]))
    ms.median_chunk = real_median

    out1 = os.path.join(work, "planted_unshifted.jsonl")
    meta1 = ms.make(hour, out1)
    with open(out1) as f:
        shifted = [json.loads(l) for l in f]
    with open(out1, "w") as f:
        for r, src in zip(shifted, rows[60000:]):
            f.write(json.dumps(dict(r, timestamp=src["timestamp"]), separators=(",", ":")) + "\n")
    got = trace_checks(rows, out1, meta1)
    planted.append(("times not shifted", not got["first time 0, times non-decreasing"]
                    and not got["times shifted by the chunk's first time"]))

    out2 = os.path.join(work, "planted_length.jsonl")
    meta2 = ms.make(hour, out2)
    with open(out2) as f:
        lines = f.readlines()
    r = json.loads(lines[1234])
    lines[1234] = json.dumps(dict(r, input_length=r["input_length"] + 1), separators=(",", ":")) + "\n"
    with open(out2, "w") as f:
        f.writelines(lines)
    got = trace_checks(rows, out2, meta2)
    planted.append(("a length changed in the output", not got["lengths and hash ids unchanged"]))

    out3 = os.path.join(work, "planted_md5.jsonl")
    meta3 = dict(ms.make(hour, out3), output_md5="0" * 32)
    got = trace_checks(rows, out3, meta3)
    planted.append(("a wrong md5 in the meta", not got["the meta's md5 is the file's"]))
    for name, caught in planted:
        check("planted defect seen: " + name, caught)

    for name, ok, details in CHECKS:
        print("%-75s %s %s" % (name, "ok" if ok else "FAILED", "" if ok else " ".join(str(d)[:300] for d in details)))
    print("%d checks, %d failed" % (len(CHECKS), sum(not ok for _, ok, _ in CHECKS)))
    sys.exit(0 if all(ok for _, ok, _ in CHECKS) else 1)


if __name__ == "__main__":
    main()
