"""serve-ladder, step 2: the new trace, from the chunk of median rate.
The hour (azure_conv_2024_median_hour.jsonl) is cut into chunks of 4,000 requests (164,484 // 4,000 = 41,
the last 484 requests in none); a chunk's rate is 4,000 / (time of its last request - time of its first); the chunk of
median rate is the middle one of the 41 sorted by rate (the 21st, index 20). The new trace is the hour from that
chunk's first line to its end, every time shifted so that it starts at 0 (rounded to the microsecond, as the hour's
times), the lengths and the hash ids unchanged. Its md5 goes into the settings; a meta file next to it says how it was
made. Nothing is printed but counts, times and md5.
Usage: python3 -I -B median_slice.py <hour.jsonl> <out.jsonl>
"""
import hashlib
import json
import sys

CHUNK = 4000


def chunk_rates(times, k=CHUNK):
    """[(rate, chunk index)] for every whole chunk of k requests, in chunk order."""
    return [(k / (times[(c + 1) * k - 1] - times[c * k]), c) for c in range(len(times) // k)]


def median_chunk(times, k=CHUNK):
    """The index of the chunk of median rate (the middle of the chunks sorted by rate; an odd count is required)."""
    rates = sorted(chunk_rates(times, k))
    if len(rates) % 2 != 1:
        raise SystemExit("median_slice.py: %d chunks, not an odd number: no single median chunk" % len(rates))
    return rates[len(rates) // 2][1]


def make(hour_path, out_path, k=CHUNK):
    with open(hour_path, "rb") as f:
        raw = f.read()
    lines = raw.decode().splitlines()
    rows = [json.loads(l) for l in lines]
    times = [r["timestamp"] for r in rows]
    c = median_chunk(times, k)
    first = c * k
    t0 = times[first]
    md5 = hashlib.md5()
    with open(out_path, "w") as f:
        for r in rows[first:]:
            line = json.dumps(dict(r, timestamp=round(r["timestamp"] - t0, 6)), separators=(",", ":")) + "\n"
            md5.update(line.encode())
            f.write(line)
    rate = dict((i, x) for x, i in chunk_rates(times, k))[c]
    meta = {"source": hour_path.rsplit("/", 1)[-1], "source_md5": hashlib.md5(raw).hexdigest(),
            "rule": "chunks of %d requests, rate = %d / (last time - first time), the chunk of "
                    "median rate; the hour from its first line to the end, times shifted to start at 0 (rounded to "
                    "1e-6 s), lengths and hash ids unchanged" % (k, k),
            "chunks": len(times) // k, "median_chunk": c, "first_line": first, "requests": len(rows) - first,
            "median_chunk_rate_rps": round(rate, 4), "median_chunk_seconds": round(times[first + k - 1] - t0, 6),
            "output": out_path.rsplit("/", 1)[-1], "output_md5": md5.hexdigest()}
    with open(out_path.rsplit(".", 1)[0] + ".meta.json", "w") as f:
        json.dump(meta, f, indent=1)
        f.write("\n")
    return meta


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: median_slice.py <hour.jsonl> <out.jsonl>")
    print(json.dumps(make(sys.argv[1], sys.argv[2]), indent=1))


if __name__ == "__main__":
    main()
