"""Convert one hour of the Azure LLM inference trace 2024 (conversation service) to the timed-trace format read by
vllm bench serve (vLLM v0.34.0, vllm/benchmarks/datasets/datasets.py, timed trace dataset).

Source: https://github.com/Azure/AzurePublicDataset, release dataset-llm-2024, file AzureLLMInferenceTrace_conv_1week.csv
(sha256 a0cc9b969a9bbf0fd811802cbf4323edd3a209ace791e3799ad4f9207f213941, licence CC-BY 4.0). One row per request:
TIMESTAMP (UTC), ContextTokens, GeneratedTokens. The trace carries no text.

Rule, fixed before looking at the data: replay the hour of the week whose request count is the
closest to the median hourly count (on a tie, the earliest hour).

Output, one JSON object per line, in arrival order:
  timestamp      seconds since the start of the chosen hour;
  input_length   ContextTokens;
  output_length  GeneratedTokens (a request with 0 generated tokens gets 1: the server must produce at least one token;
                 the number of such requests is recorded);
  hash_ids       one fresh id per block of CHUNK tokens. vLLM builds each prompt from these ids: without them the prompt
                 is empty, and ids shared between requests would create prefix-cache hits that the trace does not have.
Also writes <out>.meta.json: source checksum, rule, all hourly counts, chosen hour, statistics, md5 of the output.

Usage: python3 -I -B convert_azure_trace.py <csv> <out_prefix> [--chunk 16]
"""
import argparse
import datetime
import hashlib
import json
import math
import statistics
import sys

SHA256_SOURCE = "a0cc9b969a9bbf0fd811802cbf4323edd3a209ace791e3799ad4f9207f213941"
HEADER = "TIMESTAMP,ContextTokens,GeneratedTokens"


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def quantile(sorted_values, q):
    return sorted_values[min(len(sorted_values) - 1, int(q * len(sorted_values)))]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv")
    parser.add_argument("out_prefix")
    parser.add_argument("--chunk", type=int, default=16, help="tokens per hash id (vLLM default: 16)")
    args = parser.parse_args()

    checksum = sha256_of(args.csv)
    if checksum != SHA256_SOURCE:
        sys.exit("checksum mismatch: %s" % checksum)

    # Pass 1: requests per hour (the first 13 characters of TIMESTAMP are "YYYY-MM-DD HH").
    counts = {}
    with open(args.csv) as f:
        if f.readline().strip() != HEADER:
            sys.exit("unexpected header")
        for line in f:
            key = line[:13]
            counts[key] = counts.get(key, 0) + 1
    hours = sorted(counts)
    median = statistics.median(counts[h] for h in hours)
    chosen = min(hours, key=lambda h: (abs(counts[h] - median), h))

    # Pass 2: the requests of the chosen hour.
    start = datetime.datetime.fromisoformat(chosen + ":00:00+00:00")
    rows, zero_output, zero_input = [], 0, 0
    with open(args.csv) as f:
        f.readline()
        for line in f:
            if not line.startswith(chosen):
                continue
            stamp, context, generated = line.rstrip("\n").split(",")
            seconds = (datetime.datetime.fromisoformat(stamp) - start).total_seconds()
            context, generated = int(context), int(generated)
            if generated == 0:
                zero_output += 1
                generated = 1
            if context == 0:
                zero_input += 1
            rows.append((seconds, context, generated))
    rows.sort(key=lambda r: r[0])

    md5 = hashlib.md5()
    next_id = 0
    with open(args.out_prefix + ".jsonl", "w") as out:
        for seconds, context, generated in rows:
            blocks = math.ceil(context / args.chunk)
            line = json.dumps({"timestamp": round(seconds, 6), "input_length": context, "output_length": generated,
                               "hash_ids": list(range(next_id, next_id + blocks))}, separators=(",", ":")) + "\n"
            next_id += blocks
            out.write(line)
            md5.update(line.encode())

    inputs = sorted(r[1] for r in rows)
    outputs = sorted(r[2] for r in rows)
    meta = {
        "source": {"file": "AzureLLMInferenceTrace_conv_1week.csv", "sha256": checksum,
                   "url": "https://github.com/Azure/AzurePublicDataset/releases/tag/dataset-llm-2024",
                   "licence": "CC-BY 4.0"},
        "rule": "hour of the week whose request count is the closest to the median hourly count (tie: earliest)",
        "hourly_counts": {h: counts[h] for h in hours},
        "hours": len(hours),
        "median_hourly_count": median,
        "chosen_hour_utc": chosen + ":00",
        "requests": len(rows),
        "requests_per_second": round(len(rows) / 3600, 2),
        "zero_output_set_to_one": zero_output,
        "zero_input": zero_input,
        "input_tokens": {"median": quantile(inputs, 0.5), "p99": quantile(inputs, 0.99), "max": inputs[-1],
                         "mean": round(sum(inputs) / len(inputs), 1)},
        "output_tokens": {"median": quantile(outputs, 0.5), "p99": quantile(outputs, 0.99), "max": outputs[-1],
                          "mean": round(sum(outputs) / len(outputs), 1)},
        "chunk_tokens_per_hash_id": args.chunk,
        "hash_ids_total": next_id,
        "output_md5": md5.hexdigest(),
    }
    with open(args.out_prefix + ".meta.json", "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps({k: meta[k] for k in ("chosen_hour_utc", "median_hourly_count", "requests", "requests_per_second",
                                           "zero_output_set_to_one", "input_tokens", "output_tokens", "output_md5")}))


if __name__ == "__main__":
    main()
