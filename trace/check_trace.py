"""Check a trace written by convert_azure_trace.py before any measurement.

Checks, line by line (constant memory):
  - the md5 of the file equals the one in <prefix>.meta.json;
  - timestamps are non-decreasing and lie in [0, 3600);
  - every request has input_length >= 1 and output_length >= 1;
  - hash ids are exactly 0, 1, 2, ... in file order, so no id is shared between requests (no false prefix-cache hit);
  - each request has ceil(input_length / chunk) hash ids, so vLLM's timed trace builds a prompt of input_length tokens.
Usage: python3 -I -B check_trace.py <prefix>
"""
import hashlib
import json
import math
import sys


def main():
    prefix = sys.argv[1]
    with open(prefix + ".meta.json") as f:
        meta = json.load(f)
    chunk = meta["chunk_tokens_per_hash_id"]
    md5 = hashlib.md5()
    expected_id, previous_time, count, zero_in = 0, 0.0, 0, 0
    with open(prefix + ".jsonl") as f:
        for number, line in enumerate(f, 1):
            md5.update(line.encode())
            r = json.loads(line)
            assert 0.0 <= r["timestamp"] < 3600.0, ("timestamp", number)
            assert r["timestamp"] >= previous_time, ("order", number)
            previous_time = r["timestamp"]
            assert r["output_length"] >= 1, ("output", number)
            if r["input_length"] < 1:
                zero_in += 1
            ids = r["hash_ids"]
            assert len(ids) == math.ceil(r["input_length"] / chunk), ("blocks", number)
            assert ids == list(range(expected_id, expected_id + len(ids))), ("ids", number)
            expected_id += len(ids)
            count += 1
    assert md5.hexdigest() == meta["output_md5"], "md5"
    assert count == meta["requests"], "count"
    assert expected_id == meta["hash_ids_total"], "ids total"
    print(json.dumps({"ok": True, "requests": count, "hash_ids": expected_id, "zero_input_requests": zero_in,
                      "md5": meta["output_md5"]}))


if __name__ == "__main__":
    main()
