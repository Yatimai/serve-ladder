"""serve-ladder, step 2: the proof of the text sets written by
fill_texts.py, before they go to the volume. For every set of meta.json: its md5 is the meta's; it has one line per
line of the trace it was made for (the meta's count); each line is a list of token ids, of exactly the trace's input
length, every id below the tokenizer's vocabulary size; a line of more than 11 tokens starts with the 5 tokens of the
empty system header, and every line ends with the generation prompt (its last 6 tokens, or all of them for a line of
fewer). Then, over the 16 sets together (they may all follow one another on one server start): no first block of
block_tokens tokens comes back, so the server's prefix cache can never hit (a hit needs a whole first block; 4,224
tokens with our options). The dry run reads the block size in the server's log ("kv lcm block
sizes"); if it differs, this check runs again at that size before machine 1.
Also reported, not judged: the lines that reach a whole block, per set; the lines equal to another line (short
prompts can be equal without any cache hit, since they hold no whole block). Prints counts and md5 only.
Usage (the venv with tokenizers 0.23.3): python -I -B check_texts.py <sets folder> <new trace.jsonl> <tokenizer folder>
                                         [<block tokens, 4224 by default>]   (exit code 0 if every check holds)
"""
import collections
import gzip
import hashlib
import json
import os
import sys

HEADER = "<|im_start|>system\n<|im_end|>\n"
GENERATION = "<|im_start|>assistant\n<think>\n"
SHORT = 11


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def check(folder, trace_path, tokenizer_dir, block_tokens=4224):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(tokenizer_dir, "tokenizer.json"))
    header = tok.encode(HEADER, add_special_tokens=False).ids
    gen = tok.encode(GENERATION, add_special_tokens=False).ids
    vocab = tok.get_vocab_size(with_added_tokens=True)
    with open(os.path.join(folder, "meta.json")) as f:
        meta = json.load(f)
    with open(trace_path, "rb") as f:
        raw = f.read()
    lengths = [json.loads(l)["input_length"] for l in raw.decode().splitlines()]
    report = {"block_tokens": block_tokens, "vocab_size": vocab, "trace_md5": hashlib.md5(raw).hexdigest(),
              "trace_md5_as_meta": hashlib.md5(raw).hexdigest() == meta["trace"]["md5"], "sets": [],
              "failures": []}
    if not report["trace_md5_as_meta"]:
        report["failures"].append("the trace is not the one the sets were made for")
    first_blocks = collections.Counter()
    whole = collections.Counter()
    for s in meta["sets"]:
        path = os.path.join(folder, s["file"])
        got = {"file": s["file"], "md5": md5_file(path) if os.path.exists(path) else None}
        bad = collections.Counter()
        n_lines = reaching = 0
        if got["md5"] == s["md5"]:
            with gzip.open(path, "rt") as f:
                for i, line in enumerate(f):
                    n_lines += 1
                    ids = json.loads(line)
                    if not isinstance(ids, list) or not all(type(x) is int for x in ids):
                        bad["not a list of integers"] += 1
                        continue
                    if i >= len(lengths) or len(ids) != lengths[i]:
                        bad["length differs from the trace"] += 1
                    if ids and not 0 <= min(ids) <= max(ids) < vocab:
                        bad["id outside the vocabulary"] += 1
                    if len(ids) > SHORT and ids[:len(header)] != header:
                        bad["no header"] += 1
                    if ids[-len(gen):] != gen[-len(ids):]:
                        bad["no generation prompt at the end"] += 1
                    whole[hashlib.md5(line.encode()).digest()] += 1
                    if len(ids) >= block_tokens:
                        reaching += 1
                        first_blocks[hashlib.md5(json.dumps(ids[:block_tokens]).encode()).digest()] += 1
        else:
            bad["md5 differs from the meta"] += 1
        if got["md5"] == s["md5"] and n_lines != s["lines"]:
            bad["%d lines, not %d" % (n_lines, s["lines"])] += 1
        got.update(lines=n_lines, lines_with_a_whole_block=reaching, problems=dict(bad))
        report["sets"].append(got)
        for problem, count in bad.items():
            report["failures"].append("%s: %s (%d)" % (s["file"], problem, count))
    repeated = sum(c for c in first_blocks.values() if c > 1)
    report["first_blocks"] = {"lines": sum(first_blocks.values()), "distinct": len(first_blocks),
                              "lines_whose_first_block_comes_back": repeated}
    report["equal_lines_not_judged"] = sum(c for c in whole.values() if c > 1)
    if repeated:
        report["failures"].append("%d lines share their first block of %d tokens with another line"
                                  % (repeated, block_tokens))
    if len(meta["sets"]) != 16:
        report["failures"].append("%d sets in the meta, not 16" % len(meta["sets"]))
    report["ok"] = not report["failures"]
    return report


def main():
    if len(sys.argv) not in (4, 5):
        raise SystemExit("usage: check_texts.py <sets folder> <new trace.jsonl> <tokenizer folder> [<block tokens>]")
    report = check(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) == 5 else 4224)
    print(json.dumps(report, indent=1))
    sys.exit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
