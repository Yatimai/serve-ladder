"""Test of check_texts.py on the PC, with the real tokenizer and 16 small invented sets (a block of 20
tokens instead of 4,224, so that small lines reach it). The good sets pass. Planted defects, each on a fresh copy, each
must be named by its own failure: a set changed after the meta (md5), a line one token too long, an id outside the
vocabulary, two lines of different sets with the same first block, a line without the header, a line without the
generation prompt, a set with one line less, the trace of another set of lines, 15 sets in the meta. And at the real
block size (4,224), the same repeated first block is not seen (it is shorter than a block): the size is a parameter.
Usage (the venv with tokenizers 0.23.3): python -I -B test_check_texts.py <tokenizer folder> <empty work dir>
"""
import gzip
import hashlib
import json
import os
import random
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import check_texts as ct  # noqa: E402

CHECKS = []


def check(name, ok, *details):
    CHECKS.append((name, bool(ok), details))


def write_gz(path, rows):
    with open(path, "wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as g:
            for ids in rows:
                g.write((json.dumps(ids, separators=(",", ":")) + "\n").encode())
    return ct.md5_file(path)


def make(folder, header, gen, lengths, n_sets=16):
    """16 sets whose lines are header + distinct filler + generation prompt, at the trace's lengths."""
    os.makedirs(folder)
    trace = os.path.join(folder, "trace.jsonl")
    with open(trace, "w") as f:
        for i, n in enumerate(lengths):
            f.write(json.dumps({"timestamp": i * 0.1, "input_length": n, "output_length": 2, "hash_ids": [i]}) + "\n")
    rng = random.Random(7)
    sets = []
    for k in range(n_sets):
        rows = []
        for n in lengths:
            if n > ct.SHORT:
                rows.append(header + [rng.randrange(1000, 131072) for _ in range(n - 11)] + gen)
            else:
                rows.append(gen[-n:] if n <= 6 else [rng.randrange(1000, 131072) for _ in range(n - 6)] + gen)
        name = "set_%02d.jsonl.gz" % (k + 1)
        sets.append({"file": name, "md5": write_gz(os.path.join(folder, name), rows), "lines": len(lengths)})
    with open(trace, "rb") as f:
        tmd5 = hashlib.md5(f.read()).hexdigest()
    with open(os.path.join(folder, "meta.json"), "w") as f:
        json.dump({"sets": sets, "trace": {"md5": tmd5}}, f)
    return trace


def rows_of(folder, k):
    with gzip.open(os.path.join(folder, "set_%02d.jsonl.gz" % k), "rt") as f:
        return [json.loads(l) for l in f]


def rewrite(folder, k, rows, update_meta=True):
    md5 = write_gz(os.path.join(folder, "set_%02d.jsonl.gz" % k), rows)
    if update_meta:
        with open(os.path.join(folder, "meta.json")) as f:
            meta = json.load(f)
        meta["sets"][k - 1]["md5"] = md5  # the meta's line count is left as it was
        with open(os.path.join(folder, "meta.json"), "w") as f:
            json.dump(meta, f)


def main():
    tok_dir, work = sys.argv[1], sys.argv[2]
    if os.listdir(work):
        raise SystemExit("the work folder must be empty")
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(tok_dir, "tokenizer.json"))
    header = tok.encode(ct.HEADER, add_special_tokens=False).ids
    gen = tok.encode(ct.GENERATION, add_special_tokens=False).ids
    lengths = [30, 4, 9, 11, 12, 25, 40, 18, 22, 60]
    good = os.path.join(work, "good")
    trace = make(good, header, gen, lengths)
    r = ct.check(good, trace, tok_dir, 20)
    check("good sets pass", r["ok"] and r["first_blocks"]["lines_whose_first_block_comes_back"] == 0
          and len(r["sets"]) == 16 and r["vocab_size"] == 131072, r["failures"])
    check("lines reaching a whole block counted (30, 25, 40, 22, 60)", all(s["lines_with_a_whole_block"] == 5 for s in r["sets"]),
          [s["lines_with_a_whole_block"] for s in r["sets"]][:3])

    def copy(name):
        d = os.path.join(work, name)
        shutil.copytree(good, d)
        return d

    planted = []
    d = copy("md5")
    rows = rows_of(d, 3)
    rows[0] = rows[0][:5] + [rows[0][5] + 1 if rows[0][5] < 131071 else 1000] + rows[0][6:]
    rewrite(d, 3, rows, update_meta=False)
    planted.append(("a set changed after the meta", ct.check(d, trace, tok_dir, 20), "set_03.jsonl.gz: md5 differs"))
    d = copy("long")
    rows = rows_of(d, 2)
    rows[6] = rows[6][:5] + [1234] + rows[6][5:]
    rewrite(d, 2, rows)
    planted.append(("a line one token too long", ct.check(d, trace, tok_dir, 20), "length differs from the trace"))
    d = copy("vocab")
    rows = rows_of(d, 4)
    rows[0][7] = 131072
    rewrite(d, 4, rows)
    planted.append(("an id outside the vocabulary", ct.check(d, trace, tok_dir, 20), "id outside the vocabulary"))
    d = copy("block")
    a, b = rows_of(d, 5), rows_of(d, 9)
    b[6] = a[0][:20] + b[6][20:]  # line 6 of set 9 (40 tokens) begins with the first 20 tokens of line 0 of set 5
    rewrite(d, 9, b)
    r_block = ct.check(d, trace, tok_dir, 20)
    planted.append(("two lines with the same first block", r_block, "share their first block of 20 tokens"))
    d = copy("header")
    rows = rows_of(d, 6)
    rows[4] = [999] + rows[4][1:]
    rewrite(d, 6, rows)
    planted.append(("a line without the header", ct.check(d, trace, tok_dir, 20), "no header"))
    d = copy("gen")
    rows = rows_of(d, 7)
    rows[2] = rows[2][:-1] + [5000]
    rewrite(d, 7, rows)
    planted.append(("a line without the generation prompt", ct.check(d, trace, tok_dir, 20),
                    "no generation prompt at the end"))
    d = copy("count")
    rows = rows_of(d, 8)[:-1]
    rewrite(d, 8, rows)
    planted.append(("a set with one line less", ct.check(d, trace, tok_dir, 20), "9 lines, not 10"))
    d = copy("trace")
    other = os.path.join(d, "other_trace.jsonl")
    with open(trace) as f, open(other, "w") as g:
        g.write(f.read().replace('"input_length": 30', '"input_length": 31'))
    planted.append(("the trace of another set of lines", ct.check(d, other, tok_dir, 20),
                    "the trace is not the one the sets were made for"))
    d = copy("fifteen")
    with open(os.path.join(d, "meta.json")) as f:
        meta = json.load(f)
    meta["sets"] = meta["sets"][:15]
    with open(os.path.join(d, "meta.json"), "w") as f:
        json.dump(meta, f)
    planted.append(("15 sets in the meta", ct.check(d, trace, tok_dir, 20), "15 sets in the meta, not 16"))
    for label, rep, words in planted:
        check("planted defect seen: " + label, not rep["ok"] and any(words in x for x in rep["failures"]),
              rep["failures"])
    r = ct.check(os.path.join(work, "block"), trace, tok_dir, 4224)
    check("at 4,224 tokens the same lines share no whole block (the size is a parameter)", r["ok"], r["failures"])

    for name, ok, details in CHECKS:
        print("%-80s %s %s" % (name, "ok" if ok else "FAILED", "" if ok else " ".join(str(x)[:300] for x in details)))
    print("%d checks, %d failed" % (len(CHECKS), sum(not ok for _, ok, _ in CHECKS)))
    sys.exit(0 if all(ok for _, ok, _ in CHECKS) else 1)


if __name__ == "__main__":
    main()
