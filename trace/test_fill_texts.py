"""Test of fill_texts.py on the PC, with the real tokenizer (its md5 checked) and invented
WildChat-like files (two small parquet files written here, with a decoy column that must never be read).
Checks: the chat form of a context (user and assistant turns, think tags, empty and null texts, no user message,
other roles left out); the left cut (header then the last N - 5 tokens; at most 11 tokens, the last N); on the invented
data: every line has exactly the trace's length, starts with the header and ends with the generation prompt; the
assignment equals a slow reference written here (longest request first, the shortest remaining conversation long
enough, ties by the seeded draws), each conversation used once at most, the repeated beginning dropped (the first one
kept), the languages counted; rule 4 bis (two conversations ending with the same long message, cut at the same
length, would give the same first block: the second is set aside for that length; no first block repeats in the
written sets; the rounds in the meta); two runs give the same md5; only the three columns are read; a set that cannot
be filled,
a file whose sha256 differs, a tokenizer file whose md5 differs, an out folder not empty: refused, nothing written.
On the real data (first 2,000 conversations of the first file; counts only): tokenizing the header with a text gives
the header's tokens then the text's (the property rule 3 relies on), and the tokenizers library gives the same ids as
transformers' AutoTokenizer (what vLLM loads).
Planted defects (each must make its own check fail): no header in the cut; the longest conversation taken instead of
the shortest; the first N tokens instead of the last ones; the dedup turned off; the gzip time not fixed; the shortest
request served first; rule 4 bis turned off. The test uses a first block of 20 tokens (block_tokens), so that small
invented conversations reach it.
Usage (the venv with pyarrow 21.0.0, tokenizers 0.23.3, transformers 5.22.2):
  python -I -B test_fill_texts.py <tokenizer folder> <WildChat-1M folder> <empty work dir>
"""
import collections
import gzip
import hashlib
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fill_texts as ft  # noqa: E402

CHECKS = []


def check(name, ok, *details):
    CHECKS.append((name, bool(ok), details))


def refused(fn, *a, **kw):
    try:
        fn(*a, **kw)
    except SystemExit as e:
        return str(e)
    return None


def words(seed, n):
    rng = random.Random(seed)
    vocab = ["river", "stone", "light", "garden", "number", "letter", "window", "orange", "silver", "market",
             "planet", "corner", "bridge", "summer", "winter", "travel", "pencil", "rocket", "forest", "castle"]
    return " ".join(rng.choice(vocab) for _ in range(n))


def conversations():
    """(language, messages) of the invented data; marker mNN at the end of each last user message."""
    convs = []
    for c in range(40):
        n = 5 + 37 * (c % 13) + c  # various lengths
        msgs = [{"role": "user", "content": words(c, n) + " m%02d" % c}]
        if c % 3 == 0:  # a multi-turn conversation: the marker moves to the last user message
            msgs = [{"role": "user", "content": words(100 + c, 20)},
                    {"role": "assistant", "content": words(200 + c, 15)},
                    {"role": "user", "content": words(c, n) + " m%02d" % c},
                    {"role": "assistant", "content": "final answer " + words(300 + c, 10)}]
        convs.append(("English" if c % 4 else "French", msgs))
    long_start = words(999, 700)  # two conversations with the same first 512 tokens: the second is dropped
    convs.append(("English", [{"role": "user", "content": long_start + " m40"}]))
    convs.append(("English", [{"role": "user", "content": long_start + " m41"}]))
    convs.append(("German", [{"role": "user", "content": words(42, 30) + " m42"},
                             {"role": "assistant", "content": None}]))
    shared = words(888, 600)  # rule 4 bis: two conversations ending with the same long message, different beginnings
    for c in (43, 44):
        convs.append(("English", [{"role": "user", "content": words(500 + c, 12)},
                                  {"role": "assistant", "content": words(600 + c, 8)},
                                  {"role": "user", "content": shared + " m%02d" % c}]))
    convs.append(("Spanish", [{"role": "user", "content": words(45, 700) + " m45"}]))  # a long one in reserve
    return convs


def pair_length(tok):
    """A length at which the cuts of conversations 43 and 44 start inside their common last message: the first block
    of 20 tokens is then the same for both (rule 4 bis)."""
    tail = tok.encode("<|im_start|>user\n" + words(888, 600) + " m43<|im_end|>\n" + ft.GENERATION,
                      add_special_tokens=False).ids
    return 5 + len(tail) - 20


def write_parquet(folder, convs):
    import pyarrow as pa
    import pyarrow.parquet as pq
    msg = pa.struct([("content", pa.string()), ("role", pa.string()), ("hashed_ip", pa.string())])
    halves = [convs[:len(convs) // 2], convs[len(convs) // 2:]]
    names = []
    for h, part in enumerate(halves):
        table = pa.table({"conversation": pa.array([[dict(m, hashed_ip="decoy") for m in c] for _, c in part],
                                                   type=pa.list_(msg)),
                          "language": pa.array([lang for lang, _ in part]),
                          "hashed_ip": pa.array(["decoy"] * len(part))})
        name = "part-%d.parquet" % h
        pq.write_table(table, os.path.join(folder, name), row_group_size=7)
        names.append(name)
    return {n: ft.file_digest(os.path.join(folder, n), "sha256") for n in names}


def write_trace(path, lengths):
    with open(path, "w") as f:
        for i, n in enumerate(lengths):
            f.write(json.dumps({"timestamp": i * 0.1, "input_length": n, "output_length": 3, "hash_ids": [i]},
                               separators=(",", ":")) + "\n")


def read_set(path):
    with gzip.open(path, "rt") as f:
        return [json.loads(l) for l in f]


def reference(convs, tok, header_ids, lengths, sets, lines, seed, block):
    """The slow reference of rules 3, 4 and 4 bis: ({(set, line): conversation index}, the repeats of each round)."""
    full, ctxlen, bodies = [], [], []
    for _, c in convs:
        full.append(hashlib.md5(json.dumps((header_ids + tok.encode(ft.render_full(c), add_special_tokens=False).ids)
                                           [:512]).encode()).digest())
        bodies.append(tok.encode(ft.render_context(c), add_special_tokens=False).ids)
        ctxlen.append(len(header_ids) + len(bodies[-1]))
    kept, seen = [], set()
    for i, h in enumerate(full):
        if h not in seen:
            seen.add(h)
            kept.append(i)
    excluded, rounds = set(), []
    while True:
        rng = random.Random(seed)
        reqs = [(k, i) for k in range(sets) for i in range(lines)]
        rkey = [rng.random() for _ in reqs]
        ckey = {c: rng.random() for c in kept}
        left, out, served = set(kept), {}, []
        for q in sorted(range(len(reqs)), key=lambda q: (-lengths[reqs[q][1]], rkey[q])):
            k, i = reqs[q]
            fit = [c for c in left if ctxlen[c] >= lengths[i] and (lengths[i], c) not in excluded]
            if not fit:
                return None, rounds
            c = min(fit, key=lambda c: (ctxlen[c], ckey[c]))
            left.discard(c)
            out[(k, i)] = c
            served.append((k, i))
        firsts, again = set(), []
        for q in served:  # rule 4 bis, in the order of service (block > 11: every such cut starts with the header)
            n = lengths[q[1]]
            if n >= block:
                body = bodies[out[q]]
                first = tuple((header_ids + body[len(body) - (n - 5):])[:block])
                if first in firsts:
                    again.append(q)
                firsts.add(first)
        rounds.append(len(again))
        if not again:
            return out, rounds
        excluded |= {(lengths[q[1]], out[q]) for q in again}


def set_checks(out_dir, convs, tok, header_ids, gen_ids, lengths, sets, lines, want_map):
    """Checks of a written fill, by name: True when the check holds."""
    data = [read_set(os.path.join(out_dir, "set_%02d.jsonl.gz" % (k + 1))) for k in range(sets)]
    got_map, bad_marker = {}, 0
    for k in range(sets):
        for i, ids in enumerate(data[k]):
            if len(ids) < 20:  # too short to carry its marker: left out of the comparison
                continue
            text = tok.decode(ids[-15:], skip_special_tokens=False)
            found = [c for c in range(len(convs)) if (" m%02d<|im_end|>" % c) in text]
            if len(found) == 1:
                got_map[(k, i)] = found[0]
            else:
                bad_marker += 1
    return {
        "every line has the trace's length": all(len(data[k]) == lines and all(
            len(ids) == lengths[i] for i, ids in enumerate(data[k])) for k in range(sets)),
        "every line longer than 11 starts with the header": all(
            ids[:5] == header_ids for d in data for ids in d if len(ids) > 11),
        "every line ends with the generation prompt": all(ids[-6:] == gen_ids for d in data for ids in d if len(ids) >= 6),
        "the assignment equals the reference": bad_marker == 0 and got_map == {
            key: c for key, c in want_map.items() if lengths[key[1]] >= 20},
        "a conversation used once at most": len(set(got_map.values())) == len(got_map),
        "the repeated beginning dropped, the first kept": 41 not in got_map.values(),
        "no first block of 20 tokens repeats across the sets (rule 4 bis)": len(
            [ids[:20] for d in data for ids in d if len(ids) >= 20]) == len(
            {tuple(ids[:20]) for d in data for ids in d if len(ids) >= 20}),
    }


def main():
    tok_dir, wild_dir, work = sys.argv[1], sys.argv[2], sys.argv[3]
    if os.listdir(work):
        raise SystemExit("the work folder must be empty")
    tok = ft.load_tokenizer(tok_dir)
    header_ids = tok.encode(ft.HEADER, add_special_tokens=False).ids
    gen_ids = tok.encode(ft.GENERATION, add_special_tokens=False).ids
    check("header 5 tokens, generation prompt 6", len(header_ids) == 5 and len(gen_ids) == 6)

    # the chat form
    conv = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "  Hello "},
            {"role": "system", "content": "ignored"}, {"role": "user", "content": None},
            {"role": "assistant", "content": "a<think>b</think>c"}, {"role": "user", "content": "last"},
            {"role": "assistant", "content": "not in the context"}]
    want = ("<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>  Hello<|im_end|>\n"
            "<|im_start|>user\n<|im_end|>\n<|im_start|>assistant\n<think></think>c<|im_end|>\n"
            "<|im_start|>user\nlast<|im_end|>\n<|im_start|>assistant\n<think>\n")
    check("chat form of a context (think tags, null text, other roles, stops at the last user message)",
          ft.render_context(conv) == want)
    check("chat form: an empty assistant text", ft.past_assistant("") == "<|im_start|>assistant\n<think></think><|im_end|>\n")
    check("chat form: no user message, the generation prompt only", ft.render_context(
        [{"role": "assistant", "content": "x"}]) == ft.GENERATION)
    check("full form as the study's (last answer included)", ft.render_full(conv[:2]) ==
          "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>  Hello<|im_end|>\n")
    body = list(range(100, 140))
    check("cut: header then the last N - 5", ft.cut(header_ids, body, 20) == header_ids + body[-15:])
    check("cut: 11 tokens, the last 11", ft.cut(header_ids, body, 11) == (header_ids + body)[-11:])
    check("cut: the whole context", ft.cut(header_ids, body, 45) == header_ids + body)

    # invented data
    convs = conversations()
    data_dir = os.path.join(work, "data")
    os.makedirs(data_dir)
    sha = write_parquet(data_dir, convs)
    lengths = [30, 9, 300, 120, 30, 60, 250, 11, 400, 45, pair_length(tok)]
    sets, lines = 3, len(lengths)
    trace = os.path.join(work, "trace.jsonl")
    write_trace(trace, lengths)
    want_map, want_rounds = reference(convs, tok, header_ids, lengths, sets, lines, ft.SEED, 20)
    check("the reference fills the invented sets, rule 4 bis at work (a repeat, then none)", want_map is not None
          and want_rounds[0] >= 1 and want_rounds[-1] == 0, want_rounds)
    read_columns = []
    import pyarrow.parquet as pq
    real_iter, real_rg = pq.ParquetFile.iter_batches, pq.ParquetFile.read_row_group

    def spy_iter(self, *a, **kw):
        read_columns.append(tuple(kw.get("columns") or ()))
        return real_iter(self, *a, **kw)

    def spy_rg(self, i, *a, **kw):
        read_columns.append(tuple(kw.get("columns") or ()))
        return real_rg(self, i, *a, **kw)
    pq.ParquetFile.iter_batches, pq.ParquetFile.read_row_group = spy_iter, spy_rg
    out1 = os.path.join(work, "out1")
    meta = ft.fill(trace, data_dir, tok_dir, out1, sets=sets, lines=lines, expected=sha, block_tokens=20)
    pq.ParquetFile.iter_batches, pq.ParquetFile.read_row_group = real_iter, real_rg
    for name, ok in set_checks(out1, convs, tok, header_ids, gen_ids, lengths, sets, lines, want_map).items():
        check("invented data: " + name, ok)
    check("only the role, the text and the language are read", read_columns and set(read_columns)
          == {tuple(ft.COLUMNS)}, set(read_columns))
    langs = collections.Counter(convs[c][0] for c in want_map.values())
    check("languages of the conversations taken counted", meta["languages_used"] == dict(langs), meta["languages_used"])
    check("counts: read, kept, null texts", meta["counts"]["conversations_read"] == 46
          and meta["counts"]["kept_after_dedup"] == 45 and meta["counts"]["null_texts"] == 1, meta["counts"])
    check("rule 4 bis: the rounds and the pairs set aside in the meta, as the reference", meta["first_block_rule"] == {
        "block_tokens": 20, "repeated_per_round": want_rounds, "pairs_set_aside": sum(want_rounds)},
          meta["first_block_rule"])
    out2 = os.path.join(work, "out2")
    meta2 = ft.fill(trace, data_dir, tok_dir, out2, sets=sets, lines=lines, expected=sha, block_tokens=20)
    check("two runs give the same files (md5)", [s["md5"] for s in meta["sets"]] == [s["md5"] for s in meta2["sets"]]
          and ft.file_digest(os.path.join(out1, "meta.json"), "md5") == ft.file_digest(os.path.join(out2, "meta.json"),
                                                                                         "md5"))
    out3 = os.path.join(work, "out3")
    msg = refused(ft.fill, trace, data_dir, tok_dir, out3, sets=40, lines=lines, expected=sha, block_tokens=20)
    check("a set that cannot be filled is refused, nothing written", msg and "cannot be filled" in msg
          and not os.path.exists(out3), msg)
    msg = refused(ft.fill, trace, data_dir, tok_dir, os.path.join(work, "out4"), sets=sets, lines=lines,
                  expected=dict(sha, **{"part-0.parquet": "0" * 64}))
    check("a file whose sha256 differs is refused", msg and "sha256" in msg, msg)
    real_md5 = dict(ft.TOKENIZER_MD5)
    ft.TOKENIZER_MD5["tokenizer.json"] = "0" * 32
    msg = refused(ft.fill, trace, data_dir, tok_dir, os.path.join(work, "out5"), sets=sets, lines=lines, expected=sha)
    ft.TOKENIZER_MD5.update(real_md5)
    check("a tokenizer file whose md5 differs is refused", msg and "tokenizer.json" in msg, msg)
    msg = refused(ft.fill, trace, data_dir, tok_dir, out1, sets=sets, lines=lines, expected=sha)
    check("an out folder not empty is refused", msg and "new empty folder" in msg, msg)

    # planted defects
    planted = []

    def planted_run(label, key, patch, unpatch):
        patch()
        try:
            out = os.path.join(work, "planted_" + label.replace(" ", "_"))
            ft.fill(trace, data_dir, tok_dir, out, sets=sets, lines=lines, expected=sha, block_tokens=20)
            got = set_checks(out, convs, tok, header_ids, gen_ids, lengths, sets, lines, want_map)
            planted.append((label, not all(got[k] for k in key)))
        except SystemExit as e:
            planted.append((label, "refused " + str(e)[:80]))
        finally:
            unpatch()
    real_cut, real_assign, real_gz, real_repeated = ft.cut, ft.assign, ft.deterministic_gzip, ft.repeated
    planted_run("no header in the cut", ["every line longer than 11 starts with the header"],
                lambda: setattr(ft, "cut", lambda h, b, n: (b[:1] * n + b)[-n:]),  # the right length, no header
                lambda: setattr(ft, "cut", real_cut))
    planted_run("the first N tokens instead of the last ones", ["every line ends with the generation prompt"],
                lambda: setattr(ft, "cut", lambda h, b, n: (h + b)[:n]), lambda: setattr(ft, "cut", real_cut))

    def longest(records, lengths_, sets_, lines_, seed, excluded=frozenset()):
        out, left, served = {}, set(range(len(records))), []  # the longest request first, as the real one
        for k, i in sorted(((k, i) for k in range(sets_) for i in range(lines_)), key=lambda q: -lengths_[q[1]]):
            c = max((c for c in left if records[c][2] >= lengths_[i] and (lengths_[i], c) not in excluded),
                    key=lambda c: records[c][2])
            left.discard(c)
            out[(k, i)] = c
            served.append((k, i))
        return out, served
    planted_run("the longest conversation instead of the shortest", ["the assignment equals the reference"],
                lambda: setattr(ft, "assign", longest), lambda: setattr(ft, "assign", real_assign))

    real_md5_fn = ft.hashlib.md5

    class Unique:
        n = 0

        def __init__(self, data=b""):
            Unique.n += 1
            self.v = real_md5_fn(data + str(Unique.n).encode())

        def digest(self):
            return self.v.digest()

        def hexdigest(self):
            return self.v.hexdigest()

    def no_dedup():  # every conversation's first-512 md5 made unique: no group of two
        ft.hashlib.md5 = Unique

    def undo():
        ft.hashlib.md5 = real_md5_fn
    planted_run("the dedup turned off", ["the repeated beginning dropped, the first kept",
                                         "the assignment equals the reference"], no_dedup, undo)

    runs = [0]

    def timed_gzip(path, lines_):
        runs[0] += 1
        with open(path, "wb") as raw:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=12345 + runs[0]) as g:
                for line in lines_:
                    g.write(line)
        return ft.file_digest(path, "md5")
    ft.deterministic_gzip = timed_gzip
    o1, o2 = os.path.join(work, "planted_gz1"), os.path.join(work, "planted_gz2")
    m1 = ft.fill(trace, data_dir, tok_dir, o1, sets=sets, lines=lines, expected=sha, block_tokens=20)
    m2 = ft.fill(trace, data_dir, tok_dir, o2, sets=sets, lines=lines, expected=sha, block_tokens=20)
    ft.deterministic_gzip = real_gz
    planted.append(("the gzip time not fixed", [s["md5"] for s in m1["sets"]] != [s["md5"] for s in m2["sets"]]))

    def shortest_first(records, lengths_, sets_, lines_, seed, excluded=frozenset()):
        rng = random.Random(seed)  # serve the shortest request first, then take the shortest long enough
        reqs = [(k, i) for k in range(sets_) for i in range(lines_)]
        [rng.random() for _ in reqs]
        keys = [rng.random() for _ in records]
        left, out, served = set(range(len(records))), {}, []
        for k, i in sorted(reqs, key=lambda q: lengths_[q[1]]):
            c = min((c for c in left if records[c][2] >= lengths_[i] and (lengths_[i], c) not in excluded),
                    key=lambda c: (records[c][2], keys[c]))
            left.discard(c)
            out[(k, i)] = c
            served.append((k, i))
        return out, served
    planted_run("the shortest request served first", ["the assignment equals the reference"],
                lambda: setattr(ft, "assign", shortest_first), lambda: setattr(ft, "assign", real_assign))
    planted_run("rule 4 bis turned off", ["no first block of 20 tokens repeats across the sets (rule 4 bis)",
                                          "the assignment equals the reference"],
                lambda: setattr(ft, "repeated", lambda served, firsts: []),
                lambda: setattr(ft, "repeated", real_repeated))
    for label, caught in planted:
        check("planted defect seen: " + label, caught is True, caught)

    # real data: the split property and the two libraries
    from transformers import AutoTokenizer
    import pyarrow.parquet as pq2
    only = os.path.join(work, "tok_only")
    os.makedirs(only)
    for n in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        with open(os.path.join(tok_dir, n), "rb") as a, open(os.path.join(only, n), "wb") as b:
            b.write(a.read())
    hf = AutoTokenizer.from_pretrained(only, trust_remote_code=False)
    first = sorted(os.listdir(wild_dir))[0]
    pf = pq2.ParquetFile(os.path.join(wild_dir, first))
    rows = pf.read_row_groups([0, 1], columns=ft.COLUMNS).to_pylist()
    ctx = [ft.render_context(r["conversation"] or []) for r in rows]
    full = [ft.render_full(r["conversation"] or []) for r in rows]
    a = [e.ids for e in tok.encode_batch([ft.HEADER + t for t in full], add_special_tokens=False)]
    b = [header_ids + e.ids for e in tok.encode_batch(full, add_special_tokens=False)]
    check("real data: header + text tokenized together = header's tokens + text's (%d conversations)" % len(rows),
          a == b and len(rows) == 2000, sum(x != y for x, y in zip(a, b)))
    c = [e.ids for e in tok.encode_batch(ctx[:500], add_special_tokens=False)]
    d = [hf.encode(t, add_special_tokens=False) for t in ctx[:500]]
    check("real data: tokenizers and transformers give the same ids (500 contexts)", c == d,
          sum(x != y for x, y in zip(c, d)))

    for name, ok, details in CHECKS:
        print("%-100s %s %s" % (name, "ok" if ok else "FAILED", "" if ok else " ".join(str(x)[:300] for x in details)))
    print("%d checks, %d failed" % (len(CHECKS), sum(not ok for _, ok, _ in CHECKS)))
    sys.exit(0 if all(ok for _, ok, _ in CHECKS) else 1)


if __name__ == "__main__":
    main()
