"""serve-ladder, step 2: the text sets of the hybrid
traffic. Each request of the new trace (median_slice.py) gets one WildChat-1M conversation, written in the model's
chat form up to its last user message, generation prompt included, tokenized by the model's tokenizer, then cut on
the left to exactly the request's input length N: the 5 tokens of the empty system header, then the last N - 5 tokens
(N at most 11: the last N tokens). The sets are token ids, never text: one gzip file per set, one JSON list per line
of the trace.

The rules, applied in this order:
  1. the data: WildChat-1M at revision 7d6490e4, its 14 files checked by their sha256 (below, those of the revision's
     LFS listing); only the role and the text of each message are read, and the conversation's language (counted in
     the meta); every language is kept;
  2. the chat form (chat_template.jinja of revision ff433f54, read, not executed; its md5 is checked): the empty system
     header "<|im_start|>system\\n<|im_end|>\\n"; each user message "<|im_start|>user\\n" + text + "<|im_end|>\\n";
     each earlier assistant message as the template writes a past turn without tools (the text prefixed with
     "<think></think>" when it holds no think tag; a text holding both tags keeps what follows the last "</think>",
     prefixed with "<think></think>"; stripped; "<|im_start|>assistant\\n<|im_end|>\\n" when empty); then the generation
     prompt "<|im_start|>assistant\\n<think>\\n" (thinking on, the template's default); a message text that is null is
     read as empty (counted in the meta);
  3. repeated beginnings: one conversation per group of conversations whose first 512 tokens are equal,
     the first in the order of the files and rows; the 512 tokens are those of the whole conversation rendered (the
     header, every message, no generation prompt), the last assistant message included as it is written there
     ("<think></think>" + text, stripped);
  4. the requests of the 16 sets (lines 0 to 5,499 of the new trace in each set) are served from the longest to the
     shortest, ties in an order drawn once (the seed is in the meta); each takes the shortest remaining conversation
     whose context has at least N tokens (ties in an order drawn once too); a conversation serves once at most in the
     16 sets, so all of them may follow one another on one server start;
  4 bis. (so that the cache never reuses anything) no two requests of the 16 sets share their first
     block of BLOCK_TOKENS tokens (4,224: the cache's block with our options; what check_texts.py
     proves), since one server start may receive any of them: when, in the order of service of rule 4, a request's cut
     would repeat the first block of a request served before it, that conversation is set aside for that length (the
     pair length, conversation) and the assignment of rule 4 is made again with every pair set aside so far, until no
     first block repeats; the rounds and the pairs set aside are counted in the meta;
  5. the program stops, writing nothing, if it cannot fill the 16 sets, or if a first block
     still repeats after MAX_ROUNDS rounds.
Files written: set_01.jsonl.gz to set_16.jsonl.gz (gzip without a name or a time, so their md5 is the same at every
run) and meta.json (the rules, the seed, the sha256 and md5 of the inputs, the counts, the languages of the
conversations taken, each set's md5; no text). Nothing printed but counts and md5. check_texts.py checks the sets.
Usage (a venv with pyarrow 21.0.0 and tokenizers 0.23.3, the image's version):
  python -I -B fill_texts.py <new trace.jsonl> <WildChat-1M folder> <tokenizer folder> <new empty out folder>
"""
import bisect
import collections
import gzip
import hashlib
import json
import os
import random
import sys
import time
import zlib

DATASET = "allenai/WildChat-1M"
REVISION = "7d6490e462285cf85d91eabea0f9a954fbddcd1f"
WILDCHAT_SHA256 = {  # the LFS sha256 of the revision's 14 files (API listing)
    "train-00000-of-00014.parquet": "abec2a13129db8c0e6a2d3a51ff12644873c748205a6fdf6551fbcb34430e51c",
    "train-00001-of-00014.parquet": "f10fa35bb52703baad5e3177d3382d63b855fce9e9d1b9ab1fe2f0e762464f2a",
    "train-00002-of-00014.parquet": "9a4912ec14c1012970f57b6710518dda17dbf6cdfb9b6e694880f5456b0b031f",
    "train-00003-of-00014.parquet": "3f2d50ee227e32848f6c4fdb0f8ea543b379b2219bec72be9446e232d3d2a670",
    "train-00004-of-00014.parquet": "08c7e0c31edc120606d67cfa82486471d82945a7a414761501ea44b1ab0cd804",
    "train-00005-of-00014.parquet": "1caab40d8d4f01d76d8e1fa03e80f31b2f4d8b8b4c47cb3aa0280f4467e04555",
    "train-00006-of-00014.parquet": "0bd2fff31c74feb6b44b0397b4e7ab6285dd69ccbe4cc8b5f19c42cdbf691303",
    "train-00007-of-00014.parquet": "f498ea6771be5bf00d259ec76bd9fba51ceaa99c76147a0bb95fd7fa1769b984",
    "train-00008-of-00014.parquet": "a69578183dde5de1aa94134da2d7c2d13f00d88a577ef91140a492fbbbf10792",
    "train-00009-of-00014.parquet": "d2eb8868323274c60c9fd5437eaf2159a08ac278598b1197bc20ac04c633648a",
    "train-00010-of-00014.parquet": "328b0d702d91ffd47e51aff2de56d74d0f2b874a31f2530f1948474a582f0467",
    "train-00011-of-00014.parquet": "a458b915aeab7a4a81bd18770f33c3ebb908c91e67d916db5525819c88dbe778",
    "train-00012-of-00014.parquet": "5353f1a829ac86de165c2fb537a30d7d756259dbe37a8a0fa6ec791321a37d6e",
    "train-00013-of-00014.parquet": "440be579bf012a6e98d179b8dd0bedd73634e5527f7000c067d19c88b5cefa6c"}
TOKENIZER_REPO = "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4"
TOKENIZER_REVISION = "ff433f5493e25d631c9f12b5d55c674229923d02"
TOKENIZER_MD5 = {"tokenizer.json": "e7f0d67fb6f0824ce61e6b85b7d0ba57",
                 "tokenizer_config.json": "aecfb98579c4f0963991d56d1e2e37b0",
                 "special_tokens_map.json": "3606f6796f99e054e63264b6249b3077",
                 "chat_template.jinja": "ad95c284c17fa40f85342081b20ab546"}
COLUMNS = ["conversation.list.element.role", "conversation.list.element.content", "language"]
HEADER = "<|im_start|>system\n<|im_end|>\n"
GENERATION = "<|im_start|>assistant\n<think>\n"
SETS, LINES, SEED = 16, 5500, 20261130
DEDUP_TOKENS = 512
SHORT = 11  # header (5) + generation prompt (6): a request of at most this many tokens takes the last N tokens
BLOCK_TOKENS = 4224  # rule 4 bis: the prefix cache's block with our options (check_texts.py's default)
MAX_ROUNDS = 10


class Refused(SystemExit):
    pass


def file_digest(path, algo):
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def past_assistant(text):
    """A past assistant turn without tools, as chat_template.jinja writes it (lines 110 to 116 and 165 to 174)."""
    if "<think>" not in text and "</think>" not in text:
        text = "<think></think>" + text
    if "<think>" in text and "</think>" in text:
        text = "<think></think>" + text.split("</think>")[-1]
    text = text.strip()
    return "<|im_start|>assistant\n" + text + "<|im_end|>\n" if text else "<|im_start|>assistant\n<|im_end|>\n"


def render_context(messages):
    """The context at the last user turn, without the header: the messages up to the last user message, then the
    generation prompt (rule 2)."""
    msgs = [m for m in messages if m["role"] in ("user", "assistant")]
    last_user = max((i for i, m in enumerate(msgs) if m["role"] == "user"), default=-1)
    parts = []
    for m in msgs[:last_user + 1]:
        text = m["content"] or ""
        parts.append("<|im_start|>user\n" + text + "<|im_end|>\n" if m["role"] == "user" else past_assistant(text))
    return "".join(parts) + GENERATION


def render_full(messages):
    """The whole conversation, without the header (rule 3)."""
    parts = []
    for m in messages:
        if m["role"] not in ("user", "assistant"):
            continue
        text = m["content"] or ""
        parts.append("<|im_start|>user\n" + text + "<|im_end|>\n" if m["role"] == "user"
                     else "<|im_start|>assistant\n" + ("<think></think>" + text).strip() + "<|im_end|>\n")
    return "".join(parts)


def cut(header_ids, body_ids, n):
    """The request's token ids: the header then the last n - 5 tokens of the context; at most SHORT: the last n."""
    if n > SHORT:
        return header_ids + body_ids[len(body_ids) - (n - len(header_ids)):]
    return (header_ids + body_ids)[-n:]


def load_tokenizer(folder):
    for name, md5 in TOKENIZER_MD5.items():
        got = file_digest(os.path.join(folder, name), "md5")
        if got != md5:
            raise Refused("fill_texts.py: %s has md5 %s, not %s" % (name, got, md5))
    from tokenizers import Tokenizer
    return Tokenizer.from_file(os.path.join(folder, "tokenizer.json"))


def check_files(folder, expected):
    names = sorted(expected)
    for name in names:
        got = file_digest(os.path.join(folder, name), "sha256")
        if got != expected[name]:
            raise Refused("fill_texts.py: %s has sha256 %s, not that of revision %s" % (name, got, REVISION))
    return [os.path.join(folder, n) for n in names]


def read_trace(path, lines):
    with open(path, "rb") as f:
        raw = f.read()
    rows = [json.loads(l) for l in raw.decode().splitlines()[:lines]]
    if len(rows) < lines:
        raise Refused("fill_texts.py: the trace has %d lines, %d needed" % (len(rows), lines))
    return [r["input_length"] for r in rows], hashlib.md5(raw).hexdigest()


def batches(path, batch_rows=1000):
    """(first row index, rows) of a parquet file, read in batches of the three columns only."""
    import pyarrow.parquet as pq
    row = 0
    for b in pq.ParquetFile(path).iter_batches(batch_size=batch_rows, columns=COLUMNS):
        rows = b.to_pylist()
        yield row, rows
        row += len(rows)


def pass_one(files, tok, header_ids, counts):
    """One record per conversation: (file index, row, context length with the header, md5 of its first 512 tokens,
    language); the null texts counted."""
    out = []
    for fi, path in enumerate(files):
        for row0, rows in batches(path):
            convs = [r["conversation"] or [] for r in rows]
            counts["null_texts"] += sum(1 for c in convs for m in c if m["content"] is None)
            counts["without_user_message"] += sum(1 for c in convs if not any(m["role"] == "user" for m in c))
            ctx = tok.encode_batch([render_context(c) for c in convs], add_special_tokens=False)
            full = tok.encode_batch([render_full(c) for c in convs], add_special_tokens=False)
            for j, (r, a, b) in enumerate(zip(rows, ctx, full)):
                first = (header_ids + b.ids)[:DEDUP_TOKENS]
                out.append((fi, row0 + j, len(header_ids) + len(a.ids),
                            hashlib.md5(json.dumps(first).encode()).digest(), r["language"] or ""))
        print("pass 1: %s, %d conversations so far" % (os.path.basename(path), len(out)), flush=True)
    return out


def assign(records, lengths, sets, lines, seed, excluded=frozenset()):
    """Rule 4 ({(set, line): record index}, and the requests in their order of service), or Refused when a request
    finds no conversation long enough; a pair (length, record index) in excluded is skipped (rule 4 bis)."""
    rng = random.Random(seed)
    requests = [(k, i) for k in range(sets) for i in range(lines)]
    request_keys = [rng.random() for _ in requests]
    pool_keys = [rng.random() for _ in records]
    order = sorted(range(len(requests)), key=lambda q: (-lengths[requests[q][1]], request_keys[q]))
    pool = sorted(range(len(records)), key=lambda c: (records[c][2], pool_keys[c]))
    pool_len = [records[c][2] for c in pool]
    nxt = list(range(len(pool) + 1))  # the smallest free position at or after each position (union-find)

    def free(j):
        root = j
        while nxt[root] != root:
            root = nxt[root]
        while nxt[j] != root:
            nxt[j], j = root, nxt[j]
        return root
    out, served = {}, []
    for q in order:
        k, i = requests[q]
        j = free(bisect.bisect_left(pool_len, lengths[i]))
        while j < len(pool) and (lengths[i], pool[j]) in excluded:  # rule 4 bis: set aside for this length
            j = free(j + 1)
        if j == len(pool):
            raise Refused("fill_texts.py: no conversation left with at least %d tokens for set %d, line %d: the %d "
                          "sets cannot be filled" % (lengths[i], k + 1, i, sets))
        out[(k, i)] = pool[j]
        served.append((k, i))
        nxt[j] = j + 1
    return out, served


def cut_all(files, tok, header_ids, kept, chosen, lengths, block_tokens):
    """Pass 2: the cut of every request, compressed in memory ({(set, line): line}), and the md5 of the first block of
    each cut that reaches a whole block ({(set, line): digest})."""
    import pyarrow.parquet as pq
    by_file = collections.defaultdict(dict)  # file index -> {row: [(set, line)]}
    for (k, i), c in chosen.items():
        by_file[kept[c][0]].setdefault(kept[c][1], []).append((k, i))
    packed, firsts = {}, {}
    for fi, path in enumerate(files):
        want = by_file.get(fi, {})
        pf = pq.ParquetFile(path)
        row0 = 0
        for g in range(pf.metadata.num_row_groups):
            n_rows = pf.metadata.row_group(g).num_rows
            rows_here = [r for r in range(row0, row0 + n_rows) if r in want]
            if rows_here:
                table = pf.read_row_group(g, columns=COLUMNS).to_pylist()
                texts = [render_context(table[r - row0]["conversation"] or []) for r in rows_here]
                for r, enc in zip(rows_here, tok.encode_batch(texts, add_special_tokens=False)):
                    for k, i in want[r]:
                        ids = cut(header_ids, enc.ids, lengths[i])
                        if len(ids) != lengths[i]:
                            raise Refused("fill_texts.py: set %d, line %d: %d ids for %d" % (k + 1, i, len(ids),
                                                                                         lengths[i]))
                        packed[(k, i)] = zlib.compress(json.dumps(ids, separators=(",", ":")).encode() + b"\n", 6)
                        if len(ids) >= block_tokens:
                            firsts[(k, i)] = hashlib.md5(json.dumps(ids[:block_tokens]).encode()).digest()
            row0 += n_rows
        print("pass 2: %s" % os.path.basename(path), flush=True)
    return packed, firsts


def repeated(served, firsts):
    """Rule 4 bis: the requests whose first block was given to a request served before them."""
    seen, out = set(), []
    for q in served:
        if q in firsts:
            if firsts[q] in seen:
                out.append(q)
            seen.add(firsts[q])
    return out


def capacity(records, lengths):
    """How many sets of these lines the pool could fill without gluing conversations: the smallest over the lengths t
    of (conversations of at least t tokens) // (lines of at least t tokens)."""
    have = sorted(r[2] for r in records)
    need = sorted(lengths)
    return min((len(have) - bisect.bisect_left(have, t)) // (len(need) - bisect.bisect_left(need, t))
               for t in set(need))


def deterministic_gzip(path, lines):
    with open(path, "wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=6) as g:
            for line in lines:
                g.write(line)
    return file_digest(path, "md5")


def fill(trace, wildchat_dir, tokenizer_dir, out_dir, sets=SETS, lines=LINES, seed=SEED, expected=WILDCHAT_SHA256,
         block_tokens=BLOCK_TOKENS):
    if os.path.exists(out_dir) and os.listdir(out_dir):
        raise Refused("fill_texts.py: %s must be a new empty folder" % out_dir)
    t0 = time.time()
    tok = load_tokenizer(tokenizer_dir)
    header_ids = tok.encode(HEADER, add_special_tokens=False).ids
    gen_ids = tok.encode(GENERATION, add_special_tokens=False).ids
    if len(header_ids) + len(gen_ids) != SHORT:
        raise Refused("fill_texts.py: header %d and generation prompt %d tokens, not 5 and 6"
                      % (len(header_ids), len(gen_ids)))
    files = check_files(wildchat_dir, expected)
    lengths, trace_md5 = read_trace(trace, lines)
    counts = collections.Counter()
    records = pass_one(files, tok, header_ids, counts)
    seen, kept = set(), []
    for r in records:  # rule 3: the first of each group of equal first 512 tokens
        if r[3] not in seen:
            seen.add(r[3])
            kept.append(r)
    counts.update(conversations_read=len(records), kept_after_dedup=len(kept), dedup_groups=len(seen))
    cap = capacity(kept, lengths)
    excluded, rounds = set(), []
    while True:  # rules 4 and 4 bis: assign, cut, set aside the pairs whose first block repeats, assign again
        chosen, served = assign(kept, lengths, sets, lines, seed, frozenset(excluded))  # may refuse: nothing written
        packed, firsts = cut_all(files, tok, header_ids, kept, chosen, lengths, block_tokens)
        again = repeated(served, firsts)
        rounds.append(len(again))
        print("round %d: %d cuts whose first block of %d tokens repeats" % (len(rounds), len(again), block_tokens),
              flush=True)
        if not again:
            break
        if len(rounds) >= MAX_ROUNDS:
            raise Refused("fill_texts.py: a first block of %d tokens still repeats after %d rounds (rule 4 bis)"
                          % (block_tokens, MAX_ROUNDS))
        excluded |= {(lengths[i], chosen[(k, i)]) for k, i in again}
    os.makedirs(out_dir, exist_ok=True)
    langs = collections.Counter(kept[c][4] for c in chosen.values())
    out_sets = []
    for k in range(sets):
        name = "set_%02d.jsonl.gz" % (k + 1)
        md5 = deterministic_gzip(os.path.join(out_dir, name), (zlib.decompress(packed.pop((k, i))) for i in
                                                               range(lines)))
        out_sets.append({"file": name, "md5": md5, "lines": lines,
                         "tokens": sum(lengths[:lines])})
    meta = {"dataset": DATASET, "revision": REVISION, "license": "ODC-BY 1.0", "files_sha256": dict(expected),
            "columns_read": COLUMNS,
            "tokenizer": {"repo": TOKENIZER_REPO, "revision": TOKENIZER_REVISION, "files_md5": TOKENIZER_MD5,
                          "library": "tokenizers %s" % __import__("tokenizers").__version__,
                          "header_tokens": len(header_ids), "generation_prompt_tokens": len(gen_ids)},
            "trace": {"file": os.path.basename(trace), "md5": trace_md5, "lines_used": lines},
            "rules": "fill_texts.py's docstring, rules 1 to 5 and 4 bis (plan v5 3.2 to 3.7; 4 bis: the session's "
                     "free guard for D110 of 30/11)", "seed": seed,
            "first_block_rule": {"block_tokens": block_tokens, "repeated_per_round": rounds,
                                 "pairs_set_aside": len(excluded)},
            "sets": out_sets,
            "counts": dict(counts, conversations_used=len(chosen), sets_the_pool_could_fill=cap),
            "languages_used": dict(sorted(langs.items(), key=lambda x: (-x[1], x[0])))}
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
        f.write("\n")
    print("done in %d s: %d sets of %d lines, %d conversations used of %d kept (%d read); the pool could fill %d sets"
          % (time.time() - t0, sets, lines, len(chosen), len(kept), len(records), cap), flush=True)
    return meta


def main():
    if len(sys.argv) != 5:
        raise SystemExit("usage: fill_texts.py <new trace.jsonl> <WildChat-1M folder> <tokenizer folder> <out folder>")
    meta = fill(*sys.argv[1:5])
    print(json.dumps({"sets": meta["sets"], "counts": meta["counts"]}, indent=1))
    print("meta.json md5", file_digest(os.path.join(sys.argv[4], "meta.json"), "md5"))


if __name__ == "__main__":
    main()
