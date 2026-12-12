"""serve-ladder step3_tail: the tests of kernel_table.py, on the fabricated world of test_gap_tables.py and two
fabricated reports in the form nsys writes them.

Usage: PYTHONDONTWRITEBYTECODE=1 python3 -I -B test_kernel_table.py <empty scratch folder>
Prints one line per check and the counts; exit code 0 when every check holds and every planted defect is seen.

The window: 600 steps of copy 0 (ranks 156 to 755), one range per step named by its composition; one of them carries
a wrong composition. The operations of a step, with times set by its composition: a kernel launched once per answer,
a kernel whose time grows with the prompt tokens read, a memory copy, a kernel launched after the end of the range
(the sampling), a kernel launched exactly at the start of the range, a kernel present in one step out of four, and
three small kernels; three operations come before the window. The expected rows are computed apart from the world.

Planted defects: each one is a change of kernel_table.py's text, loaded as a module; the same checks must then fail.
"""
import contextlib
import io
import json
import os
import statistics
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kernel_table  # noqa: E402
import test_gap_tables as world  # noqa: E402

FIRST, LAST = 156, 755  # the last traced step is the longest of the steps that follow
WRONG = 300  # the step whose range carries a wrong composition
RESULTS, QUIET = [], [False]


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    if not QUIET[0]:
        print("%s %s%s" % ("ok  " if ok else "FAIL", name, "" if ok or not detail else ": %s" % (detail,)))


def composition(st):
    prompts = [s for s, before, prompt in st["comp"].values() if before < prompt]
    answers = [s for s, before, prompt in st["comp"].values() if before >= prompt]
    return (len(prompts), sum(prompts), len(answers), sum(answers))


def operations(st):
    """The operations of a step: (name, offset from the start of its range in ns, duration in ns)."""
    _, prompt_tokens, answers, _ = composition(st)
    ops = [("edge_kernel", 0, 7000), ("[CUDA memcpy Host-to-Device]", 1000, 20000)]
    ops += [("decode_kernel", 30000 + 60000 * a, 50000) for a in range(answers)]
    ops += [("attention_kernel", 400000 + 1500000 * j, 1000000 + 300 * prompt_tokens) for j in range(2)]
    ops.append(("sampler_kernel", int(st["dur"] * 1e9) - 150000, 100000))
    if st["k"] % 4 == 0:
        ops.append(("rare_kernel", 200000, 400000))
    ops += [("small_kernel_%d" % j, 250000 + 1000 * j, 6000 - 1000 * j) for j in (1, 2, 3)]
    return ops


def start_ns(steps, k):
    return int(round((steps[k - 1]["R"] - 5000.0) * 1e9))


def write_reports(folder, steps, first=FIRST, last=LAST, wrong=(WRONG,), header=None):
    os.makedirs(folder, exist_ok=True)
    proj, kern = os.path.join(folder, "r_nvtx_gpu_proj_trace.csv"), os.path.join(folder, "r_cuda_gpu_trace.csv")
    with open(proj, "w") as f:
        f.write("Name,Projected Start (ns),Projected Duration (ns),Lvl\n")
        f.write(":some_other_range,5,10,0\n")
        for k in range(first, last + 1):
            c = composition(steps[k])
            if k in wrong:
                c = (c[0], c[1] + 1, c[2], c[3])
            f.write(":execute_context_%d(%d)_generation_%d(%d),%d,%d,0\n" % (c + (start_ns(steps, k), 3000000)))
    with open(kern, "w") as f:
        f.write((header or "Start (ns),Duration (ns),CorrId,Strm,Name") + "\n")
        for j in range(3):
            f.write("%d,1000,%d,7,early_kernel\n" % (start_ns(steps, first) - 5000 + j, j))
        for k in range(first, last + 1):
            for name, offset, dur in operations(steps[k]):
                f.write("%d,%d,1,7,%s\n" % (start_ns(steps, k) + offset, dur, name))
    return proj, kern


def expected(steps):
    """The table computed apart: {type: (steps, [(kernel, median ms, share %)] or None)} and the steps not counted."""
    groups, alone = {}, 0
    for k in range(FIRST, LAST):
        if k == WRONG:
            continue
        _, prompt_tokens, answers, answer_tokens = composition(steps[k])
        if not answers:
            alone += 1
            continue
        if not prompt_tokens:
            kind = "decode"
        elif prompt_tokens + answer_tokens > 8192:
            kind = 5
        else:
            kind = sum(1 for edge in (512, 1024, 2048, 4096) if prompt_tokens > edge)
        ops = {}
        for name, _, dur in operations(steps[k]):
            ops[name] = ops.get(name, 0) + dur
        groups.setdefault(kind, []).append(ops)
    out = {}
    for kind in ["decode", 0, 1, 2, 3, 4, 5]:
        members = groups.get(kind, [])
        rows = None
        if len(members) >= 10:
            whole = sum(sum(o.values()) for o in members)
            names = sorted({n for o in members for n in o})
            rows = sorted(((n, statistics.median(o.get(n, 0) for o in members) / 1e6,
                            100.0 * sum(o.get(n, 0) for o in members) / whole) for n in names),
                          key=lambda r: (-r[1], r[0]))[:5]
        out[kind] = (len(members), rows)
    return out, alone


def run(mod, args):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = mod.main(args)
    return code, buf.getvalue()


def read(out):
    path = os.path.join(out, "kernel_table.json")
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        return json.load(f)


def suite(mod, root):
    block, out = os.path.join(root, "block"), os.path.join(root, "out")
    w = world.build_world(block)
    steps = w["copies"]["0"]
    with open(os.path.join(block, "nsys_copy0.nsys-rep"), "w") as f:
        f.write("a report\n")
    os.makedirs(out)
    proj, kern = write_reports(os.path.join(root, "reports"), steps)
    before = sorted(os.listdir(block))
    code, text = run(mod, [block, out, "--reports", proj, kern])
    doc = read(out)
    check("the program ends with code 0 and writes its file", code == 0 and doc is not None, text[-400:])
    check("nothing is written in the block folder", sorted(os.listdir(block)) == before)
    if not doc or "types" not in doc:
        check("the table is written", False)
        return
    want, alone = expected(steps)
    win = doc["window"]
    check("the window: 600 ranges, 599 matched, first and last steps, 600 steps", (win["ranges_traced"], win[
        "compositions_matched"], win["first_step"], win["last_step"], win["window_steps"])
        == (600, 599, FIRST, LAST, 600), win)
    check("not counted: the last traced step, the range with a wrong composition, the steps that only read prompts",
          win["steps_not_counted"] == {"last_traced_step": 1, "composition_not_matched": 1, "prompt_reading_only": alone}
          and alone > 20 and win["steps_in_table"] == 600 - 2 - alone, win["steps_not_counted"])
    check("the operations before the window are counted apart", win["operations_before_the_window"] == 3)
    got = {("decode" if t["type"] == "decode_only" else t["bucket"]): t for t in doc["types"]}
    check("seven types, in the table's order", [(t["type"], t["bucket"]) for t in doc["types"]] == [
        ("decode_only", None)] + [("mixed", j) for j in range(6)])
    for kind, (n, rows) in want.items():
        t = got[kind]
        ok = t["steps"] == n and t["filled"] == (rows is not None)
        if rows is None:
            ok = ok and t["kernels"] == [] and t["gpu_time_median_ms"] is None
        else:
            ok = ok and [r["kernel"] for r in t["kernels"]] == [r[0] for r in rows] and all(
                abs(a["median_ms"] - b[1]) < 1e-9 and abs(a["share_pct"] - b[2]) < 1e-9
                for a, b in zip(t["kernels"], rows))
        check("type %s: %d steps, %s" % (kind, n, "its five kernels" if rows else "not filled"), ok, t)
    check("the world has filled and unfilled types", want["decode"][1] is not None and want[0][1] is not None
          and want[1][1] is not None and 0 < want[4][0] < 10 and 0 < want[5][0] < 10 and want[2][0] == 0,
          {k: v[0] for k, v in want.items()})
    dec = {r["kernel"]: r for r in got["decode"]["kernels"]}
    check("the kernel launched after the end of the range belongs to its step",
          abs(dec["sampler_kernel"]["median_ms"] - 0.1) < 1e-9)
    check("a kernel absent from most steps has a median of 0 and is not in the five", "rare_kernel" not in dec
          and "small_kernel_3" not in dec and len(dec) == 5)
    check("the kernel launched at the very start of a range belongs to that step",
          "edge_kernel" in dec and abs(dec["edge_kernel"]["median_ms"] - 0.007) < 1e-12)
    stop = steps[LAST]["dur"]
    check("the stop at the end of the window is the time that ends with the last traced step's result, the longest "
          "from there on", abs(doc["stop_after_window_s"] - stop) < 1e-9 and stop > 0.025
          and stop == max(steps[k]["dur"] for k in steps if k >= LAST) and doc["stop_after_window_step"] == LAST,
          (doc["stop_after_window_s"], stop))
    # the types' edges, on the program's own function
    for comp, kind in (((0, 0, 3, 3), "decode"), ((1, 100, 0, 0), None), ((1, 512, 2, 2), 0), ((1, 513, 2, 2), 1),
                       ((1, 1024, 1, 1), 1), ((1, 1025, 1, 1), 2), ((2, 2048, 1, 1), 2), ((1, 2049, 1, 1), 3),
                       ((1, 4096, 1, 1), 3), ((1, 4097, 1, 1), 4), ((1, 8191, 1, 1), 4), ((1, 8192, 1, 1), 5),
                       ((1, 300, 7900, 7900), 5), ((1, 300, 7892, 7892), 0)):
        check("step type of %s is %s" % (comp, kind), mod.step_type(comp) == kind, mod.step_type(comp))
    # with nsys itself: a stand-in that writes the two reports where nsys would
    fake = os.path.join(root, "fake_nsys")
    with open(fake, "w") as f:
        f.write("#!/bin/sh\nwhile [ \"$1\" != \"--output\" ]; do shift; done\ncp %s \"$2_nvtx_gpu_proj_trace.csv\"\n"
                "cp %s \"$2_cuda_gpu_trace.csv\"\n" % (proj, kern))
    os.chmod(fake, 0o755)
    scratch, out2 = os.path.join(root, "scratch"), os.path.join(root, "out_nsys")
    os.makedirs(scratch)
    os.makedirs(out2)
    code, text = run(mod, [block, out2, "--nsys", fake, scratch])
    check("with --nsys: the same table, nothing written in the block folder", code == 0 and read(out2) == doc
          and sorted(os.listdir(block)) == before, text[-300:])
    code, text = run(mod, [block, out2, "--nsys", fake, scratch])
    check("with --nsys: a scratch folder that is not empty is refused", code == 1)
    # refusals
    p2, k2 = write_reports(os.path.join(root, "reports_80"), steps, wrong=tuple(range(FIRST, LAST, 5)))
    out3 = os.path.join(root, "out_80")
    os.makedirs(out3)
    code, text = run(mod, [block, out3, "--reports", p2, k2])
    d3 = read(out3)
    check("80% of the compositions matched: not aligned, code 2, no table", code == 2 and "types" not in d3
          and d3["window"]["aligned"] is False, (code, d3 and d3["window"]))
    p4, k4 = write_reports(os.path.join(root, "reports_header"), steps, header="Start,Duration,CorrId,Strm,Name")
    out4 = os.path.join(root, "out_header")
    os.makedirs(out4)
    code, text = run(mod, [block, out4, "--reports", p4, k4])
    check("an unknown header of the kernel report: code 1, nothing written", code == 1 and read(out4) is None)
    with open(os.path.join(out4, "kernel_table.json"), "w") as f:
        f.write("someone else's file\n")
    code, text = run(mod, [block, out4, "--reports", proj, kern])
    with open(os.path.join(out4, "kernel_table.json")) as f:
        check("a file the program did not write is not overwritten", code == 1 and f.read() == "someone else's file\n")
    code, text = run(mod, [block, block, "--reports", proj, kern])
    check("the output folder cannot be the block folder", code == 1 and sorted(os.listdir(block)) == before)


PLANTS = [
    ("a type is filled from 3 steps", "MIN_STEPS = 10", "MIN_STEPS = 3"),
    ("four kernels per type", "TOP = 5", "TOP = 4"),
    ("an operation at the start of a range goes to the step before",
     "            j = bisect.bisect_right(starts, int(row[KERNEL_COLUMNS[1]])) - 1",
     "            j = bisect.bisect_left(starts, int(row[KERNEL_COLUMNS[1]])) - 1"),
    ("the mean instead of the median", "\"median_ms\": statistics.median(ops.get(name, 0) for ops in members) / 1e6",
     "\"median_ms\": statistics.mean(ops.get(name, 0) for ops in members) / 1e6"),
    ("a kernel's median over the steps that hold it only",
     "\"median_ms\": statistics.median(ops.get(name, 0) for ops in members) / 1e6",
     "\"median_ms\": statistics.median(ops[name] for ops in members if name in ops) / 1e6"),
    ("the share over the number of steps", "sum(ops.get(name, 0) for ops in members) / whole if whole else None",
     "sum(ops.get(name, 0) for ops in members) / len(members) if whole else None"),
    ("the last traced step is kept", "    for j, r in enumerate(ranges[:-1]):", "    for j, r in enumerate(ranges):"),
    ("a range with another composition is kept", "        if cur[\"comp\"] != r[\"comp\"]:", "        if False:"),
    ("no CUDA graph from 16,384 tokens", "NO_GRAPH_TOKENS = 8192", "NO_GRAPH_TOKENS = 16384"),
    ("the first mixed type ends at 500 tokens", "MIXED_EDGES = (512, 1024, 2048, 4096)",
     "MIXED_EDGES = (500, 1024, 2048, 4096)"),
    ("a step of exactly 512 prompt tokens goes to the next type",
     "    return bisect.bisect_left(MIXED_EDGES, prompt_tokens)", "    return bisect.bisect_right(MIXED_EDGES, prompt_tokens)"),
    ("the tokens in all forget the answers", "    if prompt_tokens + answer_tokens > NO_GRAPH_TOKENS:",
     "    if prompt_tokens > NO_GRAPH_TOKENS:"),
    ("a step that only reads prompts is a decode step", "    if not answers:\n        return None\n", ""),
    ("half of the compositions are enough to align", "MATCH_MIN = 0.9", "MATCH_MIN = 0.5"),
    ("the stop is looked for over the whole file", "        if cur[\"k\"] >= last_rank and",
     "        if cur[\"k\"] > 0 and"),
    ("the time that ends with the last traced step's result is not counted", "        if cur[\"k\"] >= last_rank and",
     "        if cur[\"k\"] > last_rank and"),
    ("the smallest time after the window", "            if worst[0] is None or gap > worst[0]:",
     "            if worst[0] is None or gap < worst[0]:"),
    ("the kernels sorted by name only", "    rows.sort(key=lambda r: (-r[\"median_ms\"], r[\"kernel\"]))",
     "    rows.sort(key=lambda r: r[\"kernel\"])"),
    ("the program writes in the block folder", " or os.path.realpath(out) == os.path.realpath(folder):", ":"),
]


def mutated(old, new):
    path = os.path.join(HERE, "kernel_table.py")
    with open(path, encoding="utf-8") as f:
        src = f.read()
    assert src.count(old) == 1, "the planted defect's place is found %d times: %r" % (src.count(old), old[:60])
    mod = types.ModuleType("kernel_table_planted")
    mod.__file__ = path
    exec(compile(src.replace(old, new), path, "exec"), mod.__dict__)
    return mod


def main(argv):
    if len(argv) != 1 or not os.path.isdir(argv[0]) or os.listdir(argv[0]):
        print("usage: python3 -I -B test_kernel_table.py <empty scratch folder>")
        return 2
    suite(kernel_table, os.path.join(argv[0], "base"))
    base = list(RESULTS)
    failed = [name for name, ok in base if not ok]
    held = {name for name, ok in base if ok}
    print("\nchecks: %d, failed: %d" % (len(base), len(failed)))
    missed = []
    for k, (label, old, new) in enumerate(PLANTS):
        del RESULTS[:]
        QUIET[0] = True
        try:
            suite(mutated(old, new), os.path.join(argv[0], "plant_%02d" % k))
            seen = [name for name, ok in RESULTS if not ok and name in held]
        except Exception as e:  # noqa: BLE001  (a crash also shows the defect)
            seen = ["crash: %s" % type(e).__name__]
        QUIET[0] = False
        print("%s planted defect: %s%s" % ("seen" if seen else "MISSED", label,
                                           " (%d checks fail, first: %s)" % (len(seen), seen[0]) if seen else ""))
        if not seen:
            missed.append(label)
    print("\nplanted defects: %d, seen: %d, missed: %d" % (len(PLANTS), len(PLANTS) - len(missed), len(missed)))
    return 0 if not failed and not missed else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
