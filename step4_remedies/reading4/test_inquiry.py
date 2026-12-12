"""serve-ladder step4_remedies/reading4: the tests of inquiry.py (the step-by-step check of the chunks' inquiry block
and the three numbers of the vLLM patch held in reserve: they are given with the patch, which
is considered in every case; the function that computes them is still named condition, and its marks "branches").

Usage: PYTHONDONTWRITEBYTECODE=1 python3 -I -B test_inquiry.py <scratch folder that does not exist> \
           [<the run folder of step 3's measure>]
Prints one line per check ("ok" or "FAILED") and the counts; exit code 0 when every check holds and every planted
defect is seen.

1. The step-by-step check on step lines written by hand in the plugin's format and loaded by step 3's reader
   (analyze_tail.load_engine): no step over S; a step that reads S + 1 tokens is seen; the tokens of a step in all
   are printed beside and judge nothing; a step with an entry that cannot be read; no step at all.
2. The condition on plain numbers: each of its three branches suffices alone; 18.9 % does not trigger, 19 % does;
   a 95th percentile at 39.9 ms does not trigger, 40.1 ms does; no long gap on a mixed step does not trigger, one
   does; nothing met.
3. The level read: fabricated run folders read by rules.py (an inquiry block as it is; its 9.42 frozen then run
   again; its 9.42 not C2; a processor that is not fast; a machine without an inquiry block), and the size taken in
   the settings.
4. With the real folder (step 3's measure: its block that ran with the plugin, read at step 2's budget of 16,384
   tokens: a trial of the readings on real lines, not the chunks' machine): no step over 16,384 tokens; 3,050
   measured mixed steps; a = 37, the number step 3's tables give; and the numbers of the condition.

Planted defects: each one is a change of inquiry.py's text, loaded as a module; the checks it aims at must then fail.
"""
import contextlib
import io
import json
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import inquiry  # noqa: E402
import fake_runs as fr  # noqa: E402
import rules  # noqa: E402

RESULTS, QUIET = [], [False]
LEVEL = "level_03_m9p42"
B = 2.0 ** -15  # a time step that floats hold exactly: the shares below are exact


def check(name, ok, *details):
    RESULTS.append((name, bool(ok)))
    if not QUIET[0]:
        print("%-118s %s %s" % (name[:118], "ok" if ok else "FAILED", " ".join(str(d)[:300] for d in details)))


def refused(call, *words):
    try:
        call()
    except Exception as e:  # noqa: BLE001  (a planted defect's module has its own Refused class)
        return type(e).__name__ == "Refused" and all(w in str(e) for w in words)
    return False


def step_file(folder, name, second_chunk=1024, broken=False):
    """A step file of the plugin, written by hand: request 1 (a prompt of 3,000 tokens of the level, read in three
    chunks) and request 2 (an answer being written); steps 1 to 3 are mixed steps (prompt tokens read and one
    answer), step 4 writes two answers; step 9 belongs to the warm-up. Returns its path."""
    lines = [{"a": 1, "id": "cmpl-%s-0-0" % LEVEL, "t": 1.0, "p": 3000},
             {"a": 2, "id": "cmpl-%s-1-0" % LEVEL, "t": 1.0, "p": 10},
             {"a": 3, "id": "cmpl-warmup_01_m4-0-0", "t": 0.5, "p": 500},
             {"k": 1, "tok": 1001, "r": [[1, 1000, 0, 3000], [2, 1, 10, 10]]},
             {"k": 2, "tok": second_chunk + 1, "r": [[1, second_chunk, 1000, 3000], [2, 1, 11, 10]]},
             {"k": 3, "tok": 977, "r": [[1, 976, 1000 + second_chunk, 3000], [2, 1, 12, 10]]},
             {"k": 4, "tok": 2, "r": [[1, 1, 3000, 3000], [2, 1, 13, 10]]},
             {"k": 9, "tok": 500, "r": [[3, 500, 0, 500]] if not broken else [[3, None, 0, 500]]},
             {"g": 1, "busy": 30.0, "idle": 10.0, "seen": 1.0}, {"g": 2, "busy": 30.0, "idle": 10.0, "seen": 2.0},
             {"g": 3, "busy": 45.0, "idle": 0.0, "seen": 3.0}, {"g": 4, "busy": 5.0, "idle": 0.0, "seen": 4.0}]
    path = os.path.join(folder, name)
    with open(path, "w", encoding="utf-8") as f:
        f.write("".join(json.dumps(line) + "\n" for line in lines))
    return path


def engines_of(e, path):
    return {"0": e.at.load_engine(path, "0")}


def ranks_of(e, engines):
    a_of, _ = e.at.server_names(LEVEL, engines, [])
    return e.at.level_ranks(engines, e.at.level_numbers(engines, a_of))


def suite(e, scratch, machines, real):
    os.makedirs(os.path.join(scratch, "steps"), exist_ok=True)
    good = engines_of(e, step_file(os.path.join(scratch, "steps"), "steps_gpu0_pid1.jsonl"))
    s = e.step_check(good, 1024)
    check("the step-by-step check: five steps, the most prompt tokens read in a step is S, no step reads more: holds",
          (s["steps"], s["max_read"], s["over_read"], s["unreadable"], s["holds"]) == (5, 1024, 0, 0, True), s)
    check("the tokens of a step in all (1,025: S read and one answer) are printed beside and judge nothing",
          (s["max_in_all"], s["over_in_all"], s["holds"]) == (1025, 1, True), s)
    over = e.step_check(engines_of(e, step_file(os.path.join(scratch, "steps"), "steps_gpu0_pid2.jsonl", 1025)), 1024)
    check("a step that reads S + 1 tokens is seen: the check does not hold",
          (over["max_read"], over["over_read"], over["holds"]) == (1025, 1, False), over)
    check("the warm-up's steps are checked too: a size under its 500 tokens is seen",
          e.step_check(good, 400)["over_read"] == 4)
    bad = e.step_check(engines_of(e, step_file(os.path.join(scratch, "steps"), "steps_gpu0_pid3.jsonl",
                                               broken=True)), 1024)
    check("a step with an entry that cannot be read proves nothing: the check does not hold",
          (bad["unreadable"], bad["over_read"], bad["holds"]) == (1, 0, False), bad)
    check("no step read: refused", refused(lambda: e.step_check({"0": {"steps": {}}}, 1024), "no step read"))
    mixed = e.mixed_steps(good, ranks_of(e, good))
    check("the measured mixed steps of the level: the three steps that read a prompt and write an answer, not the "
          "warm-up's, not the step without prompt reading", mixed == [(0.03, 0.01), (0.03, 0.01), (0.045, 0.0)],
          mixed)
    c = e.condition(mixed, 0, 0)
    check("the condition on these steps: median share 25 %, 95th percentile 44.5 ms",
          (c["mixed_steps"], round(c["median_idle_share"], 6), round(c["p95_idle_plus_busy_ms"], 6), c["met"])
          == (3, 0.25, 44.5, True), c)
    # the condition, branch by branch
    quiet = [(811 * B, 189 * B)] * 5  # idle share 18.9 %, idle + busy 30.5 ms

    def met(steps, a, a40=None):
        out = e.condition(steps, a, a if a40 is None else a40)
        return out["met"], sorted(name for name, yes in out["branches"].items() if yes)

    check("nothing met: 18.9 % of idle, 30.5 ms, no long gap on a mixed step", met(quiet, 0) == (False, []),
          met(quiet, 0))
    check("the median alone: 19 % of idle is met, 18.9 % is not",
          met([(81 * 8 * B, 19 * 8 * B)] * 5, 0) == (True, ["median_idle_share"])
          and met([(811 * B, 189 * B)] * 5, 0)[0] is False, met([(81 * 8 * B, 19 * 8 * B)] * 5, 0))
    check("the median is taken over the steps, not over their summed times",
          met([(8 * B, 2 * B)] * 3 + [(9000 * B, 10 * B)] * 2, 0)[1] == ["median_idle_share", "p95_idle_plus_busy"]
          and met([(8 * B, 2 * B)] * 2 + [(900 * B, 1 * B)] * 3, 0) == (False, []))
    check("the 95th percentile alone: 40.1 ms is met, 39.9 ms is not",
          met([(0.0401, 0.0)] * 5, 0) == (True, ["p95_idle_plus_busy"]) and met([(0.0399, 0.0)] * 5, 0) == (False, []),
          met([(0.0401, 0.0)] * 5, 0), met([(0.0399, 0.0)] * 5, 0))
    check("a long gap of the list above 40 ms on a mixed step alone: one is met, none is not",
          met(quiet, 1) == (True, ["long_gap_over_40_ms_on_a_mixed_step"]) and met(quiet, 0)[0] is False,
          met(quiet, 1))
    check("long gaps on a mixed step none of them above 40 ms: not met (the mark counts the steps above 40 ms)",
          met(quiet, 3, 0) == (False, []), met(quiet, 3, 0))
    lg = [{"mixed_steps": [4], "gap_ms": 40.0}, {"mixed_steps": [5, 6], "gap_ms": 40.1},
          {"mixed_steps": [], "gap_ms": 95.0}]
    check("the long gaps counted: on a mixed step 2 (step 3's a), of them above 40 ms 1 (40.0 ms is not above)",
          (e.long_gaps_on_mixed(lg), e.long_gaps_on_mixed(lg, 40.0)) == (2, 1),
          e.long_gaps_on_mixed(lg), e.long_gaps_on_mixed(lg, 40.0))
    check("the long gaps above 40 ms that are on no mixed step: 1 (95.0 ms)", e.long_gaps_elsewhere(lg, 40.0) == 1,
          e.long_gaps_elsewhere(lg, 40.0))
    check("no measured mixed step: the condition is not read", refused(lambda: e.condition([], 3, 3),
                                                                      "no measured mixed step"))
    # the level read and the size of the settings
    chunks = {"setups": {"x-chunk1024-tail": {"expected_args_extra": {"max_num_scheduled_tokens": 1024}},
                         "x-tail": {"tail": "on"}}}
    check("S is the size the settings give the block's setup, and a setup without it is refused",
          e.chunk_size_of(chunks, "x-chunk1024-tail") == 1024
          and refused(lambda: e.chunk_size_of(chunks, "x-tail"), "no max_num_scheduled_tokens")
          and refused(lambda: e.chunk_size_of({}, "x-tail"), "no max_num_scheduled_tokens"))

    def level_of(name):
        block, level = e.inquiry_level(machines[name])
        return block["block"], level

    check("the level read is the counted level at 9.42 of the machine's inquiry block",
          level_of("sizeblock") == (0, "level_03_m9p42"), level_of("sizeblock"))
    check("after a frozen 9.42 run again, the level read is the level run again",
          level_of("sizefrozen") == (0, "level_04_m9p42"), level_of("sizefrozen"))
    check("an inquiry block whose 9.42 is not C2 has no level to read: refused",
          refused(lambda: level_of("sizenotc2"), "one counted level at m = 9.42", "0 found"))
    check("a machine on a processor that is not fast is refused",
          refused(lambda: level_of("sizeslow"), "does not agree", "not a fast processor"))
    check("a machine without an inquiry block is refused",
          refused(lambda: level_of("noinquiry"), "one finished inquiry block is needed, 0 found"))
    with contextlib.redirect_stdout(io.StringIO()):
        code = e.main([machines["sizeblock"]["folder"]])
    check("the program on the block that measures the size (step 2's setup: no size in its settings): refused",
          refused(lambda: e.read(machines["sizeblock"]["folder"]), "not the chunks' inquiry block") and code == 2,
          code)
    check("the program on a chunks' inquiry block without the plugin's files: refused by step 3's analysis",
          refused(lambda: e.read(machines["chunksinquiry"]["folder"]), "lacks what step 3's analysis needs"))
    canned, real_readings, got = {"block": "b", "level": LEVEL, "condition": e.condition(quiet, 1, 1),
                                  "elsewhere_over_40_ms": 2}, e.block_readings, {}
    for name, steps in (("holds", s), ("over", over)):
        e.block_readings = lambda block, level, size, c=steps: dict(canned, step_check=dict(c, size=size))
        try:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                got[name] = (e.main([machines["chunksinquiry"]["folder"]]), out.getvalue().split("\n"))
        finally:
            e.block_readings = real_readings
    check("the program to its end on a chunks' inquiry block (its readings given by hand): it prints the processor, "
          "the size of the settings and the numbers, and returns 0 when no step reads more than S, 1 when one does",
          got["holds"][0] == 0 and got["over"][0] == 1
          and got["holds"][1][0].startswith("fake_chunksinquiry: cpu_fingerprint_s ")
          and "step-by-step check, S = 1024:" in got["holds"][1][2] and got["holds"][1][2].endswith(": holds")
          and got["over"][1][2].endswith("DOES NOT HOLD")
          and "of them above 40 ms: 1 (mark: 1 or more)" in got["holds"][1][4]
          and got["holds"][1][5].endswith("that are not on a mixed step: 2"), got["holds"][0], got["over"][0],
          got["holds"][1][:3])
    text = e.describe({"block": "b", "level": LEVEL, "step_check": over, "condition": e.condition(quiet, 1, 1)})
    check("the readings as text: the check that does not hold, the three numbers, the mark reached; the patch is "
          "said considered in every case, and no line speaks of a condition",
          "steps that read more than S: 1;" in text[1] and text[1].endswith("DOES NOT HOLD")
          and "median of idle / (idle + busy) 18.9 %" in text[3] and "considered in every case" in text[3]
          and text[3].endswith("marks reached: long_gap_over_40_ms_on_a_mixed_step")
          and not any("condition" in line for line in text), text[1][-60:], text[3][-60:])
    none = e.describe({"block": "b", "level": LEVEL, "step_check": over, "condition": e.condition(quiet, 0, 0)})
    check("the readings as text when no mark is reached: it is said so, the patch is still said considered in every "
          "case, and no line speaks of a condition",
          none[3].endswith("no mark reached") and "considered in every case" in none[3]
          and not any("condition" in line for line in none), none[3][-80:])
    if real is None:
        check("REAL step 3's measure: skipped, its run folder was not given or the planted defects are running", True)
    else:
        r = e.block_readings(os.path.join(real, "block_00_nvidia-nvfp4-2x1-tail"), LEVEL, 16384)
        s, c = r["step_check"], r["condition"]
        check("REAL step 3's measure, the block with the plugin, at step 2's budget: no step reads more than 16,384 "
              "tokens (the most: 13,230), over its 441,882 steps",
              (s["steps"], s["max_read"], s["over_read"], s["unreadable"], s["holds"])
              == (441882, 13230, 0, 0, True), s)
        check("REAL step 3's measure, level at 9.42: 3,050 measured mixed steps; a = 37, as step 3's tables; 33 of "
              "them above 40 ms, and no long gap above 40 ms elsewhere",
              (c["mixed_steps"], c["a"], c["a_over_40_ms"], r["elsewhere_over_40_ms"]) == (3050, 37, 33, 0),
              c["mixed_steps"], c["a"], c["a_over_40_ms"], r["elsewhere_over_40_ms"])
        check("REAL step 3's measure, level at 9.42: the 95th percentile of idle + busy is 99.4 ms (met); the median "
              "of idle / (idle + busy) is under 0.1 % (not met)",
              "%.1f" % c["p95_idle_plus_busy_ms"] == "99.4" and c["median_idle_share"] < 0.001
              and c["branches"] == {"median_idle_share": False, "p95_idle_plus_busy": True,
                                    "long_gap_over_40_ms_on_a_mixed_step": True}, c)
        if not QUIET[0]:
            print("    REAL step 3's measure, level at 9.42: long gaps of the list on a mixed step above 40 ms: %s of "
                  "%s" % (c["a_over_40_ms"], c["a"]))
            print("\n".join("    " + line for line in e.describe(r)))


PLANTS = [
    ("a step that reads S + 1 tokens accepted", "\"over_read\": sum(1 for x in read if x > size),",
     "\"over_read\": sum(1 for x in read if x > size + 1),"),
    ("the check judged on the tokens of the step in all", "    out[\"holds\"] = out[\"over_read\"] == 0 and",
     "    out[\"holds\"] = out[\"over_in_all\"] == 0 and"),
    ("a step that cannot be read ignored", "out[\"over_read\"] == 0 and out[\"unreadable\"] == 0",
     "out[\"over_read\"] == 0"),
    ("the median branch dropped", "branches = {\"median_idle_share\": median >= SHARE_MIN,",
     "branches = {\"median_idle_share\": False,"),
    ("the 95th percentile branch dropped", "\"p95_idle_plus_busy\": p95 > SUM_MAX_MS,",
     "\"p95_idle_plus_busy\": False,"),
    ("the long gap branch dropped", "\"long_gap_over_40_ms_on_a_mixed_step\": a40 >= 1}",
     "\"long_gap_over_40_ms_on_a_mixed_step\": False}"),
    ("the branch read on every long gap, not those above 40 ms", "\"long_gap_over_40_ms_on_a_mixed_step\": a40 >= 1}",
     "\"long_gap_over_40_ms_on_a_mixed_step\": a >= 1}"),
    ("a long gap of exactly 40 ms counted above 40 ms",
     "(over_ms is None or g[\"gap_ms\"] > over_ms)", "(over_ms is None or g[\"gap_ms\"] >= over_ms)"),
    ("18.9 % triggers the condition", "SHARE_MIN = 0.19 ", "SHARE_MIN = 0.18 "),
    ("the share taken over the summed times", "    median = statistics.median(shares)\n",
     "    median = sum(idle for _, idle in mixed) / sum(busy + idle for busy, idle in mixed)\n"),
    ("a step without prompt reading taken for a mixed step",
     "            if st.unknown or not st.prefill or not st.decode:", "            if st.unknown or not st.decode:"),
    ("a level that does not count read", " and lv[\"m\"] == LOAD and lv[\"counted\"]]", " and lv[\"m\"] == LOAD]"),
    ("a machine with a finding read", "    if machine[\"findings\"]:", "    if False:"),
    ("no mark reached printed as a condition that is not met (a filter)", "\"no mark reached\")]",
     "\"condition not met\")]"),
    ("the program returns 0 when a step reads more than S", "    return 0 if r[\"step_check\"][\"holds\"] else 1\n",
     "    return 0\n"),
    ("a long gap on a mixed step counted among those that are on none",
     "if not g[\"mixed_steps\"] and g[\"gap_ms\"] > over_ms)", "if g[\"gap_ms\"] > over_ms)"),
    ("the 95th percentile taken on busy alone, without idle",
     "    p95 = at.percentile(sorted(busy + idle for busy, idle in mixed), 95) * 1e3\n",
     "    p95 = at.percentile(sorted(busy for busy, idle in mixed), 95) * 1e3\n"),
    ("a size typed in place of the settings'", "    if type(size) is not int or size <= 0:\n", "    size = size or "
     "1024\n    if False:\n"),
]


REAL_PLANTS = [  # played with the real folder only: block_readings reads the step recorder's files, which no
    # fabricated folder holds
    ("the long gaps of the real block not limited to those above 40 ms", "long_gaps_on_mixed(gaps, SUM_MAX_MS))}",
     "long_gaps_on_mixed(gaps))}"),
]


def mutated(old, new):
    path = os.path.join(HERE, "inquiry.py")
    with open(path, encoding="utf-8") as f:
        src = f.read()
    assert src.count(old) == 1, "the planted defect's place is found %d times: %r" % (src.count(old), old[:70])
    mod = types.ModuleType("inquiry_planted")
    mod.__file__ = path
    exec(compile(src.replace(old, new), path, "exec"), mod.__dict__)
    return mod


def main(argv):
    if len(argv) not in (1, 2) or os.path.lexists(argv[0]):
        print("usage: python3 -I -B test_inquiry.py <scratch folder that does not exist> [<step 3's measure>]")
        return 2
    world = fr.fake_world()
    folders = fr.size_blocks(os.path.join(argv[0], "machines"), world)
    folders["noinquiry"] = fr.write_machine(os.path.join(argv[0], "machines", "noinquiry"), "fake_noinquiry", world, [
        {"kind": "search4", "setup": fr.SPLIT, "levels": [(7.92, 30), (9.42, 28), (11.2, 15)],
         "search4": fr.search4([(7.92, False), (9.42, False), (11.2, True)], 11.2, 9.42, "ok", None)}],
        stop=fr.STOP % 11.2)
    folders["chunksinquiry"] = fr.write_machine(
        os.path.join(argv[0], "machines", "chunksinquiry"), "fake_chunksinquiry", world,
        [{"kind": "inquiry", "setup": fr.CHUNKS + "-tail", "levels": [(7.92, 22), (9.42, 21)]}])
    machines = {name: rules.read_machine(folder) for name, folder in folders.items()}
    suite(inquiry, argv[0], machines, argv[1] if len(argv) == 2 else None)
    base = list(RESULTS)
    failed = [name for name, ok in base if not ok]
    held = {name for name, ok in base if ok}
    print("\nchecks: %d, failed: %d" % (len(base), len(failed)))
    missed = []
    real = argv[1] if len(argv) == 2 else None
    plants = [(p, None) for p in PLANTS] + [(p, real) for p in REAL_PLANTS if real is not None]
    if real is None:
        print("the %d planted defects that need the real folder: skipped, it was not given" % len(REAL_PLANTS))
    for (label, old, new), folder in plants:
        del RESULTS[:]
        QUIET[0] = True
        try:
            suite(mutated(old, new), argv[0], machines, folder)
            seen = [name for name, ok in RESULTS if not ok and name in held]
        except Exception as e:  # noqa: BLE001  (a crash also shows the defect)
            seen = ["crash: %s: %s" % (type(e).__name__, e)]
        QUIET[0] = False
        print("%s planted defect: %s%s" % ("seen  " if seen else "MISSED", label,
                                           " (%d checks fail, first: %s)" % (len(seen), seen[0][:100]) if seen
                                           else ""))
        if not seen:
            missed.append(label)
    print("\nplanted defects: %d, seen: %d, missed: %d" % (len(plants), len(plants) - len(missed), len(missed)))
    return 0 if not failed and not missed else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
