"""serve-ladder step4_remedies/reading4: the tests of chunk_size.py (the size S of the smaller chunks, its three cases,
and the numbers A and B), on fabricated files of gap_tables.py.

Usage: PYTHONDONTWRITEBYTECODE=1 python3 -I -B test_chunk_size.py <scratch folder that does not exist> \
           [<a real gap_tables_<level>.json of the level at 9.42> <the run folder of its block>]
Prints one line per check ("ok" or "FAILED") and the counts; exit code 0 when every check holds and every planted
defect is seen.

The cases: the rule gives a size (1,024 as at step 3 on a slow processor; a larger one, which replaces 1,024); no
size has 30 steps (1,024 stays, never 512); sizes have 30 steps but none stays under 40 ms (no size, decided by hand,
never 512); a 95th percentile within 2 ms of 40 ms on either side (decided by hand), with the edges 38, 40 and 42 ms
and 29 and 30 steps; the block lost twice; the file tied to its level in the run folder (fabricated blocks that
measure the size: as it is, its 9.42 frozen then run again, its 9.42 not C2, a processor that is not fast); then A
and B, measured or not, and put side by side only at the same inputs. With the real file and its run folder (step
3's measure: the gap_tables_level_03_m9p42.json that gap_tables.py wrote for it, and its run folder
step3_measure_machine1), the rule gives 1,024 on the table, A = 37 / 40 and B = 0.887, and
the file is refused as the size of step 4: that processor was not fast.

Planted defects: each one is a change of chunk_size.py's text, loaded as a module; the checks it aims at must then fail.
"""
import json
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import contextlib  # noqa: E402
import io  # noqa: E402

import fake_runs as fr  # noqa: E402
import same_inputs as me  # noqa: E402
import rules  # noqa: E402
import chunk_size  # noqa: E402

RESULTS, QUIET = [], [False]
SLOW = [(8192, 458, 124.92), (4096, 721, 72.63), (2048, 400, 45.31), (1024, 877, 36.75), (512, 408, 36.74)]  # step 3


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


def safe(call):
    """The value of a call, or the text of what it raised (a check that reads it then fails)."""
    try:
        return call()
    except Exception as e:  # noqa: BLE001
        return "error: %s: %s" % (type(e).__name__, e)


def table(rows):
    return [{"tokens": t, "steps": n, "idle_plus_busy_p95_ms": p} for t, n, p in rows]


def changed(rows, **by_size):
    """The rows with some sizes replaced: changed(SLOW, s1024=(877, 39.0))."""
    new = {int(k[1:]): v for k, v in by_size.items()}
    return table([(t,) + new.get(t, (n, p)) for t, n, p in rows])


def lvl(name="level_03_m9p42", m=9.42, block=0, counted=True, why_not=None, cpu=0.16):
    """The record of a level as rules.read_machine gives it, reduced to what chunk_size.py reads."""
    return {"name": name, "m": m, "block": block, "counted": counted, "why_not": why_not,
            "card": {"cpu_fingerprint_s": cpu}}


def gaps_doc(sizes=None, a=30, m=40, kept=None, load=9.42, ok=True, level="level_03_m9p42",
             block_folder="block_00_x-tail", **totals):
    lines = {"fwd": 2000.0, "prep": 100.0, "idle": 5.0, "cpu": 50.0, "without": 20.0, "after": 300.0,
             "not_attributed": 25.0}
    lines.update(totals)
    doc = {"written_by": "gap_tables.py", "block_folder": block_folder, "level": level, "load_multiplier": load,
           "all_checks_hold": ok, "no_table_reason": None if ok else "a check fails (joined)"}
    if ok:
        doc.update({"table_a": {"m": m, "kept": m if kept is None else kept,
                                "rows": [{"key": k, "total_ms": v} for k, v in lines.items()]
                                + [{"key": "gap", "total_ms": sum(lines.values())}]},
                    "sentence": {"a": a, "m": m, "x_rounded_down": 5.2},
                    "mixed_steps_by_size": {"sizes": table(SLOW) if sizes is None else sizes}})
    return doc


def card(run_id, start_rank, set_number=3, m=9.42, name="level_03_m9p42"):
    sets = [{"file": "set_%02d.jsonl.gz" % i, "md5": "%032x" % i} for i in range(1, 17)]
    levels = [{"name": "warmup_01_m4", "kind": "warmup", "sec_multiplier": 4, "client_on_time": True, "errors": 0,
               "text_set": dict(sets[0], place=1)},
              {"name": "level_02_m7p92", "kind": "long", "sec_multiplier": 7.92, "client_on_time": True, "errors": 0,
               "num_prompts": 4005, "text_set": dict(sets[1], place=2)},
              {"name": name, "kind": "long", "role": "inquiry", "sec_multiplier": m, "client_on_time": True,
               "errors": 0, "num_prompts": 4000, "text_set": dict(sets[set_number - 1], place=set_number)}]
    return me.block_cards(levels, {name: "c" * 32, "level_02_m7p92": "d" * 32},
                          {"run_id": run_id, "block": 0, "block_kind": "inquiry", "start_rank": start_rank,
                           "cpu_fingerprint_s": 0.16, "trace_md5": "t" * 32, "sets": sets})[2]


def suite(t, real, blocks, scratch):
    def size(rows):
        out = t.chunk_size(rows)
        return out["size"], out["case"], out["decided_by"]

    check("the table of step 3's measure (slow processor): the rule gives 1,024", size(table(SLOW))
          == (1024, "rule", "the rule") and t.chunk_size(table(SLOW))["notes"] == [], size(table(SLOW)))
    fast = table([(8192, 458, 60.0), (4096, 721, 35.0), (2048, 400, 30.0), (1024, 877, 25.0), (512, 408, 22.0)])
    out = t.chunk_size(fast)
    check("a larger size that holds replaces 1,024, and the change is said",
          size(fast) == (4096, "rule", "the rule") and out["notes"] == ["4096 replaces 1024"],
          size(fast), out["notes"])
    check("the largest size that holds is taken, not the first one found from below",
          size(changed(SLOW, s8192=(458, 30.0), s4096=(721, 31.0), s2048=(400, 32.0))) == (8192, "rule", "the rule"))
    check("a size with 30 steps counts, a size with 29 does not",
          size(changed(SLOW, s2048=(30, 30.0))) == (2048, "rule", "the rule")
          and size(changed(SLOW, s2048=(29, 30.0))) == (1024, "rule", "the rule"))
    thin = table([(t_, 12, p) for t_, _, p in SLOW])
    out = t.chunk_size(thin)
    check("case 1, no size has 30 steps: 1,024 stays, said as such, never step 3's fallback to 512",
          size(thin) == (1024, "no_size_with_30_steps", "the rule") and out["rule_size"] is None
          and out["notes"] == ["no size has 30 mixed steps: 1024 stays"], size(thin), out["notes"])
    empty = table([(t_, 0, None) for t_, _, _ in SLOW])
    check("case 1 with no mixed step at all: 1,024 stays", size(empty) == (1024, "no_size_with_30_steps", "the rule"))
    high_rows = [(8192, 458, 124.9), (4096, 721, 72.6), (2048, 400, 55.3), (1024, 877, 46.7), (512, 408, 44.7)]
    high = table(high_rows)
    check("case 2, sizes have 30 steps but none stays under 40 ms: no size, decided by hand, never 512",
          size(high) == (None, "no_size_under_40_ms", "hand") and t.chunk_size(high)["rule_size"] is None,
          size(high))
    for p95, near in ((37.99, False), (38.0, False), (38.01, True), (39.5, True), (40.0, True), (41.99, True),
                      (42.0, False), (42.01, False)):
        got = size(changed(SLOW, s2048=(400, p95)))
        want = (None, "within_2_ms_of_40_ms", "hand") if near else ((2048 if p95 < 40 else 1024), "rule",
                                                                      "the rule")
        check("case 3, a 95th percentile of %.2f ms: %s" % (p95, "within 2 ms of 40 ms, decided by hand" if near
                                                            else "not within 2 ms, the rule gives its size"),
              got == want, got)
    out = t.chunk_size(changed(SLOW, s1024=(877, 39.2)))
    check("case 3 keeps what the rule alone would give, and names the size near the threshold",
          (out["size"], out["rule_size"], out["near"]) == (None, 1024, [1024]), out["rule_size"], out["near"])
    out = t.chunk_size(changed(SLOW, s8192=(12, 41.0)))
    check("case 3 on a size with fewer than 30 steps: decided by hand too, and it is said",
          (out["size"], out["case"], out["near"]) == (None, "within_2_ms_of_40_ms", [8192])
          and out["notes"] == ["within 2 ms of 40 ms with fewer than 30 steps: [8192]"], out["notes"])
    out = t.chunk_size(table([(t_, 12, 39.0 if t_ == 512 else p) for t_, _, p in SLOW]))
    check("cases 1 and 3 together (no size has 30 steps, one is within 2 ms): decided by hand, both are said",
          (out["size"], out["case"]) == (None, "within_2_ms_of_40_ms") and len(out["notes"]) == 2
          and "1024 would stay" in out["notes"][1], out["notes"])
    out = t.chunk_size(changed(high_rows, s512=(408, 41.0)))
    check("cases 2 and 3 together: decided by hand", (out["size"], out["decided_by"]) == (None, "hand"))
    check("no table gives 512 by fallback: 512 only when it is the largest size that holds",
          size(changed(SLOW, s1024=(877, 46.0), s512=(408, 30.0))) == (512, "rule", "the rule"))
    lost = t.block_lost_twice()
    check("the block lost twice: 1,024 stays, said as such",
          (lost["size"], lost["case"], lost["notes"]) == (1024, "block_lost_twice",
                                                          ["the block was lost twice: 1024 stays"]))
    # the table read in a document
    check("the table is read in a gap_tables.py document", t.size_table(gaps_doc()) == table(SLOW))
    check("a document of another program is refused",
          refused(lambda: t.size_table(dict(gaps_doc(), written_by="ab_check.py")), "not a file written by"))
    check("a document without tables (a check failed) is refused",
          refused(lambda: t.size_table(gaps_doc(ok=False)), "are not written", "a check fails"))
    check("a table without one of the five sizes, or in another order, is refused",
          refused(lambda: t.size_table(gaps_doc(sizes=table(SLOW[:4]))), "the sizes of the table")
          and refused(lambda: t.size_table(gaps_doc(sizes=table(SLOW[::-1]))), "the sizes of the table"))
    check("a size with steps and no percentile, or a percentile and no step, is refused",
          refused(lambda: t.size_table(gaps_doc(sizes=changed(SLOW, s512=(408, None)))), "cannot be read")
          and refused(lambda: t.size_table(gaps_doc(sizes=changed(SLOW, s512=(0, 30.0)))), "cannot be read"))
    check("S is read in a document of the level at 9.42, and refused for another level",
          t.size_from(gaps_doc(), lvl())["size"] == 1024
          and refused(lambda: t.size_from(gaps_doc(load=7.92, level="level_02_m7p92"),
                                          lvl("level_02_m7p92", 7.92)), "S is read at m = 9.42"))
    # the file tied to its level in the run folder
    check("the file of a level that does not count is refused (frozen, late, not C1 and C2)",
          refused(lambda: t.size_from(gaps_doc(), lvl(counted=False, why_not="not judged (freeze)")),
                  "does not count (not judged (freeze))"))
    check("the file of a level on a processor that is not fast is refused",
          refused(lambda: t.size_from(gaps_doc(), lvl(cpu=0.24)), "cpu_fingerprint_s 0.24: not a fast processor")
          and refused(lambda: t.size_from(gaps_doc(), lvl(cpu=None)), "not a fast processor"))
    check("a file that is not the file of the level given is refused",
          refused(lambda: t.size_from(gaps_doc(), lvl("level_04_m9p42")), "is not the level"))
    folder = "block_00_%s" % fr.SIZE_SETUP
    doc3, doc4 = gaps_doc(block_folder=folder), gaps_doc(block_folder=folder, level="level_04_m9p42")
    got = safe(lambda: t.size_from(doc3, t.level_of(blocks["sizeblock"], doc3))["size"])
    check("the block that measures the size, read from its run folder: its counted level at 9.42 gives S", got
          == 1024, got)
    check("after a frozen 9.42 run again, the file of the frozen level is refused and the file of the level run "
          "again is read", refused(lambda: t.size_from(doc3, t.level_of(blocks["sizefrozen"], doc3)),
                                   "level_03_m9p42 does not count (not judged (freeze))")
          and safe(lambda: t.size_from(doc4, t.level_of(blocks["sizefrozen"], doc4))["size"]) == 1024)
    check("the file of a level that is not C2 is refused",
          refused(lambda: t.size_from(doc3, t.level_of(blocks["sizenotc2"], doc3)), "not C1 and C2"))
    check("the file of a block on a processor that is not fast is refused",
          refused(lambda: t.size_from(doc3, t.level_of(blocks["sizeslow"], doc3)), "not a fast processor"))
    check("a file of a block or of a level the run folder does not hold is refused",
          refused(lambda: t.level_of(blocks["sizeblock"], gaps_doc()), "has no level")
          and refused(lambda: t.level_of(blocks["sizeblock"], doc4), "has no level"))
    path = os.path.join(scratch, "gap_tables_level_03_m9p42.json")
    if not os.path.exists(path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(doc3, f)
    codes, text = [], io.StringIO()
    with contextlib.redirect_stdout(text):
        for name in ("sizeblock", "sizeslow"):
            codes.append(safe(lambda name=name: t.main([path, blocks[name]["folder"]])))
    check("the program, on the file and its run folder: code 0 and S for the block as it is, code 2 on a "
          "processor that is not fast", codes == [0, 2] and "S: 1024 (rule, decided by the rule)" in text.getvalue()
          and "not a fast processor" in text.getvalue(), codes)
    # A and B
    n = t.a_and_b(gaps_doc())
    check("A = a / m and B = (fwd + busy - fwd) / the gaps' time, as step 3's rule reads them",
          (n["a"], n["m"], n["A"], round(n["B"], 6), n["kept"], n["to_decide"]) == (30, 40, 0.75, 0.84, 40, []), n)
    check("A and B of another load than 9.42 are refused",
          refused(lambda: t.a_and_b(gaps_doc(load=7.92, level="level_02_m7p92")), "are read at m = 9.42"))
    check("A and B are not measured when table A is not written",
          refused(lambda: t.a_and_b(gaps_doc(ok=False)), "not measured", "table A is not written"))
    n = t.a_and_b(gaps_doc(kept=38))
    check("requests set apart from table A are said, for a decision",
          n["to_decide"] == ["2 of 40 requests of the list are set apart from table A"], n["to_decide"])
    both = t.side_by_side(gaps_doc(), card("size_block", 1), gaps_doc(a=10, fwd=500.0), card("inquiry_block", 7))
    check("A and B of the block of the size (a first start) beside the inquiry block's (a restart): accepted at the "
          "same inputs, the first start noted",
          (both["first"]["A"], both["second"]["A"]) == (0.75, 0.25) and len(both["notes"]) == 1
          and both["notes"][0].startswith(me.FIRST_START_NOTE), both["notes"])
    check("A and B of a level sent another text set are not put side by side",
          refused(lambda: t.side_by_side(gaps_doc(), card("size_block", 1), gaps_doc(),
                                         card("inquiry_block", 7, set_number=4)), "not the same inputs"))
    check("a document that is not the level of its card is refused",
          refused(lambda: t.side_by_side(gaps_doc(level="level_04_m9p42"), card("size_block", 1), gaps_doc(),
                                         card("inquiry_block", 7)), "is not the level"))
    lines, s = t.describe(gaps_doc(), lvl())
    check("the reading's text gives the table, S and its case, A and B",
          lines[0] == "block_00_x-tail, level_03_m9p42, m = 9.42" and "| 1024 | 877 | 36.75 |" in lines
          and s["size"] == 1024
          and "S: 1024 (rule, decided by the rule)" in lines and "A = 30 / 40 = 0.750; B = 0.840" in lines, lines[-2:])
    if real is None:
        check("REAL gap_tables file: skipped, it was not given", True)
    else:
        real_doc, real_machine = real
        sizes = t.size_table(real_doc)
        out = t.chunk_size(sizes)
        check("REAL step 3's measure (slow processor), level at 9.42: the rule gives S = 1,024, no size within 2 ms "
              "of 40 ms", (out["size"], out["case"], out["near"]) == (1024, "rule", [])
              and [s_["steps"] for s_ in sizes] == [458, 721, 400, 877, 408],
              [(s_["tokens"], s_["steps"], round(s_["idle_plus_busy_p95_ms"], 2)) for s_ in sizes])
        n = t.a_and_b(real_doc)
        check("REAL step 3's measure: A = 37 / 40 = 0.925, B = 0.887, as remedies_rule.py printed",
              (n["a"], n["m"], n["A"], "%.3f" % n["B"], n["to_decide"]) == (37, 40, 0.925, "0.887", []), n)
        got = safe(lambda: t.level_of(real_machine, real_doc))
        check("REAL step 3's measure: the file is the file of a counted level of its run folder, and it is refused as "
              "the size of step 4: that processor was not fast (0.289 s)",
              isinstance(got, dict) and got["counted"] is True
              and refused(lambda: t.size_from(real_doc, got), "cpu_fingerprint_s 0.289: not a fast processor"),
              str(got)[:120])
        line = t.beside(real_machine["folder"], real_doc)
        check("REAL step 3's measure: the two numbers beside A and B, by the inquiry block's function at 16,384 "
              "tokens: 33 of 37 long gaps above 40 ms, 99.417 ms over 3,050 measured mixed steps",
              line == "beside A and B: long gaps of the list on a mixed step above 40 ms: 33 of 37 (above 40 ms and "
              "not on a mixed step: 0); 95th percentile of idle + busy of the 3050 measured mixed steps: "
              "99.417 ms", line)


PLANTS = [
    ("step 3's fallback to 512 taken when no size holds", "    rule_size = first if held else None",
     "    rule_size = first"),
    ("512 instead of 1,024 when no size has 30 steps", "KEPT = 1024 ", "KEPT = 512 "),
    ("case 2 gives the fallback instead of a decision by hand", "    elif not held:\n        out.update(size=None,",
     "    elif not held:\n        out.update(size=first,"),
    ("the 2 ms margin forgotten", "    if near:\n", "    if False:\n"),
    ("the 2 ms margin read below 40 ms only", "            and abs(s[\"idle_plus_busy_p95_ms\"] - limit) < NEAR_MS]",
     "            and 0 <= limit - s[\"idle_plus_busy_p95_ms\"] < NEAR_MS]"),
    ("the 2 ms margin read as at most 2 ms", " - limit) < NEAR_MS]", " - limit) <= NEAR_MS]"),
    ("the margin widened to 3 ms", "NEAR_MS = 2.0 ", "NEAR_MS = 3.0 "),
    ("case 3 read on the sizes with 30 steps only", "    near = [s[\"tokens\"] for s in sizes if s[\"idle_plus_busy_"
     "p95_ms\"] is not None\n", "    near = [s[\"tokens\"] for s in sizes if s[\"idle_plus_busy_p95_ms\"] is not None "
     "and s[\"steps\"] >= least\n"),
    ("case 1 before case 3", "    if near:\n        out.update(size=None, case=\"within_2_ms_of_40_ms\", decided_by="
     "\"hand\")", "    if near and full:\n        out.update(size=None, case=\"within_2_ms_of_40_ms\", decided_by="
     "\"hand\")"),
    ("the file of a level that does not count read", "    if not level[\"counted\"]:", "    if False:"),
    ("the file of a level on a slow processor read",
     "    if isinstance(fp, bool) or not isinstance(fp, (int, float)) or fp >= rules.FAST_CPU_S:", "    if False:"),
    ("a file read for another level than its own",
     "    if doc.get(\"level\") != level[\"name\"] or doc.get(\"load_multiplier\") != level[\"m\"]:\n"
     "        raise Refused(\"the document of %s at m = %s is not the level %s at m = %s\"\n"
     "                      % (doc.get(\"level\"), doc.get(\"load_multiplier\"), level[\"name\"], level[\"m\"]))\n"
     "    if not level", "    if not level"),
    ("the level looked up by its name only, in any block",
     "        if \"block_%02d_%s\" % (b[\"block\"], b[\"setup\"]) == doc.get(\"block_folder\"):", "        if True:"),
    ("S read at any load",
     "    if doc.get(\"written_by\") == \"gap_tables.py\" and doc.get(\"load_multiplier\") != load:\n"
     "        raise Refused(\"S is read", "    if False:\n        raise Refused(\"S is read"),
    ("A and B read at any load", "    if doc.get(\"load_multiplier\") != load:\n        raise Refused(\"A and B are "
     "read", "    if False:\n        raise Refused(\"A and B are read"),
    ("A and B read without table A", "    if not doc.get(\"all_checks_hold\") or \"table_a\" not in doc:\n        "
     "raise Refused(\"A and B are not measured", "    if \"table_a\" not in doc and False:\n        raise Refused(\"A "
     "and B are not measured"),
    ("requests set apart from table A not said", "    if out[\"kept\"] != doc[\"table_a\"][\"m\"]:", "    if False:"),
    ("A and B put side by side without the same inputs", "        notes = me.side_by_side([card_a, card_b])",
     "        notes = []"),
    ("a document of another program read", "    if doc.get(\"written_by\") != \"gap_tables.py\":\n        raise "
     "Refused(\"not a file written by gap_tables.py\")\n    if not doc.get(\"all_checks_hold\") or \"mixed_steps_by_"
     "size\"", "    if False:\n        raise Refused(\"not a file written by gap_tables.py\")\n    if not doc.get("
     "\"all_checks_hold\") or \"mixed_steps_by_size\""),
]


def mutated(old, new):
    path = os.path.join(HERE, "chunk_size.py")
    with open(path, encoding="utf-8") as f:
        src = f.read()
    assert src.count(old) == 1, "the planted defect's place is found %d times: %r" % (src.count(old), old[:70])
    mod = types.ModuleType("chunk_size_planted")
    mod.__file__ = path
    exec(compile(src.replace(old, new), path, "exec"), mod.__dict__)
    return mod


def main(argv):
    if len(argv) not in (1, 3) or os.path.lexists(argv[0]):
        print("usage: python3 -I -B test_chunk_size.py <scratch folder that does not exist> [<a real "
              "gap_tables_<level>.json of the level at 9.42> <the run folder of its block>]")
        return 2
    real = None
    if len(argv) == 3:
        import functools
        import inquiry
        inquiry.block_readings = functools.lru_cache(maxsize=None)(inquiry.block_readings)  # read once
        with open(argv[1], encoding="utf-8") as f:
            real = (json.load(f), rules.read_machine(argv[2], need_reports=False))
    blocks = {name: rules.read_machine(folder) for name, folder in fr.size_blocks(argv[0], fr.fake_world()).items()}
    suite(chunk_size, real, blocks, argv[0])
    base = list(RESULTS)
    failed = [name for name, ok in base if not ok]
    held = {name for name, ok in base if ok}
    print("\nchecks: %d, failed: %d" % (len(base), len(failed)))
    missed = []
    for label, old, new in PLANTS:
        del RESULTS[:]
        QUIET[0] = True
        try:
            suite(mutated(old, new), real, blocks, argv[0])
            seen = [name for name, ok in RESULTS if not ok and name in held]
        except Exception as e:  # noqa: BLE001  (a crash also shows the defect)
            seen = ["crash: %s: %s" % (type(e).__name__, e)]
        QUIET[0] = False
        print("%s planted defect: %s%s" % ("seen  " if seen else "MISSED", label,
                                           " (%d checks fail, first: %s)" % (len(seen), seen[0][:100]) if seen
                                           else ""))
        if not seen:
            missed.append(label)
    print("\nplanted defects: %d, seen: %d, missed: %d" % (len(PLANTS), len(PLANTS) - len(missed), len(missed)))
    return 0 if not failed and not missed else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
