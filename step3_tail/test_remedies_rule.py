"""serve-ladder step3_tail: the tests of remedies_rule.py, on fabricated files of gap_tables.py and ab_check.py.

Usage: PYTHONDONTWRITEBYTECODE=1 python3 -I -B test_remedies_rule.py <empty scratch folder>
Prints one line per check and the counts; exit code 0 when every check holds and every planted defect is seen.

Each case gives table A's totals, the sentence's numbers, the mixed steps by size and whether the comparison's file
says the two levels are read, and names the case, the size and the sentence expected: the four cases, each threshold
just inside and just outside, the size's two conditions at their edges, the row named in the case 3 (the heaviest
outside the step), the note of the row "engine CPU" the README carries in the cases 2, 3 and other, the rule not
applied (a level not read, a file that does not say, another load, no table A, a request of the list set apart), and
the refusals.

Planted defects: each one is a change of remedies_rule.py's text, loaded as a module; the same checks must then fail.
"""
import contextlib
import io
import json
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import remedies_rule  # noqa: E402
import step3_texts as texts  # noqa: E402

RESULTS, QUIET = [], [False]
ROWS = dict(texts.A_ROWS)
GOOD_SIZES = [(8192, 50, 128.0), (4096, 40, 39.9), (2048, 60, 30.0), (1024, 80, 25.0), (512, 90, 20.0)]
BESIDE = {"intervals": 1012, "fwd_ms": 400.0, "busy_ms": 410.0, "next_step_mixed": 9, "next_step_mixed_ms": 345.64,
          "next_step_launch_ms": 1234.56, "next_step_launch_median_ms": 37.5}
NOTE = texts.PROPOSED["REMEDY_CPU_NOTE"].format(n="1,012", k="9", ms="345.6", launch="1,234.6")
NOT_READ = "the level without the step recorder is not read at this load"  # the reason, as ab_check.py writes it
WAITS = ("the level with the step recorder and the level without it are not both read at this load (%s): the rule "
         "waits for a decision" % NOT_READ)


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    if not QUIET[0]:
        print("%s %s%s" % ("ok  " if ok else "FAIL", name, "" if ok or not detail else ": %s" % (detail,)))


def gaps_doc(a=30, m=40, x=5.2, sizes=GOOD_SIZES, load=9.42, ok=True, kept=None, **totals):
    lines = {"fwd": 2000.0, "prep": 100.0, "idle": 5.0, "cpu": 50.0, "without": 20.0, "after": 300.0,
             "not_attributed": 25.0}
    lines.update(totals)
    doc = {"written_by": "gap_tables.py", "level": "level_03_m9p42", "load_multiplier": load, "all_checks_hold": ok,
           "no_table_reason": None if ok else "a check fails (joined)"}
    if ok:
        doc.update({"table_a": {"m": m, "kept": m if kept is None else kept, "engine_cpu_beside": dict(BESIDE),
                                "rows": [{"key": k, "total_ms": v} for k, v in lines.items()]
                                + [{"key": "gap", "total_ms": sum(lines.values())}]},
                    "sentence": {"a": a, "m": m, "x_rounded_down": x},
                    "mixed_steps_by_size": {"sizes": [{"tokens": t, "steps": n, "idle_plus_busy_p95_ms": p}
                                                      for t, n, p in sizes]}})
    return doc


def ab_doc(compared=True, published=True, load=9.42, reason=NOT_READ):
    return {"written_by": "ab_check.py", "loads": [
        {"load_multiplier": 7.92, "published_figure_load": False, "compared": True, "not_compared_reason": None},
        {"load_multiplier": load, "published_figure_load": published, "compared": compared,
         "not_compared_reason": None if compared else reason}]}


def run(mod, root, name, gaps, ab, extra=()):
    folder = os.path.join(root, name)
    os.makedirs(folder)
    for fname, doc in (("gaps.json", gaps), ("ab.json", ab)):
        with open(os.path.join(folder, fname), "w") as f:
            json.dump(doc, f)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = mod.main([os.path.join(folder, "gaps.json"), os.path.join(folder, "ab.json"), folder] + list(extra))
    path = os.path.join(folder, "remedies_rule.json")
    doc = None
    if os.path.isfile(path):
        with open(path) as f:
            doc = json.load(f)
    return code, doc


def suite(mod, root):
    n = [0]

    def case(label, want_case, want_size, want_sentence=None, **kw):
        n[0] += 1
        code, doc = run(mod, root, "case_%02d" % n[0], gaps_doc(**kw), ab_doc())
        ok = code == 0 and doc["applied"] and doc["case"] == want_case and doc["first_size"] == want_size
        if want_sentence is not None:
            ok = ok and doc["readme_sentence"] == want_sentence
        check("%s: %s, first size %s" % (label, want_case, want_size), ok, doc)
        return doc

    doc = case("A 0.75, B 0.84, x 5.2", "case 1", 4096, texts.REMEDY_CASE_1)
    check("the numbers: A, B, the heaviest row", abs(doc["numbers"]["A"] - 0.75) < 1e-12 and abs(
        doc["numbers"]["B"] - 2100.0 / 2500.0) < 1e-12 and doc["numbers"]["heaviest_row"] == "fwd"
        and doc["first_size"] == 4096 and not doc["no_size_holds"])
    check("case 1: the README carries no note of the row engine CPU", doc["readme_note"] is None, doc["readme_note"])
    check("the file's keys", sorted(doc) == [
        "applied", "case", "first_size", "level", "no_size_holds", "not_applied_reason", "numbers", "readme_note",
        "readme_sentence", "sentence_needs_the_measured_sentence_first", "sizes", "thresholds", "written_by"],
        sorted(doc))
    case("A exactly 0.5 (20 of 40)", "case 1", 4096, a=20)
    doc = case("A just under 0.5 (19 of 40)", "case 2", 4096, texts.REMEDY_CASE_2.format(row=ROWS["fwd"]),
               a=19)
    check("case 2: the README carries the note of the row engine CPU, with the launch of the next step",
          doc["readme_note"] == NOTE and "1,234.6 ms" in NOTE, doc["readme_note"])
    case("A 3 of 5", "case 1", 4096, a=3, m=5)
    case("A 2 of 5", "case 2", 4096, a=2, m=5)
    case("B exactly 0.5", "case 1", 4096, fwd=1000.0, prep=250.0, after=1150.0, cpu=50.0, without=20.0,
         idle=5.0, not_attributed=25.0)
    doc = case("B just under 0.5", "case 3", 4096, texts.REMEDY_CASE_3.format(row=ROWS["after"]), fwd=1000.0,
               prep=249.0, after=1151.0)
    check("case 3: the README carries the note of the row engine CPU", doc["readme_note"] == NOTE, doc["readme_note"])
    doc = case("case 3 with fwd the heaviest row: the row named is the heaviest outside the step", "case 3",
               4096, texts.REMEDY_CASE_3.format(row=ROWS["after"]), fwd=1000.0, prep=100.0, cpu=600.0,
               after=700.0)
    check("case 3 with fwd the heaviest row: both rows are in the numbers", (doc["numbers"]["heaviest_row"], doc[
        "numbers"]["heaviest_row_outside_the_step"]) == ("fwd", "after"), doc["numbers"])
    case("case 3: idle is a row outside the step", "case 3", 4096,
         texts.REMEDY_CASE_3.format(row=ROWS["idle"]), fwd=1000.0, prep=100.0, idle=900.0)
    case("case 2 names the heaviest row of the whole table, fwd", "case 2", 4096,
         texts.REMEDY_CASE_2.format(row=ROWS["fwd"]), a=1, fwd=1300.0, prep=0.0, cpu=600.0, after=600.0)
    case("B under 0.5 and A under 0.5", "case 3", 4096, a=5, fwd=400.0, after=3000.0)
    case("B counts busy - fwd with fwd", "case 1", 4096, fwd=700.0, prep=600.0, after=1100.0)
    case("x exactly 2.0", "case 1", 4096, x=2.0)
    doc = case("x 1.9", "other", 4096, texts.REMEDY_OTHER.format(row=ROWS["fwd"]), x=1.9)
    check("other: the README carries the note of the row engine CPU", doc["readme_note"] == NOTE, doc["readme_note"])
    check("x 1.9: the sentence comes after the measured sentence", doc["sentence_needs_the_measured_sentence_first"])
    doc = case("x without a value", "other", 4096, x=None)
    check("x without a value: there is no measured sentence before", not doc[
        "sentence_needs_the_measured_sentence_first"])
    case("the heaviest row is named, the first one on a tie", "case 2", 4096,
         texts.REMEDY_CASE_2.format(row=ROWS["fwd"]), a=1, fwd=2000.0, prep=2000.0)
    case("the heaviest row is not always fwd", "case 3", 4096, texts.REMEDY_CASE_3.format(row=ROWS["cpu"]),
         cpu=5000.0)
    # the first size
    sizes = lambda **change: [(t, change.get("n%d" % t, n_), change.get("p%d" % t, p)) for t, n_, p in GOOD_SIZES]  # noqa: E731
    case("the largest size holds", "case 1", 8192, sizes=sizes(p8192=39.99))
    case("40 ms exactly does not hold", "case 1", 2048, sizes=sizes(p4096=40.0))
    case("29 steps do not hold", "case 1", 2048, sizes=sizes(n4096=29))
    case("30 steps hold", "case 1", 4096, sizes=sizes(n4096=30))
    case("the first size is 1024", "case 1", 1024, sizes=sizes(p4096=41.0, p2048=45.0))
    case("the first size is 2048", "case 1", 2048, sizes=sizes(p4096=41.0))
    doc = case("no size holds: 512, said as such", "case 1", 512,
               sizes=sizes(p4096=41.0, p2048=45.0, p1024=44.0, p512=43.0))
    check("no size holds: flagged", doc["no_size_holds"] and doc["first_size"] == 512)
    doc = case("a size without steps does not hold", "case 1", 512, sizes=[(t, 0, None) for t, _, _ in GOOD_SIZES])
    case("only 512 holds", "case 1", 512, sizes=sizes(p4096=41.0, p2048=45.0, p1024=44.0))
    # not applied
    silent = ab_doc()
    del silent["loads"][1]["compared"]
    other = ab_doc()
    other["loads"][0].update(compared=False, not_compared_reason=NOT_READ)
    n[0] += 1
    code, doc = run(mod, root, "case_%02d" % n[0], gaps_doc(), other)
    check("a level not read at the other load only: the rule is applied", code == 0 and doc["applied"] is True
          and doc["case"] == "case 1" and doc["first_size"] == 4096, doc)
    n[0] += 1
    code, doc = run(mod, root, "case_%02d" % n[0], gaps_doc(), ab_doc(False))
    check("not applied: the reason gives the one ab_check.py wrote, word for word", doc["not_applied_reason"] == WAITS,
          doc["not_applied_reason"])
    with open(os.path.join(HERE, "ab_check.py"), encoding="utf-8") as f:
        check("that reason is in ab_check.py, once", f.read().count('"%s"' % NOT_READ) == 1)
    for label, ab, word in (("the level without the step recorder is not read", ab_doc(False), "not both read"),
                            ("the level with the step recorder is not read", ab_doc(
                                False, reason="the level with the step recorder is not read at this load"),
                             "with the step recorder is not read"),
                            ("the comparison's file does not say whether the levels are read", silent,
                             "not both read"),
                            ("the level is not the published figure's load", ab_doc(published=False), "published"),
                            ("the load is not in the comparison's file", ab_doc(load=11.2), "published")):
        n[0] += 1
        code, doc = run(mod, root, "case_%02d" % n[0], gaps_doc(), ab)
        check("not applied: %s" % label, code == 2 and doc["applied"] is False and word in doc["not_applied_reason"]
              and "case" not in doc and "readme_sentence" not in doc and "first_size" not in doc and "numbers" in doc, doc)
    n[0] += 1
    code, doc = run(mod, root, "case_%02d" % n[0], gaps_doc(kept=39), ab_doc())
    check("not applied: a request of the list is set apart from table A", code == 2 and doc["applied"] is False
          and "set apart from table A (1 of 40)" in doc["not_applied_reason"] and "case" not in doc
          and "readme_sentence" not in doc and "numbers" in doc, doc)
    n[0] += 1
    code, doc = run(mod, root, "case_%02d" % n[0], gaps_doc(ok=False), ab_doc())
    check("not applied: table A is not written", code == 2 and "table A is not written" in doc["not_applied_reason"])
    n[0] += 1
    folder = os.path.join(root, "case_%02d" % n[0])
    os.makedirs(folder)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = mod.main([os.path.join(root, "case_01", "gaps.json"), os.path.join(root, "case_01", "ab.json"), folder,
                         "--dry-run"])
    check("an option is refused, nothing written", code == 2 and os.listdir(folder) == []
          and buf.getvalue().startswith("usage: "), buf.getvalue())
    n[0] += 1
    code, doc = run(mod, root, "case_%02d" % n[0], {"written_by": "someone"}, ab_doc())
    check("a file that gap_tables.py did not write is refused", code == 2 and doc is None)
    folder = os.path.join(root, "foreign")
    os.makedirs(folder)
    with open(os.path.join(folder, "remedies_rule.json"), "w") as f:
        f.write("someone else's file\n")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = mod.main([os.path.join(root, "case_01", "gaps.json"), os.path.join(root, "case_01", "ab.json"), folder])
    with open(os.path.join(folder, "remedies_rule.json")) as f:
        check("a file the program did not write is not overwritten", code == 2 and f.read() == "someone else's file\n")
    check("no sentence of the rule says cause", not any("caus" in t.lower() for t in (
        texts.REMEDY_CASE_1, texts.REMEDY_CASE_2, texts.REMEDY_CASE_3, texts.REMEDY_OTHER)))


PLANTS = [
    ("A and B from 0.4", "HALF = 0.5", "HALF = 0.4"),
    ("x from 1.5", "RATIO_MIN = 2.0", "RATIO_MIN = 1.5"),
    ("a size holds under 50 ms", "SIZE_MAX_MS = 40.0", "SIZE_MAX_MS = 50.0"),
    ("a size holds with 10 steps", "SIZE_MIN_STEPS = 30", "SIZE_MIN_STEPS = 10"),
    ("40 ms exactly holds", "                and s[\"idle_plus_busy_p95_ms\"] < SIZE_MAX_MS:",
     "                and s[\"idle_plus_busy_p95_ms\"] <= SIZE_MAX_MS:"),
    ("30 steps do not hold", "s[\"steps\"] >= SIZE_MIN_STEPS", "s[\"steps\"] > SIZE_MIN_STEPS"),
    ("the smallest size that holds is taken", "    for t in SIZES:\n", "    for t in reversed(SIZES):\n"),
    ("no size holds: the largest is taken", "    return SIZES[-1], False", "    return SIZES[0], False"),
    ("A exactly 0.5 is under", "a_high = 2 * n[\"a\"] >= n[\"m\"]", "a_high = 2 * n[\"a\"] > n[\"m\"]"),
    ("B exactly 0.5 is under", "    if n[\"B\"] < HALF:", "    if n[\"B\"] <= HALF:"),
    ("x exactly 2 is under", "n[\"x\"] >= RATIO_MIN:", "n[\"x\"] > RATIO_MIN:"),
    ("x without a value reads as case 1", "    if n[\"x\"] is not None and n[\"x\"] >= RATIO_MIN:",
     "    if n[\"x\"] is None or n[\"x\"] >= RATIO_MIN:"),
    ("B reads fwd alone", "\"B\": (rows[\"fwd\"] + rows[\"prep\"]) / rows[\"gap\"]", "\"B\": rows[\"fwd\"] / rows[\"gap\"]"),
    ("the total row can be the heaviest", "    lines = {k: v for k, v in rows.items() if k != \"gap\"}",
     "    lines = dict(rows)"),
    ("the last row wins a tie", "key=lambda k: (lines[k], -list(lines).index(k))",
     "key=lambda k: (lines[k], list(lines).index(k))"),
    ("case 2 is read before case 3",
     "    if n[\"B\"] < HALF:  # the time is outside the step: the row named is one of the rows outside the step\n",
     "    if not a_high:\n        return \"case 2\", texts.REMEDY_CASE_2.format(row=row)\n    if n[\"B\"] < HALF:\n"),
    ("in the case 3 the heaviest row of the whole table is named",
     "texts.REMEDY_CASE_3.format(row=dict(texts.A_ROWS)[n[\"heaviest_row_outside_the_step\"]])",
     "texts.REMEDY_CASE_3.format(row=row)"),
    ("idle is not taken as a row outside the step",
     "OUTSIDE_THE_STEP = (\"idle\", \"cpu\", \"without\", \"after\", \"not_attributed\")",
     "OUTSIDE_THE_STEP = (\"cpu\", \"without\", \"after\", \"not_attributed\")"),
    ("the rows outside the step are taken in the other cases too",
     "\"x\": s[\"x_rounded_down\"], \"heaviest_row\": heaviest(list(lines)),",
     "\"x\": s[\"x_rounded_down\"], \"heaviest_row\": heaviest([k for k in lines if k in OUTSIDE_THE_STEP]),"),
    ("the rule is applied though a request of the list is set apart",
     "    elif gaps[\"table_a\"][\"kept\"] != gaps[\"table_a\"][\"m\"]:", "    elif False:"),
    ("the README carries no note of the row engine CPU",
     "None if out[\"case\"] == \"case 1\" else readme_note(", "None if True else readme_note("),
    ("the README carries the note in the case 1 too",
     "None if out[\"case\"] == \"case 1\" else readme_note(", "None if False else readme_note("),
    ("the note gives the time of the intervals as the launch's",
     "launch=\"{:,.1f}\".format(cpu[\"next_step_launch_ms\"])", "launch=\"{:,.1f}\".format(cpu[\"next_step_mixed_ms\"])"),
    ("the rule is applied though a level is not read", "    elif load[0].get(\"compared\") is not True:",
     "    elif False:"),
    ("the rule is applied when the comparison's file does not say", "    elif load[0].get(\"compared\") is not True:",
     "    elif load[0].get(\"compared\") is False:"),
    ("the reason does not give what ab_check.py wrote", "                                         \"not_compared_reason\"))",
     "                                         \"compared\"))"),
    ("the rule is applied at any load", "    if len(load) != 1 or not load[0][\"published_figure_load\"]:",
     "    if len(load) != 1:"),
    ("the rule is applied without table A", "    if not gaps.get(\"all_checks_hold\") or \"table_a\" not in gaps:",
     "    if False:"),
]


def mutated(old, new):
    path = os.path.join(HERE, "remedies_rule.py")
    with open(path, encoding="utf-8") as f:
        src = f.read()
    assert src.count(old) == 1, "the planted defect's place is found %d times: %r" % (src.count(old), old[:60])
    mod = types.ModuleType("remedies_rule_planted")
    mod.__file__ = path
    exec(compile(src.replace(old, new), path, "exec"), mod.__dict__)
    return mod


def main(argv):
    if len(argv) != 1 or not os.path.isdir(argv[0]) or os.listdir(argv[0]):
        print("usage: python3 -I -B test_remedies_rule.py <empty scratch folder>")
        return 2
    suite(remedies_rule, os.path.join(argv[0], "base"))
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
