"""serve-ladder step3_tail: remedies_rule.py, the rule, written before the run, that reads table A at the load of
the published figure and says what step 3 measured and which step size step 4 tries first.

Usage: PYTHONDONTWRITEBYTECODE=1 python3 -I -B remedies_rule.py <gap_tables_<level>.json> <ab_check.json> \
           <output folder>
It reads the file gap_tables.py wrote for the level at the load of the published figure and the file ab_check.py
wrote for the run, writes remedies_rule.json in the output folder, and overwrites only a file that carries its own
signature. Exit code 0 when the rule is applied; 2 when it is not (the file says why) or an input cannot be read.

What does not depend on the result: step 4 measures the two known remedies of the conflict between prompt reading
and answer writing, smaller steps and the split of reading and writing over the two GPUs.
The rule only fixes the first size of the smaller steps, and what the README says step 3 measured.

The two numbers, both measured:
  A  the share of the long gaps of the list that fall on a mixed step (a of m, the sentence under table A);
  B  the share of the time of these gaps spent in the step itself on the GPU's stream (the rows fwd and busy - fwd of
     table A, over its total).
x is the sentence's ratio, rounded down to the tenth; without a value it reads as below 2.
  Case 1   A >= 0.5, B >= 0.5 and x >= 2: the long gaps mostly fall on steps that read other prompts, and their time
           is spent in these steps, on the GPU.
  Case 2   A < 0.5 and B >= 0.5: the steps of the long gaps mostly read no other prompt.
  Case 3   B < 0.5: the time of the long gaps is spent outside the step.
  Other    A >= 0.5, B >= 0.5 and x < 2 (or x without a value).
In the cases 2 and other, the README names the row of table A with the largest total; in the case 3, the row with
the largest total among the rows outside the step (idle, engine CPU, engine steps without this request, after the
engine, not attributed). In these three cases the README also carries the note of the row "engine CPU" of table A:
its intervals, how many of them had a next step that read another request's prompt, and the time the call that
launched that next step took inside them.

The first size, read in the level's mixed steps by size (gap_tables.py): among 8192, 4096, 2048, 1024, 512, the
largest size T such that the 95th percentile of idle + busy of the mixed steps of more than T / 2 and at most T
tokens in all stays under 40 ms, with at least 30 such steps; if no size holds, it is 512, said as such.

The rule is applied only when the level with the step recorder and the level without it are both read at that
load (ab_check.py) and no request of the list is set apart from table A: otherwise the numbers are written and the
rule waits for a decision.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import step3_texts as texts  # noqa: E402

HALF = 0.5  # the threshold of A and of B
RATIO_MIN = 2.0  # the threshold of x
SIZE_MAX_MS = 40.0  # the 95th percentile of idle + busy must stay under this
SIZE_MIN_STEPS = 30  # with at least this many mixed steps of the size
SIZES = (8192, 4096, 2048, 1024, 512)
OUTSIDE_THE_STEP = ("idle", "cpu", "without", "after", "not_attributed")  # the rows of table A outside the step
SIGNATURE = '{\n "written_by": "remedies_rule.py"'


def first_size(sizes):
    """The first size and whether a size held: the largest size whose mixed steps are at least 30 and whose 95th
    percentile of idle + busy is under 40 ms; 512 when none holds."""
    by_tokens = {s["tokens"]: s for s in sizes}
    for t in SIZES:
        s = by_tokens.get(t)
        if s and s["steps"] >= SIZE_MIN_STEPS and s["idle_plus_busy_p95_ms"] is not None \
                and s["idle_plus_busy_p95_ms"] < SIZE_MAX_MS:
            return t, True
    return SIZES[-1], False


def numbers(doc):
    """A, B, x, the heaviest row of table A, and the heaviest among its rows outside the step."""
    rows = {r["key"]: r["total_ms"] for r in doc["table_a"]["rows"]}
    s = doc["sentence"]
    lines = {k: v for k, v in rows.items() if k != "gap"}

    def heaviest(keys):
        return max(keys, key=lambda k: (lines[k], -list(lines).index(k)))

    return {"a": s["a"], "m": s["m"], "A": s["a"] / s["m"] if s["m"] else None,
            "B": (rows["fwd"] + rows["prep"]) / rows["gap"] if rows["gap"] > 0 else None,
            "x": s["x_rounded_down"], "heaviest_row": heaviest(list(lines)),
            "heaviest_row_outside_the_step": heaviest([k for k in lines if k in OUTSIDE_THE_STEP])}


def which_case(n):
    """The case of the rule and the README's sentence."""
    row = dict(texts.A_ROWS)[n["heaviest_row"]]
    a_high = 2 * n["a"] >= n["m"]  # A >= 0.5, on whole numbers
    if n["B"] < HALF:  # the time is outside the step: the row named is one of the rows outside the step
        return "case 3", texts.REMEDY_CASE_3.format(row=dict(texts.A_ROWS)[n["heaviest_row_outside_the_step"]])
    if not a_high:
        return "case 2", texts.REMEDY_CASE_2.format(row=row)
    if n["x"] is not None and n["x"] >= RATIO_MIN:
        return "case 1", texts.REMEDY_CASE_1
    return "other", texts.REMEDY_OTHER.format(row=row)


def readme_note(cpu):
    """The note of the row "engine CPU" the README carries in the cases 2, 3 and other."""
    return texts.PROPOSED["REMEDY_CPU_NOTE"].format(
        n="{:,}".format(cpu["intervals"]), k="{:,}".format(cpu["next_step_mixed"]),
        ms="{:,.1f}".format(cpu["next_step_mixed_ms"]), launch="{:,.1f}".format(cpu["next_step_launch_ms"]))


def analyse(gaps, ab):
    out = {"written_by": "remedies_rule.py", "level": gaps.get("level"), "applied": False, "not_applied_reason": None,
           "thresholds": {"A": HALF, "B": HALF, "x": RATIO_MIN, "size_p95_ms": SIZE_MAX_MS,
                          "size_min_steps": SIZE_MIN_STEPS}}
    if not gaps.get("all_checks_hold") or "table_a" not in gaps:
        out["not_applied_reason"] = "table A is not written (%s)" % gaps.get("no_table_reason")
        return out
    out["numbers"] = n = numbers(gaps)
    out["sizes"] = gaps["mixed_steps_by_size"]["sizes"]
    load = [x for x in ab.get("loads", []) if x["load_multiplier"] == gaps.get("load_multiplier")]
    if len(load) != 1 or not load[0]["published_figure_load"]:
        out["not_applied_reason"] = "the level is not the load of the published figure in the comparison's file"
    elif load[0].get("compared") is not True:
        out["not_applied_reason"] = ("the level with the step recorder and the level without it are not both read at "
                                     "this load (%s): the rule waits for a decision" % load[0].get(
                                         "not_compared_reason"))
    elif gaps["table_a"]["kept"] != gaps["table_a"]["m"]:
        out["not_applied_reason"] = ("requests of the list are set apart from table A (%d of %d): the rule waits for "
                                     "a decision" % (gaps["table_a"]["m"] - gaps["table_a"]["kept"],
                                                     gaps["table_a"]["m"]))
    elif n["A"] is None or n["B"] is None:
        out["not_applied_reason"] = "the list or its gaps are empty"
    if out["not_applied_reason"]:
        return out
    s1, held = first_size(out["sizes"])
    out.update({"applied": True, "first_size": s1, "no_size_holds": not held})
    out["case"], out["readme_sentence"] = which_case(n)
    out["readme_note"] = None if out["case"] == "case 1" else readme_note(gaps["table_a"]["engine_cpu_beside"])
    out["sentence_needs_the_measured_sentence_first"] = out["case"] == "other" and n["x"] is not None
    return out


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def own_file(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read(len(SIGNATURE)) == SIGNATURE
    except OSError:
        return False


def main(argv):
    if len(argv) != 3 or any(a.startswith("--") for a in argv):
        print("usage: python3 -I -B remedies_rule.py <gap_tables_<level>.json> <ab_check.json> <output folder>")
        return 2
    path = os.path.join(argv[2], "remedies_rule.json")
    if not os.path.isdir(argv[2]) or (os.path.lexists(path) and (os.path.islink(path) or not own_file(path))):
        print("remedies_rule.py: nothing written: the output folder is missing, or %s is not this program's" % path)
        return 2
    try:
        gaps, ab = read_json(argv[0]), read_json(argv[1])
        if gaps.get("written_by") != "gap_tables.py" or ab.get("written_by") != "ab_check.py":
            raise ValueError("not the files of gap_tables.py and ab_check.py")
        doc = analyse(gaps, ab)
    except (OSError, ValueError, KeyError, TypeError) as e:
        print("remedies_rule.py: nothing written: an input cannot be read: %r" % (e,))
        return 2
    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps(doc, indent=1, allow_nan=False) + "\n")
    if "numbers" in doc:
        n = doc["numbers"]
        print("A = %d / %d = %.3f; B = %.3f; x = %s; heaviest row: %s" % (
            n["a"], n["m"], n["A"] if n["A"] is not None else float("nan"),
            n["B"] if n["B"] is not None else float("nan"), n["x"], n["heaviest_row"]))
    if doc["applied"]:
        print("%s; first size %d%s" % (
            doc["case"], doc["first_size"], " (no size holds)" if doc["no_size_holds"] else ""))
        print(doc["readme_sentence"])
        if doc["readme_note"]:
            print(doc["readme_note"])
    else:
        print("the rule is not applied: %s" % doc["not_applied_reason"])
    print("written: remedies_rule.json")
    print("exit code %d" % (0 if doc["applied"] else 2))
    return 0 if doc["applied"] else 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
