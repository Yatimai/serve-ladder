"""serve-ladder step4_remedies/reading4: chunk_size.py, the size S of the smaller chunks and the numbers A and B of step
3's remedies rule, read in the file gap_tables.py writes for a level of a block that ran with the step recorder
(gap_tables_<level>.json). It imports step 3's gap_tables.py and remedies_rule.py as they are, and does not take
remedies_rule.first_size's fallback to 512.

Usage: PYTHONDONTWRITEBYTECODE=1 python3 -I -B chunk_size.py <gap_tables_<level>.json of the level at 9.42> \
           <the run folder of that level's block> [--no-check-reports]
Prints the table of the sizes, S and its case, A and B, and the two numbers published beside A and B (beside); exit
code 0 when the rule gives S, 3 when it is decided by hand,
2 when the file cannot be read, is another level's, or is the file of a level that does not count.

The file is tied to the level it describes (size_from): the run folder is read by rules.py, and the level of the
file's block and name must be a counted one there (judged: not frozen, not late, not the first attempt of a level run
again; C1 and C2), on a fast processor (the block counts only if all its checks pass). After a frozen level
run again a block holds two files at 9.42: only the counted level's is taken.

The size S (size_from, chunk_size), on the table of the mixed steps by size of the level at 9.42 (gap_tables.py,
point 5: per size T among 8192, 4096, 2048, 1024, 512, the number of mixed steps of more than T / 2 and at most T
tokens, and the 95th percentile of their idle + busy):
  the rule    S is the largest size with at least 30 such steps whose 95th percentile stays under 40 ms (step 3's
              rule of the first size, remedies_rule.first_size); it replaces 1,024 when it differs;
  case 1      no size has 30 steps: 1,024 stays, said as such (step 3's fallback to 512 does not apply);
  case 2      sizes have 30 steps but none stays under 40 ms: the rule gives no size: decided by hand;
  case 3      the 95th percentile of one of the five sizes is within 2 ms of 40 ms, on either side (more than 38 and
              less than 42): decided by hand.
Case 3 is read on every size that has a 95th percentile, also one with fewer than 30 steps (the rule says "one of the
five sizes"), and it comes before the others: when a case leaves the choice to a decision by hand, the program gives no
size. A size within 2 ms that has fewer than 30 steps is said in the notes.
A block lost twice: 1,024 stays, said as such (block_lost_twice).

A and B (a_and_b), as remedies_rule.numbers reads them in the same file: A, the share of the long gaps of the list
that fall on a mixed step (a of m); B, the share of the time of these gaps spent in the step itself on the GPU's
stream. Not measured when table A is not written; requests set apart from table A are said. A and B of two blocks
are put side by side (side_by_side) only when their two levels were sent the same inputs (same_inputs.py).

Python standard library and step 3's modules; nothing is written.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "step3_tail"))
sys.path.insert(0, HERE)
import gap_tables  # noqa: E402  (the sizes of its table)
import remedies_rule  # noqa: E402  (step 3's rule of the first size, and the numbers A and B)
import same_inputs as me  # noqa: E402
import inquiry  # noqa: E402  (the two numbers beside A and B: the function that reads the chunks' inquiry block)
import rules  # noqa: E402  (the reading of the run folder: the level's record, the fast processor)

KEPT = 1024  # the size that stays when the measure gives nothing
NEAR_MS = 2.0  # a 95th percentile closer than this to the threshold: decided by hand
LOAD = 9.42  # the level the rule and the numbers are read at: 4.8 requests per second
STEP2_BUDGET = 16384  # the tokens per step of step 2's setup, the one of the block that measures the size


class Refused(Exception):
    """The file is not one of gap_tables.py's, or does not hold what is asked."""


def size_table(doc):
    """The table of the mixed steps by size of a gap_tables.py document: its five sizes, in their order, each with
    its number of steps and its 95th percentile (None without a step)."""
    if doc.get("written_by") != "gap_tables.py":
        raise Refused("not a file written by gap_tables.py")
    if not doc.get("all_checks_hold") or "mixed_steps_by_size" not in doc:
        raise Refused("the tables of this level are not written (%s)" % doc.get("no_table_reason"))
    sizes = doc["mixed_steps_by_size"]["sizes"]
    if [s.get("tokens") for s in sizes] != list(gap_tables.SIZES):
        raise Refused("the sizes of the table are not %s" % (gap_tables.SIZES,))
    for s in sizes:
        steps, p95 = s.get("steps"), s.get("idle_plus_busy_p95_ms")
        if type(steps) is not int or steps < 0 or (p95 is None) != (steps == 0) \
                or (p95 is not None and (isinstance(p95, bool) or not isinstance(p95, (int, float)))):
            raise Refused("the size %s of the table cannot be read: %s" % (s.get("tokens"), s))
    return sizes


def chunk_size(sizes):
    """The size S from the table of the sizes (the module's docstring). Returns {"size": S or None, "case": "rule",
    "no_size_with_30_steps", "no_size_under_40_ms" or "within_2_ms_of_40_ms", "decided_by": "the rule" or "hand",
    "rule_size": the size step 3's rule alone gives, or None, "near": the sizes within 2 ms of 40 ms, "notes"}."""
    limit, least = remedies_rule.SIZE_MAX_MS, remedies_rule.SIZE_MIN_STEPS
    full = [s["tokens"] for s in sizes if s["steps"] >= least]
    near = [s["tokens"] for s in sizes if s["idle_plus_busy_p95_ms"] is not None
            and abs(s["idle_plus_busy_p95_ms"] - limit) < NEAR_MS]
    first, held = remedies_rule.first_size(sizes)  # (512, False) when no size holds: that fallback is not taken
    rule_size = first if held else None
    out = {"rule_size": rule_size, "near": near, "notes": [], "sizes": sizes}
    if near:
        out.update(size=None, case="within_2_ms_of_40_ms", decided_by="hand")
        thin = [t for t in near if t not in full]
        if thin:
            out["notes"].append("within 2 ms of 40 ms with fewer than %d steps: %s" % (least, thin))
        if not full:
            out["notes"].append("no size has %d steps either: without the 2 ms rule, %d would stay" % (least, KEPT))
    elif not full:
        out.update(size=KEPT, case="no_size_with_30_steps", decided_by="the rule")
        out["notes"].append("no size has %d mixed steps: %d stays" % (least, KEPT))
    elif not held:
        out.update(size=None, case="no_size_under_40_ms", decided_by="hand")
    else:
        out.update(size=rule_size, case="rule", decided_by="the rule")
        if rule_size != KEPT:
            out["notes"].append("%d replaces %d" % (rule_size, KEPT))
    return out


def level_of(machine, doc):
    """The record of the level a gap_tables.py document describes, in a machine read by rules.read_machine: the
    level of that name in the block of that folder. Refused when the machine has no such level."""
    for b in machine["blocks"]:
        if "block_%02d_%s" % (b["block"], b["setup"]) == doc.get("block_folder"):
            for lv in machine["levels"]:
                if lv["block"] == b["block"] and lv["name"] == doc.get("level"):
                    return lv
    raise Refused("%s has no level %s in a finished block %s" % (machine["run_id"], doc.get("level"),
                                                              doc.get("block_folder")))


def check_level(doc, level):
    """The document must be the file of this level, and the level must count: judged, C1 and C2, on a fast
    processor."""
    if doc.get("level") != level["name"] or doc.get("load_multiplier") != level["m"]:
        raise Refused("the document of %s at m = %s is not the level %s at m = %s"
                      % (doc.get("level"), doc.get("load_multiplier"), level["name"], level["m"]))
    if not level["counted"]:
        raise Refused("the level %s does not count (%s): its file is not read" % (level["name"], level["why_not"]))
    fp = level["card"]["cpu_fingerprint_s"]
    if isinstance(fp, bool) or not isinstance(fp, (int, float)) or fp >= rules.FAST_CPU_S:
        raise Refused("cpu_fingerprint_s %s: not a fast processor (fast below %.2f): its file is not read"
                      % (fp, rules.FAST_CPU_S))


def size_from(doc, level, load=LOAD):
    """The size S from a gap_tables.py document and the record of its level (rules.read_machine, level_of): the
    rule is read at the level at 9.42 only, on a level that counts (check_level); another level's
    document is refused."""
    if doc.get("written_by") == "gap_tables.py" and doc.get("load_multiplier") != load:
        raise Refused("S is read at m = %g, this level is at m = %s" % (load, doc.get("load_multiplier")))
    check_level(doc, level)
    return chunk_size(size_table(doc))


def block_lost_twice():
    """The block that measures the size was lost twice: 1,024 stays, said as such."""
    return {"size": KEPT, "case": "block_lost_twice", "decided_by": "the rule", "rule_size": None, "near": [],
            "notes": ["the block was lost twice: %d stays" % KEPT], "sizes": None}


def a_and_b(doc, load=LOAD):
    """A and B of a level, from its gap_tables.py document: {"level", "a", "m", "A", "B", "kept", "to_decide"}.
    Refused when the document is another program's, another load's, or without table A (not measured)."""
    if doc.get("written_by") != "gap_tables.py":
        raise Refused("not a file written by gap_tables.py")
    if doc.get("load_multiplier") != load:
        raise Refused("A and B are read at m = %g, this level is at m = %s" % (load, doc.get("load_multiplier")))
    if not doc.get("all_checks_hold") or "table_a" not in doc:
        raise Refused("A and B are not measured: table A is not written (%s)" % doc.get("no_table_reason"))
    n = remedies_rule.numbers(doc)
    out = {"level": doc.get("level"), "block_folder": doc.get("block_folder"), "a": n["a"], "m": n["m"], "A": n["A"],
           "B": n["B"], "kept": doc["table_a"]["kept"], "to_decide": []}
    if out["kept"] != doc["table_a"]["m"]:
        out["to_decide"].append("%d of %d requests of the list are set apart from table A"
                                % (doc["table_a"]["m"] - out["kept"], doc["table_a"]["m"]))
    if out["A"] is None or out["B"] is None:
        out["to_decide"].append("the list or its gaps are empty")
    return out


def side_by_side(doc_a, card_a, doc_b, card_b, load=LOAD):
    """A and B of two blocks side by side (the block that measured the size and the chunks' inquiry block): their two
    levels must be those of the two documents and must have been sent the same inputs (same_inputs.side_by_side:
    refused otherwise). Returns the two readings and the notes (a first start beside a restart)."""
    for doc, card in ((doc_a, card_a), (doc_b, card_b)):
        if doc.get("level") != card["level"] or doc.get("load_multiplier") != card["m"]:
            raise Refused("the document of %s at m = %s is not the level %s at m = %s"
                          % (doc.get("level"), doc.get("load_multiplier"), card["level"], card["m"]))
    try:
        notes = me.side_by_side([card_a, card_b])
    except me.Refused as e:
        raise Refused(str(e))
    return {"first": a_and_b(doc_a, load), "second": a_and_b(doc_b, load), "notes": notes}


def describe(doc, level):
    sizes = size_table(doc)
    out = ["%s, %s, m = %s" % (doc.get("block_folder"), doc.get("level"), doc.get("load_multiplier")),
           "| size (tokens) | mixed steps | 95th percentile of idle + busy (ms) |", "|---|---|---|"]
    out += ["| %d | %d | %s |" % (s["tokens"], s["steps"], "-" if s["idle_plus_busy_p95_ms"] is None
                                  else "%.2f" % s["idle_plus_busy_p95_ms"]) for s in sizes]
    s = size_from(doc, level)
    out.append("S: %s (%s, decided by %s)%s" % (s["size"] if s["size"] is not None else "no size", s["case"],
                                               s["decided_by"], "".join("; " + n for n in s["notes"])))
    try:
        n = a_and_b(doc)
        out.append("A = %d / %d = %s; B = %s%s" % (n["a"], n["m"], "-" if n["A"] is None else "%.3f" % n["A"],
                                                   "-" if n["B"] is None else "%.3f" % n["B"],
                                                   "".join("; to decide: " + d for d in n["to_decide"])))
    except Refused as e:
        out.append(str(e))
    return out, s


def beside(run_folder, doc, budget=STEP2_BUDGET):
    """The two numbers published beside A and B, for the block that measures the size, on the level of the
    document (a counted level: describe checks it first): the long gaps of the list above 40 ms on a mixed step and
    the 95th percentile of idle + busy of the measured mixed steps, by inquiry.block_readings, the function that
    reads the chunks' inquiry block, at step 2's tokens per step. One line; when the block lacks the step
    recorder's files, the line says so."""
    try:
        r = inquiry.block_readings(os.path.join(run_folder, doc["block_folder"]), doc["level"], budget)
    except (inquiry.Refused, OSError, ValueError, KeyError, TypeError) as e:
        return "beside A and B: not read: %s: %s" % (type(e).__name__, e)
    c = r["condition"]
    return ("beside A and B: long gaps of the list on a mixed step above 40 ms: %d of %d (above 40 ms and not on a "
            "mixed step: %d); 95th percentile of idle + busy of the %d measured mixed steps: %.3f ms"
            % (c["a_over_40_ms"], c["a"], r["elsewhere_over_40_ms"], c["mixed_steps"], c["p95_idle_plus_busy_ms"]))


def main(argv):
    args = [a for a in argv if a != "--no-check-reports"]
    if len(args) != 2:
        print("usage: python3 -I -B chunk_size.py <gap_tables_<level>.json> <run folder> [--no-check-reports]")
        return 2
    try:
        with open(args[0], encoding="utf-8") as f:
            doc = json.load(f)
        machine = rules.read_machine(args[1], need_reports="--no-check-reports" not in argv)
        print("%s: cpu_fingerprint_s %s" % (machine["run_id"], machine["cpu_fingerprint_s"]))
        lines, s = describe(doc, level_of(machine, doc))
        lines.append(beside(args[1], doc))
    except (Refused, rules.Refused, OSError, ValueError, KeyError, TypeError) as e:
        print("chunk_size.py: nothing read: %s: %s" % (type(e).__name__, e))
        return 2
    print("\n".join(lines))
    return 0 if s["decided_by"] == "the rule" else 3


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
