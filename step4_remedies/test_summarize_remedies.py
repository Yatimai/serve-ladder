"""serve-ladder step4_remedies: tests of summarize_remedies.py on fabricated machines (reading4/fake_runs.py). Every
expected line is written by hand from the numbers the fixture is built with, never taken from the program.

Usage: PYTHONDONTWRITEBYTECODE=1 python3 -I -B test_summarize_remedies.py <fixed_texts.json> <a folder that does not
exist yet>
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "reading4"))
import fake_runs  # noqa: E402
import rules  # noqa: E402
import summarize_remedies as sr  # noqa: E402

FAILED = []


def check(name, got, want):
    if got != want:
        FAILED.append(name)
        print("FAILED %s\n  got:  %s\n  want: %s" % (name, got, want))


def notes(texts, machine):
    """{(block name, load): the notes of the run} for the runs that have notes."""
    out = {}
    for line in sr.every_run(texts, [machine])[2:]:
        cells = [c.strip() for c in line.strip("|").split("|")]
        if cells[9]:
            out[(cells[1], cells[2])] = cells[9]
    return out


def set_freeze(folder, block, level, **numbers):
    """Writes the three numbers of the freeze rule in a fabricated level's record (the fixture gives its verdict
    only)."""
    path = os.path.join(folder, block, "summary.json")
    doc = json.load(open(path, encoding="utf-8"))
    for lv in doc["steps"]["levels"]:
        if lv["name"] == level:
            lv["freeze"].update(numbers)
    json.dump(doc, open(path, "w", encoding="utf-8"))


def main(argv):
    texts = json.load(open(argv[0], encoding="utf-8"))["texts"]
    fx = fake_runs.fixtures(argv[1], fake_runs.fake_world())
    read = {name: rules.read_machine(fx[name]) for name in ("none", "replay", "guard", "frozen2", "better")}

    # the table by load. "none": 27, 19, 20, 24, 26 slow requests at 7.92 (25 allowed: two runs fail) and 19, 20, 17,
    # 20, 17 at 9.42; 4,005 requests in 696 s is 5.75 requests/s, 4,000 in 827 s is 4.83
    check("by load, two failed margin runs", sr.by_load(texts, [read["none"]])[2:],
          ["| 7.92 | 5.7 | 3 | 5 | 19 to 27 | 0 | 1 |", "| 9.42 | 4.8 | 5 | 5 | 17 to 20 | 0 | 1 |"])
    # "better": 20, 21, 19, 22, 18 at 7.92 and 15, 14, 16, 15, 13 at 9.42; its search's runs (18 and 30) stay out
    check("by load, the search's runs stay out", sr.by_load(texts, [read["better"]])[2:],
          ["| 7.92 | 5.7 | 5 | 5 | 18 to 22 | 0 | 1 |", "| 9.42 | 4.8 | 5 | 5 | 13 to 16 | 0 | 1 |"])
    # over two machines: the runs of both, the machines named
    check("by load, two machines", sr.by_load(texts, [read["better"], read["none"]])[2:],
          ["| 7.92 | 5.7 | 8 | 10 | 18 to 27 | 0 | 1, 2 |", "| 9.42 | 4.8 | 10 | 10 | 13 to 20 | 0 | 1, 2 |"])

    # the notes of the runs
    marks = texts["runs.marks"]
    check("notes, a frozen search level and a late margin level", notes(texts, read["replay"]),
          {("search 1", "7.92"): marks[0], ("search 1", "6.7"): marks[4],
           ("margin 1", "7.92"): marks[2], ("margin 1", "9.42"): marks[4]})
    check("notes, the split's guard", notes(texts, read["guard"]),
          {("margin 2", "7.92"): marks[3], ("margin 2", "9.42"): marks[4]})
    check("notes, no run again", notes(texts, read["none"]), {})
    rows = sr.every_run(texts, [read["better"]], chosen_with=(1,))[2:]
    check("notes, the machine that chose the setup", {r.strip("|").split("|")[9].strip() for r in rows}, {marks[5]})
    # the row of a run: "none", its first margin block: 27 slow requests at 7.92, the second server start
    check("the row of a failed margin run", [r for r in sr.every_run(texts, [read["none"]])[2:]
                                             if "| margin 1 | 7.92 |" in r],
          ["| 1 | margin 1 | 7.92 | 5.7 | no | 27 | 0 | 2 | 2.0, 3.0 |  |"])

    # a machine with something to decide by hand, or whose reading disagrees, is refused
    for name in ("frozen2", "badverdict"):
        try:
            sr.usable(rules.read_machine(fx[name]))
            check("refused: " + name, "accepted", "refused")
        except (sr.Refused, rules.Refused):  # "badverdict" is refused by the frozen reading itself
            pass

    # the freeze lines: without the three numbers of the rule in the record, refused; with them, written
    try:
        sr.freeze_lines(texts, read["frozen2"])
        check("freeze lines without numbers", "accepted", "refused")
    except sr.Refused:
        pass
    setup = sr.setup_of(read["frozen2"])
    set_freeze(fx["frozen2"], "block_00_" + setup, "level_02_m7p92", C_ms=421.59, E=12, F_ms=89.46)
    set_freeze(fx["frozen2"], "block_03_" + setup, "level_02_m7p92", C_ms=300.0, E=0, F_ms=15.0)
    set_freeze(fx["frozen2"], "block_04_" + setup, "level_03_m9p42", C_ms=512.34)
    lines, frozen = sr.freeze_lines(texts, rules.read_machine(fx["frozen2"]))
    check("freeze lines", (lines, frozen), ([
        "%s, search 1, at 5.7 requests/s: the first attempt was frozen (longest silence between two tokens: 421.5 "
        "ms; answers that caught up: 12; largest lag of a send behind schedule: 89.4 ms) and does not count; the run "
        "was run again with the same texts, and the second attempt counts." % setup,
        "%s, margin 3, at 5.7 requests/s: the first attempt was frozen (longest silence between two tokens: 300.0 "
        "ms; answers that caught up: 0; largest lag of a send behind schedule: 15.0 ms) and does not count; the run "
        "was run again with the same texts, and the second attempt counts." % setup,
        "%s, margin 4, at 4.8 requests/s: one answer stayed silent 512.3 ms between two of its tokens, without "
        "either sign of another late program; by the rule this is not a freeze of the machine, and the run counts."
        % setup,
        "2 runs of this machine were frozen and run again."], 2))

    # the price per second: a machine without a bill is refused
    try:
        sr.price_per_s(read["better"], {})
        check("no bill", "accepted", "refused")
    except sr.Refused:
        pass
    print("%d failed" % len(FAILED) if FAILED else "all passed")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
