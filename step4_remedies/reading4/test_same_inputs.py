"""serve-ladder step4_remedies/reading4: the tests of same_inputs.py, the program of the same inputs (two levels are
put side by side only when they were sent the same text set, at the same place of origin, with the same lengths).

Usage: PYTHONDONTWRITEBYTECODE=1 python3 -I -B test_same_inputs.py <scratch folder that does not exist>
Prints one line per check ("ok" or "FAILED") and the counts; exit code 0 when every check holds and every planted
defect is seen.

1. Cards on plain levels: the place of origin after one or two levels run again, the marks, a shifted set (the level
   run again took the next set, as step 2's and step 3's launcher did), what is and is not a level run again.
2. Fabricated machines (fake_runs.py): runs put side by side with step 2's machine 1; a level of another text set
   put side by side is refused; levels at other places are refused; a first start beside restarts is noted.

Planted defects: each one is a change of same_inputs.py's text, loaded as a module; the checks it aims at must
then fail.
"""
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fake_runs as fr  # noqa: E402
import same_inputs  # noqa: E402
import rules  # noqa: E402

RESULTS, QUIET = [], [False]
SETS = [{"file": "set_%02d.jsonl.gz" % i, "md5": "%032x" % i} for i in range(1, 17)]
RUN = {"run_id": "run", "block": 1, "block_kind": "margin", "start_rank": 2, "cpu_fingerprint_s": 0.16,
       "trace_md5": "t" * 32, "sets": SETS}


def check(name, ok, *details):
    RESULTS.append((name, bool(ok)))
    if not QUIET[0]:
        print("%-118s %s %s" % (name[:118], "ok" if ok else "FAILED", " ".join(str(d)[:400] for d in details)))


def refused(call, *words):
    try:
        call()
    except Exception as e:  # noqa: BLE001  (a planted defect's module has its own Refused class)
        return type(e).__name__ == "Refused" and all(w in str(e) for w in words)
    return False


def level(place, m, set_number=None, kind="long", on_time=True, errors=0, **more):
    """A level's record as a block's summary holds it; set_number None: the set of its place."""
    label = "warmup" if kind == "warmup" else "level"
    number = place if set_number is None else set_number
    return dict({"name": "%s_%02d_m%s" % (label, place, fr.fmt_m(m)), "kind": kind, "role": "margin",
                 "sec_multiplier": m, "num_prompts": 4005 if m == 7.92 else 4000, "client_on_time": on_time,
                 "errors": errors, "text_set": dict(SETS[number - 1], place=number)}, **more)


def cards_of(me, levels, run=RUN):
    lengths = {lv["name"]: "%032x" % lv["num_prompts"] for lv in levels if lv["kind"] == "long"}
    return me.block_cards(levels, lengths, run)


def plain(me):
    warm = level(1, 4, kind="warmup")
    normal = cards_of(me, [warm, level(2, 7.92), level(3, 9.42)])
    check("a start without a level run again: places of origin 2 and 3, no mark, nothing found",
          [(c["place"], c["origin_place"], c["run_again"], c["after_run_again"], c["findings"]) for c in normal[1:]]
          == [(2, 2, False, False, []), (3, 3, False, False, [])], [c["origin_place"] for c in normal])
    # step 4's rule: the level run again keeps its set, the next levels keep theirs
    again = cards_of(me, [warm, level(2, 7.92, on_time=False), level(3, 7.92, set_number=2, origin_place=2,
                                                                      replay=True),
                          level(4, 9.42, set_number=3, origin_place=3, replay=False)])
    check("a level run again: it keeps place of origin 2, the level after it has place of origin 3",
          [(c["place"], c["origin_place"]) for c in again[1:]] == [(2, 2), (3, 2), (4, 3)],
          [(c["place"], c["origin_place"]) for c in again])
    check("a level run again: the marks (not judged then run again; run again; played after a level run again)",
          [(c["not_judged_then_run_again"], c["run_again"], c["after_run_again"]) for c in again[1:]]
          == [(True, False, False), (False, True, False), (False, False, True)])
    check("a level run again with step 4's rule (the set follows the place of origin): nothing found, no shifted set",
          all(not c["findings"] and not c["set_shifted"] for c in again))
    check("the mark written beside the numbers: the rank of the start, run again, played after a level run again",
          [me.mark(c) for c in again[2:]] == ["run again, restart (start 2)",
                                              "played after a level run again in the same start, restart (start 2)"]
          and me.mark(cards_of(me, [warm, level(2, 7.92)], dict(RUN, start_rank=1))[1]) == "first start",
          [me.mark(c) for c in again[2:]])
    # step 2's and step 3's launcher: the level run again took the next set
    old = cards_of(me, [warm, level(2, 7.92, on_time=False), level(3, 7.92), level(4, 9.42)])
    check("a level run again on the next set is seen: a shifted set, twice",
          [c["set_shifted"] for c in old] == [False, False, True, True]
          and "a shifted set: it was sent set 3, its place of origin is 2" in old[2]["findings"]
          and "a shifted set: it was sent set 4, its place of origin is 3" in old[3]["findings"], old[2]["findings"])
    two = cards_of(me, [warm, level(2, 7.92, on_time=False), level(3, 7.92, set_number=2),
                        level(4, 6.70, set_number=3, on_time=False), level(5, 6.70, set_number=3),
                        level(6, 5.66, set_number=4)])
    check("two levels run again in one start: the last level, at place 6, has place of origin 4",
          [c["origin_place"] for c in two] == [1, 2, 2, 3, 3, 4] and not any(c["findings"] for c in two),
          [c["origin_place"] for c in two])
    other_load = cards_of(me, [warm, level(2, 7.92, on_time=False), level(3, 9.42)])
    check("a late level followed by a level at another load: not a level run again",
          [c["run_again"] for c in other_load] == [False, False, False] and other_load[2]["origin_place"] == 3)
    errors = cards_of(me, [warm, level(2, 7.92, on_time=False, errors=3), level(3, 7.92)])
    check("a level with failed requests followed by the same load: not a level run again",
          errors[2]["run_again"] is False and errors[2]["origin_place"] == 3)
    judged = cards_of(me, [warm, level(2, 7.92), level(3, 7.92)])
    check("a judged level followed by the same load: not a level run again", judged[2]["run_again"] is False)
    kinds = cards_of(me, [warm, level(2, 7.92, kind="search", on_time=False), level(3, 7.92)])
    check("a late level followed by the same load of another kind: not a level run again",
          kinds[2]["run_again"] is False)
    warm_twice = cards_of(me, [dict(warm, client_on_time=False), dict(level(2, 4, kind="warmup"))])
    check("a warm-up is never a level run again", warm_twice[1]["run_again"] is False)
    # what a card finds
    bad_name = cards_of(me, [warm, dict(level(2, 7.92), name="level_05_m7p92")])
    check("a name that does not carry the level's place is seen",
          bad_name[1]["findings"] == ["its name does not carry its place 2 in the server start"])
    bad_md5 = cards_of(me, [warm, dict(level(2, 7.92), text_set=dict(SETS[1], place=2, md5="f" * 32))])
    check("a text set whose md5 is not the settings' set of that number is seen",
          len(bad_md5[1]["findings"]) == 1 and "is not the settings' set of that number" in bad_md5[1]["findings"][0])
    bad_origin = cards_of(me, [warm, level(2, 7.92, origin_place=3)])
    check("a recorded place of origin that is not the one read here is seen",
          bad_origin[1]["findings"] == ["its recorded place of origin, 3, is not the one read here, 2"])
    bad_replay = cards_of(me, [warm, level(2, 7.92, replay=True)])
    check("a level recorded as run again that is not one is seen",
          bad_replay[1]["findings"] == ["it is recorded as run again, and read here as not run again"])
    # the same inputs
    a, b = normal[2], cards_of(me, [warm, level(2, 7.92), level(3, 9.42)], dict(RUN, run_id="other", block=4))[2]
    check("two levels at the same place, set, load and lengths have the same inputs", me.same_inputs(a, b) == [])
    for what, key, value in (("text set", "set_md5", "e" * 32), ("place of origin", "origin_place", 4),
                             ("lengths", "lengths_md5", "d" * 32), ("requests", "requests", 3999), ("load", "m", 7.92),
                             ("trace", "trace_md5", "u" * 32)):
        diff = me.same_inputs(a, dict(b, **{key: value}))
        check("another %s is not the same inputs, and is refused side by side" % what,
              len(diff) == 1 and diff[0].startswith(what + ": ")
              and refused(lambda: me.side_by_side([a, dict(b, **{key: value})]), "not the same inputs", what), diff)
    check("levels with the same inputs are put side by side: no note when nothing is to say",
          me.side_by_side([a, b, dict(b, block=5)]) == [])
    shifted = dict(a, set_shifted=True, set_place=4)
    check("a level with a shifted set is never put side by side, even with another one like it",
          refused(lambda: me.side_by_side([shifted, dict(shifted, block=5)]), "a shifted set"))
    check("a level whose lengths were not read is not put side by side",
          refused(lambda: me.side_by_side([a, dict(b, lengths_md5=None)]), "were not read"))
    check("a level sent no text set is not put side by side",
          refused(lambda: me.side_by_side([a, dict(b, set_md5=None)]), "no text set"))
    check("side by side needs two levels", refused(lambda: me.side_by_side([a]), "at least two"))
    notes = me.side_by_side([a, dict(b, run_again=True), dict(b, after_run_again=True, block=5)])
    check("a level run again and a level played after one are noted beside the numbers",
          notes == ["other block 4 level_03_m9p42: run again, restart (start 2)",
                    "other block 5 level_03_m9p42: played after a level run again in the same start, restart "
                    "(start 2)"], notes)
    notes = me.side_by_side([a, dict(b, first_start=True, start_rank=1)])
    check("a first start beside restarts is noted",
          len(notes) == 1 and notes[0].startswith(me.FIRST_START_NOTE) and "other block 4" in notes[0], notes)
    check("the md5 of the lengths follows the order of the requests, and is None without the two lists",
          me.lengths_md5({"input_lens": [1, 2], "output_lens": [3, 4]})
          != me.lengths_md5({"input_lens": [2, 1], "output_lens": [3, 4]})
          and me.lengths_md5({"input_lens": [1, 2]}) is None
          and me.lengths_md5({"input_lens": [1, 2], "output_lens": [3]}) is None
          and me.lengths_md5({"input_lens": [1, 2], "output_lens": [3, 4]})
          == me.lengths_md5({"input_lens": [1, 2], "output_lens": [3, 4], "ttfts": [0.1, 0.2]}))


def runs_at(machine, m, role="margin"):
    return [x["card"] for x in machine["runs"] if x["m"] == m and x["role"] == role]


def fabricated(me, mach):
    ref = mach["reference"]
    check("fabricated: the five margin runs at 9.42 of a remedy and of step 2's machine 1 are put side by side",
          me.side_by_side(runs_at(mach["fewer"], 9.42) + runs_at(ref, 9.42)) == [])
    notes = me.side_by_side(runs_at(mach["replay"], 9.42) + runs_at(ref, 9.42))
    check("fabricated: a run played after a level run again counts at its place of origin, and is noted",
          notes == ["fake_replay block 1 level_04_m9p42: played after a level run again in the same start, restart "
                    "(start 2)"], notes)
    notes = me.side_by_side(runs_at(mach["replay"], 7.92) + runs_at(ref, 7.92))
    check("fabricated: a run that is a level run again keeps its inputs, and is noted",
          notes == ["fake_replay block 1 level_03_m7p92: run again, restart (start 2)"], notes)
    notes = me.side_by_side(runs_at(mach["better"], 7.92, "search") + runs_at(ref, 7.92))
    check("fabricated: the search's 7.92 (a first start) beside margin runs (restarts): accepted, the first start "
          "noted", len(notes) == 1 and notes[0].startswith(me.FIRST_START_NOTE)
          and "fake_better block 0 level_02_m7p92" in notes[0], notes)
    check("PLANTED IN THE DATA: a level of another text set put side by side is refused (another set's md5 at the "
          "right place)", refused(lambda: me.side_by_side(runs_at(mach["foreignset"], 9.42) + runs_at(ref, 9.42)),
                                  "not the same inputs", "fake_foreignset block 2 level_03_m9p42", "text set: "))
    check("PLANTED IN THE DATA: a level sent the set of another place (set 5 at place 3) is refused",
          refused(lambda: me.side_by_side(runs_at(mach["otherset"], 9.42) + runs_at(ref, 9.42)),
                  "fake_otherset block 2 level_03_m9p42: a shifted set"))
    check("fabricated: runs at 7.92 and at 9.42 are not put side by side",
          refused(lambda: me.side_by_side(runs_at(ref, 7.92) + runs_at(ref, 9.42)), "text set", "place of origin",
                  "load", "requests", "lengths"))
    check("fabricated: 7.92 at place 3 (the pair (6.70, 7.92)) is not put beside 7.92 at place 2 (the pair (7.92, "
          "9.42))", refused(lambda: me.side_by_side(runs_at(mach["heavier"], 7.92) + runs_at(mach["better"], 7.92)),
                           "text set", "place of origin"))
    check("fabricated: a machine of another world (another trace, other lengths) is not put beside the reference",
          refused(lambda: me.side_by_side(runs_at(mach["otherworld"], 9.42) + runs_at(ref, 9.42)),
                  "trace: ", "lengths: "))
    check("fabricated: every level of the machines read carries the processor's fingerprint of its container",
          all(lv["card"]["cpu_fingerprint_s"] == m["cpu_fingerprint_s"] for m in mach.values() for lv in m["levels"]))


def suite(me, mach):
    plain(me)
    fabricated(me, mach)


PLANTS = [
    ("the text set not compared", "COMPARED = ((\"trace\", \"trace_md5\"), (\"text set\", \"set_md5\"), ",
     "COMPARED = ((\"trace\", \"trace_md5\"), "),
    ("the place of origin not compared", "(\"place of origin\", \"origin_place\"), ", ""),
    ("the lengths not compared", "            (\"requests\", \"requests\"), (\"lengths\", \"lengths_md5\"))",
     "            (\"requests\", \"requests\"))"),
    ("the trace not compared", "COMPARED = ((\"trace\", \"trace_md5\"), ", "COMPARED = ("),
    ("a shifted set accepted side by side", "    if card[\"set_shifted\"]:", "    if False:"),
    ("the place of origin taken for the place in the start", "        origin = place - again\n",
     "        origin = place\n"),
    ("a late level followed by any level counted as a level run again",
     " and before.get(\"sec_multiplier\") == level.get(\"sec_multiplier\")\n", "\n"),
    ("a judged level followed by the same load counted as a level run again",
     " and before.get(\"client_on_time\") is False\n", "\n"),
    ("a level with failed requests counted as run again", "            and not before.get(\"errors\"))",
     "            )"),
    ("the levels run again not noted", "for c in cards if c[\"run_again\"] or c[\"after_run_again\"]]",
     "for c in cards if False]"),
    ("a first start beside restarts not noted", "    if len({c[\"first_start\"] for c in cards}) == 2:",
     "    if False:"),
    ("the differences not refused", "    if problems:\n        raise Refused(",
     "    if False:\n        raise Refused("),
    ("a set of another number than its place of origin not seen", "            if ts.get(\"place\") != origin:",
     "            if False:"),
]


def mutated(old, new):
    path = os.path.join(HERE, "same_inputs.py")
    with open(path, encoding="utf-8") as f:
        src = f.read()
    assert src.count(old) == 1, "the planted defect's place is found %d times: %r" % (src.count(old), old[:70])
    mod = types.ModuleType("same_inputs_planted")
    mod.__file__ = path
    exec(compile(src.replace(old, new), path, "exec"), mod.__dict__)
    return mod


def read_with(me, folder, **kw):
    """A machine read by rules.py with the given same_inputs module (the planted one in the planted runs)."""
    saved = rules.me
    rules.me = me
    try:
        return rules.read_machine(folder, **kw)
    finally:
        rules.me = saved


def load(me, fx):
    names = ("reference", "better", "fewer", "replay", "heavier", "otherset", "foreignset", "otherworld")
    return {name: read_with(me, fx[name]) for name in names}


def main(argv):
    if len(argv) != 1 or os.path.lexists(argv[0]):
        print("usage: python3 -I -B test_same_inputs.py <scratch folder that does not exist>")
        return 2
    fx = fr.fixtures(argv[0], fr.fake_world())
    suite(same_inputs, load(same_inputs, fx))
    base = list(RESULTS)
    failed = [name for name, ok in base if not ok]
    held = {name for name, ok in base if ok}
    print("\nchecks: %d, failed: %d" % (len(base), len(failed)))
    missed = []
    for label, old, new in PLANTS:
        del RESULTS[:]
        QUIET[0] = True
        try:
            planted = mutated(old, new)
            suite(planted, load(planted, fx))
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
