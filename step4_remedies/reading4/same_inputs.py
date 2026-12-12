"""serve-ladder step4_remedies/reading4: same_inputs.py, the program of the same inputs: before the numbers of two
levels are put side by side, it checks that the two levels were sent the same inputs, and it refuses to put them side by
side otherwise.

The card of a level (block_cards), from its block's summary.json and its result file:
  - its text set (file, md5, number) and the md5 of the trace;
  - its place in the server start (the warm-up is place 1) and its place of origin, the place it would have without
    any level run again before it in the same start: its place minus the levels run again before it. A level is run
    again when the level just before it, at the same load and of the same kind, was not judged (its client was late,
    or the freeze rule saw a freeze) and had no failed request: the rule of step 4's launcher and of search._level.
    The text set of a level must be the one of its place of origin (the set follows the place): a level whose set is
    another one, as after a level run again by step 2's and step 3's launcher, has a shifted set and is never put
    side by side with anything;
  - its load, its number of requests and the md5 of the lengths the client reports for them (input_lens and
    output_lens of the result file, in the order sent);
  - the rank of its server start in its container (1: the first start; 2 and more: a restart), and the processor's
    fingerprint of the container (cpu_fingerprint_s), written at the head of every reading;
  - its marks: run again, or played after a level run again in the same start.
Two levels have the same inputs when their trace, text set (md5), place of origin, load, number of requests and
lengths are equal (same_inputs lists what differs). The rule names the set, the place of origin and the lengths; the
trace and the load are added here because a comparison "at 9.42" on the trace of step 2 implies them.
What does not refuse but is written beside the numbers (notes): a level run again or played after one; a first start
beside restarts.

Python standard library only; nothing is written. The result files hold the model's answers (generated_texts): this
module never reads that field.
"""
import hashlib
import json

COMPARED = (("trace", "trace_md5"), ("text set", "set_md5"), ("place of origin", "origin_place"), ("load", "m"),
            ("requests", "requests"), ("lengths", "lengths_md5"))
FIRST_START_NOTE = "a first start beside restarts"  # what a first start changed on step 2's machine 1 is written
# beside the published numbers by the program of the sentences, from step 2's published files: no number here
NOT_PLACED = ("warmup", "fingerprint")  # the warm-up is never run again


class Refused(Exception):
    """Two levels that were not sent the same inputs are not put side by side."""


def lengths_md5(result):
    """The md5 of the lengths the client reports for a level's requests, in the order sent; None when a list is
    missing or the two lists differ in size."""
    a, b = result.get("input_lens"), result.get("output_lens")
    if not isinstance(a, list) or not isinstance(b, list) or len(a) != len(b) or not a:
        return None
    return hashlib.md5(json.dumps([a, b], separators=(",", ":")).encode()).hexdigest()


def run_again(before, level):
    """Whether `level` is the level `before` run again: same load, same kind, and `before` was not judged for its
    client (late, or frozen) without any failed request."""
    return (level.get("kind") not in NOT_PLACED and before.get("sec_multiplier") == level.get("sec_multiplier")
            and before.get("kind") == level.get("kind") and before.get("client_on_time") is False
            and not before.get("errors"))


def block_cards(levels, lengths, run):
    """The cards of the levels of one server start, in their order. levels: the block's summary["steps"]["levels"];
    lengths: {level name: the md5 of its lengths} (lengths_md5; a level not read has none); run: what the levels
    share: run_id, block, block_kind, start_rank, cpu_fingerprint_s, trace_md5, sets (the settings' text sets, in
    order: [{"file", "md5"}])."""
    cards, again = [], 0
    for i, lv in enumerate(levels):
        replay = i > 0 and run_again(levels[i - 1], lv)
        again += replay
        place = i + 1
        origin = place - again
        ts = lv.get("text_set") or {}
        findings = []
        number = lv.get("name", "").split("_")[1:2]
        if number != ["%02d" % place]:
            findings.append("its name does not carry its place %d in the server start" % place)
        if ts:
            sets = run["sets"]
            if not (isinstance(ts.get("place"), int) and 1 <= ts["place"] <= len(sets)
                    and sets[ts["place"] - 1]["md5"] == ts.get("md5")):
                findings.append("its text set (number %s, md5 %s) is not the settings' set of that number"
                                % (ts.get("place"), ts.get("md5")))
            if ts.get("place") != origin:
                findings.append("a shifted set: it was sent set %s, its place of origin is %d" % (ts.get("place"),
                                                                                                  origin))
        if ts and "origin_place" in lv and lv["origin_place"] != origin:  # recorded for the levels with a text set
            findings.append("its recorded place of origin, %s, is not the one read here, %d" % (lv["origin_place"],
                                                                                              origin))
        if "replay" in lv and bool(lv["replay"]) != replay:
            findings.append("it is recorded as %s, and read here as %s"
                            % (("run again" if lv["replay"] else "not run again"),
                               ("run again" if replay else "not run again")))
        cards.append({
            "run_id": run["run_id"], "block": run["block"], "block_kind": run["block_kind"], "level": lv.get("name"),
            "kind": lv.get("kind"), "role": lv.get("role"), "m": lv.get("sec_multiplier"), "place": place,
            "origin_place": origin, "run_again": replay, "after_run_again": again > 0 and not replay,
            "not_judged_then_run_again": i + 1 < len(levels) and run_again(lv, levels[i + 1]),
            "set_file": ts.get("file"), "set_md5": ts.get("md5"), "set_place": ts.get("place"),
            "set_shifted": bool(ts) and ts.get("place") != origin,
            "trace_md5": run["trace_md5"], "requests": lv.get("num_prompts"),
            "lengths_md5": lengths.get(lv.get("name")), "start_rank": run["start_rank"],
            "first_start": run["start_rank"] == 1, "cpu_fingerprint_s": run["cpu_fingerprint_s"],
            "findings": findings})
    return cards


def label(card):
    return "%s block %s %s" % (card["run_id"], card["block"], card["level"])


def unusable(card):
    """Why a level cannot be put side by side with anything (None when it can)."""
    if card["set_md5"] is None:
        return "it was sent no text set"
    if card["set_shifted"]:
        return "a shifted set: it was sent set %s, its place of origin is %d" % (card["set_place"],
                                                                               card["origin_place"])
    if card["lengths_md5"] is None or card["requests"] is None:
        return "the lengths of its requests were not read"
    if card["trace_md5"] is None:
        return "the md5 of its trace is not known"
    return None


def same_inputs(a, b):
    """What differs between the inputs of two levels: [] when they were sent the same inputs."""
    return ["%s: %s against %s" % (what, a[key], b[key]) for what, key in COMPARED if a[key] != b[key]]


def mark(card):
    """What is written beside the numbers of a level: its marks and the rank of its server start."""
    marks = []
    if card["run_again"]:
        marks.append("run again")
    if card["after_run_again"]:
        marks.append("played after a level run again in the same start")
    marks.append("first start" if card["first_start"] else "restart (start %d)" % card["start_rank"])
    return ", ".join(marks)


def side_by_side(cards):
    """Checks that every level given was sent the same inputs, so that their numbers may be put side by side.
    Refused (with everything that differs) otherwise, or when a level cannot be compared at all. Returns the notes to
    write beside the numbers: the levels run again or played after one, and a first start beside restarts."""
    cards = list(cards)
    if len(cards) < 2:
        raise Refused("side by side needs at least two levels")
    problems = ["%s: %s" % (label(c), unusable(c)) for c in cards if unusable(c)]
    first = cards[0]
    for c in cards[1:]:
        diff = same_inputs(first, c)
        if diff:
            problems.append("%s and %s: %s" % (label(first), label(c), "; ".join(diff)))
    if problems:
        raise Refused("not the same inputs, the numbers are not put side by side: " + " | ".join(problems))
    notes = ["%s: %s" % (label(c), mark(c)) for c in cards if c["run_again"] or c["after_run_again"]]
    if len({c["first_start"] for c in cards}) == 2:
        notes.append("%s (%s)" % (FIRST_START_NOTE, ", ".join(label(c) for c in cards if c["first_start"])))
    return notes
