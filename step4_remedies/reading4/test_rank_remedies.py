"""serve-ladder step4_remedies/reading4: the tests of rank_remedies.py (the candidates, the best, the winner's second
machine), on fabricated machines read by rules.py.

Usage: PYTHONDONTWRITEBYTECODE=1 python3 -I -B test_rank_remedies.py <scratch folder that does not exist> \
           [<the run folder of step 2's machine 1>]
Prints one line per check ("ok" or "FAILED") and the counts; exit code 0 when every check holds and every planted
defect is seen.

The fabricated machines (fake_runs.py) are ranked against a fabricated step 2's machine 1 that carries its numbers
(19, 20, 17, 20, 17 slow requests at 9.42). With the real folder, the same machines are fabricated again on the real
trace's md5, text sets and lengths, and ranked against the real step 2's machine 1: the results must be the same.

The cases: one notch better (a candidate by its load, the best); no effect (no candidate, no second machine); fewer
slow requests at 9.42 (a candidate by them); more slow requests (never a candidate, whatever the direction read
afterwards); a candidate with something to decide (no second machine); a wrong folder (the reference, a remedy
under another's name, another remedy's second machine); the slow requests counted per token or over either limit;
another trace or another text set (no test, or no ranking); a run played after a level run again (the test stays
five against five); a lost block (four against
five); two lost blocks (no test); a remedy stopped after its search (one run, not a candidate); F_r 9.42 with another
pair (not compared); equal F_r between two and three remedies (the less simple must show fewer slow requests, else
the simpler wins; other places: no test, the simpler wins); the winner's second machine (confirmed by its load, not
confirmed, confirmed by its slow requests at 24 of 25, not at 23, four runs at 20 of 20, not at 19); the routing (the
chunks' setup behind the router's rule kv_aware, its search from 4.76) against the chunks' machine at F_r 4.76: heavier
(the best by its load), at the same load with fewer slow requests at 4.76 (the best by the test), with as many (the
chunks stay), below (the chunks stay), and its place in the order of simplicity (after the chunks, before the mtp).

Planted defects: each one is a change of rank_remedies.py's text, loaded as a module; the checks it aims at must then
fail. Among them: the direction of a test chosen after the counts are read.
"""
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rank_remedies  # noqa: E402
import fake_runs as fr  # noqa: E402
import mw  # noqa: E402
import rules  # noqa: E402

RESULTS, QUIET = [], [False]
NAMES = ("better", "none", "fewer", "more", "replay", "fewerreplay", "lost", "lost2", "stopped", "step2pair", "heavier",
         "door", "below", "atleast", "bettermtp", "bettersplit", "tieplace", "wrongpair", "notc1", "otherworld",
         "foreignset", "better2", "better2door", "betterdoor", "doorwin", "doorwin2", "doorwin2closed", "broke",
         "exitbroke", "slowcpu", "ttft", "bettermtphigh", "bettersplithigh",
         "better2fail", "fewer2", "fewer2weak", "fewer2lost", "fewer2lostweak")
# the routing's machines (fake_runs.routing_fixtures), and the chunks' machine as it was measured (F_r 4.76)
ROUTING_NAMES = ("chunks476", "routingbetter", "routingsame", "routingequal", "routingbelow", "routingatleast",
                 "mtp476")


def check(name, ok, *details):
    RESULTS.append((name, bool(ok)))
    if not QUIET[0]:
        print("%-124s %s %s" % (name[:124], "ok" if ok else "FAILED", " ".join(str(d)[:400] for d in details)))


def refused(call, *words):
    try:
        call()
    except Exception as e:  # noqa: BLE001  (a planted defect's module has its own Refused class)
        return type(e).__name__ == "Refused" and all(w in str(e) for w in words)
    return False


def res(t, key):
    """A field of a test's result; None when there is no test or when it was not done."""
    return ((t or {}).get("result") or {}).get(key)


def safe(call):
    """The value of a call, or the text of what it raised (a check that reads it then fails)."""
    try:
        return call()
    except Exception as e:  # noqa: BLE001
        return "error: %s: %s" % (type(e).__name__, e)


def suite(c, mach, ref, world, ref_run):
    def rank(**remedies):
        try:
            return c.classify({k: mach[v] for k, v in remedies.items()}, ref, reference_run=ref_run)
        except Exception as e:  # noqa: BLE001  (a refusal where a ranking is expected fails the checks that read it)
            return {"error": "%s: %s" % (type(e).__name__, e), "remedies": {}, "candidates": None, "best": "error",
                    "ties": [], "to_decide": [], "second_machine": None, "tests": []}

    def of(r, name):
        rec = r["remedies"].get(name) or {}
        t = rec.get("test")
        return (rec.get("f_r"), rec.get("candidate"), None if not t else (t["done"], t["concludes"],
                                                                          res(t, "u_text")))

    def tag(text):
        return "%s: %s" % (world, text)

    r = rank(chunks="better", split="none", mtp="fewer")
    check(tag("one notch better, no effect, fewer slow requests: the candidates are chunks (load) and mtp (slow)"),
          r["candidates"] == ["chunks", "mtp"] and of(r, "chunks") == (7.92, "load", None)
          and of(r, "mtp") == (9.42, "slow", (True, True, "25")) and of(r, "split")
          == (9.42, None, (True, False, "12.5")), r.get("error"), of(r, "chunks"), of(r, "mtp"), of(r, "split"))
    check(tag("the best is the heaviest F_r: chunks, which gets its second machine"),
          r["best"] == "chunks" and r["second_machine"] is True and r["ties"] == [], r["best"])
    check(tag("the tests ran in the fixed direction: each remedy asked to have fewer than step 2's machine 1"),
          [(a, b) for a, b, _ in r["tests"]] == [("mtp", c.REFERENCE), ("split", c.REFERENCE)],
          [(a, b) for a, b, _ in r["tests"]])
    r = rank(split="none")
    check(tag("no effect alone: no candidate, no best, no second machine"),
          r["candidates"] == [] and r["best"] is None and r["second_machine"] is False
          and "does not conclude" in r["remedies"]["split"]["why"], r.get("error"))
    r = rank(mtp="fewer")
    check(tag("fewer slow requests at 9.42 (10, 11, 9, 12, 8 against 19, 20, 17, 20, 17): U = 25, a candidate, "
              "the best"), of(r, "mtp") == (9.42, "slow", (True, True, "25")) and r["best"] == "mtp",
          r.get("error"), of(r, "mtp"))
    check(tag("the test read the numbers of slow requests per token of the margin runs at 9.42, five against five"),
          r["remedies"].get("mtp", {}).get("test", {}).get("counts")
          == ([10, 11, 9, 12, 8], [19, 20, 17, 20, 17]))
    r = rank(mtp="more")
    check(tag("more slow requests than step 2's machine 1 (22, 23, 24, 25, 21): U = 0, never a candidate"),
          of(r, "mtp") == (9.42, None, (True, False, "0")) and r["candidates"] == [], r.get("error"), of(r, "mtp"))
    r = rank(mtp="fewerreplay")
    t = r["remedies"].get("mtp", {}).get("test") or {"notes": []}
    check(tag("a run played after a level run again counts at its place of origin: the test stays five against five, "
              "and the run is noted"), of(r, "mtp") == (9.42, "slow", (True, True, "25"))
          and t["notes"] == ["fake_fewerreplay block 1 level_04_m9p42: played after a level run again in the same "
                             "start, restart (start 2)"], r.get("error"), t["notes"])
    r = rank(mtp="otherworld")
    check(tag("a machine of another trace and other lengths: its slow requests are not put beside the reference's, "
              "the test is not done, not a candidate"), of(r, "mtp") == (9.42, None, (False, False, None))
          and "not the same inputs" in r["remedies"]["mtp"]["why"], r.get("error"), of(r, "mtp"))
    check(tag("a machine with a level of another text set is not ranked at all (its reading has a finding)"),
          refused(lambda: c.classify({"mtp": mach["foreignset"]}, ref, reference_run=ref_run), "nothing is ranked",
                  "its text set"))
    r = rank(mtp="lost")
    t = r["remedies"].get("mtp", {}).get("test")
    check(tag("a lost block: four runs against five, U = 20 of 20 at the threshold 18: a candidate, and the lost "
              "block and the blocks skipped after it are said"),
          of(r, "mtp") == (9.42, "slow", (True, True, "20")) and (res(t, "threshold"), res(t, "pairs")) == (18, 20)
          and len(r["to_decide"]) == 2 and r["to_decide"][0].startswith("mtp: block 5 (margin) is lost")
          and r["to_decide"][1].startswith("mtp: blocks 6 (exit), 7 (exit)"), r.get("error"), r["to_decide"])
    check(tag("a candidate with something to decide is the best by the rule only: no second machine before "
              "that"), (r["best"], r.get("pending"), r["second_machine"]) == ("mtp", ["mtp"], False)
          and "the best by the rule: mtp; to decide before the ranking: mtp; no second machine before "
              "that" in safe(lambda: c.describe(r)), r.get("error"), r.get("pending"), r["second_machine"])
    r = rank(chunks="broke")
    check(tag("one margin block done, the next failed twice, the rest skipped by the container: a candidate by "
              "its load on one margin run, the best by the rule, no second machine, two lines to decide"),
          of(r, "chunks") == (7.92, "load", None) and (r["best"], r.get("pending"), r["second_machine"])
          == ("chunks", ["chunks"], False) and len(r["to_decide"]) == 2, r.get("error"), r["to_decide"])
    r = rank(split="exitbroke", chunks="better")
    check(tag("a remedy whose exit blocks the container skipped by its rule does not stop the ranking of the "
              "others: the clean remedy is the best and gets its second machine"),
          (r["best"], r.get("pending"), r["second_machine"]) == ("chunks", [], True) and of(r, "split")[:2]
          == (11.2, None) and len(r["to_decide"]) == 2, r.get("error"), r["to_decide"])
    check(tag("a machine on a processor that is not fast is not ranked"),
          refused(lambda: c.classify({"chunks": mach["slowcpu"]}, ref, reference_run=ref_run), "nothing is ranked",
                  "not a fast processor"))
    check(tag("a remedy's machine given as the reference is refused: the reference is the run of step 2's "
              "machine 1"), c.REFERENCE_RUN == "step2_machine1_20261201_1"
          and refused(lambda: c.classify({"mtp": mach["fewer"]}, mach["none"], reference_run=ref_run),
                      "the reference is not step 2's machine 1", "fake_none")
          and refused(lambda: c.classify({"mtp": mach["fewer"]}, mach["none"]), "the reference is not"))
    check(tag("two machines given under each other's name are refused: the settings name the remedy"),
          refused(lambda: c.classify({"chunks": mach["bettermtp"], "mtp": mach["better"]}, ref,
                                     reference_run=ref_run), "its settings name the remedy mtp, not chunks"))
    check(tag("the split is named 'separation' by its settings, and accepted under the name split"),
          mach["none"]["remedies"] == ["separation"] and rank(split="none").get("error") is None)
    check(tag("the second machine of another remedy is refused: its settings name its first machine"),
          refused(lambda: c.confirm("split", "load", mach["bettersplit"], mach["better2"], ref),
                  "fake_better2 is not the second machine of fake_bettersplit", "fake_better")
          and refused(lambda: c.confirm("chunks", "load", mach["better"], dict(mach["better2"], first_machine=None),
                                        ref), "is not the second machine of"))
    r = rank(mtp="ttft")
    t = r["remedies"].get("mtp", {}).get("test") or {}
    check(tag("counted over either limit (the value in force), a remedy with 24 requests over 450 ms in each "
              "run has more slow requests than step 2's machine 1: U = 0, not a candidate"),
          c.SLOW_COUNT == "either_limit" and of(r, "mtp") == (9.42, None, (True, False, "0"))
          and t.get("counts") == ([34, 35, 33, 36, 32], [19, 20, 17, 20, 17]), r.get("error"), t.get("counts"))
    check(tag("over either limit, a remedy without a slow first token is judged as per token"),
          of(rank(mtp="fewer"), "mtp") == (9.42, "slow", (True, True, "25")))
    try:
        c.SLOW_COUNT = "per_token"
        r = rank(mtp="ttft")
        t = r["remedies"].get("mtp", {}).get("test") or {}
        check(tag("counted per token (the other value of the constant), the same remedy is a "
                  "candidate by its slow requests; the test shows its 24 slow first tokens beside it"),
              of(r, "mtp") == (9.42, "slow", (True, True, "25")) and t.get("first_token") == ([24] * 5, [0] * 5)
              and any("(over 40 ms per output token)" in line and "over 450 ms to the first token in the same runs: "
                      "[24, 24, 24, 24, 24] against [0, 0, 0, 0, 0]" in line for line in safe(lambda: c.describe(r))),
              r.get("error"), t.get("first_token"))
        c.SLOW_COUNT = "other"
        check(tag("another value of the constant is refused"), "SLOW_COUNT" in str(rank(mtp="ttft").get("error")))
    finally:
        c.SLOW_COUNT = "either_limit"
    r = rank(mtp="lost2")
    check(tag("two lost blocks: three runs, the test is not done, not a candidate"),
          of(r, "mtp") == (9.42, None, (False, False, None))
          and "fewer than 4 runs" in r["remedies"]["mtp"]["why"] and len(r["to_decide"]) == 2, r.get("error"),
          of(r, "mtp"))
    r = rank(chunks="stopped", split="below")
    check(tag("stopped after its search: F_r 11.2 on one run, not a candidate; nothing held: no F_r, not a "
              "candidate"), of(r, "chunks") == (11.2, None, None) and r["remedies"]["chunks"]["one_run"] is True
          and of(r, "split") == (None, None, None) and r["candidates"] == [] and r["best"] is None, r.get("error"))
    r = rank(split="step2pair")
    check(tag("step 2's pair: F_r 9.42 with the pair (7.92, 9.42), its slow requests compared: U = 6.5, not a candidate"),
          of(r, "split") == (9.42, None, (True, False, "6.5")), r.get("error"), of(r, "split"))
    r = rank(chunks="door")
    check(tag("F_r 9.42 through the pair (6.70, 7.92) and its door: its slow requests are not compared, not a "
              "candidate"), of(r, "chunks") == (9.42, None, None) and "another pair" in r["remedies"]["chunks"]["why"],
          r.get("error"))
    r = rank(chunks="heavier", mtp="bettermtp", split="atleast")
    check(tag("three candidates by their load: the heaviest F_r wins (3.36, said 'at_least', over 6.70 and 7.92)"),
          r["candidates"] == ["chunks", "mtp", "split"] and r["best"] == "split" and r["ties"] == []
          and r["remedies"]["split"]["status"] == "at_least", r.get("error"), r["best"])
    r = rank(chunks="heavier", mtp="fewer")
    check(tag("a candidate by its load is heavier than a candidate by its slow requests"), r["best"] == "chunks",
          r.get("error"))
    # equal F_r
    r = rank(chunks="better", split="bettersplit")
    t = (r["ties"] or [{}])[0]
    check(tag("equal F_r 7.92: the less simple (split: 9, 10, 8, 11, 7) has fewer slow requests than the simpler "
              "(chunks: 20, 21, 19, 22, 18), U = 25: split wins"),
          r["best"] == "split" and (t.get("fewer"), t.get("than"), t.get("concludes"), t.get("load"))
          == ("split", "chunks", True, 7.92), r.get("error"), t.get("counts"))
    r = rank(chunks="better", split="bettersplithigh")
    t = (r["ties"] or [{}])[0]
    check(tag("equal F_r: the less simple has more slow requests (23, 24, 22, 25, 21 against 20, 21, 19, 22, 18): "
              "U = 2, the simpler wins"),
          r["best"] == "chunks" and (t.get("fewer"), t.get("than"), t.get("done"), t.get("concludes"))
          == ("split", "chunks", True, False) and res(t, "u_text") == "2", r.get("error"), res(t, "u_text"))
    r = rank(chunks="better", mtp="bettermtp", split="bettersplit")
    check(tag("three at equal F_r: the simplest against the next (mtp shows fewer: U = 25), then the winner against "
              "the last (split against mtp: U = 17, not shown): mtp"),
          r["best"] == "mtp" and [(t["fewer"], t["than"], t["concludes"], res(t, "u_text"), t["winner"])
                                  for t in r["ties"]]
          == [("mtp", "chunks", True, "25", "mtp"), ("split", "mtp", False, "17", "mtp")], r.get("error"),
          [(t["fewer"], t["than"], t["winner"]) for t in r["ties"]])
    r = rank(chunks="replay", mtp="bettermtphigh", split="bettersplit")
    check(tag("three at equal F_r: the simplest keeps its place against the next (U = 12.5), then loses to the last "
              "(U = 25)"), r["best"] == "split"
          and [(t["fewer"], t["than"], t["concludes"], t["winner"]) for t in r["ties"]]
          == [("mtp", "chunks", False, "chunks"), ("split", "chunks", True, "split")], r.get("error"),
          [(t["fewer"], t["than"], res(t, "u_text")) for t in r["ties"]])
    r = rank(chunks="better", mtp="tieplace")
    t = (r["ties"] or [{}])[0]
    check(tag("equal F_r at other places (7.92 at place 3 against place 2): the test cannot be done, the simpler "
              "wins"), r["best"] == "chunks" and t.get("done") is False and "place of origin" in (t.get("why_not")
                                                                                              or ""),
          r.get("error"), t.get("why_not"))
    # the routing: the chunks' setup behind the router's rule kv_aware, against the chunks' machine (F_r 4.76)
    def tie(r):
        return [(t["fewer"], t["than"], t["done"], t["concludes"], res(t, "u_text"), t["winner"], t["load"])
                for t in r["ties"]]
    r = rank(chunks="chunks476", routing="routingbetter")
    check(tag("the routing three notches heavier than the chunks (2.83 against 4.76): both candidates by their load, "
              "the routing is the best, without a test"),
          r["candidates"] == ["chunks", "routing"] and of(r, "chunks") == (4.76, "load", None)
          and of(r, "routing") == (2.83, "load", None) and r["best"] == "routing" and r["ties"] == []
          and r["second_machine"] is True, r.get("error"), r["best"])
    r = rank(chunks="chunks476", routing="routingsame")
    check(tag("the routing at the chunks' load 4.76: the less simple (routing: 3, 4, 2, 5, 1) asked to have fewer slow "
              "requests than the simpler (chunks: 10, 13, 11, 10, 17) on their margin runs at 4.76: U = 25, the "
              "routing wins"),
          r["best"] == "routing" and tie(r) == [("routing", "chunks", True, True, "25", "routing", 4.76)]
          and (r["ties"] or [{}])[0].get("counts") == ([3, 4, 2, 5, 1], [10, 13, 11, 10, 17]), r.get("error"), tie(r))
    r = rank(chunks="chunks476", routing="routingequal")
    check(tag("the routing at the chunks' load with as many slow requests: U = 12.5, not shown: the chunks stay"),
          r["best"] == "chunks" and tie(r) == [("routing", "chunks", True, False, "12.5", "chunks", 4.76)],
          r.get("error"), tie(r))
    r = rank(chunks="chunks476", routing="routingbelow")
    check(tag("the routing below the chunks (4.76 failed at its search, 5.66 held, one run): the chunks stay the best, "
              "without a test"),
          of(r, "routing") == (5.66, "load", None) and r["remedies"].get("routing", {}).get("one_run") is True
          and r["best"] == "chunks" and r["ties"] == [], r.get("error"), of(r, "routing"))
    r = rank(chunks="chunks476", routing="routingatleast")
    check(tag("the routing held down to 2.00, the grid's heaviest load: the best, said 'at_least'"),
          r["best"] == "routing" and r["remedies"].get("routing", {}).get("status") == "at_least"
          and of(r, "routing")[0] == 2.00, r.get("error"), of(r, "routing"))
    r = rank(routing="routingsame", mtp="mtp476")
    check(tag("the routing's place in the order of simplicity: before the mtp (the mtp is asked to have fewer slow "
              "requests than the routing: U = 12.5, the routing stays)"),
          r["best"] == "routing" and tie(r) == [("mtp", "routing", True, False, "12.5", "routing", 4.76)],
          r.get("error"), tie(r))
    r = rank(chunks="chunks476", routing="routingsame", mtp="mtp476")
    check(tag("three at F_r 4.76: the routing against the chunks (U = 25: the routing), then the mtp against the "
              "routing (U = 12.5: the routing stays)"),
          r["best"] == "routing" and tie(r) == [("routing", "chunks", True, True, "25", "routing", 4.76),
                                                 ("mtp", "routing", True, False, "12.5", "routing", 4.76)],
          r.get("error"), tie(r))
    check(tag("the chunks' machine given as the routing is refused (its settings name the chunks)"),
          refused(lambda: c.classify({"routing": mach["chunks476"]}, ref, reference_run=ref_run),
                  "its settings name the remedy chunks, not routing"))
    check(tag("the routing's machine given as the chunks is refused (its settings name the routing)"),
          refused(lambda: c.classify({"chunks": mach["routingsame"]}, ref, reference_run=ref_run),
                  "its settings name the remedy routing, not chunks"))
    # the direction
    led = mw.Ledger()
    led.fix("mtp", c.REFERENCE)
    more, base = c.runs_at(mach["more"], 9.42), c.runs_at(ref, 9.42)
    check(tag("PLANTED IN THE CALL: the question asked the other way round after the counts are known is refused"),
          refused(lambda: c.slow_test(led, c.REFERENCE, "mtp", base, more), "was not fixed before the counts"))
    got = safe(lambda: c.slow_test(led, "mtp", c.REFERENCE, more, base)["concludes"])
    check(tag("the question fixed runs, and a remedy with more slow requests is not shown to have fewer"),
          got is False, got)
    # the refusals
    check(tag("a machine whose reading does not agree with its container is not ranked"),
          refused(lambda: c.classify({"split": mach["wrongpair"]}, ref, reference_run=ref_run), "does not agree",
                  "nothing is ranked"))
    check(tag("a remedy without a place in the order of simplicity is refused"),
          refused(lambda: c.classify({"patch": mach["better"]}, ref, reference_run=ref_run), "order of simplicity"))
    check(tag("another machine than step 2's machine 1 as the reference is refused"),
          refused(lambda: c.classify({"mtp": mach["fewer"]}, mach["better"]), "the reference is not"))
    r = rank(mtp="notc1")
    check(tag("a level that is not C1 and C2: four runs against five, and it is said"),
          of(r, "mtp") == (9.42, "slow", (True, True, "20")) and r["to_decide"]
          == ["mtp: block 4 level_03_m9p42 is not C1 and C2: the level does not count"], r.get("error"))
    # the winner's second machine
    def conf(name, how, first, second, ranking=None):
        try:
            return c.confirm(name, how, mach[first], mach[second], ref, ranking)
        except Exception as e:  # noqa: BLE001
            return {"error": "%s: %s" % (type(e).__name__, e), "confirmed": "error", "published": "error",
                    "second": {}, "test": None, "notes": [], "to_decide": [], "f_both": {}}

    k = conf("chunks", "load", "better", "better2")
    check(tag("the winner by its load, confirmed: the rate rule over its two machines is still 7.92"),
          (k["confirmed"], k["published"], k["f_both"].get("loads", {}).get(7.92)) == (True, 7.92, [11, 11]),
          k.get("error"), k["f_both"])
    check(tag("the second machine's five runs at the published load are kept, with their slow requests"),
          (k["second"].get("runs"), k["second"].get("over_tpot")) == (5, [19, 20, 21, 18, 22]), k["second"])
    check(tag("the second machine's first block is a first start: noted"),
          len(k["notes"]) == 1 and "first block is a first start (one run in 5" in k["notes"][0], k["notes"])
    ranking = rank(chunks="better", mtp="fewer")
    k = conf("chunks", "load", "better", "better2fail", ranking)
    check(tag("the second machine fails once at 7.92: not confirmed, the rate rule over both machines, 9.42, is published"),
          (k["confirmed"], k["published"]) == (False, 9.42), k.get("error"))
    check(tag("the second machine's five runs kept are then those at the published load, 9.42"),
          (k["second"].get("runs"), k["second"].get("over_tpot")) == (5, [14, 15, 13, 16, 12]), k["second"])
    check(tag("another candidate at least as heavy as that published load is said, for a decision"),
          k["to_decide"] == ["another candidate has an F_r at least as heavy as the published load: mtp"],
          k["to_decide"])
    k = conf("mtp", "slow", "fewer", "fewer2")
    check(tag("the winner by its slow requests: the second machine alone, 24 of 25 asked: U = 25, confirmed"),
          (k["confirmed"], k["published"]) == (True, 9.42) and res(k["test"], "threshold") == 24
          and res(k["test"], "u_text") == "25" and (k["test"] or {}).get("fewer") == "mtp, second machine",
          k.get("error"))
    k = conf("mtp", "slow", "fewer", "fewer2weak")
    check(tag("the second machine at U = 23 (enough for a candidate, not for the confirmation): not confirmed"),
          k["confirmed"] is False and res(k["test"], "u_text") == "23" and k["published"] == 9.42
          and (k.get("load_confirmed"), k.get("slow_confirmed")) == (True, False)
          and "the drop of the slow requests is not reported as a result" in safe(
              lambda: c.describe_confirmation(k)), k.get("error"))
    k = conf("mtp", "slow", "fewer", "fewer2lost")
    check(tag("a second machine of four runs: 20 of 20 asked: U = 20, confirmed, and the lost "
              "block is said"), k["confirmed"] is True and (res(k["test"], "threshold"), res(k["test"], "pairs"))
          == (20, 20) and len(k["to_decide"]) == 2 and k["second"].get("runs") == 4, k.get("error"), k["to_decide"])
    k = conf("mtp", "slow", "fewer", "fewer2lostweak")
    check(tag("a second machine of four runs at U = 19 of 20: not confirmed"),
          k["confirmed"] is False and res(k["test"], "u_text") == "19", k.get("error"))
    k = conf("mtp", "load", "fewer", "fewer2weak")
    check(tag("the same second machine for a winner by its load would be confirmed by the rate rule alone: the stricter test is "
              "the slow winner's"), k["confirmed"] is True and k["test"] is None, k.get("error"))
    k = conf("chunks", "load", "better", "better2door")
    check(tag("only the second machine sees a run fail at 9.42 (its door opens, five exit runs at 11.2): not "
              "confirmed, the rate rule gives 11.2, and the first machine's runs at the door's load are asked for"),
          (k["confirmed"], k["published"], k["f_both"].get("loads", {}).get(11.2)) == (False, 11.2, [5, 5])
          and any("need a new container" in d for d in k["to_decide"]), k.get("error"), k["to_decide"])
    k = safe(lambda: c.confirm("chunks", "load", mach["better"], mach["better2door"], ref, None, mach["betterdoor"]))
    check(tag("with the door's own container, its five exit runs join the rate rule: ten runs held at 11.2, published 11.2"),
          isinstance(k, dict) and (k["published"], k["f_both"]["loads"].get(11.2), k["door_runs"], k["to_decide"])
          == (11.2, [10, 10], 5, []) and "and the door's container" in c.describe_confirmation(k)[0], str(k)[:200])
    check(tag("a container that is not a door's (it has margin runs) is refused as the door's"),
          refused(lambda: c.confirm("chunks", "load", mach["better"], mach["better2door"], ref, None,
                                    mach["better2"]), "exit blocks only"))
    r = rank(chunks="doorwin")
    k = conf("chunks", "load", "doorwin", "doorwin2")
    check(tag("a winner at its door's load (7.92 through the pair (5.66, 6.70)): its second machine, its door opened "
              "by its settings, confirms; its five exit runs at 7.92 are kept"),
          of(r, "chunks") == (7.92, "load", None) and (k["confirmed"], k["published"], k["second"].get("runs"),
                                                       k["second"].get("over_tpot"), k["to_decide"])
          == (True, 7.92, 5, [9, 10, 11, 8, 12], []), r.get("error"), k.get("error"), k["second"])
    k = conf("chunks", "load", "doorwin", "doorwin2closed")
    check(tag("the same second machine without its door: it has no run at the published load, confirms nothing, "
              "and it is said"),
          (k["confirmed"], k["published"], k["second"].get("runs")) == (False, 7.92, 0)
          and any("no run at the published load (m = 7.92)" in d for d in k["to_decide"]), k.get("error"),
          k["to_decide"])
    check(tag("a second machine that ran another pair is refused"),
          refused(lambda: c.confirm("chunks", "load", mach["heavier"], mach["better2"], ref), "ran the pair"))
    check(tag("a first machine given as the second one is refused (it has a search)"),
          refused(lambda: c.confirm("chunks", "load", mach["better"], mach["replay"], ref), "has a search"))
    mach["same"] = dict(mach["better2"], gpus=mach["better"]["gpus"])
    k = conf("chunks", "load", "better", "same")
    check(tag("a second machine with the GPUs of the first one is said"),
          any(d.startswith("the second machine has a GPU of the first one (") for d in k["to_decide"]), k["to_decide"])
    first_ids = sorted(c.gpu_ids(mach["better"]["gpus"]))
    mach["one_card"] = dict(mach["better2"], gpus=["0, GPU-zzzz, NVIDIA B200", "1, %s, NVIDIA B200" % first_ids[0]])
    k = conf("chunks", "load", "better", "one_card")
    check(tag("a second machine with one GPU of the first one, at another index, is said too (one card "
              "in common is enough)"), "the second machine has a GPU of the first one (%s)" % first_ids[0]
          in k["to_decide"], k["to_decide"])
    mach["swapped"] = dict(mach["better2"], gpus=["%d, %s, NVIDIA B200" % (i, g)
                                                  for i, g in enumerate(reversed(first_ids))])
    k = conf("chunks", "load", "better", "swapped")
    check(tag("a second machine with the first one's GPUs in the other order is said too"),
          any(d.startswith("the second machine has a GPU of the first one (") for d in k["to_decide"]), k["to_decide"])
    k = conf("chunks", "load", "better", "better2")
    check(tag("a second machine with other GPUs: no such line"),
          len(first_ids) == 2 and not any("GPU of the first one" in d for d in k["to_decide"]), k["to_decide"])
    text = safe(lambda: c.describe(ranking) + c.describe_confirmation(
        c.confirm("chunks", "load", mach["better"], mach["better2"], ref)))
    check(tag("the ranking and the confirmation are written as text"),
          any(line.startswith("the best: chunks, which gets its second machine") for line in text)
          and any(line == "the second machine's runs at the published load: 5" for line in text), str(text)[:200])
    if not QUIET[0]:
        print("\n".join("    " + line for line in c.describe(rank(chunks="better", mtp="bettermtp", split="none"))))
        print("\n".join("    " + line for line in c.describe_confirmation(conf("mtp", "slow", "fewer", "fewer2"))))


PLANTS = [
    ("THE DIRECTION CHOSEN AFTER READING: the side with the fewer slow requests asked to have fewer",
     "        out[\"result\"] = ledger.test(fewer, than, out[\"counts\"][0], out[\"counts\"][1], purpose)",
     "        if sum(out[\"counts\"][0]) > sum(out[\"counts\"][1]):\n"
     "            fewer, than, out[\"counts\"] = than, fewer, (out[\"counts\"][1], out[\"counts\"][0])\n"
     "        out[\"result\"] = ledger.test(fewer, than, out[\"counts\"][0], out[\"counts\"][1], purpose)"),
    ("THE DIRECTION CHOSEN AFTER READING: the better of the two directions kept, outside the ledger",
     "        out[\"result\"] = ledger.test(fewer, than, out[\"counts\"][0], out[\"counts\"][1], purpose)",
     "        out[\"result\"] = max((mw.mann_whitney_exact(out[\"counts\"][0], out[\"counts\"][1], purpose),\n"
     "                             mw.mann_whitney_exact(out[\"counts\"][1], out[\"counts\"][0], purpose)),\n"
     "                            key=lambda r: r[\"u\"])"),
    ("the questions not fixed before the counts are read", "        ledger.fix(name, REFERENCE)\n", "        pass\n"),
    ("the same inputs not checked before a test",
     "        out[\"notes\"] = me.side_by_side([r[\"card\"] for r in runs_fewer + runs_than])\n", ""),
    ("a remedy at F_r 9.42 a candidate without the test", "            if t[\"concludes\"]:\n                rec["
     "\"candidate\"], rec[\"why\"] = \"slow\"", "            if True:\n                rec[\"candidate\"], rec[\"why\"]"
     " = \"slow\""),
    ("a remedy lighter than 9.42 a candidate by its load", "        elif f[\"m\"] < rules.STEP2_LOAD:",
     "        elif f[\"m\"] != rules.STEP2_LOAD:"),
    ("the pair (7.92, 9.42) not asked for the slow requests", "        elif p != STEP2_PAIR:", "        elif False:"),
    ("the best taken as the lightest F_r", "        heaviest = min(out[\"remedies\"][n][\"f_r\"] for n in out["
     "\"candidates\"])", "        heaviest = max(out[\"remedies\"][n][\"f_r\"] for n in out[\"candidates\"])"),
    ("at equal F_r the less simple wins without a test", "            t[\"winner\"] = challenger if t[\"concludes\"] "
     "else best", "            t[\"winner\"] = challenger"),
    ("at equal F_r the test asks whether the simpler has fewer",
     "            t = slow_test(ledger, challenger, best, runs_at(remedies[challenger], heaviest, OWN_START),\n"
     "                          runs_at(remedies[best], heaviest, OWN_START))",
     "            t = slow_test(ledger, best, challenger, runs_at(remedies[best], heaviest, OWN_START),\n"
     "                          runs_at(remedies[challenger], heaviest, OWN_START))"),
    ("the order of simplicity turned round", "SIMPLICITY = (\"chunks\", \"routing\", \"mtp\", \"split\")",
     "SIMPLICITY = (\"split\", \"mtp\", \"routing\", \"chunks\")"),
    ("the routing placed before the chunks in the order of simplicity",
     "SIMPLICITY = (\"chunks\", \"routing\", \"mtp\", \"split\")",
     "SIMPLICITY = (\"routing\", \"chunks\", \"mtp\", \"split\")"),
    ("the routing placed after the mtp in the order of simplicity",
     "SIMPLICITY = (\"chunks\", \"routing\", \"mtp\", \"split\")",
     "SIMPLICITY = (\"chunks\", \"mtp\", \"routing\", \"split\")"),
    ("a machine that disagrees with its container ranked", "        if machine[\"findings\"]:\n            raise "
     "Refused(\"the reading of %s (%s) does not agree", "        if False:\n            raise Refused(\"the reading "
     "of %s (%s) does not agree"),
    ("the confirmation judged at the candidate's threshold",
     "runs_at(reference, rules.STEP2_LOAD), \"confirmation\")", "runs_at(reference, rules.STEP2_LOAD), \"candidate\")"),
    ("a slow winner confirmed without the second machine's test", "        confirmed = confirmed and t[\"concludes\"]",
     "        confirmed = confirmed"),
    ("the winner confirmed whatever the rate rule over the two machines", "    confirmed = both[\"m\"] is not None and both[\"m\"]"
     " == f_w", "    confirmed = True"),
    ("the runs kept are those of both machines",
     "    mine = runs_at(second, both[\"m\"], OWN_START) if both[\"m\"] is not None else []  # at the published load",
     "    mine = (runs_at(first, both[\"m\"], OWN_START) + runs_at(second, both[\"m\"], OWN_START)) if both[\"m\"] "
     "is not None else []"),
    ("the runs kept are those at the first machine's load, not at the published one",
     "    mine = runs_at(second, both[\"m\"], OWN_START) if both[\"m\"] is not None else []  # at the published load",
     "    mine = runs_at(second, f_w, OWN_START) if f_w is not None else []"),
    ("the runs of the door's own container left out of the rate rule",
     "    both = rules.f_r(first[\"runs\"] + second[\"runs\"] + extra)",
     "    both = rules.f_r(first[\"runs\"] + second[\"runs\"])"),
    ("any container taken for the door's", "        if not door[\"runs\"] or any(r[\"role\"] != \"exit\" for r in "
     "door[\"runs\"]):", "        if False:"),
    ("the first machine's missing runs at the door's load not asked for",
     "    if door is None and (second[\"door\"] or {}).get(\"open\") and not (first[\"door\"] or {}).get(\"open\")"
     ":",
     "    if False:"),
    ("a second machine without a run at the published load said to confirm",
     "    confirmed = both[\"m\"] is not None and both[\"m\"] == f_w and bool(mine)",
     "    confirmed = both[\"m\"] is not None and both[\"m\"] == f_w"),
    ("a second machine without a run at the published load not said", "    if both[\"m\"] is not None and not mine:",
     "    if False:"),
    ("a candidate with something to decide gets its second machine",
     "best is not None and not out[\"pending\"]", "best is not None"),
    ("any folder taken for the reference", "    if reference[\"run_id\"] != reference_run:", "    if False:"),
    ("the two machines' lines of GPUs compared whole: one GPU in common, or the same in another order, not said",
     "    common = sorted(gpu_ids(second[\"gpus\"]) & gpu_ids(first[\"gpus\"]))",
     "    common = [\"both\"] if second[\"gpus\"] and second[\"gpus\"] == first[\"gpus\"] else []"),
    ("a machine of another remedy taken under a name", "    if machine[\"remedies\"] != [want]:", "    if False:"),
    ("any second machine taken for the winner's",
     "    if second[\"first_machine\"] != first[\"run_id\"]:", "    if False:"),
    ("the count over either limit read as the count per token", "\"either_limit\": (\"over_either\", ",
     "\"either_limit\": (\"over_tpot\", "),
    ("the requests over 450 ms not shown beside the test",
     "\"first_token\": ([r[\"over_ttft\"] for r in runs_fewer], [r[\"over_ttft\"] for r in runs_than])}",
     "\"first_token\": ([], [])}"),
    ("the rate rule of the winner read on the second machine alone",
     "    both = rules.f_r(first[\"runs\"] + second[\"runs\"] + extra)",
     "    both = rules.f_r(second[\"runs\"] + extra)"),
    ("what must be decided by hand not carried beside the ranking",
     "        out[\"to_decide\"] += [\"%s: %s\" % (name, d) for d in machine[\"decisions\"]]\n", ""),
]


def mutated(old, new):
    path = os.path.join(HERE, "rank_remedies.py")
    with open(path, encoding="utf-8") as f:
        src = f.read()
    assert src.count(old) == 1, "the planted defect's place is found %d times: %r" % (src.count(old), old[:70])
    mod = types.ModuleType("rank_remedies_planted")
    mod.__file__ = path
    exec(compile(src.replace(old, new), path, "exec"), mod.__dict__)
    return mod


def main(argv):
    if len(argv) not in (1, 2) or os.path.lexists(argv[0]):
        print("usage: python3 -I -B test_rank_remedies.py <scratch folder that does not exist> [<step 2's machine 1>]")
        return 2
    with open(os.path.join(HERE, "rank_remedies.py"), encoding="utf-8") as f:
        src = f.read()
    lost = [label for label, old, _ in PLANTS if src.count(old) != 1]
    if lost:  # said before anything runs: a place that is not found would crash, and a crash counts as a defect seen
        print("planted defects whose place is not found once in rank_remedies.py: %s" % "; ".join(lost))
        return 2
    os.makedirs(argv[0])
    worlds = []
    world = fr.fake_world()
    fx = fr.fixtures(os.path.join(argv[0], "fake"), world)
    fx.update(fr.routing_fixtures(os.path.join(argv[0], "fake_routing"), world))
    worlds.append(("fabricated reference", "fake_step2_machine1",
                   {n: rules.read_machine(fx[n]) for n in NAMES + ROUTING_NAMES}, rules.read_machine(fx["reference"])))
    if len(argv) == 2:
        world = fr.real_world(argv[1])
        fx = fr.fixtures(os.path.join(argv[0], "real"), world)
        fx.update(fr.routing_fixtures(os.path.join(argv[0], "real_routing"), world))
        worlds.append(("REAL step 2's machine 1", rank_remedies.REFERENCE_RUN,
                       {n: rules.read_machine(fx[n]) for n in NAMES + ROUTING_NAMES},
                       rules.read_machine(argv[1])))
    for world, ref_run, mach, ref in worlds:
        suite(rank_remedies, mach, ref, world, ref_run)
    if len(argv) == 1:
        check("REAL step 2's machine 1: skipped, its run folder was not given", True)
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
            for world, ref_run, mach, ref in worlds:
                suite(planted, mach, ref, world, ref_run)
            seen = [name for name, ok in RESULTS if not ok and name in held]
        except Exception as e:  # noqa: BLE001  (a crash also shows the defect)
            seen = ["crash: %s: %s" % (type(e).__name__, e)]
        QUIET[0] = False
        print("%s planted defect: %s%s" % ("seen  " if seen else "MISSED", label,
                                           " (%d checks fail, first: %s)" % (len(seen), seen[0][:110]) if seen
                                           else ""))
        if not seen:
            missed.append(label)
    print("\nplanted defects: %d, seen: %d, missed: %d" % (len(PLANTS), len(PLANTS) - len(missed), len(missed)))
    return 0 if not failed and not missed else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
