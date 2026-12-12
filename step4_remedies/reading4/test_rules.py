"""serve-ladder step4_remedies/reading4: the tests of rules.py (the rate rule for any loads, the search's walk, the margin
pair, the stop after the search, the exit door, and the reading of a run folder against what its container decided).

Usage: PYTHONDONTWRITEBYTECODE=1 python3 -I -B test_rules.py <scratch folder that does not exist> \
           [<the run folder of step 2's machine 1>]
Prints one line per check ("ok" or "FAILED") and the counts; exit code 0 when every check holds and every planted
defect is seen.

1. The rules on plain data: the rate rule (against step 2's own rule, summarize_cost.published, where both apply), the walk, the
   pair, the door.
2. Fabricated machines (fake_runs.py, written in the scratch folder): one notch better, no effect, levels run again,
   a lost block and the blocks the launcher then skips, a block run again (two frozen levels; a server that died), a
   processor that is not fast, a remedy stopped after its search, step 2's pair, a heavier pair, an open door, nothing
   held, nothing failed, one small machine per guard of the reading; then what the reading must see: another pair
   than the rule's, a door left closed, a machine that went on
   after a search that stops it, levels of the inquiry block recorded as margin runs, a level of role inquiry in a
   margin block, a level sent another text set, a level that is not C1 and C2, a missing check report, a recorded
   verdict that is not the rule's; behind the router's rule kv_aware, a level where the control K fails.
3. With the real folder: step 2's machine 1 gives F = 9.42 and its known numbers of slow requests (19, 20, 17, 20,
   17 at 9.42; 27, 19, 20, 24, 26 at 7.92), and the reading agrees with its container.

Planted defects: each one is a change of rules.py's text, loaded as a module; the checks it aims at must then fail.
"""
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fake_runs as fr  # noqa: E402
import rules  # noqa: E402

RESULTS, QUIET = [], [False]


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


def runs_of(*loads, role="margin"):
    """Plain runs: each argument is (m, [verdicts]) or (m, [verdicts], role)."""
    out = []
    for entry in loads:
        out += [{"m": entry[0], "holds": h, "role": entry[2] if len(entry) > 2 else role} for h in entry[1]]
    return out


def published(runs, loads):
    """Step 2's own rule on the same runs (summarize_cost.published, which reads the margin's three loads only)."""
    machines = [{"k": 1, "kind": "machine1", "broke_twice": False, "loads": loads,
                 "passes": [dict(r, traffic="texts") for r in runs]}]
    return rules.sc.published(machines)[0]


T, F = True, False
STEP2_LOADS = {"L": 7.92, "H": 5.66, "Lp": 9.42, "Lpp": 11.2}


def plain(r):
    # the loads
    check("the next lighter load follows the grid, then x 1.19 past 13.3 (15.8, 18.8)",
          [r.lighter(m) for m in (3.36, 5.66, 6.70, 7.92, 9.42, 11.2, 13.3, 15.8)]
          == [4.00, 6.70, 7.92, 9.42, 11.2, 13.3, 15.8, 18.8])
    check("a load that is not on the grid has no next lighter load: refused", refused(lambda: r.lighter(8.0),
                                                                                    "not a load of the grid"))
    check("the next heavier load follows the grid and ends at 2.00",
          [r.heavier(m) for m in (13.3, 9.42, 7.92, 6.70, 3.36, 2.38, 2.00)] == [11.2, 7.92, 6.70, 5.66, 2.83, 2.00,
                                                                                None])
    # the rate rule
    m1 = runs_of((5.66, [F], "search"), (4.76, [F], "search"), (7.92, [T], "search"), (7.92, [F, T, T, T, F]),
                 (9.42, [T] * 5))
    got = r.f_r(m1)
    check("the rate rule on the runs of step 2's machine 1: 9.42, the lightest load that failed is 7.92",
          (got["m"], got["status"], got["lightest_failed"]) == (9.42, "ok", 7.92), got)
    check("the rate rule gives what step 2's rule gives on these runs (summarize_cost.published)",
          published(m1, STEP2_LOADS) == got["m"], published(m1, STEP2_LOADS))
    better = runs_of((6.70, [F], "search"), (7.92, [T], "search"), (7.92, [T] * 5), (9.42, [T] * 5))
    check("a load held in all its runs, lighter than every failed load, heavier than the others: 7.92",
          r.f_r(better)["m"] == 7.92 and published(better, dict(STEP2_LOADS, H=6.70)) == 7.92, r.f_r(better))
    door = runs_of((7.92, [T], "search"), (6.70, [F], "search"), (7.92, [T] * 5), (9.42, [T, T, F, T, T]),
                   (11.2, [T] * 5, "exit"))
    check("a run failed at 9.42, five exit runs held at 11.2: 11.2, as step 2's rule",
          r.f_r(door)["m"] == 11.2 and published(door, dict(STEP2_LOADS, H=6.70)) == 11.2, r.f_r(door))
    any_loads = runs_of((5.66, [F], "search"), (6.70, [T], "search"), (6.70, [T] * 5), (7.92, [T] * 6))
    check("any loads, not only the three of a margin: 6.70 held in all its runs, 5.66 failed",
          r.f_r(any_loads)["m"] == 6.70, r.f_r(any_loads))
    masked = runs_of((5.66, [F], "search"), (6.70, [T] * 6), (7.92, [T, T, F, T, T, T]), (9.42, [T] * 5))
    check("a heavier load held in all its runs does not count when a lighter load failed once: 9.42, not 6.70",
          r.f_r(masked)["m"] == 9.42 and r.f_r(masked)["lightest_failed"] == 7.92, r.f_r(masked))
    check("one failed run among six at a load is enough to leave it out",
          r.f_r(runs_of((7.92, [T, T, T, T, T, F]), (9.42, [T])))["m"] == 9.42)
    none_failed = r.f_r(runs_of((7.92, [T] * 5), (6.70, [T] * 5)))
    check("no load failed: the heaviest load held, said 'at_least'",
          (none_failed["m"], none_failed["status"], none_failed["lightest_failed"]) == (6.70, "at_least", None),
          none_failed)
    nothing = r.f_r(runs_of((7.92, [F]), (9.42, [T, F]), (6.70, [T] * 5)))
    check("no load held in all its runs lighter than every failed load: none",
          (nothing["m"], nothing["status"], nothing["lightest_failed"]) == (None, "none", 9.42), nothing)
    check("no run at all: none", r.f_r([])["m"] is None and r.f_r([])["status"] == "none")
    check("the runs held per load are written", r.f_r(m1)["loads"] == {4.76: [1, 0], 5.66: [1, 0], 7.92: [6, 4],
                                                                         9.42: [5, 5]}, r.f_r(m1)["loads"])
    for role in ("inquiry", "warmup", "gap", "fixed", None):
        check("a level of role %s given to the rate rule is seen: refused" % role,
              refused(lambda role=role: r.f_r(m1 + [{"m": 9.42, "holds": False, "role": role}]), "the rate rule reads the runs"))
    check("a run without a verdict given to the rate rule is refused",
          refused(lambda: r.f_r(m1 + [{"m": 9.42, "holds": None, "role": "margin"}]), "judged runs only"))
    # the walk of the search
    def w(*levels):
        out = r.walk(list(levels))
        return out["L_r"], out["status"], len(out["findings"])
    check("the search: 7.92 held, 6.70 failed: L_r 7.92", w((7.92, T), (6.70, F)) == (7.92, "ok", 0))
    check("the search: 7.92 failed, 9.42 held: L_r 9.42", w((7.92, F), (9.42, T)) == (9.42, "ok", 0))
    check("the search: 7.92 and 9.42 failed, 11.2 held: L_r 11.2",
          w((7.92, F), (9.42, F), (11.2, T)) == (11.2, "ok", 0))
    check("the search: nothing held up to 13.3: 'below'",
          w((7.92, F), (9.42, F), (11.2, F), (13.3, F)) == (None, "below", 0))
    check("the search: six long levels held down to 3.36: 'at_least'",
          w((7.92, T), (6.70, T), (5.66, T), (4.76, T), (4.00, T), (3.36, T)) == (3.36, "at_least", 0))
    check("the search: held down to 4.76, failed at 4.00: L_r 4.76",
          w((7.92, T), (6.70, T), (5.66, T), (4.76, T), (4.00, F)) == (4.76, "ok", 0))
    early = r.walk([(7.92, T)])
    check("a search that stops after 7.92 held is seen: unfinished, the search's rule runs 6.70 next",
          (early["status"], early["expected_next"], len(early["findings"])) == ("unfinished", 6.70, 1), early)
    check("a search without any counted level is seen", w() == (None, "unfinished", 1))
    check("a search that does not start at 7.92 is seen", w((9.42, T), (7.92, F))[2] >= 1)
    check("a search that skips a load of the grid is seen", w((7.92, T), (5.66, F))[2] == 1)
    check("a level after the end of the search is seen", w((7.92, T), (6.70, F), (5.66, F))[2] == 1)
    check("a search that goes lighter after a hold is seen", w((7.92, T), (9.42, T))[2] >= 1)
    # the pair and the stop after the search
    def p(l_r):
        out = r.pair(l_r)
        return None if out is None else (out["first"], out["second"], out["door"])
    check("L_r 7.92: the pair (7.92, 9.42), the door at 11.2", p(7.92) == (7.92, 9.42, 11.2))
    check("L_r 9.42: the pair of step 2's machine 1 too", p(9.42) == (7.92, 9.42, 11.2))
    check("L_r heavier than 7.92: (L_r, the next lighter load), the door one more",
          [p(m) for m in (6.70, 5.66, 4.76, 4.00, 3.36)]
          == [(6.70, 7.92, 9.42), (5.66, 6.70, 7.92), (4.76, 5.66, 6.70), (4.00, 4.76, 5.66), (3.36, 4.00, 4.76)])
    check("L_r lighter than 9.42, or nothing held: no pair, the machine stops after its search",
          p(11.2) is None and p(13.3) is None and p(None) is None)
    # the door
    check("the door opens when a margin run failed at the pair's second load",
          r.door_open(runs_of((7.92, [T, F]), (9.42, [T, F])), 9.42) is True)
    check("a margin run failed at the pair's first load does not open the door",
          r.door_open(runs_of((7.92, [T, F]), (9.42, [T, T])), 9.42) is False)
    check("a search run failed at the pair's second load opens the door",
          r.door_open(runs_of((9.42, [F], "search")), 9.42) is True)
    check("the door looks at the roles search and margin only: not at an exit or an inquiry level",
          r.door_open(runs_of((9.42, [F], "exit"), (9.42, [F], "inquiry")), 9.42) is False)


def over(machine, m, role="margin"):
    return [x["over_tpot"] for x in machine["runs"] if x["m"] == m and x["role"] == role]


def summary(machine):
    p, f = machine["pair"], machine["f_r"]
    return (f["m"], f["status"], None if p is None else (p["first"], p["second"], p["door"]),
            None if machine["door"] is None else machine["door"]["open"], machine["agrees"], len(machine["decisions"]))


def fabricated(r, fx):
    mach = {}

    def read(name, **kw):
        if name not in mach:
            mach[name] = r.read_machine(fx[name], **kw)
        return mach[name]

    step2 = (7.92, 9.42, 11.2)
    check("fabricated reference (step 2's machine 1): F 9.42, the pair read in state.json, the door closed, agrees",
          summary(read("reference")) == (9.42, "ok", step2, False, True, 0), summary(read("reference")))
    check("fabricated reference: its numbers of slow requests are step 2's machine 1's",
          over(read("reference"), 9.42) == [19, 20, 17, 20, 17] and over(read("reference"), 7.92)
          == [27, 19, 20, 24, 26] and over(read("reference"), 7.92, "search") == [21])
    b = read("better")
    check("one notch better: F_r 7.92 (6.70 failed at the search), the pair (7.92, 9.42), agrees",
          summary(b) == (7.92, "ok", step2, False, True, 0) and b["search"]["L_r"] == 7.92, summary(b))
    inq = [lv for lv in b["levels"] if lv["block_kind"] == "inquiry" and lv["kind"] == "long"]
    check("one notch better: its inquiry block is read (7.92 held, 9.42 failed) and is in no run of the rate rule",
          [(lv["m"], lv["holds"], lv["why_not"]) for lv in inq]
          == [(7.92, True, "a block of kind inquiry is not read by the rate rule"),
              (9.42, False, "a block of kind inquiry is not read by the rate rule")]
          and len(b["runs"]) == 12 and all(x["block_kind"] != "inquiry" for x in b["runs"]), len(b["runs"]))
    check("one notch better: the inquiry level failed at 9.42 does not open the door", b["door"]["open"] is False)
    n = read("none")
    check("no effect: F_r 9.42, as step 2's machine 1, with its numbers of slow requests",
          summary(n) == (9.42, "ok", step2, False, True, 0) and over(n, 9.42) == [19, 20, 17, 20, 17], summary(n))
    rp = read("replay")
    late = [(lv["block"], lv["name"], lv["why_not"]) for lv in rp["levels"] if lv["kind"] == "long"
            and lv["holds"] is None]
    check("levels run again: the frozen level and the late level are not runs, their second attempt is",
          late == [(0, "level_02_m7p92", "not judged (freeze)"), (1, "level_02_m7p92", "not judged (late client)")]
          and over(rp, 7.92, "search") == [19] and over(rp, 7.92) == [21, 20, 19, 22, 18]
          and len(rp["runs"]) == 12, late, over(rp, 7.92))
    check("levels run again: F_r 7.92, the reading agrees, nothing to decide",
          summary(rp) == (7.92, "ok", step2, False, True, 0), summary(rp))
    cards = {(lv["block"], lv["name"]): lv["card"] for lv in rp["levels"]}
    c3, c4 = cards[(1, "level_03_m7p92")], cards[(1, "level_04_m9p42")]
    check("levels run again: the second attempt keeps place of origin 2 and set 2, the next level place 3 and set 3",
          (c3["origin_place"], c3["set_place"], c3["run_again"], c4["origin_place"], c4["set_place"],
           c4["after_run_again"]) == (2, 2, True, 3, 3, True), c3["origin_place"], c4["origin_place"])
    fz = read("frozen2")
    check("two frozen levels on a machine: each is run again and does not count; it is said before the ranking",
          summary(fz) == (7.92, "ok", step2, False, True, 1) and fz["decisions"]
          == ["2 frozen levels on this machine (block 0 level_02_m7p92, block 3 level_02_m7p92): said before the "
              "ranking"] and len(fz["runs"]) == 12, summary(fz), fz["decisions"])
    check("a stop of the engine alone is not a freeze: the level counts, and it is written",
          fz["notes"] == ["block 4 level_03_m9p42: a stop of the engine alone (the level counts)"]
          and over(fz, 9.42) == [12, 13, 11, 14, 10], fz["notes"])
    gd = read("guard")
    check("the split's guard: the level that broke it is not a run, the level run again is; nothing to decide",
          [(lv["block"], lv["name"], lv["why_not"]) for lv in gd["levels"] if lv["kind"] == "long"
           and lv["holds"] is None] == [(2, "level_02_m7p92", "not judged (guard)")]
          and summary(gd) == (9.42, "ok", step2, False, True, 0) and over(gd, 7.92) == [27, 19, 20, 24, 26],
          summary(gd))
    lo = read("lost")
    skipped = "blocks %s were skipped by the container (its setup broke twice on this machine)"
    check("a lost block, as the launcher writes it (the last margin block failed twice, the exit blocks skipped): four "
          "runs at each load, F_r 9.42, the lost block and the skipped blocks to decide",
          summary(lo) == (9.42, "ok", step2, False, True, 2) and over(lo, 9.42) == [10, 11, 9, 12]
          and lo["decisions"] == ["block 5 (margin) is lost (failed twice: a server or the router died): its runs are "
                                  "missing", skipped % "6 (exit), 7 (exit), 8 (exit), 9 (exit), 10 (exit)"],
          summary(lo), lo["decisions"])
    check("a lost block: its two attempts count two starts",
          [x["start_rank"] for x in lo["blocks"][:6]] == [1, 2, 3, 4, 5, 7], [x["start_rank"] for x in lo["blocks"]])
    bk = read("broke")
    check("a margin block failed twice, every later block of its setup skipped by the container: the reading "
          "agrees, one margin run per load, and the skipped blocks are said, for a decision",
          summary(bk) == (7.92, "ok", step2, False, True, 2) and len(over(bk, 7.92)) == 1
          and bk["decisions"][1] == skipped % ("3 (margin), 4 (margin), 5 (margin), 6 (exit), 7 (exit), 8 (exit), "
                                               "9 (exit), 10 (exit)"), summary(bk), bk["decisions"])
    eb, mb = read("exitbroke"), read("marginbroke")
    check("the door open and an exit block failed twice, the next ones skipped by the container's rule: a "
          "decision, not a disagreement",
          eb["agrees"] is True and eb["door"]["open"] is True and len(eb["decisions"]) == 2
          and eb["decisions"][1] == skipped % "8 (exit), 9 (exit), 10 (exit)", eb["findings"], eb["decisions"])
    check("a run failed at 9.42 then a margin block failed twice: the door is written open, its blocks are "
          "skipped by the container's rule: a decision, not a disagreement",
          mb["agrees"] is True and mb["door"]["open"] is True and len(mb["decisions"]) == 2, mb["findings"],
          mb["decisions"])
    rf = read("refrozen")
    aside = "block_03_nvidia-nvfp4-2x1-chunk1024.failed-20261207-090000"
    check("a block that failed once on two frozen levels and was run again: said, for a decision, and its two "
          "frozen levels are counted in the folder set aside",
          rf["agrees"] is True and rf["decisions"]
          == ["block 3 failed once and was run again (a level was not judged twice in a row at m = 7.92 (freeze))",
              "2 frozen levels on this machine (%s level_02_m7p92, %s level_03_m7p92): said before the "
              "ranking" % (aside, aside)], rf["decisions"])
    rt = read("retried")
    check("a block run again because a server died: a note, not a decision; it counts two starts",
          rt["decisions"] == [] and rt["notes"] == ["block 2 failed once and was run again (a server or the router "
                                                    "died)"]
          and [x["start_rank"] for x in rt["blocks"][:6]] == [1, 2, 4, 5, 6, 7] and rt["agrees"] is True,
          rt["notes"], [x["start_rank"] for x in rt["blocks"][:6]])
    sc_, nc_ = read("slowcpu"), read("nocpu")
    check("a processor that is not fast (0.24 s), or no fingerprint at all: a finding",
          sc_["agrees"] is False and sc_["findings"] == ["cpu_fingerprint_s 0.24: not a fast processor (fast below "
                                                        "0.20)"]
          and nc_["findings"] == ["cpu_fingerprint_s None: not a fast processor (fast below 0.20)"],
          sc_["findings"], nc_["findings"])
    tf = read("ttft")
    check("the requests over either limit are counted once each (24 over 450 ms and 8 to 12 over 40 ms per "
          "token, other requests: 32 to 36); without a slow first token it is the count per token",
          [x["over_either"] for x in tf["runs"] if x["m"] == 9.42 and x["role"] == "margin"] == [34, 35, 33, 36, 32]
          and all(x["over_either"] == x["over_tpot"] for x in read("none")["runs"]),
          [x["over_either"] for x in tf["runs"] if x["m"] == 9.42])
    # one fabricated case per guard of the reading
    check("other limits than 450 ms and 40 ms in the settings: refused",
          refused(lambda: r.read_machine(fx["gslo"]), "the SLO of its settings"))
    check("a container started again by Modal: a decision",
          read("gtwice")["decisions"] == ["started again by Modal (2 containers)"], read("gtwice")["decisions"])
    check("a container that did not end: a decision",
          read("gnotended")["decisions"] == ["its container did not end: only its finished blocks are read"],
          read("gnotended")["decisions"])
    check("the container wrote another L_r than its levels give: a finding",
          read("glr")["findings"] == ["block 0: the container wrote L_r 13.3 (ok), the levels give L_r 11.2 (ok)"],
          read("glr")["findings"])
    check("state.json's record of the search is not the block's: a finding",
          read("gstatesearch")["findings"] == ["state.json's search4 is not block 0's"],
          read("gstatesearch")["findings"])
    check("state.json's long levels are not the block's: a finding",
          read("gstatelevels")["findings"] == ["block 0: state.json's long levels are not its summary's"],
          read("gstatelevels")["findings"])
    check("two search blocks: a finding",
          read("gtwosearches")["findings"] == ["more than one search block: [0, 1]"], read("gtwosearches")["findings"])
    check("a block of an unknown kind: refused", refused(lambda: r.read_machine(fx["gkind"]), "unknown kind"))
    check("a block neither finished, nor failed twice, nor cut, nor skipped at the end: a finding",
          "block 1 is neither finished, nor failed twice, nor cut, nor skipped" in read("gmissing")["findings"],
          read("gmissing")["findings"])
    check("exit blocks run although the door is closed: a finding",
          read("gexits")["findings"] == ["the exit door is closed, yet exit blocks were not skipped: [6, 7, 8, 9, 10]"],
          read("gexits")["findings"])
    st = read("stopped")
    check("stopped after its search: L_r 11.2, no pair, F_r 11.2 on its search alone, the blocks skipped, agrees",
          summary(st) == (11.2, "ok", None, None, True, 0) and st["search"]["L_r"] == 11.2
          and len(st["runs"]) == 3 and all(x["role"] == "search" for x in st["runs"]), summary(st))
    check("step 2's pair: 7.92 failed at the search, 9.42 held: the pair (7.92, 9.42), F_r 9.42",
          summary(read("step2pair")) == (9.42, "ok", step2, False, True, 0), summary(read("step2pair")))
    check("two notches better: the pair (6.70, 7.92), the door at 9.42 closed, F_r 6.70",
          summary(read("heavier")) == (6.70, "ok", (6.70, 7.92, 9.42), False, True, 0), summary(read("heavier")))
    d = read("door")
    check("a margin run failed at 7.92 of the pair (6.70, 7.92): the door open, five exit runs at 9.42, F_r 9.42",
          summary(d) == (9.42, "ok", (6.70, 7.92, 9.42), True, True, 0) and over(d, 9.42, "exit")
          == [10, 11, 12, 9, 13], summary(d))
    check("nothing held up to 13.3: 'below', no pair, no F_r",
          summary(read("below")) == (None, "none", None, None, True, 0)
          and read("below")["search"]["status"] == "below", summary(read("below")))
    check("nothing failed in six long levels: 'at_least', the pair (3.36, 4.00), the door at 4.76",
          summary(read("atleast")) == (3.36, "at_least", (3.36, 4.00, 4.76), False, True, 0)
          and read("atleast")["search"]["status"] == "at_least", summary(read("atleast")))
    # what the reading must see
    wp = read("wrongpair")
    check("another pair than the rule gives is seen: the reading does not agree, and says the pair the levels give",
          wp["agrees"] is False and wp["pair"] == {"first": 7.92, "second": 9.42, "door": 11.2}
          and any("the margin loads the machine ran with" in x for x in wp["findings"])
          and any("the container wrote the pair" in x for x in wp["findings"])
          and any("its judged levels (load, place of origin)" in x for x in wp["findings"]), wp["findings"][:2])
    wd = read("wrongdoor")
    check("a door left closed after a run failed at 9.42 is seen",
          wd["agrees"] is False and wd["door"]["open"] is True
          and any("the container wrote the exit door closed" in x for x in wd["findings"])
          and any("exit blocks were skipped" in x for x in wd["findings"]), wd["findings"])
    ns = read("nostop")
    check("a machine that went on after a search that stops it is seen",
          ns["agrees"] is False and ns["pair"] is None
          and any("went on after its search" in x for x in ns["findings"])
          and any("margin or exit blocks were not skipped" in x for x in ns["findings"]), ns["findings"])
    ir = read("inquiryrole")
    check("levels of the inquiry block recorded as margin runs are seen, and stay out of the rate rule: F_r 7.92, door closed",
          ir["agrees"] is False and ir["f_r"]["m"] == 7.92 and ir["door"]["open"] is False and len(ir["runs"]) == 12
          and sum("a long level of role margin in a block of kind inquiry" in x for x in ir["findings"]) == 2,
          ir["f_r"]["m"], ir["findings"])
    rm = read("roleinmargin")
    check("a level of role inquiry inside a margin block is seen, and stays out of the rate rule: F_r 7.92",
          rm["agrees"] is False and rm["f_r"]["m"] == 7.92 and len(rm["runs"]) == 12
          and any("a long level of role inquiry in a block of kind margin" in x for x in rm["findings"]),
          rm["f_r"]["m"], rm["findings"])
    os_ = read("otherset")
    check("a level sent another text set than the one of its place is seen",
          os_["agrees"] is False and any("a shifted set: it was sent set 5, its place of origin is 3" in x
                                         for x in os_["findings"]), os_["findings"])
    nc = read("notc1")
    check("a level that is not C1 and C2 does not count, and it is left to a decision: four runs at 9.42, one decision",
          over(nc, 9.42) == [10, 11, 9, 8] and len(nc["decisions"]) == 1 and nc["agrees"] is True
          and "is not C1 and C2" in nc["decisions"][0], over(nc, 9.42), nc["decisions"])
    ns_ = read("notc1search")
    check("a search level that is not C1 and C2: the walk is read as the container walked it (agrees), the rate rule leaves the "
          "level out (7.92, said 'at_least'), and it is left to a decision",
          summary(ns_) == (7.92, "at_least", step2, False, True, 1) and ns_["search"]["L_r"] == 7.92
          and ns_["search"]["status"] == "ok", summary(ns_), ns_["findings"])
    nd = read("notc1door")
    check("the margin run that opened the door is not C2: the door is read open as the container opened it (agrees), "
          "the rate rule leaves the run out (6.70), and it is left to a decision",
          summary(nd) == (6.70, "ok", (6.70, 7.92, 9.42), True, True, 1), summary(nd), nd["findings"])
    check("a finished block without its check report is refused",
          refused(lambda: r.read_machine(fx["noreport"]), "check_report.json is missing"))
    nr = r.read_machine(fx["noreport"], need_reports=False)
    check("without the reports asked, the same machine is read", summary(nr) == (9.42, "ok", step2, False, True, 0))
    check("a recorded verdict that is not the one the result file gives is refused",
          refused(lambda: r.read_machine(fx["badverdict"]), "its recorded verdict is not the one the holding rule"))
    rc = read("recorded")
    check("a recorded number of slow requests that is not the result file's is written as a note; the count made "
          "here is the one read", len(rc["notes"]) == 1 and rc["notes"][0].startswith(
              "block 1 level_03_m9p42: the container recorded {'completed': 4000, 'over_ttft': 0, 'over_tpot': 18}, "
              "the count made here gives {'completed': 4000, 'over_ttft': 0, 'over_tpot': 19}")
          and over(rc, 9.42) == [19, 20, 17, 20, 17] and rc["agrees"] is True, rc["notes"])
    check("no note on a machine whose recorded counts are the result files'", read("none")["notes"] == [])
    rr = read("rerun")
    check("a search of step 2 whose 7.92 failed then held: its last attempt is the run, F 7.92",
          rr["f_r"]["m"] == 7.92 and over(rr, 7.92, "search") == [20] and len(rr["runs"]) == 3, rr["f_r"])
    s2 = read("better2")
    check("a second machine (margin blocks only): the pair read in its settings, its first block a first start",
          summary(s2) == (7.92, "at_least", step2, False, True, 0)
          and [x["start_rank"] for x in s2["blocks"][:5]] == [1, 2, 3, 4, 5], summary(s2))
    lines = r.describe(b)
    check("the reading's text starts with the processor's fingerprint and ends with its agreement",
          lines[0] == "fake_better: cpu_fingerprint_s 0.16"
          and lines[-1] == "the reading agrees with what the container decided", lines[0])
    check("the reading's text marks a level run again and the level played after it",
          any("| run again, restart (start 2) |" in x for x in r.describe(rp))
          and any("| played after a level run again in the same start, restart (start 2) |" in x
                  for x in r.describe(rp)))


def routing(r, fx):
    """The machines whose settings name their search's loads (the routing: its search from 4.76, its floor at 4.76)."""
    def w(*levels):
        out = r.walk(list(levels), 4.76)
        return out["L_r"], out["status"], len(out["findings"])
    check("routing, the search from 4.76: held down to 2.83, 2.38 failed: L_r 2.83",
          w((4.76, T), (4.00, T), (3.36, T), (2.83, T), (2.38, F)) == (2.83, "ok", 0))
    check("routing, the search from 4.76: six long levels held down to 2.00: 'at_least'",
          w((4.76, T), (4.00, T), (3.36, T), (2.83, T), (2.38, T), (2.00, T)) == (2.00, "at_least", 0))
    check("routing, the search from 4.76: 4.76 failed, 5.66 held: L_r 5.66", w((4.76, F), (5.66, T)) == (5.66, "ok", 0))
    check("routing, the search from 4.76: nothing held within six levels, up to 11.2: 'below'",
          w((4.76, F), (5.66, F), (6.70, F), (7.92, F), (9.42, F), (11.2, F)) == (None, "below", 0))
    check("routing: a search from 4.76 read as a search from 7.92 is seen",
          len(r.walk([(4.76, T), (4.00, F)])["findings"]) >= 1 and w((7.92, T), (6.70, F))[2] >= 1)

    def p(l_r):
        out = r.pair(l_r, 4.76)
        return None if out is None else (out["first"], out["second"], out["door"])
    check("routing, the floor at 4.76: no pair for an L_r lighter than 4.76; (4.76, 5.66) and the door at 6.70; "
          "(2.00, 2.38) and the door at 2.83",
          [p(m) for m in (None, 9.42, 5.66, 4.76, 4.00, 2.38, 2.00)]
          == [None, None, None, (4.76, 5.66, 6.70), (4.00, 4.76, 5.66), (2.38, 2.83, 3.36), (2.00, 2.38, 2.83)])
    check("routing: the search's loads are step 2's without the settings' key, the settings' with it",
          r.search_loads({}) == (7.92, 9.42) and r.search_loads({"search4_loads": {"start": 4.76, "floor": 4.76}})
          == (4.76, 4.76))
    for bad in ({"start": 4.76}, {"start": 4.75, "floor": 4.76}, {"start": 4.76, "floor": 4.00}, [4.76, 4.76],
                {"start": 4.76, "floor": 4.76, "more": 1}):
        check("routing: the search's loads %s are refused" % (bad,),
              refused(lambda bad=bad: r.search_loads({"search4_loads": bad}), "a start and a floor of the grid"))
    mach = {name: r.read_machine(fx[name]) for name in ("chunks476", "routingbetter", "routingsame", "routingbelow",
                                                        "routingatleast", "routingnokey", "routingnostop")}
    check("fabricated chunks as measured: F_r 4.76, the pair (4.76, 5.66), the door at 6.70 closed, agrees",
          summary(mach["chunks476"]) == (4.76, "ok", (4.76, 5.66, 6.70), False, True, 0), summary(mach["chunks476"]))
    b = mach["routingbetter"]
    check("routing three notches better: F_r 2.83 (2.38 failed at the search), the pair (2.83, 3.36), the door at "
          "4.00 closed, agrees", summary(b) == (2.83, "ok", (2.83, 3.36, 4.00), False, True, 0)
          and b["search"]["L_r"] == 2.83 and b["remedies"] == ["routing"] and len(b["runs"]) == 15, summary(b),
          b["findings"][:2])
    check("routing three notches better: its margin runs are at places 2 and 3",
          sorted({(x["m"], x["card"]["origin_place"]) for x in b["runs"] if x["role"] == "margin"})
          == [(2.83, 2), (3.36, 3)])
    s = mach["routingsame"]
    check("routing at the chunks' load: F_r 4.76, the pair (4.76, 5.66), agrees; its runs at 4.76 are at place 2, "
          "as the chunks'", summary(s) == (4.76, "ok", (4.76, 5.66, 6.70), False, True, 0)
          and {x["card"]["origin_place"] for x in s["runs"] if x["m"] == 4.76 and x["role"] == "margin"} == {2}
          and {x["card"]["origin_place"] for x in mach["chunks476"]["runs"]
               if x["m"] == 4.76 and x["role"] == "margin"} == {2}, summary(s), s["findings"][:2])
    lo = mach["routingbelow"]
    check("routing below the chunks: 4.76 failed, 5.66 held: no pair, stopped after its search, F_r 5.66 on one "
          "run, agrees", summary(lo) == (5.66, "ok", None, None, True, 0) and lo["search"]["L_r"] == 5.66
          and lo["f_r"]["loads"] == {4.76: [1, 0], 5.66: [1, 1]}, summary(lo), lo["findings"][:2])
    a = mach["routingatleast"]
    check("routing, nothing failed down to 2.00: F_r 2.00 'at_least', the pair (2.00, 2.38), agrees",
          summary(a) == (2.00, "at_least", (2.00, 2.38, 2.83), False, True, 0)
          and a["search"]["status"] == "at_least", summary(a), a["findings"][:2])
    nk = mach["routingnokey"]
    check("a search from 4.76 in a machine whose settings do not name its loads is seen",
          nk["agrees"] is False and any("the search's rule runs m = 7.92 there" in f for f in nk["findings"]),
          nk["findings"][:2])
    ns = mach["routingnostop"]
    check("a routing machine that went on below its floor is seen",
          ns["agrees"] is False and any("the levels say it stops" in f for f in ns["findings"]), ns["findings"][:3])
    check("settings that name a start off the grid: the machine is refused",
          refused(lambda: r.read_machine(fx["routingbadloads"]), "a start and a floor of the grid"))
    kh, kf, kn = (r.read_machine(fx[name]) for name in ("routingk", "routingnotk", "routingnorecord"))
    check("routing behind kv_aware, K holding on every level: read as the same machine without the records",
          summary(kh) == summary(s) and len(kh["runs"]) == len(s["runs"]) == 12, summary(kh), kh["findings"][:2])
    check("a margin level where K fails (requests routed without their tokens) does not count, and it is left to a "
          "decision: four runs at 4.76, one decision",
          over(kf, 4.76) == [3, 4, 2, 1] and kf["agrees"] is True and summary(kf)[:5] == summary(s)[:5]
          and kf["decisions"] == ["block 4 level_02_m4p76 is not K: the level does not count"], over(kf, 4.76),
          kf["decisions"])
    check("a search level without the record of the router's choices is not K: the walk is read as the container "
          "walked it (agrees), the rate rule leaves the level out (4.76, said 'at_least'), and it is left to a decision",
          summary(kn) == (4.76, "at_least", (4.76, 5.66, 6.70), False, True, 1) and kn["search"]["L_r"] == 4.76
          and kn["search"]["status"] == "ok", summary(kn), kn["findings"])


def real(r, folder):
    m = r.read_machine(folder)
    check("REAL step 2's machine 1: F = 9.42 by the rate rule, the lightest load that failed is 7.92",
          (m["f_r"]["m"], m["f_r"]["status"], m["f_r"]["lightest_failed"]) == (9.42, "ok", 7.92), m["f_r"])
    check("REAL step 2's machine 1: 19, 20, 17, 20, 17 requests over 40 ms per output token at 9.42, all held",
          over(m, 9.42) == [19, 20, 17, 20, 17]
          and all(x["holds"] for x in m["runs"] if x["m"] == 9.42), over(m, 9.42))
    check("REAL step 2's machine 1: 27, 19, 20, 24, 26 at 7.92 in its margin runs (held 3 times in 5), 21 at its "
          "search (held)", over(m, 7.92) == [27, 19, 20, 24, 26]
          and [x["holds"] for x in m["runs"] if x["m"] == 7.92 and x["role"] == "margin"] == [F, T, T, T, F]
          and over(m, 7.92, "search") == [21], over(m, 7.92), over(m, 7.92, "search"))
    check("REAL step 2's machine 1: 13 runs (three of the search, ten of the margin), no request over 450 ms",
          len(m["runs"]) == 13 and all(x["over_ttft"] == 0 for x in m["runs"]), len(m["runs"]))
    check("REAL step 2's machine 1: fast processor (0.165 s), the pair (7.92, 9.42), the door at 11.2 closed",
          m["cpu_fingerprint_s"] == 0.165 and summary(m) == (9.42, "ok", (7.92, 9.42, 11.2), False, True, 0),
          m["cpu_fingerprint_s"], summary(m))
    check("REAL step 2's machine 1: the counts its container recorded (on the raw times) are the counts made here "
          "(on the times rounded to the nanosecond), for its 13 runs", m["notes"] == []
          and all(lv["recorded"] == lv["counts"] and len(lv["recorded"]) == 3 for lv in m["levels"]
                  if lv["kind"] == "long"), m["notes"])
    check("REAL step 2's machine 1: no request over 450 ms: the count over either limit is the count per token",
          all(x["over_either"] == x["over_tpot"] for x in m["runs"]))
    check("REAL step 2's machine 1: the search is start 1, the margin blocks starts 2 to 6",
          [b["start_rank"] for b in m["blocks"][:6]] == [1, 2, 3, 4, 5, 6])
    check("REAL step 2's machine 1: step 2's own rule gives the same load on these runs",
          published(m["runs"], STEP2_LOADS) == 9.42, published(m["runs"], STEP2_LOADS))
    if not QUIET[0]:
        print("\n".join("    " + line for line in r.describe(m)))


def suite(r, fx, real_folder):
    plain(r)
    fabricated(r, fx)
    routing(r, fx)
    if real_folder:
        real(r, real_folder)
    else:
        check("REAL step 2's machine 1: skipped, its run folder was not given", True)


PLANTS = [
    ("a level of the inquiry block counted in the rate rule (the kind of its block not looked at)",
     "            if lv[\"block_kind\"] not in RATE_KINDS:", "            if False:"),
    ("a level of role inquiry counted in the rate rule (its role not looked at)",
     "            elif lv[\"role\"] not in RATE_ROLES:", "            elif False:"),
    ("the rate rule accepts a run of any role", "    if other:\n        raise Refused(\"the rate rule reads the runs", "    if False:\n"
     "        raise Refused(\"the rate rule reads the runs"),
    ("the search read by every attempt of a load, not the last", "lv[\"role\"] != \"search\" or last.get(lv[\"m\"]) "
     "is lv]", "True]"),
    ("a level that was not judged counted as a run",
     "            if not (lv.get(\"errors\") == 0 and lv.get(\"client_on_time\") is True and lv.get(\"rc\") == 0):\n"
     "                rec[\"why_not\"]", "            if False:\n                rec[\"why_not\"]"),
    ("the rate rule takes the lightest qualifying load, not the heaviest", "    m = min(good) if good else None",
     "    m = max(good) if good else None"),
    ("the rate rule forgets the loads that failed", " and (lightest_failed is None or m > lightest_failed)]", "]"),
    ("the rate rule asks for one held run, not all", "    failed = [m for m, hs in held.items() if not all(hs)]",
     "    failed = [m for m, hs in held.items() if not any(hs)]"),
    ("step 2's pair not applied: L_r 9.42 gives the pair (9.42, 11.2)",
     "    first, second = STEP2_PAIR if l_r in STEP2_PAIR else (l_r, lighter(l_r))",
     "    first, second = (l_r, lighter(l_r))"),
    ("the stop after the search not applied: a remedy that holds 11.2 only gets a pair", "    if l_r is None or l_r > floor:",
     "    if l_r is None:"),
    ("the door looks at every role", "r[\"role\"] in DOOR_ROLES and ", ""),
    ("the door opens on a failure at a heavier load than the pair's second",
     "r[\"m\"] == second and r[\"holds\"] is False", "r[\"m\"] <= second and r[\"holds\"] is False"),
    ("the walk goes on after the level that ends it", "        if (way == \"heavier\") != bool(held):",
     "        if False:"),
    ("the walk ends after five long levels", "MAX_LONG = 6 ", "MAX_LONG = 5 "),
    ("the grid without 6.70", "GRID = (13.3, 11.2, 9.42, 7.92, 6.70, 5.66, 4.76, 4.00, 3.36, 2.83, 2.38, 2.00)",
     "GRID = (13.3, 11.2, 9.42, 7.92, 5.66, 4.76, 4.00, 3.36, 2.83, 2.38, 2.00)"),
    ("the recorded verdict not compared with the count made here",
     "                if \"holds\" in lv and lv[\"holds\"] is not rec[\"holds\"]:", "                if False:"),
    ("a level that is not C1 and C2 counted",
     "                if checked is not None and (not c or c.get(\"C1\") is not True or c.get(\"C2\") is not True):",
     "                if False:"),
    ("a missing check report accepted", "    elif need_reports:", "    elif False:"),
    ("the margin loads the machine ran with not compared with the levels", "        if written != mine:",
     "        if False:"),
    ("the stop after the search not compared with the container's", "        if stopped != (mine is None):",
     "        if False:"),
    ("the door the container wrote not compared",
     "    if \"door_open\" in state and state[\"door_open\"] is not opened:", "    if False:"),
    ("the places of the margin's levels not compared with the pair", "        if mine != want:", "        if False:"),
    ("a lost block not said", "        elif status in (\"failed twice\", \"cut\"):", "        elif False:"),
    ("two frozen levels not said", "    if len(frozen) >= 2:", "    if False:"),
    ("the blocks the container skipped after a block failed twice not said",
     "        elif status == \"skipped\" and not (str(reason).startswith(DOOR_CLOSED) or (stop4 and reason == stop4)):",
     "        elif False:"),
    ("exit blocks skipped by the container's rule read as a door left closed",
     "if b[\"status\"] == \"skipped\" and str(b[\"reason\"]).startswith(DOOR_CLOSED)]",
     "if b[\"status\"] == \"skipped\"]"),
    ("a block run again not said",
     "    for key, why in sorted(state.get(\"blocks_retried\", {}).items(), key=lambda kv: int(kv[0])):",
     "    for key, why in ():"),
    ("a block run again because a server died made a decision",
     "        (machine[\"decisions\"] if \"not judged twice\" in why else machine[\"notes\"]).append(",
     "        (machine[\"decisions\"]).append("),
    ("the frozen levels counted in the finished blocks only",
     "        if d.startswith(\"block_\") and d not in read and os.path.exists(path):", "        if False:"),
    ("the processor not judged",
     "    if isinstance(fp, bool) or not isinstance(fp, (int, float)) or fp >= FAST_CPU_S:", "    if False:"),
    ("a processor at 0.24 s taken for a fast one", "FAST_CPU_S = 0.20 ", "FAST_CPU_S = 0.25 "),
    ("a request over both limits asked for", "if ft * 1000 > slo_ms[\"ttft\"] or (n > 1 and",
     "if ft * 1000 > slo_ms[\"ttft\"] and (n > 1 and"),
    ("a block run again counts one start", "        return \"done\", None, 2 if twice else 1",
     "        return \"done\", None, 1"),
    ("other limits accepted", "    if settings.get(\"slo_ms\") != SLO:", "    if False:"),
    ("a container started again not said", "    if len(containers) != 1:", "    if False:"),
    ("a container that did not end not said",
     "    if \"end\" not in state:\n        machine[\"decisions\"]", "    if False:\n        machine[\"decisions\"]"),
    ("exit blocks run with the door closed not seen",
     "    if not opened and any(b[\"status\"] != \"skipped\" for b in exits) and \"end\" in state:", "    if False:"),
    ("state.json's long levels not compared", "            if in_state is not None and theirs != mine:",
     "            if False:"),
    ("two search blocks not seen", "    if len(searches) > 1:", "    if False:"),
    ("state.json's record of the search not compared",
     "        if step4.get(\"search4\") != summaries[k].get(\"search4\"):", "        if False:"),
    ("the L_r the container wrote not compared",
     "        if (rec.get(\"L_r\"), rec.get(\"status\")) != (w[\"L_r\"], w[\"status\"]):", "        if False:"),
    ("a block without any outcome at the end not seen",
     "        elif status == \"not run\" and \"end\" in state:", "        elif False:"),
    ("a block of an unknown kind read", "        if spec[\"kind\"] not in ROLES_OF:", "        if False:"),
    ("recorded counts that differ from the count made here not written",
     "        if lv[\"counts\"] is not None and any(lv[\"counts\"][key] != n for key, n in lv[\"recorded\"].items()):",
     "        if False:"),
    ("the walk and the door read on the runs of the rate rule, not as the container counted them",
     "    runs, blocks = judged_runs(machine[\"levels\"]), machine[\"blocks\"]",
     "    runs, blocks = machine[\"runs\"], machine[\"blocks\"]"),
    ("a stop of the engine alone not written", "        if lv[\"freeze\"] == \"ENGINE_ONLY_STOP\":", "        if False:"),
    ("the start the settings name not read: every search read from 7.92",
     "        start, floor = search_loads(settings)", "        start, floor = START, search_loads(settings)[1]"),
    ("the floor the settings name not read: every machine stops below 9.42",
     "        start, floor = search_loads(settings)", "        start, floor = search_loads(settings)[0], STEP2_LOAD"),
    ("the search's loads of the settings not checked",
     "    if not (isinstance(named, dict) and set(named) == {\"start\", \"floor\"} and named[\"start\"] in GRID",
     "    if False and not (isinstance(named, dict) and set(named) == {\"start\", \"floor\"} and named[\"start\"] in GRID"),
    ("the walk from another start than the one given", "    findings, seen, expected, way, ended = [], [], start, None, False",
     "    findings, seen, expected, way, ended = [], [], START, None, False"),
    ("the pair's floor left at 9.42", "    if l_r is None or l_r > floor:", "    if l_r is None or l_r > STEP2_LOAD:"),
    ("a level where K fails counted (the record of the router's choices not judged)",
     "                elif run[\"kv\"] and not rc.judge(lv[\"num_prompts\"], lv.get(\"router_kv\"))[0]:",
     "                elif False:"),
    ("a level where K fails not said", "        if lv[\"kind\"] == \"long\" and lv[\"why_not\"] == NOT_K:",
     "        if False:"),
    ("K asked of every machine, whatever its router's rule",
     "           \"kv\": (settings.get(\"router\") or {}).get(\"policy\") == rc.POLICY}", "           \"kv\": True}"),
]


def mutated(old, new):
    path = os.path.join(HERE, "rules.py")
    with open(path, encoding="utf-8") as f:
        src = f.read()
    assert src.count(old) == 1, "the planted defect's place is found %d times: %r" % (src.count(old), old[:70])
    mod = types.ModuleType("rules_planted")
    mod.__file__ = path
    exec(compile(src.replace(old, new), path, "exec"), mod.__dict__)
    return mod


def main(argv):
    if len(argv) not in (1, 2) or os.path.lexists(argv[0]):
        print("usage: python3 -I -B test_rules.py <scratch folder that does not exist> [<step 2's machine 1>]")
        return 2
    real_folder = argv[1] if len(argv) == 2 else None
    with open(os.path.join(HERE, "rules.py"), encoding="utf-8") as f:
        src = f.read()
    lost = [label for label, old, _ in PLANTS if src.count(old) != 1]
    if lost:  # said before anything runs: a place that is not found would crash, and a crash counts as a defect seen
        print("planted defects whose place is not found once in rules.py: %s" % "; ".join(lost))
        return 2
    world = fr.fake_world()
    fx = fr.fixtures(argv[0], world)
    fx.update(fr.routing_fixtures(os.path.join(argv[0], "routing_machines"), world))
    suite(rules, fx, real_folder)
    base = list(RESULTS)
    failed = [name for name, ok in base if not ok]
    held = {name for name, ok in base if ok}
    print("\nchecks: %d, failed: %d" % (len(base), len(failed)))
    missed = []
    for label, old, new in PLANTS:
        del RESULTS[:]
        QUIET[0] = True
        try:
            suite(mutated(old, new), fx, real_folder)
            seen = [name for name, ok in RESULTS if not ok and name in held]
        except (Exception, SystemExit) as e:  # noqa: BLE001  (a crash also shows the defect; so does step 2's refusal)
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
