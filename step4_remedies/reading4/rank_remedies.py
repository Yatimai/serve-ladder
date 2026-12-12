"""serve-ladder step4_remedies/reading4: rank_remedies.py, the ranking of step 4's remedies and the confirmation of the
winner, by the rule written before the first run. It works on machines read by rules.py (read_machine) and never
reads a count before the directions of its tests are fixed.

Usage: PYTHONDONTWRITEBYTECODE=1 python3 -I -B rank_remedies.py <step 2's machine 1> <name>=<run folder> [...] \
           [--second <run folder of the best's second machine> [--door <run folder of the door's own container>]]
  <name>: chunks, routing, mtp or split, the remedies in their order of simplicity (routing: the chunks' setup behind
  the router's rule kv_aware, so the chunks and the routing together: less simple than the chunks alone).
Prints the ranking (and the confirmation with --second); exit code 0 when it is made, 2 when it is refused.

The rule (classify).
  The candidates  A remedy does better than step 2's machine 1 (F_2 = 9.42) when its F_r is heavier than 9.42 ("load"),
                  or when its F_r is 9.42 with the pair (7.92, 9.42) and it has fewer slow requests at 9.42 ("slow";
                  a request is slow as SLOW_COUNT says, below): the exact one-sided Mann-Whitney test of mw.py on the
                  numbers of its margin runs at 9.42 against the five of step 2's machine 1, at the same places and
                  the same text sets
                  (same_inputs.side_by_side). A run played after a level run again counts at its place of origin;
                  a lost block leaves four runs against five (threshold 18 of 20); with fewer than four the test is
                  not done. No candidate: no second machine.
  The best        The heaviest F_r. At equal F_r, the remedies in their order of simplicity (chunks, routing, mtp,
                  split): the simplest against the next one, then the winner against each following one in turn;
                  each time the test asks whether the less simple of the two has fewer slow requests than the simpler
                  one, on their runs at that load (margin and exit runs, each with its own server start), at the same
                  places and the same sets; when the test cannot be done (other places or sets, too few runs) or does
                  not conclude, the simpler one wins.
  The directions  Every question is fixed from the names alone (a remedy against step 2's machine 1; the less simple
                  against the simpler) in a ledger, before any count is read (mw.Ledger): a question asked the other
                  way round is refused.
  The slow requests of a run are counted as SLOW_COUNT says: "either_limit", the requests over 450 ms to the first
  token or over 40 ms per output token, each counted once (the count in force), or "per_token", the requests over 40 ms
  per output token alone (an earlier reading, kept for the tests only). Whatever the count, the requests over 450 ms to
  the first token of the same runs are printed beside each test.
A machine whose reading does not agree with what its container decided is not ranked (refused). What must be decided by
hand (a lost block, the blocks the container skipped after it, a block run again after two frozen levels, a level that
is not C1 and C2...) is carried beside the ranking, and while a candidate has such a line the best by the rule gets no
second machine before that decision.
The folders given are checked against what they say of themselves: the reference must be the run of step 2's machine
1; the settings of a remedy's machine must name the remedy it is given as (the settings write "separation"
for the split); the settings of a second machine must name the first machine as theirs.

The winner (confirm). Published: the rate rule over the runs of its two machines (and of the door's own container, when
only the second machine saw a run fail at the pair's second load). The second machine confirms when that load is the
first machine's F_w and the second machine has runs at it; a winner by its slow requests must also be confirmed by the
second machine alone, by the same test at the stricter threshold (24 of 25; 20 of 20 with four runs).
Beside: the second machine's first block is a first start; another candidate at least as
heavy as the published load, said for a decision; the first machine's runs at the door's load, to ask for, when only
the second machine opened its door; a second machine without a run at the published load.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import same_inputs as me  # noqa: E402
import mw  # noqa: E402
import rules  # noqa: E402

SIMPLICITY = ("chunks", "routing", "mtp", "split")  # the simplest first


def gpu_ids(lines):
    """The identifiers of a machine's cards, from the lines its state.json keeps ("index, uuid, name, ..."): the second
    field of each line, as modal_remedies.gpu_uuids and make_step4_settings.second_machine read it."""
    return {line.split(",")[1].strip() for line in (lines or []) if "," in line}
# each name as the settings write its remedy
REMEDY_OF = {"chunks": "chunks", "routing": "routing", "mtp": "mtp", "split": "separation"}
REFERENCE = "step 2's machine 1"
REFERENCE_RUN = "step2_machine1_20261201_1"  # its run
SLOW_COUNT = "either_limit"  # a request is slow when it misses either limit; a key of SLOW_COUNTS
SLOW_COUNTS = {"per_token": ("over_tpot", "over 40 ms per output token"),
               "either_limit": ("over_either", "over 450 ms to the first token or over 40 ms per output token")}
STEP2_PAIR = {"first": 7.92, "second": 9.42, "door": 11.2}
OWN_START = ("margin", "exit")  # the roles of the runs that each have their own server start


class Refused(Exception):
    """The ranking is not made."""


def runs_at(machine, m, roles=("margin",)):
    """The runs of a machine at a load, of the given roles, in the order of its blocks."""
    return [r for r in machine["runs"] if r["m"] == m and r["role"] in roles]


def slow_test(ledger, fewer, than, runs_fewer, runs_than, purpose="candidate"):
    """The test of the fixed question "does `fewer` have fewer slow requests than `than`?" on the runs of the two
    sides: first the same inputs, then the test. Returns {"done", "concludes", "why_not", "notes", "result"}."""
    if SLOW_COUNT not in SLOW_COUNTS:
        raise Refused("SLOW_COUNT is %r: %s" % (SLOW_COUNT, " or ".join(sorted(SLOW_COUNTS))))
    key = SLOW_COUNTS[SLOW_COUNT][0]
    out = {"fewer": fewer, "than": than, "done": False, "concludes": False, "why_not": None, "notes": [],
           "result": None, "counted": SLOW_COUNTS[SLOW_COUNT][1],
           "counts": ([r[key] for r in runs_fewer], [r[key] for r in runs_than]),
           "first_token": ([r["over_ttft"] for r in runs_fewer], [r["over_ttft"] for r in runs_than])}
    try:
        out["notes"] = me.side_by_side([r["card"] for r in runs_fewer + runs_than])
        out["result"] = ledger.test(fewer, than, out["counts"][0], out["counts"][1], purpose)
    except (me.Refused, mw.Refused) as e:
        if "was not fixed before the counts were read" in str(e):
            raise
        out["why_not"] = str(e)
        return out
    out["done"], out["concludes"] = True, out["result"]["concludes"]
    return out


def check_remedy(name, machine):
    """The settings of a remedy's machine must name the remedy it is given as."""
    want = REMEDY_OF.get(name, name)
    if machine["remedies"] != [want]:
        raise Refused("%s (%s): its settings name the remedy %s, not %s" % (name, machine["run_id"],
                                                                         ", ".join(machine["remedies"]), want))


def check_machines(remedies, reference, order, reference_run):
    unknown = [n for n in remedies if n not in order]
    if unknown:
        raise Refused("no place in the order of simplicity (%s) is written for: %s" % (", ".join(order),
                                                                                   ", ".join(unknown)))
    if reference["run_id"] != reference_run:
        raise Refused("the reference is not step 2's machine 1 (%s): its run is %s" % (reference_run,
                                                                                    reference["run_id"]))
    for name, machine in remedies.items():
        check_remedy(name, machine)
    for name, machine in list(remedies.items()) + [(REFERENCE, reference)]:
        if machine["findings"]:
            raise Refused("the reading of %s (%s) does not agree with what its container decided: nothing is ranked "
                          "(%s)" % (name, machine["run_id"], "; ".join(machine["findings"][:3])))
    if reference["f_r"]["m"] != rules.STEP2_LOAD or reference["pair"] != STEP2_PAIR \
            or len(runs_at(reference, rules.STEP2_LOAD)) != 5:
        raise Refused("the reference is not step 2's machine 1 as it is read here (F = 9.42, the pair (7.92, 9.42), "
                      "five margin runs at 9.42)")


def classify(remedies, reference, order=SIMPLICITY, reference_run=REFERENCE_RUN):
    """The ranking. remedies: {name: a remedy's machine read by rules.read_machine}; reference: step 2's machine 1,
    read the same way (reference_run: its run's name, which only the tests change, for a fabricated reference).
    Returns {"remedies": {name: {f_r, status, pair, candidate ("load", "slow" or None), why, test}}, "candidates",
    "best" (by the rule), "pending" (the candidates with something to decide), "ties": the tests between remedies at
    equal F_r, "second_machine" (a best, and nothing pending), "to_decide", "tests": every test run, in order}."""
    check_machines(remedies, reference, order, reference_run)
    names = [n for n in order if n in remedies]
    ledger = mw.Ledger()
    for name in names:  # every question, from the names alone, before any count is read
        ledger.fix(name, REFERENCE)
    for i, simpler in enumerate(names):
        for less_simple in names[i + 1:]:
            ledger.fix(less_simple, simpler)
    out = {"remedies": {}, "ties": [], "to_decide": []}
    for name in names:
        machine = remedies[name]
        f, p = machine["f_r"], machine["pair"]
        rec = {"run_id": machine["run_id"], "f_r": f["m"], "status": f["status"], "pair": p, "candidate": None,
               "why": None, "test": None, "one_run": p is None}
        if f["m"] is None:
            rec["why"] = "no load held in all its runs and lighter than every load that failed"
        elif f["m"] < rules.STEP2_LOAD:
            rec["candidate"], rec["why"] = "load", "its F_r is heavier than 9.42"
        elif f["m"] > rules.STEP2_LOAD:
            rec["why"] = "its F_r is lighter than 9.42"
        elif p != STEP2_PAIR:
            rec["why"] = "its F_r is 9.42 with another pair than (7.92, 9.42): its slow requests are not compared"
        else:
            rec["test"] = t = slow_test(ledger, name, REFERENCE, runs_at(machine, rules.STEP2_LOAD),
                                        runs_at(reference, rules.STEP2_LOAD))
            if t["concludes"]:
                rec["candidate"], rec["why"] = "slow", "its F_r is 9.42 and it has fewer slow requests at 9.42"
            else:
                rec["why"] = "its F_r is 9.42 and the test %s" % ("does not conclude" if t["done"] else
                                                                 "is not done: %s" % t["why_not"])
        out["remedies"][name] = rec
        out["to_decide"] += ["%s: %s" % (name, d) for d in machine["decisions"]]
    out["candidates"] = [n for n in names if out["remedies"][n]["candidate"]]
    best = None
    if out["candidates"]:
        heaviest = min(out["remedies"][n]["f_r"] for n in out["candidates"])
        tied = [n for n in out["candidates"] if out["remedies"][n]["f_r"] == heaviest]
        best = tied[0]  # the simplest
        for challenger in tied[1:]:  # the simplest against the next, then the winner against each following one
            t = slow_test(ledger, challenger, best, runs_at(remedies[challenger], heaviest, OWN_START),
                          runs_at(remedies[best], heaviest, OWN_START))
            t["load"] = heaviest
            t["winner"] = challenger if t["concludes"] else best
            out["ties"].append(t)
            best = t["winner"]
    out["pending"] = [n for n in out["candidates"] if remedies[n]["decisions"]]
    out["best"], out["second_machine"] = best, best is not None and not out["pending"]
    out["tests"] = [(a, b, r) for a, b, r in ledger.tests]
    return out


def confirm(name, how, first, second, reference, ranking=None, door=None):
    """The winner's two machines. name: the winner; how: "load" or "slow", as classify found it; first and second: its
    machines read by rules.read_machine; reference: step 2's machine 1; ranking: classify's result, to name another
    candidate at least as heavy as the published load; door: the container that ran the first machine's five exit runs
    at the door's load, when only the second machine saw a run fail at the pair's second load (its runs join the rate
    rule). Returns {"f_w", "f_both" (the rate rule over both machines), "published", "load_confirmed" (the rate rule
    over both machines is F_w), "slow_confirmed" (the second machine's test, for a winner by its slow requests),
    "confirmed" (both), "second": {"runs", "over_tpot", "over_ttft"}, "test", "door_runs", "notes", "to_decide"}."""
    if how not in ("load", "slow"):
        raise Refused("the winner is a candidate by its load or by its slow requests, not %r" % (how,))
    machines = [("first", first), ("second", second), (REFERENCE, reference)]
    if door is not None:
        machines.append(("door's", door))
    for label, machine in machines:
        if machine["findings"]:
            raise Refused("the reading of the %s machine (%s) does not agree with what its container decided (%s)"
                          % (label, machine["run_id"], "; ".join(machine["findings"][:3])))
    check_remedy(name, first)
    if second["pair"] != first["pair"]:
        raise Refused("the second machine ran the pair %s, the first one %s" % (second["pair"], first["pair"]))
    if any(r["role"] == "search" for r in second["runs"]):
        raise Refused("the second machine has a search: it runs margin blocks only")
    if second["first_machine"] != first["run_id"]:
        raise Refused("%s is not the second machine of %s: its settings name %s as its first machine"
                      % (second["run_id"], first["run_id"], second["first_machine"]))
    extra = []
    if door is not None:
        if door["pair"] != first["pair"]:
            raise Refused("the door's container ran the pair %s, the first machine %s" % (door["pair"], first["pair"]))
        if not door["runs"] or any(r["role"] != "exit" for r in door["runs"]):
            raise Refused("the door's container runs exit blocks only")
        extra = door["runs"]
    ledger = mw.Ledger()
    side = "%s, second machine" % name
    ledger.fix(side, REFERENCE)  # before any count of the second machine is read
    f_w = first["f_r"]["m"]
    both = rules.f_r(first["runs"] + second["runs"] + extra)
    out = {"name": name, "how": how, "f_w": f_w, "f_both": both, "published": both["m"], "test": None, "notes": [],
           "door_runs": len(extra),
           "to_decide": ["first machine: " + d for d in first["decisions"]]
           + ["second machine: " + d for d in second["decisions"]]
           + ["door's container: " + d for d in (door["decisions"] if door is not None else [])]}
    common = sorted(gpu_ids(second["gpus"]) & gpu_ids(first["gpus"]))
    if common:  # one card in common is enough, as the container's refusal (modal_remedies.refusal)
        out["to_decide"].append("the second machine has a GPU of the first one (%s)" % ", ".join(common))
    if door is None and (second["door"] or {}).get("open") and not (first["door"] or {}).get("open"):
        out["to_decide"].append("only the second machine saw a run fail at the pair's second load: the first "
                                "machine's five runs at the door's load need a new container")
    mine = runs_at(second, both["m"], OWN_START) if both["m"] is not None else []  # at the published load
    if both["m"] is not None and not mine:
        out["to_decide"].append("the second machine has no run at the published load (m = %g): it confirms nothing "
                                "; its settings open its door when the first machine's opened "
                                "(step 2's rule)" % both["m"])
    confirmed = both["m"] is not None and both["m"] == f_w and bool(mine)
    out["load_confirmed"], out["slow_confirmed"] = confirmed, None
    if how == "slow":
        out["test"] = t = slow_test(ledger, side, REFERENCE, runs_at(second, rules.STEP2_LOAD),
                                    runs_at(reference, rules.STEP2_LOAD), "confirmation")
        out["slow_confirmed"] = t["concludes"]
        confirmed = confirmed and t["concludes"]
        out["notes"] += t["notes"]
    out["confirmed"] = confirmed
    out["second"] = {"runs": len(mine), "over_tpot": [r["over_tpot"] for r in mine], "over_ttft": [r["over_ttft"] for r in mine]}
    if any(r["card"]["first_start"] for r in mine):
        out["notes"].append("the second machine's first block is a first start (one run in %d at each load)"
                            % len(mine))
    if not confirmed and ranking is not None and both["m"] is not None:
        others = [n for n in ranking["candidates"] if n != name and ranking["remedies"][n]["f_r"] <= both["m"]]
        if others:
            out["to_decide"].append("another candidate has an F_r at least as heavy as the published load: %s"
                                    % ", ".join(others))
    return out


def load_text(m):
    return "none" if m is None else "m = %g" % m


def test_text(t):
    if t is None:
        return "no test"
    if not t["done"]:
        return "test not done (%s)" % t["why_not"]
    r = t["result"]
    return ("does %s have fewer slow requests (%s) than %s? %s against %s: U = %s of %d, threshold %d: %s; over 450 ms "
            "to the first token in the same runs: %s against %s" % (
                t["fewer"], t["counted"], t["than"], t["counts"][0], t["counts"][1], r["u_text"], r["pairs"],
                r["threshold"], "yes" if t["concludes"] else "not shown", t["first_token"][0], t["first_token"][1]))


def describe(ranking):
    out = []
    for name, rec in ranking["remedies"].items():
        p = rec["pair"]
        out.append("%s (%s): F_r %s (%s); pair %s; %s: %s%s" % (
            name, rec["run_id"], load_text(rec["f_r"]), rec["status"],
            "none, stopped after its search: published on its search, one run" if p is None
            else "(%g, %g)" % (p["first"], p["second"]),
            "candidate by its %s" % ("load" if rec["candidate"] == "load" else "slow requests") if rec["candidate"]
            else "not a candidate", rec["why"], "" if rec["test"] is None else "; " + test_text(rec["test"])))
        out += ["    note: " + n for n in (rec["test"] or {}).get("notes", [])]
    for t in ranking["ties"]:
        out.append("equal F_r (%s): %s; the winner of the two: %s" % (load_text(t["load"]), test_text(t), t["winner"]))
        out += ["    note: " + n for n in t["notes"]]
    out.append("candidates: %s" % (", ".join(ranking["candidates"]) or "none"))
    if ranking["best"] and ranking["pending"]:
        out.append("the best by the rule: %s; to decide before the ranking: %s; no second machine "
                   "before that" % (ranking["best"], ", ".join(ranking["pending"])))
    else:
        out.append("the best: %s" % (ranking["best"] + ", which gets its second machine" if ranking["best"] else
                                     "none: no second machine, each remedy is published with its machine"))
    out += ["to decide: " + d for d in ranking["to_decide"]]
    return out


def describe_confirmation(c):
    out = ["%s, a candidate by its %s: F_w %s on its first machine; the rate rule over its two machines%s: %s (%s)" % (
        c["name"], "load" if c["how"] == "load" else "slow requests", load_text(c["f_w"]),
        " and the door's container" if c["door_runs"] else "", load_text(c["published"]), c["f_both"]["status"])]
    if c["test"] is not None:
        out.append("the second machine alone: " + test_text(c["test"]))
    out.append("the second machine %s; published: %s" % ("confirms" if c["confirmed"] else "does not confirm",
                                                          load_text(c["published"])))
    if c["load_confirmed"] and c["slow_confirmed"] is False:
        out.append("the drop of the slow requests is not reported as a result")
    out.append("the second machine's runs at the published load: %d" % c["second"]["runs"])
    out += ["note: " + n for n in c["notes"]] + ["to decide: " + d for d in c["to_decide"]]
    return out


def main(argv):
    options = {}
    for flag in ("--second", "--door"):
        if flag in argv:
            i = argv.index(flag)
            options[flag], argv = argv[i + 1:i + 2], argv[:i] + argv[i + 2:]
    second, door = options.get("--second"), options.get("--door")
    named = [a.split("=", 1) for a in argv[1:]]
    if len(argv) < 2 or any(len(x) != 2 for x in named) or second == [] or door == [] or (door and not second):
        print("usage: python3 -I -B rank_remedies.py <step 2's machine 1> <name>=<run folder> [...] [--second <folder> "
              "[--door <folder>]]")
        return 2
    try:
        reference = rules.read_machine(argv[0])
        remedies = {name: rules.read_machine(folder) for name, folder in named}
        for machine in [reference] + list(remedies.values()):
            print("%s: cpu_fingerprint_s %s" % (machine["run_id"], machine["cpu_fingerprint_s"]))
        ranking = classify(remedies, reference)
        print("\n".join(describe(ranking)))
        if second:
            if ranking["best"] is None:
                raise Refused("no candidate: no second machine to read")
            best = ranking["best"]
            machine2 = rules.read_machine(second[0])
            machine3 = rules.read_machine(door[0]) if door else None
            for machine in [machine2] + ([machine3] if door else []):
                print("%s: cpu_fingerprint_s %s" % (machine["run_id"], machine["cpu_fingerprint_s"]))
            print("\n".join(describe_confirmation(confirm(best, ranking["remedies"][best]["candidate"],
                                                           remedies[best], machine2, reference, ranking, machine3))))
    except (Refused, rules.Refused, mw.Refused, OSError, KeyError, ValueError, TypeError) as e:
        print("rank_remedies.py: refused: %s: %s" % (type(e).__name__, e))
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
