"""serve-ladder step4_remedies/reading4: rules.py, the rules of one machine of step 4, read again on the PC from the
files of its run. It reads a run folder (state.json, settings.json, and for each finished block its summary.json, its
check_report.json and the result files of its long levels) and never writes in it. It also reads step 2's machine 1,
the reference of every comparison.

Usage: PYTHONDONTWRITEBYTECODE=1 python3 -I -B rules.py <run folder> [--no-check-reports]
Prints the reading of the machine; exit code 0 when the reading agrees with what the container decided, 1 when it
has findings (it does not agree with the files or with the container), 2 when the folder cannot be read.

What is read again, and how:
  the runs    A run is a long level that counts: no error, its client on time, its client's exit code 0, and C1 and C2
              in the block's check_report.json; it is counted again request by request from its result file with step
              2's rule (search.count_over on the times rounded to the nanosecond, summarize_cost.client_times) and
              judged by the early-stopping rule (search.holds); a recorded verdict that differs is refused, and
              recorded counts that differ from the count made here are written as a note. Only the
              blocks that finished are read. In a search block the last counted attempt of each load is the run; in a
              margin or exit block every counted level is one. A level that was not judged (late client, freeze,
              the split's guard) and was run again counts by its last attempt.
              Behind the router's rule kv_aware (the settings' router), a long level counts only when the control K
              holds on the record of the router's choices the launcher kept for it (routing_choices.judge).
  F_r         The rate rule of step 2 (summarize_cost.published) for any loads (f_r): over the runs of the roles search,
              margin and exit, the heaviest load held in all its runs and lighter than every load that failed at
              least once. Never the warm-up, never a level of an inquiry block (the block with the plugin: another
              setup), never a level of another role: f_r refuses a run of another role. "at_least": no load failed,
              the figure is the heaviest load held; "none": no load qualifies.
  the search  The search's walk (walk): from 7.92; while a level fails, the next lighter load of the grid up to
              13.3; while it holds, the next heavier one, at most six long levels. L_r is the heaviest load held;
              "below": nothing held up to 13.3; "at_least": nothing failed within the six levels.
  the pair    (pair) (7.92, 9.42) when L_r is 7.92 or 9.42; (L_r, the next lighter load) when L_r is
              heavier than 7.92; no pair, the machine stops after its search, when L_r is lighter than 9.42 or nothing
              held. The exit door's load is the next lighter load after the pair's second one.
  other loads A machine whose settings name its search's loads ("search4_loads": {"start", "floor"}; search_loads) is
              read with them: its walk starts at that start (six long levels at most, up to the grid's end either
              way), and it stops after its search when L_r is lighter than that floor. The routing's machine (the
              router's rule kv_aware on the chunks' setup) names 4.76 for both, the load the chunks hold.
  the door    Open when a run of the roles search or margin failed at the pair's second load (or the settings say
              door_open); then five exit blocks run at the door's load.
  the control Everything above is compared with what the container wrote (summary.json's search4, state.json's
              margin_loads, step4.stop_after_search, blocks_skipped, door_open, block_levels) and with the places of
              the levels (the pair's first load at place of origin 2, its second at 3, the door's at 2): each
              difference is a finding, and the reading then does not agree. The walk, the pair and the door are read
              again on every judged level, as the container counted them: C1, C2 and K are known afterwards only, and
              a level they leave out of F_r is a decision to make by hand, not a disagreement with the container.
A processor that is not fast (cpu_fingerprint_s not a number below 0.20) is a finding too: every container of
step 4 runs on a fast processor, and the launcher refuses the others before any block.
Besides: what must be decided by hand before the machine is ranked (decisions): a lost block (failed twice or cut); the
blocks the container skipped for another reason than the closed door or the stop after the search (after a block that
failed twice, the launcher skips every later block of the same setup); a block that failed once on a level not judged
twice in a row (freeze, guard, late client) and was run again; a level that is not C1 and C2, or not K; a container
that did not end or was started again; two frozen levels or more, counted in every block folder of the run (the
finished blocks, the blocks that failed twice and the first attempts set aside, "<block>.failed-<date>"). A block run
again for another reason (a server died, a start check) is a note.

The loads are the trace's time multipliers m (a smaller m is a heavier load); the grid is the search's.
The result files hold the model's answers (generated_texts): that field is dropped as soon as a file is loaded and is
never printed.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "step2_cost"))
sys.path.insert(0, HERE)
import search  # noqa: E402  (step 2's holding rule)
import summarize_cost as sc  # noqa: E402  (step 2's reading of a result file: client_times)
import same_inputs as me  # noqa: E402
import routing_choices as rc  # noqa: E402  (the control K of a run behind the router's rule kv_aware)

SLO = {"ttft": 450, "tpot": 40}
# the loads of the search, the lightest first (2.83, 2.38, 2.00: for a search that starts heavier than 7.92)
GRID = (13.3, 11.2, 9.42, 7.92, 6.70, 5.66, 4.76, 4.00, 3.36, 2.83, 2.38, 2.00)
START = 7.92  # the search starts at step 2's limit, unless the machine's settings name another start (search_loads)
SEARCH_LOADS = "search4_loads"  # the settings' key (modal_remedies.SEARCH4_LOADS): {"start", "floor"}
STEP2_PAIR = (7.92, 9.42)  # the pair of step 2's machine 1
STEP2_LOAD = 9.42  # step 2's machine 1 by the rate rule
MAX_LONG = 6  # the long levels of a search, a level run again not counted (from 7.92 down to 3.36)
STEP = 1.19  # past the grid's lightest load: step 2's rule, at three digits
RATE_ROLES = ("search", "margin", "exit")  # the roles of the runs the rate rule reads
DOOR_ROLES = ("search", "margin")  # the roles the exit door looks at
# the kinds of block, and the roles of their long levels
ROLES_OF = {"search": ("search",), "search4": ("search",), "margin": ("margin", "gap"), "exit": ("exit",),
            "inquiry": ("inquiry",), "fixed": ("fixed",), "accuracy": ("accuracy",)}
RATE_KINDS = ("search", "search4", "margin", "exit")  # the kinds of block the rate rule reads
PLACES = {"first": 2, "second": 3, "door": 2}  # the places of origin of the pair's loads and of the door's
FAST_CPU_S = 0.20  # a processor is fast below this cpu_fingerprint_s (modal_remedies.FAST_CPU_S)
DOOR_CLOSED = "the exit door is closed"  # how the launchers of steps 2 and 4 begin that reason
NOT_K = "not K (routing_choices.py)"  # why a long level of a run behind the router's rule kv_aware does not count


class Refused(Exception):
    """The files cannot be read as a machine, or contradict each other."""


# --- the rules, on plain data -------------------------------------------------------------------------------------

def lighter(m):
    """The next lighter load: the grid's next one; past the grid's lightest, m x 1.19 at three digits (15.8, 18.8)."""
    if m in GRID and GRID.index(m) > 0:
        return GRID[GRID.index(m) - 1]
    if m >= GRID[0]:
        return search.round3(m * STEP)
    raise Refused("m = %g is not a load of the grid" % m)


def heavier(m):
    """The next heavier load of the grid; None past its heaviest."""
    if m not in GRID:
        raise Refused("m = %g is not a load of the grid" % m)
    i = GRID.index(m)
    return GRID[i + 1] if i + 1 < len(GRID) else None


def f_r(runs):
    """The rate rule for any loads. runs: [{"m", "holds" (True or False), "role"}]. Returns {"m": the load or None,
    "status": "ok", "at_least" or "none", "lightest_failed": the lightest load that failed at least once or None,
    "loads": {m: [runs, runs held]}}. A run of a role the rate rule does not read is refused."""
    other = sorted({str(r.get("role")) for r in runs if r.get("role") not in RATE_ROLES})
    if other:
        raise Refused("the rate rule reads the runs of the roles %s only, not a level of role %s"
                      % (", ".join(RATE_ROLES), ", ".join(other)))
    if any(r.get("holds") not in (True, False) for r in runs):
        raise Refused("the rate rule reads judged runs only: a run without a verdict was given")
    held = {}
    for r in runs:
        held.setdefault(r["m"], []).append(r["holds"])
    failed = [m for m, hs in held.items() if not all(hs)]
    lightest_failed = max(failed) if failed else None
    good = [m for m, hs in held.items() if all(hs) and (lightest_failed is None or m > lightest_failed)]
    m = min(good) if good else None
    return {"m": m, "status": "none" if m is None else "ok" if failed else "at_least",
            "lightest_failed": lightest_failed,
            "loads": {x: [len(hs), sum(hs)] for x, hs in sorted(held.items())}}


def search_loads(settings):
    """(start, floor) of a machine's search: what its settings name ("search4_loads"), else step 2's limit and step
    2's machine 1 (START, STEP2_LOAD). Loads that are not two loads of the grid, the floor being the start or a
    lighter load, are refused."""
    named = settings.get(SEARCH_LOADS)
    if named is None:
        return START, STEP2_LOAD
    if not (isinstance(named, dict) and set(named) == {"start", "floor"} and named["start"] in GRID
            and named["floor"] in GRID and named["floor"] >= named["start"]):
        raise Refused("the settings' %s are not a start and a floor of the grid, the floor at the start or lighter"
                      % SEARCH_LOADS)
    return named["start"], named["floor"]


def walk(outcomes, start=START):
    """The search read again from its counted long levels, in the order they ran: [(m, held)], for a search that
    starts at the load start. Returns {"L_r", "status": "ok", "below", "at_least" or "unfinished", "expected_next":
    the load its rule runs next when the search is unfinished, "findings": every level that is not the rule's}."""
    findings, seen, expected, way, ended = [], [], start, None, False
    for i, (m, held) in enumerate(outcomes):
        if ended:
            findings.append("level %d of the search, at m = %g, comes after the search ended" % (i + 1, m))
            continue
        if m != expected:
            findings.append("level %d of the search is at m = %g, the search's rule runs m = %g there" % (i + 1, m, expected))
        seen.append((m, held))
        if way is None:
            way = "heavier" if held else "lighter"
        if (way == "heavier") != bool(held):  # the level that ends the walk: a failure going heavier, a hold lighter
            ended, expected = True, None
            continue
        expected = (heavier(m) if way == "heavier" else (lighter(m) if m != GRID[0] else None)) if m in GRID else None
        if expected is None or len(seen) >= MAX_LONG:
            ended, expected = True, None
    held_loads = [m for m, held in seen if held]
    if not ended:
        status = "unfinished"
        findings.append("the search has no counted long level" if not seen else
                        "the search stopped early: its rule runs m = %g next" % expected)
    elif way == "heavier":
        status = "ok" if any(not held for _, held in seen) else "at_least"
    else:
        status = "ok" if held_loads else "below"
    return {"L_r": min(held_loads) if held_loads else None, "status": status, "expected_next": expected,
            "findings": findings}


def pair(l_r, floor=STEP2_LOAD):
    """The margin pair and the exit door's load for a search whose heaviest load held is l_r:
    {"first", "second", "door"}; None when the machine stops after its search (l_r lighter than the floor, 9.42
    unless the machine's settings name another, or None)."""
    if l_r is None or l_r > floor:
        return None
    first, second = STEP2_PAIR if l_r in STEP2_PAIR else (l_r, lighter(l_r))
    return {"first": first, "second": second, "door": lighter(second)}


def door_open(runs, second):
    """The exit door: a run of the roles search or margin failed at the pair's second load."""
    return any(r["role"] in DOOR_ROLES and r["m"] == second and r["holds"] is False for r in runs)


# --- reading a run folder -----------------------------------------------------------------------------------------

def _load(path, what):
    if not os.path.exists(path):
        raise Refused("%s is missing" % what)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_result(path, what):
    """A level's result file without the model's answers."""
    result = _load(path, what)
    result.pop("generated_texts", None)
    return result


def count_either(result, slo_ms):
    """The requests over either limit, each counted once: over 450 ms to the first token, or over 40 ms per output
    token (search.count_over's two definitions, request by request)."""
    return sum(1 for ft, lat, n in zip(result["ttfts"], result["latencies"], result["output_lens"])
               if ft * 1000 > slo_ms["ttft"] or (n > 1 and (lat - ft) / (n - 1) * 1000 > slo_ms["tpot"]))


def block_status(k, state):
    """(status, reason, server starts) of block k: done, failed twice, cut, skipped or not run; the starts count the
    block's attempts (two when it was run again)."""
    key = str(k)
    twice = key in state.get("blocks_retried", {})
    if k in state.get("blocks_done", []):
        return "done", None, 2 if twice else 1
    if key in state.get("blocks_failed", {}):
        return "failed twice", state["blocks_failed"][key], 2
    if key in state.get("blocks_cut", {}):
        reason = state["blocks_cut"][key]
        return "cut", reason, 0 if reason.startswith("not enough container time left to start") else 2 if twice else 1
    if key in state.get("blocks_skipped", {}):
        return "skipped", state["blocks_skipped"][key], 0
    return "not run", None, 0


def read_block(folder, name, k, spec, run, need_reports):
    """One finished block: (its levels read, the findings). A level read: its card (same_inputs), its record, and
    for a long level its counts again, its verdict, whether it counts and why not."""
    summary = _load(os.path.join(folder, name, "summary.json"), "%s/summary.json" % name)
    levels = summary["steps"]["levels"]
    report_path = os.path.join(folder, name, "check_report.json")
    checked = None
    if os.path.exists(report_path):
        checked = {lv["name"]: lv for lv in _load(report_path, report_path).get("levels", [])}
    elif need_reports:
        raise Refused("%s/check_report.json is missing (check_bench.py on every finished block)" % name)
    counts, lengths, either = {}, {}, {}
    for lv in levels:
        if lv.get("kind") != "long":
            continue
        result = load_result(os.path.join(folder, name, lv["name"] + ".json"), "%s/%s.json" % (name, lv["name"]))
        lengths[lv["name"]] = me.lengths_md5(result)
        try:
            counts[lv["name"]] = search.count_over(sc.client_times(result), SLO)
            either[lv["name"]] = count_either(sc.client_times(result), SLO)
        except (KeyError, ValueError, TypeError) as e:
            if lv.get("errors") == 0 and lv.get("client_on_time") is True and lv.get("rc") == 0:
                raise Refused("%s/%s.json cannot be counted request by request: %s" % (name, lv["name"], e))
    cards = me.block_cards(levels, lengths, dict(run, block=k, block_kind=spec["kind"]))
    out, findings = [], []
    for lv, card in zip(levels, cards):
        findings += ["block %d %s: %s" % (k, lv["name"], f) for f in card["findings"]]
        rec = {"block": k, "block_kind": spec["kind"], "name": lv["name"], "kind": lv.get("kind"),
               "role": lv.get("role"), "m": lv.get("sec_multiplier"), "card": card, "counts": None, "holds": None,
               "recorded": {}, "over_either": None,
               "counted": False, "why_not": None, "freeze": (lv.get("freeze") or {}).get("verdict"),
               "not_judged": lv.get("not_judged"), "lag_ms": lv.get("lag_ms"),
               "rate": lv["num_prompts"] / lv["seconds"] if lv.get("seconds") else None}
        if lv.get("kind") == "long":
            if lv.get("role") not in ROLES_OF[spec["kind"]]:
                findings.append("block %d %s: a long level of role %s in a block of kind %s"
                                % (k, lv["name"], lv.get("role"), spec["kind"]))
            if not (lv.get("errors") == 0 and lv.get("client_on_time") is True and lv.get("rc") == 0):
                rec["why_not"] = "not judged (%s)" % (lv.get("not_judged") or (
                    "errors" if lv.get("errors") or lv.get("rc") != 0 else "late client"))
            else:
                rec["counts"], rec["over_either"] = counts[lv["name"]], either[lv["name"]]
                rec["recorded"] = {key: lv[key] for key in rec["counts"] if lv.get(key) is not None}
                rec["holds"] = search.holds(rec["counts"], SLO, "long")
                if "holds" in lv and lv["holds"] is not rec["holds"]:
                    raise Refused("%s/%s: its recorded verdict is not the one the holding rule gives here (search.py)"
                                  % (name, lv["name"]))
                c = (checked or {}).get(lv["name"])
                if checked is not None and (not c or c.get("C1") is not True or c.get("C2") is not True):
                    rec["why_not"] = "not C1 and C2 in check_report.json"
                elif run["kv"] and not rc.judge(lv["num_prompts"], lv.get("router_kv"))[0]:
                    rec["why_not"] = NOT_K
                else:
                    rec["counted"] = True
        out.append(rec)
    return out, findings, summary


def rate_runs(levels):
    """The runs the rate rule reads among the levels read of one machine: the counted long levels of the roles search,
    margin and exit in the blocks of the kinds search, search4, margin and exit; in a search block, the last counted
    attempt of each load. Each level left out gets its reason (why_not)."""
    runs = []
    for k in sorted({lv["block"] for lv in levels}):
        mine = [lv for lv in levels if lv["block"] == k and lv["kind"] == "long"]
        kept = []
        for lv in mine:
            if not lv["counted"]:
                continue
            if lv["block_kind"] not in RATE_KINDS:
                lv["why_not"] = "a block of kind %s is not read by the rate rule" % lv["block_kind"]
            elif lv["role"] not in RATE_ROLES:
                lv["why_not"] = "a level of role %s is not read by the rate rule" % lv["role"]
            else:
                kept.append(lv)
        last = {}
        for lv in kept:
            if lv["role"] == "search":
                if lv["m"] in last:
                    last[lv["m"]]["why_not"] = "an earlier attempt of its load in the search"
                last.pop(lv["m"], None)
                last[lv["m"]] = lv
        runs += [lv for lv in kept if lv["role"] != "search" or last.get(lv["m"]) is lv]
    return [{"block": lv["block"], "block_kind": lv["block_kind"], "name": lv["name"], "role": lv["role"],
             "m": lv["m"], "holds": lv["holds"], "completed": lv["counts"]["completed"],
             "over_tpot": lv["counts"]["over_tpot"], "over_ttft": lv["counts"]["over_ttft"],
             "over_either": lv["over_either"], "rate": lv["rate"], "card": lv["card"]} for lv in runs]


def judged_runs(levels):
    """The runs as the container counts them when it decides its search's walk and its exit door
    (modal_cost.counted_levels): every judged long level of the roles the rate rule reads, whatever check_report.json
    says of C1 and C2 afterwards; in a search, the last judged attempt of each load."""
    return rate_runs([dict(lv, counted=lv["kind"] == "long" and lv["holds"] is not None) for lv in levels])


def _pair_of(loads):
    return None if not loads else {"first": loads.get("L"), "second": loads.get("Lp"), "door": loads.get("Lpp")}


def control(machine, state, settings, summaries):
    """The pair, the stop after the search and the door read again from the levels, against what the container decided:
    fills machine["search"], machine["pair"], machine["door"] and returns the findings."""
    findings = []
    runs, blocks = judged_runs(machine["levels"]), machine["blocks"]
    written = _pair_of(settings.get("margin_loads") or state.get("margin_loads"))
    step4 = state.get("step4") or {}
    searches = [b for b in blocks if b["kind"] in ("search", "search4")]
    machine["search"] = None
    if len(searches) > 1:
        findings.append("more than one search block: %s" % [b["block"] for b in searches])
    if searches and searches[0]["kind"] == "search4" and searches[0]["status"] == "done":
        k = searches[0]["block"]
        start, floor = search_loads(settings)
        w = walk([(r["m"], r["holds"]) for r in runs if r["block"] == k and r["role"] == "search"], start)
        machine["search"] = w
        findings += ["block %d: %s" % (k, f) for f in w["findings"]]
        mine = pair(w["L_r"], floor) if w["status"] != "unfinished" else None
        rec = summaries[k].get("search4") or {}
        if (rec.get("L_r"), rec.get("status")) != (w["L_r"], w["status"]):
            findings.append("block %d: the container wrote L_r %s (%s), the levels give L_r %s (%s)"
                            % (k, rec.get("L_r"), rec.get("status"), w["L_r"], w["status"]))
        if _pair_of(rec.get("pair")) != mine:
            findings.append("block %d: the container wrote the pair %s, the levels give %s" % (k, rec.get("pair"),
                                                                                                mine))
        if step4.get("search4") != summaries[k].get("search4"):
            findings.append("state.json's search4 is not block %d's" % k)
        if written != mine:
            findings.append("the margin loads the machine ran with are %s, the levels give %s" % (written, mine))
        stopped = bool(step4.get("stop_after_search"))
        if stopped != (mine is None):
            findings.append("the container %s after its search, the levels say it %s"
                            % ("stopped" if stopped else "went on", "stops" if mine is None else "goes on"))
        machine["pair"] = mine
    else:  # step 2's search, a machine of margin blocks only, or a search that did not finish: the pair as written
        machine["pair"] = written
    p = machine["pair"]
    margins = [b for b in blocks if b["kind"] in ("margin", "exit")]
    if p is None:
        ran = [b["block"] for b in margins if b["status"] != "skipped"]
        if ran:
            findings.append("no margin pair, yet margin or exit blocks were not skipped: %s" % ran)
        machine["door"] = None
        return findings
    for b in margins:
        if b["status"] != "done":
            continue
        mine = sorted((lv["m"], lv["card"]["origin_place"]) for lv in machine["levels"]
                      if lv["block"] == b["block"] and lv["kind"] == "long" and lv["holds"] is not None
                      and lv["role"] in RATE_ROLES)
        want = sorted([(p["first"], PLACES["first"]), (p["second"], PLACES["second"])] if b["kind"] == "margin"
                      else [(p["door"], PLACES["door"])])
        if mine != want:
            findings.append("block %d (%s): its judged levels (load, place of origin) are %s, the pair gives %s"
                            % (b["block"], b["kind"], mine, want))
    opened = bool(settings.get("door_open")) or door_open(runs, p["second"])
    machine["door"] = {"load": p["door"], "open": opened}
    if "door_open" in state and state["door_open"] is not opened:
        findings.append("the container wrote the exit door %s, the runs say %s"
                        % ("open" if state["door_open"] else "closed", "open" if opened else "closed"))
    exits = [b for b in blocks if b["kind"] == "exit"]
    shut = [b["block"] for b in exits if b["status"] == "skipped" and str(b["reason"]).startswith(DOOR_CLOSED)]
    if opened and shut and "end" in state:  # skipped for another reason: a decision (read_machine), not a finding
        findings.append("the exit door is open, yet exit blocks were skipped: %s" % shut)
    if not opened and any(b["status"] != "skipped" for b in exits) and "end" in state:
        findings.append("the exit door is closed, yet exit blocks were not skipped: %s"
                        % [b["block"] for b in exits if b["status"] != "skipped"])
    return findings


def read_machine(folder, need_reports=True):
    """The reading of one machine from its run folder (the module's docstring). Returns a dict: run_id,
    cpu_fingerprint_s, gpus, trace_md5, remedies (the remedy its settings name for the setups of its blocks),
    first_machine (the run a second machine's settings name), blocks, levels (every level of the finished blocks, with
    its card), runs (those the rate rule reads), f_r, search, pair, door, findings (where the reading and the container
    differ), decisions (what must be decided by hand before the machine is ranked), notes."""
    state = _load(os.path.join(folder, "state.json"), "%s/state.json" % folder)
    settings = _load(os.path.join(folder, "settings.json"), "%s/settings.json" % folder)
    if settings.get("slo_ms") != SLO:
        raise Refused("%s: the SLO of its settings is not 450 ms and 40 ms" % state.get("run_id"))
    containers = state.get("containers") or []
    if not containers:
        raise Refused("%s: no container in its state.json" % state.get("run_id"))
    first = containers[0]
    machine = {"folder": folder, "run_id": state["run_id"], "cpu_fingerprint_s": first.get("cpu_fingerprint_s"),
               "gpus": first.get("gpus"), "trace_md5": settings.get("trace_md5"), "blocks": [], "levels": [],
               "findings": [], "decisions": [], "notes": [],
               "remedies": sorted({str((settings.get("setups") or {}).get(spec["setup"], {}).get("remedy"))
                                   for spec in settings["schedule"]}),
               "first_machine": (settings.get("step4") or {}).get("first_machine")}
    fp = first.get("cpu_fingerprint_s")
    if isinstance(fp, bool) or not isinstance(fp, (int, float)) or fp >= FAST_CPU_S:
        machine["findings"].append("cpu_fingerprint_s %s: not a fast processor (fast below %.2f)"
                                   % (fp, FAST_CPU_S))
    if len(containers) != 1:
        machine["decisions"].append("started again by Modal (%d containers)" % len(containers))
    if "end" not in state:
        machine["decisions"].append("its container did not end: only its finished blocks are read")
    run = {"run_id": state["run_id"], "cpu_fingerprint_s": first.get("cpu_fingerprint_s"),
           "trace_md5": settings.get("trace_md5"), "sets": settings["texts"]["sets"],
           "kv": (settings.get("router") or {}).get("policy") == rc.POLICY}
    starts, summaries, odd = 0, {}, {}
    stop4 = (state.get("step4") or {}).get("stop_after_search")
    for k, spec in enumerate(settings["schedule"]):
        if spec["kind"] not in ROLES_OF:
            raise Refused("%s: block %d is of an unknown kind, %s" % (state["run_id"], k, spec["kind"]))
        status, reason, attempts = block_status(k, state)
        starts += attempts
        block = {"block": k, "kind": spec["kind"], "setup": spec["setup"], "status": status, "reason": reason,
                 "start_rank": starts if attempts else None}
        machine["blocks"].append(block)
        if status == "done":
            name = "block_%02d_%s" % (k, spec["setup"])
            levels, findings, summaries[k] = read_block(folder, name, k, spec, dict(run, start_rank=starts),
                                                        need_reports)
            machine["levels"] += levels
            machine["findings"] += findings
            in_state = state.get("block_levels", {}).get(str(k))
            mine = {}
            for lv in levels:
                if lv["kind"] == "long":
                    mine.setdefault(lv["role"], []).append({"name": lv["name"], "m": lv["m"], "holds": lv["holds"]})
            theirs = {role: [{key: x.get(key) for key in ("name", "m", "holds")} for x in lvs]
                      for role, lvs in (in_state or {}).items()}
            if in_state is not None and theirs != mine:
                machine["findings"].append("block %d: state.json's long levels are not its summary's" % k)
        elif status in ("failed twice", "cut"):
            what = ("its numbers are not measured" if spec["kind"] == "inquiry" else "its runs are missing")
            machine["decisions"].append("block %d (%s) is lost (%s: %s): %s" % (k, spec["kind"], status, reason, what))
        elif status == "skipped" and not (str(reason).startswith(DOOR_CLOSED) or (stop4 and reason == stop4)):
            odd.setdefault(reason, []).append("%d (%s)" % (k, spec["kind"]))
        elif status == "not run" and "end" in state:
            machine["findings"].append("block %d is neither finished, nor failed twice, nor cut, nor skipped" % k)
    for lv in machine["levels"]:
        if lv["kind"] == "long" and lv["why_not"] == "not C1 and C2 in check_report.json":
            machine["decisions"].append("block %d %s is not C1 and C2: the level does not count" % (lv["block"],
                                                                                                    lv["name"]))
        if lv["kind"] == "long" and lv["why_not"] == NOT_K:
            machine["decisions"].append("block %d %s is not K: the level does not count" % (lv["block"], lv["name"]))
        if lv["counts"] is not None and any(lv["counts"][key] != n for key, n in lv["recorded"].items()):
            machine["notes"].append("block %d %s: the container recorded %s, the count made here gives %s"
                                    % (lv["block"], lv["name"], lv["recorded"], lv["counts"]))
        if lv["freeze"] == "ENGINE_ONLY_STOP":
            machine["notes"].append("block %d %s: a stop of the engine alone (the level counts)" % (lv["block"],
                                                                                                    lv["name"]))
    for reason, skipped in odd.items():
        machine["decisions"].append("blocks %s were skipped by the container (%s)" % (", ".join(skipped), reason))
    for key, why in sorted(state.get("blocks_retried", {}).items(), key=lambda kv: int(kv[0])):
        (machine["decisions"] if "not judged twice" in why else machine["notes"]).append(
            "block %s failed once and was run again (%s)" % (key, why))
    frozen = ["block %d %s" % (lv["block"], lv["name"]) for lv in machine["levels"]
              if lv["freeze"] == "FREEZE" or lv["not_judged"] == "freeze"]
    read = {"block_%02d_%s" % (b["block"], b["setup"]) for b in machine["blocks"] if b["status"] == "done"}
    for d in sorted(os.listdir(folder)):  # the first attempts set aside, the blocks that failed twice
        path = os.path.join(folder, d, "summary.json")
        if d.startswith("block_") and d not in read and os.path.exists(path):
            frozen += ["%s %s" % (d, lv.get("name")) for lv in _load(path, path).get("steps", {}).get("levels", [])
                       if (lv.get("freeze") or {}).get("verdict") == "FREEZE" or lv.get("not_judged") == "freeze"]
    if len(frozen) >= 2:
        machine["decisions"].append("%d frozen levels on this machine (%s): said before the ranking" % (
            len(frozen), ", ".join(frozen)))
    machine["runs"] = rate_runs(machine["levels"])
    machine["f_r"] = f_r(machine["runs"])
    machine["findings"] += control(machine, state, settings, summaries)
    machine["agrees"] = not machine["findings"]
    return machine


def describe(machine):
    """The reading of a machine as lines of text: the processor's fingerprint at the head, the blocks, every long
    level with its counts, the lag of its client's sends and its marks, F_r, the pair and the door, the findings and
    the decisions."""
    f = machine["f_r"]
    out = ["%s: cpu_fingerprint_s %s" % (machine["run_id"], machine["cpu_fingerprint_s"]),
           "blocks: " + "; ".join("%d %s %s%s" % (b["block"], b["kind"], b["status"], "" if b["start_rank"] is None
                                                  else " (start %d)" % b["start_rank"]) for b in machine["blocks"]),
           "| block | level | role | load (m) | requests/s | held | over 40 ms per output token | over 450 ms to the "
           "first token | client lag p99, max (ms) | read by the rate rule | marks |", "|" + "---|" * 11]
    in_rate = {(r["block"], r["name"]) for r in machine["runs"]}
    for lv in machine["levels"]:
        if lv["kind"] != "long":
            continue
        c = lv["counts"] or {}
        lag = lv["lag_ms"] or {}
        out.append("| %d | %s | %s | %g | %s | %s | %s | %s | %s, %s | %s | %s |" % (
            lv["block"], lv["name"], lv["role"], lv["m"], "-" if lv["rate"] is None else "%.1f" % sc.down(lv["rate"]),
            "-" if lv["holds"] is None else "yes" if lv["holds"] else "no", c.get("over_tpot", "-"),
            c.get("over_ttft", "-"), lag.get("p99", "-"), lag.get("max", "-"),
            "yes" if (lv["block"], lv["name"]) in in_rate else "no: %s" % lv["why_not"], me.mark(lv["card"])))
    out.append("F_r: %s (%s); lightest load that failed: %s; runs held per load: %s" % (
        "none" if f["m"] is None else "m = %g" % f["m"], f["status"],
        "none" if f["lightest_failed"] is None else "m = %g" % f["lightest_failed"],
        ", ".join("%g: %d of %d" % (m, held, n) for m, (n, held) in f["loads"].items())))
    if machine["search"]:
        l_r = machine["search"]["L_r"]
        out.append("search: L_r %s (%s)" % ("none" if l_r is None else "m = %g" % l_r, machine["search"]["status"]))
    p = machine["pair"]
    if p is None:
        out.append("pair: none (the machine stops after its search)" if machine["search"] else
                   "pair: none (no search read again here and no margin loads written)")
    else:
        out.append("pair: (%g, %g); exit door at m = %g, %s" % (p["first"], p["second"], p["door"],
                                                                "open" if machine["door"]["open"] else "closed"))
    out += ["finding: " + x for x in machine["findings"]]
    out += ["to decide: " + x for x in machine["decisions"]]
    out += ["note: " + x for x in machine["notes"]]
    out.append("the reading agrees with what the container decided" if machine["agrees"] else
               "the reading has %d findings: it DOES NOT agree with the files or with what the container decided"
               % len(machine["findings"]))
    return out


def main(argv):
    args = [a for a in argv if a != "--no-check-reports"]
    if len(args) != 1:
        print("usage: python3 -I -B rules.py <run folder> [--no-check-reports]")
        return 2
    try:
        machine = read_machine(args[0], need_reports="--no-check-reports" not in argv)
    except (Refused, OSError, KeyError, ValueError, TypeError) as e:
        print("rules.py: nothing read: %s: %s" % (type(e).__name__, e))
        return 2
    print("\n".join(describe(machine)))
    return 0 if machine["agrees"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
