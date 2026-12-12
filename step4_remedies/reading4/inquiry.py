"""serve-ladder step4_remedies/reading4: inquiry.py, the two readings of the inquiry block of the chunks' machine, on
the lines the step recorder wrote (the plugin of step 3). It imports step 3's analysis as it is (analyze_tail.py,
gap_tables.py, remedies_rule.py) and reads the run folder with rules.py.

Usage: PYTHONDONTWRITEBYTECODE=1 python3 -I -B inquiry.py <the run folder of the chunks' machine> [--no-check-reports]
Prints the two readings; exit code 0 when no step reads more than S tokens, 1 when a step does, 2 when the folder
cannot be read as asked.

1. The step-by-step check (step_check): over every step of the block's two copies, the warm-up's included (the
   option holds for the server), the most prompt tokens read in one step and the number of steps that read more than
   S: it must be 0. S is the size the run's settings give the block's setup
   (setups[...]["expected_args_extra"]["max_num_scheduled_tokens"]), never typed. "Reads" is taken at its
   word: the prompt tokens read in the step (the answers' tokens apart); the tokens of the step in all (the plugin's
   count) are printed beside, with the steps over S by that count, and judge nothing. A step with an entry that
   cannot be read proves nothing: the check then does not hold. No step read: refused.
2. The three numbers of the vLLM patch held in reserve (condition), at the level at 9.42 only, with step 3's
   definitions: over the measured mixed steps of the level (the steps gap_tables.mixed_steps_by_size takes: prompt
   tokens read and at least one answer, a "g" line, a measured idle),
     the median of idle / (idle + busy), with its mark: at least 19 %;
     the 95th percentile of idle + busy, with its mark: above 40 ms;
     the long gaps of the list above 40 ms that fall on a mixed step, with their mark: at least one (the list is
     step 3's: the 1 % slowest requests by time per output token; step 3's a, every long gap of the list on a
     mixed step, is printed beside and must equal remedies_rule.numbers' on the level's tables).
   The patch is considered in every case after the chunks' machine, with its price and
   these numbers, given for information: they are printed with the marks they reach and filter nothing (the
   marks were first the branches of a condition, hence the function's name). In practice the first mark is out
   of reach of the plugin's numbers: idle is the GPU's wait between two steps, and the GPU waits for the CPU inside
   the steps (over the 7,025 mixed steps of step 3's three levels with the plugin, at most 2.6 %; the nsys trace
   saw 44 to 57 % of wait inside the steps that read 1,024 prompt tokens or fewer).
The level read is the counted level at 9.42 of the machine's one finished inquiry block (rules.read_machine: judged,
C1 and C2); a machine whose reading does not agree with its container (a processor that is not fast, ...) is refused.

The result files hold the model's answers (generated_texts): step 3's readers load them, nothing here prints them.
"""
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "step3_tail"))
sys.path.insert(0, HERE)
import analyze_tail as at  # noqa: E402  (step 3's readers of the plugin's files)
import gap_tables  # noqa: E402  (step 3's tables: the tokens of a step, the level's analysis)
import remedies_rule  # noqa: E402  (a, the long gaps of the list on a mixed step)
import rules  # noqa: E402

LOAD = 9.42  # the level the condition is read at: 4.8 requests per second
SHARE_MIN = 0.19  # the median of idle / (idle + busy) of the mixed steps at or above this: the grid's step
SUM_MAX_MS = 40.0  # the 95th percentile of idle + busy of the mixed steps above this


class Refused(Exception):
    """The folder cannot be read as the inquiry block of the chunks' machine."""


def step_check(engines, size):
    """The step-by-step check over every step of the copies: {"size", "steps", "max_read", "over_read" (the steps
    that read more than `size` prompt tokens: must be 0), "max_in_all", "over_in_all" (beside: all the tokens of
    the step), "unreadable" (the steps with an entry that cannot be read), "holds"}."""
    steps = [st for _, eng in sorted(engines.items()) for st in eng["steps"].values()]
    if not steps:
        raise Refused("no step read: the check proves nothing")
    read, in_all = [st.prefill for st in steps], [gap_tables.step_tokens(st) for st in steps]
    out = {"size": size, "steps": len(steps), "max_read": max(read), "over_read": sum(1 for x in read if x > size),
           "max_in_all": max(in_all), "over_in_all": sum(1 for x in in_all if x > size),
           "unreadable": sum(1 for st in steps if st.unknown)}
    out["holds"] = out["over_read"] == 0 and out["unreadable"] == 0
    return out


def mixed_steps(engines, ranks):
    """The measured mixed steps of a level, as gap_tables.mixed_steps_by_size takes them: [(busy, idle)] in seconds.
    ranks: per copy, the steps of the level (analyze_tail.level_ranks)."""
    out = []
    for g, eng in sorted(engines.items()):
        for k in sorted(ranks[g]):
            st = eng["steps"][k]
            if st.unknown or not st.prefill or not st.decode:
                continue
            if k not in eng["gpu"] or eng["gpu"][k][1] is None:
                continue
            out.append((eng["gpu"][k][0], eng["gpu"][k][1]))
    return out


def long_gaps_on_mixed(long_gaps, over_ms=None):
    """The long gaps of the list (step 3's table A, "long_gaps") that fall on a mixed step and, when over_ms is
    given, last more than over_ms."""
    return sum(1 for g in long_gaps if g["mixed_steps"] and (over_ms is None or g["gap_ms"] > over_ms))


def long_gaps_elsewhere(long_gaps, over_ms):
    """The long gaps of the list that last more than over_ms and fall on no mixed step: beside the first number, which
    could go down while they go up."""
    return sum(1 for g in long_gaps if not g["mixed_steps"] and g["gap_ms"] > over_ms)


def condition(mixed, a, a40):
    """The three numbers of the vLLM patch on the measured mixed steps [(busy, idle)] of the level, on a, the long
    gaps of the list that fall on a mixed step (beside), and on a40, those of them above 40 ms: {"mixed_steps",
    "median_idle_share", "p95_idle_plus_busy_ms", "a", "a_over_40_ms", "branches": which of the three marks is
    reached, "met": whether one is}. For information: the patch is considered whatever they say."""
    shares = [idle / (idle + busy) for busy, idle in mixed if idle + busy > 0]
    if not shares:
        raise Refused("no measured mixed step at this level: the patch's numbers are not read")
    median = statistics.median(shares)
    p95 = at.percentile(sorted(busy + idle for busy, idle in mixed), 95) * 1e3
    branches = {"median_idle_share": median >= SHARE_MIN, "p95_idle_plus_busy": p95 > SUM_MAX_MS,
                "long_gap_over_40_ms_on_a_mixed_step": a40 >= 1}
    return {"mixed_steps": len(shares), "median_idle_share": median, "p95_idle_plus_busy_ms": p95, "a": a,
            "a_over_40_ms": a40, "branches": branches, "met": any(branches.values())}


def block_readings(block, level_name, size):
    """The two readings on one block folder: the step check on all its steps, the condition at the level named
    (step 3's analysis of that level, as gap_tables.py runs it)."""
    try:
        _, levels, clients, steps_files, finished_files = at.inventory(block, False)
        engines = {g: at.load_engine(os.path.join(block, n), g) for n, g in steps_files}
        apis = [at.load_api(os.path.join(block, n), g) for n, g in finished_files]
    except (at.InputError, OSError) as e:
        raise Refused("the block folder lacks what step 3's analysis needs: %s" % e)
    level = [lv for lv in levels if lv["name"] == level_name]
    if len(level) != 1:
        raise Refused("the block's summary has no level %s" % level_name)
    doc, _ = gap_tables.analyse(level[0], clients[level_name], engines, apis, at.read_limits(block),
                                os.path.basename(os.path.normpath(block)))
    if not doc["all_checks_hold"]:
        raise Refused("step 3's analysis of %s does not hold its checks (%s): the patch's numbers are not read"
                      % (level_name, doc["no_table_reason"]))
    a_of, _ = at.server_names(level_name, engines, apis)
    ranks = at.level_ranks(engines, at.level_numbers(engines, a_of))
    gaps, a = doc["table_a"]["long_gaps"], remedies_rule.numbers(doc)["a"]
    if long_gaps_on_mixed(gaps) != a:
        raise Refused("the long gaps on a mixed step (%d) are not step 3's a (%d)" % (long_gaps_on_mixed(gaps), a))
    return {"block": os.path.basename(os.path.normpath(block)), "level": level_name,
            "step_check": step_check(engines, size), "elsewhere_over_40_ms": long_gaps_elsewhere(gaps, SUM_MAX_MS),
            "condition": condition(mixed_steps(engines, ranks), a, long_gaps_on_mixed(gaps, SUM_MAX_MS))}


def chunk_size_of(settings, setup):
    """S, as the run's settings give it to the setup; refused when they give none."""
    size = (((settings.get("setups") or {}).get(setup) or {}).get("expected_args_extra") or {}).get(
        "max_num_scheduled_tokens")
    if type(size) is not int or size <= 0:
        raise Refused("the settings give the setup %s no max_num_scheduled_tokens: not the chunks' inquiry block"
                      % setup)
    return size


def inquiry_level(machine):
    """(the machine's one finished inquiry block, the name of its counted level at 9.42); refused otherwise."""
    if machine["findings"]:
        raise Refused("the reading of %s does not agree with what its container decided (%s)"
                      % (machine["run_id"], "; ".join(machine["findings"][:3])))
    blocks = [b for b in machine["blocks"] if b["kind"] == "inquiry" and b["status"] == "done"]
    if len(blocks) != 1:
        raise Refused("%s: one finished inquiry block is needed, %d found" % (machine["run_id"], len(blocks)))
    levels = [lv["name"] for lv in machine["levels"] if lv["block"] == blocks[0]["block"] and lv["kind"] == "long"
              and lv["m"] == LOAD and lv["counted"]]
    if len(levels) != 1:
        raise Refused("%s: one counted level at m = %g is needed in its inquiry block, %d found"
                      % (machine["run_id"], LOAD, len(levels)))
    return blocks[0], levels[0]


def read(folder, need_reports=True):
    """The two readings of the inquiry block of the chunks' machine, from its run folder."""
    machine = rules.read_machine(folder, need_reports)
    block, level_name = inquiry_level(machine)
    settings = rules._load(os.path.join(folder, "settings.json"), "%s/settings.json" % folder)
    size = chunk_size_of(settings, block["setup"])
    out = block_readings(os.path.join(folder, "block_%02d_%s" % (block["block"], block["setup"])), level_name, size)
    return dict(out, run_id=machine["run_id"], cpu_fingerprint_s=machine["cpu_fingerprint_s"])


def describe(r):
    s, c = r["step_check"], r["condition"]
    met = [name for name, yes in c["branches"].items() if yes]
    text = ["%s, %s" % (r["block"], r["level"]),
            "step-by-step check, S = %d: %d steps; most prompt tokens read in a step: %d; steps that read more than "
            "S: %d; steps with an entry that cannot be read: %d: %s" % (
                s["size"], s["steps"], s["max_read"], s["over_read"], s["unreadable"],
                "holds" if s["holds"] else "DOES NOT HOLD"),
            "beside (not judged): most tokens of a step in all: %d; steps of more than S tokens in all: %d" % (
                s["max_in_all"], s["over_in_all"]),
            "the vLLM patch (considered in every case; these numbers are for information), at m = %g, "
            "on %d measured mixed steps: median of idle / (idle + busy) %.1f %% (mark: 19 %% or more); 95th "
            "percentile of idle + busy %.1f ms (mark: above 40 ms); long gaps of the list on a mixed step: %d, of "
            "them above 40 ms: %d (mark: 1 or more): %s" % (
                LOAD, c["mixed_steps"], 100 * c["median_idle_share"], c["p95_idle_plus_busy_ms"], c["a"],
                c["a_over_40_ms"],
                "marks reached: %s" % ", ".join(met) if c["met"] else "no mark reached")]
    if r.get("elsewhere_over_40_ms") is not None:
        text.append("beside (not judged): long gaps of the list above 40 ms that are not on a mixed step: %d"
                    % r["elsewhere_over_40_ms"])
    return text


def main(argv):
    args = [a for a in argv if a != "--no-check-reports"]
    if len(args) != 1:
        print("usage: python3 -I -B inquiry.py <the run folder of the chunks' machine> [--no-check-reports]")
        return 2
    try:
        r = read(args[0], need_reports="--no-check-reports" not in argv)
    except (Refused, rules.Refused, OSError, ValueError, KeyError, TypeError) as e:
        print("inquiry.py: nothing read: %s: %s" % (type(e).__name__, e))
        return 2
    print("%s: cpu_fingerprint_s %s" % (r["run_id"], r["cpu_fingerprint_s"]))
    print("\n".join(describe(r)))
    return 0 if r["step_check"]["holds"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
