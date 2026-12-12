"""serve-ladder step4_remedies/reading4: the tests of routing_choices.py (the control K of a run behind the router's
rule kv_aware), on run folders fabricated here, by hand: the files a container leaves that the control reads
(settings.json, and per block summary.json and the result file of each level). Nothing here is a measure.

Usage: PYTHONDONTWRITEBYTECODE=1 python3 -I -B test_routing_choices.py <scratch folder that does not exist>
Prints one line per check ("ok" or "FAILED") and the counts; exit code 0 when every check holds and every planted
defect is seen.

The cases: a level whose every request has its choice (n + 4 choices, all counted: K holds); the client's four extra
requests without tokens (K holds); no extra request written (K holds); one choice missing (K1 fails); more than n + 4
choices, as a count taken from the log's start (K1 fails); a request of the level routed without its tokens (K2
fails); a judged level without the record (fails); the warm-up level, never judged; a block set aside, printed and
left out of the verdict; a run under another rule, a folder without a judged level, a folder without settings
(refused); the shares per copy; the program's exit codes and its printed lines.

Planted defects: each one is a change of routing_choices.py's text, loaded as a module; the checks it aims at must
then fail.
"""
import contextlib
import io
import json
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import routing_choices  # noqa: E402

RESULTS, QUIET = [], [False]
URLS = ("http://127.0.0.1:8001", "http://127.0.0.1:8002")
SETUP = "nvidia-nvfp4-2x1-chunk1024-kv"


def check(name, ok, *details):
    RESULTS.append((name, bool(ok)))
    if not QUIET[0]:
        print("%-118s %s %s" % (name[:118], "ok" if ok else "FAILED", " ".join(str(d)[:300] for d in details)))


def refused(call, *words):
    try:
        call()
    except Exception as e:  # noqa: BLE001  (a planted defect's module has its own Refused class)
        return type(e).__name__ == "Refused" and all(w in str(e) for w in words)
    return False


def record(n, extra=4, missing=0, other=None, split=(0.5, 0.5), tokens=1800):
    """A level's router_kv: n + extra choices, `missing` of them without tokens, shared between the two copies."""
    d = n + extra
    outcomes = {"unverified_identity": d - missing - sum((other or {}).values())}
    if missing:
        outcomes["missing_tokens"] = missing
    outcomes.update(other or {})
    first = int(round(d * split[0]))
    workers = {URLS[0]: {"decisions": first, "input_tokens": first * tokens, "new_prefill_tokens": first * tokens},
               URLS[1]: {"decisions": d - first, "input_tokens": (d - first) * tokens,
                         "new_prefill_tokens": (d - first) * tokens}}
    return {"decisions": d, "outcomes": dict(sorted(outcomes.items())), "workers": workers}


def level(name, n, kv, role="search", kind="long", lines=()):
    out = {"name": name, "kind": kind, "role": role, "num_prompts": n, "sec_multiplier": 4.76}
    if kv is not None:
        out["router_kv"] = kv
        out["router_lines"] = list(lines)
    return out


def write_run(folder, blocks, policy="kv_aware", settings=True):
    """A run folder: blocks = {block folder's name: [levels]}; each level gets its result file."""
    os.makedirs(folder)
    if settings:
        with open(os.path.join(folder, "settings.json"), "w", encoding="utf-8") as f:
            json.dump({"name": "fake", "router": {"policy": policy, "version": "0.1.17"}}, f)
    for name, levels in blocks.items():
        os.makedirs(os.path.join(folder, name))
        with open(os.path.join(folder, name, "summary.json"), "w", encoding="utf-8") as f:
            json.dump({"setup": SETUP, "steps": {"levels": levels}}, f)
        for lv in levels:
            with open(os.path.join(folder, name, lv["name"] + ".json"), "w", encoding="utf-8") as f:
                json.dump({"num_prompts": lv["num_prompts"], "total_input_tokens": lv["num_prompts"] * 1800}, f)
    return folder


def run_main(c, folder):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        rc = c.main([folder])
    return rc, out.getvalue().splitlines()


def suite(c, scratch, tag):
    made = [0]

    def run(blocks, **kw):
        made[0] += 1
        return write_run(os.path.join(scratch, "%s_%02d" % (tag, made[0])), blocks, **kw)

    warm = level("warmup_01_m4", 656, None, role="warmup", kind="warmup")
    block = "block_00_" + SETUP
    # the pure rule
    check("K holds: n + 4 choices, all of them counted the request's tokens", c.judge(4000, record(4000)) == (True, None))
    check("K holds: the client's four extra requests carry no tokens (4,000 counted of 4,004)",
          c.judge(4000, record(4000, missing=4)) == (True, None))
    check("K holds: no extra request written (4,000 choices for 4,000 requests)",
          c.judge(4000, record(4000, extra=0)) == (True, None))
    ok, why = c.judge(4000, record(4000, extra=-1))
    check("K1 fails: one choice missing (3,999 for 4,000 requests)", ok is False and why.startswith("K1: 3999 choices"),
          why)
    ok, why = c.judge(4000, record(4000, extra=5))
    check("K1 fails: 4,005 choices, more than the level's requests and the client's four",
          ok is False and why.startswith("K1: 4005 choices, more than"), why)
    ok, why = c.judge(4000, record(4000, extra=660))
    check("K1 fails: the choices of the warm-up counted with the level's (a count from the log's start)",
          ok is False and why.startswith("K1: 4660 choices"), why)
    ok, why = c.judge(4000, record(4000, missing=5))
    check("K2 fails: a request of the level routed without its tokens (3,999 counted)",
          ok is False and why.startswith("K2: 3999 choices counted"), why)
    ok, why = c.judge(4000, record(4000, other={"prefix_cost": 5}))
    check("K2 fails: five choices with a prefix credit", ok is False and why.startswith("K2: 3999"), why)
    check("K fails without a record, or with a record that has no count",
          c.judge(4000, None) == (False, "no record of the router's choices")
          and c.judge(4000, {"outcomes": {}}) == (False, "no record of the router's choices")
          and c.judge(4000, {"decisions": "4004"})[0] is False)
    uneven = {"decisions": 4, "outcomes": {"unverified_identity": 4},
              "workers": {URLS[0]: {"decisions": 1, "input_tokens": 3000, "new_prefill_tokens": 3000},
                          URLS[1]: {"decisions": 3, "input_tokens": 1000, "new_prefill_tokens": 1000}}}
    check("the shares per copy, in percent: of the choices (one of four) and of the tokens (three quarters)",
          c.shares(uneven) == {URLS[0]: {"choices_pct": 25.0, "tokens_pct": 75.0},
                               URLS[1]: {"choices_pct": 75.0, "tokens_pct": 25.0}}
          and c.shares(None) == {} and c.shares({"workers": {}}) == {}, c.shares(uneven))
    # a run as the machine leaves it
    good = run({block: [warm, level("level_02_m4p76", 4000, record(4000)),
                        level("level_03_m4", 4000, record(4000, missing=4), lines=["WARN x"])],
                "block_01_" + SETUP: [warm, level("level_02_m4p76", 4000, record(4000), role="margin")]})
    got = c.read_run(good)
    check("a run whose three judged levels hold: the warm-up levels are not judged",
          [(lv["block"][:8], lv["level"], lv["holds"]) for lv in got]
          == [("block_00", "level_02_m4p76", True), ("block_00", "level_03_m4", True),
              ("block_01", "level_02_m4p76", True)], [(lv["level"], lv["holds"], lv["why"]) for lv in got])
    check("beside: the router's tokens, the client's, and the count of the router's warning lines",
          (got[0]["router_tokens"], got[0]["new_tokens"], got[0]["client_tokens"], got[0]["router_lines"],
           got[1]["router_lines"]) == (4004 * 1800, 4004 * 1800, 4000 * 1800, 0, 1), got[0]["router_tokens"])
    rc, lines = run_main(c, good)
    check("the program: exit code 0, one line per judged level and the verdict",
          rc == 0 and len(lines) == 4 and lines[-1] == "K: 3 judged levels in the blocks that count, 0 fail"
          and "K holds" in lines[0], rc, lines[-1:])
    bad = run({block: [warm, level("level_02_m4p76", 4000, record(4000)),
                       level("level_03_m4", 4000, record(4000, missing=9))]})
    rc, lines = run_main(c, bad)
    check("a level routed without its tokens: exit code 1, the level named",
          rc == 1 and lines[-1] == "K: 2 judged levels in the blocks that count, 1 fail: %s level_03_m4" % block
          and "K FAILS (K2: 3995 choices counted" in lines[1], rc, lines[-1:])
    norec = run({block: [warm, level("level_02_m4p76", 4000, None)]})
    rc, lines = run_main(c, norec)
    check("a judged level without the record: exit code 1", rc == 1 and "no record of the router's choices" in lines[0],
          rc, lines[:1])
    aside = run({block + ".failed-20261209-090000": [warm, level("level_02_m4p76", 4000, record(4000, extra=-7))],
                 block: [warm, level("level_02_m4p76", 4000, record(4000))]})
    rc, lines = run_main(c, aside)
    check("a block set aside is printed and does not count in the verdict",
          rc == 0 and lines[-1] == "K: 1 judged levels in the blocks that count, 0 fail"
          and any(", set aside" in l and "K FAILS" in l for l in lines), rc, lines[-1:])
    only_aside = run({block + ".failed-20261209-090000": [warm, level("level_02_m4p76", 4000, record(4000))]})
    check("a run whose only block was set aside: exit code 1 (nothing that counts holds)",
          run_main(c, only_aside)[0] == 1)
    # the refusals
    other = run({block: [warm, level("level_02_m4p76", 4000, None)]}, policy="power_of_two")
    check("a run under power_of_two is refused: there is no choice line to read",
          refused(lambda: c.read_run(other), "power_of_two, not kv_aware") and run_main(c, other)[0] == 2)
    empty = run({block: [warm]})
    check("a run without a judged level is refused", refused(lambda: c.read_run(empty), "no judged level")
          and run_main(c, empty)[0] == 2)
    nosettings = run({block: [warm, level("level_02_m4p76", 4000, record(4000))]}, settings=False)
    rc, lines = run_main(c, nosettings)
    check("a folder without settings.json: exit code 2, said", rc == 2 and lines[0].startswith(
        "routing_choices.py: refused: FileNotFoundError"), rc, lines[:1])
    check("the program without a folder: usage, exit code 2", run_main_args(c, []) == 2)


def run_main_args(c, args):
    with contextlib.redirect_stdout(io.StringIO()):
        return c.main(args)


PLANTS = [
    ("a missing choice not seen (K1's lower bound)", "    if d < n:", "    if False:"),
    ("too many choices not seen (K1's upper bound)", "    if d > n + EXTRA:", "    if False:"),
    ("a request routed without its tokens not seen (K2)", "    if counted < n:", "    if False:"),
    ("any outcome taken for a choice that counted the tokens",
     "(record.get(\"outcomes\") or {}).get(COUNTED, 0)", "sum((record.get(\"outcomes\") or {}).values())"),
    ("a level without the record passes",
     "    if not isinstance(record, dict) or not isinstance(record.get(\"decisions\"), int):\n"
     "        return False, \"no record of the router's choices\"",
     "    if not isinstance(record, dict) or not isinstance(record.get(\"decisions\"), int):\n"
     "        return True, None"),
    ("the client's extra requests counted as six", "EXTRA = 4  #", "EXTRA = 6  #"),
    ("a run under another rule read", "    if policy != POLICY:", "    if False:"),
    ("the warm-up level judged", "            if lv.get(\"role\") == \"warmup\":\n                continue\n", ""),
    ("a block set aside counted in the verdict",
     "    counted = [lv for lv in levels if not lv[\"set_aside\"]]", "    counted = list(levels)"),
    ("a failed level does not change the exit code", "    return 0 if ok else 1", "    return 0"),
    ("the verdict holds when nothing counts", "    return out, not failed and bool(counted)",
     "    return out, not failed"),
    ("the shares of the tokens taken from the choices",
     "\"tokens_pct\": round(100.0 * w[\"input_tokens\"] / tokens, 1) if tokens else None}",
     "\"tokens_pct\": round(100.0 * w[\"decisions\"] / choices, 1) if choices else None}"),
    ("the router's warning lines not counted", "\"router_lines\": len(lv.get(\"router_lines\") or [])})",
     "\"router_lines\": 0})"),
]


def mutated(old, new):
    path = os.path.join(HERE, "routing_choices.py")
    with open(path, encoding="utf-8") as f:
        src = f.read()
    mod = types.ModuleType("routing_choices_planted")
    mod.__file__ = path
    exec(compile(src.replace(old, new), path, "exec"), mod.__dict__)
    return mod


def main(argv):
    if len(argv) != 1 or os.path.lexists(argv[0]):
        print("usage: python3 -I -B test_routing_choices.py <scratch folder that does not exist>")
        return 2
    with open(os.path.join(HERE, "routing_choices.py"), encoding="utf-8") as f:
        src = f.read()
    lost = [label for label, old, _ in PLANTS if src.count(old) != 1]
    if lost:  # said before anything runs: a place that is not found would plant nothing
        print("planted defects whose place is not found once in routing_choices.py: %s" % "; ".join(lost))
        return 2
    os.makedirs(argv[0])
    suite(routing_choices, argv[0], "base")
    base = list(RESULTS)
    failed = [name for name, ok in base if not ok]
    held = {name for name, ok in base if ok}
    print("\nchecks: %d, failed: %d" % (len(base), len(failed)))
    missed = []
    for i, (label, old, new) in enumerate(PLANTS):
        del RESULTS[:]
        QUIET[0] = True
        try:
            suite(mutated(old, new), argv[0], "plant%02d" % i)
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
