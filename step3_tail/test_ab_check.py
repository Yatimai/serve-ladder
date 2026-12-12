"""serve-ladder step3_tail: the tests of ab_check.py, on fabricated run folders whose counts and means are chosen.

Usage: PYTHONDONTWRITEBYTECODE=1 python3 -I -B test_ab_check.py <empty scratch folder>
Prints one line per check and the counts; exit code 0 when every check holds and every planted defect is seen.

A fabricated run: a schedule of two margin blocks (with, then without the step recorder) and a block under nsys,
each margin block with a level at each of the two loads; a level's client file is built so that its requests over
each limit and its two means are exactly the numbers asked. The cases: the two levels read at both loads, in either
order of the blocks; the numbers of a level; a level not read (not sent as planned; other prompts sent; another text
set); levels that do not share one rate; a block that did not finish; plugin files where none is expected, or
missing; schedules that are not one block with and one without; the refusals.

Planted defects: each one is a change of ab_check.py's text, loaded as a module; the same checks must then fail.
"""
import contextlib
import io
import json
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ab_check  # noqa: E402

SLO = {"ttft": 450, "tpot": 40}
LOADS = {7.92: ("level_02_m7p92", 4005, 702.0, 2), 9.42: ("level_03_m9p42", 4000, 833.0, 3)}
RESULTS, QUIET = [], [False]


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    if not QUIET[0]:
        print("%s %s%s" % ("ok  " if ok else "FAIL", name, "" if ok or not detail else ": %s" % (detail,)))


def client_file(n, slow_tpot, slow_ttft, mean_tpot, mean_ttft, ones=5):
    """A client's result whose counts and means are the ones asked: 3 output tokens per request (1 for a few), the
    slow requests at 60 ms per output token and 500 ms to the first token."""
    multi = n - ones
    base_tpot = (mean_tpot * multi - 60.0 * slow_tpot) / (multi - slow_tpot) / 1000.0
    base_ttft = (mean_ttft * n - 500.0 * slow_ttft) / (n - slow_ttft) / 1000.0
    res = {"ttfts": [], "latencies": [], "output_lens": [], "itls": [], "completed": n}
    for i in range(n):
        one = i >= multi
        tpot = 0.060 if i < slow_tpot else base_tpot
        ttft = 0.5 if n - 1 - i < slow_ttft else base_ttft
        res["ttfts"].append(ttft)
        res["output_lens"].append(1 if one else 3)
        res["itls"].append([] if one else [tpot, tpot])
        res["latencies"].append(ttft if one else ttft + 2 * tpot)
    return res


def level(m, numbers, **over):
    name, n, seconds, place = LOADS[m]
    lv = {"name": name, "kind": "long", "role": "margin", "sec_multiplier": m, "seconds": seconds, "num_prompts": n,
          "errors": 0, "client_on_time": True, "rc": 0, "completed": n,
          "text_set": {"place": place, "md5": "set-%d" % place},
          "plugin_proof": {"ok": True, "lines": ["md5 of the prompts sent at place %d" % place]}}
    lv.update(over)
    return lv, client_file(n, *numbers)


BASE = {  # (requests over 40 ms per token, over 450 ms to the first token, mean per token, mean to the first token)
    1: {7.92: (20, 0, 6.90, 85.5), 9.42: (15, 0, 6.50, 80.5)},
    2: {7.92: (15, 0, 6.85, 84.8), 9.42: (10, 0, 6.42, 79.8)}}


def write_run(root, numbers=None, edit=None, schedule=None):
    """A run folder; numbers overrides BASE per (rank, load); edit(run description) changes it before writing."""
    table = {rank: dict(loads) for rank, loads in BASE.items()}
    for (rank, m), v in (numbers or {}).items():
        table[rank][m] = v
    schedule = schedule or [("margin", "plain-tail"), ("margin", "plain"), ("fixed", "plain-nsys")]
    run = {"settings": {"slo_ms": SLO, "margin_loads": {"H": 5.66, "L": 7.92, "Lp": 9.42, "Lpp": 11.2},
                        "schedule": [{"kind": kind, "setup": setup} for kind, setup in schedule],
                        "setups": {"plain": {"copies": 2, "tail": "off"}, "plain-tail": {"copies": 2, "tail": "on"},
                                   "plain-nsys": {"copies": 2, "tail": "on"}}},
           "state": {"blocks_done": list(range(len(schedule))), "blocks_failed": {}}, "blocks": {}}
    rank = 0
    for k, (kind, setup) in enumerate(schedule):
        if kind != "margin":
            continue
        rank += 1
        levels = [level(m, table[2 - setup.endswith("tail")][m]) for m in (7.92, 9.42)]
        files = ["steps_gpu0_pid1.jsonl", "steps_gpu1_pid2.jsonl", "finished_gpu0_pid3.jsonl",
                 "finished_gpu1_pid4.jsonl"] if setup.endswith("tail") else []
        run["blocks"][rank] = {"folder": "block_%02d_%s" % (k, setup), "levels": levels, "files": files}
    if edit:
        edit(run)
    os.makedirs(root)
    for name in ("settings", "state"):
        with open(os.path.join(root, name + ".json"), "w") as f:
            json.dump(run[name], f)
    for b in run["blocks"].values():
        folder = os.path.join(root, b["folder"])
        os.makedirs(folder)
        with open(os.path.join(folder, "summary.json"), "w") as f:
            json.dump({"steps": {"levels": [lv for lv, _ in b["levels"]]}}, f)
        for lv, res in b["levels"]:
            with open(os.path.join(folder, lv["name"] + ".json"), "w") as f:
                json.dump(res, f)
        for name in b["files"]:
            with open(os.path.join(folder, name), "w") as f:
                f.write("{}\n")
    return root


def run_program(mod, run, out):
    os.makedirs(out, exist_ok=True)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = mod.main([run, out])
    path = os.path.join(out, "ab_check.json")
    doc = None
    if os.path.isfile(path):
        with open(path) as f:
            text = f.read()
        doc = json.loads(text) if text.startswith("{") else None
    return code, doc, buf.getvalue()


def case(mod, root, name, **kw):
    code, doc, text = run_program(mod, write_run(os.path.join(root, name, "run"), **kw), os.path.join(root, name, "out"))
    loads = {load["load_multiplier"]: load for load in doc["loads"]} if doc else {}
    return code, doc, loads


def suite(mod, root):
    code, doc, loads = case(mod, root, "base")
    hi, lo = loads.get(7.92, {}), loads.get(9.42, {})
    check("base: code 0, the two levels are read at both loads", code == 0 and hi.get("compared") is True
          and lo.get("compared") is True and hi["not_compared_reason"] is None, (code, hi.get("compared")))
    check("base: two rows per load, the block's rank and whether it has the step recorder",
          [(r["block"], r["step_recorder"]) for r in lo["rows"]] == [(1, True), (2, False)] and len(hi["rows"]) == 2)
    check("base: the load of the published figure is the second", lo["published_figure_load"] is True
          and hi["published_figure_load"] is False and [x["load_multiplier"] for x in doc["loads"]] == [7.92, 9.42])
    row = lo["rows"][0]
    check("base: the numbers of a level are the ones built", (row["over_tpot"], row["over_ttft"], row["requests"])
          == (15, 0, 4000) and abs(row["mean_tpot_ms"] - 6.50) < 1e-9 and abs(row["mean_ttft_ms"] - 80.5) < 1e-9
          and row["gaps_over_40_ms"] == 30 and row["holds"] is True, row)
    check("base: the p99 is the linear percentile", abs(row["p99_tpot_ms"] - ab_check.percentile(
        [60.0] * 15 + [row_base(15, 6.50)] * 3980, 99)) < 1e-9, row["p99_tpot_ms"])
    check("base: the rate of the load, requests over planned seconds", abs(lo["rate_rps"] - 4000 / 833.0) < 1e-9
          and abs(hi["rate_rps"] - 4005 / 702.0) < 1e-9)
    check("base: the plugin files are as expected", doc["plugin_files_as_expected"] and [
        b["plugin_files"]["steps_files"] for b in doc["blocks"]] == [2, 0])
    check("base: nothing but the rows and whether they are read", sorted(lo) == [
        "compared", "load_multiplier", "not_compared_reason", "published_figure_load", "rate_rps", "rows"], sorted(lo))
    code, doc, loads = case(mod, root, "order", schedule=[("margin", "plain"), ("margin", "plain-tail"),
                                                           ("fixed", "plain-nsys")])
    check("the block without the step recorder first: read the same way", code == 0 and [
        (r["block"], r["step_recorder"], r["over_tpot"]) for r in loads[9.42]["rows"]] == [(1, False, 10),
                                                                                           (2, True, 15)])
    code, doc, loads = case(mod, root, "p99", numbers={(1, 7.92): (100, 60, 6.90, 85.5)})
    row = loads[7.92]["rows"][0]
    check("the p99 with more than 1% of slow requests is the slow requests' time", abs(row["p99_tpot_ms"] - 60.0) < 1e-6
          and abs(row["p99_ttft_ms"] - 500.0) < 1e-6 and row["holds"] is False and loads[7.92]["compared"]
          and code == 0, row)
    # a level that is not read

    def late(run):
        lv, res = run["blocks"][2]["levels"][1]
        lv["client_on_time"] = False
        lv2, res2 = level(9.42, BASE[2][9.42], name="level_04_m9p42", text_set={"place": 4, "md5": "set-4"},
                          plugin_proof={"ok": True, "lines": ["md5 of the prompts sent at place 4"]})
        run["blocks"][2]["levels"].append((lv2, res2))
    code, doc, loads = case(mod, root, "late", edit=late)
    check("a level not sent as planned, and a level of another text set, are not read: that load is not compared, "
          "the other is", code == 2 and loads[9.42]["compared"] is False and "without the step recorder is not read"
          in loads[9.42]["not_compared_reason"] and loads[7.92]["compared"] is True and len(loads[9.42]["rows"]) == 1
          and [x["reason"][:19] for x in doc["blocks"][1]["levels_not_read"]] == ["not sent as planned"], loads[9.42])

    def other_prompts(run):
        run["blocks"][2]["levels"][0][0]["plugin_proof"] = {"ok": True, "lines": ["md5 of other prompts"]}
    code, doc, loads = case(mod, root, "prompts", edit=other_prompts)
    check("a level that sent other prompts is not read", loads[7.92]["compared"] is False
          and loads[9.42]["compared"] is True and code == 2)

    def fewer(run):
        lv, res = level(7.92, BASE[2][7.92], num_prompts=4004, completed=4004)
        run["blocks"][2]["levels"][0] = (lv, client_file(4004, *BASE[2][7.92]))
    code, doc, loads = case(mod, root, "fewer", edit=fewer)
    check("a level of another number of requests is not read", loads[7.92]["compared"] is False and code == 2,
          loads[7.92])

    def with_late(run):
        run["blocks"][1]["levels"][1][0]["errors"] = 3
    code, doc, loads = case(mod, root, "with_late", edit=with_late)
    check("the level with the step recorder not sent as planned: that load is not compared", code == 2
          and loads[9.42]["compared"] is False and "with the step recorder is not read" in loads[9.42][
              "not_compared_reason"] and loads[7.92]["compared"] is True, loads[9.42])

    def other_rate(run):
        run["blocks"][2]["levels"][1][0]["seconds"] = 800.0
    code, doc, loads = case(mod, root, "rate", edit=other_rate)
    check("two levels that do not share one rate: that load is not compared", code == 2
          and loads[9.42]["compared"] is False and "one rate" in loads[9.42]["not_compared_reason"]
          and loads[9.42]["rate_rps"] is None and len(loads[9.42]["rows"]) == 2, loads[9.42])

    def not_done(run):
        run["state"]["blocks_done"] = [0, 2]
        run["state"]["blocks_failed"] = {"1": "failed twice"}
    code, doc, loads = case(mod, root, "not_done", edit=not_done)
    check("the block without the step recorder did not finish: no load is compared", code == 2 and all(
        loads[m]["compared"] is False and len(loads[m]["rows"]) == 1 for m in (7.92, 9.42)))
    # the plugin files

    def stray(run):
        run["blocks"][2]["files"] = ["steps_gpu0_pid9.jsonl"]
    code, doc, loads = case(mod, root, "stray", edit=stray)
    check("a plugin file in the block without the step recorder: nothing is read", code == 2 and doc["loads"] == []
          and doc["plugin_files_as_expected"] is False)

    def missing(run):
        run["blocks"][1]["files"].remove("finished_gpu1_pid4.jsonl")
    code, doc, loads = case(mod, root, "missing", edit=missing)
    check("a finished file missing in the block with the step recorder: nothing is read", code == 2
          and doc["loads"] == [])
    # schedules that are not one block with the step recorder and one without it
    for name, schedule, rows in (("one_block", [("margin", "plain"), ("fixed", "plain-nsys")], 1),
                                 ("two_without", [("margin", "plain"), ("margin", "plain")], 2),
                                 ("two_with", [("margin", "plain-tail"), ("margin", "plain-tail")], 2)):
        code, doc, loads = case(mod, root, name, schedule=schedule)
        check("%s: its rows are given, no load is compared, code 2" % name.replace("_", " "), code == 2 and all(
            len(loads[m]["rows"]) == rows and loads[m]["compared"] is False and "not one block with" in loads[m][
                "not_compared_reason"] for m in (7.92, 9.42)), (code, loads.get(9.42)))
    # refusals

    def wrong_verdict(run):
        run["blocks"][2]["levels"][1][0]["holds"] = False
    code, doc, loads = case(mod, root, "wrong_verdict", edit=wrong_verdict)
    check("a recorded verdict that the holding rule does not give: refused, nothing written", code == 2 and doc is None)
    run = os.path.join(root, "base", "run")
    before = sorted(os.listdir(run))
    code, doc, text = run_program(mod, run, os.path.join(run, "inside"))
    os.rmdir(os.path.join(run, "inside"))
    check("the output folder cannot be inside the run folder", code == 2 and sorted(os.listdir(run)) == before)
    out = os.path.join(root, "foreign")
    os.makedirs(out)
    with open(os.path.join(out, "ab_check.json"), "w") as f:
        f.write("someone else's file\n")
    code, doc, text = run_program(mod, run, out)
    with open(os.path.join(out, "ab_check.json")) as f:
        check("a file the program did not write is not overwritten", code == 2 and f.read() == "someone else's file\n")


def row_base(slow, mean, n=4000, ones=5):
    return (mean * (n - ones) - 60.0 * slow) / (n - ones - slow)


PLANTS = [
    ("any two margin blocks are put side by side", "    if len(with_blocks) != 1 or len(without) != 1:\n",
     "    if False:\n"),
    ("the level with the step recorder may be missing", "    elif reference is None:\n", "    elif False:\n"),
    ("the level without the step recorder may be missing", "    elif without[0][\"rank\"] not in read:\n",
     "    elif False:\n"),
    ("the rates of the two levels are not compared", "    elif out[\"rate_rps\"] is None:\n", "    elif False:\n"),
    ("a load is said compared whatever the reason", "    out[\"compared\"] = out[\"not_compared_reason\"] is None\n",
     "    out[\"compared\"] = True\n"),
    ("the exit code is 0 though a load is not compared", "        ok = ok and load[\"compared\"]\n", "        pass\n"),
    ("the heavier load is said to be the load of the published figure", "one_load(m, blocks, m == loads[1])",
     "one_load(m, blocks, m == loads[0])"),
    ("the levels' inputs are not compared", "            good = [n for n in good if n[\"inputs\"] == reference[\"inputs\"]]\n",
     "            pass\n"),
    ("a level not sent as planned is read",
     "    if not (lv.get(\"errors\") == 0 and lv.get(\"client_on_time\") is True and lv.get(\"rc\") == 0):", "    if False:"),
    ("the plugin files are not looked at", "    ok = (len(steps) == copies and len(finished) == copies) if recorder else not steps and not finished",
     "    ok = True"),
    ("a block with the step recorder may hold one file per kind", "(len(steps) == copies and len(finished) == copies)",
     "(len(steps) >= 1 and len(finished) >= 1)"),
    ("the requests of one output token enter the mean per token",
     "tpots = [(lat - ft) / (n - 1) for lat, ft, n in zip(lats, ttfts, outs) if n > 1]",
     "tpots = [(lat - ft) / max(n - 1, 1) for lat, ft, n in zip(lats, ttfts, outs)]"),
    ("the 95th percentile instead of the 99th", "percentile(tpots, 99)", "percentile(tpots, 95)"),
    ("a gap is slow from 70 ms", "GAP_SLOW_S = 0.040", "GAP_SLOW_S = 0.070"),
    ("a block that did not finish is read", "        if not b[\"done\"]:\n            continue\n", ""),
    ("the recorded verdict is not compared", "lv[\"holds\"] is not None and lv[\"holds\"] is not holds", "False"),
    ("the program writes inside the run folder",
     "    if real == os.path.realpath(run) or real.startswith(os.path.realpath(run) + os.sep):", "    if False:"),
]


def mutated(old, new):
    path = os.path.join(HERE, "ab_check.py")
    with open(path, encoding="utf-8") as f:
        src = f.read()
    assert src.count(old) == 1, "the planted defect's place is found %d times: %r" % (src.count(old), old[:60])
    mod = types.ModuleType("ab_check_planted")
    mod.__file__ = path
    exec(compile(src.replace(old, new), path, "exec"), mod.__dict__)
    return mod


def main(argv):
    if len(argv) != 1 or not os.path.isdir(argv[0]) or os.listdir(argv[0]):
        print("usage: python3 -I -B test_ab_check.py <empty scratch folder>")
        return 2
    suite(ab_check, os.path.join(argv[0], "base"))
    base = list(RESULTS)
    failed = [name for name, ok in base if not ok]
    held = {name for name, ok in base if ok}
    print("\nchecks: %d, failed: %d" % (len(base), len(failed)))
    missed = []
    for n, (label, old, new) in enumerate(PLANTS):
        del RESULTS[:]
        QUIET[0] = True
        try:
            suite(mutated(old, new), os.path.join(argv[0], "plant_%02d" % n))
            seen = [name for name, ok in RESULTS if not ok and name in held]
        except Exception as e:  # noqa: BLE001  (a crash also shows the defect)
            seen = ["crash: %s" % type(e).__name__]
        QUIET[0] = False
        print("%s planted defect: %s%s" % ("seen" if seen else "MISSED", label,
                                           " (%d checks fail, first: %s)" % (len(seen), seen[0]) if seen else ""))
        if not seen:
            missed.append(label)
    print("\nplanted defects: %d, seen: %d, missed: %d" % (len(PLANTS), len(PLANTS) - len(missed), len(missed)))
    return 0 if not failed and not missed else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
