"""Test of check_bench.py's rule of the late level on a real block: a level the run found late and ran again at once
at the same speed is left out of C1_pass and C2_pass, its next attempt counting in its place; a late level not run
again still fails C1_pass. Works on copies in an empty work folder; the block folder given is only read.
Usage: python3 -I -B test_check_bench_rerun.py <block folder with a late last level> <trace.jsonl> <empty work dir>
  exit code 0 if every check holds
"""
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def check_bench(folder, trace):
    out = subprocess.run([sys.executable, "-I", "-B", os.path.join(HERE, "check_bench.py"), folder, trace],
                         capture_output=True, text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    return json.loads(out.stdout)


def main():
    block, trace, work = sys.argv[1], sys.argv[2], sys.argv[3]
    if os.listdir(work):
        sys.exit("the work folder must be empty")
    checks = []
    real = os.path.join(work, "real")
    shutil.copytree(block, real)
    r = check_bench(real, trace)
    last = r["levels"][-1]
    checks.append(("a late level not run again still fails C1_pass", r["C1_pass"] is False and last["C1"] is False
                   and last["late_then_rerun"] is False and r["late_levels_rerun"] == 0, last["name"]))
    synth = os.path.join(work, "synth")
    shutil.copytree(block, synth)
    with open(os.path.join(synth, "summary.json")) as f:
        summary = json.load(f)
    levels = summary["steps"]["levels"]
    on_time = [x for x in levels[:-1] if x["kind"] != "warmup" and x["kind"] != "fingerprint"][-1]
    again = dict(on_time, name=on_time["name"] + "_again")
    on_time["client_on_time"] = False  # marked late; its copy, run "again", is on time
    shutil.copy(os.path.join(synth, on_time["name"] + ".json"), os.path.join(synth, again["name"] + ".json"))
    summary["steps"]["levels"] = levels[:-1] + [again]  # the late last level left out
    with open(os.path.join(synth, "summary.json"), "w") as f:
        json.dump(summary, f)
    r = check_bench(synth, trace)
    flags = [(x["name"], x["late_then_rerun"]) for x in r["levels"]]
    checks.append(("a late level run again at once is left out, its next attempt counts", r["C1_pass"] is True
                   and r["late_levels_rerun"] == 1 and flags[-2] == (on_time["name"], True)
                   and flags[-1] == (again["name"], False) and r["levels"][-1]["C1"] is True, flags))

    def variant(name, make, edit=None):
        """check_bench on a copy of the block whose levels make() rewrites (it returns the levels and the level files to
        copy, {new name: old name}); edit(folder) may change a level file before the check."""
        folder = os.path.join(work, name)
        shutil.copytree(block, folder)
        with open(os.path.join(folder, "summary.json")) as f:
            summary = json.load(f)
        summary["steps"]["levels"], copies = make(summary["steps"]["levels"])
        for new, old in copies.items():
            shutil.copy(os.path.join(folder, old + ".json"), os.path.join(folder, new + ".json"))
        with open(os.path.join(folder, "summary.json"), "w") as f:
            json.dump(summary, f)
        if edit:
            edit(folder)
        return check_bench(folder, trace)

    def conflict(levels):  # an on-time level run again at once at the same speed (levels in conflict)
        again = dict(levels[2], name=levels[2]["name"] + "_again")
        return levels[:3] + [again], {again["name"]: levels[2]["name"]}
    r = variant("conflict", conflict)
    checks.append(("an on-time level run again at once at the same speed is not left out (levels in conflict)",
                   r["late_levels_rerun"] == 0 and not any(x["late_then_rerun"] for x in r["levels"])
                   and r["C1_pass"] is True, [(x["name"], x["late_then_rerun"]) for x in r["levels"]]))
    r = variant("late_then_other", lambda levels: (levels[:2] + [levels[3], levels[2]], {}))
    checks.append(("a late level followed by another speed (the bound after client_limit) still fails C1_pass",
                   r["C1_pass"] is False and r["late_levels_rerun"] == 0,
                   [(x["name"], x["C1"], x["late_then_rerun"]) for x in r["levels"]]))

    def late_warmup(levels):  # a late warm-up (m = 4) followed by a long level at m = 4 (a block starting at 4)
        long4 = dict(levels[0], name="level_02_m4", kind="long", client_on_time=True)
        return [dict(levels[0], client_on_time=False), long4], {long4["name"]: levels[0]["name"]}

    def send_late(folder):  # one send of the warm-up 150 ms late
        path = os.path.join(folder, "warmup_01_m4.json")
        with open(path) as f:
            res = json.load(f)
        res["start_times"][len(res["start_times"]) // 2] += 0.15
        with open(path, "w") as f:
            json.dump(res, f)
    r = variant("late_warmup", late_warmup, send_late)
    checks.append(("a late warm-up followed by a long level at its speed still fails C1_pass", r["C1_pass"] is False
                   and r["late_levels_rerun"] == 0, [(x["name"], x["C1"], x["late_then_rerun"]) for x in r["levels"]]))
    bad = 0
    for name, ok, *details in checks:
        print("%-72s %s %s" % (name, "ok" if ok else "FAILED", " ".join(str(d) for d in details)))
        bad += not ok
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
