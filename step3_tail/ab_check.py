"""serve-ladder step3_tail: ab_check.py, the numbers of the table that puts the two blocks of a run, with and without
the step recorder (the engine plugin), side by side.

Usage: PYTHONDONTWRITEBYTECODE=1 python3 -I -B ab_check.py <run folder> <output folder>
It reads the run folder (settings.json, state.json, and in each margin block summary.json, settings.json and the
client's file of each level), writes ab_check.json in the output folder, never in the run folder, and overwrites only a
file that carries its own signature. Exit code 0 when, at both loads, the level with the step recorder and the level
without it are read; 2 otherwise (the file says what is not read), or when an input is missing.

What is compared. The two margin blocks of the run, in one container: the block with the step recorder and the block
without it. A block is named by its kind and its rank among the blocks of that kind ("margin 1", "margin 2"). At
each of the two loads of a margin block (the load one step heavier, then the load of the published figure), the level
read in a block is its level at that load that was sent as planned (no error, the client on time, its exit code 0,
every request completed) with the same inputs as the level of the block with the step recorder: the same text set,
the same prompts sent (the proof line the client's plugin wrote), the same number of requests.

Before any reading: each block without the step recorder holds no file of the plugin (steps_*.jsonl,
finished_*.jsonl), and the block with it holds one of each per copy.

The numbers of a level, from the client's file (vllm bench serve --save-detailed), as step 2 counts them: the requests
over 40 ms per output token and over 450 ms to the first token (search.count_over); whether the level holds under the
early-stopping rule (search.holds); the mean time per output token, the mean over the requests of at least two output
tokens of (latency - time to first token) / (output tokens - 1); the mean time to first token; the 99th percentiles of
both (linear interpolation); the gaps between two tokens over 40 ms.

The numbers of the two levels are written side by side, load by load. No threshold is applied to their differences:
one run without the step recorder does not give the spread between two runs of the same setup.
"""
import json
import math
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "step2_cost"))
import search  # noqa: E402  (the counts over the limits and the holding rule, the same as step 2's)

GAP_SLOW_S = 0.040
SIGNATURE = '{\n "written_by": "ab_check.py"'


class Refusal(Exception):
    """An input is missing or cannot be read: nothing is written."""


def read_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError) as e:
        raise Refusal("%s cannot be read: %s" % (path, str(e)[:200]))


def percentile(values, q):
    """numpy's percentile with its default method, "linear" (the client's own p99), written out."""
    a = sorted(values)
    pos = (len(a) - 1) * q / 100.0
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    return a[lo] + (a[hi] - a[lo]) * (pos - lo)


# ---------------------------------------------------------------------------------------------------------- reading
def level_numbers(folder, lv, slo):
    """The numbers of one level from the client's file, or the reason it cannot be read."""
    if not (lv.get("errors") == 0 and lv.get("client_on_time") is True and lv.get("rc") == 0):
        return None, "not sent as planned (an error, a late client or a failed client)"
    res = read_json(os.path.join(folder, lv["name"] + ".json"))
    try:
        counts = search.count_over(res, slo)
        ttfts, lats, outs = res["ttfts"], res["latencies"], res["output_lens"]
        tpots = [(lat - ft) / (n - 1) for lat, ft, n in zip(lats, ttfts, outs) if n > 1]
        gaps = sum(1 for one in res["itls"] for x in one if x > GAP_SLOW_S)
    except (KeyError, ValueError, TypeError) as e:
        raise Refusal("%s/%s.json cannot be counted request by request: %s" % (folder, lv["name"], e))
    if counts["completed"] != lv.get("num_prompts") or not tpots:
        return None, "not every request completed"
    holds = search.holds(counts, slo, "long")
    if "holds" in lv and lv["holds"] is not None and lv["holds"] is not holds:
        raise Refusal("%s/%s: its recorded verdict is not the one the holding rule gives here" % (folder, lv["name"]))
    rate = lv["num_prompts"] / lv["seconds"] if lv.get("seconds") else None
    return {"level": lv["name"], "requests": lv["num_prompts"], "rate_rps": rate, "holds": holds,
            "over_tpot": counts["over_tpot"], "over_ttft": counts["over_ttft"],
            "mean_tpot_ms": 1000 * statistics.mean(tpots), "mean_ttft_ms": 1000 * statistics.mean(ttfts),
            "p99_tpot_ms": 1000 * percentile(tpots, 99), "p99_ttft_ms": 1000 * percentile(ttfts, 99),
            "gaps_over_40_ms": gaps,
            "inputs": [(lv.get("text_set") or {}).get("md5"), (lv.get("plugin_proof") or {}).get("lines"),
                       lv["num_prompts"]]}, None


def plugin_files(folder, recorder, copies):
    """The plugin's files of a block, and whether they are as expected: none without the step recorder, one step
    file and one finished file per copy with it."""
    names = os.listdir(folder)
    steps = [n for n in names if n.startswith("steps_") and n.endswith(".jsonl")]
    finished = [n for n in names if n.startswith("finished_") and n.endswith(".jsonl")]
    ok = (len(steps) == copies and len(finished) == copies) if recorder else not steps and not finished
    return {"steps_files": len(steps), "finished_files": len(finished), "copies": copies, "as_expected": ok}


def margin_blocks(run):
    """The margin blocks of the run's schedule: rank, block number, folder, with the step recorder or not, done or
    not."""
    settings = read_json(os.path.join(run, "settings.json"))
    state = read_json(os.path.join(run, "state.json"))
    try:
        slo = {k: float(settings["slo_ms"][k]) for k in ("ttft", "tpot")}
        loads = [settings["margin_loads"]["L"], settings["margin_loads"]["Lp"]]
        blocks, rank = [], 0
        for k, spec in enumerate(settings["schedule"]):
            if spec["kind"] != "margin":
                continue
            rank += 1
            setup = settings["setups"][spec["setup"]]
            blocks.append({"rank": rank, "name": "margin %d" % rank, "number": k,
                           "folder": os.path.join(run, "block_%02d_%s" % (k, spec["setup"])),
                           "recorder": setup["tail"] == "on", "copies": setup["copies"],
                           "done": k in state.get("blocks_done", [])})
    except (KeyError, TypeError, ValueError) as e:
        raise Refusal("the run's settings.json or state.json lacks what the comparison needs: %r" % (e,))
    return blocks, loads, slo


def read_block(block, loads, slo):
    """The levels of one finished margin block at each load, and its plugin files."""
    summary = read_json(os.path.join(block["folder"], "summary.json"))
    try:
        levels = [lv for lv in summary["steps"]["levels"] if lv.get("role") == "margin"]
    except (KeyError, TypeError):
        raise Refusal("%s/summary.json has no steps.levels" % block["folder"])
    block["files"] = plugin_files(block["folder"], block["recorder"], block["copies"])
    block["levels"] = {}
    for m in loads:
        found = []
        for lv in levels:
            if lv.get("sec_multiplier") == m:
                numbers, why = level_numbers(block["folder"], lv, slo)
                found.append((numbers, why))
        block["levels"][m] = found


# ------------------------------------------------------------------------------------------------------ side by side
def one_load(m, blocks, published):
    """Everything at one load: the rows of the table, and whether the two levels are read or the reason they are
    not."""
    out = {"load_multiplier": m, "published_figure_load": published, "rows": [], "compared": False,
           "not_compared_reason": None, "rate_rps": None}
    with_blocks = [b for b in blocks if b["recorder"]]
    reference = None
    if len(with_blocks) == 1 and with_blocks[0]["done"]:
        good = [n for n, _ in with_blocks[0]["levels"].get(m, []) if n is not None]
        reference = good[0] if len(good) == 1 else None
    read = {}
    for b in blocks:
        if not b["done"]:
            continue
        good = [n for n, _ in b["levels"].get(m, []) if n is not None]
        if reference is not None:
            good = [n for n in good if n["inputs"] == reference["inputs"]]
        if len(good) == 1:
            read[b["rank"]] = good[0]
            out["rows"].append(dict({k: v for k, v in good[0].items() if k != "inputs"}, block=b["rank"],
                                    step_recorder=b["recorder"]))
    rates = sorted({round(r["rate_rps"], 9) for r in out["rows"] if r["rate_rps"] is not None})
    out["rate_rps"] = rates[0] if len(rates) == 1 else None
    without = [b for b in blocks if not b["recorder"]]
    if len(with_blocks) != 1 or len(without) != 1:
        out["not_compared_reason"] = ("the margin blocks of the schedule are not one block with the step recorder and "
                                      "one without it")
    elif reference is None:
        out["not_compared_reason"] = "the level with the step recorder is not read at this load"
    elif without[0]["rank"] not in read:
        out["not_compared_reason"] = "the level without the step recorder is not read at this load"
    elif out["rate_rps"] is None:
        out["not_compared_reason"] = "the levels read at this load do not share one rate"
    out["compared"] = out["not_compared_reason"] is None
    return out


def analyse(run):
    blocks, loads, slo = margin_blocks(run)
    for b in blocks:
        if b["done"]:
            if not os.path.isdir(b["folder"]):
                raise Refusal("the folder of a finished block is missing: %s" % b["folder"])
            read_block(b, loads, slo)
    files_ok = all(b["files"]["as_expected"] for b in blocks if b["done"])
    doc = {"written_by": "ab_check.py", "run_folder": os.path.basename(os.path.normpath(run)),
           "blocks": [{"block": b["rank"], "name": b["name"], "step_recorder": b["recorder"], "done": b["done"],
                       "plugin_files": b.get("files"),
                       "levels_not_read": [{"load_multiplier": m, "reason": why}
                                           for m, found in b.get("levels", {}).items() for n, why in found
                                           if n is None]} for b in blocks],
           "plugin_files_as_expected": files_ok, "loads": []}
    if files_ok:
        doc["loads"] = [one_load(m, blocks, m == loads[1]) for m in loads]
    return doc


def own_file(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read(len(SIGNATURE)) == SIGNATURE
    except OSError:
        return False


def main(argv):
    if len(argv) != 2 or any(a.startswith("--") for a in argv):
        print("usage: python3 -I -B ab_check.py <run folder> <output folder>")
        return 2
    run, out = argv
    if not os.path.isdir(run) or not os.path.isdir(out):
        print("ab_check.py: not a folder: %s" % (run if not os.path.isdir(run) else out))
        return 2
    path = os.path.join(out, "ab_check.json")
    real = os.path.realpath(out)
    if real == os.path.realpath(run) or real.startswith(os.path.realpath(run) + os.sep):
        print("ab_check.py: the output folder must be outside the run folder")
        return 2
    if os.path.lexists(path) and (os.path.islink(path) or not own_file(path)):
        print("ab_check.py: nothing written; not written by this program: %s" % path)
        return 2
    try:
        doc = analyse(run)
    except Refusal as e:
        print("ab_check.py: nothing written: %s" % e)
        return 2
    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps(doc, indent=1, allow_nan=False) + "\n")
    for b in doc["blocks"]:
        print("%s: %s the step recorder; %s; plugin files %s" % (
            b["name"], "with" if b["step_recorder"] else "without", "done" if b["done"] else "not done",
            "n/a" if b["plugin_files"] is None else "as expected" if b["plugin_files"]["as_expected"]
            else "NOT as expected (%d step files, %d finished files)" % (
                b["plugin_files"]["steps_files"], b["plugin_files"]["finished_files"])))
    ok = doc["plugin_files_as_expected"] and len(doc["loads"]) == 2
    for load in doc["loads"]:
        print("load multiplier %g: %d levels read; %s" % (
            load["load_multiplier"], len(load["rows"]),
            "side by side" if load["compared"] else "not compared: %s" % load["not_compared_reason"]))
        ok = ok and load["compared"]
    print("written: ab_check.json")
    print("exit code %d" % (0 if ok else 2))
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
