"""serve-ladder step2_cost: the publishable copy of step 2's data, a white list. From the run folders of the
containers (copies of the volume serve-ladder-results, runs/<run_id>/), it writes only what remakes each published
number, after summarize_cost.py has read and checked the run folders (the same reading as for the tables, refusals
included). In a new empty folder, one folder per container, named by its run_id:
- run_summary.json: "state": run_id; machine, the container's number (1, 2, ... in the order given, which is the
  order of the containers' starts); price_per_s, its price per second, rounded to 7 decimals; router_version;
  margin_loads when the search wrote them there; blocks_done, blocks_failed, blocks_retried, blocks_skipped and
  blocks_cut for the blocks copied, by their names, each with a reason of a closed list (FAILED, RETRIED, SKIPPED).
  "settings": the settings that make the result, the same for every machine (SETTINGS: the server's and the client's
  options, the loads, the number of requests, the trace, the text sets, margin_step, the step between the margin's
  loads), margin_loads when they are there, and the schedule of the blocks copied, each with its name ("block": its
  kind and its rank among the blocks of that kind, "search 1", "margin 1" to "margin 5", "exit 1" to "exit 5":
  summarize_cost.block_names).
- <block>_<setup>/block_summary.json (the block's name with an underscore: margin_1_<setup>): block, setup, vllm
  (the vLLM version its servers name), step_budgets (the token budget per step each server's log names, vLLM's
  scheduler line), and levels: each long level of the block (the levels that can count), with the fields of LEVEL,
  its text set (place, file, md5; none for random tokens) and check_bench.py's C1 and C2.
- <block>_<setup>/<level>.json: for each long level that counts (no error, its client on time, exit code 0), the
  client's per-request results (vllm bench serve --save-detailed) reduced to the fields of RESULT; start_times are
  counted from the level's first request (the client's clock has no meaning of its own), and every time is rounded
  to the nanosecond, the step of that clock (summarize_cost.client_times, which reads the run folders the same way).
The blocks copied are those of kind search, margin and exit (the ones skipped without being played are in the
schedule and its lists, without a folder); a container that has none is refused. A block of another kind (the
launcher's "fixed" blocks) must have finished, or been skipped. No text of the trace's sources,
no prompt and no answer of the model is copied: a result file whose fields other than "generated_texts" (the
model's answers, dropped) and the client's metadata and error messages hold any text refuses the copy, and every
field copied must be a number or a list of numbers. summarize_cost.py reads the copy as it reads the run folders,
and gives the same output, byte for byte. Neither the logs, nor the vLLM metrics, nor the GPU clocks, nor the
container's own files are copied: check_bench.py runs on the run folders, whose md5 are kept apart.
Usage: python3 -I -B public_copy.py <prices.json> <container 1 run folder> [<container 2> ...] <new empty folder>
       (the arguments of summarize_cost.py, without the step 1 verdict; prints what it wrote; exit code 0 if copied)
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import summarize_cost as sc  # noqa: E402  (its reading and its checks, then its file names for the copy)

KINDS = ("search", "margin", "exit")  # the blocks copied: those summarize_cost.py reads
SETTINGS = ("gpu", "cpu", "memory_mib", "trace", "trace_md5", "chunk_tokens_per_hash_id", "texts", "served_model_name",
            "server_ready_s", "slo_ms", "five_questions_min_right", "models", "formats", "start_checks", "setups",
            "router", "warmup_level", "search", "search_seconds", "long_min_requests", "long_min_seconds",
            "gpu_clocks_ms", "margin_step")
SPEC = ("setup", "kind", "gap")  # a block of the schedule
BLOCK_LISTS = ("blocks_failed", "blocks_retried", "blocks_skipped", "blocks_cut")  # {"<block>": why}
# the reasons the copy writes: a closed list. A failed block's error text is not copied; a skipped block's reason is
# the one of SKIPPED whose first words (the launcher's) start the run folder's reason, or the copy is refused.
FAILED, RETRIED = "failed twice", "failed once, then run again"
SKIPPED = (("the exit door is closed", "not run: no run failed at Lp"),
           ("no margin loads", "not run: the search gave no limit"),
           ("its setup broke twice", "not run: its setup broke twice on this machine"),
           ("two blocks in a row broke twice", "not run: two blocks in a row broke twice"),
           ("the machine stopped", "not run: the machine stopped"))
LEVEL = ("name", "kind", "role", "traffic", "sec_multiplier", "seconds", "num_prompts", "errors", "client_on_time",
         "rc")
RESULT = ("ttfts", "latencies", "output_lens", "completed", "total_input_tokens", "total_output_tokens", "duration",
          "start_times")
METADATA = ("date", "endpoint_type", "backend", "label", "model_id", "tokenizer_id", "request_rate", "ramp_up_strategy")
NAME = re.compile(r"^level_\d{2}_m\d+(p\d+)?$")  # a long level's name, as modal_cost.py writes it
WORDS = {"kind": ("long",), "role": ("search", "margin", "exit", "gap"), "traffic": ("texts", "random")}
SET_FILE = re.compile(r"^set_\d{2}\.jsonl\.gz$")
MD5 = re.compile(r"^[0-9a-f]{32}$")


def refuse(message):
    raise SystemExit("public_copy.py: " + message)


def has_string(x):
    if isinstance(x, str):
        return True
    if isinstance(x, dict):
        return any(has_string(v) for v in x.values())
    if isinstance(x, list):
        return any(has_string(v) for v in x)
    return False


def numbers(x):
    """A number, or a list of numbers (no bool, no string, no object)."""
    if isinstance(x, list):
        return all(numbers(v) for v in x)
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def clean_result(data, where):
    """The client's result without generated_texts; refuses any other field holding a string (but its metadata and
    its error messages), then keeps the fields of RESULT, each a number or a list of numbers, its times as
    summarize_cost.client_times gives them (start_times counted from the level's first request, every time rounded
    to the nanosecond)."""
    for k, v in data.items():
        if k == "generated_texts":
            continue
        if k in METADATA:
            if not (v is None or isinstance(v, (str, int, float))):
                refuse("%s: field %s is not a plain value" % (where, k))
        elif k == "errors":
            if not (isinstance(v, list) and all(isinstance(e, str) for e in v)):
                refuse("%s: errors is not a list of messages" % where)
        elif has_string(v):
            refuse("%s: field %s carries text" % (where, k))
    missing = [k for k in RESULT if k not in data]
    if missing:
        refuse("%s: no %s" % (where, ", ".join(missing)))
    out = {k: data[k] for k in RESULT}
    bad = [k for k in RESULT if not numbers(out[k])]
    if bad:
        refuse("%s: %s not numbers" % (where, ", ".join(bad)))
    return sc.client_times(out)


def level_of(lv, checked, where):
    """A long level of block_summary.json: the fields of LEVEL, its text set, its C1 and C2; every string checked."""
    out = {k: lv.get(k) for k in LEVEL}
    if not (isinstance(out["name"], str) and NAME.match(out["name"])):
        refuse("%s: a long level's name is not a level's name" % where)
    for k, allowed in WORDS.items():
        if out[k] not in allowed:
            refuse("%s: %s's %s is not one of %s" % (where, out["name"], k, ", ".join(allowed)))
    others = [k for k in LEVEL if k not in WORDS and k != "name"]
    if not all(out[k] is None or isinstance(out[k], (bool, int, float)) for k in others):
        refuse("%s: %s: a field that should hold a number or a yes or no holds something else" % (where, out["name"]))
    ts = lv.get("text_set")
    if ts is not None:
        if not (isinstance(ts, dict) and isinstance(ts.get("place"), int) and isinstance(ts.get("file"), str)
                and SET_FILE.match(ts["file"]) and isinstance(ts.get("md5"), str) and MD5.match(ts["md5"])):
            refuse("%s: %s's text set is not a place, a set file and an md5" % (where, out["name"]))
        ts = {k: ts[k] for k in ("place", "file", "md5")}
    out["text_set"] = ts
    c = checked.get(out["name"]) or {}
    out["C1"], out["C2"] = c.get("C1"), c.get("C2")
    return out


def counts(lv):
    """Whether summarize_cost.py reads the level's result file (block_runs: no error, client on time, exit code 0)."""
    return lv.get("errors") == 0 and lv.get("client_on_time") is True and lv.get("rc") == 0


def blocks_copied(state, settings, where):
    """{place in the schedule: name} of the blocks copied: of kind search, margin or exit, the skipped ones too (in
    the schedule and its lists, without a folder); each named by its kind and its rank among the blocks of that kind
    (summarize_cost.block_names). A block of another kind must have finished or been skipped (the run folder's tables
    would depend on it otherwise)."""
    done, skipped = state.get("blocks_done", []), state.get("blocks_skipped", {})
    names = sc.block_names(settings["schedule"], KINDS)
    out = {}
    for b, spec in enumerate(settings["schedule"]):
        if spec["kind"] in KINDS:
            out[b] = names[b]
        elif b not in done and str(b) not in skipped:
            refuse("%s: block %d, of kind %s, is not copied and did not finish: the tables made on the run folder "
                   "depend on it" % (where, b, spec["kind"]))
    if not out:
        refuse("%s: no block of kind %s: nothing to copy" % (where, ", ".join(KINDS)))
    return out


def public_reason(key, why, where):
    """The reason the copy writes for a block in one of the block lists: one of a closed list (FAILED, RETRIED,
    SKIPPED). A reason of the run folder that the list does not know refuses the copy."""
    if key == "blocks_failed":
        return FAILED
    if key == "blocks_retried":
        return RETRIED
    if key == "blocks_skipped" and isinstance(why, str):
        for start, public in SKIPPED:
            if why.startswith(start):
                return public
    refuse("%s: %s holds a reason the copy does not know (%r): nothing is copied" % (where, key, why))


def run_summary(mc, state, settings, kept):
    """kept: {place in the schedule: name} of the blocks copied (blocks_copied)."""
    st = {"run_id": state["run_id"], "machine": mc["k"], "price_per_s": mc["price_per_s"],
          "router_version": state.get("router_version"),
          "blocks_done": [kept[b] for b in state.get("blocks_done", []) if b in kept]}
    if "margin_loads" in state:
        st["margin_loads"] = state["margin_loads"]
    for key in BLOCK_LISTS:
        if key in state:
            st[key] = {kept[int(b)]: public_reason(key, why, state["run_id"])
                       for b, why in state[key].items() if int(b) in kept}
    se = {k: settings[k] for k in SETTINGS if k in settings}
    if "margin_loads" in settings:
        se["margin_loads"] = settings["margin_loads"]
    se["schedule"] = [dict({k: spec[k] for k in SPEC if k in spec}, block=kept[b])
                      for b, spec in enumerate(settings["schedule"]) if b in kept]
    return {"state": st, "settings": se}


def write_json(path, obj, indent=1):
    with open(path, "w") as f:
        json.dump(obj, f, indent=indent, sort_keys=True)
        f.write("\n")


def copy_block(src, dst, name, block, setup, run_id):
    """One block: block_summary.json, and the result file of each long level that counts. name: the block's folder in
    the run folder; block: its name ("margin 2"), under which the copy holds it. Returns the files written."""
    where = "%s/%s" % (run_id, name)
    summary = sc._load_json(os.path.join(src, name, "summary.json"), where + "/summary.json")
    report = sc._load_json(os.path.join(src, name, "check_report.json"), where + "/check_report.json")
    checked = {lv["name"]: lv for lv in report.get("levels", [])}
    vllm = sorted({v for rep in summary.get("vllm_reported", []) for note in rep.get("notes", [])
                   for v in sc.VLLM.findall(note)})
    levels = [level_of(lv, checked, where) for lv in summary["steps"]["levels"] if lv.get("kind") == "long"]
    out = sc.block_folder(block, setup)
    os.makedirs(os.path.join(dst, out))
    write_json(os.path.join(dst, out, sc.COPY_BLOCK), {
        "block": block, "setup": setup, "vllm": vllm,
        "step_budgets": sc.step_budgets(os.path.join(src, name)), "levels": levels})
    written = 1
    for lv in levels:
        if counts(lv):
            path = os.path.join(src, name, lv["name"] + ".json")
            with open(path) as f:
                data = json.load(f)
            with open(os.path.join(dst, out, lv["name"] + ".json"), "w") as f:
                json.dump(clean_result(data, "%s/%s.json" % (where, lv["name"])), f)
            written += 1
    return written


def copy_all(prices, folders, dst):
    if os.path.exists(dst) and os.listdir(dst):
        refuse("%s must be a new empty folder" % dst)
    plans = []
    for folder in folders:  # first the white list's own rule, so that a container with nothing to copy is refused
        state, settings, copy = sc.read_run(folder)
        if copy:
            refuse("%s is a publishable copy already" % folder)
        plans.append((folder, state, settings, blocks_copied(state, settings, folder)))
    machines = sc.load_machines(folders, prices)  # summarize_cost.py's reading and checks, on the run folders
    sc.report(machines, "-", "0" * 32)  # and its refusals while it writes the tables
    os.makedirs(dst, exist_ok=True)
    done = {"containers": [], "files": 0}
    for mc, (folder, state, settings, kept) in zip(machines, plans):
        out = os.path.join(dst, state["run_id"])
        os.makedirs(out)
        write_json(os.path.join(out, sc.COPY_RUN), run_summary(mc, state, settings, kept))
        done["files"] += 1
        for b, block in kept.items():
            setup = settings["schedule"][b]["setup"]
            if b in state.get("blocks_done", []):
                done["files"] += copy_block(folder, out, "block_%02d_%s" % (b, setup), block, setup, state["run_id"])
        done["containers"].append({"run_id": state["run_id"], "machine": mc["k"], "blocks": list(kept.values())})
    return done


def main():
    if len(sys.argv) < 4:
        refuse("usage: public_copy.py <prices.json> <container 1 run folder> [<container 2> ...] <new empty folder>")
    with open(sys.argv[1]) as f:
        prices = json.load(f)
    print(json.dumps(copy_all(prices, sys.argv[2:-1], sys.argv[-1])))


if __name__ == "__main__":
    main()
