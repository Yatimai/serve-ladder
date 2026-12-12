"""serve-ladder step4_remedies: public_copy4.py, the publishable copy of step 4's run folders, a white list. From the
run folders of the containers it writes, in a new empty folder, one folder per container, laid out as the reading of
step 4 reads a run folder (reading4/rules.py), each file reduced to the fields that remake the published numbers:
- state.json: run_id, blocks_done, blocks_skipped (each reason one of a closed list), margin_loads, door_open,
  block_levels (the levels the container recorded for each block: name, load, verdict), router_version, the search's record (step4.search4), "end": true (the container ended; its hours are not copied),
  and of the container: its processor reading (cpu_fingerprint_s), its GPUs and the md5 of the description of the
  text sets; price_per_s, its price per second rounded to 7 decimals, when the prices file names the container.
- settings.json: the settings that make the result (SETTINGS), the loads, and the schedule (setup, kind, gap).
- block_<place>_<setup>/summary.json: the block's kind and setup, the vLLM version its servers name, the search's
  record, and its levels with the fields of LEVEL (what the client and the container counted; the freeze rule's
  three numbers and verdict; the lag of the client's sends; the text set; the counts of the router's choices).
- block_<place>_<setup>/check_report.json: C1 and C2 of each level.
- block_<place>_<setup>/<level>.json: for each level the reading opens, the client's per-request results reduced to
  the fields of RESULT, every time rounded to the nanosecond (summarize_cost.client_times).
A block that ran with the step recorder (it holds the recorder's files) also gets what step 3's analysis reads:
- in its summary.json, the hours t0 and t1 of its levels that are analysed (the analysis sets the clocks by them);
- settings.json: the two limits (slo_ms);
- the result files of those levels with, beside the fields of RESULT, the client's send times, its error column
  (which must be empty) and the server's two times per request; and, for the level at 9.42 only, the gaps between
  tokens (itls). Their times are copied as they are, not rounded: the analysis reads them as the client wrote them;
- the API servers' files (finished_*.jsonl) and the engines' step files (steps_*.jsonl), without the md5 of the
  plugin in their header. A step file keeps its step lines and GPU lines whole from the first to the last step that
  holds a request of the level at 9.42, and PAD steps on each side; outside, a step line keeps only its number and
  its request entries (the step-by-step check counts the tokens every step read), and a GPU line is dropped.
  Every text in these lines must be a plain name (a request's id, a class name, a version): anything else refuses
  the copy.
A run can be given as <public name>=<run folder>: the copy then carries the public name in place of the run's own
name (its folder, the run_id of its state.json, and the first machine that a second machine's settings name).
No text of the trace's sources, no prompt and no answer of the model is copied: a result file whose fields other than
"generated_texts" (the model's answers, dropped) and the client's metadata and error messages hold any text refuses
the copy, and every field copied from it must be a number or a list of numbers. Neither the logs, nor the vLLM
metrics, nor the GPU clocks, nor the hours of the container and of its blocks are copied. A run folder with a failed,
retried or cut block is refused: this copy does not know how to write one.
Usage: python3 -I -B public_copy4.py <prices.json> <new empty folder> <run folder> [<run folder> ...]
       (prints what it wrote; exit code 0 if copied)
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "reading4"))
import rules  # noqa: E402  (the reading: the copy holds what it opens; it brings step 2's summarize_cost as rules.sc)
import chunk_size  # noqa: E402  (the load the recorder's numbers are read at)
import inquiry  # noqa: E402  (it brings step 3's analysis, which reads the recorder's files)
sys.path.insert(0, os.path.join(HERE, "..", "step2_cost"))
import public_copy as step2  # noqa: E402  (its refusal of any text in a result file, its settings' white list)

sc = rules.sc
SETTINGS = step2.SETTINGS + ("search4_loads", "margin_loads")
SPEC = step2.SPEC
STEP4 = ("first_machine", "refuse_gpus")  # the settings of a second machine
SKIPPED = ("the exit door is closed: no run failed at Lp",)  # the reasons copied: the launcher's own first words
SEARCH4 = ("walk", "L_r", "H_r", "status", "pair")
LEVEL = ("name", "kind", "role", "traffic", "sec_multiplier", "seconds", "num_prompts", "errors", "client_on_time",
         "rc", "completed", "over_ttft", "over_tpot", "holds", "not_judged")
FREEZE = ("verdict", "C_ms", "E", "F_ms")
LAG = ("p99", "max")
RESULT = ("ttfts", "latencies", "output_lens", "input_lens", "completed", "total_input_tokens",
          "total_output_tokens", "duration")
WORDS = {"kind": ("long", "search", "warmup", "fingerprint"), "role": ("search", "margin", "exit", "warmup", "inquiry"),
         "traffic": ("texts", "random"), "not_judged": (None, "freeze", "guard")}
WORKER = re.compile(r"^http://127\.0\.0\.1:\d+$")  # a copy of the engine, as the router names it
LEVEL_NAME = re.compile(r"^[a-z]+_\d\d_m\d+(p\d+)?$")
RECORDER_RESULT = ("start_times", "errors", "server_queue_times", "server_ttfts")
PAD = 2000  # the steps kept whole on each side of the level's window
PLAIN_NAME = re.compile(r"^[A-Za-z0-9_.:\-]{0,80}$")  # a text of a recorder's line: a name, never a sentence
HEADER_DROPPED = ("plugin_md5",)
PUBLIC_NAME = re.compile(r"^[a-z][a-z0-9_]{2,60}$")
BLOCK = re.compile(r"^block_\d\d_[A-Za-z0-9.\-]+$")


def refuse(message):
    raise SystemExit("public_copy4.py: " + message)


def plain(x):
    """A number, a yes or no, nothing, or lists and objects of them: no text."""
    if isinstance(x, dict):
        return all(plain(v) for v in x.values())
    if isinstance(x, list):
        return all(plain(v) for v in x)
    return x is None or isinstance(x, (bool, int, float))


def state_of(state, prices, where):
    for key in ("blocks_failed", "blocks_retried", "blocks_cut"):
        if state.get(key):
            refuse("%s: %s is not empty: this copy does not know how to write such a block" % (where, key))
    if "end" not in state or len(state.get("containers", [])) != 1:
        refuse("%s: not one container that ended" % where)
    skipped = {}
    for k, why in state.get("blocks_skipped", {}).items():
        known = [s for s in SKIPPED if isinstance(why, str) and why.startswith(s)]
        if not known:
            refuse("%s: blocks_skipped holds a reason the copy does not know (%r)" % (where, why))
        skipped[k] = known[0]
    first = state["containers"][0]
    out = {"run_id": state["run_id"], "blocks_done": state.get("blocks_done", []), "blocks_skipped": skipped,
           "door_open": state.get("door_open"), "router_version": state.get("router_version"), "end": True,
           "containers": [{"cpu_fingerprint_s": first.get("cpu_fingerprint_s"), "gpus": first.get("gpus")}]}
    meta = ((first.get("inputs") or {}).get("texts") or {}).get("meta.json")
    if meta is not None:  # the md5 of the description of the text sets, as the container read it
        if not (isinstance(meta, str) and step2.MD5.match(meta)):
            refuse("%s: the md5 of the description of the text sets is not an md5" % where)
        out["containers"][0]["inputs"] = {"texts": {"meta.json": meta}}
    if "margin_loads" in state:
        out["margin_loads"] = state["margin_loads"]
    if "block_levels" in state:  # what the container recorded of each block's levels: the reading compares it
        out["block_levels"] = {
            k: {role: [{f: lv[f] for f in ("name", "m", "holds", "traffic") if f in lv} for lv in levels]
                for role, levels in by_role.items()} for k, by_role in state["block_levels"].items()}
        for by_role in out["block_levels"].values():
            for role, levels in by_role.items():
                if role not in WORDS["role"] or not all(
                        isinstance(lv.get("name"), str) and LEVEL_NAME.match(lv["name"])
                        and lv.get("traffic") in WORDS["traffic"] + (None,)
                        and plain([lv.get("m"), lv.get("holds")]) for lv in levels):
                    refuse("%s: block_levels holds something else than levels' names, loads and verdicts" % where)
    search4 = (state.get("step4") or {}).get("search4")
    if search4 is not None:
        out["step4"] = {"search4": {k: search4[k] for k in SEARCH4 if k in search4}}
    if not plain([out["blocks_done"], out.get("margin_loads"), out["door_open"]]) or not (
            search4 is None or plain({k: v for k, v in out["step4"]["search4"].items() if k != "status"})):
        refuse("%s: a field of state.json that should hold numbers holds something else" % where)
    if state["run_id"] in prices:
        seconds = sc._seconds(first["start"], state["end"])
        out["price_per_s"] = round(prices[state["run_id"]]["usd"] / seconds, sc.PRICE_DECIMALS)
    return out


def settings_of(settings):
    out = {k: settings[k] for k in SETTINGS if k in settings}
    out["schedule"] = [{k: spec[k] for k in SPEC if k in spec} for spec in settings["schedule"]]
    if settings.get("step4"):
        out["step4"] = {k: settings["step4"][k] for k in STEP4 if k in settings["step4"]}
    return out


def level_of(lv, where):
    out = {k: lv[k] for k in LEVEL if k in lv}
    if not (isinstance(out.get("name"), str) and LEVEL_NAME.match(out["name"])):
        refuse("%s: a level's name is not a level's name" % where)
    for k, allowed in WORDS.items():
        if out.get(k) not in allowed:
            refuse("%s: %s's %s is not one of %s" % (where, out["name"], k, allowed))
    if not plain({k: v for k, v in out.items() if k not in WORDS and k != "name"}):
        refuse("%s: %s: a field that should hold a number or a yes or no holds something else" % (where, out["name"]))
    if isinstance(lv.get("freeze"), dict):
        out["freeze"] = {k: lv["freeze"][k] for k in FREEZE if k in lv["freeze"]}
        if out["freeze"].get("verdict") not in (None, "FREEZE", "ENGINE_ONLY_STOP", "UNREADABLE") \
                or not plain({k: v for k, v in out["freeze"].items() if k != "verdict"}):
            refuse("%s: %s: its freeze record is not a verdict and three numbers" % (where, out["name"]))
    if isinstance(lv.get("lag_ms"), dict):
        out["lag_ms"] = {k: lv["lag_ms"][k] for k in LAG if k in lv["lag_ms"]}
        if not plain(out["lag_ms"]):
            refuse("%s: %s: its lag is not numbers" % (where, out["name"]))
    kv = lv.get("router_kv")
    if kv is not None:  # the record of the router's choices, which the reading judges behind the rule kv_aware
        workers = kv.get("workers") if isinstance(kv, dict) else None
        if not (isinstance(workers, dict) and all(WORKER.match(str(w)) for w in workers)
                and plain({k: v for k, v in kv.items() if k != "workers"}) and plain(list(workers.values()))):
            refuse("%s: %s: its record of the router's choices is not numbers by copy" % (where, out["name"]))
        out["router_kv"] = kv
    ts = lv.get("text_set")
    if ts is not None:
        if not (isinstance(ts, dict) and isinstance(ts.get("place"), int) and isinstance(ts.get("file"), str)
                and step2.SET_FILE.match(ts["file"]) and isinstance(ts.get("md5"), str)
                and step2.MD5.match(ts["md5"])):
            refuse("%s: %s's text set is not a place, a set file and an md5" % (where, out["name"]))
        out["text_set"] = {k: ts[k] for k in ("place", "file", "md5")}
    return out


def clean_result(data, where):
    """The client's result reduced to the fields of RESULT; step 2's copy refuses any text first."""
    step2.clean_result(dict(data, start_times=data.get("start_times", [])), where)
    missing = [k for k in RESULT if k not in data]
    if missing:
        refuse("%s: no %s" % (where, ", ".join(missing)))
    out = {k: data[k] for k in RESULT}
    if not all(step2.numbers(v) for v in out.values()):
        refuse("%s: a field copied is not a number or a list of numbers" % where)
    return sc.client_times(out)


def named(x):
    """A value of a recorder's line: numbers, yes or no, nothing, plain names, and lists and objects of them."""
    if isinstance(x, dict):
        return all(isinstance(k, str) and PLAIN_NAME.match(k) and named(v) for k, v in x.items())
    if isinstance(x, list):
        return all(named(v) for v in x)
    return x is None or isinstance(x, (bool, int, float)) or (isinstance(x, str) and bool(PLAIN_NAME.match(x)))


def recorder_line(rec, where):
    if not isinstance(rec, dict) or not named(rec):
        refuse("%s: a line is not numbers and plain names" % where)
    if isinstance(rec.get("h"), dict):
        rec = dict(rec, h={k: v for k, v in rec["h"].items() if k not in HEADER_DROPPED})
    return json.dumps(rec, separators=(",", ":")) + "\n"


def copy_recorder(src, dst, summary, where, read_at=None):
    """What step 3's analysis reads in a block that ran with the step recorder (the module's docstring). Returns
    (the names of the levels analysed, the number of files written); the level files are written here.
    read_at: the names of the levels whose tables are published (their gaps between tokens are copied, and the step
    files are kept whole from the first to the last of their steps); by default, the one level that counts at the
    load step 4 reads the step recorder at."""
    at = inquiry.at
    analysed = [lv for lv in summary["steps"]["levels"] if lv.get("kind") not in at.SKIPPED_KINDS]
    if read_at is None:
        read_at = [lv["name"] for lv in analysed if lv.get("sec_multiplier") == chunk_size.LOAD
                   and lv.get("holds") is not None]
        if len(read_at) != 1:
            refuse("%s: one level that counts at m = %g is needed, %d found" % (where, chunk_size.LOAD, len(read_at)))
    if not read_at or any(n not in [lv["name"] for lv in analysed] for n in read_at):
        refuse("%s: a level to publish is not one of the block's analysed levels" % where)
    slo = at.read_limits(src)
    if slo is None or not plain(slo):
        refuse("%s: its settings do not give the two limits" % where)
    write_json(os.path.join(dst, "settings.json"), {"slo_ms": slo})
    written = 1
    for lv in analysed:
        data = rules._load(os.path.join(src, lv["name"] + ".json"), "%s/%s.json" % (where, lv["name"]))
        clean_result(data, "%s/%s.json" % (where, lv["name"]))  # its refusals: any text, a field that is not numbers
        fields = RESULT + RECORDER_RESULT + (("itls",) if lv["name"] in read_at else ())
        if any(k not in data for k in fields) or any(e != "" for e in data["errors"]) \
                or not all(step2.numbers(data[k]) for k in fields if k != "errors"):
            refuse("%s/%s.json: a field the analysis reads is missing, or is not numbers, or an error is written"
                   % (where, lv["name"]))
        with open(os.path.join(dst, lv["name"] + ".json"), "w", encoding="utf-8") as f:
            json.dump({k: data[k] for k in fields}, f)
        written += 1
    names = sorted(os.listdir(src))
    for name in names:
        if at.FINISHED_FILE.match(name):
            with open(os.path.join(dst, name), "w", encoding="utf-8") as f:
                for rec in at.json_lines(os.path.join(src, name)):
                    f.write(recorder_line(rec, "%s/%s" % (where, name)))
            written += 1
        elif at.STEPS_FILE.match(name):
            path, wanted, lo, hi = os.path.join(src, name), set(), None, None
            for rec in at.json_lines(path):
                if rec and "a" in rec and isinstance(rec.get("id"), str):
                    m = at.REQUEST_NAME.match(rec["id"])
                    if m and m.group("level") in read_at:
                        wanted.add(rec["a"])
            for rec in at.json_lines(path):
                if rec and "k" in rec and any(isinstance(e, list) and e and e[0] in wanted
                                              for e in rec.get("r") or []):
                    lo = rec["k"] if lo is None else min(lo, rec["k"])
                    hi = rec["k"] if hi is None else max(hi, rec["k"])
            if lo is None:
                refuse("%s/%s: no step holds a request of %s" % (where, name, ", ".join(read_at)))
            with open(os.path.join(dst, name), "w", encoding="utf-8") as f:
                for rec in at.json_lines(path):
                    if isinstance(rec, dict) and "k" in rec and not lo - PAD <= rec["k"] <= hi + PAD:
                        rec = {"k": rec["k"], "r": rec.get("r")}
                    elif isinstance(rec, dict) and "g" in rec and not lo - PAD <= rec["g"] <= hi + PAD:
                        continue
                    f.write(recorder_line(rec, "%s/%s" % (where, name)))
            written += 1
    return [lv["name"] for lv in analysed], written


def opened_by_the_reading(folder):
    """The files of the run folder that the reading opens (rules.read_machine), by an audit hook."""
    seen, root = set(), os.path.abspath(folder) + os.sep
    active = [True]

    def hook(event, args):
        if active[0] and event == "open" and isinstance(args[0], str) and os.path.abspath(args[0]).startswith(root):
            seen.add(os.path.relpath(os.path.abspath(args[0]), root))
    sys.addaudithook(hook)
    machine = rules.read_machine(folder)
    active[0] = False
    return machine, seen


def write_json(path, obj, indent=1):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=indent, sort_keys=True)
        f.write("\n")


def copy_run(folder, prices, dst, names=None):
    """Copies one run. names: {a run's own name: its public name}; the copy carries the public name only (its folder,
    its state.json, and the first machine a second machine's settings name)."""
    names = names or {}
    try:
        machine, opened = opened_by_the_reading(folder)
    except rules.Refused as e:
        refuse("%s: the reading refuses the run folder: %s" % (folder, e))
    if not machine["agrees"]:
        refuse("%s: its reading does not agree with its container: %s" % (folder, machine["findings"]))
    state = rules._load(os.path.join(folder, "state.json"), folder + "/state.json")
    settings = rules._load(os.path.join(folder, "settings.json"), folder + "/settings.json")
    public = names.get(state["run_id"], state["run_id"])
    if not PUBLIC_NAME.match(public):
        refuse("%s is not a plain public name" % public)
    out = os.path.join(dst, public)
    os.makedirs(out)
    reduced_state = state_of(state, prices, state["run_id"])
    reduced_state["run_id"] = public
    reduced_settings = settings_of(settings)
    first = (reduced_settings.get("step4") or {}).get("first_machine")
    if first is not None:
        if names and first not in names:
            refuse("%s: the first machine its settings name has no public name" % state["run_id"])
        reduced_settings["step4"]["first_machine"] = names.get(first, first)
    write_json(os.path.join(out, "state.json"), reduced_state)
    write_json(os.path.join(out, "settings.json"), reduced_settings)
    written, analysed = 2, {}
    for rel in sorted(opened, key=lambda r: (os.path.dirname(r), os.path.basename(r) != "summary.json", r)):
        parts = rel.split(os.sep)
        if len(parts) == 1 and parts[0] in ("state.json", "settings.json"):
            continue
        if len(parts) != 2 or not BLOCK.match(parts[0]) or not parts[1].endswith(".json"):
            refuse("%s: the reading opens %s, which this copy does not know how to write" % (state["run_id"], rel))
        block, name = parts
        where = "%s/%s" % (state["run_id"], rel)
        data = rules._load(os.path.join(folder, rel), where)
        os.makedirs(os.path.join(out, block), exist_ok=True)
        recorder = any(inquiry.at.STEPS_FILE.match(n) for n in os.listdir(os.path.join(folder, block)))
        if recorder and name == "summary.json":
            analysed[block], more = copy_recorder(os.path.join(folder, block), os.path.join(out, block), data,
                                                  "%s/%s" % (state["run_id"], block))
            written += more
        if recorder and name not in ("summary.json", "check_report.json"):
            if name[:-len(".json")] not in analysed.get(block, ()):  # a level the analysis reads is written above
                refuse("%s: the reading opens a level of a recorder's block that the analysis does not read" % where)
            continue
        if name == "summary.json":
            vllm = sorted({v for rep in data.get("vllm_reported", []) for note in rep.get("notes", [])
                           for v in sc.VLLM.findall(note)})
            reduced = {"kind": data.get("kind"), "setup": data.get("setup"), "vllm": vllm,
                       "steps": {"levels": [level_of(lv, where) for lv in data["steps"]["levels"]]}}
            for lv, raw in zip(reduced["steps"]["levels"], data["steps"]["levels"]):
                if recorder and lv["name"] in analysed[block]:
                    if not step2.numbers([raw.get("t0"), raw.get("t1")]):
                        refuse("%s: %s has no hours" % (where, lv["name"]))
                    lv["t0"], lv["t1"] = raw["t0"], raw["t1"]
            if isinstance(data.get("search4"), dict):
                reduced["search4"] = {k: data["search4"][k] for k in SEARCH4 if k in data["search4"]}
            write_json(os.path.join(out, block, name), reduced)
        elif name == "check_report.json":
            levels = [{k: lv.get(k) for k in ("name", "C1", "C2")} for lv in data.get("levels", [])]
            if not all(isinstance(lv["name"], str) and plain([lv["C1"], lv["C2"]]) for lv in levels):
                refuse("%s: a level's checks are not a name and two yes or no" % where)
            write_json(os.path.join(out, block, name), {"levels": levels})
        else:
            with open(os.path.join(out, block, name), "w", encoding="utf-8") as f:
                json.dump(clean_result(data, where), f)
        written += 1
    return {"run_id": public, "files": written}


def main(argv):
    if len(argv) < 3:
        refuse("usage: public_copy4.py <prices.json> <new empty folder> [<public name>=]<run folder> [...]")
    with open(argv[0], encoding="utf-8") as f:
        prices = json.load(f)
    dst = argv[1]
    if os.path.exists(dst) and os.listdir(dst):
        refuse("%s must be a new empty folder" % dst)
    os.makedirs(dst, exist_ok=True)
    folders, names = [], {}
    for arg in argv[2:]:
        public, _, folder = arg.rpartition("=")
        folders.append(folder)
        if public:
            names[rules._load(os.path.join(folder, "state.json"), folder + "/state.json")["run_id"]] = public
    if len(set(names.values())) != len(names):
        refuse("two runs have the same public name")
    print(json.dumps([copy_run(folder, prices, dst, names) for folder in folders]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
