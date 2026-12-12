"""serve-ladder step4_remedies/reading4: fake_runs.py, fabricated run folders for the tests of this folder: the files
a container of step 4 leaves (state.json, settings.json, and per block summary.json, check_report.json and the result
files of its long levels), written as step 2's launcher and step 4's write them (modal_cost.py, modal_remedies.py), with
the numbers of slow requests the test asks for. Nothing here is a measure.

A world is what machines share: the md5 of the trace, the sixteen text sets (file, md5) and the lengths of the trace's
requests. fake_world() invents one; real_world(folder) takes the md5 and the lengths of a real run folder (step 2's
machine 1), so that a fabricated machine can be put side by side with the real one (its lengths only: the result files
hold the model's answers, which are never read).

What the container decided (the search's record, the margin loads, the stop after the search, the exit door, each
block's outcome) is given by the test, by hand: it is never computed with the code under test.
"""
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "step2_cost"))
import search  # noqa: E402  (the counts and the verdict the launcher records)

SLO = {"ttft": 450, "tpot": 40}
SECONDS = {7.92: 696, 9.42: 827, 5.66: 497, 4.76: 418}  # the long levels of step 2's machine 1
DOOR_CLOSED = "the exit door is closed: no run failed at Lp"
STOP = "no load held at 9.42 or heavier (L_r %s): the machine stops after its search"
BROKE = "its setup broke twice on this machine"  # the launcher's reason for every later block of that setup
TWICE = "a level was not judged twice in a row at m = 7.92 (freeze)"  # the launcher's error after two frozen levels
SET_ASIDE = ".failed-20261207-090000"  # how the launcher renames the folder of a block's first, failed attempt


def _md5(text):
    return hashlib.md5(text.encode()).hexdigest()


def fake_world():
    """An invented world: 4,100 requests whose lengths follow a fixed arithmetic rule."""
    ins = [50 + (i * 7919) % 9000 for i in range(4100)]
    outs = [2 + (i * 104729) % 300 for i in range(4100)]
    return {"trace_md5": _md5("fake trace"), "lengths": (ins, outs),
            "sets": [{"file": "set_%02d.jsonl.gz" % i, "md5": _md5("fake set %d" % i)} for i in range(1, 17)]}


def real_world(folder, block="block_01_nvidia-nvfp4-2x1", level="level_02_m7p92"):
    """The world of a real run folder: its trace's md5, its text sets, and the lengths of the requests of one of its
    long levels (the longest one read, 4,005 requests at 7.92)."""
    with open(os.path.join(folder, "settings.json"), encoding="utf-8") as f:
        settings = json.load(f)
    with open(os.path.join(folder, block, level + ".json"), encoding="utf-8") as f:
        result = json.load(f)
    lengths = (list(result["input_lens"]), list(result["output_lens"]))
    del result
    return {"trace_md5": settings["trace_md5"], "lengths": lengths,
            "sets": [{"file": e["file"], "md5": e["md5"]} for e in settings["texts"]["sets"]]}


def requests_of(m):
    return 4005 if m == 7.92 else 4000


def kv_record(n, missing=4):
    """The record the launcher keeps of the router's choices during a level of n requests (router_kv), as
    routing_choices.py judges it: n + 4 choices, `missing` of them for a request without its tokens (the client's
    four extra requests, unless given)."""
    return {"decisions": n + 4, "outcomes": {"missing_tokens": missing, "unverified_identity": n + 4 - missing}}


def result_file(world, m, slow, slow_ttft=0):
    """A level's result file: the world's first requests, `slow` of them (the first ones) over 40 ms per output
    token and `slow_ttft` (the last ones) over 450 ms to the first token."""
    n = requests_of(m)
    ins, outs = world["lengths"][0][:n], world["lengths"][1][:n]
    ttfts = [0.5 if i >= n - slow_ttft else 0.05 for i in range(n)]  # the last requests: others than the slow ones
    lats, left = [], slow
    for t, o in zip(ttfts, outs):
        per_token = 0.01
        if o > 1 and left > 0:
            per_token, left = 0.05, left - 1
        lats.append(round(t + per_token * (o - 1), 6))
    assert left == 0, "not enough requests of more than one output token"
    seconds = SECONDS.get(m, int(round(87.8 * m)))
    return {"completed": n, "failed": 0, "num_prompts": n, "duration": float(seconds), "input_lens": ins,
            "output_lens": outs, "ttfts": ttfts, "latencies": lats,
            "start_times": [round(100.0 + i * seconds / n, 6) for i in range(n)], "errors": [""] * n,
            "total_input_tokens": sum(ins), "total_output_tokens": sum(outs)}, seconds


def fmt_m(m):
    return ("%g" % m).replace(".", "p")


def _level(spec):
    if isinstance(spec, dict):
        return dict(spec)
    return {"m": spec[0], "slow": spec[1]}


def write_block(folder, run_id, k, block, world, first_started, step4, suffix=""):
    """One finished block's folder (with a suffix: the folder of its first, failed attempt, set aside); returns its
    long levels by role, as state.json keeps them."""
    name = "block_%02d_%s%s" % (k, block["setup"], suffix)
    os.makedirs(os.path.join(folder, name))
    sets = world["sets"]
    warm = "fingerprint" if first_started else "warmup"
    levels = [{"name": "%s_01_m4" % warm, "kind": warm, "role": "warmup", "traffic": "texts", "sec_multiplier": 4,
               "seconds": 60, "num_prompts": 656, "rc": 0, "errors": 0, "client_on_time": True, "holds": None,
               "text_set": dict(sets[0], place=1), "lag_ms": {"p99": 1.9, "max": 2.5}}]
    role_of = {"search4": "search", "search": "search", "margin": "margin", "exit": "exit", "inquiry": "inquiry",
               "fixed": "fixed"}[block["kind"]]
    again, report = 0, [{"name": levels[0]["name"], "C1": True, "C2": True}]
    for spec in block.get("levels", []):
        spec = _level(spec)
        m, kind = spec["m"], spec.get("kind", "long")
        place = len(levels) + 1
        before = levels[-1]
        replay = (before["sec_multiplier"] == m and before["kind"] == kind and before["client_on_time"] is False
                  and not before["errors"])
        again += replay
        number = spec.get("set", place if block.get("old_rule") else place - again)
        text_set = {"place": number, "file": sets[number - 1]["file"],
                    "md5": spec.get("set_md5", sets[number - 1]["md5"])}
        result, seconds = result_file(world, m, spec["slow"], spec.get("ttft", 0))
        lv_name = "level_%02d_m%s" % (place, fmt_m(m))
        with open(os.path.join(folder, name, lv_name + ".json"), "w", encoding="utf-8") as f:
            json.dump(result, f)
        counts = search.count_over(result, SLO)
        errors = spec.get("errors", 0)
        on_time = not (spec.get("late") or spec.get("freeze") or spec.get("guard"))
        holds = search.holds(counts, SLO, "long") if kind == "long" and on_time and not errors else None
        holds = spec.get("holds", holds)  # a recorded verdict that is not the rule's, when the test plants one
        rec = {"name": lv_name, "kind": kind, "role": spec.get("role", role_of), "traffic": "texts",
               "sec_multiplier": m, "seconds": seconds, "num_prompts": requests_of(m), "rc": 0, "errors": errors,
               "client_on_time": on_time, "text_set": text_set, "completed": counts["completed"],
               "over_ttft": counts["over_ttft"], "over_tpot": counts["over_tpot"], "holds": holds,
               "lag_ms": {"p99": 2.0, "max": 111.6 if spec.get("late") else 3.0}}
        if "recorded_tpot" in spec:  # a recorded count that is not the result file's, when the test plants one
            rec["over_tpot"] = spec["recorded_tpot"]
        if step4:
            rec.update({"origin_place": text_set["place"], "replay": bool(replay),
                        "freeze": {"verdict": "FREEZE" if spec.get("freeze") else "ENGINE_ONLY_STOP" if spec.get("engine_stop")
                                else None}})
            if spec.get("freeze") or spec.get("guard"):
                rec["not_judged"] = "freeze" if spec.get("freeze") else "guard"
        if block.get("kv"):  # a run behind kv_aware: the record of the router's choices, K holding unless given
            rec["router_kv"] = spec.get("router_kv", kv_record(requests_of(m)))
        levels.append(rec)
        report.append({"name": lv_name, "C1": spec.get("c1", True), "C2": spec.get("c2", True)})
    summary = {"run_id": run_id, "block": k, "setup": block["setup"], "kind": block["kind"],
               "steps": {"levels": levels}}
    if "search4" in block:
        summary["search4"] = block["search4"]
    if suffix:
        summary["error"] = block["retried"]
    with open(os.path.join(folder, name, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    if not block.get("no_report"):
        with open(os.path.join(folder, name, "check_report.json"), "w", encoding="utf-8") as f:
            json.dump({"run_id": run_id, "levels": report}, f, indent=1)
    out = {}
    for lv in levels:
        if lv["kind"] == "long":
            out.setdefault(lv["role"], []).append({"name": lv["name"], "m": lv["sec_multiplier"],
                                                   "holds": lv["holds"], "traffic": "texts"})
    return out


def write_machine(folder, run_id, world, blocks, cpu=0.16, margin_loads=None, stop=None, door_open=False,
                  step4=True, ended=True, settings_loads=None, gpus=("GPU-aaaa", "GPU-bbbb"),
                  settings_door_open=False, first_machine=None, edit_state=None, edit_settings=None, kv=False):
    """A run folder. blocks: [{"kind", "setup", "status" ("done", "failed", "cut" or "skipped"; "done" when absent),
    "reason", "retried", "levels": [(m, slow requests) or a dict with m, slow and ttft, late, freeze, guard,
    engine_stop, role, kind, set, set_md5, c1, c2, errors, holds, recorded_tpot], "search4": the record the container
    wrote, "old_rule": the set follows the place in the start, as step 2's launcher, "no_report": no
    check_report.json}].
    margin_loads, stop (the reason of the stop after the search) and door_open: what the container wrote in state.json;
    settings_loads: margin loads given in the settings (a second machine); settings_door_open: the door said open by
    the settings (the door's own container); first_machine: the run a second machine's settings name. A block's
    "retried" is the error of its first attempt (True: a server died), "failed_attempt" the levels of that attempt,
    whose folder the launcher sets aside; the status "missing" leaves no trace of the block in state.json.
    edit_state and edit_settings change the two documents just before they are written (a planted contradiction).
    kv: a run behind the router's rule kv_aware: its settings name the rule and each long level carries the record of
    the router's choices (K holds on it, unless the level's "router_kv" gives another record, or None for none)."""
    os.makedirs(folder)
    state = {"run_id": run_id, "settings_md5": _md5(run_id), "blocks_done": [], "blocks_failed": {}, "levels_run": 0,
             "block_levels": {},
             "containers": [{"start": "2026-12-07 08:00:00", "cpu_fingerprint_s": cpu, "cpu_count": 48,
                             "gpus": ["%d, %s, NVIDIA B200" % (i, g) for i, g in enumerate(gpus)]}],
             "router_version": "0.1.17"}
    started = False
    for k, block in enumerate(blocks):
        status, key = block.get("status", "done"), str(k)
        if block.get("retried") is True:
            block = dict(block, retried="a server or the router died")
        if kv:
            block = dict(block, kv=True)
        if status == "done":
            if block.get("failed_attempt"):
                write_block(folder, run_id, k, dict(block, levels=block["failed_attempt"]), world, not started, step4,
                            SET_ASIDE)
            state["block_levels"][key] = write_block(folder, run_id, k, block, world, not started, step4)
            state["blocks_done"].append(k)
            if block.get("retried"):
                state.setdefault("blocks_retried", {})[key] = block["retried"]
        elif status == "failed":
            state["blocks_failed"][key] = block.get("reason", "a level had failed requests")
            state.setdefault("blocks_retried", {})[key] = block.get("reason", "a level had failed requests")
        elif status == "cut":
            state.setdefault("blocks_cut", {})[key] = block.get("reason", "failed once, no time left to run it again: "
                                                                          "a server or the router died")
        elif status != "missing":
            state.setdefault("blocks_skipped", {})[key] = block["reason"]
        started = started or status not in ("skipped", "missing")
    if margin_loads:
        state["margin_loads"] = margin_loads
    if step4:
        state["step4"] = {}
        records = [b["search4"] for b in blocks if "search4" in b and b.get("status", "done") == "done"]
        if records:
            state["step4"]["search4"] = records[0]
        if stop:
            state["step4"]["stop_after_search"] = stop
    if ended:
        state["door_open"] = door_open
        state["end"] = "2026-12-07 12:00:00"
    settings = {"name": run_id, "slo_ms": SLO, "trace_md5": world["trace_md5"],
                "texts": {"dir": "/models/texts/fake", "lines": 5500, "sets": world["sets"]},
                "schedule": [{"setup": b["setup"], "kind": b["kind"]} for b in blocks],
                "setups": {b["setup"]: setup_entry(b["setup"]) for b in blocks}}
    if settings_loads:
        settings["margin_loads"] = settings_loads
    if settings_door_open:
        settings["door_open"] = True
    if first_machine:
        settings["step4"] = {"first_machine": first_machine, "refuse_gpus": []}
    if kv:
        settings["router"] = {"policy": "kv_aware", "version": "0.1.17"}
    if edit_state:
        edit_state(state)
    if edit_settings:
        edit_settings(settings)
    for name, doc in (("state.json", state), ("settings.json", settings)):
        with open(os.path.join(folder, name), "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=1)
    return folder


def loads(first, second, door, heavier=None):
    """The margin loads as the container writes them."""
    out = {"L": first, "Lp": second, "Lpp": door}
    if heavier is not None:
        out["H"] = heavier
    return out


def search4(walk, l_r, h_r, status, pair):
    """The record a search4 block writes: its walk [(m, held)], L_r, H_r, its status, its pair (first, second, door)
    or None."""
    return {"walk": [[m, h] for m, h in walk], "L_r": l_r, "H_r": h_r, "status": status,
            "pair": None if pair is None else loads(*pair)}


def remedy(folder, run_id, world, setup, search_levels, record, margins, exits=None, inquiry=None, stop=None,
           door_open=False, **more):
    """A remedy's machine: a search4 block, five margin blocks, five exit blocks, and an inquiry block when given.
    margins: five entries, each the two levels of a margin block, or a dict (a block that is not done), or "skipped"
    for a machine stopped after its search; exits: None (five blocks skipped, the door closed or the machine stopped),
    or five entries, each the level of an exit block or a dict (a block that is not done); inquiry: the levels of the
    inquiry block, with the plugin's setup."""
    blocks = [{"kind": "search4", "setup": setup, "levels": search_levels, "search4": record}]
    skipped = {"status": "skipped", "reason": stop or DOOR_CLOSED}
    for entry in margins:
        if entry == "skipped":
            blocks.append(dict(skipped, kind="margin", setup=setup))
        elif isinstance(entry, dict):
            blocks.append(dict(entry, kind="margin", setup=setup))
        else:
            blocks.append({"kind": "margin", "setup": setup, "levels": entry})
    for entry in exits or [None] * 5:
        if entry is None:
            blocks.append(dict(skipped, kind="exit", setup=setup))
        elif isinstance(entry, dict):
            blocks.append(dict(entry, kind="exit", setup=setup))
        else:
            blocks.append({"kind": "exit", "setup": setup, "levels": entry})
    if inquiry is not None:
        blocks.append({"kind": "inquiry", "setup": setup + "-tail", "levels": inquiry})
    pair = record["pair"]
    return write_machine(folder, run_id, world, blocks,
                         margin_loads=None if pair is None else dict(pair, H=record["H_r"]), stop=stop,
                         door_open=door_open, **more)


def reference(folder, world, run_id="fake_step2_machine1"):
    """Step 2's machine 1 as it is, fabricated: a search block of step 2 (search levels of 120 s, then the
    long levels 5.66 and 4.76, failed, and 7.92, held, at places 7 to 9), five margin blocks at (7.92, 9.42) with its
    numbers of slow requests, five exit blocks skipped."""
    short = [{"m": m, "slow": 0, "kind": "search"} for m in (2, 4, 8, 5.66, 4.76)]
    blocks = [{"kind": "search", "setup": "nvidia-nvfp4-2x1", "old_rule": True,
               "levels": short + [(5.66, 33), (4.76, 46), (7.92, 21)]}]
    for a, b in zip((27, 19, 20, 24, 26), (19, 20, 17, 20, 17)):
        blocks.append({"kind": "margin", "setup": "nvidia-nvfp4-2x1", "old_rule": True,
                       "levels": [(7.92, a), (9.42, b)]})
    blocks += [{"kind": "exit", "setup": "nvidia-nvfp4-2x1", "status": "skipped", "reason": DOOR_CLOSED}] * 5
    return write_machine(folder, run_id, world, blocks, cpu=0.165, margin_loads=loads(7.92, 9.42, 11.2, 5.66),
                         step4=False)


CHUNKS, MTP, SPLIT = "nvidia-nvfp4-2x1-chunk1024", "nvidia-nvfp4-2x1-mtp3", "nvidia-nvfp4-1p1d"
ROUTING = CHUNKS + "-kv"  # the chunks' setup behind the router's rule kv_aware
# as the settings name it
REMEDY_OF = {CHUNKS: "chunks", CHUNKS + "-tail": "chunks", MTP: "mtp", SPLIT: "separation", ROUTING: "routing"}
ROUTING_LOADS = {"start": 4.76, "floor": 4.76}  # the search's loads the routing's settings name ("search4_loads")
ROUTING_STOP = "no load held at 4.76 or heavier (L_r %s): the machine stops after its search"
SIZE_SETUP = "nvidia-nvfp4-2x1-tail"  # the setup of the block that measures the size: step 2's, with the plugin
FAILED = {"status": "failed", "reason": "a server or the router died"}  # a block that failed twice
SKIPPED = {"status": "skipped", "reason": BROKE}  # a later block of the same setup: the launcher skips it


def setup_entry(name):
    """A setup of the settings, as make_step4_settings.py writes it: its remedy, and the size of the chunks."""
    entry = {"copies": 2, "tp": 1, "tail": "on" if name.endswith("-tail") else "off"}
    if name in REMEDY_OF:
        entry["remedy"] = REMEDY_OF[name]
    if REMEDY_OF.get(name) in ("chunks", "routing"):
        entry["expected_args_extra"] = {"max_num_scheduled_tokens": 1024}
    return entry
STEP2 = (7.92, 9.42, 11.2)  # the pair of step 2's machine 1 and its door
OK_SEARCH = search4([(7.92, True), (6.70, False)], 7.92, 6.70, "ok", STEP2)  # holds 7.92, fails 6.70


def size_blocks(scratch, world):
    """The block that measures the size of the chunks, alone in its container (step 2's setup with the plugin): as it
    is; with its 9.42 frozen then run again; with its 9.42 not C2; on a processor that is not fast. {name: folder},
    in a scratch folder that exists or not."""
    os.makedirs(scratch, exist_ok=True)
    out = {}
    for name, levels, cpu in (("sizeblock", [(7.92, 22), (9.42, 21)], 0.16),
                              ("sizefrozen", [(7.92, 22), {"m": 9.42, "slow": 30, "freeze": True}, (9.42, 21)], 0.16),
                              ("sizenotc2", [(7.92, 22), {"m": 9.42, "slow": 21, "c2": False}], 0.16),
                              ("sizeslow", [(7.92, 22), (9.42, 21)], 0.24)):
        out[name] = write_machine(os.path.join(scratch, name), "fake_" + name, world,
                                  [{"kind": "inquiry", "setup": SIZE_SETUP, "levels": levels}], cpu=cpu)
    return out


def margins(first, second, a, b):
    """Five margin blocks at the loads (first, second) with the numbers of slow requests a and b."""
    return [[(first, x), (second, y)] for x, y in zip(a, b)]


def fixtures(scratch, world):
    """The fabricated machines of the tests, {name: run folder}, in a folder that does not exist yet. Each one is
    described where it is built; the numbers of slow requests of step 2's machine 1 are 27, 19, 20, 24, 26 at 7.92 and
    19, 20, 17, 20, 17 at 9.42 (25 allowed)."""
    os.makedirs(scratch)
    out = {}

    def add(name, builder, *args, **kwargs):
        out[name] = builder(os.path.join(scratch, name), *args, **kwargs)

    add("reference", reference, world)
    # one notch better: holds 7.92 at its search and in its five margin runs; its inquiry block fails at 9.42, which
    # must change nothing
    add("better", remedy, "fake_better", world, CHUNKS, [(7.92, 18), (6.70, 30)], OK_SEARCH,
        margins(7.92, 9.42, (20, 21, 19, 22, 18), (15, 14, 16, 15, 13)), inquiry=[(7.92, 22), (9.42, 27)])
    # no effect: the numbers of step 2's machine 1
    add("none", remedy, "fake_none", world, SPLIT, [(7.92, 21), (6.70, 33)], OK_SEARCH,
        margins(7.92, 9.42, (27, 19, 20, 24, 26), (19, 20, 17, 20, 17)))
    # no effect on the load, clearly fewer slow requests at 9.42
    add("fewer", remedy, "fake_fewer", world, MTP, [(7.92, 23), (6.70, 31)], OK_SEARCH,
        margins(7.92, 9.42, (26, 22, 27, 21, 24), (10, 11, 9, 12, 8)))
    # no effect on the load, more slow requests at 9.42 than step 2's machine 1 (all held)
    add("more", remedy, "fake_more", world, MTP, [(7.92, 23), (6.70, 31)], OK_SEARCH,
        margins(7.92, 9.42, (26, 22, 27, 21, 24), (22, 23, 24, 25, 21)))
    # levels run again: a frozen first level at the search, a late 7.92 in the first margin block; one notch better
    m = margins(7.92, 9.42, (21, 20, 19, 22, 18), (12, 13, 11, 14, 10))
    m[0] = [{"m": 7.92, "slow": 22, "late": True}] + m[0]
    add("replay", remedy, "fake_replay", world, CHUNKS, [{"m": 7.92, "slow": 40, "freeze": True}, (7.92, 19),
                                                         (6.70, 29)], OK_SEARCH, m)
    # two frozen levels (the search's first level, a margin block's 7.92), each run again, and a level where the
    # engine alone stopped (it counts)
    m = margins(7.92, 9.42, (21, 20, 19, 22, 18), (12, 13, 11, 14, 10))
    m[2] = [{"m": 7.92, "slow": 35, "freeze": True}] + m[2]
    m[3] = [(7.92, 22), {"m": 9.42, "slow": 14, "engine_stop": True}]
    add("frozen2", remedy, "fake_frozen2", world, CHUNKS, [{"m": 7.92, "slow": 40, "freeze": True}, (7.92, 19),
                                                           (6.70, 29)], OK_SEARCH, m)
    # the split's guard: a level that broke it is not judged and is run again
    m = margins(7.92, 9.42, (27, 19, 20, 24, 26), (19, 20, 17, 20, 17))
    m[1] = [{"m": 7.92, "slow": 20, "guard": True}] + m[1]
    add("guard", remedy, "fake_guard", world, SPLIT, [(7.92, 21), (6.70, 33)], OK_SEARCH, m)
    # a lost block, as the launcher writes it: the last margin block failed twice, the exit blocks of the same setup
    # skipped; fewer slow requests at 9.42 in the four others
    m = margins(7.92, 9.42, (26, 22, 27, 21, 24), (10, 11, 9, 12, 8))
    m[4] = FAILED
    add("lost", remedy, "fake_lost", world, MTP, [(7.92, 23), (6.70, 31)], OK_SEARCH, m, exits=[SKIPPED] * 5)
    # three margin runs left: the fourth margin block failed twice, the fifth and the exit blocks skipped
    m = margins(7.92, 9.42, (26, 22, 27, 21, 24), (10, 11, 9, 12, 8))
    m[3], m[4] = FAILED, SKIPPED
    add("lost2", remedy, "fake_lost2", world, MTP, [(7.92, 23), (6.70, 31)], OK_SEARCH, m, exits=[SKIPPED] * 5)
    # one margin block done, the second failed twice, every later block of the setup skipped; the inquiry block,
    # another setup, still runs (a case tried on the real launcher)
    m = [[(7.92, 20), (9.42, 15)], FAILED] + [SKIPPED] * 3
    add("broke", remedy, "fake_broke", world, CHUNKS, [(7.92, 18), (6.70, 30)], OK_SEARCH, m, exits=[SKIPPED] * 5,
        inquiry=[(7.92, 22), (9.42, 21)])
    # the door open (a margin run failed at 9.42), an exit block failed twice, the next exit blocks skipped
    add("exitbroke", remedy, "fake_exitbroke", world, SPLIT, [(7.92, 21), (6.70, 33)], OK_SEARCH,
        margins(7.92, 9.42, (27, 19, 20, 24, 26), (19, 27, 17, 20, 17)),
        exits=[[(11.2, 10)], FAILED] + [SKIPPED] * 3, door_open=True)
    # a margin run failed at 9.42 (the door opens), then a margin block failed twice: every later block skipped
    m = [[(7.92, 27), (9.42, 27)], FAILED] + [SKIPPED] * 3
    add("marginbroke", remedy, "fake_marginbroke", world, SPLIT, [(7.92, 21), (6.70, 33)], OK_SEARCH, m,
        exits=[SKIPPED] * 5, door_open=True)
    # a margin block that failed once on two frozen levels in a row and was run again: its first attempt set aside
    m = margins(7.92, 9.42, (20, 21, 19, 22, 18), (15, 14, 16, 15, 13))
    m[2] = {"levels": m[2], "retried": TWICE,
            "failed_attempt": [{"m": 7.92, "slow": 40, "freeze": True}, {"m": 7.92, "slow": 41, "freeze": True}]}
    add("refrozen", remedy, "fake_refrozen", world, CHUNKS, [(7.92, 18), (6.70, 30)], OK_SEARCH, m)
    # a margin block that failed once because a server died and was run again
    m = margins(7.92, 9.42, (27, 19, 20, 24, 26), (19, 20, 17, 20, 17))
    m[1] = {"levels": m[1], "retried": True}
    add("retried", remedy, "fake_retried", world, SPLIT, [(7.92, 21), (6.70, 33)], OK_SEARCH, m)
    # one notch better on a processor that is not fast (0.24 s), and without a fingerprint
    for name, cpu in (("slowcpu", 0.24), ("nocpu", None)):
        add(name, remedy, "fake_" + name, world, CHUNKS, [(7.92, 18), (6.70, 30)], OK_SEARCH,
            margins(7.92, 9.42, (20, 21, 19, 22, 18), (15, 14, 16, 15, 13)), cpu=cpu)
    # F_r 9.42, fewer requests over 40 ms per token at 9.42, and 24 requests over 450 ms in each run (25 allowed)
    add("ttft", remedy, "fake_ttft", world, MTP, [(7.92, 23), (6.70, 31)], OK_SEARCH,
        [[(7.92, a), {"m": 9.42, "slow": b, "ttft": 24}]
         for a, b in zip((26, 22, 27, 21, 24), (10, 11, 9, 12, 8))])
    # two more remedies one notch better, with as many or more slow requests at 7.92 than "better"
    add("bettermtphigh", remedy, "fake_bettermtphigh", world, MTP, [(7.92, 12), (6.70, 30)], OK_SEARCH,
        margins(7.92, 9.42, (20, 21, 19, 22, 18), (15, 14, 16, 15, 13)))
    add("bettersplithigh", remedy, "fake_bettersplithigh", world, SPLIT, [(7.92, 12), (6.70, 30)], OK_SEARCH,
        margins(7.92, 9.42, (23, 24, 22, 25, 21), (15, 14, 16, 15, 13)))
    out.update(size_blocks(scratch, world))
    # --- one small machine per guard of the reading (stopped after its search: three levels)
    stopped = search4([(7.92, False), (9.42, False), (11.2, True)], 11.2, 9.42, "ok", None)

    def small(name, record=stopped, **more):
        add(name, remedy, "fake_" + name, world, SPLIT, [(7.92, 30), (9.42, 28), (11.2, 15)], record, ["skipped"] * 5,
            stop=STOP % 11.2, **more)

    small("gslo", edit_settings=lambda s: s.update(slo_ms={"ttft": 500, "tpot": 40}))  # other limits
    small("gtwice", edit_state=lambda s: s["containers"].append(  # started again by Modal
        {"start": "2026-12-07 09:00:00", "stopped": "started again by Modal: stopped before any block"}))
    small("gnotended", ended=False)  # a container that did not end
    small("glr", record=dict(stopped, L_r=13.3))  # the container wrote another L_r than its levels give
    small("gstatesearch", edit_state=lambda s: s["step4"].update(search4=dict(stopped, H_r=7.92)))
    small("gstatelevels", edit_state=lambda s: s["block_levels"]["0"]["search"][0].update(holds=True))
    blocks = [{"kind": "search4", "setup": SPLIT, "levels": [(7.92, 30), (9.42, 28), (11.2, 15)], "search4": stopped}]
    add("gtwosearches", write_machine, "fake_gtwosearches", world, blocks * 2, stop=STOP % 11.2)
    add("gkind", write_machine, "fake_gkind", world, blocks + [dict(SKIPPED, kind="mystery", setup=SPLIT)],
        stop=STOP % 11.2)
    add("gmissing", write_machine, "fake_gmissing", world, blocks + [{"kind": "margin", "setup": SPLIT,
                                                                       "status": "missing"}], stop=STOP % 11.2)
    # exit blocks run although no run failed at 9.42: the door is closed
    add("gexits", remedy, "fake_gexits", world, SPLIT, [(7.92, 21), (6.70, 33)], OK_SEARCH,
        margins(7.92, 9.42, (27, 19, 20, 24, 26), (19, 20, 17, 20, 17)), exits=[[(11.2, x)] for x in (5, 6, 7, 8, 9)])
    # stopped after its search: fails 7.92 and 9.42, holds 11.2; its inquiry block still runs
    add("stopped", remedy, "fake_stopped", world, CHUNKS, [(7.92, 30), (9.42, 28), (11.2, 15)],
        search4([(7.92, False), (9.42, False), (11.2, True)], 11.2, 9.42, "ok", None), ["skipped"] * 5,
        inquiry=[(7.92, 31), (9.42, 29)], stop=STOP % 11.2)
    # fails 7.92 at its search, holds 9.42: the pair of step 2's machine 1
    add("step2pair", remedy, "fake_step2pair", world, SPLIT, [(7.92, 30), (9.42, 20)],
        search4([(7.92, False), (9.42, True)], 9.42, 7.92, "ok", STEP2),
        margins(7.92, 9.42, (29, 31, 28, 30, 27), (18, 19, 21, 20, 22)))
    # two notches better: holds 6.70 at its search, fails 5.66; the pair (6.70, 7.92), the door at 9.42
    two = search4([(7.92, True), (6.70, True), (5.66, False)], 6.70, 5.66, "ok", (6.70, 7.92, 9.42))
    add("heavier", remedy, "fake_heavier", world, CHUNKS, [(7.92, 15), (6.70, 18), (5.66, 30)], two,
        margins(6.70, 7.92, (17, 19, 18, 20, 16), (14, 15, 13, 16, 12)))
    # the same with one margin run failed at 7.92: the door opens, five exit runs at 9.42
    add("door", remedy, "fake_door", world, CHUNKS, [(7.92, 15), (6.70, 18), (5.66, 30)], two,
        margins(6.70, 7.92, (17, 19, 18, 20, 16), (14, 30, 13, 16, 12)),
        exits=[[(9.42, x)] for x in (10, 11, 12, 9, 13)], door_open=True)
    # nothing held up to 13.3
    add("below", remedy, "fake_below", world, SPLIT, [(7.92, 30), (9.42, 31), (11.2, 29), (13.3, 28)],
        search4([(7.92, False), (9.42, False), (11.2, False), (13.3, False)], None, 13.3, "below", None),
        ["skipped"] * 5, stop=STOP % None)
    # nothing failed within the six long levels
    add("atleast", remedy, "fake_atleast", world, SPLIT,
        [(7.92, 10), (6.70, 11), (5.66, 12), (4.76, 13), (4.00, 14), (3.36, 15)],
        search4([(7.92, True), (6.70, True), (5.66, True), (4.76, True), (4.00, True), (3.36, True)], 3.36, None,
                "at_least", (3.36, 4.00, 4.76)),
        margins(3.36, 4.00, (16, 17, 18, 19, 20), (12, 13, 14, 15, 16)))
    # fewer slow requests at 9.42, and a late 7.92 run again in the first margin block: its 9.42 is at place 4
    m = margins(7.92, 9.42, (26, 22, 27, 21, 24), (10, 11, 9, 12, 8))
    m[0] = [{"m": 7.92, "slow": 26, "late": True}] + m[0]
    add("fewerreplay", remedy, "fake_fewerreplay", world, MTP, [(7.92, 23), (6.70, 31)], OK_SEARCH, m)
    # two more remedies one notch better, with fewer slow requests at 7.92 than "better" (20, 21, 19, 22, 18)
    add("bettermtp", remedy, "fake_bettermtp", world, MTP, [(7.92, 12), (6.70, 30)], OK_SEARCH,
        margins(7.92, 9.42, (10, 11, 9, 12, 8), (5, 6, 7, 8, 9)))
    add("bettersplit", remedy, "fake_bettersplit", world, SPLIT, [(7.92, 12), (6.70, 30)], OK_SEARCH,
        margins(7.92, 9.42, (9, 10, 8, 11, 7), (4, 5, 6, 7, 8)))
    # F_r 7.92 through the pair (6.70, 7.92): a margin run failed at 6.70, 7.92 held in all its runs, at place 3
    add("tieplace", remedy, "fake_tieplace", world, MTP, [(7.92, 15), (6.70, 18), (5.66, 30)], two,
        margins(6.70, 7.92, (17, 30, 18, 20, 16), (4, 5, 3, 6, 2)))
    # --- what the reading must see
    # the container wrote another pair than the rule gives, and ran its margin blocks at it
    add("wrongpair", remedy, "fake_wrongpair", world, SPLIT, [(7.92, 30), (9.42, 20)],
        search4([(7.92, False), (9.42, True)], 9.42, 7.92, "ok", (9.42, 11.2, 13.3)),
        margins(9.42, 11.2, (18, 19, 21, 20, 22), (10, 11, 12, 13, 14)))
    # a margin run failed at 9.42, yet the container left the door closed and skipped its exit blocks
    add("wrongdoor", remedy, "fake_wrongdoor", world, SPLIT, [(7.92, 21), (6.70, 33)], OK_SEARCH,
        margins(7.92, 9.42, (27, 19, 20, 24, 26), (19, 27, 17, 20, 17)))
    # the levels of the inquiry block recorded with the role margin (a launcher's defect), failing at 9.42
    add("inquiryrole", remedy, "fake_inquiryrole", world, CHUNKS, [(7.92, 18), (6.70, 30)], OK_SEARCH,
        margins(7.92, 9.42, (20, 21, 19, 22, 18), (15, 14, 16, 15, 13)),
        inquiry=[{"m": 7.92, "slow": 22, "role": "margin"}, {"m": 9.42, "slow": 27, "role": "margin"}])
    # the container went on after a search that stops the machine
    add("nostop", remedy, "fake_nostop", world, SPLIT, [(7.92, 30), (9.42, 28), (11.2, 15)],
        search4([(7.92, False), (9.42, False), (11.2, True)], 11.2, 9.42, "ok", (11.2, 13.3, 15.8)),
        margins(11.2, 13.3, (10, 11, 12, 13, 14), (5, 6, 7, 8, 9)))
    # a margin level sent another text set than the one of its place (set 5 at place 3), in the second margin block
    m = margins(7.92, 9.42, (26, 22, 27, 21, 24), (10, 11, 9, 12, 8))
    m[1] = [(7.92, 22), {"m": 9.42, "slow": 11, "set": 5}]
    add("otherset", remedy, "fake_otherset", world, MTP, [(7.92, 23), (6.70, 31)], OK_SEARCH, m)
    # a margin level sent a set of another family: the right number, another md5
    m = margins(7.92, 9.42, (26, 22, 27, 21, 24), (10, 11, 9, 12, 8))
    m[1] = [(7.92, 22), {"m": 9.42, "slow": 11, "set_md5": _md5("a set of another family")}]
    add("foreignset", remedy, "fake_foreignset", world, MTP, [(7.92, 23), (6.70, 31)], OK_SEARCH, m)
    # a machine of another world: another trace, other lengths, the same text sets
    other = {"trace_md5": _md5("another trace"), "sets": world["sets"],
             "lengths": (world["lengths"][0][::-1], world["lengths"][1][::-1])}
    add("otherworld", remedy, "fake_otherworld", other, MTP, [(7.92, 23), (6.70, 31)], OK_SEARCH,
        margins(7.92, 9.42, (26, 22, 27, 21, 24), (10, 11, 9, 12, 8)))
    # a margin level that is not C1 and C2
    m = margins(7.92, 9.42, (26, 22, 27, 21, 24), (10, 11, 9, 12, 8))
    m[3] = [(7.92, 21), {"m": 9.42, "slow": 12, "c1": False}]
    add("notc1", remedy, "fake_notc1", world, MTP, [(7.92, 23), (6.70, 31)], OK_SEARCH, m)
    # a finished block without its check_report.json
    m = margins(7.92, 9.42, (27, 19, 20, 24, 26), (19, 20, 17, 20, 17))
    m[1] = {"levels": m[1], "no_report": True}
    add("noreport", remedy, "fake_noreport", world, SPLIT, [(7.92, 21), (6.70, 33)], OK_SEARCH, m)
    # a level whose recorded verdict is not the one its result file gives (27 slow requests, recorded as held)
    m = margins(7.92, 9.42, (27, 19, 20, 24, 26), (19, 20, 17, 20, 17))
    m[4] = [(7.92, 26), {"m": 9.42, "slow": 27, "holds": True}]
    add("badverdict", remedy, "fake_badverdict", world, SPLIT, [(7.92, 21), (6.70, 33)], OK_SEARCH, m)
    # a level whose recorded number of slow requests (18) is not the one its result file gives (19)
    m = margins(7.92, 9.42, (27, 19, 20, 24, 26), (19, 20, 17, 20, 17))
    m[0] = [(7.92, 27), {"m": 9.42, "slow": 19, "recorded_tpot": 18}]
    add("recorded", remedy, "fake_recorded", world, SPLIT, [(7.92, 21), (6.70, 33)], OK_SEARCH, m)
    # a level of role inquiry inside a margin block (a launcher's defect), failing at 9.42
    m = margins(7.92, 9.42, (20, 21, 19, 22, 18), (15, 14, 16, 15, 13))
    m[0] = m[0] + [{"m": 9.42, "slow": 27, "role": "inquiry"}]
    add("roleinmargin", remedy, "fake_roleinmargin", world, CHUNKS, [(7.92, 18), (6.70, 30)], OK_SEARCH, m)
    # a search of step 2 whose 7.92 failed, then held when run once more: its last attempt is the run
    add("rerun", write_machine, "fake_rerun", world, [{"kind": "search", "setup": "nvidia-nvfp4-2x1", "old_rule": True,
                                                      "levels": [(5.66, 33), (7.92, 27), (9.42, 15), (7.92, 20)]}],
        step4=False)
    # the search's failed 6.70 is not C1 and C2: the container still walked on it; the rate rule does not read it
    add("notc1search", remedy, "fake_notc1search", world, CHUNKS,
        [(7.92, 18), {"m": 6.70, "slow": 30, "c1": False}], OK_SEARCH,
        margins(7.92, 9.42, (20, 21, 19, 22, 18), (15, 14, 16, 15, 13)))
    # the margin run that failed at 7.92 and opened the door is not C2: the container still opened its door
    m = margins(6.70, 7.92, (17, 19, 18, 20, 16), (14, 30, 13, 16, 12))
    m[1] = [(6.70, 19), {"m": 7.92, "slow": 30, "c2": False}]
    add("notc1door", remedy, "fake_notc1door", world, CHUNKS, [(7.92, 15), (6.70, 18), (5.66, 30)], two, m,
        exits=[[(9.42, x)] for x in (10, 11, 12, 9, 13)], door_open=True)
    # --- second machines of a winner: margin blocks only, the pair in the settings, the first block a first start
    def second(name, a, b, pair=STEP2, setup=CHUNKS, first="fake_better", **more):
        blocks = [{"kind": "margin", "setup": setup, "levels": lv} for lv in margins(pair[0], pair[1], a, b)]
        blocks += [{"kind": "exit", "setup": setup, "status": "skipped", "reason": DOOR_CLOSED}] * 5
        out[name] = write_machine(os.path.join(scratch, name), "fake_" + name, world, blocks,
                                  settings_loads=loads(*pair), gpus=("GPU-cccc", "GPU-dddd"), first_machine=first,
                                  **more)

    second("better2", (19, 20, 21, 18, 22), (14, 15, 13, 16, 12))  # confirms 7.92
    second("better2fail", (19, 20, 30, 18, 22), (14, 15, 13, 16, 12))  # one run fails at 7.92
    second("fewer2", (26, 22, 27, 21, 24), (10, 9, 11, 8, 12), setup=MTP, first="fake_fewer")  # U = 25: confirms
    second("fewer2weak", (26, 22, 27, 21, 24), (16, 16, 17, 17, 16), setup=MTP, first="fake_fewer")  # U = 23: no

    # the second machine alone sees a run fail at 9.42: its door opens, five exit runs at 11.2
    blocks = [{"kind": "margin", "setup": CHUNKS, "levels": lv}
              for lv in margins(7.92, 9.42, (19, 20, 21, 18, 22), (14, 30, 13, 16, 12))]
    blocks += [{"kind": "exit", "setup": CHUNKS, "levels": [(11.2, x)]} for x in (5, 6, 7, 8, 9)]
    out["better2door"] = write_machine(os.path.join(scratch, "better2door"), "fake_better2door", world, blocks,
                                       settings_loads=loads(*STEP2), door_open=True, gpus=("GPU-cccc", "GPU-dddd"),
                                       first_machine="fake_better")
    # the door's own container: the first machine's five exit runs at 11.2, the door said open by its settings
    blocks = [{"kind": "exit", "setup": CHUNKS, "levels": [(11.2, x)]} for x in (6, 7, 8, 9, 10)]
    out["betterdoor"] = write_machine(os.path.join(scratch, "betterdoor"), "fake_betterdoor", world, blocks,
                                      settings_loads=loads(*STEP2), door_open=True, settings_door_open=True,
                                      gpus=("GPU-eeee", "GPU-ffff"))

    # a winner at its door's load: holds 5.66 at its search, a margin run fails at 6.70, five exit runs held at 7.92
    three = (5.66, 6.70, 7.92)
    m = margins(5.66, 6.70, (17, 19, 18, 20, 16), (14, 30, 13, 16, 12))
    add("doorwin", remedy, "fake_doorwin", world, CHUNKS, [(7.92, 12), (6.70, 14), (5.66, 16), (4.76, 30)],
        search4([(7.92, True), (6.70, True), (5.66, True), (4.76, False)], 5.66, 4.76, "ok", three), m,
        exits=[[(7.92, x)] for x in (10, 11, 12, 9, 13)], door_open=True)
    # its second machine with the door opened by its settings (step 2's rule), and the same without it
    for name, opened in (("doorwin2", True), ("doorwin2closed", False)):
        blocks = [{"kind": "margin", "setup": CHUNKS, "levels": lv}
                  for lv in margins(5.66, 6.70, (16, 18, 17, 19, 15), (13, 14, 12, 15, 11))]
        blocks += [{"kind": "exit", "setup": CHUNKS, "levels": [(7.92, x)]} if opened else
                   {"kind": "exit", "setup": CHUNKS, "status": "skipped", "reason": DOOR_CLOSED}
                   for x in (9, 10, 11, 8, 12)]
        out[name] = write_machine(os.path.join(scratch, name), "fake_" + name, world, blocks,
                                  settings_loads=loads(*three), door_open=opened, settings_door_open=opened,
                                  gpus=("GPU-cccc", "GPU-dddd"), first_machine="fake_doorwin")

    def second_lost(name, b):  # a second machine whose last margin block failed twice: four runs at each load
        blocks = [{"kind": "margin", "setup": MTP, "levels": lv} for lv in margins(7.92, 9.42, (26, 22, 27, 21), b)]
        blocks += [dict(FAILED, kind="margin", setup=MTP)] + [dict(SKIPPED, kind="exit", setup=MTP)] * 5
        out[name] = write_machine(os.path.join(scratch, name), "fake_" + name, world, blocks,
                                  settings_loads=loads(*STEP2), gpus=("GPU-cccc", "GPU-dddd"),
                                  first_machine="fake_fewer")

    second_lost("fewer2lost", (10, 9, 11, 8))  # U = 20 of 20
    second_lost("fewer2lostweak", (17, 9, 11, 8))  # U = 19 of 20
    return out


def name_loads(settings):
    """The routing's settings name its search's loads."""
    settings["search4_loads"] = dict(ROUTING_LOADS)


def routing_fixtures(scratch, world):
    """The fabricated machines of the routing (the router's rule kv_aware on the chunks' setup; its search starts at
    4.76 and its machine stops after its search below 4.76), and the chunks' machine it is ranked against, as it was
    measured (holds 4.76, the pair (4.76, 5.66)): {name: run folder}, in a folder that does not exist yet."""
    os.makedirs(scratch)
    out = {}

    def add(name, builder, *args, **kwargs):
        out[name] = builder(os.path.join(scratch, name), *args, **kwargs)

    chunks = search4([(7.92, True), (6.70, True), (5.66, True), (4.76, True), (4.00, False)], 4.76, 4.00, "ok",
                     (4.76, 5.66, 6.70))
    add("chunks476", remedy, "fake_chunks476", world, CHUNKS, [(7.92, 5), (6.70, 8), (5.66, 15), (4.76, 19), (4.00, 29)],
        chunks, margins(4.76, 5.66, (10, 13, 11, 10, 17), (8, 9, 20, 13, 12)), inquiry=[(7.92, 9), (9.42, 4)])
    # three notches better than the chunks: holds 4.76 down to 2.83, fails 2.38; the pair (2.83, 3.36), the door at 4.00
    better = search4([(4.76, True), (4.00, True), (3.36, True), (2.83, True), (2.38, False)], 2.83, 2.38, "ok",
                     (2.83, 3.36, 4.00))
    levels = [(4.76, 6), (4.00, 9), (3.36, 12), (2.83, 18), (2.38, 31)]
    add("routingbetter", remedy, "fake_routingbetter", world, ROUTING, levels, better,
        margins(2.83, 3.36, (17, 19, 18, 20, 16), (11, 12, 10, 13, 9)), edit_settings=name_loads)
    # at the chunks' load: holds 4.76, fails 4.00; the pair (4.76, 5.66); clearly fewer slow requests at 4.76
    same = search4([(4.76, True), (4.00, False)], 4.76, 4.00, "ok", (4.76, 5.66, 6.70))
    add("routingsame", remedy, "fake_routingsame", world, ROUTING, [(4.76, 7), (4.00, 28)], same,
        margins(4.76, 5.66, (3, 4, 2, 5, 1), (2, 3, 1, 4, 2)), edit_settings=name_loads)
    # at the chunks' load, with the chunks' numbers of slow requests
    add("routingequal", remedy, "fake_routingequal", world, ROUTING, [(4.76, 7), (4.00, 28)], same,
        margins(4.76, 5.66, (10, 13, 11, 10, 17), (8, 9, 20, 13, 12)), edit_settings=name_loads)
    # below the chunks: fails 4.76, holds 5.66: the machine stops after its search
    below = search4([(4.76, False), (5.66, True)], 5.66, 4.76, "ok", None)
    add("routingbelow", remedy, "fake_routingbelow", world, ROUTING, [(4.76, 30), (5.66, 12)], below, ["skipped"] * 5,
        stop=ROUTING_STOP % 5.66, edit_settings=name_loads)
    # nothing failed down to 2.00, the grid's heaviest load: six long levels
    most = search4([(4.76, True), (4.00, True), (3.36, True), (2.83, True), (2.38, True), (2.00, True)], 2.00, None,
                   "at_least", (2.00, 2.38, 2.83))
    add("routingatleast", remedy, "fake_routingatleast", world, ROUTING,
        [(4.76, 5), (4.00, 6), (3.36, 7), (2.83, 8), (2.38, 9), (2.00, 10)], most,
        margins(2.00, 2.38, (11, 12, 13, 14, 15), (6, 7, 8, 9, 10)), edit_settings=name_loads)
    # another remedy at the chunks' load, with the numbers of slow requests of "routingsame" (its search from 7.92)
    add("mtp476", remedy, "fake_mtp476", world, MTP, [(7.92, 4), (6.70, 6), (5.66, 9), (4.76, 12), (4.00, 27)], chunks,
        margins(4.76, 5.66, (3, 4, 2, 5, 1), (2, 3, 1, 4, 2)))
    # --- what the reading must see
    # the same levels as "routingbetter" in a machine whose settings do not name the search's loads
    add("routingnokey", remedy, "fake_routingnokey", world, ROUTING, levels, better,
        margins(2.83, 3.36, (17, 19, 18, 20, 16), (11, 12, 10, 13, 9)))
    # the container went on although its search held nothing at 4.76 or heavier
    add("routingnostop", remedy, "fake_routingnostop", world, ROUTING, [(4.76, 30), (5.66, 12)],
        search4([(4.76, False), (5.66, True)], 5.66, 4.76, "ok", (5.66, 6.70, 7.92)),
        margins(5.66, 6.70, (10, 11, 12, 13, 14), (5, 6, 7, 8, 9)), edit_settings=name_loads)
    # settings that name a start off the grid
    add("routingbadloads", remedy, "fake_routingbadloads", world, ROUTING, [(4.76, 30), (5.66, 12)], below,
        ["skipped"] * 5, stop=ROUTING_STOP % 5.66,
        edit_settings=lambda s: s.update(search4_loads={"start": 4.75, "floor": 4.76}))
    # --- the control K: machines whose settings name the router's rule kv_aware
    # the levels of "routingsame", each with the record of the router's choices of a level where K holds
    add("routingk", remedy, "fake_routingk", world, ROUTING, [(4.76, 7), (4.00, 28)], same,
        margins(4.76, 5.66, (3, 4, 2, 5, 1), (2, 3, 1, 4, 2)), edit_settings=name_loads, kv=True)
    # the same, where ten requests of the fourth margin block's 4.76 were routed without their tokens: K fails on it
    m = margins(4.76, 5.66, (3, 4, 2, 5, 1), (2, 3, 1, 4, 2))
    m[3] = [{"m": 4.76, "slow": 5, "router_kv": kv_record(4000, missing=14)}, (5.66, 4)]
    add("routingnotk", remedy, "fake_routingnotk", world, ROUTING, [(4.76, 7), (4.00, 28)], same, m,
        edit_settings=name_loads, kv=True)
    # the same machine as "routingk", where the search's failed 4.00 has no record of the router's choices
    add("routingnorecord", remedy, "fake_routingnorecord", world, ROUTING,
        [(4.76, 7), {"m": 4.00, "slow": 28, "router_kv": None}], same,
        margins(4.76, 5.66, (3, 4, 2, 5, 1), (2, 3, 1, 4, 2)), edit_settings=name_loads, kv=True)
    return out
